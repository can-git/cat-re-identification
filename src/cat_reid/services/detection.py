"""Tiled cat detection and short-term tracking with Ultralytics YOLO and ByteTrack.

Cats on a wide shelter camera are 30 to 80 px tall. A single 640 px pass
finds almost none of them, so the frame is cut into overlapping tiles and
each tile is detected at full model resolution. See docs/design-decisions.md,
DR-0007.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray
from ultralytics.engine.results import Boxes, Results
from ultralytics.models import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import YAML, IterableSimpleNamespace
from ultralytics.utils.checks import check_yaml

from cat_reid.models.config import PipelineConfig
from cat_reid.models.errors import ConfigError, ModelLoadError
from cat_reid.models.types import BoundingBox, ImageArray, TrackedBox

# ByteTrack needs a class column. Every detected class is one subject, so
# all boxes share this placeholder class.
TRACKED_CLASS_ID = 0
FULL_FRAME_IMAGE_SIZE = 1280
MERGE_IOU = 0.5
# A cat cut by a tile edge yields a partial box inside the full one.
# Intersection over the smaller box catches that case where IoU does not.
# It applies only to boxes cut by a tile edge. Applied to every box it also
# deleted single cats lying inside a box drawn around a pile of cats.
# See docs/design-decisions.md, DR-0007.
MERGE_INTERSECTION_OVER_SMALLER = 0.7
TILE_EDGE_MARGIN_PX = 2.0
TRACKER_CONFIG = "bytetrack.yaml"
TRACK_ROW_ID_COLUMN = 4
TRACK_ROW_SCORE_COLUMN = 5

FloatMatrix = NDArray[np.float32]


@dataclass(frozen=True)
class TileGrid:
    columns: int
    rows: int
    overlap: float


def _axis_starts(length: int, count: int, overlap: float) -> tuple[int, list[int]]:
    size = round(length / (count - (count - 1) * overlap)) if count > 1 else length
    size = min(size, length)
    if count == 1:
        return size, [0]
    return size, [round(i * (length - size) / (count - 1)) for i in range(count)]


def tile_windows(width: int, height: int, grid: TileGrid) -> list[tuple[int, int, int, int]]:
    """Return ``(x, y, w, h)`` windows that cover the frame with the requested overlap."""
    tile_w, xs = _axis_starts(width, grid.columns, grid.overlap)
    tile_h, ys = _axis_starts(height, grid.rows, grid.overlap)
    return [(x, y, tile_w, tile_h) for y in ys for x in xs]


def truncated_at_tile_edge(
    local_boxes: FloatMatrix, tile: tuple[int, int, int, int], frame_size: tuple[int, int]
) -> NDArray[np.bool_]:
    """True for boxes touching a tile edge that lies inside the frame."""
    x, y, tile_w, tile_h = tile
    frame_w, frame_h = frame_size
    margin = TILE_EDGE_MARGIN_PX
    left = (local_boxes[:, 0] <= margin) & (x > 0)
    top = (local_boxes[:, 1] <= margin) & (y > 0)
    right = (local_boxes[:, 2] >= tile_w - margin) & (x + tile_w < frame_w)
    bottom = (local_boxes[:, 3] >= tile_h - margin) & (y + tile_h < frame_h)
    return np.asarray(left | top | right | bottom, dtype=bool)


def merge_boxes(
    boxes: FloatMatrix, scores: NDArray[np.float32], truncated: NDArray[np.bool_]
) -> list[int]:
    """Greedy duplicate suppression across tiles.

    Two boxes are duplicates when their IoU is high, or when the smaller one
    was cut by a tile edge and lies mostly inside the other. Uncut boxes are
    considered first, so a whole cat wins over its partial view. Returns the
    kept indices in the order they were accepted.
    """
    order = [int(i) for i in np.lexsort((-scores, truncated))]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    kept: list[int] = []
    while order:
        best = int(order.pop(0))
        kept.append(best)
        if not order:
            break
        rest = np.array(order)
        x1 = np.maximum(boxes[best, 0], boxes[rest, 0])
        y1 = np.maximum(boxes[best, 1], boxes[rest, 1])
        x2 = np.minimum(boxes[best, 2], boxes[rest, 2])
        y2 = np.minimum(boxes[best, 3], boxes[rest, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        iou = inter / (areas[best] + areas[rest] - inter)
        ios = inter / np.minimum(areas[best], areas[rest])
        smaller_truncated = np.where(areas[best] < areas[rest], truncated[best], truncated[rest])
        partial_view = smaller_truncated & (ios > MERGE_INTERSECTION_OVER_SMALLER)
        duplicate = (iou > MERGE_IOU) | partial_view
        order = [int(i) for i in rest[~duplicate]]
    return kept


def _boxes_and_scores(result: Results) -> tuple[FloatMatrix, FloatMatrix]:
    if result.boxes is None or len(result.boxes) == 0:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    boxes = result.boxes.cpu().numpy()  # type: ignore[no-untyped-call]
    return boxes.xyxy.astype(np.float32), boxes.conf.astype(np.float32)


def resolve_class_ids(model_names: Mapping[int, str], requested: Sequence[str]) -> list[int]:
    """Map class names to the detector's class ids. Unknown names raise ``ConfigError``."""
    ids = {name: class_id for class_id, name in model_names.items()}
    unknown = [name for name in requested if name not in ids]
    if unknown:
        available = ", ".join(sorted(ids))
        raise ConfigError(f"unknown detector classes {unknown}. Available: {available}")
    return [ids[name] for name in requested]


class CatDetector:
    """Runs YOLO on every tile plus one optional full-frame pass for large cats."""

    def __init__(self, config: PipelineConfig) -> None:
        try:
            self._model = YOLO(config.detector_weights)
        except (OSError, RuntimeError) as error:
            raise ModelLoadError(
                f"cannot load detector weights {config.detector_weights!r}: {error}"
            ) from error
        self._class_ids = resolve_class_ids(self._model.names, config.detected_classes)
        self._config = config
        self._grid = TileGrid(config.tile_columns, config.tile_rows, config.tile_overlap)

    def _predict(
        self, images: list[ImageArray], image_size: int
    ) -> list[tuple[FloatMatrix, FloatMatrix]]:
        """Detect on all ``images`` in one batch. Returns ``(boxes_xyxy, scores)`` per image.

        All tiles of a frame have the same size, so one call runs them as a
        single batch. On a GPU this is much faster than one call per tile.
        """
        results = list(
            self._model.predict(
                images,
                imgsz=image_size,
                conf=self._config.detection_confidence,
                classes=self._class_ids,
                device=self._config.torch_device,
                verbose=False,
            )
        )
        return [_boxes_and_scores(cast(Results, result)) for result in results]

    def detect(self, frame: ImageArray) -> tuple[FloatMatrix, FloatMatrix]:
        """Return merged ``(boxes_xyxy, scores)`` in frame coordinates."""
        height, width = frame.shape[:2]
        all_boxes: list[FloatMatrix] = []
        all_scores: list[FloatMatrix] = []
        all_truncated: list[NDArray[np.bool_]] = []
        tiles = tile_windows(width, height, self._grid)
        if len(tiles) == 1 and self._config.full_frame_pass:
            # A single tile is the whole frame at lower resolution. Running both
            # passes gave two boxes of different size around one person, and
            # ByteTrack then swapped ids between them.
            tiles = []
        crops = [frame[y : y + tile_h, x : x + tile_w] for x, y, tile_w, tile_h in tiles]
        predictions = self._predict(crops, self._config.detector_image_size) if crops else []
        for tile, (boxes, scores) in zip(tiles, predictions, strict=True):
            x, y = tile[0], tile[1]
            all_truncated.append(truncated_at_tile_edge(boxes, tile, (width, height)))
            all_boxes.append(boxes + np.array([x, y, x, y], np.float32))
            all_scores.append(scores)
        if self._config.full_frame_pass:
            [(boxes, scores)] = self._predict([frame], FULL_FRAME_IMAGE_SIZE)
            all_truncated.append(np.zeros(len(boxes), dtype=bool))
            all_boxes.append(boxes)
            all_scores.append(scores)
        stacked_boxes = np.concatenate(all_boxes)
        stacked_scores = np.concatenate(all_scores)
        keep = merge_boxes(stacked_boxes, stacked_scores, np.concatenate(all_truncated))
        return stacked_boxes[keep], stacked_scores[keep]


def _new_byte_tracker() -> BYTETracker:
    # Ultralytics ships these helpers without type annotations.
    config = YAML.load(check_yaml(TRACKER_CONFIG))  # type: ignore[no-untyped-call]
    return BYTETracker(IterableSimpleNamespace(**config))  # type: ignore[no-untyped-call]


class CatTracker:
    """Links tiled detections into short-term tracks with ByteTrack.

    Track ids are only meaningful until ``reset``. Global identity is the job
    of ``services.identity``.
    """

    def __init__(self, detector: CatDetector) -> None:
        self._detector = detector
        self._tracker = _new_byte_tracker()

    def reset(self) -> None:
        self._tracker = _new_byte_tracker()

    def track(self, frame: ImageArray) -> list[TrackedBox]:
        boxes, scores = self._detector.detect(frame)
        if len(boxes) == 0:
            self._tracker.update(Boxes(np.zeros((0, 6), np.float32), frame.shape[:2]), frame)
            return []
        classes = np.full((len(boxes), 1), TRACKED_CLASS_ID, np.float32)
        data = np.hstack([boxes, scores[:, None], classes])
        rows = self._tracker.update(Boxes(data, frame.shape[:2]), frame)
        return [
            TrackedBox(
                local_track_id=int(row[TRACK_ROW_ID_COLUMN]),
                box=BoundingBox(float(row[0]), float(row[1]), float(row[2]), float(row[3])),
                confidence=float(row[TRACK_ROW_SCORE_COLUMN]),
            )
            for row in rows
        ]
