from __future__ import annotations

import numpy as np

from cat_reid.models.types import BoundingBox, Detection
from cat_reid.services.tracklets import (
    TrackletAccumulator,
    crop_box,
    split_by_faces,
    tracklet_key,
)

BOX = BoundingBox(10.0, 10.0, 50.0, 30.0)


def _detection(frame_index: int) -> Detection:
    return Detection(frame_index, frame_index / 10, 0, "k", BOX, 0.9)


def test_tracklet_key_is_unique_per_shot() -> None:
    assert tracklet_key(0, 1) != tracklet_key(1, 1)


def test_crop_is_clamped_to_frame() -> None:
    frame = np.zeros((40, 40, 3), np.uint8)

    crop = crop_box(frame, BoundingBox(-5.0, -5.0, 100.0, 100.0))

    assert crop.shape == (40, 40, 3)


def test_crops_are_capped_and_spread_over_the_tracklet() -> None:
    accumulator = TrackletAccumulator(key="k", shot_index=0, max_crops=4)
    for index in range(100):
        crop = np.full((2, 2, 3), index, np.uint8)
        accumulator.add(_detection(index), crop)

    kept_frames = [int(crop[0, 0, 0]) for crop in accumulator.crops]
    assert len(accumulator.detections) == 100
    assert len(accumulator.crops) <= 4
    assert kept_frames[0] == 0
    assert kept_frames[-1] >= 50


def test_small_boxes_are_tracked_without_crops() -> None:
    accumulator = TrackletAccumulator(key="k", shot_index=0, max_crops=4)

    accumulator.add(_detection(0), None)

    assert len(accumulator.detections) == 1
    assert accumulator.best_crop() is None


def _unit_face(*values: float) -> np.ndarray:
    vector = np.array(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def test_tracklet_is_split_where_the_face_changes() -> None:
    accumulator = TrackletAccumulator(key="k", shot_index=0, max_crops=16)
    for frame in range(0, 60, 6):
        accumulator.add(_detection(frame), np.zeros((2, 2, 3), np.uint8))
        face = _unit_face(1, 0) if frame < 30 else _unit_face(0, 1)
        accumulator.add_face(frame, face)

    parts = split_by_faces(accumulator)

    assert [part.key for part in parts] == ["k-1", "k-2"]
    assert [d.frame_index for d in parts[0].detections] == [0, 6, 12, 18, 24]
    assert {d.tracklet_key for d in parts[1].detections} == {"k-2"}
    assert parts[0].face_count == 5 and len(parts[1].crops) == 5


def test_tracklet_with_one_face_is_not_split() -> None:
    accumulator = TrackletAccumulator(key="k", shot_index=0, max_crops=16)
    for frame in range(0, 60, 6):
        accumulator.add(_detection(frame), None)
        accumulator.add_face(frame, _unit_face(1, 0))

    assert split_by_faces(accumulator) == [accumulator]
