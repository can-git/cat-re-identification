"""Appearance of a person without the background: for recognising people from behind.

The whole-crop DINOv2 embedding is dominated by the background. People at
one table share it, so it matched shot framing rather than people. A viewer
who sees someone from behind looks at hair and clothes instead. This module
does the same: it removes the background with a person segmentation model
before DINOv2, and adds colour histograms of the hair band and the torso
band. See docs/design-decisions.md, DR-0012.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import cv2
import numpy as np
import torch
from ultralytics.engine.results import Results
from ultralytics.models import YOLO

from cat_reid.models.config import PipelineConfig
from cat_reid.models.errors import ModelLoadError
from cat_reid.models.types import FloatArray, ImageArray
from cat_reid.services.embedding import CropEmbedder, mean_embedding

COCO_PERSON_CLASS_ID = 0
MASK_IMAGE_SIZE = 320
MASK_THRESHOLD = 0.5
# ImageNet mean in BGR, so masked pixels look neutral to DINOv2.
BACKGROUND_BGR = np.array([124, 116, 104], dtype=np.uint8)
# Hair sits in the top 30 percent of a person box, the torso below it.
HAIR_BAND = (0.0, 0.3)
TORSO_BAND = (0.3, 0.65)
HISTOGRAM_BINS = [12, 4, 4]
HISTOGRAM_RANGES = [0, 180, 0, 256, 0, 256]


def colour_signature(crop: ImageArray) -> FloatArray:
    """HSV histograms of the hair band and the torso band, square-rooted.

    The square root turns a dot product of two signatures into the
    Bhattacharyya coefficient of the histograms.
    """
    height = crop.shape[0]
    parts: list[FloatArray] = []
    for top, bottom in (HAIR_BAND, TORSO_BAND):
        band = crop[int(top * height) : max(int(bottom * height), int(top * height) + 1)]
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        histogram = cv2.calcHist([hsv], [0, 1, 2], None, HISTOGRAM_BINS, HISTOGRAM_RANGES)
        values = histogram.flatten().astype(np.float32)
        parts.append(np.sqrt(values / max(float(values.sum()), 1.0)))
    return np.concatenate(parts)


def apply_mask(crop: ImageArray, mask: np.ndarray | None) -> ImageArray:
    """Paint everything outside ``mask`` in the neutral background colour."""
    if mask is None:
        return crop
    out = crop.copy()
    out[~mask] = BACKGROUND_BGR
    return out


def central_mask(masks: np.ndarray, height: int, width: int) -> np.ndarray | None:
    """The person mask that fills most of the crop's centre: the person the box is about."""
    if masks.shape[0] == 0:
        return None
    centre = masks[:, height // 4 : 3 * height // 4, width // 4 : 3 * width // 4]
    return cast(np.ndarray, masks[int(np.argmax(centre.sum(axis=(1, 2))))])


class AppearanceEncoder:
    """Background-free DINOv2 plus hair and torso colours, one vector per tracklet."""

    def __init__(self, config: PipelineConfig, embedder: CropEmbedder) -> None:
        try:
            self._segmenter = YOLO(config.person_mask_weights)
        except (OSError, RuntimeError) as error:
            raise ModelLoadError(
                f"cannot load person mask weights {config.person_mask_weights!r}: {error}"
            ) from error
        self._embedder = embedder
        self._device = config.torch_device

    def _mask(self, crop: ImageArray) -> np.ndarray | None:
        results = list(
            self._segmenter.predict(
                crop,
                imgsz=MASK_IMAGE_SIZE,
                classes=[COCO_PERSON_CLASS_ID],
                retina_masks=True,
                device=self._device,
                verbose=False,
            )
        )
        result = cast(Results, results[0])
        if result.masks is None:
            return None
        data = result.masks.data
        values = data.cpu().numpy() if isinstance(data, torch.Tensor) else np.asarray(data)
        masks = values > MASK_THRESHOLD
        return central_mask(masks, crop.shape[0], crop.shape[1])

    def encode(self, crops: Sequence[ImageArray]) -> FloatArray:
        """One L2-normalised appearance vector for the crops of one tracklet."""
        masked = [apply_mask(crop, self._mask(crop)) for crop in crops]
        body = mean_embedding(self._embedder.embed(masked))
        colour = mean_embedding(np.stack([colour_signature(crop) for crop in crops]))
        return mean_embedding(np.concatenate([body, colour])[None, :])
