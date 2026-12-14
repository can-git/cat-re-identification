"""Appearance embeddings from a self-supervised DINOv2 backbone.

DINOv2 is used without fine-tuning. No public cat re-id model with a usable
licence was found, and DINOv2 features separate individual animals well
enough for a demo. See docs/design-decisions.md, DR-0001.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import cv2
import numpy as np
import timm
import torch

from cat_reid.models.errors import ModelLoadError
from cat_reid.models.types import FloatArray, ImageArray

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
BATCH_SIZE = 32
PIXEL_SCALE = 255.0
PAD_VALUE = 0


def _square_pad(image: ImageArray) -> ImageArray:
    """Pad to a square so resizing keeps the cat's proportions."""
    height, width = image.shape[:2]
    side = max(height, width)
    top = (side - height) // 2
    left = (side - width) // 2
    padded = cv2.copyMakeBorder(
        image,
        top,
        side - height - top,
        left,
        side - width - left,
        cv2.BORDER_CONSTANT,
        value=(PAD_VALUE, PAD_VALUE, PAD_VALUE),
    )
    return cast(ImageArray, padded)


def resolve_device(requested: str | None) -> torch.device:
    if requested is not None:
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CropEmbedder:
    def __init__(self, model_name: str, image_size: int, device: str | None = None) -> None:
        try:
            self._model = timm.create_model(
                model_name, pretrained=True, num_classes=0, img_size=image_size
            )
        except (OSError, RuntimeError, ValueError) as error:
            raise ModelLoadError(f"cannot load embedding model {model_name!r}: {error}") from error
        self._device = resolve_device(device)
        self._model.eval().to(self._device)
        self._image_size = image_size

    def _to_tensor(self, crops: Sequence[ImageArray]) -> torch.Tensor:
        size = (self._image_size, self._image_size)
        batch = np.stack(
            [cv2.cvtColor(cv2.resize(_square_pad(crop), size), cv2.COLOR_BGR2RGB) for crop in crops]
        ).astype(np.float32)
        batch = (batch / PIXEL_SCALE - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(batch).permute(0, 3, 1, 2).contiguous()

    def embed(self, crops: Sequence[ImageArray]) -> FloatArray:
        """Return one L2-normalised row per crop."""
        if not crops:
            return np.zeros((0, 0), dtype=np.float32)
        outputs: list[FloatArray] = []
        with torch.inference_mode():
            for start in range(0, len(crops), BATCH_SIZE):
                batch = self._to_tensor(crops[start : start + BATCH_SIZE]).to(self._device)
                features = self._model(batch)
                features = torch.nn.functional.normalize(features, dim=1)
                outputs.append(features.cpu().numpy().astype(np.float32))
        return np.concatenate(outputs, axis=0)


def mean_embedding(rows: FloatArray) -> FloatArray:
    """Average several normalised embeddings and re-normalise the result."""
    mean: FloatArray = rows.mean(axis=0)
    norm = float(np.linalg.norm(mean))
    if norm == 0.0:
        return mean.astype(np.float32)
    return (mean / norm).astype(np.float32)
