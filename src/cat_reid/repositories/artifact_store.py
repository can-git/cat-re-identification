"""Writes pipeline outputs and reads ground truth files."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import cv2

from cat_reid.models.errors import GroundTruthError
from cat_reid.models.types import GroundTruth, GroundTruthSegment, ImageArray

JPEG_QUALITY = 90


class ArtifactStore:
    """All files of one run live under a single output directory."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.crops_dir = root / "crops"
        self.crops_dir.mkdir(parents=True, exist_ok=True)

    def save_crop(self, name: str, image: ImageArray) -> str:
        """Write a JPEG crop and return its path relative to ``root``."""
        target = self.crops_dir / f"{name}.jpg"
        cv2.imwrite(str(target), image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        return target.relative_to(self.root).as_posix()

    def save_text(self, name: str, text: str) -> Path:
        target = self.root / name
        target.write_text(text, encoding="utf-8")
        return target


def write_ground_truth(path: Path, segments: Sequence[GroundTruthSegment]) -> None:
    payload = [{"start_s": s.start_s, "end_s": s.end_s, "label": s.label} for s in segments]
    path.write_text(json.dumps({"segments": payload}, indent=2), encoding="utf-8")


def read_ground_truth(path: Path) -> GroundTruth:
    """Read ``{"segments": [...]}``, ``{"tracklets": {key: label}}`` or both."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        segments = tuple(
            GroundTruthSegment(
                start_s=float(item["start_s"]),
                end_s=float(item["end_s"]),
                label=str(item["label"]),
            )
            for item in raw.get("segments", [])
        )
        labels = {str(key): str(label) for key, label in raw.get("tracklets", {}).items()}
        if not segments and not labels:
            raise KeyError("segments or tracklets")
        return GroundTruth(segments, labels)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise GroundTruthError(f"cannot read ground truth file {path}: {error}") from error
