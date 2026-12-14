"""Accumulates detections and representative crops per tracklet."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field, replace

import numpy as np

from cat_reid.models.types import BoundingBox, Detection, FloatArray, ImageArray
from cat_reid.services.faces import FaceSample, face_split_frames, keep_face

CROP_MARGIN_RATIO = 0.05


def tracklet_key(shot_index: int, local_track_id: int) -> str:
    return f"s{shot_index:03d}-t{local_track_id:04d}"


def crop_box(frame: ImageArray, box: BoundingBox) -> ImageArray:
    """Cut ``box`` out of ``frame`` with a small margin, clamped to the frame."""
    height, width = frame.shape[:2]
    margin_x = box.width * CROP_MARGIN_RATIO
    margin_y = box.height * CROP_MARGIN_RATIO
    x1 = int(max(0.0, box.x1 - margin_x))
    y1 = int(max(0.0, box.y1 - margin_y))
    x2 = int(min(float(width), box.x2 + margin_x))
    y2 = int(min(float(height), box.y2 + margin_y))
    return np.ascontiguousarray(frame[y1:y2, x1:x2])


@dataclass
class TrackletAccumulator:
    """Mutable builder used only while the video is being read.

    Crops are thinned by dropping every second one whenever the cap is
    exceeded. The kept crops therefore stay spread over the whole tracklet
    without knowing its length in advance.
    """

    key: str
    shot_index: int
    max_crops: int
    detections: list[Detection] = field(default_factory=list)
    crops: list[ImageArray] = field(default_factory=list)
    crop_frames: list[int] = field(default_factory=list)
    faces: list[FaceSample] = field(default_factory=list)
    face_count: int = 0
    _crop_stride: int = 1

    def add_face(self, frame_index: int, embedding: FloatArray) -> None:
        keep_face(self.faces, frame_index, embedding)
        self.face_count += 1

    def add(self, detection: Detection, crop: ImageArray | None) -> None:
        self.detections.append(detection)
        if crop is None or len(self.detections) % self._crop_stride != 0:
            return
        self.crops.append(crop)
        self.crop_frames.append(detection.frame_index)
        if len(self.crops) > self.max_crops:
            self.crops = self.crops[::2]
            self.crop_frames = self.crop_frames[::2]
            self._crop_stride *= 2

    def best_crop(self) -> ImageArray | None:
        """The crop with the largest area, used as the gallery thumbnail."""
        if not self.crops:
            return None
        return max(self.crops, key=lambda crop: crop.shape[0] * crop.shape[1])


def split_by_faces(acc: TrackletAccumulator) -> list[TrackletAccumulator]:
    """Cut a tracklet where its faces switch to another person.

    Parts are keyed ``<key>-1``, ``<key>-2`` and so on. A tracklet with one
    person, or without faces, comes back unchanged.
    """
    boundaries = face_split_frames(acc.faces)
    if not boundaries:
        return [acc]
    parts = [
        TrackletAccumulator(f"{acc.key}-{n + 1}", acc.shot_index, acc.max_crops)
        for n in range(len(boundaries) + 1)
    ]

    def part_of(frame_index: int) -> TrackletAccumulator:
        return parts[bisect_right(boundaries, frame_index)]

    for detection in acc.detections:
        part = part_of(detection.frame_index)
        part.detections.append(replace(detection, tracklet_key=part.key))
    for frame_index, crop in zip(acc.crop_frames, acc.crops, strict=True):
        part = part_of(frame_index)
        part.crops.append(crop)
        part.crop_frames.append(frame_index)
    for frame_index, embedding in acc.faces:
        part = part_of(frame_index)
        part.faces.append((frame_index, embedding))
        part.face_count += 1
    return [part for part in parts if part.detections]
