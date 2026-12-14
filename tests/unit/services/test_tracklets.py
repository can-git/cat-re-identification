from __future__ import annotations

import numpy as np

from cat_reid.models.types import BoundingBox, Detection
from cat_reid.services.tracklets import TrackletAccumulator, crop_box, tracklet_key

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
