from __future__ import annotations

import numpy as np
import pytest

from cat_reid.models.errors import StreamError
from cat_reid.models.types import ImageArray
from cat_reid.services.live import (
    FrameSource,
    LiveFrameResult,
    annotated_video_size,
    run_live_loop,
)

FRAME: ImageArray = np.zeros((4, 4, 3), dtype=np.uint8)


def _process(frame: ImageArray, timestamp_s: float) -> LiveFrameResult:
    return LiveFrameResult(int(timestamp_s), frame, visible_count=0, unique_count=0)


def _frames_then_drop(count: int) -> FrameSource:
    timestamps = iter(range(count))

    def read() -> tuple[float, ImageArray]:
        try:
            return float(next(timestamps)), FRAME
        except StopIteration:
            raise StreamError("the live stream ended or dropped") from None

    return read


def test_stream_drop_after_frames_ends_loop_normally() -> None:
    seen: list[int] = []

    def on_frame(result: LiveFrameResult) -> bool:
        seen.append(result.frame_number)
        return True

    processed = run_live_loop(_process, _frames_then_drop(3), on_frame, max_seconds=None)

    assert processed == 3
    assert seen == [0, 1, 2]


def test_stream_failing_before_first_frame_raises() -> None:
    with pytest.raises(StreamError):
        run_live_loop(_process, _frames_then_drop(0), lambda _: True, max_seconds=None)


def test_loop_stops_when_sink_returns_false() -> None:
    processed = run_live_loop(_process, _frames_then_drop(10), lambda r: r.frame_number < 1, None)

    assert processed == 2


def test_loop_stops_after_max_seconds() -> None:
    processed = run_live_loop(_process, _frames_then_drop(10), lambda _: True, max_seconds=4.0)

    assert processed == 5


def test_annotated_video_is_capped_at_720p() -> None:
    assert annotated_video_size(1920, 1080) == (1280, 720)
    assert annotated_video_size(1280, 720) == (1280, 720)
    assert annotated_video_size(640, 360) == (640, 360)
