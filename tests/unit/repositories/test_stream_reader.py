from __future__ import annotations

import numpy as np
import pytest

from cat_reid.models.types import ImageArray
from cat_reid.repositories.stream_reader import (
    FALLBACK_STREAM_FPS,
    FrameSampler,
    usable_stream_fps,
)


def _frame(value: int) -> ImageArray:
    return np.full((2, 2, 3), value, dtype=np.uint8)


def test_sampler_keeps_every_stride_frame_with_stream_time() -> None:
    sampler = FrameSampler(stream_fps=30.0, target_fps=2.0)

    queued = [sampler.offer(_frame(i)) for i in range(31)]

    assert sampler.stride == 15
    assert [i for i, kept in enumerate(queued) if kept] == [0, 15, 30]
    times = [item[0] for item in iter(sampler.take, None)]
    assert times == pytest.approx([0.0, 0.5, 1.0])


def test_full_queue_drops_oldest_and_counts_it() -> None:
    sampler = FrameSampler(stream_fps=2.0, target_fps=2.0)
    capacity = 8

    for i in range(capacity + 3):
        sampler.offer(_frame(i))

    assert sampler.sampled == capacity + 3
    assert sampler.dropped == 3
    first = sampler.take()
    assert first is not None and int(first[1][0, 0, 0]) == 3


def test_take_on_empty_sampler_returns_none() -> None:
    assert FrameSampler(30.0, 2.0).take() is None


def test_target_faster_than_stream_keeps_every_frame() -> None:
    assert FrameSampler(stream_fps=10.0, target_fps=25.0).stride == 1


@pytest.mark.parametrize("reported", [0.0, -1.0, 25000.0])
def test_unusable_stream_fps_falls_back(reported: float) -> None:
    assert usable_stream_fps(reported) == FALLBACK_STREAM_FPS


def test_usable_stream_fps_is_kept() -> None:
    assert usable_stream_fps(29.97) == 29.97
