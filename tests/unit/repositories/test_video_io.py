from __future__ import annotations

import threading

import cv2
import numpy as np
import pytest

from cat_reid.models.errors import VideoWriteError
from cat_reid.models.types import ImageArray
from cat_reid.repositories.video_io import BackgroundVideoWriter


class _RecordingWriter:
    def __init__(self) -> None:
        self.values: list[int] = []
        self.threads: set[str] = set()

    def write(self, frame: ImageArray) -> None:
        self.values.append(int(frame[0, 0, 0]))
        self.threads.add(threading.current_thread().name)


class _FailingWriter:
    def write(self, frame: ImageArray) -> None:
        raise cv2.error("encoder failed")


def _frame(value: int) -> ImageArray:
    return np.full((2, 2, 3), value, dtype=np.uint8)


def test_frames_are_written_in_order_on_the_worker_thread() -> None:
    target = _RecordingWriter()

    with BackgroundVideoWriter(target, max_pending=2) as writer:
        for value in range(20):
            writer.write(_frame(value))

    assert target.values == list(range(20))
    assert target.threads == {"video-writer"}


def test_encoder_error_surfaces_on_a_later_write_without_hanging() -> None:
    writer = BackgroundVideoWriter(_FailingWriter(), max_pending=1)

    with pytest.raises(VideoWriteError):
        for value in range(50):
            writer.write(_frame(value))
    writer.close()
