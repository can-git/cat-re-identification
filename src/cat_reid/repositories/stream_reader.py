"""Live stream access that samples frames evenly in stream time."""

from __future__ import annotations

import math
import threading
from collections import deque
from types import TracebackType
from typing import Self, cast

import cv2

from cat_reid.models.errors import StreamError
from cat_reid.models.types import ImageArray

READ_JOIN_TIMEOUT_S = 5.0
FALLBACK_STREAM_FPS = 30.0
MAX_STREAM_FPS = 240.0
# YouTube live HLS delivers segments of a few seconds in bursts. The queue
# holds about one segment of samples. A burst is then processed in full when
# the hardware keeps up, and the lag stays bounded when it does not.
# See docs/design-decisions.md, DR-0009.
QUEUE_SECONDS = 4.0
MIN_QUEUE_LENGTH = 2


class FrameSampler:
    """Keeps every ``stride``-th decoded frame in a bounded queue.

    Timestamps come from the decoded frame count, so samples are evenly
    spaced in stream time however bursty the delivery is. When the queue is
    full the oldest sample is dropped and counted in ``dropped``.
    """

    def __init__(self, stream_fps: float, target_fps: float) -> None:
        self.stream_fps = stream_fps
        self.stride = max(1, round(stream_fps / target_fps))
        capacity = max(MIN_QUEUE_LENGTH, math.ceil(target_fps * QUEUE_SECONDS))
        self._queue: deque[tuple[float, ImageArray]] = deque(maxlen=capacity)
        self._decoded = 0
        self.sampled = 0
        self.dropped = 0

    def offer(self, frame: ImageArray) -> bool:
        """Count one decoded frame. Return True when it was queued."""
        index = self._decoded
        self._decoded += 1
        if index % self.stride != 0:
            return False
        if len(self._queue) == self._queue.maxlen:
            self.dropped += 1
        self._queue.append((index / self.stream_fps, frame))
        self.sampled += 1
        return True

    def has_frames(self) -> bool:
        return bool(self._queue)

    def take(self) -> tuple[float, ImageArray] | None:
        """The oldest queued ``(stream_time_s, frame)``, or None when empty."""
        return self._queue.popleft() if self._queue else None


def usable_stream_fps(reported: float) -> float:
    """HLS sources sometimes report 0 or a container timebase as fps."""
    return reported if 0.0 < reported <= MAX_STREAM_FPS else FALLBACK_STREAM_FPS


class SampledFrameReader:
    """Decodes a stream on a background thread and queues samples at ``target_fps``.

    Detection may be slower than the broadcast. Reading in the processing
    loop would let an ever-growing backlog build up, and taking only the
    newest frame wastes the GPU between bursty HLS segments. Sampling into a
    small queue avoids both. See docs/design-decisions.md, DR-0009.
    """

    def __init__(self, url: str, target_fps: float) -> None:
        self._capture = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if not self._capture.isOpened():
            raise StreamError("OpenCV cannot open the live stream URL")
        self.width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = usable_stream_fps(float(self._capture.get(cv2.CAP_PROP_FPS)))
        self._sampler = FrameSampler(fps, target_fps)
        self._condition = threading.Condition()
        self._failed = False
        self._stopping = False
        self._thread = threading.Thread(target=self._run, name="stream-reader", daemon=True)
        self._thread.start()

    @property
    def sampled(self) -> int:
        return self._sampler.sampled

    @property
    def dropped(self) -> int:
        return self._sampler.dropped

    def _run(self) -> None:
        while not self._stopping:
            ok, frame = self._capture.read()
            with self._condition:
                if not ok:
                    self._failed = True
                    self._condition.notify_all()
                    return
                if self._sampler.offer(cast(ImageArray, frame)):
                    self._condition.notify_all()

    def read_next(self, timeout_s: float) -> tuple[float, ImageArray]:
        """Wait for the next queued sample. Returns stream seconds and the frame.

        Samples already queued are returned even after the stream has ended.
        """
        with self._condition:
            self._condition.wait_for(
                lambda: self._sampler.has_frames() or self._failed, timeout=timeout_s
            )
            item = self._sampler.take()
            if item is not None:
                return item
            if self._failed:
                raise StreamError("the live stream ended or dropped")
            raise StreamError(f"no new frame within {timeout_s:.0f} s")

    def close(self) -> None:
        self._stopping = True
        self._thread.join(timeout=READ_JOIN_TIMEOUT_S)
        self._capture.release()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
