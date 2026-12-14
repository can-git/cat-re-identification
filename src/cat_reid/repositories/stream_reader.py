"""Live stream access that never falls behind the broadcast."""

from __future__ import annotations

import threading
import time
from types import TracebackType
from typing import Self, cast

import cv2

from cat_reid.models.errors import StreamError
from cat_reid.models.types import ImageArray

READ_JOIN_TIMEOUT_S = 5.0


class LatestFrameReader:
    """Decodes a stream on a background thread and keeps only the newest frame.

    Detection is slower than the broadcast frame rate. Reading in the
    processing loop would let an ever-growing backlog build up. Dropping
    stale frames keeps the overlay in step with the live picture.
    See docs/design-decisions.md, DR-0008.
    """

    def __init__(self, url: str) -> None:
        self._capture = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if not self._capture.isOpened():
            raise StreamError("OpenCV cannot open the live stream URL")
        self.width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._condition = threading.Condition()
        self._frame: ImageArray | None = None
        self._sequence = 0
        self._consumed = 0
        self._failed = False
        self._stopping = False
        self._started = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="stream-reader", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stopping:
            ok, frame = self._capture.read()
            with self._condition:
                if not ok:
                    self._failed = True
                    self._condition.notify_all()
                    return
                self._frame = cast(ImageArray, frame)
                self._sequence += 1
                self._condition.notify_all()

    def read_latest(self, timeout_s: float) -> tuple[float, ImageArray]:
        """Wait for a frame newer than the last one returned.

        Returns seconds since the reader started and the frame.
        """
        with self._condition:
            ready = self._condition.wait_for(
                lambda: self._sequence > self._consumed or self._failed, timeout=timeout_s
            )
            if self._failed:
                raise StreamError("the live stream ended or dropped")
            if not ready or self._frame is None:
                raise StreamError(f"no new frame within {timeout_s:.0f} s")
            self._consumed = self._sequence
            return time.monotonic() - self._started, self._frame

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
