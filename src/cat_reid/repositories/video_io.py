"""Frame-level video access through OpenCV."""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterator
from pathlib import Path
from types import TracebackType
from typing import Protocol, Self, cast

import cv2

from cat_reid.models.errors import VideoOpenError, VideoWriteError
from cat_reid.models.types import ImageArray, VideoInfo

MILLISECONDS_PER_SECOND = 1000.0
FALLBACK_FPS = 30.0
# VP8 in WebM plays in every browser, so the HTML report can embed it.
# mp4v is the fallback for OpenCV builds without a VP8 encoder.
# See docs/design-decisions.md, DR-0004.
WRITER_CODECS: tuple[tuple[str, str], ...] = (("VP80", ".webm"), ("mp4v", ".mp4"))
# Enough to absorb a short encoder stall without holding many frames in memory.
WRITE_QUEUE_LENGTH = 8


def _open_capture(path: Path) -> cv2.VideoCapture:
    if not path.is_file():
        raise VideoOpenError(f"video file not found: {path}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise VideoOpenError(f"OpenCV cannot decode video: {path}")
    return capture


def probe_video(path: Path) -> VideoInfo:
    capture = _open_capture(path)
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    # Some WebM files report a container timebase such as 25000 as fps.
    usable_fps = fps if 0.0 < fps <= 240.0 else FALLBACK_FPS
    return VideoInfo(path=str(path), fps=usable_fps, width=width, height=height)


def iter_frames(
    path: Path, stride: int, max_seconds: float | None = None
) -> Iterator[tuple[int, float, ImageArray]]:
    """Yield ``(frame_index, timestamp_s, frame)`` for every ``stride``-th frame.

    Frames are read sequentially because seeking is unreliable for
    variable-frame-rate WebM files.
    """
    capture = _open_capture(path)
    fps = probe_video(path).fps
    frame_index = -1
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            frame_index += 1
            timestamp_s = frame_index / fps
            if max_seconds is not None and timestamp_s > max_seconds:
                return
            if frame_index % stride == 0:
                yield frame_index, timestamp_s, cast(ImageArray, frame)
    finally:
        capture.release()


def iter_frames_by_time(path: Path) -> Iterator[tuple[float, ImageArray]]:
    """Yield ``(timestamp_s, frame)`` using the decoder's own timestamps."""
    capture = _open_capture(path)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            timestamp_s = capture.get(cv2.CAP_PROP_POS_MSEC) / MILLISECONDS_PER_SECOND
            yield timestamp_s, cast(ImageArray, frame)
    finally:
        capture.release()


class VideoFileWriter:
    """Context manager that picks the first codec OpenCV can open."""

    def __init__(self, stem: Path, fps: float, width: int, height: int) -> None:
        self._writer: cv2.VideoWriter | None = None
        self.path = stem
        for fourcc, suffix in WRITER_CODECS:
            candidate = stem.with_suffix(suffix)
            writer = cv2.VideoWriter(
                str(candidate), cv2.VideoWriter.fourcc(*fourcc), fps, (width, height)
            )
            if writer.isOpened():
                self._writer = writer
                self.path = candidate
                return
            writer.release()
        raise VideoWriteError(f"no codec in {WRITER_CODECS} could open {stem}")

    def write(self, frame: ImageArray) -> None:
        if self._writer is not None:
            self._writer.write(frame)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


class FrameWriter(Protocol):
    def write(self, frame: ImageArray) -> None: ...


class BackgroundVideoWriter:
    """Encodes frames on a worker thread so encoding overlaps detection.

    VP8 encoding of one 1080p frame took about 0.45 s on the GPU test laptop,
    twice the detection time. OpenCV releases the GIL while it encodes, so a
    thread runs it in parallel. The queue is bounded: when the encoder falls
    behind, ``write`` blocks instead of dropping frames.
    See docs/design-decisions.md, DR-0009.
    """

    def __init__(self, writer: FrameWriter, max_pending: int = WRITE_QUEUE_LENGTH) -> None:
        self._writer = writer
        self._queue: queue.Queue[ImageArray | None] = queue.Queue(maxsize=max_pending)
        self._error: Exception | None = None
        self._thread = threading.Thread(target=self._run, name="video-writer", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        # Keeps draining after an error, so a blocked ``write`` never hangs.
        while (frame := self._queue.get()) is not None:
            if self._error is not None:
                continue
            try:
                self._writer.write(frame)
            except cv2.error as error:
                self._error = error

    def write(self, frame: ImageArray) -> None:
        if self._error is not None:
            raise VideoWriteError(f"encoding the annotated video failed: {self._error}")
        self._queue.put(frame)

    def close(self) -> None:
        """Wait until every queued frame is encoded."""
        if self._thread.is_alive():
            self._queue.put(None)
            self._thread.join()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
