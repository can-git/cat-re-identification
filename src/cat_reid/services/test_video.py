"""Builds a labelled multi-shot test video from single-cat clips.

Interleaving clips of different cats (A, B, C, A, B) gives a video where the
correct number of identities is known. See docs/design-decisions.md, DR-0005.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from cat_reid.models.errors import GroundTruthError
from cat_reid.models.types import GroundTruthSegment, ImageArray
from cat_reid.repositories.artifact_store import write_ground_truth
from cat_reid.repositories.video_io import VideoFileWriter, iter_frames_by_time

OUTPUT_WIDTH = 1280
OUTPUT_HEIGHT = 720
OUTPUT_FPS = 30.0
SPEC_FIELD_COUNT = 4


@dataclass(frozen=True)
class SegmentSpec:
    clip: Path
    start_s: float
    duration_s: float
    label: str


def parse_segment_spec(text: str) -> SegmentSpec:
    """Parse ``path:start:duration:label``. The path may itself contain a drive colon."""
    parts = text.rsplit(":", SPEC_FIELD_COUNT - 1)
    if len(parts) != SPEC_FIELD_COUNT:
        raise GroundTruthError(f"segment must be path:start:duration:label, got {text!r}")
    path, start, duration, label = parts
    try:
        spec = SegmentSpec(Path(path), float(start), float(duration), label)
    except ValueError as error:
        raise GroundTruthError(f"segment start and duration must be numbers: {text!r}") from error
    if spec.duration_s <= 0.0 or spec.start_s < 0.0 or not spec.label:
        raise GroundTruthError(f"segment needs start >= 0, duration > 0 and a label: {text!r}")
    return spec


def _letterbox(frame: ImageArray) -> ImageArray:
    height, width = frame.shape[:2]
    scale = min(OUTPUT_WIDTH / width, OUTPUT_HEIGHT / height)
    resized = cv2.resize(frame, (int(width * scale), int(height * scale)))
    canvas = np.zeros((OUTPUT_HEIGHT, OUTPUT_WIDTH, 3), dtype=np.uint8)
    top = (OUTPUT_HEIGHT - resized.shape[0]) // 2
    left = (OUTPUT_WIDTH - resized.shape[1]) // 2
    canvas[top : top + resized.shape[0], left : left + resized.shape[1]] = resized
    return canvas


def _segment_frames(spec: SegmentSpec) -> list[ImageArray]:
    """Resample the requested time window to the fixed output frame rate."""
    frames: list[ImageArray] = []
    next_time = spec.start_s
    end_time = spec.start_s + spec.duration_s
    for timestamp_s, frame in iter_frames_by_time(spec.clip):
        while next_time <= timestamp_s and next_time < end_time:
            frames.append(_letterbox(frame))
            next_time += 1.0 / OUTPUT_FPS
        if next_time >= end_time:
            break
    if not frames:
        raise GroundTruthError(f"no frames in {spec.clip} from {spec.start_s}s")
    return frames


def build_test_video(specs: list[SegmentSpec], output: Path) -> tuple[Path, Path]:
    """Write the video and a ``.truth.json`` timeline next to it."""
    output.parent.mkdir(parents=True, exist_ok=True)
    segments: list[GroundTruthSegment] = []
    cursor_s = 0.0
    with VideoFileWriter(output, OUTPUT_FPS, OUTPUT_WIDTH, OUTPUT_HEIGHT) as writer:
        for spec in specs:
            frames = _segment_frames(spec)
            for frame in frames:
                writer.write(frame)
            length_s = len(frames) / OUTPUT_FPS
            segments.append(GroundTruthSegment(cursor_s, cursor_s + length_s, spec.label))
            cursor_s += length_s
        video_path = writer.path
    truth_path = video_path.with_suffix(".truth.json")
    write_ground_truth(truth_path, segments)
    return video_path, truth_path
