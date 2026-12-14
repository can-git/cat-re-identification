"""Value objects passed between pipeline stages."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]
ImageArray = NDArray[np.uint8]


@dataclass(frozen=True)
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1


@dataclass(frozen=True)
class TrackedBox:
    """One detector box carrying the tracker's shot-local track id."""

    local_track_id: int
    box: BoundingBox
    confidence: float


@dataclass(frozen=True)
class Detection:
    frame_index: int
    timestamp_s: float
    shot_index: int
    tracklet_key: str
    box: BoundingBox
    confidence: float


@dataclass(frozen=True)
class Tracklet:
    """A continuous track inside one shot, with its appearance embedding.

    ``embedding`` is L2-normalised, so a dot product between two tracklets is
    their cosine similarity.
    """

    key: str
    shot_index: int
    first_frame: int
    last_frame: int
    start_s: float
    end_s: float
    detection_count: int
    frame_indices: frozenset[int]
    embedding: FloatArray = field(repr=False, compare=False)
    # Mean L2-normalised face embedding, or None when no usable face was seen.
    face_embedding: FloatArray | None = field(default=None, repr=False, compare=False)
    face_count: int = 0
    # Background-free appearance for people seen from behind. See DR-0012.
    appearance: FloatArray | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class FaceObservation:
    """One usable face in a frame, with its L2-normalised recognition embedding."""

    box: BoundingBox
    score: float
    embedding: FloatArray = field(repr=False, compare=False)


@dataclass(frozen=True)
class Identity:
    identity_id: int
    tracklet_keys: tuple[str, ...]
    total_seconds: float


@dataclass(frozen=True)
class GroundTruthSegment:
    start_s: float
    end_s: float
    label: str


@dataclass(frozen=True)
class GroundTruth:
    """The right answer for an evaluation run.

    ``segments`` is the timeline that ``make-test-video`` writes, one subject
    per segment. ``tracklet_labels`` maps tracklet keys to labels written by
    hand, for real footage where several subjects share a frame. A label in
    ``tracklet_labels`` wins over the timeline.
    """

    segments: tuple[GroundTruthSegment, ...] = ()
    tracklet_labels: Mapping[str, str] = field(default_factory=dict)

    @property
    def is_synthetic(self) -> bool:
        return bool(self.segments)


@dataclass(frozen=True)
class EvaluationResult:
    """Pairwise clustering metrics over tracklets that have a ground truth label."""

    true_identity_count: int
    predicted_identity_count: int
    pairwise_precision: float
    pairwise_recall: float
    pairwise_f1: float
    labelled_tracklets: int


@dataclass(frozen=True)
class VideoInfo:
    path: str
    fps: float
    width: int
    height: int


@dataclass(frozen=True)
class PipelineResult:
    video: VideoInfo
    processed_frames: int
    shot_count: int
    tracklets: tuple[Tracklet, ...]
    discarded_tracklets: int
    identities: tuple[Identity, ...]
    assignments: dict[str, int]
    evaluation: EvaluationResult | None
    is_synthetic_input: bool
    # Groups that no face vouches for: people seen only from behind, or
    # false detections. They are not counted. See DR-0012.
    uncertain_identities: tuple[Identity, ...] = ()
