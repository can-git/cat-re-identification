"""Online re-identification on a live stream.

Every processed frame is detected and tracked. New crops are embedded as they
arrive. Every ``recluster_every_frames`` frames all tracklets are clustered
again with the offline algorithm, and ``stable_relabel`` keeps the ids on
screen from jumping. See docs/design-decisions.md, DR-0008.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import cv2
import numpy as np

from cat_reid.models.config import PipelineConfig
from cat_reid.models.errors import StreamError
from cat_reid.models.types import (
    Detection,
    FloatArray,
    Identity,
    ImageArray,
    PipelineResult,
    TrackedBox,
    Tracklet,
    VideoInfo,
)
from cat_reid.repositories.stream_reader import SampledFrameReader
from cat_reid.repositories.video_io import BackgroundVideoWriter, VideoFileWriter
from cat_reid.services.anchoring import resolve_identities
from cat_reid.services.detection import CatDetector, CatTracker
from cat_reid.services.embedding import CropEmbedder
from cat_reid.services.faces import FaceRecognizer, FaceSample, consensus_face, keep_face
from cat_reid.services.identity import build_identities, stable_relabel
from cat_reid.services.pipeline import RunOutput
from cat_reid.services.rendering import draw_detections
from cat_reid.services.tracklets import crop_box, tracklet_key

# Embedding every detection of a sleeping cat adds nothing. One in three
# keeps the cost bounded while still following posture changes.
EMBED_EVERY_N_DETECTIONS = 3
LIVE_SHOT_INDEX = 0
LIVE_VIDEO_LABEL = "live stream"
LOG_EVERY_FRAMES = 10
# HLS delivers segments of a few seconds. A longer gap means the stream died.
FRAME_TIMEOUT_S = 30.0
# VP8 encoding cost grows with pixel count and runs on the CPU. 720p keeps
# it below the GPU detection time. The preview window stays at full size.
# See docs/design-decisions.md, DR-0009.
ANNOTATED_VIDEO_MAX_HEIGHT = 720
WARM_UP_FRAME_SIDE = 640
LOGGER = logging.getLogger(__name__)


@dataclass
class LiveTrack:
    key: str
    first_seen_s: float
    last_seen_s: float
    first_frame: int
    last_frame: int
    frame_indices: set[int] = field(default_factory=set)
    detection_count: int = 0
    embedding_sum: FloatArray | None = None
    best_crop: ImageArray | None = None
    faces: list[FaceSample] = field(default_factory=list)
    face_count: int = 0

    def mean_embedding(self) -> FloatArray | None:
        if self.embedding_sum is None:
            return None
        norm = float(np.linalg.norm(self.embedding_sum))
        if norm == 0.0:
            return None
        return (self.embedding_sum / norm).astype(np.float32)

    def to_tracklet(self) -> Tracklet | None:
        embedding = self.mean_embedding()
        if embedding is None:
            return None
        return Tracklet(
            key=self.key,
            shot_index=LIVE_SHOT_INDEX,
            first_frame=self.first_frame,
            last_frame=self.last_frame,
            start_s=self.first_seen_s,
            end_s=self.last_seen_s,
            detection_count=self.detection_count,
            frame_indices=frozenset(self.frame_indices),
            embedding=embedding,
            face_embedding=consensus_face(self.faces),
            face_count=self.face_count,
        )


@dataclass(frozen=True)
class LiveFrameResult:
    frame_number: int
    annotated: ImageArray
    visible_count: int
    unique_count: int


class LiveSession:
    def __init__(
        self,
        config: PipelineConfig,
        tracker: CatTracker,
        embedder: CropEmbedder,
        faces: FaceRecognizer | None = None,
    ) -> None:
        self._config = config
        self._tracker = tracker
        self._embedder = embedder
        self._faces = faces
        self._tracks: dict[str, LiveTrack] = {}
        self._identity_of: dict[str, int] = {}
        self._uncertain_keys: set[str] = set()
        self._next_identity = 0
        self._frame_index = 0

    def process(self, frame: ImageArray, timestamp_s: float) -> LiveFrameResult:
        tracked = self._tracker.track(frame)
        detections = self._record(tracked, frame, timestamp_s)
        if self._frame_index % self._config.recluster_every_frames == 0:
            self._recluster()
        frame_number = self._frame_index
        self._frame_index += 1
        unique = len(self.confirmed_identities())
        subject = self._config.subject
        hud = (
            f"visible now: {len(detections)}   unique {subject.plural} so far: {unique}"
            f"   t={timestamp_s:.0f}s"
        )
        annotated = draw_detections(
            frame, detections, self._identity_of, hud, subject.title, self._uncertain_ids()
        )
        return LiveFrameResult(frame_number, annotated, len(detections), unique)

    def _record(
        self, tracked: list[TrackedBox], frame: ImageArray, timestamp_s: float
    ) -> list[Detection]:
        detections: list[Detection] = []
        pending: list[tuple[LiveTrack, ImageArray]] = []
        face_of = self._faces.embeddings_for(frame, tracked) if self._faces is not None else {}
        for box_index, item in enumerate(tracked):
            key = tracklet_key(LIVE_SHOT_INDEX, item.local_track_id)
            track = self._tracks.setdefault(
                key, LiveTrack(key, timestamp_s, timestamp_s, self._frame_index, self._frame_index)
            )
            track.last_seen_s = timestamp_s
            track.last_frame = self._frame_index
            track.frame_indices.add(self._frame_index)
            track.detection_count += 1
            if box_index in face_of:
                keep_face(track.faces, self._frame_index, face_of[box_index])
                track.face_count += 1
            detections.append(
                Detection(
                    self._frame_index, timestamp_s, LIVE_SHOT_INDEX, key, item.box, item.confidence
                )
            )
            large_enough = min(item.box.width, item.box.height) >= self._config.min_box_side_px
            due = (track.detection_count - 1) % EMBED_EVERY_N_DETECTIONS == 0
            if large_enough and due:
                pending.append((track, crop_box(frame, item.box)))
        self._embed(pending)
        return detections

    def _embed(self, pending: list[tuple[LiveTrack, ImageArray]]) -> None:
        if not pending:
            return
        rows = self._embedder.embed([crop for _, crop in pending])
        for (track, crop), row in zip(pending, rows, strict=True):
            track.embedding_sum = row if track.embedding_sum is None else track.embedding_sum + row
            if track.best_crop is None or crop.size > track.best_crop.size:
                track.best_crop = crop

    def eligible_tracklets(self) -> list[Tracklet]:
        tracklets = [
            tracklet
            for track in self._tracks.values()
            if track.detection_count >= self._config.min_tracklet_detections
            and (tracklet := track.to_tracklet()) is not None
        ]
        return sorted(tracklets, key=lambda t: t.first_frame)

    def _recluster(self) -> None:
        tracklets = self.eligible_tracklets()
        if not tracklets:
            return
        resolution = resolve_identities(tracklets, self._config)
        clusters: dict[int, list[str]] = {}
        for tracklet, label in zip(tracklets, resolution.labels, strict=True):
            clusters.setdefault(label, []).append(tracklet.key)
        self._identity_of, self._next_identity = stable_relabel(
            self._identity_of, list(clusters.values()), self._next_identity
        )
        self._uncertain_keys = {tracklets[i].key for i in resolution.uncertain}

    def _uncertain_ids(self) -> frozenset[int]:
        return frozenset(
            self._identity_of[key] for key in self._uncertain_keys if key in self._identity_of
        )

    def _identities(self) -> tuple[tuple[Identity, ...], tuple[Identity, ...]]:
        """Identities seen long enough, split into confirmed and uncertain ones."""
        tracklets = [t for t in self.eligible_tracklets() if t.key in self._identity_of]
        identities = build_identities(tracklets, [self._identity_of[t.key] for t in tracklets])
        by_key = {t.key: t for t in tracklets}
        lasting = [
            identity
            for identity in identities
            if _span_seconds(identity, by_key) >= self._config.min_identity_seconds
        ]
        uncertain = self._uncertain_ids()
        return (
            tuple(i for i in lasting if i.identity_id not in uncertain),
            tuple(i for i in lasting if i.identity_id in uncertain),
        )

    def confirmed_identities(self) -> tuple[Identity, ...]:
        """Identities seen for at least ``min_identity_seconds`` that are not uncertain.

        Short-lived identities are usually a false detection or a split that
        the next re-clustering will merge, so they are not counted. For
        people, groups no face vouches for are not counted either.
        """
        return self._identities()[0]

    def summary(self, video: VideoInfo) -> tuple[PipelineResult, dict[str, ImageArray]]:
        """Final re-clustering and a result in the same shape as an offline run."""
        self._recluster()
        tracklets = tuple(t for t in self.eligible_tracklets() if t.key in self._identity_of)
        result = PipelineResult(
            video=video,
            processed_frames=self._frame_index,
            shot_count=1,
            tracklets=tracklets,
            discarded_tracklets=len(self._tracks) - len(tracklets),
            identities=self.confirmed_identities(),
            assignments={t.key: self._identity_of[t.key] for t in tracklets},
            evaluation=None,
            is_synthetic_input=False,
            uncertain_identities=self._identities()[1],
        )
        thumbnails = {
            t.key: crop for t in tracklets if (crop := self._tracks[t.key].best_crop) is not None
        }
        return result, thumbnails


def _span_seconds(identity: Identity, by_key: dict[str, Tracklet]) -> float:
    members = [by_key[key] for key in identity.tracklet_keys]
    return max(t.end_s for t in members) - min(t.start_s for t in members)


def _log_sampling(sampled: int, dropped: int, target_fps: float) -> None:
    if dropped == 0:
        LOGGER.info("processed every one of %d samples at %.1f fps", sampled, target_fps)
        return
    LOGGER.warning(
        "dropped %d of %d samples: processing is slower than %.1f fps. Lower --target-fps",
        dropped,
        sampled,
        target_fps,
    )


def _warm_up(detector: CatDetector, embedder: CropEmbedder, faces: FaceRecognizer | None) -> None:
    """Run both models once before the stream opens.

    The first CUDA call takes over a second. Spent inside the loop, it would
    drop the first samples and trigger a misleading too-slow warning.
    """
    blank = np.zeros((WARM_UP_FRAME_SIDE, WARM_UP_FRAME_SIDE, 3), dtype=np.uint8)
    detector.detect(blank)
    embedder.embed([blank])
    if faces is not None:
        faces.find(blank)


def annotated_video_size(width: int, height: int) -> tuple[int, int]:
    """Scale ``(width, height)`` down to at most ``ANNOTATED_VIDEO_MAX_HEIGHT``."""
    if height <= ANNOTATED_VIDEO_MAX_HEIGHT:
        return width, height
    scale = ANNOTATED_VIDEO_MAX_HEIGHT / height
    # Even sizes keep every encoder happy.
    return round(width * scale / 2) * 2, ANNOTATED_VIDEO_MAX_HEIGHT


FrameSource = Callable[[], tuple[float, ImageArray]]
FrameSink = Callable[[LiveFrameResult], bool]
FrameProcessor = Callable[[ImageArray, float], LiveFrameResult]


def run_live_loop(
    process: FrameProcessor, read_frame: FrameSource, on_frame: FrameSink, max_seconds: float | None
) -> int:
    """Process queued frames until ``on_frame`` returns False, time runs out or the stream ends.

    A stream that drops after at least one processed frame ends the loop
    normally, so the caller still writes the summary. Stream URLs expire
    after a few hours, so long sessions usually end this way. A stream that
    fails before the first frame raises ``StreamError``. Returns the number
    of processed frames.
    """
    processed = 0
    while True:
        try:
            timestamp_s, frame = read_frame()
        except StreamError as error:
            if processed == 0:
                raise
            LOGGER.warning("%s. Writing the summary of %d frames", error, processed)
            return processed
        if max_seconds is not None and timestamp_s > max_seconds:
            return processed
        result = process(frame, timestamp_s)
        processed += 1
        if not on_frame(result):
            return processed


def run_live_session(
    config: PipelineConfig,
    stream_url: str,
    output_dir: Path,
    show: FrameSink | None,
) -> RunOutput:
    """Process a live stream until ``show`` returns False, time runs out or Ctrl+C.

    A stream that drops mid-session also ends it normally. The annotated
    video and the final summary are written in each of these cases. Only a
    stream that fails before the first frame raises.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    detector = CatDetector(config)
    embedder = CropEmbedder(
        config.embedding_model, config.embedding_image_size, config.torch_device
    )
    faces = FaceRecognizer(config) if config.faces_enabled else None
    _warm_up(detector, embedder, faces)
    session = LiveSession(config, CatTracker(detector), embedder, faces)
    with SampledFrameReader(stream_url, config.target_fps) as reader:
        video = VideoInfo(LIVE_VIDEO_LABEL, config.target_fps, reader.width, reader.height)
        video_size = annotated_video_size(reader.width, reader.height)
        with (
            VideoFileWriter(output_dir / "annotated", config.target_fps, *video_size) as video_file,
            BackgroundVideoWriter(video_file) as writer,
        ):

            def on_frame(result: LiveFrameResult) -> bool:
                annotated = result.annotated
                if (annotated.shape[1], annotated.shape[0]) != video_size:
                    annotated = cast(
                        ImageArray,
                        cv2.resize(annotated, video_size, interpolation=cv2.INTER_AREA),
                    )
                writer.write(annotated)
                if result.frame_number % LOG_EVERY_FRAMES == 0:
                    LOGGER.info(
                        "visible now %d, unique %s %d",
                        result.visible_count,
                        config.subject.plural,
                        result.unique_count,
                    )
                return show(result) if show is not None else True

            try:
                run_live_loop(
                    session.process,
                    lambda: reader.read_next(FRAME_TIMEOUT_S),
                    on_frame,
                    config.max_seconds,
                )
            except KeyboardInterrupt:
                LOGGER.info("stopped by Ctrl+C, writing the summary")
            annotated_path = video_file.path
            _log_sampling(reader.sampled, reader.dropped, config.target_fps)
    result, thumbnails = session.summary(video)
    return RunOutput(result=result, thumbnails=thumbnails, annotated_video=annotated_path)
