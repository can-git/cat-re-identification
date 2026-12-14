"""End-to-end re-identification run: detect, track, embed, cluster, render."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from cat_reid.models.config import PipelineConfig
from cat_reid.models.subject import Subject
from cat_reid.models.types import (
    Detection,
    GroundTruth,
    ImageArray,
    PipelineResult,
    Tracklet,
    VideoInfo,
)
from cat_reid.repositories.video_io import VideoFileWriter, iter_frames, probe_video
from cat_reid.services.anchoring import order_by_first_seen, resolve_identities
from cat_reid.services.appearance import AppearanceEncoder
from cat_reid.services.detection import CatDetector, CatTracker
from cat_reid.services.embedding import CropEmbedder, mean_embedding
from cat_reid.services.evaluation import evaluate
from cat_reid.services.faces import FaceRecognizer, consensus_face
from cat_reid.services.identity import build_identities
from cat_reid.services.rendering import draw_detections
from cat_reid.services.shot_detection import ShotBoundaryDetector
from cat_reid.services.tracklets import (
    TrackletAccumulator,
    crop_box,
    split_by_faces,
    tracklet_key,
)

LOGGER = logging.getLogger(__name__)
PROGRESS_EVERY_FRAMES = 50


@dataclass(frozen=True)
class CollectedTracks:
    accumulators: dict[str, TrackletAccumulator]
    detections_by_frame: dict[int, list[Detection]]
    processed_frames: int
    shot_count: int
    stride: int


@dataclass(frozen=True)
class RunOutput:
    result: PipelineResult
    thumbnails: dict[str, ImageArray]
    annotated_video: Path


def frame_stride(video: VideoInfo, target_fps: float) -> int:
    return max(1, round(video.fps / target_fps))


def collect_tracks(
    video_path: Path,
    video: VideoInfo,
    config: PipelineConfig,
    tracker: CatTracker,
    faces: FaceRecognizer | None,
) -> CollectedTracks:
    stride = frame_stride(video, config.target_fps)
    shots = ShotBoundaryDetector(config.shot_cut_threshold)
    accumulators: dict[str, TrackletAccumulator] = {}
    by_frame: dict[int, list[Detection]] = {}
    processed = 0
    for frame_index, timestamp_s, frame in iter_frames(video_path, stride, config.max_seconds):
        if shots.update(frame):
            tracker.reset()
        tracked_boxes = tracker.track(frame)
        face_of = faces.embeddings_for(frame, tracked_boxes) if faces is not None else {}
        for box_index, tracked in enumerate(tracked_boxes):
            key = tracklet_key(shots.shot_index, tracked.local_track_id)
            detection = Detection(
                frame_index, timestamp_s, shots.shot_index, key, tracked.box, tracked.confidence
            )
            accumulator = accumulators.setdefault(
                key, TrackletAccumulator(key, shots.shot_index, config.max_crops_per_tracklet)
            )
            large_enough = min(tracked.box.width, tracked.box.height) >= config.min_box_side_px
            accumulator.add(detection, crop_box(frame, tracked.box) if large_enough else None)
            if box_index in face_of:
                accumulator.add_face(frame_index, face_of[box_index])
            by_frame.setdefault(frame_index, []).append(detection)
        processed += 1
        if processed % PROGRESS_EVERY_FRAMES == 0:
            LOGGER.info(
                "t=%.1fs, %d frames, %d tracklets", timestamp_s, processed, len(accumulators)
            )
    if faces is not None:
        accumulators, by_frame = _split_by_faces(accumulators)
    return CollectedTracks(accumulators, by_frame, processed, shots.shot_index + 1, stride)


def _split_by_faces(
    accumulators: dict[str, TrackletAccumulator],
) -> tuple[dict[str, TrackletAccumulator], dict[int, list[Detection]]]:
    """Split tracklets at face switches and index the detections again by frame."""
    parts = [part for acc in accumulators.values() for part in split_by_faces(acc)]
    split = len(parts) - len(accumulators)
    if split:
        LOGGER.info("faces split %d tracklets where the tracker swapped people", split)
    by_frame: dict[int, list[Detection]] = {}
    for part in parts:
        for detection in part.detections:
            by_frame.setdefault(detection.frame_index, []).append(detection)
    return {part.key: part for part in parts}, by_frame


def build_tracklets(
    accumulators: list[TrackletAccumulator],
    embedder: CropEmbedder,
    appearance: AppearanceEncoder | None = None,
) -> list[Tracklet]:
    """Embed every kept crop in one pass and average them per tracklet.

    With ``appearance``, each tracklet also gets its background-free
    appearance vector, used to recognise people seen from behind.
    """
    all_crops = [crop for acc in accumulators for crop in acc.crops]
    embeddings = embedder.embed(all_crops)
    tracklets: list[Tracklet] = []
    offset = 0
    for acc in accumulators:
        rows = embeddings[offset : offset + len(acc.crops)]
        offset += len(acc.crops)
        first, last = acc.detections[0], acc.detections[-1]
        tracklets.append(
            Tracklet(
                key=acc.key,
                shot_index=acc.shot_index,
                first_frame=first.frame_index,
                last_frame=last.frame_index,
                start_s=first.timestamp_s,
                end_s=last.timestamp_s,
                detection_count=len(acc.detections),
                frame_indices=frozenset(d.frame_index for d in acc.detections),
                embedding=mean_embedding(rows),
                face_embedding=consensus_face(acc.faces),
                face_count=acc.face_count,
                appearance=appearance.encode(acc.crops) if appearance is not None else None,
            )
        )
    return tracklets


def render_video(
    video_path: Path,
    video: VideoInfo,
    collected: CollectedTracks,
    assignments: dict[str, int],
    output_stem: Path,
    max_seconds: float | None,
    subject: Subject,
    uncertain_ids: frozenset[int],
) -> Path:
    output_fps = video.fps / collected.stride
    with VideoFileWriter(output_stem, output_fps, video.width, video.height) as writer:
        for frame_index, timestamp_s, frame in iter_frames(
            video_path, collected.stride, max_seconds
        ):
            detections = collected.detections_by_frame.get(frame_index, [])
            visible = {
                identity
                for d in detections
                if (identity := assignments.get(d.tracklet_key)) is not None
                and identity not in uncertain_ids
            }
            hud = f"t={timestamp_s:6.1f}s  {subject.plural} in frame: {len(visible)}"
            writer.write(
                draw_detections(frame, detections, assignments, hud, subject.title, uncertain_ids)
            )
        return writer.path


def run_pipeline(
    video_path: Path,
    output_dir: Path,
    config: PipelineConfig,
    ground_truth: GroundTruth | None,
) -> RunOutput:
    video = probe_video(video_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("video %s, %.1f fps, %dx%d", video_path, video.fps, video.width, video.height)
    tracker = CatTracker(CatDetector(config))
    faces = FaceRecognizer(config) if config.faces_enabled else None
    collected = collect_tracks(video_path, video, config, tracker, faces)
    kept = [
        acc
        for acc in collected.accumulators.values()
        if len(acc.detections) >= config.min_tracklet_detections and acc.crops
    ]
    LOGGER.info("%d tracklets kept of %d", len(kept), len(collected.accumulators))
    embedder = CropEmbedder(
        config.embedding_model, config.embedding_image_size, config.torch_device
    )
    appearance = AppearanceEncoder(config, embedder) if config.faces_enabled else None
    tracklets = build_tracklets(kept, embedder, appearance)
    labels, confirmed_count = order_by_first_seen(tracklets, resolve_identities(tracklets, config))
    assignments = {t.key: label for t, label in zip(tracklets, labels, strict=True)}
    annotated = render_video(
        video_path,
        video,
        collected,
        assignments,
        output_dir / "annotated",
        config.max_seconds,
        config.subject,
        frozenset(label for label in labels if label >= confirmed_count),
    )
    identities = build_identities(tracklets, labels)
    result = PipelineResult(
        video=video,
        processed_frames=collected.processed_frames,
        shot_count=collected.shot_count,
        tracklets=tuple(tracklets),
        discarded_tracklets=len(collected.accumulators) - len(kept),
        identities=tuple(i for i in identities if i.identity_id < confirmed_count),
        assignments=assignments,
        evaluation=evaluate(tracklets, assignments, ground_truth) if ground_truth else None,
        is_synthetic_input=ground_truth is not None and ground_truth.is_synthetic,
        uncertain_identities=tuple(i for i in identities if i.identity_id >= confirmed_count),
    )
    thumbnails = {acc.key: crop for acc in kept if (crop := acc.best_crop()) is not None}
    return RunOutput(result=result, thumbnails=thumbnails, annotated_video=annotated)
