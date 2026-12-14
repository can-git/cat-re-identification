"""End-to-end re-identification run: detect, track, embed, cluster, render."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cat_reid.models.config import PipelineConfig
from cat_reid.models.types import (
    Detection,
    GroundTruthSegment,
    ImageArray,
    PipelineResult,
    Tracklet,
    VideoInfo,
)
from cat_reid.repositories.video_io import VideoFileWriter, iter_frames, probe_video
from cat_reid.services.detection import CatDetector, CatTracker
from cat_reid.services.embedding import CropEmbedder, mean_embedding
from cat_reid.services.evaluation import evaluate
from cat_reid.services.identity import build_identities, cluster_embeddings, co_occurrence_matrix
from cat_reid.services.rendering import draw_detections
from cat_reid.services.shot_detection import ShotBoundaryDetector
from cat_reid.services.tracklets import TrackletAccumulator, crop_box, tracklet_key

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
    video_path: Path, video: VideoInfo, config: PipelineConfig, tracker: CatTracker
) -> CollectedTracks:
    stride = frame_stride(video, config.target_fps)
    shots = ShotBoundaryDetector(config.shot_cut_threshold)
    accumulators: dict[str, TrackletAccumulator] = {}
    by_frame: dict[int, list[Detection]] = {}
    processed = 0
    for frame_index, timestamp_s, frame in iter_frames(video_path, stride, config.max_seconds):
        if shots.update(frame):
            tracker.reset()
        for tracked in tracker.track(frame):
            key = tracklet_key(shots.shot_index, tracked.local_track_id)
            detection = Detection(
                frame_index, timestamp_s, shots.shot_index, key, tracked.box, tracked.confidence
            )
            accumulator = accumulators.setdefault(
                key, TrackletAccumulator(key, shots.shot_index, config.max_crops_per_tracklet)
            )
            large_enough = min(tracked.box.width, tracked.box.height) >= config.min_box_side_px
            accumulator.add(detection, crop_box(frame, tracked.box) if large_enough else None)
            by_frame.setdefault(frame_index, []).append(detection)
        processed += 1
        if processed % PROGRESS_EVERY_FRAMES == 0:
            LOGGER.info(
                "t=%.1fs, %d frames, %d tracklets", timestamp_s, processed, len(accumulators)
            )
    return CollectedTracks(accumulators, by_frame, processed, shots.shot_index + 1, stride)


def build_tracklets(
    accumulators: list[TrackletAccumulator], embedder: CropEmbedder
) -> list[Tracklet]:
    """Embed every kept crop in one pass and average them per tracklet."""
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
) -> Path:
    output_fps = video.fps / collected.stride
    with VideoFileWriter(output_stem, output_fps, video.width, video.height) as writer:
        for frame_index, timestamp_s, frame in iter_frames(
            video_path, collected.stride, max_seconds
        ):
            detections = collected.detections_by_frame.get(frame_index, [])
            visible = {
                assignments[d.tracklet_key] for d in detections if d.tracklet_key in assignments
            }
            hud = f"t={timestamp_s:6.1f}s  cats in frame: {len(visible)}"
            writer.write(draw_detections(frame, detections, assignments, hud))
        return writer.path


def run_pipeline(
    video_path: Path,
    output_dir: Path,
    config: PipelineConfig,
    ground_truth: tuple[GroundTruthSegment, ...] | None,
) -> RunOutput:
    video = probe_video(video_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("video %s, %.1f fps, %dx%d", video_path, video.fps, video.width, video.height)
    tracker = CatTracker(CatDetector(config))
    collected = collect_tracks(video_path, video, config, tracker)
    kept = [
        acc
        for acc in collected.accumulators.values()
        if len(acc.detections) >= config.min_tracklet_detections and acc.crops
    ]
    LOGGER.info("%d tracklets kept of %d", len(kept), len(collected.accumulators))
    embedder = CropEmbedder(
        config.embedding_model, config.embedding_image_size, config.torch_device
    )
    tracklets = build_tracklets(kept, embedder)
    embeddings = (
        np.stack([t.embedding for t in tracklets]) if tracklets else np.zeros((0, 0), np.float32)
    )
    labels = cluster_embeddings(
        embeddings, co_occurrence_matrix(tracklets), config.min_merge_similarity
    )
    assignments = {t.key: label for t, label in zip(tracklets, labels, strict=True)}
    annotated = render_video(
        video_path, video, collected, assignments, output_dir / "annotated", config.max_seconds
    )
    result = PipelineResult(
        video=video,
        processed_frames=collected.processed_frames,
        shot_count=collected.shot_count,
        tracklets=tuple(tracklets),
        discarded_tracklets=len(collected.accumulators) - len(kept),
        identities=build_identities(tracklets, labels),
        assignments=assignments,
        evaluation=evaluate(tracklets, assignments, ground_truth) if ground_truth else None,
        is_synthetic_input=ground_truth is not None,
    )
    thumbnails = {acc.key: crop for acc in kept if (crop := acc.best_crop()) is not None}
    return RunOutput(result=result, thumbnails=thumbnails, annotated_video=annotated)
