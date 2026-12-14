"""Turns a pipeline result into an HTML report and a JSON summary."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from html import escape
from pathlib import Path
from string import Template

import numpy as np

from cat_reid.models.config import PipelineConfig
from cat_reid.models.subject import Subject
from cat_reid.models.types import EvaluationResult, Identity, PipelineResult, Tracklet
from cat_reid.repositories.artifact_store import ArtifactStore
from cat_reid.repositories.templates import load_template
from cat_reid.services.palette import identity_label, identity_rgb
from cat_reid.services.pipeline import RunOutput

F1_SUCCESS_THRESHOLD = 0.9
BROWSER_VIDEO_SUFFIX = ".webm"


def nearest_other_similarity(
    tracklets: Sequence[Tracklet], assignments: Mapping[str, int]
) -> dict[str, float | None]:
    """Highest cosine similarity from each tracklet to a different identity."""
    if not tracklets:
        return {}
    embeddings = np.stack([t.embedding for t in tracklets])
    similarity = embeddings @ embeddings.T
    labels = np.array([assignments[t.key] for t in tracklets])
    nearest: dict[str, float | None] = {}
    for index, tracklet in enumerate(tracklets):
        others = similarity[index][labels != labels[index]]
        nearest[tracklet.key] = float(others.max()) if others.size else None
    return nearest


def _kv_rows(rows: Sequence[tuple[str, str]]) -> str:
    return "".join(f"<dt>{escape(k)}</dt><dd>{escape(v)}</dd>" for k, v in rows)


def _input_badge(result: PipelineResult) -> str:
    if result.is_synthetic_input:
        return (
            '<span class="badge" data-status="warning">'
            "Synthetic test video with ground truth. Not real shelter footage.</span>"
        )
    return '<span class="badge" data-status="neutral">Real footage. No ground truth.</span>'


def _evaluation_card(evaluation: EvaluationResult | None, subject: Subject) -> str:
    if evaluation is None:
        return ""
    passed = evaluation.pairwise_f1 >= F1_SUCCESS_THRESHOLD
    status, text = ("success", "Matches ground truth") if passed else ("warning", "Partial match")
    rows = _kv_rows(
        [
            (f"True {subject.plural}", str(evaluation.true_identity_count)),
            (f"Predicted {subject.plural}", str(evaluation.predicted_identity_count)),
            ("Pairwise precision", f"{evaluation.pairwise_precision:.3f}"),
            ("Pairwise recall", f"{evaluation.pairwise_recall:.3f}"),
            ("Pairwise F1", f"{evaluation.pairwise_f1:.3f}"),
            ("Labelled tracklets", str(evaluation.labelled_tracklets)),
        ]
    )
    return (
        '<section class="card"><h2>Evaluation</h2>'
        f'<p><span class="badge" data-status="{status}">{text}</span></p>'
        f'<dl class="kv">{rows}</dl></section>'
    )


def _video_block(video_name: str) -> str:
    if video_name.endswith(BROWSER_VIDEO_SUFFIX):
        return (
            f'<video controls preload="metadata" src="{escape(video_name)}">'
            f"Your browser cannot play this file. Open {escape(video_name)} in a video player.</video>"
        )
    return (
        f'<p class="empty">This OpenCV build wrote {escape(video_name)} with the mp4v codec, '
        "which browsers do not play. Open the file in a desktop video player.</p>"
    )


def _identity_block(
    identity: Identity,
    by_key: Mapping[str, Tracklet],
    crop_paths: Mapping[str, str],
    subject: Subject,
) -> str:
    red, green, blue = identity_rgb(identity.identity_id)
    figures = "".join(
        f'<figure><img src="{escape(crop_paths[key])}" alt="{escape(key)}" loading="lazy">'
        f"<figcaption>{by_key[key].start_s:.1f}s to {by_key[key].end_s:.1f}s</figcaption></figure>"
        for key in identity.tracklet_keys
        if key in crop_paths
    )
    appearances = len(identity.tracklet_keys)
    with_face = sum(1 for key in identity.tracklet_keys if by_key[key].face_count > 0)
    face_note = f", {with_face} with a face" if with_face else ""
    return (
        f'<div class="identity" style="--id-colour: rgb({red}, {green}, {blue})">'
        f'<div class="identity-head"><span class="chip"><i></i>{identity_label(identity.identity_id, subject.title)}</span>'
        f'<span class="meta">{appearances} appearance{"s" if appearances != 1 else ""}{face_note}, '
        f"{identity.total_seconds:.1f}s on screen</span></div>"
        f'<div class="thumbs">{figures}</div></div>'
    )


UNCERTAIN_LABEL = "Uncertain"


def _uncertain_ids(result: PipelineResult) -> set[int]:
    return {identity.identity_id for identity in result.uncertain_identities}


def _uncertain_block(
    result: PipelineResult, by_key: Mapping[str, Tracklet], crop_paths: Mapping[str, str]
) -> str:
    """Collapsed list of the groups that no face vouches for."""
    if not result.uncertain_identities:
        return ""
    figures = "".join(
        f'<figure><img src="{escape(crop_paths[key])}" alt="{escape(key)}" loading="lazy">'
        f"<figcaption>{by_key[key].start_s:.1f}s</figcaption></figure>"
        for identity in result.uncertain_identities
        for key in identity.tracklet_keys
        if key in crop_paths
    )
    count = sum(len(i.tracklet_keys) for i in result.uncertain_identities)
    return (
        '<details class="uncertain"><summary>'
        f"{count} uncertain appearance{'s' if count != 1 else ''}, not counted</summary>"
        '<p class="note">No face was seen in these, and none of the people above was a clear '
        "match by appearance and by who else was in the frame. They are people seen only "
        "from behind, or false detections.</p>"
        f'<div class="thumbs">{figures}</div></details>'
    )


def _tracklet_table(result: PipelineResult, subject: Subject) -> str:
    if not result.tracklets:
        return '<p class="empty">No tracklets were kept.</p>'
    nearest = nearest_other_similarity(result.tracklets, result.assignments)
    uncertain = _uncertain_ids(result)

    def label(key: str) -> str:
        identity_id = result.assignments[key]
        return (
            UNCERTAIN_LABEL
            if identity_id in uncertain
            else identity_label(identity_id, subject.title)
        )

    rows = "".join(
        f"<tr><td>{escape(t.key)}</td><td>{label(t.key)}</td>"
        f'<td class="num">{t.shot_index + 1}</td><td class="num">{t.start_s:.1f}</td>'
        f'<td class="num">{t.end_s:.1f}</td><td class="num">{t.detection_count}</td>'
        f'<td class="num">{t.face_count}</td>'
        f'<td class="num">{_format_similarity(nearest[t.key])}</td></tr>'
        for t in result.tracklets
    )
    head = (
        '<tr><th>Tracklet</th><th>Identity</th><th class="num">Shot</th><th class="num">Start s</th>'
        '<th class="num">End s</th><th class="num">Detections</th><th class="num">Faces</th>'
        '<th class="num">'
        f"Nearest other {escape(subject.singular)}</th></tr>"
    )
    return (
        f'<div class="table-wrap"><table><thead>{head}</thead><tbody>{rows}</tbody></table></div>'
    )


def _format_similarity(value: float | None) -> str:
    return "none" if value is None else f"{value:.3f}"


def _headline(result: PipelineResult, subject: Subject) -> tuple[str, str, str]:
    count = len(result.identities)
    if count == 0:
        return (
            f"No {subject.plural} detected",
            "Lower the detection confidence or check the input video.",
            "Review video",
        )
    uncertain = sum(len(i.tracklet_keys) for i in result.uncertain_identities)
    uncertain_note = f", {uncertain} uncertain and not counted" if uncertain else ""
    sub = (
        f"{len(result.tracklets)} appearances{uncertain_note}, across {result.shot_count} "
        f"shots, {result.processed_frames} frames analysed"
    )
    return f"{subject.count(count)} identified", sub, "Play annotated video"


def build_report_html(
    result: PipelineResult,
    config: PipelineConfig,
    crop_paths: Mapping[str, str],
    video_name: str,
    template: str,
    tokens: str,
) -> str:
    by_key = {t.key: t for t in result.tracklets}
    subject = config.subject
    headline, subline, action = _headline(result, subject)
    identities = "".join(_identity_block(i, by_key, crop_paths, subject) for i in result.identities)
    empty_gallery = f'<p class="empty">No {escape(subject.plural)} were detected in this video.</p>'
    video = result.video
    return Template(template).substitute(
        tokens=tokens,
        subject_title=escape(subject.title),
        subject_singular=escape(subject.singular),
        input_badge=_input_badge(result),
        headline=escape(headline),
        subline=escape(subline),
        primary_action=escape(action),
        input_rows=_kv_rows(
            [
                ("File", video.path),
                ("Frame rate", f"{video.fps:.2f} fps"),
                ("Resolution", f"{video.width} x {video.height}"),
                ("Shots", str(result.shot_count)),
                ("Discarded short tracks", str(result.discarded_tracklets)),
            ]
        ),
        config_rows=_kv_rows([(k, str(v)) for k, v in asdict(config).items()]),
        evaluation_card=_evaluation_card(result.evaluation, subject),
        video_block=_video_block(video_name),
        identity_blocks=(identities or empty_gallery)
        + _uncertain_block(result, by_key, crop_paths),
        tracklet_table=_tracklet_table(result, subject),
    )


def build_report_json(
    result: PipelineResult, config: PipelineConfig, crop_paths: Mapping[str, str]
) -> str:
    nearest = nearest_other_similarity(result.tracklets, result.assignments)
    payload = {
        "video": asdict(result.video),
        "config": asdict(config),
        "processed_frames": result.processed_frames,
        "shot_count": result.shot_count,
        "identities": [asdict(i) for i in result.identities],
        "uncertain_identities": [asdict(i) for i in result.uncertain_identities],
        "tracklets": [
            {
                "key": t.key,
                "identity_id": result.assignments[t.key],
                "shot_index": t.shot_index,
                "start_s": round(t.start_s, 3),
                "end_s": round(t.end_s, 3),
                "detection_count": t.detection_count,
                "face_count": t.face_count,
                "nearest_other_similarity": nearest[t.key],
                "thumbnail": crop_paths.get(t.key),
            }
            for t in result.tracklets
        ],
        "evaluation": asdict(result.evaluation) if result.evaluation else None,
    }
    return json.dumps(payload, indent=2)


def write_report(run: RunOutput, config: PipelineConfig, store: ArtifactStore) -> Path:
    """Write thumbnails, ``report.json`` and ``report.html``. Return the HTML path."""
    crop_paths = {key: store.save_crop(key, image) for key, image in run.thumbnails.items()}
    store.save_text("report.json", build_report_json(run.result, config, crop_paths))
    html = build_report_html(
        run.result,
        config,
        crop_paths,
        run.annotated_video.name,
        load_template("report.html"),
        load_template("tokens.css"),
    )
    return store.save_text("report.html", html)
