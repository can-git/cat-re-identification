"""Scores identity assignments against a ground truth timeline."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import combinations

from cat_reid.models.types import EvaluationResult, GroundTruth, GroundTruthSegment, Tracklet


def label_for_tracklet(tracklet: Tracklet, segments: Sequence[GroundTruthSegment]) -> str | None:
    """The segment label covering the tracklet midpoint, or None when uncovered."""
    midpoint = (tracklet.start_s + tracklet.end_s) / 2.0
    for segment in segments:
        if segment.start_s <= midpoint < segment.end_s:
            return segment.label
    return None


def truth_label(tracklet: Tracklet, truth: GroundTruth) -> str | None:
    """The hand-written label of the tracklet, else the timeline label, else None."""
    label = truth.tracklet_labels.get(tracklet.key)
    return label if label is not None else label_for_tracklet(tracklet, truth.segments)


def _safe_ratio(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def evaluate(
    tracklets: Sequence[Tracklet],
    assignments: Mapping[str, int],
    truth: GroundTruth,
) -> EvaluationResult:
    """Pairwise precision and recall over every pair of labelled tracklets.

    A pair counts as positive when both tracklets got the same identity.
    It is a true positive when both also carry the same ground truth label.
    """
    labelled = [
        (label, assignments[t.key])
        for t in tracklets
        if (label := truth_label(t, truth)) is not None
    ]
    true_positive = predicted_positive = actual_positive = 0
    for (true_a, pred_a), (true_b, pred_b) in combinations(labelled, 2):
        same_truth = true_a == true_b
        same_prediction = pred_a == pred_b
        actual_positive += same_truth
        predicted_positive += same_prediction
        true_positive += same_truth and same_prediction
    precision = _safe_ratio(true_positive, predicted_positive)
    recall = _safe_ratio(true_positive, actual_positive)
    f1 = 0.0 if precision + recall == 0.0 else 2 * precision * recall / (precision + recall)
    return EvaluationResult(
        true_identity_count=len(Counter(label for label, _ in labelled)),
        predicted_identity_count=len(Counter(pred for _, pred in labelled)),
        pairwise_precision=precision,
        pairwise_recall=recall,
        pairwise_f1=f1,
        labelled_tracklets=len(labelled),
    )
