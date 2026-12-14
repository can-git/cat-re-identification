from __future__ import annotations

import numpy as np
import pytest

from cat_reid.models.types import GroundTruth, GroundTruthSegment, Tracklet
from cat_reid.services.evaluation import evaluate, label_for_tracklet

SEGMENTS = (
    GroundTruthSegment(0.0, 10.0, "a"),
    GroundTruthSegment(10.0, 20.0, "b"),
    GroundTruthSegment(20.0, 30.0, "a"),
)


def _tracklet(key: str, start_s: float, end_s: float) -> Tracklet:
    return Tracklet(
        key=key,
        shot_index=0,
        first_frame=0,
        last_frame=1,
        start_s=start_s,
        end_s=end_s,
        detection_count=2,
        frame_indices=frozenset({0, 1}),
        embedding=np.zeros(2, np.float32),
    )


def test_label_uses_tracklet_midpoint() -> None:
    assert label_for_tracklet(_tracklet("x", 8.0, 14.0), SEGMENTS) == "b"
    assert label_for_tracklet(_tracklet("y", 31.0, 33.0), SEGMENTS) is None


def test_perfect_assignment_scores_one() -> None:
    tracklets = [_tracklet("t1", 1, 9), _tracklet("t2", 11, 19), _tracklet("t3", 21, 29)]

    result = evaluate(tracklets, {"t1": 0, "t2": 1, "t3": 0}, GroundTruth(SEGMENTS))

    assert result.pairwise_f1 == 1.0
    assert result.true_identity_count == 2
    assert result.predicted_identity_count == 2


def test_missed_reidentification_scores_zero_recall() -> None:
    tracklets = [_tracklet("t1", 1, 9), _tracklet("t2", 11, 19), _tracklet("t3", 21, 29)]

    result = evaluate(tracklets, {"t1": 0, "t2": 1, "t3": 2}, GroundTruth(SEGMENTS))

    assert result.pairwise_recall == 0.0
    assert result.predicted_identity_count == 3


def test_wrong_merge_lowers_precision() -> None:
    tracklets = [_tracklet("t1", 1, 9), _tracklet("t2", 11, 19), _tracklet("t3", 21, 29)]

    result = evaluate(tracklets, {"t1": 0, "t2": 0, "t3": 0}, GroundTruth(SEGMENTS))

    assert result.pairwise_recall == 1.0
    assert result.pairwise_precision == pytest.approx(1 / 3)


def test_hand_labels_win_over_the_timeline() -> None:
    tracklets = [_tracklet("t1", 1.0, 2.0), _tracklet("t2", 11.0, 12.0)]
    truth = GroundTruth(SEGMENTS, {"t2": "a"})

    result = evaluate(tracklets, {"t1": 0, "t2": 0}, truth)

    assert result.pairwise_f1 == pytest.approx(1.0)
    assert result.true_identity_count == 1


def test_tracklets_without_a_label_are_left_out() -> None:
    tracklets = [_tracklet("t1", 1.0, 2.0), _tracklet("t2", 11.0, 12.0)]

    result = evaluate(tracklets, {"t1": 0, "t2": 1}, GroundTruth(tracklet_labels={"t1": "a"}))

    assert result.labelled_tracklets == 1
