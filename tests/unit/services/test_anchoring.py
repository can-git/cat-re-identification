from __future__ import annotations

import dataclasses

import numpy as np

from cat_reid.models.types import Tracklet
from cat_reid.services.anchoring import (
    AnchorRule,
    Resolution,
    anchor_to_faces,
    order_by_first_seen,
)
from cat_reid.services.identity import co_occurrence_matrix

RULE = AnchorRule(min_similarity=0.5, min_margin=0.05, window_s=30.0)


def _unit(*values: float) -> np.ndarray:
    vector = np.array(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def _tracklet(
    key: str, frames: range, body: np.ndarray, face: bool, start_s: float | None = None
) -> Tracklet:
    start = float(frames.start) if start_s is None else start_s
    return Tracklet(
        key=key,
        shot_index=0,
        first_frame=frames.start,
        last_frame=frames.stop - 1,
        start_s=start,
        end_s=start + len(frames) - 1,
        detection_count=len(frames),
        frame_indices=frozenset(frames),
        embedding=body,
        face_embedding=_unit(1, 0) if face else None,
        face_count=1 if face else 0,
    )


def _anchor(tracklets: list[Tracklet], labels: list[int]) -> Resolution:
    return anchor_to_faces(tracklets, labels, co_occurrence_matrix(tracklets), RULE)


def test_person_seen_from_behind_joins_the_face_identity_they_resemble() -> None:
    a = _tracklet("a", range(5), _unit(1, 0, 0), face=True)
    b = _tracklet("b", range(5), _unit(0, 1, 0), face=True)
    back = _tracklet("back", range(10, 15), _unit(0.9, 0.1, 0.4), face=False)

    resolution = _anchor([a, b, back], [0, 1, 2])

    assert resolution.labels[2] == 0
    assert resolution.uncertain == frozenset()


def test_someone_visible_in_the_same_frame_is_ruled_out() -> None:
    # The back looks most like a, but a is on screen at the same time.
    a = _tracklet("a", range(20), _unit(1, 0, 0), face=True)
    b = _tracklet("b", range(30, 35), _unit(0.6, 0.8, 0), face=True)
    back = _tracklet("back", range(10, 15), _unit(0.9, 0.3, 0), face=False)

    resolution = _anchor([a, b, back], [0, 1, 2])

    assert resolution.labels[2] == 1


def test_two_equally_likely_people_leave_it_uncertain() -> None:
    a = _tracklet("a", range(5), _unit(1, 0, 0), face=True)
    b = _tracklet("b", range(5, 10), _unit(0, 1, 0), face=True)
    back = _tracklet("back", range(20, 25), _unit(1, 1, 0.2), face=False)

    resolution = _anchor([a, b, back], [0, 1, 2])

    assert resolution.uncertain == frozenset({2})
    assert resolution.labels[2] == 2


def test_candidates_seen_long_before_are_not_considered() -> None:
    a = _tracklet("a", range(5), _unit(1, 0, 0), face=True)
    back = _tracklet("back", range(100, 105), _unit(1, 0.1, 0), face=False)

    assert _anchor([a, back], [0, 1]).uncertain == frozenset({1})


def test_two_backs_in_one_frame_never_land_on_the_same_person() -> None:
    a = _tracklet("a", range(5), _unit(1, 0, 0), face=True)
    first = _tracklet("first", range(10, 15), _unit(1, 0.05, 0), face=False)
    second = _tracklet("second", range(10, 15), _unit(1, 0.2, 0), face=False)

    resolution = _anchor([a, first, second], [0, 1, 2])

    assert resolution.labels[1] == 0
    assert resolution.uncertain == frozenset({2})


def test_without_any_face_nothing_changes() -> None:
    first = _tracklet("x", range(5), _unit(1, 0), face=False)
    second = _tracklet("y", range(10, 15), _unit(0, 1), face=False)

    resolution = _anchor([first, second], [0, 1])

    assert resolution.labels == [0, 1] and resolution.uncertain == frozenset()


def test_confirmed_identities_come_first_in_order_of_appearance() -> None:
    late = _tracklet("late", range(50, 55), _unit(1, 0), face=True)
    early = _tracklet("early", range(10, 15), _unit(0, 1), face=True)
    unsure = _tracklet("unsure", range(5), _unit(1, 1), face=False)

    labels, confirmed = order_by_first_seen(
        [late, early, unsure], Resolution([7, 3, 9], frozenset({2}))
    )

    assert labels == [1, 0, 2]
    assert confirmed == 2


def test_appearance_is_preferred_over_the_body_embedding() -> None:
    # By body the back looks like a, by background-free appearance like b.
    a = _tracklet("a", range(5), _unit(1, 0, 0), face=True)
    b = _tracklet("b", range(5, 10), _unit(0, 1, 0), face=True)
    back = _tracklet("back", range(20, 25), _unit(1, 0, 0), face=False)
    a = dataclasses.replace(a, appearance=_unit(1, 0, 0))
    b = dataclasses.replace(b, appearance=_unit(0, 0, 1))
    back = dataclasses.replace(back, appearance=_unit(0, 0.1, 1))

    assert _anchor([a, b, back], [0, 1, 2]).labels[2] == 1
