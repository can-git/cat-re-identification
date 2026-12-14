from __future__ import annotations

import numpy as np

from cat_reid.models.types import Tracklet
from cat_reid.services.identity import (
    MergeRule,
    build_identities,
    cluster_embeddings,
    cluster_tracklets,
    co_occurrence_matrix,
    stable_relabel,
)


def _unit(*values: float) -> np.ndarray:
    vector = np.array(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def _tracklet(key: str, frames: range, start_s: float = 0.0, end_s: float = 1.0) -> Tracklet:
    return Tracklet(
        key=key,
        shot_index=0,
        first_frame=frames.start,
        last_frame=frames.stop - 1,
        start_s=start_s,
        end_s=end_s,
        detection_count=len(frames),
        frame_indices=frozenset(frames),
        embedding=_unit(1.0, 0.0),
    )


def test_similar_rows_merge_and_dissimilar_rows_stay_apart() -> None:
    embeddings = np.stack([_unit(1, 0), _unit(0, 1), _unit(0.98, 0.05), _unit(0.02, 1)])
    conflicts = np.zeros((4, 4), dtype=bool)

    labels = cluster_embeddings(embeddings, conflicts, min_similarity=0.9)

    assert labels == [0, 1, 0, 1]


def test_co_occurring_tracklets_are_never_merged() -> None:
    embeddings = np.stack([_unit(1, 0), _unit(1, 0.01)])
    conflicts = np.array([[False, True], [True, False]])

    labels = cluster_embeddings(embeddings, conflicts, min_similarity=0.5)

    assert labels == [0, 1]


def test_conflict_is_inherited_after_merge() -> None:
    # Rows 0 and 1 are the closest pair and merge first. Row 2 conflicts with
    # row 0, so it must not join the merged cluster through row 1.
    embeddings = np.stack([_unit(1, 0), _unit(1, 0.001), _unit(1, 0.03)])
    conflicts = np.zeros((3, 3), dtype=bool)
    conflicts[0, 2] = conflicts[2, 0] = True

    labels = cluster_embeddings(embeddings, conflicts, min_similarity=0.5)

    assert labels[0] == labels[1]
    assert labels[2] != labels[0]


def test_empty_input_returns_no_labels() -> None:
    assert cluster_embeddings(np.zeros((0, 2), np.float32), np.zeros((0, 0), bool), 0.5) == []


def test_co_occurrence_detects_shared_frames() -> None:
    tracklets = [
        _tracklet("a", range(10)),
        _tracklet("b", range(5, 15)),
        _tracklet("c", range(20, 30)),
    ]

    conflicts = co_occurrence_matrix(tracklets)

    assert conflicts[0, 1] and conflicts[1, 0]
    assert not conflicts[0, 2] and not conflicts[1, 2]


def test_build_identities_groups_keys_and_sums_time() -> None:
    tracklets = [
        _tracklet("a", range(2), 0.0, 2.0),
        _tracklet("b", range(5, 7), 5.0, 6.5),
        _tracklet("c", range(9, 11), 9.0, 10.0),
    ]

    identities = build_identities(tracklets, [0, 1, 0])

    assert identities[0].tracklet_keys == ("a", "c")
    assert identities[0].total_seconds == 3.0
    assert identities[1].tracklet_keys == ("b",)


def test_stable_relabel_keeps_ids_shown_before() -> None:
    previous = {"a": 7, "b": 7, "c": 3}

    assignment, next_id = stable_relabel(previous, [["c"], ["a", "b", "d"]], next_id=8)

    assert assignment == {"a": 7, "b": 7, "d": 7, "c": 3}
    assert next_id == 8


def test_stable_relabel_gives_split_cluster_a_new_id() -> None:
    previous = {"a": 1, "b": 1, "c": 1}

    assignment, next_id = stable_relabel(previous, [["a", "b"], ["c"]], next_id=2)

    assert assignment["a"] == assignment["b"] == 1
    assert assignment["c"] == 2
    assert next_id == 3


def _person(key: str, frame: int, body: np.ndarray, face: np.ndarray | None) -> Tracklet:
    return Tracklet(
        key=key,
        shot_index=0,
        first_frame=frame,
        last_frame=frame,
        start_s=float(frame),
        end_s=float(frame),
        detection_count=1,
        frame_indices=frozenset({frame}),
        embedding=body,
        face_embedding=face,
        face_count=0 if face is None else 1,
    )


RULE = MergeRule(body_threshold=0.65, face_threshold=0.4, face_conflict_below=0.2, use_faces=True)


def test_same_face_merges_a_close_up_and_a_wide_shot() -> None:
    # The body embeddings differ, as for a close-up against a wide shot.
    close_up = _person("a", 0, _unit(1, 0), _unit(1, 0.1))
    wide = _person("b", 1, _unit(0, 1), _unit(1, 0.2))

    labels = cluster_tracklets([close_up, wide], RULE)

    assert labels[0] == labels[1]


def test_different_faces_stay_apart_despite_similar_clothes() -> None:
    first = _person("a", 0, _unit(1, 0), _unit(1, 0))
    second = _person("b", 1, _unit(1, 0.01), _unit(0, 1))

    assert cluster_tracklets([first, second], RULE) == [0, 1]


def test_clearly_different_faces_block_a_merge_through_a_faceless_tracklet() -> None:
    # c has no face and looks like both, but a and c merging first must not
    # let b join, because a and b have clearly different faces.
    a = _person("a", 0, _unit(1, 0), _unit(1, 0))
    b = _person("b", 1, _unit(1, 0.02), _unit(0, 1))
    c = _person("c", 2, _unit(1, 0.01), None)

    labels = cluster_tracklets([a, b, c], RULE)

    assert labels[0] != labels[1]


def test_without_faces_the_body_decides() -> None:
    first = _person("a", 0, _unit(1, 0), None)
    second = _person("b", 1, _unit(1, 0.05), None)

    assert cluster_tracklets([first, second], RULE) == [0, 0]


def test_faces_are_ignored_when_the_rule_disables_them() -> None:
    rule = MergeRule(0.65, 0.4, 0.2, use_faces=False)
    first = _person("a", 0, _unit(1, 0), _unit(1, 0))
    second = _person("b", 1, _unit(1, 0.01), _unit(0, 1))

    assert cluster_tracklets([first, second], rule) == [0, 0]


def test_matching_faces_override_a_shared_frame() -> None:
    # A tight box and a wider box around the same person share frame 0.
    tight = _person("a", 0, _unit(1, 0), _unit(1, 0))
    wide = _person("b", 0, _unit(0, 1), _unit(1, 0.05))
    rule = MergeRule(0.65, 0.4, 0.2, use_faces=True, face_same_above=0.6)

    labels = cluster_tracklets([tight, wide], rule)

    assert labels[0] == labels[1]


def test_shared_frame_still_separates_faces_below_the_override() -> None:
    first = _person("a", 0, _unit(1, 0), _unit(1, 0))
    second = _person("b", 0, _unit(1, 0), _unit(1, 0.9))
    rule = MergeRule(0.65, 0.4, 0.2, use_faces=True, face_same_above=0.9)

    assert cluster_tracklets([first, second], rule) == [0, 1]


def test_a_faceless_tracklet_does_not_join_a_face_by_body_alone() -> None:
    with_face = _person("a", 0, _unit(1, 0), _unit(1, 0))
    faceless = _person("b", 1, _unit(1, 0.01), None)

    assert cluster_tracklets([with_face, faceless], RULE) == [0, 1]
