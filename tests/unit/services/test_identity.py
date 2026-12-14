from __future__ import annotations

import numpy as np

from cat_reid.models.types import Tracklet
from cat_reid.services.identity import (
    build_identities,
    cluster_embeddings,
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
