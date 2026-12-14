"""Groups tracklets into global identities.

Average-linkage agglomerative clustering on cosine similarity, with a
cannot-link constraint: two tracklets visible in the same frame are two
different cats and are never merged. See docs/design-decisions.md, DR-0003.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from cat_reid.models.types import FloatArray, Identity, Tracklet

BoolMatrix = NDArray[np.bool_]


def co_occurrence_matrix(tracklets: Sequence[Tracklet]) -> BoolMatrix:
    """True where two tracklets share at least one frame."""
    count = len(tracklets)
    conflicts = np.zeros((count, count), dtype=bool)
    for i in range(count):
        for j in range(i + 1, count):
            if tracklets[i].frame_indices & tracklets[j].frame_indices:
                conflicts[i, j] = conflicts[j, i] = True
    return conflicts


def cluster_embeddings(
    embeddings: FloatArray, conflicts: BoolMatrix, min_similarity: float
) -> list[int]:
    """Return a cluster label per row of ``embeddings``.

    Rows must be L2-normalised. Labels are renumbered 0..k-1 in order of the
    first row that belongs to each cluster.
    """
    count = embeddings.shape[0]
    if count == 0:
        return []
    similarity_sums = (embeddings @ embeddings.T).astype(np.float64)
    blocked = conflicts.copy()
    sizes = np.ones(count, dtype=np.float64)
    active = np.ones(count, dtype=bool)
    owner = np.arange(count)
    while True:
        pair = _best_pair(similarity_sums, sizes, blocked, active, min_similarity)
        if pair is None:
            break
        keep, absorb = pair
        similarity_sums[keep, :] += similarity_sums[absorb, :]
        similarity_sums[:, keep] += similarity_sums[:, absorb]
        blocked[keep, :] |= blocked[absorb, :]
        blocked[:, keep] |= blocked[:, absorb]
        sizes[keep] += sizes[absorb]
        active[absorb] = False
        owner[owner == absorb] = keep
    return _renumber(owner)


def _best_pair(
    similarity_sums: NDArray[np.float64],
    sizes: NDArray[np.float64],
    blocked: BoolMatrix,
    active: BoolMatrix,
    min_similarity: float,
) -> tuple[int, int] | None:
    average = similarity_sums / np.outer(sizes, sizes)
    invalid = blocked | ~np.outer(active, active) | np.eye(len(sizes), dtype=bool)
    average[invalid] = -np.inf
    flat_index = int(np.argmax(average))
    row, column = divmod(flat_index, average.shape[1])
    if average[row, column] < min_similarity:
        return None
    return min(row, column), max(row, column)


def _renumber(owner: NDArray[np.int_]) -> list[int]:
    mapping: dict[int, int] = {}
    for value in owner.tolist():
        mapping.setdefault(value, len(mapping))
    return [mapping[value] for value in owner.tolist()]


def build_identities(tracklets: Sequence[Tracklet], labels: Sequence[int]) -> tuple[Identity, ...]:
    grouped: dict[int, list[Tracklet]] = {}
    for tracklet, label in zip(tracklets, labels, strict=True):
        grouped.setdefault(label, []).append(tracklet)
    return tuple(
        Identity(
            identity_id=label,
            tracklet_keys=tuple(t.key for t in members),
            total_seconds=sum(t.end_s - t.start_s for t in members),
        )
        for label, members in sorted(grouped.items())
    )


def stable_relabel(
    previous: Mapping[str, int], clusters: Sequence[Sequence[str]], next_id: int
) -> tuple[dict[str, int], int]:
    """Map fresh clusters onto the identity ids shown so far.

    Live mode re-clusters every few frames, and cluster numbers change each
    time. Each cluster takes the old id held by most of its members, larger
    clusters choosing first, and an old id is reused at most once. Clusters
    with no previous id get a new one. Returns the mapping and the next free id.
    """
    assignment: dict[str, int] = {}
    taken: set[int] = set()
    for members in sorted(clusters, key=lambda keys: (-len(keys), min(keys))):
        votes = Counter(
            previous[key] for key in members if key in previous and previous[key] not in taken
        )
        if votes:
            identity = votes.most_common(1)[0][0]
        else:
            identity = next_id
            next_id += 1
        taken.add(identity)
        assignment.update({key: identity for key in members})
    return assignment, next_id
