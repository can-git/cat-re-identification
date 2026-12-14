"""Groups tracklets into global identities.

Average-linkage agglomerative clustering on cosine similarity, with a
cannot-link constraint: two tracklets visible in the same frame are two
different cats and are never merged. See docs/design-decisions.md, DR-0003.

For people, a face seen in both tracklets replaces the body similarity, and
clearly different faces add a cannot-link. See DR-0011.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cat_reid.models.config import PipelineConfig
from cat_reid.models.types import FloatArray, Identity, Tracklet

BoolMatrix = NDArray[np.bool_]
ScoreMatrix = NDArray[np.float64]


@dataclass(frozen=True)
class MergeRule:
    """Thresholds that turn similarities into merge scores.

    A score is the similarity minus its threshold, so body and face pairs
    share one scale where zero is the merge boundary.
    """

    body_threshold: float
    face_threshold: float
    face_conflict_below: float
    use_faces: bool
    # Faces this similar are one person even when both tracklets share a
    # frame: one of them is a second, wider box around the same person.
    face_same_above: float = 1.0

    @classmethod
    def from_config(cls, config: PipelineConfig) -> MergeRule:
        return cls(
            body_threshold=config.min_merge_similarity,
            face_threshold=config.face_match_similarity,
            face_conflict_below=config.face_conflict_similarity,
            use_faces=config.faces_enabled,
            face_same_above=config.face_same_person_similarity,
        )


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
    if embeddings.shape[0] == 0:
        return []
    similarity = (embeddings @ embeddings.T).astype(np.float64)
    return cluster_scores(similarity - min_similarity, conflicts)


@dataclass(frozen=True)
class PairEvidence:
    """Merge scores, plus the pairs faces rule out and the pairs faces confirm."""

    scores: ScoreMatrix
    face_differs: BoolMatrix
    face_same: BoolMatrix


def pair_scores(tracklets: Sequence[Tracklet], rule: MergeRule) -> PairEvidence:
    """Merge score for every tracklet pair, and what the faces say about it.

    Where both tracklets have a face embedding the face decides, because it
    does not change with shot size or background. Everywhere else the body
    embedding decides.
    """
    body = np.stack([t.embedding for t in tracklets]).astype(np.float64)
    scores = body @ body.T - rule.body_threshold
    face_differs = np.zeros(scores.shape, dtype=bool)
    face_same = np.zeros(scores.shape, dtype=bool)
    known = [(i, t.face_embedding) for i, t in enumerate(tracklets) if t.face_embedding is not None]
    if rule.use_faces and len(known) >= 2:
        with_face = [i for i, _ in known]
        faces = np.stack([face for _, face in known]).astype(np.float64)
        face_similarity = faces @ faces.T
        index = np.ix_(with_face, with_face)
        scores[index] = face_similarity - rule.face_threshold
        face_differs[index] = face_similarity < rule.face_conflict_below
        face_same[index] = face_similarity >= rule.face_same_above
    return PairEvidence(scores, face_differs, face_same)


def cluster_tracklets(tracklets: Sequence[Tracklet], rule: MergeRule) -> list[int]:
    """Cluster labels for ``tracklets`` under the body, face and co-occurrence rules.

    Sharing a frame forbids a merge unless the faces clearly match. Clearly
    different faces forbid it too. With faces in use, a tracklet without a
    face never joins one with a face here: body likeness alone matched shot
    framing more than people, so ``services.anchoring`` decides those links
    by elimination instead. See DR-0012.
    """
    if not tracklets:
        return []
    evidence = pair_scores(tracklets, rule)
    shared_frame = co_occurrence_matrix(tracklets) & ~evidence.face_same
    forbidden = shared_frame | evidence.face_differs
    if rule.use_faces:
        has_face = np.array([t.face_embedding is not None for t in tracklets])
        if has_face.any():
            forbidden |= np.outer(has_face, ~has_face) | np.outer(~has_face, has_face)
    return cluster_scores(evidence.scores, forbidden)


def cluster_scores(scores: ScoreMatrix, conflicts: BoolMatrix) -> list[int]:
    """Merge the best pair of clusters while their average score is at least zero."""
    count = scores.shape[0]
    if count == 0:
        return []
    similarity_sums = scores.astype(np.float64, copy=True)
    blocked = conflicts.copy()
    sizes = np.ones(count, dtype=np.float64)
    active = np.ones(count, dtype=bool)
    owner = np.arange(count)
    while True:
        pair = _best_pair(similarity_sums, sizes, blocked, active)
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
) -> tuple[int, int] | None:
    average = similarity_sums / np.outer(sizes, sizes)
    invalid = blocked | ~np.outer(active, active) | np.eye(len(sizes), dtype=bool)
    average[invalid] = -np.inf
    flat_index = int(np.argmax(average))
    row, column = divmod(flat_index, average.shape[1])
    if average[row, column] < 0.0:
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
