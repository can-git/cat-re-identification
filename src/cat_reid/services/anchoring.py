"""Faces as anchors: names people seen without a face by elimination and likeness.

A viewer who saw someone's face knows that person from behind too. They ask
which of the people around at the time it can be, rule out everyone visible
elsewhere in the same frame, and pick the one who looks most alike. This
module does the same after clustering. Identities with a face are the
candidates. A tracklet without a face joins the candidate whose appearance is
closest, among those seen nearby in time and not visible in the same frame,
but only when that candidate is clearly ahead of the next one. Everything
else stays uncertain. See docs/design-decisions.md, DR-0012.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from cat_reid.models.config import PipelineConfig
from cat_reid.models.types import Tracklet
from cat_reid.services.identity import (
    BoolMatrix,
    MergeRule,
    cluster_tracklets,
    co_occurrence_matrix,
)


@dataclass(frozen=True)
class AnchorRule:
    min_similarity: float
    min_margin: float
    window_s: float

    @classmethod
    def from_config(cls, config: PipelineConfig) -> AnchorRule:
        return cls(config.anchor_min_similarity, config.anchor_min_margin, config.anchor_window_s)


@dataclass(frozen=True)
class Resolution:
    """Identity label per tracklet, and the tracklets no face vouches for."""

    labels: list[int]
    uncertain: frozenset[int]


def _time_gap(a: Tracklet, b: Tracklet) -> float:
    return max(0.0, max(a.start_s, b.start_s) - min(a.end_s, b.end_s))


def _candidates(
    index: int,
    tracklets: Sequence[Tracklet],
    labels: Sequence[int],
    anchors: set[int],
    similarity: np.ndarray,
    conflicts: BoolMatrix,
    window_s: float,
) -> dict[int, float]:
    """Best appearance similarity to each anchor identity that could be this tracklet."""
    best: dict[int, float] = {}
    excluded: set[int] = set()
    for other, label in enumerate(labels):
        if label not in anchors or other == index:
            continue
        if conflicts[index, other]:
            excluded.add(label)
            continue
        if _time_gap(tracklets[index], tracklets[other]) > window_s:
            continue
        best[label] = max(best.get(label, -1.0), float(similarity[index, other]))
    return {label: score for label, score in best.items() if label not in excluded}


def _confidence(scores: dict[int, float], rule: AnchorRule) -> tuple[int, float] | None:
    """The winning anchor and its lead over the runner-up, if it wins clearly."""
    if not scores:
        return None
    ranked = sorted(scores.items(), key=lambda item: -item[1])
    label, top = ranked[0]
    runner_up = ranked[1][1] if len(ranked) > 1 else rule.min_similarity - rule.min_margin
    lead = top - runner_up
    if top < rule.min_similarity or lead < rule.min_margin:
        return None
    return label, lead


def anchor_to_faces(
    tracklets: Sequence[Tracklet], labels: Sequence[int], conflicts: BoolMatrix, rule: AnchorRule
) -> Resolution:
    """Move faceless tracklets onto face identities where elimination and likeness agree.

    The most clear-cut tracklet goes first, and it then counts as a member
    of its new identity, so two people seen from behind in one frame never
    land on the same person.
    """
    new_labels = list(labels)
    anchors = {labels[i] for i, t in enumerate(tracklets) if t.face_embedding is not None}
    open_tracklets = {i for i, label in enumerate(labels) if label not in anchors}
    if not anchors:
        return Resolution(new_labels, frozenset())
    looks = [t.appearance if t.appearance is not None else t.embedding for t in tracklets]
    rows = np.stack(looks).astype(np.float64)
    similarity = rows @ rows.T
    while open_tracklets:
        decisions = []
        for index in open_tracklets:
            scores = _candidates(
                index, tracklets, new_labels, anchors, similarity, conflicts, rule.window_s
            )
            decision = _confidence(scores, rule)
            if decision is not None:
                decisions.append((decision[1], index, decision[0]))
        if not decisions:
            break
        _, index, label = max(decisions)
        new_labels[index] = label
        open_tracklets.discard(index)
    return Resolution(new_labels, frozenset(open_tracklets))


def resolve_identities(tracklets: Sequence[Tracklet], config: PipelineConfig) -> Resolution:
    """Cluster, then anchor faceless people to faces. Without faces nothing is uncertain."""
    labels = cluster_tracklets(tracklets, MergeRule.from_config(config))
    if not config.faces_enabled or not tracklets:
        return Resolution(labels, frozenset())
    conflicts = co_occurrence_matrix(tracklets)
    return anchor_to_faces(tracklets, labels, conflicts, AnchorRule.from_config(config))


def order_by_first_seen(
    tracklets: Sequence[Tracklet], resolution: Resolution
) -> tuple[list[int], int]:
    """Renumber identities 0.. by first appearance, confirmed ones before uncertain ones.

    Returns the new labels and the number of confirmed identities. A label
    at or above that number belongs to an uncertain group.
    """
    uncertain_labels = {resolution.labels[i] for i in resolution.uncertain}
    confirmed_labels = set(resolution.labels) - uncertain_labels
    first_seen: dict[int, float] = {}
    for tracklet, label in zip(tracklets, resolution.labels, strict=True):
        first_seen[label] = min(first_seen.get(label, tracklet.start_s), tracklet.start_s)
    confirmed = sorted(confirmed_labels, key=lambda label: (first_seen[label], label))
    uncertain = sorted(uncertain_labels, key=lambda label: (first_seen[label], label))
    mapping = {label: n for n, label in enumerate([*confirmed, *uncertain])}
    return [mapping[label] for label in resolution.labels], len(confirmed)
