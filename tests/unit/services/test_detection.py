from __future__ import annotations

import numpy as np
import pytest

from cat_reid.models.errors import ConfigError
from cat_reid.services.detection import (
    TileGrid,
    merge_boxes,
    resolve_class_ids,
    tile_windows,
    truncated_at_tile_edge,
)


def test_tiles_cover_the_whole_frame() -> None:
    windows = tile_windows(1280, 720, TileGrid(columns=4, rows=3, overlap=0.2))

    assert len(windows) == 12
    assert min(x for x, _, _, _ in windows) == 0
    assert min(y for _, y, _, _ in windows) == 0
    assert max(x + w for x, _, w, _ in windows) == 1280
    assert max(y + h for _, y, _, h in windows) == 720


def test_neighbouring_tiles_overlap() -> None:
    windows = tile_windows(1000, 100, TileGrid(columns=2, rows=1, overlap=0.2))

    (left_x, _, left_w, _), (right_x, _, _, _) = windows
    assert right_x < left_x + left_w


def test_single_tile_is_the_frame() -> None:
    assert tile_windows(640, 480, TileGrid(columns=1, rows=1, overlap=0.2)) == [(0, 0, 640, 480)]


def test_partial_box_inside_full_box_is_merged() -> None:
    # A cat cut by a tile edge: the half box has low IoU but lies inside the full box.
    boxes = np.array([[0, 0, 100, 50], [0, 0, 40, 50]], np.float32)
    scores = np.array([0.8, 0.9], np.float32)
    truncated = np.array([False, True])

    assert merge_boxes(boxes, scores, truncated) == [0]


def test_whole_cat_inside_a_pile_box_is_kept() -> None:
    # A box around three cats must not delete the uncut box of one of them.
    boxes = np.array([[0, 0, 200, 100], [10, 10, 60, 60]], np.float32)
    scores = np.array([0.9, 0.6], np.float32)
    truncated = np.array([False, False])

    assert merge_boxes(boxes, scores, truncated) == [0, 1]


def test_truncation_ignores_frame_borders() -> None:
    boxes = np.array([[0, 5, 30, 40], [50, 5, 100, 40], [40, 5, 60, 40]], np.float32)

    left_tile = truncated_at_tile_edge(boxes, (0, 0, 100, 100), (300, 100))
    middle_tile = truncated_at_tile_edge(boxes, (100, 0, 100, 100), (300, 100))

    assert left_tile.tolist() == [False, True, False]
    assert middle_tile.tolist() == [True, True, False]


def test_separate_cats_are_kept() -> None:
    boxes = np.array([[0, 0, 50, 50], [60, 0, 110, 50], [0, 0, 52, 49]], np.float32)
    scores = np.array([0.5, 0.7, 0.9], np.float32)

    assert merge_boxes(boxes, scores, np.zeros(3, dtype=bool)) == [2, 1]


def test_class_names_resolve_to_model_ids() -> None:
    names = {0: "person", 15: "cat", 16: "dog", 77: "teddy bear"}

    assert resolve_class_ids(names, ["cat", "dog"]) == [15, 16]
    assert resolve_class_ids(names, ["teddy bear"]) == [77]


def test_unknown_class_name_raises_config_error() -> None:
    with pytest.raises(ConfigError, match="kitten"):
        resolve_class_ids({15: "cat"}, ["kitten"])
