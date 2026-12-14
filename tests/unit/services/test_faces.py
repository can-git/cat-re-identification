from __future__ import annotations

import numpy as np

from cat_reid.models.types import BoundingBox
from cat_reid.services.faces import (
    MAX_FACES_PER_TRACKLET,
    assign_faces,
    consensus_face,
    face_split_frames,
    is_usable_face,
    keep_face,
)


def _landmarks(nose_x: float) -> np.ndarray:
    # Eyes at x 40 and 60, nose below them, mouth corners below the nose.
    return np.array([[40, 40], [60, 40], [nose_x, 55], [42, 70], [58, 70]], dtype=np.float32)


FACE = BoundingBox(30, 20, 70, 80)


def test_frontal_face_of_enough_size_is_usable() -> None:
    assert is_usable_face(FACE, _landmarks(50), min_side_px=40)


def test_small_face_is_rejected() -> None:
    assert not is_usable_face(FACE, _landmarks(50), min_side_px=41)


def test_profile_face_is_rejected() -> None:
    # Nose 12 px off the eye midpoint with eyes 20 px apart: yaw ratio 0.6.
    assert not is_usable_face(FACE, _landmarks(62), min_side_px=40)


def test_face_goes_to_the_tightest_box_that_contains_it() -> None:
    face = BoundingBox(100, 100, 140, 150)
    wide = BoundingBox(0, 0, 600, 700)
    close = BoundingBox(80, 80, 170, 300)

    assert assign_faces([face], [wide, close]) == {1: 0}


def test_each_box_gets_at_most_one_face_and_each_face_one_box() -> None:
    faces = [BoundingBox(10, 10, 50, 60), BoundingBox(210, 10, 250, 60)]
    people = [BoundingBox(0, 0, 100, 300), BoundingBox(200, 0, 300, 300)]

    assert assign_faces(faces, people) == {0: 0, 1: 1}


def test_face_outside_or_low_in_the_box_is_not_assigned() -> None:
    person = BoundingBox(0, 0, 100, 300)
    outside = BoundingBox(150, 10, 190, 60)
    at_knee_height = BoundingBox(30, 220, 70, 270)

    assert assign_faces([outside, at_knee_height], [person]) == {}


def test_distant_face_in_the_box_of_someone_seen_from_behind_is_not_assigned() -> None:
    # Over-the-shoulder shot: a wide foreground box with a small far face in it.
    foreground = BoundingBox(0, 0, 600, 700)
    far_face = BoundingBox(300, 100, 360, 170)

    assert assign_faces([far_face], [foreground]) == {}


def test_box_with_two_faces_is_ambiguous() -> None:
    two_people = BoundingBox(0, 0, 200, 300)
    faces = [BoundingBox(10, 10, 60, 70), BoundingBox(120, 10, 170, 70)]

    assert assign_faces(faces, [two_people]) == {}


def _face(*values: float) -> np.ndarray:
    vector = np.array(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def test_consensus_drops_another_persons_face() -> None:
    own = [(0, _face(1, 0.05)), (1, _face(1, -0.05)), (2, _face(1, 0))]
    stray = (3, _face(0, 1))

    face = consensus_face([*own, stray])

    assert face is not None and np.allclose(face, [1, 0], atol=1e-3)


def test_no_majority_means_no_face() -> None:
    faces = [_face(1, 0), _face(0, 1), _face(-1, 0), _face(0, -1)]
    assert consensus_face(list(enumerate(faces))) is None
    assert consensus_face([]) is None


def test_kept_faces_are_capped() -> None:
    faces: list[tuple[int, np.ndarray]] = []
    for frame in range(MAX_FACES_PER_TRACKLET * 3):
        keep_face(faces, frame, _face(1, 0))

    assert len(faces) <= MAX_FACES_PER_TRACKLET


def test_switch_to_another_face_gives_a_boundary_between_the_runs() -> None:
    first = [(frame, _face(1, 0)) for frame in (0, 6, 12)]
    second = [(frame, _face(0, 1)) for frame in (30, 36, 42)]

    assert face_split_frames([*second, *first]) == [21.0]


def test_one_person_or_a_single_stray_face_gives_no_boundary() -> None:
    same = [(frame, _face(1, 0.01 * frame)) for frame in range(0, 60, 6)]
    stray = [(frame, _face(1, 0)) for frame in (0, 6, 18, 24)] + [(12, _face(0, 1))]

    assert face_split_frames(same) == []
    assert face_split_frames(stray) == []
