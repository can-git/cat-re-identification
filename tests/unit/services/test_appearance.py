from __future__ import annotations

import numpy as np

from cat_reid.services.appearance import (
    BACKGROUND_BGR,
    apply_mask,
    central_mask,
    colour_signature,
)


def test_colour_signature_has_unit_bands() -> None:
    crop = np.zeros((100, 50, 3), np.uint8)
    crop[:30] = (20, 20, 200)  # red hair band
    crop[30:] = (200, 20, 20)  # blue clothes

    signature = colour_signature(crop)

    half = len(signature) // 2
    assert np.isclose(np.linalg.norm(signature[:half]), 1.0)
    assert np.isclose(np.linalg.norm(signature[half:]), 1.0)


def test_same_colours_match_and_different_hair_does_not() -> None:
    dark = np.zeros((100, 50, 3), np.uint8)
    blond = dark.copy()
    blond[:30] = (120, 200, 230)

    assert np.dot(colour_signature(dark), colour_signature(dark)) > 1.99
    assert np.dot(colour_signature(dark), colour_signature(blond)) < 1.5


def test_background_is_painted_neutral() -> None:
    crop = np.full((4, 4, 3), 255, np.uint8)
    mask = np.zeros((4, 4), bool)
    mask[1:3, 1:3] = True

    out = apply_mask(crop, mask)

    assert (out[0, 0] == BACKGROUND_BGR).all()
    assert (out[1, 1] == 255).all()
    assert apply_mask(crop, None) is crop


def test_central_mask_is_the_person_in_the_middle() -> None:
    edge = np.zeros((40, 40), bool)
    edge[:, :8] = True
    middle = np.zeros((40, 40), bool)
    middle[10:30, 12:28] = True

    chosen = central_mask(np.stack([edge, middle]), 40, 40)

    assert chosen is not None and chosen[20, 20]
    assert central_mask(np.zeros((0, 40, 40), bool), 40, 40) is None
