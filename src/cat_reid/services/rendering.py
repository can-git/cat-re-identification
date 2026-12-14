"""Draws identity boxes and labels onto frames."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet

import cv2

from cat_reid.models.types import Detection, ImageArray
from cat_reid.services.palette import LABEL_TEXT_RGB, identity_bgr, identity_label

BOX_THICKNESS = 3
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.8
FONT_THICKNESS = 2
LABEL_PADDING = 6
HUD_MARGIN = 12
HUD_SHADOW_OFFSET = 2
HUD_SHADOW_BGR = (0, 0, 0)
UNCERTAIN_BGR = (160, 160, 160)
UNCERTAIN_THICKNESS = 1


def _draw_label(frame: ImageArray, text: str, x: int, y: int, bgr: tuple[int, int, int]) -> None:
    """Draw the label above the box, or inside its top edge when there is no room."""
    (text_w, text_h), baseline = cv2.getTextSize(text, FONT, FONT_SCALE, FONT_THICKNESS)
    label_h = text_h + baseline + 2 * LABEL_PADDING
    bottom = y if y >= label_h else y + label_h
    cv2.rectangle(
        frame, (x, bottom - label_h), (x + text_w + 2 * LABEL_PADDING, bottom), bgr, cv2.FILLED
    )
    text_bgr = LABEL_TEXT_RGB[::-1]
    origin = (x + LABEL_PADDING, bottom - baseline - LABEL_PADDING // 2)
    cv2.putText(frame, text, origin, FONT, FONT_SCALE, text_bgr, FONT_THICKNESS, cv2.LINE_AA)


def draw_detections(
    frame: ImageArray,
    detections: Sequence[Detection],
    assignments: Mapping[str, int],
    hud_text: str,
    subject_title: str,
    uncertain_ids: AbstractSet[int] = frozenset(),
) -> ImageArray:
    """Return a copy of ``frame`` with one labelled box per assigned detection.

    Uncertain identities get a thin grey box and no label, so the eye goes to
    the ones that are known.
    """
    canvas = frame.copy()
    for detection in detections:
        identity_id = assignments.get(detection.tracklet_key)
        if identity_id is None:
            continue
        box = detection.box
        top_left = (int(box.x1), int(box.y1))
        if identity_id in uncertain_ids:
            bottom_right = (int(box.x2), int(box.y2))
            cv2.rectangle(canvas, top_left, bottom_right, UNCERTAIN_BGR, UNCERTAIN_THICKNESS)
            continue
        bgr = identity_bgr(identity_id)
        cv2.rectangle(canvas, top_left, (int(box.x2), int(box.y2)), bgr, BOX_THICKNESS)
        _draw_label(
            canvas, identity_label(identity_id, subject_title), int(box.x1), int(box.y1), bgr
        )
    hud_origin = (HUD_MARGIN, canvas.shape[0] - HUD_MARGIN)
    shadow = (hud_origin[0] + HUD_SHADOW_OFFSET, hud_origin[1] + HUD_SHADOW_OFFSET)
    cv2.putText(canvas, hud_text, shadow, FONT, FONT_SCALE, HUD_SHADOW_BGR, FONT_THICKNESS)
    cv2.putText(
        canvas, hud_text, hud_origin, FONT, FONT_SCALE, LABEL_TEXT_RGB[::-1], FONT_THICKNESS
    )
    return canvas
