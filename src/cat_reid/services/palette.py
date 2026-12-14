"""Identity marker colours, declared once for both the video overlay and the report.

These are categorical markers for "which cat", not interface states. Each
marker is always drawn next to its text label, so colour never carries the
meaning alone. See docs/ui-design.md.
"""

from __future__ import annotations

IDENTITY_RGB: tuple[tuple[int, int, int], ...] = (
    (11, 96, 118),
    (208, 138, 30),
    (122, 98, 204),
    (16, 135, 107),
    (214, 84, 74),
    (43, 125, 224),
    (128, 146, 172),
    (154, 107, 18),
)
LABEL_TEXT_RGB = (255, 255, 255)


def identity_rgb(identity_id: int) -> tuple[int, int, int]:
    return IDENTITY_RGB[identity_id % len(IDENTITY_RGB)]


def identity_bgr(identity_id: int) -> tuple[int, int, int]:
    red, green, blue = identity_rgb(identity_id)
    return blue, green, red


def identity_label(identity_id: int, subject_title: str) -> str:
    """Human-facing ids start at 1, such as ``Cat 1``."""
    return f"{subject_title} {identity_id + 1}"
