from __future__ import annotations

from pathlib import Path

import pytest

from cat_reid.models.errors import GroundTruthError
from cat_reid.services.test_video import parse_segment_spec


def test_segment_spec_keeps_windows_drive_colon() -> None:
    spec = parse_segment_spec("C:/clips/cat.webm:1.5:4:tabby")

    assert spec.clip == Path("C:/clips/cat.webm")
    assert (spec.start_s, spec.duration_s, spec.label) == (1.5, 4.0, "tabby")


@pytest.mark.parametrize(
    "text", ["cat.webm:1:2", "cat.webm:x:2:a", "cat.webm:0:0:a", "cat.webm:0:1:"]
)
def test_malformed_segment_spec_is_rejected(text: str) -> None:
    with pytest.raises(GroundTruthError):
        parse_segment_spec(text)
