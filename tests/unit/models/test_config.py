from __future__ import annotations

import pytest

from cat_reid.models.config import PipelineConfig
from cat_reid.models.errors import ConfigError


def test_defaults_are_valid() -> None:
    PipelineConfig()


@pytest.mark.parametrize(
    "overrides",
    [
        {"embedding_image_size": 225},
        {"detection_confidence": 1.5},
        {"target_fps": 0.0},
        {"max_seconds": -1.0},
        {"min_merge_similarity": 2.0},
    ],
)
def test_invalid_value_fails_at_construction(overrides: dict[str, float]) -> None:
    with pytest.raises(ConfigError):
        PipelineConfig(**overrides)  # type: ignore[arg-type]
