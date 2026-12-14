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


def test_empty_detected_classes_are_rejected() -> None:
    with pytest.raises(ConfigError):
        PipelineConfig(detected_classes=())


def test_upper_case_class_name_is_rejected() -> None:
    with pytest.raises(ConfigError):
        PipelineConfig(detected_classes=("Cat",))


def test_subject_comes_from_the_first_class() -> None:
    assert PipelineConfig().subject.title == "Cat"
    assert PipelineConfig(detected_classes=("person",)).subject.plural == "people"


def test_faces_are_used_only_for_people() -> None:
    assert not PipelineConfig().faces_enabled
    assert PipelineConfig(detected_classes=("person",)).faces_enabled
    assert not PipelineConfig(detected_classes=("person",), use_faces=False).faces_enabled


def test_face_conflict_must_be_below_face_match() -> None:
    with pytest.raises(ConfigError):
        PipelineConfig(face_match_similarity=0.3, face_conflict_similarity=0.3)
