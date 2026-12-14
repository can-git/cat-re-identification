"""Pipeline configuration. Invalid values fail at construction time."""

from __future__ import annotations

from dataclasses import dataclass

from cat_reid.models.errors import ConfigError
from cat_reid.models.subject import Subject

# Accuracy first. The shelter camera shows ~15 cats at 30 to 80 px each.
# See docs/design-decisions.md, DR-0007.
DEFAULT_DETECTOR_WEIGHTS = "yolo11m.pt"
DEFAULT_EMBEDDING_MODEL = "vit_small_patch14_dinov2.lvd142m"
DEVICE_CHOICES = ("auto", "cpu", "cuda")
# COCO models label many small or curled-up cats as dogs. A shelter cat room
# has no dogs, so both classes count as cats by default. See DR-0007.
DEFAULT_DETECTED_CLASSES = ("cat", "dog")
PERSON_CLASS = "person"
# InsightFace pack with the SCRFD detector and the ArcFace w600k_r50 model.
# Its weights are for non-commercial research only. See DR-0011.
DEFAULT_FACE_MODEL_PACK = "buffalo_l"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


@dataclass(frozen=True)
class PipelineConfig:
    """All tunable settings. README.md lists each key with its default."""

    detector_weights: str = DEFAULT_DETECTOR_WEIGHTS
    # Detector class names. The first one names the subject. See DR-0010.
    detected_classes: tuple[str, ...] = DEFAULT_DETECTED_CLASSES
    detection_confidence: float = 0.25
    detector_image_size: int = 640
    tile_columns: int = 4
    tile_rows: int = 3
    tile_overlap: float = 0.2
    full_frame_pass: bool = True
    device: str = "auto"
    target_fps: float = 2.0
    max_seconds: float | None = None
    shot_cut_threshold: float = 0.5
    min_tracklet_detections: int = 4
    min_box_side_px: int = 20
    max_crops_per_tracklet: int = 16
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_image_size: int = 224
    # Tuned on the synthetic test video only. See docs/design-decisions.md, DR-0003.
    min_merge_similarity: float = 0.65
    min_identity_seconds: float = 5.0
    recluster_every_frames: int = 5
    # Faces decide identity for people when they are visible. See DR-0011.
    use_faces: bool = True
    face_model_pack: str = DEFAULT_FACE_MODEL_PACK
    min_face_side_px: int = 40
    min_face_score: float = 0.6
    face_match_similarity: float = 0.40
    face_conflict_similarity: float = 0.20
    face_same_person_similarity: float = 0.60
    # People seen without a face join a face identity by likeness and
    # elimination. See docs/design-decisions.md, DR-0012.
    anchor_min_similarity: float = 0.50
    anchor_min_margin: float = 0.10
    anchor_window_s: float = 30.0
    person_mask_weights: str = "yolo11m-seg.pt"

    def __post_init__(self) -> None:
        self._validate_detector()
        _require(self.target_fps > 0.0, "target_fps must be positive")
        _require(
            self.max_seconds is None or self.max_seconds > 0.0,
            "max_seconds must be positive or omitted",
        )
        _require(0.0 < self.shot_cut_threshold < 1.0, "shot_cut_threshold must be in (0, 1)")
        _require(self.min_tracklet_detections >= 1, "min_tracklet_detections must be at least 1")
        _require(self.min_box_side_px >= 1, "min_box_side_px must be at least 1")
        _require(self.max_crops_per_tracklet >= 2, "max_crops_per_tracklet must be at least 2")
        _require(
            self.embedding_image_size % 14 == 0, "embedding_image_size must be a multiple of 14"
        )
        _require(
            -1.0 <= self.min_merge_similarity <= 1.0, "min_merge_similarity must be in [-1, 1]"
        )
        _require(self.min_identity_seconds >= 0.0, "min_identity_seconds must not be negative")
        _require(self.recluster_every_frames >= 1, "recluster_every_frames must be at least 1")
        self._validate_faces()

    def _validate_faces(self) -> None:
        _require(self.min_face_side_px >= 16, "min_face_side_px must be at least 16")
        _require(0.0 < self.min_face_score < 1.0, "min_face_score must be in (0, 1)")
        _require(
            -1.0 <= self.face_conflict_similarity < self.face_match_similarity <= 1.0,
            "face_conflict_similarity must be below face_match_similarity, both in [-1, 1]",
        )
        _require(
            self.face_match_similarity <= self.face_same_person_similarity <= 1.0,
            "face_same_person_similarity must be in [face_match_similarity, 1]",
        )
        _require(
            -1.0 <= self.anchor_min_similarity <= 1.0, "anchor_min_similarity must be in [-1, 1]"
        )
        _require(self.anchor_min_margin >= 0.0, "anchor_min_margin must not be negative")
        _require(self.anchor_window_s >= 0.0, "anchor_window_s must not be negative")

    def _validate_detector(self) -> None:
        _require(len(self.detected_classes) > 0, "detected_classes must not be empty")
        _require(
            all(name and name == name.strip().lower() for name in self.detected_classes),
            "detected_classes must be lower-case class names",
        )
        _require(0.0 < self.detection_confidence < 1.0, "detection_confidence must be in (0, 1)")
        _require(self.detector_image_size >= 32, "detector_image_size must be at least 32")
        _require(self.tile_columns >= 1, "tile_columns must be at least 1")
        _require(self.tile_rows >= 1, "tile_rows must be at least 1")
        _require(0.0 <= self.tile_overlap < 0.5, "tile_overlap must be in [0, 0.5)")
        _require(self.device in DEVICE_CHOICES, f"device must be one of {DEVICE_CHOICES}")

    @property
    def subject(self) -> Subject:
        return Subject.from_class_name(self.detected_classes[0])

    @property
    def faces_enabled(self) -> bool:
        """Faces are used only when people are among the detected classes."""
        return self.use_faces and PERSON_CLASS in self.detected_classes

    @property
    def torch_device(self) -> str | None:
        """``None`` lets Ultralytics and the embedder pick CUDA when it exists."""
        return None if self.device == "auto" else self.device
