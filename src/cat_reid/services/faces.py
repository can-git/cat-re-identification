"""Face detection and recognition for people, with InsightFace.

SCRFD finds each face and five landmarks. ArcFace turns the aligned face into
a 512-d embedding. That embedding does not change with shot size or
background, so it ties a close-up and a medium shot of one person together,
which the whole-body embedding cannot. See docs/design-decisions.md, DR-0011.

The ``buffalo_l`` weights are licensed for non-commercial research only.
"""

from __future__ import annotations

import contextlib
import io
import logging
from collections import Counter
from collections.abc import Sequence
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

# The torch wheel ships the CUDA libraries. Importing it first lets
# onnxruntime find them on Windows.
import torch  # isort: skip

from cat_reid.models.config import PipelineConfig
from cat_reid.models.errors import ModelLoadError
from cat_reid.models.types import BoundingBox, FaceObservation, FloatArray, ImageArray, TrackedBox

# A face embedding with the frame it was seen in.
FaceSample = tuple[int, FloatArray]

DETECTOR_INPUT_SIZE = (640, 640)
# Nose offset from the eye midpoint, in eye distances. Beyond about half an
# eye distance the face is close to profile and ArcFace becomes unreliable.
MAX_YAW_RATIO = 0.5
# Share of the face box that must lie inside a person box to belong to it.
MIN_FACE_INSIDE_BOX = 0.8
# A face sits in the upper part of its person box, even in a close-up.
MAX_FACE_CENTRE_HEIGHT_RATIO = 0.6
# A person's own face spans a quarter or more of their box width, from a
# close-up to a full figure. A distant face inside the box of someone seen
# from behind, as in an over-the-shoulder shot, spans about a tenth.
MIN_FACE_WIDTH_RATIO = 0.2
# Faces of one tracklet that agree with their medoid at least this much are
# kept. A tracklet whose faces have no clear majority gets no face at all.
# See docs/design-decisions.md, DR-0011.
MIN_FACE_AGREEMENT = 0.3
MAX_FACES_PER_TRACKLET = 32
# A run of one identity inside a tracklet counts only with this many faces.
# A single stray face does not split a tracklet.
MIN_FACES_PER_RUN = 2
LEFT_EYE, RIGHT_EYE, NOSE = 0, 1, 2
CUDA_PROVIDER = "CUDAExecutionProvider"
CPU_PROVIDER = "CPUExecutionProvider"
LOGGER = logging.getLogger(__name__)


def is_usable_face(box: BoundingBox, landmarks: FloatArray, min_side_px: int) -> bool:
    """True for a face large enough and frontal enough to identify."""
    if min(box.width, box.height) < min_side_px:
        return False
    left_eye, right_eye, nose = landmarks[LEFT_EYE], landmarks[RIGHT_EYE], landmarks[NOSE]
    eye_distance = abs(float(right_eye[0] - left_eye[0]))
    if eye_distance == 0.0:
        return False
    yaw = (float(nose[0]) - (float(left_eye[0]) + float(right_eye[0])) / 2.0) / eye_distance
    return abs(yaw) <= MAX_YAW_RATIO


def _area(box: BoundingBox) -> float:
    return max(0.0, box.width) * max(0.0, box.height)


def _intersection(a: BoundingBox, b: BoundingBox) -> float:
    width = min(a.x2, b.x2) - max(a.x1, b.x1)
    height = min(a.y2, b.y2) - max(a.y1, b.y1)
    return max(0.0, width) * max(0.0, height)


def assign_faces(
    face_boxes: Sequence[BoundingBox], person_boxes: Sequence[BoundingBox]
) -> dict[int, int]:
    """Map person box index to face index, one to one.

    A face can belong to a person box when most of it lies inside the box,
    in the box's upper part, and it is wide enough to be that person's own
    face. A box with two such faces is ambiguous and gets none. Among the
    boxes left, the one the face fills most wins.
    """
    candidates: list[tuple[float, int, int]] = []
    for face_index, face in enumerate(face_boxes):
        face_area = _area(face)
        if face_area == 0.0:
            continue
        centre_y = (face.y1 + face.y2) / 2.0
        for person_index, person in enumerate(person_boxes):
            person_area = _area(person)
            if person_area == 0.0:
                continue
            inside = _intersection(face, person) / face_area
            upper = centre_y <= person.y1 + MAX_FACE_CENTRE_HEIGHT_RATIO * person.height
            wide_enough = face.width >= MIN_FACE_WIDTH_RATIO * person.width
            if inside >= MIN_FACE_INSIDE_BOX and upper and wide_enough:
                candidates.append((face_area / person_area, face_index, person_index))
    faces_per_box = Counter(person_index for _, _, person_index in candidates)
    candidates = [c for c in candidates if faces_per_box[c[2]] == 1]
    assigned: dict[int, int] = {}
    used_faces: set[int] = set()
    for _, face_index, person_index in sorted(candidates, reverse=True):
        if person_index in assigned or face_index in used_faces:
            continue
        assigned[person_index] = face_index
        used_faces.add(face_index)
    return assigned


class FaceRecognizer:
    """Finds usable faces in a frame and embeds them with ArcFace."""

    def __init__(self, config: PipelineConfig) -> None:
        use_cuda = config.device != "cpu" and torch.cuda.is_available()
        providers = [CUDA_PROVIDER, CPU_PROVIDER] if use_cuda else [CPU_PROVIDER]
        try:
            from insightface.app import FaceAnalysis

            # InsightFace prints every model it loads. The log says it once.
            with contextlib.redirect_stdout(io.StringIO()):
                self._app = FaceAnalysis(
                    name=config.face_model_pack,
                    allowed_modules=["detection", "recognition"],
                    providers=providers,
                )
                self._app.prepare(
                    ctx_id=0 if use_cuda else -1,
                    det_size=DETECTOR_INPUT_SIZE,
                    det_thresh=config.min_face_score,
                )
        except ImportError as error:
            raise ModelLoadError(
                "face recognition needs InsightFace. Install it with pip install -e .[faces], "
                "or pass --no-faces"
            ) from error
        except (OSError, RuntimeError, ValueError, AssertionError) as error:
            raise ModelLoadError(
                f"cannot load face models {config.face_model_pack!r}: {error}"
            ) from error
        self._min_side_px = config.min_face_side_px
        used = sorted({model.session.get_providers()[0] for model in self._app.models.values()})
        LOGGER.info("face models %s on %s", config.face_model_pack, ", ".join(used))
        if use_cuda and used != [CUDA_PROVIDER]:
            LOGGER.warning("face models fell back to the CPU. See docs/troubleshooting.md")

    def find(self, frame: ImageArray) -> list[FaceObservation]:
        observations: list[FaceObservation] = []
        for face in self._app.get(frame):
            box = BoundingBox(*(float(v) for v in face.bbox))
            landmarks = np.asarray(face.kps, dtype=np.float32)
            if not is_usable_face(box, landmarks, self._min_side_px):
                continue
            embedding = np.asarray(face.normed_embedding, dtype=np.float32)
            observations.append(FaceObservation(box, float(face.det_score), embedding))
        return observations

    def embeddings_for(
        self, frame: ImageArray, tracked: Sequence[TrackedBox]
    ) -> dict[int, FloatArray]:
        """Face embedding per index of ``tracked``, for the boxes that show a usable face."""
        if not tracked:
            return {}
        faces = self.find(frame)
        pairs = assign_faces([f.box for f in faces], [t.box for t in tracked])
        return {box_index: faces[face_index].embedding for box_index, face_index in pairs.items()}


def keep_face(faces: list[FaceSample], frame_index: int, embedding: FloatArray) -> None:
    """Append a face, halving the list when it outgrows the cap.

    Halving keeps the faces spread over the whole tracklet, as for crops.
    """
    faces.append((frame_index, embedding))
    if len(faces) > MAX_FACES_PER_TRACKLET:
        del faces[1::2]


def consensus_face(faces: Sequence[FaceSample]) -> FloatArray | None:
    """Mean of the faces that agree with the medoid, or None without a clear majority.

    A tracklet can pick up another person's face when boxes overlap. The
    medoid is the face most similar to all others, and faces far from it are
    dropped. When fewer than half agree the tracklet's face is unknown.
    """
    if not faces:
        return None
    rows = np.stack([embedding for _, embedding in faces]).astype(np.float32)
    similarity = rows @ rows.T
    medoid = int(np.argmax(similarity.sum(axis=1)))
    agreeing = similarity[medoid] >= MIN_FACE_AGREEMENT
    if 2 * int(agreeing.sum()) < len(faces):
        return None
    mean = rows[agreeing].mean(axis=0)
    norm = float(np.linalg.norm(mean))
    return None if norm == 0.0 else (mean / norm).astype(np.float32)


def _identity_groups(similarity: NDArray[np.float32]) -> list[int]:
    """Group id per face: take the medoid of the faces left and every face agreeing with it."""
    group = [-1] * similarity.shape[0]
    remaining = list(range(similarity.shape[0]))
    next_group = 0
    while remaining:
        sub = similarity[np.ix_(remaining, remaining)]
        medoid = remaining[int(np.argmax(sub.sum(axis=1)))]
        members = [i for i in remaining if similarity[medoid, i] >= MIN_FACE_AGREEMENT]
        for i in members:
            group[i] = next_group
        remaining = [i for i in remaining if group[i] == -1]
        next_group += 1
    return group


def face_split_frames(faces: Sequence[FaceSample]) -> list[float]:
    """Frames where a tracklet switches from one person's face to another's.

    ByteTrack sometimes hands one track id from a person to a neighbour.
    The faces show it: they form runs of one identity in time. Runs shorter
    than ``MIN_FACES_PER_RUN`` are noise and ignored. Each boundary lies
    halfway between two runs. An empty list means the tracklet holds one
    person. See docs/design-decisions.md, DR-0011.
    """
    if len(faces) < 2 * MIN_FACES_PER_RUN:
        return []
    ordered = sorted(faces, key=lambda sample: sample[0])
    rows = np.stack([embedding for _, embedding in ordered]).astype(np.float32)
    groups = _identity_groups(rows @ rows.T)
    runs: list[list[int]] = []  # [group, first frame, last frame, face count]
    for (frame_index, _), group in zip(ordered, groups, strict=True):
        if runs and runs[-1][0] == group:
            runs[-1][2] = frame_index
            runs[-1][3] += 1
        else:
            runs.append([group, frame_index, frame_index, 1])
    merged: list[list[int]] = []
    for run in (r for r in runs if r[3] >= MIN_FACES_PER_RUN):
        if merged and merged[-1][0] == run[0]:
            merged[-1][2] = run[2]
            merged[-1][3] += run[3]
        else:
            merged.append(list(run))
    return [(before[2] + after[1]) / 2.0 for before, after in pairwise(merged)]
