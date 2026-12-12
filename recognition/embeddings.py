"""Pretrained OpenCV SFace embedding extraction.

SFace is used as published: this project does not train or fine-tune a model.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from detection.face_detector import FaceDetection
from detection.preprocessing import assess_face_quality

DEFAULT_SFACE_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "face_recognition_sface_2021dec.onnx"
SFACE_INPUT_SIZE = (112, 112)


class EmbeddingError(RuntimeError):
    """Raised when a face crop cannot be converted into a valid SFace embedding."""


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    """Return an L2-normalized, finite float32 vector."""
    vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if vector.size == 0 or not np.isfinite(vector).all():
        raise EmbeddingError("Embedding must contain finite numeric values.")
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise EmbeddingError("Embedding has zero length and cannot be normalized.")
    return vector / norm


def _face_input(face: FaceDetection | np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Get the BGR crop and, when available, YuNet geometry for alignment."""
    if isinstance(face, FaceDetection):
        return face.crop, np.asarray(face.landmarks, dtype=np.float32) if len(face.landmarks) == 5 else None
    if isinstance(face, np.ndarray):
        return face, None
    if hasattr(face, "crop"):
        crop = face.crop
        landmarks = getattr(face, "landmarks", ())
        return crop, np.asarray(landmarks, dtype=np.float32) if len(landmarks) == 5 else None
    raise EmbeddingError("Expected a BGR face crop or a detection-module FaceDetection.")


class SFaceEmbedder:
    """Load OpenCV's pretrained SFace ONNX model and extract normalized vectors."""

    def __init__(self, model_path: str | Path = DEFAULT_SFACE_MODEL_PATH) -> None:
        self.model_path = Path(model_path).expanduser().resolve()
        if not self.model_path.is_file():
            raise EmbeddingError(
                f"SFace model not found: {self.model_path}. Download "
                "face_recognition_sface_2021dec.onnx; see README.md."
            )
        if self.model_path.stat().st_size < 1_000_000:
            raise EmbeddingError(
                f"SFace model file is unexpectedly small: {self.model_path}. "
                "It may be a Git LFS pointer rather than the ONNX weights."
            )
        with self.model_path.open("rb") as model_file:
            if model_file.read(64).startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise EmbeddingError("SFace model is a Git LFS pointer. Download the actual ONNX model file.")
        try:
            self._recognizer = cv2.FaceRecognizerSF.create(
                str(self.model_path), "", cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU
            )
            if self._recognizer is None:
                raise EmbeddingError("OpenCV returned no SFace recognizer; check the ONNX file.")
        except EmbeddingError:
            raise
        except (AttributeError, cv2.error) as exc:
            raise EmbeddingError(
                "Could not load SFace. Install a recent opencv-python build (4.10 or newer) "
                "and verify the model file."
            ) from exc

        self.model_version = self.model_path.name
        digest = hashlib.sha256()
        with self.model_path.open("rb") as model_file:
            for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
                digest.update(chunk)
        self.model_sha256 = digest.hexdigest()

    @staticmethod
    def _yunet_face_row(face: FaceDetection, crop: np.ndarray) -> np.ndarray:
        """Convert source-frame landmarks to the padded crop's local coordinates."""
        x, y, width, height = face.bbox
        origin_x, origin_y = face.crop_origin
        local_box = (x - origin_x, y - origin_y, width, height)
        local_points = [(point_x - origin_x, point_y - origin_y) for point_x, point_y in face.landmarks]
        # FaceRecognizerSF.alignCrop expects x, y, w, h, five (x,y) landmarks, and score.
        return np.asarray([*local_box, *(coordinate for point in local_points for coordinate in point),
                           face.confidence], dtype=np.float32)

    def create_embedding(self, face: FaceDetection | np.ndarray) -> np.ndarray:
        """Create a unit-length feature vector from a detection crop or BGR crop.

        With a YuNet ``FaceDetection``, SFace aligns the face using its five
        landmark points first. A plain crop is resized to SFace's 112×112 input.
        """
        crop, landmarks = _face_input(face)
        if not isinstance(crop, np.ndarray) or crop.size == 0:
            raise EmbeddingError("Face crop is empty.")
        if crop.ndim != 3 or crop.shape[2] != 3:
            raise EmbeddingError("Face crop must be a 3-channel BGR image.")
        if min(crop.shape[:2]) < 32:
            raise EmbeddingError("Face crop is too small for SFace feature extraction.")
        quality = assess_face_quality(crop)
        if quality.blur_score < 3.0 or quality.is_extreme_exposure:
            raise EmbeddingError("Face crop is too blurry or extremely under/over-exposed.")

        try:
            if isinstance(face, FaceDetection) and landmarks is not None:
                aligned = self._recognizer.alignCrop(crop, self._yunet_face_row(face, crop))
            else:
                interpolation = cv2.INTER_AREA if crop.shape[1] > SFACE_INPUT_SIZE[0] else cv2.INTER_CUBIC
                aligned = cv2.resize(crop, SFACE_INPUT_SIZE, interpolation=interpolation)
            raw = self._recognizer.feature(aligned)
        except cv2.error as exc:
            raise EmbeddingError(f"SFace could not extract an embedding: {exc}") from exc
        return normalize_embedding(np.asarray(raw))


def create_embedding(face: FaceDetection | np.ndarray, model_path: str | Path = DEFAULT_SFACE_MODEL_PATH) -> np.ndarray:
    """Convenience wrapper; prefer reusing one ``SFaceEmbedder`` for many faces."""
    return SFaceEmbedder(model_path).create_embedding(face)


__all__ = ["DEFAULT_SFACE_MODEL_PATH", "EmbeddingError", "SFaceEmbedder", "create_embedding", "normalize_embedding"]
