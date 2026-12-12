"""Enrollment and open-set matching using pretrained SFace embeddings."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np

from detection.face_detector import FaceDetection
from detection.preprocessing import assess_face_quality
from recognition.embeddings import EmbeddingError, SFaceEmbedder
from recognition.matcher import rank_students
from recognition.store import EmbeddingStoreError, load_embeddings, save_embedding
from recognition.unknown_rejection import RecognitionDecision, decide_match
from security.biometric_store import BiometricStoreError


@dataclass(frozen=True)
class EnrollmentEmbeddingResult:
    """Outcome of adding one face crop to a student's template set."""

    added: bool
    student_id: str
    reason: str


@dataclass(frozen=True)
class RecognitionResult:
    """Open-set decision, including timing but no face pixels or embedding."""

    status: str
    student_id: str | None
    candidate_student_id: str | None
    best_score: float | None
    second_score: float | None
    latency_ms: float
    reason: str
    manual_review_required: bool = False


class FaceRecognitionService:
    """Coordinate SFace features, encrypted student templates, and decisions."""

    def __init__(
        self,
        embedder: SFaceEmbedder,
        database_path: str | Path,
        threshold: float | None = None,
        ambiguity_margin: float = 0.04,
        min_detection_confidence: float = 0.75,
        min_blur_score: float = 3.0,
        min_face_size: tuple[int, int] = (40, 40),
    ) -> None:
        if threshold is not None and not -1.0 <= threshold <= 1.0:
            raise ValueError("cosine threshold must be between -1 and 1.")
        if not 0.0 <= ambiguity_margin <= 2.0:
            raise ValueError("ambiguity_margin must be between 0 and 2.")
        self.embedder = embedder
        self.database_path = Path(database_path)
        self.threshold = threshold
        self.ambiguity_margin = ambiguity_margin
        self.min_detection_confidence = min_detection_confidence
        self.min_blur_score = min_blur_score
        self.min_face_size = min_face_size

    @classmethod
    def from_calibration_file(
        cls,
        embedder: SFaceEmbedder,
        database_path: str | Path,
        calibration_path: str | Path,
        **kwargs,
    ) -> "FaceRecognitionService":
        """Load calibrated thresholds only if they were made for this SFace file."""
        path = Path(calibration_path)
        if not path.is_file():
            raise ValueError(f"Calibrated threshold file not found: {path}. Run recognition.calibrate_threshold first.")
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
            threshold = float(config["threshold"])
            margin = float(config.get("ambiguity_margin", 0.04))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read calibrated threshold file: {path}") from exc
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Calibrated threshold file has invalid settings: {path}") from exc
        if config.get("sface_model_sha256") != embedder.model_sha256:
            raise ValueError("Threshold calibration was made with a different SFace model; recalibrate it.")
        return cls(
            embedder=embedder,
            database_path=database_path,
            threshold=threshold,
            ambiguity_margin=margin,
            **kwargs,
        )

    @staticmethod
    def _crop(face: FaceDetection | np.ndarray) -> np.ndarray:
        if isinstance(face, FaceDetection):
            return face.crop
        if isinstance(face, np.ndarray):
            return face
        if hasattr(face, "crop"):
            return face.crop
        raise EmbeddingError("Expected a YuNet face detection or BGR crop.")

    def _quality_problem(self, face: FaceDetection | np.ndarray) -> str | None:
        crop = self._crop(face)
        if not isinstance(crop, np.ndarray) or crop.size == 0:
            return "Face crop is empty or invalid."
        if crop.ndim != 3 or crop.shape[2] != 3:
            return "Face crop must be a three-channel BGR image."
        if crop.shape[1] < self.min_face_size[0] or crop.shape[0] < self.min_face_size[1]:
            return "Face crop is too small for reliable matching."
        if isinstance(face, FaceDetection):
            if not np.isfinite(face.confidence) or face.confidence < self.min_detection_confidence:
                return "Face detector confidence is too low or invalid."
        quality = assess_face_quality(crop)
        if quality.blur_score < self.min_blur_score:
            return "Face crop is too blurry."
        if quality.is_extreme_exposure:
            return "Face crop is too dark or washed out."
        return None

    def enroll(self, student_id: str, face: FaceDetection | np.ndarray) -> EnrollmentEmbeddingResult:
        """Add one non-duplicate image embedding; multiple images create multiple templates."""
        quality_problem = self._quality_problem(face)
        if quality_problem:
            raise EmbeddingError(quality_problem)
        embedding = self.embedder.create_embedding(face)
        crop = self._crop(face)
        added = save_embedding(
            student_id=student_id,
            embedding=embedding,
            model_version=self.embedder.model_version,
            model_sha256=self.embedder.model_sha256,
            source_face=crop,
            database_path=self.database_path,
        )
        return EnrollmentEmbeddingResult(
            added=added,
            student_id=student_id,
            reason="Stored one encrypted template." if added else "Duplicate enrollment image/template skipped.",
        )

    def recognize(self, face: FaceDetection | np.ndarray) -> RecognitionResult:
        """Return a student ID only after quality, calibrated threshold, and margin checks."""
        start = time.perf_counter()
        quality_problem = self._quality_problem(face)
        if quality_problem:
            return RecognitionResult("uncertain", None, None, None, None,
                                     (time.perf_counter() - start) * 1000.0, quality_problem)
        try:
            query = self.embedder.create_embedding(face)
            templates = load_embeddings(
                self.database_path,
                model_version=self.embedder.model_version,
                model_sha256=self.embedder.model_sha256,
            )
            ranked = rank_students(query, templates)
            decision: RecognitionDecision = decide_match(ranked, self.threshold, self.ambiguity_margin)
        except (EmbeddingError, EmbeddingStoreError, BiometricStoreError, ValueError) as exc:
            return RecognitionResult("uncertain", None, None, None, None,
                                     (time.perf_counter() - start) * 1000.0, str(exc))
        return RecognitionResult(
            status=decision.status,
            student_id=decision.student_id,
            candidate_student_id=decision.candidate_student_id,
            best_score=decision.best_score,
            second_score=decision.second_score,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            reason=decision.reason,
            manual_review_required=decision.manual_review_required,
        )
