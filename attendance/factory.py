"""Construct a complete local attendance engine from model/calibration paths."""

from __future__ import annotations

from pathlib import Path

from attendance.engine import AttendanceDecisionEngine
from attendance.manager import DEFAULT_DATABASE_PATH, initialize_attendance
from database.operations import get_app_settings
from detection.face_detector import DEFAULT_MODEL_PATH as DEFAULT_YUNET_MODEL, FaceDetector
from liveness.landmarks import DEFAULT_LBF_MODEL, FacialLandmarkTracker
from liveness.lbp_texture import LBPSpoofClassifier
from liveness.challenge import ChallengeAction
from recognition.embeddings import DEFAULT_SFACE_MODEL_PATH, SFaceEmbedder
from recognition.service import FaceRecognitionService
from recognition.store import load_embeddings
from security.paths import STORAGE_ROOT

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECOGNITION_CALIBRATION = PROJECT_ROOT / "recognition" / "calibrated_threshold.json"
DEFAULT_LBP_MODEL = STORAGE_ROOT / "outputs" / "lbp_pad.joblib"


def create_engine(database_path: str | Path = DEFAULT_DATABASE_PATH,
                  yunet_model: str | Path = DEFAULT_YUNET_MODEL,
                  sface_model: str | Path = DEFAULT_SFACE_MODEL_PATH,
                  recognition_calibration: str | Path = DEFAULT_RECOGNITION_CALIBRATION,
                  lbf_model: str | Path = DEFAULT_LBF_MODEL,
                  lbp_model: str | Path = DEFAULT_LBP_MODEL,
                  challenge_timeout_seconds: float = 8.0,
                  recognition_ambiguity_margin: float | None = None,
                  blink_open_ear: float = 0.21,
                  head_turn_threshold: float = 0.16,
                  challenge_action: str | None = None) -> AttendanceDecisionEngine:
    """Load local models; no uncalibrated recognition/PAD defaults are created."""
    detector = FaceDetector(yunet_model)
    embedder = SFaceEmbedder(sface_model)
    kwargs = {}
    if recognition_ambiguity_margin is not None:
        kwargs["ambiguity_margin"] = recognition_ambiguity_margin
    recognition = FaceRecognitionService.from_calibration_file(
        embedder, database_path, recognition_calibration, **kwargs)
    override = get_app_settings(database_path).get("recognition_threshold_floor")
    if override is not None:
        # This setting can only make acceptance stricter than the validation baseline.
        recognition.threshold = max(float(override), float(recognition.threshold))
    enrolled = load_embeddings(
        database_path, model_version=embedder.model_version, model_sha256=embedder.model_sha256)
    if not enrolled:
        raise ValueError("No active encrypted SFace templates exist for this model; enroll students first.")
    landmark_tracker = FacialLandmarkTracker(lbf_model)
    texture = LBPSpoofClassifier.load(lbp_model)
    initialize_attendance(database_path)
    return AttendanceDecisionEngine(
        detector=detector,
        recognition=recognition,
        landmark_tracker=landmark_tracker,
        texture=texture,
        database_path=str(database_path),
        challenge_timeout_seconds=challenge_timeout_seconds,
        blink_open_ear=blink_open_ear,
        head_turn_threshold=head_turn_threshold,
        challenge_actions=(ChallengeAction(challenge_action),) if challenge_action else None,
    )


__all__ = ["DEFAULT_LBP_MODEL", "DEFAULT_RECOGNITION_CALIBRATION", "create_engine"]
