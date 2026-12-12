"""Small helpers shared by local recognition verification scripts."""

from pathlib import Path

import cv2
from security.paths import DATABASE_PATH as DEFAULT_DATABASE_PATH

from detection.face_detector import DEFAULT_MODEL_PATH as DEFAULT_YUNET_MODEL, FaceDetector
from recognition.embeddings import DEFAULT_SFACE_MODEL_PATH, SFaceEmbedder
from recognition.service import FaceRecognitionService
from recognition.store import load_embeddings

DEFAULT_THRESHOLD_PATH = Path(__file__).resolve().parent / "calibrated_threshold.json"


def load_service(yunet_model: Path, sface_model: Path, database: Path, thresholds: Path):
    """Load both pretrained models and require a matching calibration file."""
    detector = FaceDetector(yunet_model)
    embedder = SFaceEmbedder(sface_model)
    enrolled = load_embeddings(database, model_version=embedder.model_version, model_sha256=embedder.model_sha256)
    if not enrolled:
        raise ValueError("No encrypted SFace templates found for this model; enroll consented students first.")
    service = FaceRecognitionService.from_calibration_file(embedder, database, thresholds)
    return detector, embedder, service


def detect_one_face(image_path: Path, detector: FaceDetector, face_index: int = 0):
    """Load an image and return the requested detection or a clear error."""
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    detections = detector.detect(image).faces
    if not detections:
        raise ValueError("No acceptable face was detected in the image.")
    if face_index < 0 or face_index >= len(detections):
        raise ValueError(f"Face index {face_index} is invalid; {len(detections)} face(s) were detected.")
    return detections[face_index]


__all__ = [
    "DEFAULT_DATABASE_PATH", "DEFAULT_SFACE_MODEL_PATH", "DEFAULT_THRESHOLD_PATH", "DEFAULT_YUNET_MODEL",
    "detect_one_face", "load_service",
]
