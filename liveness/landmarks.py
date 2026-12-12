"""OpenCV Facemark LBF adapter for 68-point eye contours."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from detection.face_detector import FaceDetection

DEFAULT_LBF_MODEL = Path(__file__).resolve().parents[1] / "models" / "lbfmodel.yaml"


class LandmarkError(RuntimeError):
    """Raised when the optional OpenCV landmark model cannot provide points."""


class FacialLandmarkTracker:
    """Track a single YuNet detection with OpenCV's pretrained 68-point LBF model."""

    def __init__(self, model_path: str | Path = DEFAULT_LBF_MODEL) -> None:
        self.model_path = Path(model_path).expanduser().resolve()
        if not self.model_path.is_file():
            raise LandmarkError(
                f"LBF landmark model not found: {self.model_path}. See docs/liveness.md."
            )
        if not hasattr(cv2, "face") or not hasattr(cv2.face, "createFacemarkLBF"):
            raise LandmarkError(
                "OpenCV Facemark LBF is unavailable. Install opencv-contrib-python, "
                "then restart Python."
            )
        try:
            self._facemark = cv2.face.createFacemarkLBF()
            self._facemark.loadModel(str(self.model_path))
        except (cv2.error, OSError) as exc:
            raise LandmarkError(f"Could not load the LBF model: {exc}") from exc

    def track(self, frame: np.ndarray, face: FaceDetection) -> np.ndarray:
        """Return 68 x/y landmarks for the detection or raise for manual review."""
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
            raise LandmarkError("Expected a non-empty BGR camera frame.")
        x, y, width, height = face.bbox
        if width < 60 or height < 60:
            raise LandmarkError("Face is too small for reliable eye landmark tracking.")
        rectangles = np.asarray([[x, y, width, height]], dtype=np.int32)
        try:
            success, fitted = self._facemark.fit(frame, rectangles)
        except cv2.error as exc:
            raise LandmarkError(f"Facial landmark fitting failed: {exc}") from exc
        if not success or fitted is None or len(fitted) != 1:
            raise LandmarkError("Eye and face landmarks could not be located.")
        points = np.asarray(fitted[0], dtype=np.float32).reshape(-1, 2)
        if points.shape[0] != 68 or not np.isfinite(points).all():
            raise LandmarkError("Landmark model returned incomplete or invalid points.")
        # Guard against a fit that escaped the detected face region.
        margin_x, margin_y = width * 0.25, height * 0.25
        if (np.any(points[:, 0] < x - margin_x) or np.any(points[:, 0] > x + width + margin_x)
                or np.any(points[:, 1] < y - margin_y) or np.any(points[:, 1] > y + height + margin_y)):
            raise LandmarkError("Landmark fit is inconsistent with the detected face; manual review required.")
        return points


__all__ = ["DEFAULT_LBF_MODEL", "FacialLandmarkTracker", "LandmarkError"]
