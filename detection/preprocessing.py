"""Face cropping and lightweight image-quality checks for detection output."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class FaceQuality:
    """Simple quality indicators; thresholds are heuristics, not identity checks."""

    blur_score: float
    brightness: float
    is_extreme_exposure: bool


def crop_face(
    frame: np.ndarray,
    bounding_box: tuple[int, int, int, int],
    padding: float = 0.0,
) -> np.ndarray:
    """Return a clipped BGR crop around ``(x, y, width, height)``."""
    if not isinstance(frame, np.ndarray) or frame.ndim < 2 or frame.size == 0:
        raise ValueError("frame must be a non-empty image array")
    if padding < 0:
        raise ValueError("padding must be non-negative")
    x, y, width, height = (int(value) for value in bounding_box)
    if width <= 0 or height <= 0:
        return frame[0:0, 0:0].copy()
    pad_x = int(round(width * padding))
    pad_y = int(round(height * padding))
    frame_height, frame_width = frame.shape[:2]
    left = max(0, x - pad_x)
    top = max(0, y - pad_y)
    right = min(frame_width, x + width + pad_x)
    bottom = min(frame_height, y + height + pad_y)
    if right <= left or bottom <= top:
        return frame[0:0, 0:0].copy()
    return frame[top:bottom, left:right].copy()


def assess_face_quality(face_crop: np.ndarray) -> FaceQuality:
    """Measure focus and exposure with fast grayscale statistics."""
    if not isinstance(face_crop, np.ndarray) or face_crop.size == 0:
        return FaceQuality(blur_score=0.0, brightness=0.0, is_extreme_exposure=True)
    if face_crop.ndim == 2:
        gray = face_crop
    elif face_crop.ndim == 3 and face_crop.shape[2] == 3:
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("face_crop must be a grayscale or BGR image")
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    # Keep ordinary dim and bright conditions, rejecting only near-black/washed-out frames.
    extreme = brightness < 5.0 or brightness > 250.0
    return FaceQuality(blur_score=blur_score, brightness=brightness, is_extreme_exposure=extreme)


def preprocess_face(
    frame: np.ndarray,
    bounding_box: tuple[int, int, int, int],
    padding: float = 0.08,
    output_size: tuple[int, int] | None = None,
    reject_poor_quality: bool = False,
    min_blur_score: float = 3.0,
) -> np.ndarray:
    """Crop a detected face, optionally resize it, and optionally enforce quality.

    This function does not align facial landmarks or create recognition features.
    Leave ``output_size`` unset for a source-resolution crop.
    """
    crop = crop_face(frame, bounding_box, padding=padding)
    if crop.size == 0:
        raise ValueError("bounding_box does not intersect the frame")
    quality = assess_face_quality(crop)
    if reject_poor_quality and (quality.blur_score < min_blur_score or quality.is_extreme_exposure):
        raise ValueError("face crop is too blurry or extremely under/over-exposed")
    if output_size is not None:
        width, height = output_size
        if width < 1 or height < 1:
            raise ValueError("output_size dimensions must be positive")
        interpolation = cv2.INTER_AREA if crop.shape[1] > width or crop.shape[0] > height else cv2.INTER_CUBIC
        crop = cv2.resize(crop, (width, height), interpolation=interpolation)
    return crop
