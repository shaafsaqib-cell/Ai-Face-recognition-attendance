"""Eye Aspect Ratio (EAR) and temporal blink challenge tracking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BlinkUpdate:
    ear: float
    eyes_open: bool
    blink_completed: bool
    state: str
    left_ear: float
    right_ear: float


def eye_aspect_ratio(eye_points: np.ndarray) -> float:
    """Compute EAR from six eye contour points ordered around the eyelid."""
    points = np.asarray(eye_points, dtype=np.float32)
    if points.shape != (6, 2) or not np.isfinite(points).all():
        raise ValueError("An eye must contain six finite (x, y) landmark points.")
    vertical_a = float(np.linalg.norm(points[1] - points[5]))
    vertical_b = float(np.linalg.norm(points[2] - points[4]))
    horizontal = float(np.linalg.norm(points[0] - points[3]))
    if horizontal <= 1e-6:
        raise ValueError("Eye landmarks have no measurable horizontal width.")
    return (vertical_a + vertical_b) / (2.0 * horizontal)


def mean_eye_aspect_ratio(landmarks: np.ndarray) -> float:
    """Compute mean EAR from the standard 68-point face landmark layout."""
    points = np.asarray(landmarks, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] < 48:
        raise ValueError("Expected at least 48 (x, y) facial landmarks.")
    return (eye_aspect_ratio(points[36:42]) + eye_aspect_ratio(points[42:48])) / 2.0


class BlinkDetector:
    """Require an open → closed → open transition across distinct frames.

    EAR cutoffs vary with camera position, glasses, and face shape. They are
    configurable; low confidence should lead to manual review rather than an
    automatic pass.
    """

    def __init__(self, open_ear: float = 0.21, closed_ratio: float = 0.72,
                 min_closed_frames: int = 1, max_closed_frames: int = 8) -> None:
        if open_ear <= 0 or not 0.0 < closed_ratio < 1.0:
            raise ValueError("EAR thresholds must be positive and closed_ratio must be in (0, 1).")
        if min_closed_frames < 1 or max_closed_frames < min_closed_frames:
            raise ValueError("Invalid closed-eye frame limits.")
        self.open_ear = float(open_ear)
        self.closed_ear = float(open_ear * closed_ratio)
        self.min_closed_frames = min_closed_frames
        self.max_closed_frames = max_closed_frames
        self.reset()

    def reset(self) -> None:
        self._saw_open = False
        self._closed_frames = 0
        self.completed = False

    def update(self, landmarks: np.ndarray) -> BlinkUpdate:
        points = np.asarray(landmarks, dtype=np.float32)
        if points.ndim != 2 or points.shape[0] < 48 or points.shape[1] != 2:
            raise ValueError("Expected at least 48 (x, y) facial landmarks.")
        left_ear = eye_aspect_ratio(points[36:42])
        right_ear = eye_aspect_ratio(points[42:48])
        ear = (left_ear + right_ear) / 2.0
        opened = left_ear >= self.open_ear and right_ear >= self.open_ear
        closed = left_ear <= self.closed_ear and right_ear <= self.closed_ear
        if ((left_ear <= self.closed_ear and right_ear >= self.open_ear)
                or (right_ear <= self.closed_ear and left_ear >= self.open_ear)):
            return BlinkUpdate(ear, False, False, "inconsistent_eye_landmarks", left_ear, right_ear)
        completed_now = False
        if self.completed:
            return BlinkUpdate(ear, opened, False, "complete", left_ear, right_ear)
        if opened:
            if self._closed_frames >= self.min_closed_frames:
                self.completed = True
                completed_now = True
            self._saw_open = True
            self._closed_frames = 0
            state = "complete" if completed_now else "open_seen"
        elif closed and self._saw_open:
            self._closed_frames += 1
            if self._closed_frames > self.max_closed_frames:
                self._saw_open = False
                self._closed_frames = 0
                state = "reset_after_long_closure"
            else:
                state = "closed"
        else:
            state = "transition"
        return BlinkUpdate(ear, opened, completed_now, state, left_ear, right_ear)


def detect_blink(frame_sequence, open_ear: float = 0.21) -> bool:
    """Convenience check for a sequence of 68-point landmark arrays."""
    detector = BlinkDetector(open_ear=open_ear)
    return any(detector.update(points).blink_completed for points in frame_sequence)


__all__ = ["BlinkDetector", "BlinkUpdate", "detect_blink", "eye_aspect_ratio", "mean_eye_aspect_ratio"]
