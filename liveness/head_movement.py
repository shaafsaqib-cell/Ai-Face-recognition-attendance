"""Head-turn challenge checks using YuNet's five facial landmarks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HeadMovementUpdate:
    ready: bool
    normalized_nose_shift: float | None
    movement_detected: bool
    state: str


class HeadMovementDetector:
    """Establish a short neutral baseline, then measure nose shift vs. eyes.

    The webcam demo mirrors its preview before detection, so left/right are the
    participant's own left/right. This is a simple yaw cue, not full 3D pose.
    """

    def __init__(self, baseline_frames: int = 3, turn_threshold: float = 0.16) -> None:
        if baseline_frames < 2 or not 0.05 <= turn_threshold <= 0.6:
            raise ValueError("Invalid baseline frame count or head-turn threshold.")
        self.baseline_frames = baseline_frames
        self.turn_threshold = float(turn_threshold)
        self.reset()

    def reset(self) -> None:
        self._baseline: list[float] = []
        self._baseline_value: float | None = None
        self._completed = False

    @staticmethod
    def _nose_ratio(landmarks) -> float:
        points = np.asarray(landmarks, dtype=np.float32)
        if points.shape != (5, 2) or not np.isfinite(points).all():
            raise ValueError("YuNet must provide five finite facial landmarks.")
        eye_distance = float(np.linalg.norm(points[1] - points[0]))
        if eye_distance < 8.0:
            raise ValueError("Eyes are too close together for a stable head-turn estimate.")
        eye_midpoint_x = float((points[0, 0] + points[1, 0]) / 2.0)
        return (float(points[2, 0]) - eye_midpoint_x) / eye_distance

    def update(self, landmarks, requested_action: str) -> HeadMovementUpdate:
        action = requested_action.strip().lower()
        if action not in {"turn_left", "turn_right"}:
            raise ValueError("requested_action must be turn_left or turn_right.")
        ratio = self._nose_ratio(landmarks)
        if self._completed:
            return HeadMovementUpdate(True, ratio - (self._baseline_value or 0.0), False, "complete")
        if self._baseline_value is None:
            self._baseline.append(ratio)
            if len(self._baseline) < self.baseline_frames:
                return HeadMovementUpdate(False, None, False, "collecting_neutral_baseline")
            self._baseline_value = float(np.median(self._baseline))
            return HeadMovementUpdate(True, 0.0, False, "baseline_ready")
        shift = ratio - self._baseline_value
        turned = shift <= -self.turn_threshold if action == "turn_left" else shift >= self.turn_threshold
        if turned:
            self._completed = True
        return HeadMovementUpdate(True, shift, turned, "turn_detected" if turned else "waiting_for_turn")


def assess_head_movement(frame_sequence, challenge: str, turn_threshold: float = 0.16) -> bool:
    """Convenience check for a sequence of YuNet five-point landmark arrays."""
    detector = HeadMovementDetector(turn_threshold=turn_threshold)
    return any(detector.update(points, challenge).movement_detected for points in frame_sequence)


__all__ = ["HeadMovementDetector", "HeadMovementUpdate", "assess_head_movement"]
