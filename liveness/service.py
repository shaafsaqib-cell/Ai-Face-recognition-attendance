"""Stateful blink/head-turn challenge-response over a webcam frame sequence."""

from __future__ import annotations

import hashlib
import time

import cv2
import numpy as np

from detection.face_detector import FaceDetection
from liveness.blink_detection import BlinkDetector
from liveness.challenge import ChallengeAction, ChallengeGenerator, LivenessChallenge
from liveness.decision import LivenessResult, make_result
from liveness.head_movement import HeadMovementDetector
from liveness.landmarks import FacialLandmarkTracker, LandmarkError


class LivenessChallengeService:
    """Accept a requested motion only after a fresh, timed multi-frame response.

    A successful challenge ID can be consumed only once by this service
    instance. Fresh unpredictable actions make simple fixed clips less useful;
    this is not a cryptographic anti-replay guarantee against an adaptive video
    or a replay containing the requested motion.
    """

    def __init__(self, landmark_tracker: FacialLandmarkTracker,
                 challenge_generator: ChallengeGenerator | None = None,
                 min_unique_frames: int = 3, max_missing_face_frames: int = 2,
                 blink_detector: BlinkDetector | None = None,
                 head_detector: HeadMovementDetector | None = None) -> None:
        if min_unique_frames < 3:
            raise ValueError("At least three distinct frames are required.")
        self.landmark_tracker = landmark_tracker
        self.generator = challenge_generator or ChallengeGenerator()
        self.min_unique_frames = min_unique_frames
        self.max_missing_face_frames = max_missing_face_frames
        self._used_challenge_ids: set[str] = set()
        self._challenge: LivenessChallenge | None = None
        self._started_at = 0.0
        self._frame_digests: set[bytes] = set()
        self._last_bbox: tuple[int, int, int, int] | None = None
        self._missing = 0
        self._result: LivenessResult | None = None
        self.blink_detector = blink_detector or BlinkDetector()
        self.head_detector = head_detector or HeadMovementDetector()

    @property
    def challenge(self) -> LivenessChallenge | None:
        return self._challenge

    def begin(self) -> LivenessChallenge:
        """Start a new random action challenge and reset temporal trackers."""
        challenge = self.generator.create()
        if challenge.challenge_id in self._used_challenge_ids:
            # Token collisions are vanishingly unlikely; fail closed regardless.
            raise RuntimeError("Challenge nonce was already used; create a new service instance.")
        self._challenge = challenge
        self._started_at = time.monotonic()
        self._frame_digests.clear()
        self._last_bbox = None
        self._missing = 0
        self._result = None
        self.blink_detector.reset()
        self.head_detector.reset()
        return challenge

    @staticmethod
    def _frame_digest(frame: np.ndarray) -> bytes:
        small = cv2.resize(frame, (32, 32), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return hashlib.blake2b(gray.tobytes(), digest_size=16).digest()

    def _finish(self, status: str, score: float, reason: str,
                manual_review: bool = False) -> LivenessResult:
        assert self._challenge is not None
        elapsed = (time.monotonic() - self._started_at) * 1000.0
        self._used_challenge_ids.add(self._challenge.challenge_id)
        self._result = make_result(
            self._challenge.challenge_id, self._challenge.action.value,
            elapsed, len(self._frame_digests), status, score, reason, manual_review,
        )
        return self._result

    def update(self, frame: np.ndarray, faces: list[FaceDetection]) -> LivenessResult | None:
        """Process one new frame; return None while the challenge is pending.

        Provide the YuNet faces from this same frame. More or fewer than one
        face is not safe to associate with the challenge and triggers review.
        """
        if self._challenge is None:
            raise RuntimeError("Call begin() before updating the challenge.")
        if self._result is not None:
            return self._result
        now = time.monotonic()
        if now >= self._challenge.expires_at:
            return self._finish("rejected", 0.0, "Challenge expired before completion.")
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
            return self._finish("manual_review", 0.0, "Invalid camera frame; manual review required.", True)
        if not faces:
            self._missing += 1
            if self._missing > self.max_missing_face_frames:
                return self._finish("manual_review", 0.0, "Face tracking was lost; manual review required.", True)
            return None
        if len(faces) != 1:
            return self._finish("manual_review", 0.0, "Expected exactly one face during challenge; manual review required.", True)
        face = faces[0]
        if self._last_bbox is not None:
            old_x, old_y, old_w, old_h = self._last_bbox
            x, y, width, height = face.bbox
            old_center = (old_x + old_w / 2.0, old_y + old_h / 2.0)
            center = (x + width / 2.0, y + height / 2.0)
            face_scale = max(1.0, (old_w + width) / 2.0)
            displacement = float(np.linalg.norm(np.asarray(center) - np.asarray(old_center))) / face_scale
            size_ratio = width / max(1.0, old_w)
            if displacement > 1.25 or not 0.5 <= size_ratio <= 2.0:
                return self._finish("manual_review", 0.0,
                                    "Face tracking changed abruptly during the challenge; manual review required.", True)
        digest = self._frame_digest(frame)
        if digest in self._frame_digests:
            return None
        self._frame_digests.add(digest)
        self._last_bbox = face.bbox
        self._missing = 0
        try:
            if self._challenge.action == ChallengeAction.BLINK:
                points = self.landmark_tracker.track(frame, face)
                update = self.blink_detector.update(points)
                if update.state == "inconsistent_eye_landmarks":
                    return self._finish("manual_review", 0.0,
                                        "Eye landmarks disagree, possibly due to occlusion or glasses reflection; manual review required.",
                                        True)
                if update.blink_completed and len(self._frame_digests) >= self.min_unique_frames:
                    return self._finish("live", 0.90, "Open → closed → open eye transition detected across distinct frames.")
            else:
                update = self.head_detector.update(face.landmarks, self._challenge.action.value)
                if update.movement_detected:
                    return self._finish("live", 0.85, "Requested head turn detected relative to the neutral baseline.")
        except (LandmarkError, ValueError) as exc:
            return self._finish("manual_review", 0.0, f"Landmark tracking failed: {exc}", True)
        return None

    def reject_timeout(self) -> LivenessResult:
        """Finish an unanswered challenge as a rejection (also used by UI close)."""
        if self._challenge is None:
            raise RuntimeError("No liveness challenge is active.")
        if self._result is not None:
            return self._result
        return self._finish("rejected", 0.0, "Challenge was not completed.")


__all__ = ["LivenessChallengeService"]
