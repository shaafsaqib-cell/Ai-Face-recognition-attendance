"""Fail-closed frame-to-attendance decision engine."""

from __future__ import annotations

from dataclasses import dataclass, replace
import time
from typing import Any

import numpy as np

from attendance.manager import AttendanceError, mark_present, record_decision_event, session_is_open
from detection.face_detector import DetectionBatch, FaceDetection, FaceDetector
from detection.preprocessing import assess_face_quality
from liveness.blink_detection import BlinkDetector
from liveness.challenge import ChallengeAction, ChallengeGenerator
from liveness.head_movement import HeadMovementDetector
from liveness.landmarks import FacialLandmarkTracker
from liveness.lbp_texture import LBPSpoofClassifier, TextureDecision
from liveness.service import LivenessChallengeService
from recognition.service import FaceRecognitionService, RecognitionResult


@dataclass(frozen=True)
class PersonDecision:
    track_id: str
    bbox: tuple[int, int, int, int]
    status: str
    student_id: str | None
    candidate_student_id: str | None
    recognition_status: str
    recognition_score: float | None
    recognition_latency_ms: float
    motion_status: str
    motion_score: float | None
    motion_action: str | None
    motion_elapsed_ms: float | None
    texture_status: str
    texture_score: float | None
    reasons: tuple[str, ...]
    person_processing_ms: float
    frame_processing_ms: float = 0.0
    attendance_marked: bool = False


@dataclass(frozen=True)
class FrameDecision:
    frame_index: int
    faces: tuple[PersonDecision, ...]
    detection_ms: float
    frame_processing_ms: float
    skipped_duplicate: bool


@dataclass
class _Track:
    track_id: str
    bbox: tuple[int, int, int, int]
    last_seen: float
    student_id: str | None = None
    motion_service: LivenessChallengeService | None = None
    motion_action: str | None = None
    motion_result: Any = None
    ambiguous: bool = False
    identity_conflict: bool = False
    last_audit_signature: tuple | None = None


class AttendanceDecisionEngine:
    """Combine YuNet, SFace, motion challenge, LBP, and attendance persistence.

    Attendance is recorded only if image quality, calibrated identity matching,
    challenge-response motion, and validation-trained LBP all pass. This class
    stores decision metadata only; it never writes camera frames or embeddings.
    """

    def __init__(self, detector: FaceDetector, recognition: FaceRecognitionService,
                 landmark_tracker: FacialLandmarkTracker, texture: LBPSpoofClassifier,
                 database_path: str, min_face_size: tuple[int, int] = (40, 40),
                 min_blur_score: float = 3.0, min_detection_confidence: float = 0.75,
                 challenge_timeout_seconds: float = 8.0, blink_open_ear: float = 0.21,
                 head_turn_threshold: float = 0.16, audit_events: bool = True,
                 challenge_actions: tuple[ChallengeAction, ...] | None = None) -> None:
        self.detector = detector
        self.recognition = recognition
        self.landmark_tracker = landmark_tracker
        self.texture = texture
        self.database_path = database_path
        self.min_face_size = min_face_size
        self.min_blur_score = min_blur_score
        self.min_detection_confidence = min_detection_confidence
        self.challenge_timeout_seconds = challenge_timeout_seconds
        self.blink_open_ear = blink_open_ear
        self.head_turn_threshold = head_turn_threshold
        self.audit_events = audit_events
        self.challenge_actions = challenge_actions
        self._tracks: dict[str, _Track] = {}
        self._next_track = 1
        self._frame_index = 0

    def _new_track(self, face: FaceDetection, now: float) -> _Track:
        track_id = f"P{self._next_track:05d}"
        self._next_track += 1
        track = _Track(track_id=track_id, bbox=face.bbox, last_seen=now)
        self._tracks[track_id] = track
        return track

    @staticmethod
    def _association_score(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> float | None:
        ax, ay, aw, ah = first
        bx, by, bw, bh = second
        ac = (ax + aw / 2.0, ay + ah / 2.0)
        bc = (bx + bw / 2.0, by + bh / 2.0)
        scale = max(1.0, (aw + bw) / 2.0)
        distance = float(np.linalg.norm(np.asarray(ac) - np.asarray(bc))) / scale
        ratio = bw / max(1.0, aw)
        if distance > 1.25 or not 0.5 <= ratio <= 2.0:
            return None
        left, top = max(ax, bx), max(ay, by)
        right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
        intersection = max(0, right - left) * max(0, bottom - top)
        union = aw * ah + bw * bh - intersection
        overlap = intersection / union if union > 0 else 0.0
        return overlap + max(0.0, 1.0 - distance / 1.25) * 0.25

    def _associate_faces(self, faces: list[FaceDetection], now: float) -> list[_Track]:
        """Greedy IoU/center association; ambiguous track continuity fails closed."""
        for track_id, track in list(self._tracks.items()):
            if now - track.last_seen > max(20.0, self.challenge_timeout_seconds * 2.0):
                del self._tracks[track_id]
        assignments: list[_Track] = []
        used: set[str] = set()
        for face in faces:
            candidates = []
            for track in self._tracks.values():
                if track.track_id in used or now - track.last_seen > 2.0:
                    continue
                score = self._association_score(track.bbox, face.bbox)
                if score is not None:
                    candidates.append((score, track))
            candidates.sort(key=lambda item: item[0], reverse=True)
            if not candidates:
                track = self._new_track(face, now)
            else:
                track = candidates[0][1]
                track.ambiguous = len(candidates) > 1 and candidates[0][0] - candidates[1][0] < 0.08
                track.bbox = face.bbox
                track.last_seen = now
            used.add(track.track_id)
            assignments.append(track)
        return assignments

    def _quality_problem(self, face: FaceDetection) -> str | None:
        if face.crop.shape[1] < self.min_face_size[0] or face.crop.shape[0] < self.min_face_size[1]:
            return "Face crop is too small; manual review required."
        if face.confidence < self.min_detection_confidence:
            return "Face detector confidence is low; manual review required."
        quality = assess_face_quality(face.crop)
        if quality.blur_score < self.min_blur_score:
            return "Face crop is blurry; manual review required."
        if quality.is_extreme_exposure:
            return "Face crop is too dark or washed out; manual review required."
        return None

    def _start_motion_challenge(self, track: _Track) -> None:
        track.motion_service = LivenessChallengeService(
            landmark_tracker=self.landmark_tracker,
            challenge_generator=ChallengeGenerator(timeout_seconds=self.challenge_timeout_seconds,
                                                  actions=self.challenge_actions),
            blink_detector=BlinkDetector(open_ear=self.blink_open_ear),
            head_detector=HeadMovementDetector(turn_threshold=self.head_turn_threshold),
        )
        challenge = track.motion_service.begin()
        track.motion_action = challenge.action.value

    @staticmethod
    def _motion_status(track: _Track) -> str:
        if track.motion_result is None:
            return "pending" if track.motion_service is not None else "not_started"
        return track.motion_result.status

    def _combine(self, recognition: RecognitionResult | None, motion_status: str,
                 texture: TextureDecision | None, quality_problem: str | None,
                 track: _Track, session_id: str | None) -> tuple[str, list[str], str | None]:
        if track.ambiguous:
            return "manual_review", ["Face-to-track association is ambiguous."], None
        if quality_problem:
            return "manual_review", [quality_problem], None
        if recognition is None:
            return "manual_review", ["Recognition could not be completed."], None
        if recognition.status == "unknown":
            return "rejected_unknown", [recognition.reason or "No enrolled student passed the match threshold."], None
        if recognition.status != "recognized" or not recognition.student_id:
            return "manual_review", [recognition.reason or "Recognition is uncertain and requires review."], recognition.candidate_student_id
        if track.student_id and track.student_id != recognition.student_id:
            track.motion_service = None
            track.motion_result = None
            track.motion_action = None
            return "manual_review", ["Identity changed during an active face track; manual review required."], recognition.candidate_student_id
        track.student_id = recognition.student_id
        if track.motion_service is None:
            self._start_motion_challenge(track)
            motion_status = "pending"
        if texture is None:
            return "manual_review", ["Texture liveness could not be evaluated."], recognition.student_id

        motion_positive = motion_status == "live"
        texture_positive = texture.status == "bona_fide"
        motion_negative = motion_status == "rejected"
        texture_negative = texture.status == "spoof"
        if (motion_positive and texture_negative) or (motion_negative and texture_positive):
            return "manual_review", ["Motion and texture liveness signals conflict; human review required."], recognition.student_id
        if motion_negative or texture_negative:
            return "rejected_spoof", ["A liveness check failed; suspected presentation attack rejected."], recognition.student_id
        if motion_status == "manual_review" or texture.status == "uncertain":
            return "manual_review", ["Liveness evidence is uncertain; human review required.", texture.reason], recognition.student_id
        if motion_positive and texture_positive:
            if not session_id or not session_is_open(session_id, self.database_path):
                return "eligible_no_session", ["Identity and both liveness checks passed, but no open attendance session is selected."], recognition.student_id
            return "eligible", ["Identity, quality, motion challenge, and texture liveness all passed."], recognition.student_id
        return "pending_liveness", ["Recognition passed; motion challenge and texture checks are still pending."], recognition.student_id

    def process_frame(self, frame: np.ndarray, session_id: str | None = None,
                      allow_attendance: bool = False) -> FrameDecision:
        """Run detection and all per-face checks on one BGR frame."""
        frame_start = time.perf_counter()
        batch: DetectionBatch = self.detector.detect(frame)
        now = time.monotonic()
        tracks = self._associate_faces(batch.faces, now)
        decisions: list[PersonDecision] = []
        audit_queue: list[tuple[_Track, PersonDecision, dict[str, Any]]] = []
        present_track_ids = {track.track_id for track in tracks}
        for track in tracks:
            if track.ambiguous:
                track.identity_conflict = True
        for track in self._tracks.values():
            if track.track_id not in present_track_ids and track.motion_service is not None:
                was_pending = track.motion_result is None
                try:
                    missing_result = track.motion_service.update(frame, [])
                    if missing_result is not None:
                        track.motion_result = missing_result
                        if was_pending and missing_result.status == "manual_review" and self.audit_events:
                            try:
                                record_decision_event(
                                    session_id, track.track_id, track.student_id, "manual_review",
                                    [missing_result.reason],
                                    {"motion_status": missing_result.status,
                                     "motion_action": track.motion_action,
                                     "motion_score": missing_result.score,
                                     "face_tracking_lost": True},
                                    0.0, batch.elapsed_ms, self.database_path,
                                )
                            except AttendanceError:
                                pass
                except (RuntimeError, ValueError):
                    track.motion_result = None

        for face, track in zip(batch.faces, tracks):
            person_start = time.perf_counter()
            reasons: list[str] = []
            quality_problem = self._quality_problem(face)
            recognition: RecognitionResult | None = None
            texture_result: TextureDecision | None = None
            motion_elapsed: float | None = None
            motion_status = self._motion_status(track)
            candidate_id: str | None = None

            if quality_problem:
                status = "manual_review"
                reasons.append(quality_problem)
                candidate_id = track.student_id
            else:
                recognition = self.recognition.recognize(face)
                if track.ambiguous or track.identity_conflict:
                    status = "manual_review"
                    candidate_id = recognition.candidate_student_id or track.student_id
                    reasons.append("Face track previously changed identity; manual review required.")
                elif recognition.status == "recognized" and recognition.student_id:
                    if track.student_id and track.student_id != recognition.student_id:
                        track.identity_conflict = True
                        status = "manual_review"
                        candidate_id = recognition.student_id
                        reasons.append("Identity changed during an active face track; manual review required.")
                    else:
                        if track.motion_service is None:
                            self._start_motion_challenge(track)
                        started = time.perf_counter()
                        try:
                            # This track has its own temporal verifier; other faces in
                            # the frame are processed independently by their tracks.
                            track.motion_result = track.motion_service.update(frame, [face])
                        except (RuntimeError, ValueError) as exc:
                            reasons.append(f"Motion liveness failed safely: {exc}")
                            motion_status = "manual_review"
                        motion_elapsed = (time.perf_counter() - started) * 1000.0
                        if motion_status != "manual_review":
                            motion_status = self._motion_status(track)
                        texture_result = self.texture.classify(face)
                        status, combined_reasons, candidate_id = self._combine(
                            recognition, motion_status, texture_result, quality_problem, track, session_id)
                        reasons.extend(combined_reasons)
                else:
                    status, combined_reasons, candidate_id = self._combine(
                        recognition, motion_status, texture_result, quality_problem, track, session_id)
                    reasons.extend(combined_reasons)

            recognition_status = recognition.status if recognition is not None else "not_run"
            recognition_score = recognition.best_score if recognition is not None else None
            recognition_latency = recognition.latency_ms if recognition is not None else 0.0
            texture_status = texture_result.status if texture_result is not None else "not_run"
            texture_score = texture_result.bona_fide_score if texture_result is not None else None
            if recognition is not None and recognition.reason:
                reasons.append(f"recognition: {recognition.reason}")
            if texture_result is not None and texture_result.reason:
                reasons.append(f"texture: {texture_result.reason}")
            if track.motion_result is not None and track.motion_result.reason:
                reasons.append(f"motion: {track.motion_result.reason}")

            person_ms = (time.perf_counter() - person_start) * 1000.0
            if batch.faces:
                person_ms += batch.elapsed_ms / len(batch.faces)
            marked = False
            if status == "eligible" and allow_attendance:
                evidence = {
                    "quality_passed": True,
                    "recognition_status": recognition_status,
                    "recognition_score": recognition_score,
                    "recognition_threshold": self.recognition.threshold,
                    "motion_status": motion_status,
                    "motion_score": track.motion_result.score if track.motion_result else None,
                    "motion_action": track.motion_action,
                    "texture_status": texture_status,
                    "texture_score": texture_score,
                    "texture_threshold": self.texture.threshold,
                    "texture_uncertainty_margin": self.texture.uncertainty_margin,
                    "combined_status": "eligible",
                    "reasons": reasons,
                    "person_processing_ms": person_ms,
                }
                try:
                    marked = mark_present(session_id, recognition.student_id, evidence, self.database_path)
                    status = "attendance_marked" if marked else "already_marked"
                    if not marked:
                        reasons.append("Attendance was already recorded for this student in this session.")
                except (AttendanceError, ValueError) as exc:
                    status = "manual_review"
                    reasons.append(f"Attendance could not be recorded: {exc}")

            decision = PersonDecision(
                track_id=track.track_id,
                bbox=face.bbox,
                status=status,
                student_id=recognition.student_id if recognition and recognition.status == "recognized" else None,
                candidate_student_id=candidate_id,
                recognition_status=recognition_status,
                recognition_score=recognition_score,
                recognition_latency_ms=recognition_latency,
                motion_status=motion_status,
                motion_score=track.motion_result.score if track.motion_result else None,
                motion_action=track.motion_action,
                motion_elapsed_ms=(track.motion_result.elapsed_ms if track.motion_result else motion_elapsed),
                texture_status=texture_status,
                texture_score=texture_score,
                reasons=tuple(reasons),
                person_processing_ms=person_ms,
                attendance_marked=marked,
            )
            decisions.append(decision)
            evidence_for_audit = {
                "recognition_status": recognition_status,
                "recognition_score": recognition_score,
                "recognition_threshold": self.recognition.threshold,
                "motion_status": motion_status,
                "motion_score": decision.motion_score,
                "motion_action": track.motion_action,
                "texture_status": texture_status,
                "texture_score": texture_score,
                "texture_threshold": self.texture.threshold,
                "texture_uncertainty_margin": self.texture.uncertainty_margin,
            }
            signature = (decision.status, recognition_status, motion_status, texture_status, tuple(reasons))
            if self.audit_events and signature != track.last_audit_signature:
                audit_queue.append((track, decision, evidence_for_audit))
                track.last_audit_signature = signature

        self._frame_index += 1
        elapsed_ms = (time.perf_counter() - frame_start) * 1000.0
        decisions = [replace(item, frame_processing_ms=elapsed_ms) for item in decisions]
        for track, decision, evidence in audit_queue:
            try:
                record_decision_event(
                    session_id, track.track_id, decision.candidate_student_id,
                    decision.status, list(decision.reasons),
                    {**evidence, "frame_index": self._frame_index},
                    decision.person_processing_ms, elapsed_ms, self.database_path,
                )
            except AttendanceError:
                pass
        return FrameDecision(self._frame_index, tuple(decisions), batch.elapsed_ms, elapsed_ms,
                             batch.skipped_duplicate)

    def finalize(self, session_id: str | None = None) -> dict[str, int]:
        """Close unfinished motion challenges as failed and summarize the stream.

        This prevents a video/webcam stream ending with an unresolved challenge
        from being treated as a pass. It never adds attendance records.
        """
        counts = {"live": 0, "rejected": 0, "manual_review": 0}
        for track in self._tracks.values():
            if track.motion_service is None:
                continue
            if track.motion_result is None:
                track.motion_result = track.motion_service.reject_timeout()
            status = track.motion_result.status
            if status == "live":
                counts["live"] += 1
            elif status == "manual_review":
                counts["manual_review"] += 1
            else:
                counts["rejected"] += 1
            if self.audit_events and status == "rejected":
                try:
                    record_decision_event(
                        session_id, track.track_id, track.student_id, "rejected_spoof",
                        ["Stream ended before the requested liveness action completed."],
                        {"motion_status": status, "motion_action": track.motion_action,
                         "motion_score": track.motion_result.score, "finalized": True},
                        0.0, 0.0, self.database_path,
                    )
                except AttendanceError:
                    pass
        return counts


__all__ = ["AttendanceDecisionEngine", "FrameDecision", "PersonDecision"]
