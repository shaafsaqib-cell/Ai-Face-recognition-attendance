"""Run the full, local attendance engine against a live webcam."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from attendance.factory import (
    DEFAULT_LBP_MODEL,
    DEFAULT_RECOGNITION_CALIBRATION,
    create_engine,
)
from attendance.manager import DEFAULT_DATABASE_PATH, close_session, get_attendance, start_session
from detection.face_detector import DEFAULT_MODEL_PATH as DEFAULT_YUNET_MODEL
from liveness.landmarks import DEFAULT_LBF_MODEL
from recognition.embeddings import DEFAULT_SFACE_MODEL_PATH


def _color(status: str) -> tuple[int, int, int]:
    if status in {"attendance_marked", "already_marked"}:
        return (30, 200, 40)
    if status in {"rejected_unknown", "rejected_spoof"}:
        return (30, 30, 230)
    if status == "manual_review":
        return (0, 150, 255)
    return (0, 220, 255)


def _action_text(action: str | None) -> str:
    return {"blink": "Blink", "turn_left": "Turn head LEFT", "turn_right": "Turn head RIGHT"}.get(action, "")


def main() -> int:
    parser = argparse.ArgumentParser(description="Start full automatic attendance from a webcam.")
    parser.add_argument("--session-id", required=True, help="Unique class-session ID, e.g. AI-2026-12-12-01")
    parser.add_argument("--course-section", default="")
    parser.add_argument("--course-id", required=True, help="Existing active course ID")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE_PATH)
    parser.add_argument("--yunet-model", type=Path, default=DEFAULT_YUNET_MODEL)
    parser.add_argument("--sface-model", type=Path, default=DEFAULT_SFACE_MODEL_PATH)
    parser.add_argument("--recognition-calibration", type=Path, default=DEFAULT_RECOGNITION_CALIBRATION)
    parser.add_argument("--lbf-model", type=Path, default=DEFAULT_LBF_MODEL)
    parser.add_argument("--lbp-model", type=Path, default=DEFAULT_LBP_MODEL)
    parser.add_argument("--challenge-timeout", type=float, default=8.0)
    parser.add_argument("--ambiguity-margin", type=float, help="Override calibrated SFace top-two margin")
    parser.add_argument("--blink-open-ear", type=float, default=0.21)
    parser.add_argument("--head-turn-threshold", type=float, default=0.16)
    args = parser.parse_args()
    try:
        engine = create_engine(
            args.database, args.yunet_model, args.sface_model, args.recognition_calibration,
            args.lbf_model, args.lbp_model, args.challenge_timeout, args.ambiguity_margin,
            args.blink_open_ear, args.head_turn_threshold,
        )
        start_session(args.session_id, args.course_section, args.database, course_id=args.course_id)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    camera = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else 0)
    if not camera.isOpened():
        camera.release()
        close_session(args.session_id, args.database)
        parser.error(f"Could not open webcam index {args.camera}.")
    print(f"Attendance session {args.session_id!r} started. Press Q to close and end the session.")
    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                print("Camera frame could not be read; stopping attendance capture.")
                break
            frame = cv2.flip(frame, 1)
            try:
                result = engine.process_frame(frame, args.session_id, allow_attendance=True)
            except (RuntimeError, ValueError) as exc:
                print(f"Frame processing failed closed: {exc}")
                continue
            canvas = frame.copy()
            for person in result.faces:
                x, y, width, height = person.bbox
                color = _color(person.status)
                cv2.rectangle(canvas, (x, y), (x + width, y + height), color, 2)
                label = person.student_id or person.candidate_student_id or person.status
                cv2.putText(canvas, str(label)[:35], (x, max(22, y - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, color, 2, cv2.LINE_AA)
                details = f"{person.status} | motion={person.motion_status} | texture={person.texture_status}"
                cv2.putText(canvas, details[:95], (x, min(canvas.shape[0] - 8, y + height + 18)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
                action = _action_text(person.motion_action)
                if action and person.motion_status == "pending":
                    cv2.putText(canvas, action, (x, min(canvas.shape[0] - 28, y + height + 38)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, f"Frame {result.frame_index} | {result.frame_processing_ms:.1f} ms",
                        (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("Automated attendance - Q to close", canvas)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
        print("Session attendance:")
        for row in get_attendance(args.session_id, args.database):
            print(f"{row['roll_no'] or row['student_id']}  {row['full_name']}  {row['timestamp']}")
        return 0
    finally:
        camera.release()
        cv2.destroyAllWindows()
        engine.finalize(args.session_id)
        close_session(args.session_id, args.database)


if __name__ == "__main__":
    raise SystemExit(main())
