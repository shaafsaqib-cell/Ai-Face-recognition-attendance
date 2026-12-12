"""Run the complete decision engine on a saved video without marking attendance."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import cv2
import numpy as np

from attendance.factory import DEFAULT_LBP_MODEL, DEFAULT_RECOGNITION_CALIBRATION, create_engine
from attendance.manager import DEFAULT_DATABASE_PATH
from detection.face_detector import DEFAULT_MODEL_PATH as DEFAULT_YUNET_MODEL
from liveness.landmarks import DEFAULT_LBF_MODEL
from recognition.embeddings import DEFAULT_SFACE_MODEL_PATH


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the full attendance pipeline over a saved video (dry run).")
    parser.add_argument("video", type=Path)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE_PATH)
    parser.add_argument("--yunet-model", type=Path, default=DEFAULT_YUNET_MODEL)
    parser.add_argument("--sface-model", type=Path, default=DEFAULT_SFACE_MODEL_PATH)
    parser.add_argument("--recognition-calibration", type=Path, default=DEFAULT_RECOGNITION_CALIBRATION)
    parser.add_argument("--lbf-model", type=Path, default=DEFAULT_LBF_MODEL)
    parser.add_argument("--lbp-model", type=Path, default=DEFAULT_LBP_MODEL)
    parser.add_argument("--challenge-timeout", type=float, default=8.0)
    parser.add_argument("--ambiguity-margin", type=float)
    parser.add_argument("--blink-open-ear", type=float, default=0.21)
    parser.add_argument("--head-turn-threshold", type=float, default=0.16)
    parser.add_argument("--challenge-action", choices=("blink", "turn_left", "turn_right"),
                        help="Fix action for repeatable video testing; default remains random")
    parser.add_argument("--max-frames", type=int, default=0, help="0 processes the whole video")
    parser.add_argument("--show", action="store_true", help="Display annotated frames; Q stops early")
    parser.add_argument("--report", type=Path, default=Path("outputs/attendance_video_report.json"))
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"Video file does not exist: {args.video}")
    try:
        engine = create_engine(
            args.database, args.yunet_model, args.sface_model, args.recognition_calibration,
            args.lbf_model, args.lbp_model, args.challenge_timeout, args.ambiguity_margin,
            args.blink_open_ear, args.head_turn_threshold, args.challenge_action,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        capture.release()
        parser.error(f"Could not decode video: {args.video}")

    statuses: Counter[str] = Counter()
    frame_latencies: list[float] = []
    person_latencies: list[float] = []
    challenge_actions: dict[str, str] = {}
    frame_count = 0
    read_start = time.perf_counter()
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            frame = cv2.flip(frame, 1)
            try:
                result = engine.process_frame(frame, session_id=None, allow_attendance=False)
            except (RuntimeError, ValueError) as exc:
                statuses["frame_error"] += 1
                print(f"Frame {frame_count + 1}: failed closed: {exc}")
                continue
            frame_count += 1
            frame_latencies.append(result.frame_processing_ms)
            for person in result.faces:
                statuses[person.status] += 1
                person_latencies.append(person.person_processing_ms)
                if person.motion_action and person.track_id not in challenge_actions:
                    challenge_actions[person.track_id] = person.motion_action
                    print(f"Track {person.track_id}: randomized motion action is {person.motion_action}.")
            if args.show:
                canvas = frame.copy()
                for person in result.faces:
                    x, y, width, height = person.bbox
                    color = (0, 200, 40) if person.status in {"eligible", "attendance_marked"} else (0, 165, 255)
                    cv2.rectangle(canvas, (x, y), (x + width, y + height), color, 2)
                    label = f"{person.status} | M:{person.motion_status} T:{person.texture_status}"
                    cv2.putText(canvas, label[:90], (x, max(20, y - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                                0.45, color, 1, cv2.LINE_AA)
                    action = person.motion_action or ""
                    if action and person.motion_status == "pending":
                        cv2.putText(canvas, f"Challenge: {action}", (x, min(canvas.shape[0] - 8, y + height + 18)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(canvas, f"Dry run | frame {frame_count} | {result.frame_processing_ms:.1f} ms",
                            (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow("Attendance pipeline video dry run - Q to stop", canvas)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            if args.max_frames > 0 and frame_count >= args.max_frames:
                break
    finally:
        capture.release()
        if args.show:
            cv2.destroyAllWindows()

    finalized_challenges = engine.finalize()
    total_seconds = time.perf_counter() - read_start
    report = {
        "mode": "saved_video_dry_run_no_attendance_marking",
        "frames_processed": frame_count,
        "face_frame_decision_counts": dict(sorted(statuses.items())),
        "mean_frame_processing_ms": float(np.mean(frame_latencies)) if frame_latencies else None,
        "p95_frame_processing_ms": float(np.percentile(frame_latencies, 95)) if frame_latencies else None,
        "mean_person_processing_ms": float(np.mean(person_latencies)) if person_latencies else None,
        "runtime_seconds": total_seconds,
        "challenge_tracks": len(challenge_actions),
        "finalized_challenge_results": finalized_challenges,
        "note": "Counts are per face-frame, not unique people; uncertain/pending cases are not attendance. No image or identity values are in this report.",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved dry-run summary to {args.report}")
    return 0 if frame_count else 2


if __name__ == "__main__":
    raise SystemExit(main())
