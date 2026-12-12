"""Interactive local webcam demo for blink/head-turn challenge response."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from detection.face_detector import DEFAULT_MODEL_PATH as DEFAULT_YUNET_MODEL, FaceDetector, FaceDetectorError
from liveness.challenge import ChallengeAction, ChallengeGenerator
from liveness.landmarks import DEFAULT_LBF_MODEL, FacialLandmarkTracker, LandmarkError
from liveness.service import LivenessChallengeService


def _prompt(action: ChallengeAction) -> str:
    if action == ChallengeAction.BLINK:
        return "Challenge: blink naturally (open, close, reopen)"
    direction = "LEFT" if action == ChallengeAction.TURN_LEFT else "RIGHT"
    return f"Look straight for baseline, then turn your head {direction}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a local blink/head movement liveness challenge.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--yunet-model", type=Path, default=DEFAULT_YUNET_MODEL)
    parser.add_argument("--lbf-model", type=Path, default=DEFAULT_LBF_MODEL)
    parser.add_argument("--timeout", type=float, default=8.0)
    parser.add_argument("--auto-retry", action="store_true", help="Start a new random challenge after each result")
    args = parser.parse_args()
    try:
        detector = FaceDetector(args.yunet_model, skip_duplicate_frames=False)
        landmarks = FacialLandmarkTracker(args.lbf_model)
        service = LivenessChallengeService(landmarks, ChallengeGenerator(timeout_seconds=args.timeout))
    except (FaceDetectorError, LandmarkError, ValueError) as exc:
        parser.error(str(exc))

    camera = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else 0)
    if not camera.isOpened():
        camera.release()
        parser.error(f"Could not open webcam index {args.camera}.")
    challenge = service.begin()
    last_result = None
    print(_prompt(challenge.action))
    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                print("Camera frame could not be read; challenge rejected.")
                if last_result is None:
                    last_result = service.reject_timeout()
                break
            # Mirror before detection so on-screen left/right match the participant's view.
            frame = cv2.flip(frame, 1)
            try:
                batch = detector.detect(frame)
                last_result = service.update(frame, batch.faces)
            except (FaceDetectorError, RuntimeError) as exc:
                print(f"Liveness check failed: {exc}")
                break

            canvas = frame.copy()
            for face in batch.faces:
                x, y, width, height = face.bbox
                cv2.rectangle(canvas, (x, y), (x + width, y + height), (40, 210, 60), 2)
            cv2.putText(canvas, _prompt(challenge.action), (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (20, 220, 250), 2, cv2.LINE_AA)
            remaining = max(0.0, challenge.expires_at - time.monotonic())
            cv2.putText(canvas, f"Time remaining: {remaining:.1f}s | faces: {len(batch.faces)}",
                        (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            message = "Show one face; press Q to quit"
            if last_result is not None:
                message = f"{last_result.status.upper()}: {last_result.reason} ({last_result.elapsed_ms:.0f} ms)"
            cv2.putText(canvas, message[:100], (15, canvas.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.48, (40, 240, 80) if last_result and last_result.is_live else (0, 200, 255),
                        1, cv2.LINE_AA)
            cv2.imshow("Liveness challenge - Q to quit", canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                if last_result is None:
                    last_result = service.reject_timeout()
                break
            if last_result is not None:
                if args.auto_retry:
                    cv2.waitKey(700)
                    challenge = service.begin()
                    last_result = None
                    print(_prompt(challenge.action))
                else:
                    cv2.waitKey(1200)
                    break
        if last_result is not None:
            print(f"Decision: {last_result.status}; score={last_result.score:.2f}; "
                  f"time={last_result.elapsed_ms:.1f} ms; reason={last_result.reason}")
            return 0 if last_result.is_live else 1
        return 2
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
