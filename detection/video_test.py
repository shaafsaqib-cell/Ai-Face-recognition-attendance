"""Process an input video with YuNet; optionally save an annotated copy."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from detection.face_detector import DEFAULT_MODEL_PATH, FaceDetector, FaceDetectorError, draw_detections


def main() -> int:
    parser = argparse.ArgumentParser(description="Run YuNet face detection on a video file.")
    parser.add_argument("video", type=Path, help="Input video file")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output", type=Path, default=Path("outputs/detection_video.mp4"))
    parser.add_argument("--frame-step", type=int, default=1, help="Run detection on every Nth frame (1 = all frames)")
    parser.add_argument("--show", action="store_true", help="Display the annotated video")
    args = parser.parse_args()
    if args.frame_step < 1:
        parser.error("--frame-step must be at least 1")
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        print(f"Could not open video: {args.video}")
        return 1
    try:
        detector = FaceDetector(args.model)
    except FaceDetectorError as exc:
        capture.release()
        parser.error(str(exc))

    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0
    writer = None
    frame_index = 0
    last_result = None
    total_detection_ms = 0.0
    processed_frames = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            if frame_index % args.frame_step == 0 or last_result is None:
                try:
                    last_result = detector.detect(frame)
                except FaceDetectorError as exc:
                    print(f"Detection failed at video frame {frame_index}: {exc}")
                    return 1
                total_detection_ms += last_result.elapsed_ms
                if not last_result.skipped_duplicate:
                    processed_frames += 1
            annotated = draw_detections(frame, last_result)
            cv2.putText(
                annotated,
                f"Frame {frame_index} | {len(last_result.faces)} face(s) | {last_result.elapsed_ms:.1f} ms",
                (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 240, 240), 2,
            )
            if writer is None and args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(
                    str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
                )
                if not writer.isOpened():
                    print(f"Could not create output video: {args.output}")
                    return 1
            if writer is not None:
                writer.write(annotated)
            if args.show:
                cv2.imshow("YuNet video test", annotated)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            frame_index += 1
    except cv2.error as exc:
        print(f"Video processing error: {exc}")
        return 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    average_ms = total_detection_ms / processed_frames if processed_frames else 0.0
    print(f"Read {frame_index} frame(s); ran {processed_frames} detector pass(es). Average: {average_ms:.2f} ms/frame.")
    if writer is not None:
        print(f"Annotated video: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
