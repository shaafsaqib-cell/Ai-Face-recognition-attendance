"""Live webcam demo for YuNet; press Q or Esc to stop.

Run from the project root with ``python -m detection.webcam_test``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from detection.face_detector import DEFAULT_MODEL_PATH, FaceDetector, FaceDetectorError, draw_detections


def open_camera(index: int) -> cv2.VideoCapture:
    """Try Windows DirectShow first, then OpenCV's automatic backend."""
    camera = cv2.VideoCapture(index, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(index)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(index)
    return camera


def main() -> int:
    parser = argparse.ArgumentParser(description="Live YuNet webcam face detection.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="YuNet ONNX model path")
    parser.add_argument("--width", type=int, default=1280, help="Requested webcam width")
    parser.add_argument("--height", type=int, default=720, help="Requested webcam height")
    args = parser.parse_args()

    try:
        detector = FaceDetector(args.model)
    except FaceDetectorError as exc:
        parser.error(str(exc))
    camera = open_camera(args.camera)
    if not camera.isOpened():
        print(f"Could not open camera {args.camera}. Check that it is connected and not in use.")
        return 1
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    print("Webcam ready. Press Q or Esc in the video window to quit.")
    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                print("Camera stopped returning frames; ending webcam preview.")
                break
            try:
                result = detector.detect(frame)
            except FaceDetectorError as exc:
                print(f"Detection error: {exc}")
                break
            display = draw_detections(frame, result)
            status = f"{len(result.faces)} face(s) | {result.elapsed_ms:.1f} ms"
            if result.skipped_duplicate:
                status += " | repeated frame"
            cv2.putText(display, status, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 240, 240), 2)
            cv2.imshow("YuNet webcam test", display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    except cv2.error as exc:
        print(f"Webcam display error: {exc}")
        return 1
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
