"""Run YuNet on one image, save its annotated copy, and save face crops.

Example from the project root:
    python -m detection.image_test path\to\classroom.jpg --show
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from detection.face_detector import DEFAULT_MODEL_PATH, FaceDetector, FaceDetectorError, draw_detections


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect faces in one image with YuNet.")
    parser.add_argument("image", type=Path, help="Input image file")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="YuNet ONNX model path")
    parser.add_argument("--output", type=Path, default=Path("outputs/detection_result.jpg"))
    parser.add_argument("--crops", type=Path, default=Path("outputs/face_crops"))
    parser.add_argument("--show", action="store_true", help="Display the annotated result")
    args = parser.parse_args()

    frame = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if frame is None:
        parser.error(f"Could not read image: {args.image}")
    try:
        detector = FaceDetector(args.model)
        result = detector.detect(frame)
    except FaceDetectorError as exc:
        parser.error(str(exc))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.crops.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), draw_detections(frame, result)):
        parser.error(f"Could not write annotated result: {args.output}")
    for index, face in enumerate(result.faces, start=1):
        crop_path = args.crops / f"{args.image.stem}_face_{index:02d}.jpg"
        cv2.imwrite(str(crop_path), face.crop)
        print(f"Face {index}: confidence={face.confidence:.3f}, box={face.bbox}, crop={crop_path}")
    print(f"Found {len(result.faces)} face(s) in {result.elapsed_ms:.2f} ms.")
    print(f"Annotated image: {args.output}")
    if args.show:
        cv2.imshow("YuNet face detections", draw_detections(frame, result))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
