"""Create encrypted SFace templates from a student's consented enrollment folder."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from detection.face_detector import DEFAULT_MODEL_PATH as DEFAULT_YUNET_MODEL, FaceDetector, FaceDetectorError
from recognition.embeddings import DEFAULT_SFACE_MODEL_PATH, EmbeddingError, SFaceEmbedder
from recognition.service import FaceRecognitionService
from recognition.store import DEFAULT_DATABASE_PATH, EmbeddingStoreError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract and encrypt SFace templates from an enrolled student folder.")
    parser.add_argument("student_id", help="Student ID already registered with written consent")
    parser.add_argument("--images", type=Path, help="Override the default data/enrollment/<student_id> folder")
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE_PATH)
    parser.add_argument("--yunet-model", type=Path, default=DEFAULT_YUNET_MODEL)
    parser.add_argument("--sface-model", type=Path, default=DEFAULT_SFACE_MODEL_PATH)
    args = parser.parse_args()
    image_dir = args.images or PROJECT_ROOT / "data" / "enrollment" / args.student_id
    if not image_dir.is_dir():
        parser.error(f"Enrollment image folder not found: {image_dir}")
    image_paths = sorted(path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if not image_paths:
        parser.error(f"No supported face images found in {image_dir}")
    try:
        detector = FaceDetector(args.yunet_model)
        embedder = SFaceEmbedder(args.sface_model)
        service = FaceRecognitionService(embedder, args.database)
    except (FaceDetectorError, EmbeddingError, ValueError) as exc:
        parser.error(str(exc))

    added = duplicates = skipped = 0
    for image_path in image_paths:
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if frame is None:
            print(f"SKIP {image_path.name}: unreadable image")
            skipped += 1
            continue
        try:
            faces = detector.detect(frame).faces
            if len(faces) != 1:
                print(f"SKIP {image_path.name}: expected one face, found {len(faces)}")
                skipped += 1
                continue
            result = service.enroll(args.student_id, faces[0])
            if result.added:
                added += 1
                print(f"STORED {image_path.name}: encrypted SFace template")
            else:
                duplicates += 1
                print(f"DUPLICATE {image_path.name}: {result.reason}")
        except (FaceDetectorError, EmbeddingError, EmbeddingStoreError, RuntimeError, ValueError) as exc:
            print(f"SKIP {image_path.name}: {exc}")
            skipped += 1
    print(f"Done: {added} stored, {duplicates} duplicate(s), {skipped} skipped.")
    return 0 if added > 0 or duplicates > 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
