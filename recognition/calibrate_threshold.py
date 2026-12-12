"""Calibrate the cosine match threshold from local, labeled validation images.

Directory layout for each argument is one folder per identity, with still images
inside. Validation folders for unknown people must use identity labels that do
not appear in the enrollment folders.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from detection.face_detector import DEFAULT_MODEL_PATH as DEFAULT_YUNET_PATH, FaceDetector, FaceDetectorError
from recognition.calibration import CalibrationError, calibrate_threshold
from recognition.embeddings import DEFAULT_SFACE_MODEL_PATH, EmbeddingError, SFaceEmbedder

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def extract_labeled_embeddings(root: Path, detector: FaceDetector, embedder: SFaceEmbedder) -> tuple[list[np.ndarray], list[str]]:
    """Extract one SFace embedding from every single-face image in identity folders."""
    if not root.is_dir():
        raise ValueError(f"Dataset directory not found: {root}")
    vectors: list[np.ndarray] = []
    labels: list[str] = []
    identity_dirs = sorted(path for path in root.iterdir() if path.is_dir())
    if not identity_dirs:
        raise ValueError(f"No identity subfolders found under {root}")
    for identity_dir in identity_dirs:
        for image_path in sorted(identity_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS or not image_path.is_file():
                continue
            frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if frame is None:
                print(f"Skipping unreadable image: {image_path}")
                continue
            try:
                detections = detector.detect(frame).faces
                if len(detections) != 1:
                    print(f"Skipping {image_path}: expected one face, found {len(detections)}")
                    continue
                vectors.append(embedder.create_embedding(detections[0]))
                labels.append(identity_dir.name)
            except (FaceDetectorError, EmbeddingError) as exc:
                print(f"Skipping {image_path}: {exc}")
    return vectors, labels


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate SFace's open-set cosine threshold from validation data.")
    parser.add_argument("--enrollment-dir", type=Path, required=True,
                        help="Identity subfolders containing enrolled/known images")
    parser.add_argument("--validation-dir", type=Path, required=True,
                        help="Identity subfolders with held-out known and unknown images")
    parser.add_argument("--yunet-model", type=Path, default=DEFAULT_YUNET_PATH)
    parser.add_argument("--sface-model", type=Path, default=DEFAULT_SFACE_MODEL_PATH)
    parser.add_argument("--target-far", type=float, default=0.01,
                        help="Maximum observed false-accept rate for threshold selection")
    parser.add_argument("--ambiguity-margin", type=float, default=0.04,
                        help="Score gap required for automatic acceptance; configurable")
    parser.add_argument("--output", type=Path, default=Path("recognition/calibrated_threshold.json"))
    args = parser.parse_args()

    try:
        detector = FaceDetector(args.yunet_model)
        embedder = SFaceEmbedder(args.sface_model)
        enrollment_vectors, enrollment_labels = extract_labeled_embeddings(args.enrollment_dir, detector, embedder)
        validation_vectors, validation_labels = extract_labeled_embeddings(args.validation_dir, detector, embedder)
        if not enrollment_vectors:
            raise CalibrationError("No usable enrollment embeddings were extracted.")
        if not validation_vectors:
            raise CalibrationError("No usable validation embeddings were extracted.")
        report = calibrate_threshold(
            np.vstack(enrollment_vectors), enrollment_labels,
            np.vstack(validation_vectors), validation_labels,
            target_far=args.target_far,
            ambiguity_margin=args.ambiguity_margin,
        )
    except (FaceDetectorError, EmbeddingError, CalibrationError, ValueError) as exc:
        parser.error(str(exc))

    report["sface_model_version"] = embedder.model_version
    report["sface_model_sha256"] = embedder.model_sha256
    report["yunet_model_version"] = args.yunet_model.name
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved calibrated recognition configuration to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
