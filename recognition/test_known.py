"""Check that an enrolled student's held-out test image returns the expected ID."""

from __future__ import annotations

import argparse
from pathlib import Path

from recognition.cli_utils import (
    DEFAULT_DATABASE_PATH,
    DEFAULT_SFACE_MODEL_PATH,
    DEFAULT_THRESHOLD_PATH,
    DEFAULT_YUNET_MODEL,
    detect_one_face,
    load_service,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify a known student image against stored SFace templates.")
    parser.add_argument("student_id", help="Expected enrolled student ID")
    parser.add_argument("image", type=Path, help="Held-out image of that student")
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE_PATH)
    parser.add_argument("--thresholds", type=Path, default=DEFAULT_THRESHOLD_PATH)
    parser.add_argument("--yunet-model", type=Path, default=DEFAULT_YUNET_MODEL)
    parser.add_argument("--sface-model", type=Path, default=DEFAULT_SFACE_MODEL_PATH)
    parser.add_argument("--face-index", type=int, default=0, help="Detection index when image contains multiple faces")
    args = parser.parse_args()
    try:
        detector, _, service = load_service(args.yunet_model, args.sface_model, args.database, args.thresholds)
        face = detect_one_face(args.image, detector, args.face_index)
        result = service.recognize(face)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"Status: {result.status}; score: {result.best_score}; latency: {result.latency_ms:.2f} ms")
    print(f"Reason: {result.reason}")
    if result.status == "recognized" and result.student_id == args.student_id:
        print(f"PASS: returned expected student ID {result.student_id}.")
        return 0
    print(f"FAIL: expected {args.student_id}, got status={result.status}, student_id={result.student_id}.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
