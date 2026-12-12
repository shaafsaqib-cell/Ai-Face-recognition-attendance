"""Train and validation-calibrate the local LBP/SVM presentation classifier."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import sklearn

from liveness.lbp_dataset import DatasetError, extract_manifest_features, load_manifest
from liveness.lbp_texture import LABELS, LBPConfig, LBPSpoofClassifier, LBPError


def calibrate_validation(scores: np.ndarray, labels: list[str], target_apcer: float = 0.01,
                         uncertainty_percentile: float = 5.0) -> tuple[float, float, dict]:
    """Pick a validation cutoff meeting target attack acceptance and abstain near it."""
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(values) != len(labels) or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Validation scores and labels must be non-empty, aligned, and finite.")
    if not 0.0 <= target_apcer < 1.0:
        raise ValueError("target_apcer must be in [0, 1).")
    if not 0.0 < uncertainty_percentile <= 50.0:
        raise ValueError("uncertainty_percentile must be in (0, 50].")
    targets = np.asarray(labels)
    bona_mask = targets == "bona_fide"
    attack_mask = ~bona_mask
    if not bona_mask.any() or not attack_mask.any():
        raise ValueError("Validation must include bona fide and spoof samples.")
    attack_scores = values[attack_mask]
    # SVC scores increase toward bona fide. Candidate cutoffs include both the
    # observed values and the immediately higher float to reject score ties.
    candidates = {float(value) for value in values}
    candidates.update(float(np.nextafter(value, np.inf)) for value in values)
    feasible = [cutoff for cutoff in sorted(candidates)
                if float(np.mean(attack_scores >= cutoff)) <= target_apcer]
    if not feasible:
        raise ValueError("Validation data cannot meet the requested APCER cutoff.")
    cutoff = feasible[0]
    genuine_acceptance = float(np.mean(values[bona_mask] >= cutoff))
    if genuine_acceptance <= 0.0:
        raise ValueError("Meeting target APCER would reject all validation bona fide samples; collect/review data.")
    attack_acceptance = float(np.mean(attack_scores >= cutoff))
    band = float(np.percentile(np.abs(values - cutoff), uncertainty_percentile))
    if not np.isfinite(band):
        band = 0.0
    operational_apcer = float(np.mean(attack_scores > cutoff + band))
    operational_bpcer = float(np.mean(values[bona_mask] < cutoff - band))
    report = {
        "target_apcer": float(target_apcer),
        "validation_apcer_at_cutoff": attack_acceptance,
        "validation_bpcer_at_cutoff": float(np.mean(values[bona_mask] < cutoff)),
        "validation_operational_apcer_after_abstention": operational_apcer,
        "validation_operational_bpcer_after_abstention": operational_bpcer,
        "validation_uncertain_rate": float(np.mean(np.abs(values - cutoff) <= band)),
        "validation_bona_fide_accept_rate": genuine_acceptance,
        "validation_uncertainty_band": band,
        "uncertainty_band_percentile": float(uncertainty_percentile),
        "validation_samples": len(values),
        "validation_bona_fide_samples": int(bona_mask.sum()),
        "validation_attack_samples": int(attack_mask.sum()),
        "validation_apcer_by_category": {
            label: float(np.mean(values[targets == label] >= cutoff))
            for label in LABELS[1:] if np.any(targets == label)
        },
    }
    return cutoff, band, report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and calibrate an LBP histogram + RBF SVM PAD model.")
    parser.add_argument("--manifest", type=Path, default=Path("data/liveness/manifest.csv"))
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--model-out", type=Path, default=Path("outputs/lbp_pad.joblib"))
    parser.add_argument("--report-out", type=Path, default=Path("outputs/lbp_validation_report.json"))
    parser.add_argument("--target-apcer", type=float, default=0.01,
                        help="Maximum validation attack presentation classification error rate")
    parser.add_argument("--uncertainty-percentile", type=float, default=5.0,
                        help="Validation score-distance percentile used for abstention band")
    parser.add_argument("--c-value", type=float, default=10.0)
    parser.add_argument("--gamma", default="scale")
    args = parser.parse_args()

    try:
        rows = load_manifest(args.manifest, args.project_root)
        train_features, train_labels, train_rows = extract_manifest_features(rows, args.project_root, "train")
        validation_features, validation_labels, validation_rows = extract_manifest_features(
            rows, args.project_root, "validation")
        train_counts = Counter(train_labels)
        validation_counts = Counter(validation_labels)
        if set(train_labels) != set(LABELS):
            raise DatasetError("Training split must contain bona_fide and each of the three spoof categories.")
        if set(validation_labels) != set(LABELS):
            raise DatasetError("Validation split must contain bona_fide and each spoof category for calibration.")
        classifier = LBPSpoofClassifier.fit(train_features, train_labels, LBPConfig(),
                                            c_value=args.c_value, gamma=args.gamma)
        validation_scores = classifier.score_features(validation_features)
        threshold, margin, calibration = calibrate_validation(
            validation_scores, validation_labels, args.target_apcer, args.uncertainty_percentile)
        classifier.threshold = threshold
        classifier.uncertainty_margin = margin
        classifier.metadata.update({
            "scikit_learn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "opencv_version": cv2.__version__,
            "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            "feature_method": "8-neighbor radius-1 LBP; 4x4 grid; 256-bin L1 histograms",
            "training_split_samples": len(train_rows),
            "training_split_counts": dict(sorted(train_counts.items())),
            "validation_split_counts": dict(sorted(validation_counts.items())),
            "split_policy": "identity and capture session groups disjoint across train/validation/test",
            "calibration_method": "lowest validation threshold meeting target APCER; nextafter cutoffs allow score ties to be rejected when needed",
        })
        report = {
            "model": classifier.metadata,
            "calibration": calibration,
            "threshold": threshold,
            "uncertainty_margin": margin,
            "test_results": None,
            "note": "Test samples were not used for training or validation calibration.",
        }
        model_path = classifier.save(args.model_out, report)
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    except (DatasetError, LBPError, ValueError, OSError) as exc:
        parser.error(str(exc))

    print(f"Trained LBP/SVM model saved to {model_path}")
    print(f"Validation calibration report saved to {args.report_out}")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
