"""Evaluate a frozen LBP model on identity/session-disjoint test data."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from liveness.lbp_dataset import DatasetError, extract_manifest_features, load_manifest
from liveness.lbp_texture import LABELS, LBPError, LBPSpoofClassifier


PREDICTIONS = ("bona_fide", "spoof", "uncertain")


def evaluate_predictions(labels: list[str], predictions: list[str]) -> dict:
    """Compute binary error rates plus separate rates for each presentation attack."""
    if len(labels) != len(predictions) or not labels:
        raise ValueError("Test labels and predictions must be non-empty and aligned.")
    matrix = [[0 for _ in PREDICTIONS] for _ in LABELS]
    pred_index = {label: index for index, label in enumerate(PREDICTIONS)}
    true_index = {label: index for index, label in enumerate(LABELS)}
    for truth, predicted in zip(labels, predictions):
        if truth not in true_index or predicted not in pred_index:
            raise ValueError(f"Unexpected class: {truth!r} or {predicted!r}.")
        matrix[true_index[truth]][pred_index[predicted]] += 1

    genuine_indices = [i for i, label in enumerate(labels) if label == "bona_fide"]
    attack_indices = [i for i, label in enumerate(labels) if label != "bona_fide"]
    definite = [i for i, prediction in enumerate(predictions) if prediction != "uncertain"]
    correct_definite = sum(
        (labels[i] == "bona_fide" and predictions[i] == "bona_fide")
        or (labels[i] != "bona_fide" and predictions[i] == "spoof")
        for i in definite
    )
    attack_results: dict[str, dict] = {}
    for attack in LABELS[1:]:
        indexes = [i for i, label in enumerate(labels) if label == attack]
        attack_results[attack] = {
            "samples": len(indexes),
            "apcer": sum(predictions[i] == "bona_fide" for i in indexes) / len(indexes),
            "spoof_detect_rate": sum(predictions[i] == "spoof" for i in indexes) / len(indexes),
            "uncertain_rate": sum(predictions[i] == "uncertain" for i in indexes) / len(indexes),
        }
    total = len(labels)
    genuine_count = len(genuine_indices)
    attack_count = len(attack_indices)
    return {
        "test_samples": total,
        "test_counts": {label: labels.count(label) for label in LABELS},
        "bona_fide": {
            "samples": genuine_count,
            "bpcer": sum(predictions[i] == "spoof" for i in genuine_indices) / genuine_count,
            "bona_fide_accept_rate": sum(predictions[i] == "bona_fide" for i in genuine_indices) / genuine_count,
            "uncertain_rate": sum(predictions[i] == "uncertain" for i in genuine_indices) / genuine_count,
        },
        "spoof_overall": {
            "samples": attack_count,
            "apcer": sum(predictions[i] == "bona_fide" for i in attack_indices) / attack_count,
            "spoof_detect_rate": sum(predictions[i] == "spoof" for i in attack_indices) / attack_count,
            "uncertain_rate": sum(predictions[i] == "uncertain" for i in attack_indices) / attack_count,
        },
        "attack_categories": attack_results,
        "coverage": len(definite) / total,
        "accuracy_on_definite_decisions": correct_definite / len(definite) if definite else None,
        "confusion_matrix": {"true_labels": list(LABELS), "predicted_labels": list(PREDICTIONS), "counts": matrix},
    }


def save_graphs(report: dict, output_dir: Path) -> None:
    """Save a labeled 4x3 confusion-matrix heatmap and attack metric chart."""
    matrix = np.asarray(report["confusion_matrix"]["counts"], dtype=np.int64)
    figure, axis = plt.subplots(figsize=(8, 5.5))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(PREDICTIONS)), PREDICTIONS, rotation=20, ha="right")
    axis.set_yticks(range(len(LABELS)), LABELS)
    axis.set_xlabel("System decision")
    axis.set_ylabel("Ground truth")
    axis.set_title("LBP PAD test confusion matrix")
    figure.colorbar(image, ax=axis, label="sample count")
    midpoint = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center",
                      color="white" if matrix[row, column] > midpoint else "black")
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(figure)

    categories = list(LABELS[1:])
    apcer = [report["attack_categories"][label]["apcer"] for label in categories]
    detected = [report["attack_categories"][label]["spoof_detect_rate"] for label in categories]
    uncertain = [report["attack_categories"][label]["uncertain_rate"] for label in categories]
    x = np.arange(len(categories))
    width = 0.24
    figure, axis = plt.subplots(figsize=(9, 5.5))
    axis.bar(x - width, apcer, width, label="APCER (attack accepted as bona fide)")
    axis.bar(x, detected, width, label="Spoof detected")
    axis.bar(x + width, uncertain, width, label="Uncertain")
    axis.set_xticks(x, categories, rotation=15, ha="right")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Rate")
    axis.set_title("Test performance by spoof category")
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(output_dir / "performance_by_category.png", dpi=160)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate an LBP/SVM PAD model on held-out test images.")
    parser.add_argument("--manifest", type=Path, default=Path("data/liveness/manifest.csv"))
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--model", type=Path, default=Path("outputs/lbp_pad.joblib"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/lbp_evaluation"))
    args = parser.parse_args()
    try:
        rows = load_manifest(args.manifest, args.project_root)
        features, labels, used_rows = extract_manifest_features(rows, args.project_root, "test")
        if set(labels) != set(LABELS):
            raise DatasetError("Test split must contain bona_fide, printed_photo, phone_screen, and video_replay samples.")
        classifier = LBPSpoofClassifier.load(args.model)
        scores = classifier.score_features(features)
    except (DatasetError, LBPError, ValueError, OSError) as exc:
        parser.error(str(exc))

    predictions = []
    for score in scores:
        distance = float(score - classifier.threshold)
        if abs(distance) <= classifier.uncertainty_margin:
            predictions.append("uncertain")
        elif distance > 0:
            predictions.append("bona_fide")
        else:
            predictions.append("spoof")
    report = evaluate_predictions(labels, predictions)
    report["model_metadata"] = classifier.metadata
    report["calibrated_threshold"] = classifier.threshold
    report["uncertainty_margin"] = classifier.uncertainty_margin
    report["test_identity_count"] = len({row["identity_id"] for row in used_rows})
    report["test_session_count"] = len({row["session_id"] for row in used_rows})
    report["note"] = "Aggregated evaluation only; no sample identities or face images are copied to the report."

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.out_dir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true_label", *PREDICTIONS])
        for label, row in zip(LABELS, report["confusion_matrix"]["counts"]):
            writer.writerow([label, *row])
    save_graphs(report, args.out_dir)
    print(json.dumps(report, indent=2))
    print(f"Saved report and figures under {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
