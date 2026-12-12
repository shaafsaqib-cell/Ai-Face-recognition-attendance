"""Calibrate open-set cosine thresholds using held-out labeled validation data."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from recognition.embeddings import normalize_embedding
from recognition.matcher import template_centroid


class CalibrationError(ValueError):
    """Raised when the calibration split cannot support a safe threshold."""


def _prepare(embeddings: np.ndarray, labels: list[str] | np.ndarray, name: str) -> tuple[np.ndarray, list[str]]:
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise CalibrationError(f"{name} embeddings must be a non-empty 2D matrix.")
    normalized = np.vstack([normalize_embedding(row) for row in matrix])
    values = [str(label) for label in labels]
    if len(values) != len(normalized):
        raise CalibrationError(f"{name} label count does not match the number of embeddings.")
    return normalized, values


def calibrate_threshold(
    enrollment_embeddings: np.ndarray,
    enrollment_labels: list[str] | np.ndarray,
    validation_embeddings: np.ndarray,
    validation_labels: list[str] | np.ndarray,
    target_far: float = 0.01,
    ambiguity_margin: float = 0.04,
) -> dict:
    """Choose the lowest threshold that meets a validation false-accept target.

    Enrollment embeddings build one normalized centroid per enrolled identity.
    Validation must contain held-out images of enrolled identities and people
    whose identities are not in enrollment (unknown probes). The lowest
    threshold satisfying the requested FAR gives the greatest observed known
    acceptance at that operating point. No SFace model parameters are trained.
    """
    if not 0.0 <= target_far < 1.0:
        raise CalibrationError("target_far must be at least 0 and less than 1.")
    if not 0.0 <= ambiguity_margin <= 2.0:
        raise CalibrationError("ambiguity_margin must be between 0 and 2.")
    enrollment, enrollment_ids = _prepare(enrollment_embeddings, enrollment_labels, "enrollment")
    validation, validation_ids = _prepare(validation_embeddings, validation_labels, "validation")
    by_identity: dict[str, list[np.ndarray]] = {}
    for vector, identity in zip(enrollment, enrollment_ids):
        by_identity.setdefault(identity, []).append(vector)
    if len(by_identity) < 2:
        raise CalibrationError("At least two enrolled identities are required for calibration.")
    unknown_ids = set(validation_ids) - set(by_identity)
    if not unknown_ids:
        raise CalibrationError("Validation data must include at least one identity absent from enrollment (unknown probes).")
    known_count = sum(identity in by_identity for identity in validation_ids)
    if known_count == 0:
        raise CalibrationError("Validation data must include held-out probes from enrolled identities.")

    prototypes = {identity: template_centroid(vectors) for identity, vectors in by_identity.items()}
    all_ids = list(prototypes)
    impostor_scores: list[float] = []
    correct_known_scores: list[float] = []
    known_wrong_top_count = 0
    unknown_count = 0
    for vector, true_identity in zip(validation, validation_ids):
        scores = [(identity, float(np.clip(np.dot(vector, prototypes[identity]), -1.0, 1.0)))
                  for identity in all_ids]
        scores.sort(key=lambda pair: pair[1], reverse=True)
        predicted_identity, best_score = scores[0]
        if true_identity not in by_identity:
            unknown_count += 1
            impostor_scores.append(best_score)
        elif predicted_identity == true_identity:
            correct_known_scores.append(best_score)
        else:
            known_wrong_top_count += 1
            impostor_scores.append(best_score)

    if unknown_count == 0:
        raise CalibrationError("No unknown validation probes were available.")
    if not correct_known_scores:
        raise CalibrationError("No known validation probes were correctly ranked; inspect the data split and model outputs.")
    if not impostor_scores:
        raise CalibrationError("No impostor scores were available for threshold selection.")

    # Include just-above-score candidates so ties are rejected when required by target FAR.
    candidate_thresholds = {-1.0, 1.0}
    for score in impostor_scores:
        candidate_thresholds.add(float(score))
        above = float(np.nextafter(np.float32(score), np.float32(np.inf)))
        if above <= 1.0:
            candidate_thresholds.add(above)
    valid_candidates = sorted(candidate_thresholds)
    feasible = [threshold for threshold in valid_candidates
                if sum(score >= threshold for score in impostor_scores) / len(impostor_scores) <= target_far]
    if not feasible:
        raise CalibrationError("The validation impostor scores cannot meet this target FAR with a cosine threshold <= 1.0.")
    threshold = feasible[0]
    false_accepts = sum(score >= threshold for score in impostor_scores)
    true_accepts = sum(score >= threshold for score in correct_known_scores)
    if true_accepts == 0:
        raise CalibrationError(
            "Meeting this target FAR would reject every correctly ranked known probe; "
            "collect more representative validation data or review the target FAR."
        )
    false_accept_rate = false_accepts / len(impostor_scores)
    true_accept_rate = true_accepts / known_count
    return {
        "threshold": float(threshold),
        "ambiguity_margin": float(ambiguity_margin),
        "similarity": "cosine",
        "identity_template_strategy": "normalized_centroid_of_enrollment_embeddings",
        "target_far": float(target_far),
        "observed_far": float(false_accept_rate),
        "observed_frr": float(1.0 - true_accept_rate),
        "observed_tar": float(true_accept_rate),
        "known_validation_probes": known_count,
        "known_validation_identities": len(set(validation_ids) & set(by_identity)),
        "correctly_ranked_known_probes": len(correct_known_scores),
        "unknown_validation_probes": unknown_count,
        "unknown_validation_identities": len(unknown_ids),
        "known_wrong_top_predictions": known_wrong_top_count,
        "impostor_scores": len(impostor_scores),
        "coverage_note": (
            "Fewer than 10 distinct unknown validation identities; observed FAR is a small-sample estimate."
            if len(unknown_ids) < 10 else ""
        ),
        "calibrated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
