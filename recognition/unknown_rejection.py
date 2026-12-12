"""Conservative match decisions that never force a nearest-neighbor identity."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RecognitionDecision:
    """Decision returned by the matcher; student_id is set only when recognized."""

    status: str
    student_id: str | None
    candidate_student_id: str | None
    best_score: float | None
    second_score: float | None
    reason: str
    manual_review_required: bool = False


def decide_match(
    ranked_scores: list[tuple[str, float]],
    threshold: float | None,
    ambiguity_margin: float = 0.04,
) -> RecognitionDecision:
    """Return recognized, unknown, or manual_review without forcing a match.

    A missing calibrated threshold is a manual-review state. A score below the
    threshold is Unknown. A close first/second place is Manual review. Only a
    clear candidate above the calibrated threshold returns a student ID.
    """
    if not ranked_scores:
        return RecognitionDecision("unknown", None, None, None, None, "No enrolled embeddings are available.")
    if not 0.0 <= ambiguity_margin <= 2.0:
        raise ValueError("ambiguity_margin must be between 0 and 2.")
    ranked = sorted(ranked_scores, key=lambda item: item[1], reverse=True)
    candidate, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else None
    if threshold is None:
        return RecognitionDecision(
            "manual_review", None, candidate, float(best_score),
            float(second_score) if second_score is not None else None,
            "Recognition threshold has not been calibrated on validation data.",
        )
    if not -1.0 <= threshold <= 1.0:
        raise ValueError("cosine threshold must be between -1 and 1.")
    if best_score < threshold:
        return RecognitionDecision(
            "unknown", None, None, float(best_score),
            float(second_score) if second_score is not None else None,
            "No enrolled identity met the calibrated similarity threshold.",
        )
    if second_score is not None and best_score - second_score < ambiguity_margin:
        return RecognitionDecision(
            "uncertain", None, candidate, float(best_score), float(second_score),
            "The two best identity scores are too close; human review is required.", True,
        )
    return RecognitionDecision(
        "recognized", candidate, candidate, float(best_score),
        float(second_score) if second_score is not None else None,
        "Best identity cleared the calibrated threshold and ambiguity margin.",
    )


def reject_unknown(best_score: float, second_best_score: float | None, threshold: float, margin: float) -> bool:
    """Return True when an automatic recognition must be rejected or reviewed."""
    ranked = [("candidate", best_score)]
    if second_best_score is not None:
        ranked.append(("runner_up", second_best_score))
    return decide_match(ranked, threshold, margin).status != "recognized"
