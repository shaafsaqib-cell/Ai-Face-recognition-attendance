"""Conservative liveness result types and challenge scoring."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LivenessResult:
    status: str
    is_live: bool
    score: float
    challenge_id: str
    action: str
    elapsed_ms: float
    frames_observed: int
    reason: str
    manual_review_required: bool = False


def make_result(challenge_id: str, action: str, elapsed_ms: float, frames: int,
                status: str, score: float, reason: str,
                manual_review_required: bool = False) -> LivenessResult:
    """Build a bounded and explicit decision; only status=live passes."""
    bounded = min(1.0, max(0.0, float(score)))
    return LivenessResult(
        status=status,
        is_live=status == "live",
        score=bounded,
        challenge_id=challenge_id,
        action=action,
        elapsed_ms=max(0.0, float(elapsed_ms)),
        frames_observed=max(0, int(frames)),
        reason=reason,
        manual_review_required=manual_review_required,
    )


__all__ = ["LivenessResult", "make_result"]
