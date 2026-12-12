"""Unpredictable, expiring one-use blink/head-turn challenge creation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import secrets
import time


class ChallengeAction(str, Enum):
    BLINK = "blink"
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"


@dataclass(frozen=True)
class LivenessChallenge:
    challenge_id: str
    action: ChallengeAction
    issued_at: float
    expires_at: float


class ChallengeGenerator:
    """Generate a fresh action and random challenge ID for each attempt."""

    def __init__(self, timeout_seconds: float = 8.0, actions=None) -> None:
        if timeout_seconds < 2.0:
            raise ValueError("Challenge timeout must be at least 2 seconds.")
        choices = tuple(ChallengeAction) if actions is None else tuple(actions)
        if not choices or any(not isinstance(item, ChallengeAction) for item in choices):
            raise ValueError("actions must contain ChallengeAction values.")
        self.timeout_seconds = float(timeout_seconds)
        self.actions = choices

    def create(self, now: float | None = None) -> LivenessChallenge:
        issued = time.monotonic() if now is None else float(now)
        return LivenessChallenge(
            challenge_id=secrets.token_urlsafe(24),
            action=secrets.choice(self.actions),
            issued_at=issued,
            expires_at=issued + self.timeout_seconds,
        )


__all__ = ["ChallengeAction", "ChallengeGenerator", "LivenessChallenge"]
