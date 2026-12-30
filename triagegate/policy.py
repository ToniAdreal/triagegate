"""The authority envelope.

The agent may act alone only inside the limits declared in a rule card.
Anything outside them is escalated to a named human instead of guessed at, and
the agent cannot widen its own limits: a new label, a lower confidence floor or
a thinner evidence requirement needs a new card written by a maintainer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from .models import Decision


@dataclass(frozen=True)
class RuleCard:
    """Declared limits for one repository's triage."""

    name: str
    allowed_labels: Tuple[str, ...]
    min_confidence: float = 0.60
    min_evidence: int = 2
    duplicate_floor: float = 0.62
    duplicate_band: float = 0.50
    always_escalate_labels: Tuple[str, ...] = ("security",)

    def gate(self, decision: Decision) -> tuple[str, str]:
        """Return (action, reason) for a decision. Pure: never mutates."""
        if decision.unverified_evidence:
            return (
                "escalate",
                f"{decision.unverified_evidence} proposed evidence quote(s) not found "
                "in the issue text",
            )
        if decision.label is None:
            return "escalate", "no label reached the evidence floor"
        if decision.label not in self.allowed_labels:
            return "escalate", f"label '{decision.label}' is outside this card"
        if decision.label in self.always_escalate_labels:
            return "escalate", f"'{decision.label}' is a reserved decision"
        if decision.confidence < self.min_confidence:
            return (
                "escalate",
                f"confidence {decision.confidence:.2f} below card floor "
                f"{self.min_confidence:.2f}",
            )
        terms = [e for e in decision.evidence if e.kind in ("term", "model_term")]
        if len(terms) < self.min_evidence:
            return (
                "escalate",
                f"{len(terms)} supporting term(s) below card floor "
                f"{self.min_evidence}",
            )
        if self.duplicate_band <= decision.duplicate_similarity < self.duplicate_floor:
            return (
                "escalate",
                "possible duplicate at similarity "
                f"{decision.duplicate_similarity:.2f} is ambiguous",
            )
        return "apply", "inside the card"


DEFAULT_CARD = RuleCard(
    name="default-oss-triage",
    allowed_labels=("bug", "feature", "question", "docs"),
    always_escalate_labels=("security",),
)
