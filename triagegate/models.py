"""Core data types for the triage agent.

Every decision carries the evidence it was derived from; a decision with no
evidence cannot be built, which is the point of the design.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass(frozen=True)
class Issue:
    """One incoming issue.

    ``expected_*`` fields exist only in the synthetic evaluation set and are
    never read by the agent.
    """

    id: str
    title: str
    body: str
    expected_label: Optional[str] = None
    expected_duplicate_of: Optional[str] = None

    def text(self) -> str:
        return f"{self.title}\n{self.body}"


@dataclass(frozen=True)
class Evidence:
    """A single traceable reason behind a decision."""

    kind: str  # "term" | "similar_issue" | "policy"
    ref: str
    detail: str
    weight: float


@dataclass(frozen=True)
class Decision:
    """What the agent proposes and whether policy lets it act alone."""

    issue_id: str
    label: Optional[str]
    confidence: float
    evidence: Tuple[Evidence, ...] = field(default_factory=tuple)
    duplicate_of: Optional[str] = None
    duplicate_similarity: float = 0.0
    action: str = "escalate"  # "apply" | "escalate"
    reason: str = ""
    unverified_evidence: int = 0

    def to_record(self) -> dict:
        return {
            "issue_id": self.issue_id,
            "label": self.label,
            "confidence": self.confidence,
            "duplicate_of": self.duplicate_of,
            "duplicate_similarity": round(self.duplicate_similarity, 4),
            "action": self.action,
            "reason": self.reason,
            "unverified_evidence": self.unverified_evidence,
            "evidence": [
                {"kind": e.kind, "ref": e.ref, "detail": e.detail, "weight": e.weight}
                for e in self.evidence
            ],
        }
