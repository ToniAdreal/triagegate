"""The triage agent.

Flow: tokenise the issue, match declared label rules, retrieve the nearest prior
issues, propose a label with its evidence, then let the rule card decide whether
the agent may act or must escalate. The agent never edits its own card.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .model import ModelVerdict, RuleClient
from .models import Decision, Evidence, Issue
from .policy import DEFAULT_CARD, RuleCard
from .retriever import IssueIndex
from .rules import LABEL_RULES, score_labels
from .tracing import Tracer, from_env

class TriageAgent:
    def __init__(
        self,
        card: RuleCard = DEFAULT_CARD,
        index: Optional[IssueIndex] = None,
        tracer: Optional[Tracer] = None,
        pool: Optional[Sequence[Issue]] = None,
        model: Optional[object] = None,
    ) -> None:
        self.card = card
        self.model = model if model is not None else RuleClient()
        self._pool: List[Issue] = list(pool or [])
        self.index = index if index is not None else IssueIndex(self._pool)
        self.tracer = tracer if tracer is not None else from_env()

    def remember(self, issue: Issue) -> None:
        """Add a handled issue to the retrieval pool for later duplicates."""
        self._pool.append(issue)
        self.index = IssueIndex(self._pool)

    def _label_from_model(self, issue: Issue) -> Tuple[Optional[str], float, List[Evidence], int]:
        """Ask the backend, then verify every quote it offers against the text."""
        verdict: Optional[ModelVerdict] = self.model.label(issue)  # type: ignore[attr-defined]
        if verdict is None:
            return None, 0.0, [], 0
        lowered = issue.text().lower()
        evidence: List[Evidence] = []
        unverified = 0
        for phrase in verdict.evidence_phrases:
            if phrase.lower() in lowered:
                evidence.append(
                    Evidence(
                        kind="model_term",
                        ref=phrase,
                        detail="quoted by the model and found in the issue text",
                        weight=1.0,
                    )
                )
            else:
                unverified += 1
        confidence = min(0.95, 0.5 + 0.12 * len(evidence))
        if unverified:
            confidence = max(0.0, confidence - 0.25)
        return verdict.label, round(confidence, 3), evidence, unverified

    def triage(self, issue: Issue) -> Decision:
        self.tracer.emit("issue.received", issue_id=issue.id)
        scores, hits = score_labels(issue.text())

        model_label, model_confidence, model_evidence, unverified = self._label_from_model(issue)
        if model_label is not None:
            label = model_label
            confidence = model_confidence
            evidence = list(model_evidence)
        elif scores:
            label = max(scores, key=lambda key: (scores[key], key))
            total = sum(scores.values())
            n = len(hits[label])
            confidence = round(min(1.0, (scores[label] / total) * (1 - 0.5 ** n)), 3)
            evidence: List[Evidence] = [
                Evidence(
                    kind="term",
                    ref=phrase,
                    detail=f"matched in issue text, weight {LABEL_RULES[label][phrase]:.1f}",
                    weight=LABEL_RULES[label][phrase],
                )
                for phrase in hits[label]
            ]
        else:
            label, confidence, evidence = None, 0.0, []

        similar = self.index.similar(issue.text(), k=1)
        duplicate_of: Optional[str] = None
        similarity = 0.0
        if similar:
            candidate, similarity = similar[0]
            evidence.append(
                Evidence(
                    kind="similar_issue",
                    ref=candidate,
                    detail=f"lexical similarity {similarity:.2f}",
                    weight=round(similarity, 3),
                )
            )
            if similarity >= self.card.duplicate_floor:
                duplicate_of = candidate

        draft = Decision(
            issue_id=issue.id,
            label=label,
            confidence=confidence,
            evidence=tuple(evidence),
            duplicate_of=duplicate_of,
            duplicate_similarity=similarity,
            unverified_evidence=unverified,
        )
        action, reason = self.card.gate(draft)
        decision = Decision(
            issue_id=draft.issue_id,
            label=draft.label,
            confidence=draft.confidence,
            evidence=draft.evidence,
            duplicate_of=draft.duplicate_of,
            duplicate_similarity=draft.duplicate_similarity,
            action=action,
            reason=reason,
            unverified_evidence=draft.unverified_evidence,
        )
        self.tracer.emit(
            "decision.made",
            issue_id=issue.id,
            label=decision.label,
            confidence=decision.confidence,
            action=decision.action,
            reason=decision.reason,
            evidence=[item.ref for item in decision.evidence],
        )
        return decision
