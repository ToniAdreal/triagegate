"""Evaluate the agent on the synthetic issue set.

Issues are processed in order and added to the retrieval pool afterwards, so
duplicate detection only sees issues that really arrived earlier.

Reported numbers separate two different things:
  * proposal accuracy: was the agent's label right, whether or not it acted;
  * confident errors: decisions the card let the agent apply that were wrong.
The gate exists to shrink the second number, not the first.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from triagegate.agent import TriageAgent
from triagegate.evidence import append, verify
from triagegate.models import Issue
from triagegate.tracing import from_env

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data", "synthetic_issues.json")


def main() -> int:
    raw = json.load(open(DATA, encoding="utf-8"))
    issues = [Issue(**item) for item in raw]

    agent = TriageAgent(tracer=from_env())
    chain = []
    rows = []

    for issue in issues:
        decision = agent.triage(issue)
        append(chain, decision.to_record())
        rows.append((issue, decision))
        agent.remember(issue)

    total = len(rows)
    correct = sum(1 for issue, d in rows if d.label == issue.expected_label)
    applied = [(i, d) for i, d in rows if d.action == "apply"]
    escalated = [(i, d) for i, d in rows if d.action == "escalate"]
    applied_correct = sum(1 for i, d in applied if d.label == i.expected_label)
    confident_errors = len(applied) - applied_correct

    dup_expected = [(i, d) for i, d in rows if i.expected_duplicate_of]
    dup_found = [(i, d) for i, d in dup_expected if d.duplicate_of == i.expected_duplicate_of]
    dup_flagged = [(i, d) for i, d in rows if d.duplicate_of]
    dup_correct = [(i, d) for i, d in dup_flagged if d.duplicate_of == i.expected_duplicate_of]
    dup_precision = len(dup_correct) / len(dup_flagged) if dup_flagged else 0.0
    dup_recall = len(dup_found) / len(dup_expected) if dup_expected else 0.0

    report = {
        "issues": total,
        "proposal_accuracy": round(correct / total, 3),
        "applied": len(applied),
        "applied_accuracy": round(applied_correct / len(applied), 3) if applied else 0.0,
        "escalated": len(escalated),
        "escalation_rate": round(len(escalated) / total, 3),
        "confident_errors_with_gate": confident_errors,
        "confident_errors_without_gate": total - correct,
        "duplicates_expected": len(dup_expected),
        "duplicates_found": len(dup_found),
        "duplicate_precision": round(dup_precision, 3),
        "duplicate_recall": round(dup_recall, 3),
        "evidence_chain_verifies": verify(chain),
        "escalation_reasons": {},
    }
    for _, decision in escalated:
        key = decision.reason.split(":")[0]
        report["escalation_reasons"][key] = report["escalation_reasons"].get(key, 0) + 1

    out = os.path.join(HERE, "report.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)

    print(json.dumps(report, indent=2, sort_keys=True))
    print("\nPer-issue detail:")
    for issue, decision in rows:
        mark = "ok " if decision.label == issue.expected_label else "ERR"
        print(
            f"  {mark} {issue.id} expected={issue.expected_label:<8} "
            f"got={str(decision.label):<8} conf={decision.confidence:.2f} "
            f"action={decision.action:<8} dup={decision.duplicate_of}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
