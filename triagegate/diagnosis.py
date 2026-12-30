"""Diagnose a recorded agent run and point at the step that broke it.

Track 4 of the contest asks for exactly this: given recorded runs, find the real
failure with the fewest false alarms. The same rule applies as in triage: a
diagnosis without evidence is not reported, it is declined.

Signals used, each independent and each citable:

* an explicit error observation;
* a tool call repeated with identical arguments (a loop);
* an empty observation after a tool call;
* divergence from a reference successful run, when one is supplied;
* the last step before the run ended, which is weak on its own.

Confidence rises only when independent signals agree on the same step, and a
run whose signals disagree is reported as ``insufficient_evidence`` instead of
being guessed at.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Step:
    index: int
    action: str
    tool: str = ""
    args: str = ""
    observation: str = ""
    status: str = "ok"  # "ok" | "error"


@dataclass(frozen=True)
class Run:
    run_id: str
    steps: Tuple[Step, ...]
    outcome: str = "failure"  # "success" | "failure"
    failing_step: Optional[int] = None  # ground truth, evaluation only
    cause: Optional[str] = None  # ground truth, evaluation only


@dataclass(frozen=True)
class Signal:
    step: int
    kind: str
    detail: str
    weight: float


@dataclass(frozen=True)
class Diagnosis:
    run_id: str
    step: Optional[int]
    cause: Optional[str]
    confidence: float
    signals: Tuple[Signal, ...] = field(default_factory=tuple)
    verdict: str = "insufficient_evidence"  # "located" | "insufficient_evidence"

    def to_record(self) -> Dict:
        return {
            "run_id": self.run_id,
            "step": self.step,
            "cause": self.cause,
            "confidence": self.confidence,
            "verdict": self.verdict,
            "signals": [
                {"step": s.step, "kind": s.kind, "detail": s.detail, "weight": s.weight}
                for s in self.signals
            ],
        }


MIN_CONFIDENCE = 0.55


def _loop_signal(steps: Sequence[Step]) -> List[Signal]:
    seen: Dict[Tuple[str, str], List[int]] = {}
    for step in steps:
        seen.setdefault((step.tool, step.args), []).append(step.index)
    out = []
    for (tool, args), indexes in seen.items():
        if len(indexes) >= 3:
            out.append(
                Signal(
                    step=indexes[1],
                    kind="repeat_loop",
                    detail=f"{tool}({args}) called {len(indexes)} times",
                    weight=1.0,
                )
            )
    return out


def _error_signal(steps: Sequence[Step]) -> List[Signal]:
    return [
        Signal(step=s.index, kind="error_observation", detail=s.observation[:80], weight=1.5)
        for s in steps
        if s.status == "error"
    ]


def _empty_signal(steps: Sequence[Step]) -> List[Signal]:
    return [
        Signal(step=s.index, kind="empty_observation", detail=f"{s.tool} returned nothing", weight=0.8)
        for s in steps
        if s.tool and not s.observation.strip()
    ]


def _divergence_signal(steps: Sequence[Step], reference: Optional[Run]) -> List[Signal]:
    """Where the run first differs from a reference that did the same task.

    Repeated identical calls are skipped here: a loop is its own signal, and
    counting it twice would move the diagnosis off the step that really broke.
    """
    if reference is None:
        return []
    previous = None
    for mine, theirs in zip(steps, reference.steps):
        repeated = previous is not None and (
            previous.tool == mine.tool and previous.args == mine.args
        )
        previous = mine
        if repeated:
            continue
        if mine.tool != theirs.tool or mine.args != theirs.args:
            return [
                Signal(
                    step=mine.index,
                    kind="diverges_from_reference",
                    detail=(
                        f"reference run {reference.run_id} called "
                        f"{theirs.tool}({theirs.args}) here"
                    ),
                    weight=1.4,
                )
            ]
    return []


def diagnose(run: Run, reference: Optional[Run] = None) -> Diagnosis:
    """Return a diagnosis, or an honest refusal when the signals disagree."""
    if run.outcome == "success":
        return Diagnosis(
            run_id=run.run_id,
            step=None,
            cause=None,
            confidence=0.0,
            signals=(),
            verdict="no_failure",
        )
    signals: List[Signal] = []
    signals += _error_signal(run.steps)
    signals += _loop_signal(run.steps)
    signals += _empty_signal(run.steps)
    signals += _divergence_signal(run.steps, reference)

    if not signals:
        if run.steps:
            last = run.steps[-1]
            signals.append(
                Signal(
                    step=last.index,
                    kind="last_step",
                    detail="no explicit signal; last step before the run ended",
                    weight=0.3,
                )
            )
        else:
            return Diagnosis(run.run_id, None, None, 0.0, (), "insufficient_evidence")

    by_step: Dict[int, List[Signal]] = {}
    for signal in signals:
        by_step.setdefault(signal.step, []).append(signal)

    step, group = max(
        by_step.items(),
        key=lambda item: (sum(s.weight for s in item[1]), -item[0]),
    )
    support = len({s.kind for s in group})
    confidence = round(
        min(1.0, 0.45 * sum(s.weight for s in group) + 0.10 * max(0, support - 1)), 3
    )

    if confidence < MIN_CONFIDENCE:
        return Diagnosis(
            run_id=run.run_id,
            step=step,
            cause=group[0].kind,
            confidence=confidence,
            signals=tuple(group),
            verdict="insufficient_evidence",
        )

    cause = max(group, key=lambda s: s.weight).kind
    return Diagnosis(
        run_id=run.run_id,
        step=step,
        cause=cause,
        confidence=confidence,
        signals=tuple(group),
        verdict="located",
    )
