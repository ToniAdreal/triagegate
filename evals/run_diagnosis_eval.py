"""Evaluate failure diagnosis on synthetic recorded runs.

The question the contest asks is not only "did it find the step" but "how often
does it cry wolf". Both are reported here, together with how often the tool
declines to answer because its own signals disagree.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from triagegate.diagnosis import Run, Step, diagnose

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data", "synthetic_runs.json")


def to_run(raw: dict) -> Run:
    return Run(
        run_id=raw["run_id"],
        steps=tuple(Step(**step) for step in raw["steps"]),
        outcome=raw.get("outcome", "failure"),
        failing_step=raw.get("failing_step"),
        cause=raw.get("cause"),
    )


def main() -> int:
    raw = json.load(open(DATA, encoding="utf-8"))
    reference = to_run(raw["reference"])
    runs = [to_run(item) for item in raw["runs"]]

    located_correct = 0
    located_wrong = 0
    declined = 0
    false_alarms_on_success = 0
    rows = []

    for run in runs:
        diagnosis = diagnose(run, reference)
        if run.outcome == "success":
            if diagnosis.verdict == "located":
                false_alarms_on_success += 1
            rows.append((run, diagnosis, "success run"))
            continue
        if diagnosis.verdict == "located" and diagnosis.step == run.failing_step:
            located_correct += 1
            label = "correct"
        elif diagnosis.verdict == "located":
            located_wrong += 1
            label = "WRONG STEP"
        else:
            declined += 1
            label = "declined"
        rows.append((run, diagnosis, label))

    failures = [r for r in runs if r.outcome == "failure"]
    successes = [r for r in runs if r.outcome == "success"]
    report = {
        "runs": len(runs),
        "failures": len(failures),
        "successes": len(successes),
        "located_correctly": located_correct,
        "located_wrongly": located_wrong,
        "declined": declined,
        "false_alarms_on_successful_runs": false_alarms_on_success,
        "precision": round(located_correct / (located_correct + located_wrong), 3)
        if (located_correct + located_wrong)
        else None,
        "recall": round(located_correct / len(failures), 3) if failures else None,
    }
    with open(os.path.join(HERE, "diagnosis_report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    print(json.dumps(report, indent=2, sort_keys=True))
    print()
    for run, diagnosis, label in rows:
        print(
            f"  {label:10} {run.run_id:5} truth={run.failing_step} "
            f"got={diagnosis.step} conf={diagnosis.confidence:.2f} "
            f"cause={diagnosis.cause} verdict={diagnosis.verdict}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
