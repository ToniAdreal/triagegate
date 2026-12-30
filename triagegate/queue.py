"""Process a queue of issues with a checkpoint, so a stopped run can finish later.

The point is the "stopped halfway" test: kill the process mid-queue and run it
again, and it picks up at the first issue it never wrote down. Each finished
issue is flushed to the checkpoint before the next one starts, and the record it
carries is the same hash-chained record the single-issue path produces.
"""

from __future__ import annotations

import json
import os
from typing import List, Optional

from .agent import TriageAgent
from .evidence import append, verify
from .models import Issue
from .tracing import Tracer, from_env


def load_issues(path: str) -> List[Issue]:
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    return [Issue(**item) for item in raw]


def run_queue(
    issue_path: str,
    state_path: str,
    tracer: Optional[Tracer] = None,
    limit: Optional[int] = None,
    fresh: bool = False,
) -> dict:
    """Handle the queue, resuming from whatever the checkpoint already holds.

    limit stops the run after that many new issues, which is how a stop gets
    simulated. A later call with no limit finishes the rest.
    """
    issues = load_issues(issue_path)
    if fresh and os.path.exists(state_path):
        os.remove(state_path)

    agent = TriageAgent(tracer=tracer if tracer is not None else from_env())
    chain: List[dict] = []
    done = 0
    if os.path.exists(state_path):
        with open(state_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                chain.append(row["record"])
                agent.remember(issues[row["index"]])
                done = row["index"] + 1

    handled = 0
    with open(state_path, "a", encoding="utf-8") as fh:
        for i in range(done, len(issues)):
            if limit is not None and handled >= limit:
                break
            decision = agent.triage(issues[i])
            record = append(chain, decision.to_record())
            fh.write(json.dumps({"index": i, "record": record}) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            agent.remember(issues[i])
            handled += 1

    return {
        "total": len(issues),
        "resumed_from": done,
        "handled": handled,
        "completed": done + handled,
        "chain_ok": verify(chain),
    }
