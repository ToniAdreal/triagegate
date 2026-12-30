"""Command-line entry point: triage one issue and show the evidence."""

from __future__ import annotations

import argparse
import json

from .agent import TriageAgent
from .queue import run_queue
from .evidence import append, verify
from .models import Issue
from .tracing import from_env


def main() -> int:
    parser = argparse.ArgumentParser(description="Triage one issue with evidence.")
    parser.add_argument("--title")
    parser.add_argument("--body", default="")
    parser.add_argument("--id", default="CLI-1")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--queue", help="JSON file of issues to process in order")
    parser.add_argument("--state", default="traces/queue_state.jsonl")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    if args.queue:
        summary = run_queue(args.queue, args.state, limit=args.limit, fresh=args.fresh)
        print(json.dumps(summary, indent=2))
        return 0
    if not args.title:
        parser.error("--title is required unless --queue is used")

    agent = TriageAgent(tracer=from_env())
    decision = agent.triage(Issue(args.id, args.title, args.body))
    chain = []
    append(chain, decision.to_record())

    if args.json:
        print(json.dumps({"decision": decision.to_record(), "chain_ok": verify(chain)}, indent=2))
        return 0

    print(f"issue      {decision.issue_id}")
    print(f"label      {decision.label}")
    print(f"confidence {decision.confidence:.2f}")
    print(f"duplicate  {decision.duplicate_of or '-'}")
    print(f"action     {decision.action}  ({decision.reason})")
    print("evidence")
    for item in decision.evidence:
        print(f"  - {item.kind}: {item.ref} ({item.detail})")
    print(f"chain_ok   {verify(chain)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
