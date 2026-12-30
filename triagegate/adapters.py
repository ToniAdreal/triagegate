"""Load recorded runs from the shapes other tools actually export.

The diagnosis module wants a flat list of steps. Real tracing tools export
something else, so this module converts:

* ``native``: this repo's own run JSON;
* ``otel``: OpenTelemetry-style span lists, grouped by trace id, ordered by
  start time, error spans marked from ``status.code``;
* ``jsonl``: the line-per-event trace written by ``tracing.JsonlTracer``.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from .diagnosis import Run, Step

_ERROR_CODES = {"ERROR", "STATUS_CODE_ERROR", 2}


def _status_of(value: Any) -> str:
    if isinstance(value, dict):
        value = value.get("code")
    return "error" if str(value).upper() in {str(c).upper() for c in _ERROR_CODES} else "ok"


def run_from_spans(spans: List[Dict[str, Any]], run_id: Optional[str] = None) -> Run:
    """Convert one trace's spans into a Run, in start-time order."""
    ordered = sorted(spans, key=lambda s: s.get("startTimeUnixNano") or s.get("start_time") or 0)
    steps = []
    for index, span in enumerate(ordered):
        attributes = span.get("attributes") or {}
        steps.append(
            Step(
                index=index,
                action=str(span.get("name", "")),
                tool=str(attributes.get("tool", attributes.get("gen_ai.tool.name", ""))),
                args=str(attributes.get("args", attributes.get("input", ""))),
                observation=str(attributes.get("observation", attributes.get("output", ""))),
                status=_status_of(span.get("status", attributes.get("status", "ok"))),
            )
        )
    return Run(run_id=run_id or str(ordered[0].get("traceId", "trace")) if ordered else "trace",
               steps=tuple(steps), outcome="failure")


def runs_from_otel(payload: Dict[str, Any]) -> List[Run]:
    """Group OTLP-ish spans by trace id and convert each trace."""
    spans = payload.get("spans")
    if spans is None:  # tolerate the resourceSpans wrapper
        spans = []
        for resource in payload.get("resourceSpans", []):
            for scope in resource.get("scopeSpans", []):
                spans.extend(scope.get("spans", []))
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for span in spans:
        grouped.setdefault(str(span.get("traceId", "trace")), []).append(span)
    return [run_from_spans(items, run_id=trace) for trace, items in grouped.items()]


def run_from_jsonl(path: str) -> Run:
    """Convert this repo's own trace events into a Run."""
    steps: List[Step] = []
    outcome = "failure"
    run_id = "jsonl"
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            event = json.loads(line)
            run_id = event.get("run_id", run_id)
            name = event.get("event", "")
            if name in {"tool.call", "issue.received", "decision.made"}:
                steps.append(
                    Step(
                        index=len(steps),
                        action=name,
                        tool=str(event.get("tool", "")),
                        args=str(event.get("args", "")),
                        observation=str(event.get("observation", event.get("reason", ""))),
                        status="error" if event.get("error") else "ok",
                    )
                )
            if name == "run.end":
                outcome = "success" if event.get("status") == "success" else "failure"
    return Run(run_id=run_id, steps=tuple(steps), outcome=outcome)


def load_run(path: str) -> Run:
    """Sniff the file shape and load one run."""
    if path.endswith(".jsonl"):
        return run_from_jsonl(path)
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    if "steps" in payload:
        return Run(
            run_id=payload.get("run_id", "native"),
            steps=tuple(Step(**step) for step in payload["steps"]),
            outcome=payload.get("outcome", "failure"),
            failing_step=payload.get("failing_step"),
            cause=payload.get("cause"),
        )
    runs = runs_from_otel(payload)
    if len(runs) != 1:
        raise ValueError(f"{path} holds {len(runs)} traces; use runs_from_otel and pick one")
    return runs[0]
