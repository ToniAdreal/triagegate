"""Run tracing.

Two backends share one interface:

* ``JsonlTracer`` writes one JSON object per event to a local file. No account,
  key or network needed, so the build runs end to end offline.
* ``FutureAgiTracer`` is the adapter for the contest platform, selected with
  TRACING_BACKEND=futureagi. It imports the platform SDK at call time and fails
  loudly when it is missing instead of silently dropping spans.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from typing import Any, Optional


class Tracer:
    """Interface every backend implements."""

    def emit(self, event: str, **fields: Any) -> None:  # pragma: no cover
        raise NotImplementedError


class NullTracer(Tracer):
    def emit(self, event: str, **fields: Any) -> None:
        return None


class JsonlTracer(Tracer):
    def __init__(self, path: str, run_id: Optional[str] = None) -> None:
        self.path = path
        self.run_id = run_id or f"run-{uuid.uuid4().hex[:12]}"
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def emit(self, event: str, **fields: Any) -> None:
        record = {"ts": round(time.time(), 6), "run_id": self.run_id, "event": event, **fields}
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


class FutureAgiTracer(Tracer):
    """Tracing through Future AGI's OpenTelemetry instrumentation.

    Written against the published docs: ``fi_instrumentation.register`` sets up
    the provider and exporter, authenticating with ``FI_API_KEY`` and
    ``FI_SECRET_KEY`` and sending to ``FI_TRACES_URL`` (default
    https://api.futureagi.com). Each event becomes a span carrying the same
    attributes the JSONL tracer writes.

    The packages are imported on first use so the rest of the project keeps
    working without them. The account used here is on the platform waitlist, so
    this path has not been exercised against a live project yet.
    """

    def __init__(self, project: str, run_id: Optional[str] = None) -> None:
        self.project = project
        self.run_id = run_id or f"run-{uuid.uuid4().hex[:12]}"
        self._tracer = None

    def _get_tracer(self):  # pragma: no cover - needs platform keys
        if self._tracer is None:
            try:
                from fi_instrumentation import register
                from fi_instrumentation.fi_types import ProjectType
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    "Future AGI tracing packages are not installed; run "
                    "`pip install fi-instrumentation-otel traceai-*` and set "
                    "FI_API_KEY and FI_SECRET_KEY, or use TRACING_BACKEND=jsonl"
                ) from exc
            provider = register(
                project_name=self.project,
                project_type=ProjectType.OBSERVE,
                verbose=False,
            )
            self._tracer = provider.get_tracer("triagegate")
        return self._tracer

    def emit(self, event: str, **fields: Any) -> None:  # pragma: no cover
        tracer = self._get_tracer()
        with tracer.start_as_current_span(event) as span:
            span.set_attribute("triagegate.run_id", self.run_id)
            for key, value in fields.items():
                if isinstance(value, (str, int, float, bool)):
                    span.set_attribute(f"triagegate.{key}", value)
                else:
                    span.set_attribute(f"triagegate.{key}", json.dumps(value, default=str))


def from_env(default_path: str = "traces/triage.jsonl") -> Tracer:
    backend = os.environ.get("TRACING_BACKEND", "jsonl").lower()
    if backend == "none":
        return NullTracer()
    if backend == "futureagi":
        return FutureAgiTracer(project=os.environ.get("FUTUREAGI_PROJECT", "triagegate"))
    return JsonlTracer(os.environ.get("TRACE_PATH", default_path))
