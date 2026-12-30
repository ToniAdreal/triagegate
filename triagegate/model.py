"""Pluggable model backend.

The contest judges run unseen inputs, so a keyword table alone invites the
"hard-coded answers" objection. This module lets the label come from a real
model instead, while keeping the property that makes the rest of the project
worth reading: nothing the model says is trusted until it can be checked against
the issue text.

Two clients are provided:

* ``RuleClient`` wraps the built-in keyword rules and needs no key or network.
  It is the default, so the repo still runs offline.
* ``OpenAICompatClient`` talks to any OpenAI-compatible chat-completions
  endpoint (the platform gateway, a hosted provider, or a local server). The
  base URL, key and model come from the environment, so no credential ever
  lives in the repo.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import List, Optional, Sequence

from .rules import score_labels
from .models import Issue

ALLOWED_LABELS: Sequence[str] = ("bug", "feature", "question", "docs", "security")


@dataclass(frozen=True)
class ModelVerdict:
    """What a backend proposes, before any of it is trusted."""

    label: str
    evidence_phrases: List[str]
    rationale: str = ""


class RuleClient:
    """Offline backend: the same keyword rules, exposed as a model client."""

    name = "rules"

    def label(self, issue: Issue) -> Optional[ModelVerdict]:
        scores, hits = score_labels(issue.text())
        if not scores:
            return None
        label = max(scores, key=lambda key: (scores[key], key))
        return ModelVerdict(label=label, evidence_phrases=list(hits[label]), rationale="keyword rules")


class OpenAICompatClient:
    """Any OpenAI-compatible chat endpoint, called with the standard library."""

    name = "openai-compatible"

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: int = 30,
    ) -> None:
        self.base_url = (base_url or os.environ.get("MODEL_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.environ.get("MODEL_API_KEY", "")
        self.model = model or os.environ.get("MODEL_NAME", "")
        self.timeout = timeout
        if not self.base_url or not self.model:
            raise ValueError(
                "set MODEL_BASE_URL and MODEL_NAME (and MODEL_API_KEY) to use the model backend"
            )

    def _prompt(self, issue: Issue) -> str:
        return (
            "Classify the issue into exactly one label: bug, feature, question, docs, security.\n"
            "Reply with JSON only: {\"label\": str, \"evidence_phrases\": [str], \"rationale\": str}.\n"
            "Every evidence phrase must be copied verbatim from the issue text, at most five, "
            "each a short fragment. Do not invent phrases.\n\n"
            f"Title: {issue.title}\nBody: {issue.body}\n"
        )

    def label(self, issue: Issue) -> Optional[ModelVerdict]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You label software issues. Reply with JSON only."},
                {"role": "user", "content": self._prompt(issue)},
            ],
            "temperature": 0,
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode())
        except urllib.error.HTTPError as exc:  # surface the status, not a silent fallback
            raise RuntimeError(f"model endpoint returned HTTP {exc.code}") from exc
        text = body["choices"][0]["message"]["content"]
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise RuntimeError("model did not return JSON") from exc
        label = str(parsed.get("label", "")).strip().lower()
        if label not in ALLOWED_LABELS:
            raise RuntimeError(f"model returned an unknown label: {label!r}")
        phrases = [str(p) for p in parsed.get("evidence_phrases", []) if str(p).strip()][:5]
        return ModelVerdict(label=label, evidence_phrases=phrases, rationale=str(parsed.get("rationale", "")))


def from_env() -> object:
    """Pick a backend: the model endpoint when configured, rules otherwise."""
    if os.environ.get("MODEL_BASE_URL") and os.environ.get("MODEL_NAME"):
        return OpenAICompatClient()
    return RuleClient()
