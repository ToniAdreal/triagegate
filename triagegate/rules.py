"""Declared label rules and the scorer that applies them.

Kept in its own module so both the agent and the model backends can use them
without a circular import.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from .retriever import tokenize

LABEL_RULES: Dict[str, Dict[str, float]] = {
    "security": {
        "vulnerability": 1.5, "cve": 1.5, "xss": 1.5, "injection": 1.5,
        "csrf": 1.5, "auth bypass": 2.0, "secret": 1.2, "token leak": 2.0,
        "leaked": 1.2, "rce": 2.0, "ssrf": 1.5, "path traversal": 2.0,
        "deserialization": 1.5, "exploit": 1.5,
    },
    "bug": {
        "crash": 1.5, "error": 1.2, "exception": 1.5, "fails": 1.2,
        "failure": 1.2, "broken": 1.5, "regression": 1.5, "traceback": 1.5,
        "timeout": 1.0, "wrong": 1.0, "incorrect": 1.0, "does not work": 1.5,
        "freeze": 1.2, "500": 1.0,
    },
    "feature": {
        "add": 1.0, "support": 1.0, "feature": 1.2, "request": 1.0,
        "allow": 1.0, "enable": 1.0, "option": 0.8, "would like": 1.5,
        "proposal": 1.2, "enhancement": 1.5,
    },
    "question": {
        "how do i": 1.5, "how to": 1.2, "question": 1.2, "why does": 1.5,
        "is there a way": 1.5, "what is": 1.0, "clarification": 1.2,
    },
    "docs": {
        "typo": 1.5, "docs": 1.5, "readme": 1.5, "guide": 1.0,
        "wording": 1.2, "quickstart": 1.2,
    },
}


def _matches(lowered: str, tokens: set, phrase: str) -> bool:
    return phrase in lowered if " " in phrase else phrase in tokens


def score_labels(text: str) -> Tuple[Dict[str, float], Dict[str, List[str]]]:
    lowered = text.lower()
    tokens = set(tokenize(text))
    scores: Dict[str, float] = {}
    hits: Dict[str, List[str]] = {}
    for label, rules in LABEL_RULES.items():
        total = 0.0
        matched: List[str] = []
        for phrase, weight in rules.items():
            if _matches(lowered, tokens, phrase):
                total += weight
                matched.append(phrase)
        if total:
            scores[label] = total
            hits[label] = matched
    return scores, hits
