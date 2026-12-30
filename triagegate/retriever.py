"""Lexical retrieval for duplicate detection and for citing prior issues.

Dependency-free on purpose: the build has to run with no API key, no paid
model and no network. An embedding backend can replace ``similar`` behind the
same interface.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "does",
    "for", "from", "has", "have", "how", "i", "if", "in", "is", "it", "its",
    "me", "my", "not", "of", "on", "or", "our", "so", "that", "the", "their",
    "then", "there", "these", "they", "this", "to", "was", "we", "when", "which",
    "why", "will", "with", "you", "your", "please", "thanks", "hi", "hello",
}

_TOKEN = re.compile(r"[a-z0-9][a-z0-9_+#.-]*")


def tokenize(text: str) -> List[str]:
    """Lowercase word tokens with a light plural strip."""
    out: List[str] = []
    for raw in _TOKEN.findall(text.lower()):
        if raw in STOPWORDS or len(raw) < 2:
            continue
        out.append(raw[:-1] if len(raw) > 3 and raw.endswith("s") else raw)
    return out


def _vector(tokens: Iterable[str]) -> Dict[str, float]:
    return {t: 1.0 + math.log(c) for t, c in Counter(tokens).items()}


def cosine(a: Dict[str, float], b: Dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return 0.0 if na == 0 or nb == 0 else dot / (na * nb)


class IssueIndex:
    """An in-memory index over issues already seen."""

    def __init__(self, issues: Sequence) -> None:
        self._items: List[Tuple[str, Dict[str, float]]] = [
            (issue.id, _vector(tokenize(issue.text()))) for issue in issues
        ]

    def similar(self, text: str, k: int = 3) -> List[Tuple[str, float]]:
        vec = _vector(tokenize(text))
        scored = [(iid, cosine(vec, iv)) for iid, iv in self._items]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return [pair for pair in scored[:k] if pair[1] > 0.0]
