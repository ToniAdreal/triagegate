"""Hash-chained decision log.

Each record commits to the hash of the record before it, so a later edit breaks
verification. An audit trail that can be checked without trusting the writer.
"""

from __future__ import annotations

import hashlib
import json
from typing import Dict, List

GENESIS = "0" * 64


def _digest(prev_hash: str, payload: Dict) -> str:
    body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(prev_hash.encode() + b"|" + body).hexdigest()


def append(chain: List[Dict], payload: Dict) -> Dict:
    """Append one payload to the chain and return the stored record."""
    prev = chain[-1]["hash"] if chain else GENESIS
    record = {"prev": prev, "payload": payload, "hash": _digest(prev, payload)}
    chain.append(record)
    return record


def verify(chain: List[Dict]) -> bool:
    """True when every link and hash checks out."""
    prev = GENESIS
    for record in chain:
        if record.get("prev") != prev:
            return False
        if _digest(prev, record.get("payload", {})) != record.get("hash"):
            return False
        prev = record["hash"]
    return True
