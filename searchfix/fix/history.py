"""Local linear revisions. Never serialize callables or candidate payloads."""

import hashlib
import json
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from searchfix.fix.rules import Conflict, Rule, validate


@dataclass(frozen=True)
class Revision:
    id: str
    parent: str | None
    message: str
    timestamp: str
    rules: tuple

    @classmethod
    def create(cls, parent, message, rules):
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Commit message required")
        return cls(
            uuid.uuid4().hex[:16],
            parent,
            message,
            datetime.now(timezone.utc).isoformat(),
            tuple(rules),
        )


def restore(rows):
    rules = tuple(Rule(**r) for r in rows)
    if len(set(r.key for r in rules)) != len(rules):
        raise Conflict("Duplicate checks")
    validate(rules)
    return rules


def read(path):
    data = json.loads(Path(path).read_text(encoding="utf8"))
    if data.get("format") != "searchfix-1":
        raise ValueError("Unknown workspace format")
    log = []
    seen = set()
    for row in data["history"]:
        rev = Revision(**{**row, "rules": restore(row["rules"])})
        if (
            rev.id in seen
            or not isinstance(rev.id, str)
            or len(rev.id) != 16
            or rev.parent != (log[-1].id if log else None)
        ):
            raise ValueError("Invalid revision chain")
        seen.add(rev.id)
        log.append(rev)
    return log, restore(data["draft"])


def write(path, log, rules):
    doc = {
        "format": "searchfix-1",
        "history": [asdict(r) for r in log],
        "draft": [asdict(r) for r in rules],
    }
    write_json(path, doc, indent=2)


def write_json(path, doc, *, indent=None):
    """Replace a snapshot only after the entire JSON payload is durable."""
    path = Path(path)
    tmp = tempfile.NamedTemporaryFile(
        dir=path.parent, delete=False, mode="w", encoding="utf8"
    )
    try:
        with tmp:
            json.dump(doc, tmp, ensure_ascii=False, indent=indent, allow_nan=False)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _digest(obj):
    return hashlib.sha256(
        json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
