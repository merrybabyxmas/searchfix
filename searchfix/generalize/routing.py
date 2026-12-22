"""Select the feedback that applies to a new query."""

import numpy as np


def build_gates(edits):
    gates = []
    for edit in edits:
        include = np.asarray([edit["source_vector"], *edit["include"].values()], float)
        exclude = np.asarray(list(edit["exclude"].values()), float).reshape(
            -1, include.shape[1]
        )
        gates.append((edit, include, exclude))
    return gates


def route(gates, q, v):
    hits = []
    for e, a, b in gates:
        pos = float(np.max(a @ v))
        neg = float(np.max(b @ v)) if len(b) else -1.0
        if q in e["exclude"] or not e["strength"]:
            continue
        if (
            q != e["source"]
            and q not in e["include"]
            and not ("preference" in e and e["minimum"] == 0 and not len(b))
            and (pos + 1e-10 < e["minimum"] or pos <= neg + 0.025)
        ):
            continue
        hits.append((e, max(0.05, min(1.0, pos))))
    return hits


def suggest_scopes(gates):
    """Propose changes while preserving manual anchors on conflicts."""
    changes = {}
    for a, _, _ in gates:
        votes = {}
        for b, _, _ in gates:
            q = b["source"]
            if q == a["source"] or q in a["include"] or q in a["exclude"]:
                continue
            score = np.dot(a["weights"], b["weights"])
            if score > 0.65:
                votes.setdefault(q, set()).add("include")
            if score < -0.5:
                votes.setdefault(q, set()).add("exclude")
        changes[a["id"]] = {
            name: [q for q, v in votes.items() if v == {name}]
            for name in ("include", "exclude")
        }
    return changes
