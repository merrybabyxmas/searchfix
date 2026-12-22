"""Validate choices and turn each event into dense and lexical evidence."""

import numpy as np

from searchfix.fix.history import _digest
from searchfix.generalize.scopes import _encode


def choice_vector(space, chosen, over):
    v = space.vectors[space.index[chosen]]
    if over is not None:
        if chosen == over:
            raise ValueError("Expected distinct items")
        v = (v - space.vectors[space.index[over]]) / 2
    return v


def update_terms(space, lexical, chosen, over):
    w = space.words
    if w is not None:
        choices = [(chosen, 1.0)] if over is None else [(chosen, 0.5), (over, -0.5)]
        for key, weight in choices:
            i = space.index[key]
            for k in range(w.indptr[i], w.indptr[i + 1]):
                j = int(w.indices[k])
                lexical[j] = lexical.get(j, 0.0) + weight * float(w.data[k])


def record_event(
    space,
    edits,
    embed,
    chosen,
    *,
    source=None,
    over=None,
    minimum=0.0,
    strength=1.0,
    negative=False,
):
    if chosen not in space.index or (
        over is not None and (over == chosen or over not in space.index)
    ):
        raise ValueError("Expected distinct catalog IDs")
    if not 0 <= minimum <= 1 or not 0 <= strength <= 5:
        raise ValueError("Invalid scope settings")
    if source is not None and (not isinstance(source, str) or not source.strip()):
        raise ValueError("Expected a source query")
    if minimum and (source is None or embed is None):
        raise ValueError("A radius requires a source query and encoder")
    if type(negative) is not bool or (negative and over is not None):
        raise ValueError("Use a single dislike or a preferred pair")
    key = _digest([source, chosen, over] + (["negative"] if negative else []))[:20]
    if any(e["id"] == key for e in edits):
        raise ValueError("Duplicate feedback")
    vector = _encode(embed, [source])[0].tolist() if source and embed else []
    edits.append(
        dict(
            id=key,
            prefer=chosen,
            **({"negative": True} if negative else {}),
            over=over,
            source=source,
            source_vector=vector,
            minimum=float(minimum),
            strength=float(strength),
            enabled=True,
            include={},
            exclude={},
        )
    )
    return key


def candidate_signals(space, eligible, ids):
    def indices(side):
        return [space.index[e[side] or e["prefer"]] for e, _ in eligible]

    pos, neg = indices("prefer"), indices("over")
    pair = np.array([e["over"] is not None for e, _ in eligible])[:, None]

    sign = np.array([-1.0 if e.get("negative") else 1.0 for e, _ in eligible])[:, None]

    def combine(a, b):
        return sign * np.where(pair, (a - b) / 2, a)

    v = space.vectors
    dense = combine(v[pos], v[neg]) @ v[ids].T
    w = space.words
    lex = np.zeros_like(dense)
    if w is not None:
        cand = w[ids].T
        lex = combine((w[pos] @ cand).toarray(), (w[neg] @ cand).toarray())
    weights = np.array([e["strength"] for e, _ in eligible])
    return dense, lex, weights
