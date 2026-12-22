"""Signed comparisons in query-relative coordinates."""

import numpy as np

from searchfix.generalize.ranking import signals, tokens
from searchfix.generalize.scopes import unit


def attributes(query, titles, cosines):
    terms = tokens(query)
    out = []
    for title, c in zip(titles, cosines, strict=True):
        t = tokens(title)
        hit = [t.index(w) if w in t else 9999 for w in terms]
        decay = sum((1 + i / 4) ** -1 for i in hit) / max(1, len(hit))
        span = sum(w in t[:3] for w in terms) / max(1, len(terms))
        extra = sum(w.isdigit() and w not in terms for w in set(t))
        out.append(
            [*signals(query, title, c), decay, span, np.log1p(len(t)), np.log1p(extra)]
        )
    return np.array(out)


SCALE = np.array([0.4, 0.25, 0.2, 0.5, 0.05, 0.25, 0.25, 1.0, 1.0])
SIGN_SCALE = np.array([1.0, 0.6, 0.6, 1.0, 0.15])


def rank_vote(delta, background):
    """Expected signed wins against the same positions in unrelated lists."""
    difference = delta[..., None, :] - background
    return np.where(np.abs(difference) < 1e-10, 0.0, np.sign(difference)).mean(axis=-2)


def background_lists(ws, queries, encode):
    """Keep feature matrices only while compiling. Use unedited result orders."""
    if queries is None or isinstance(queries, str):
        raise ValueError("Supply representative background queries")
    out = []
    for q in dict.fromkeys(queries):
        ids, rows = ws._source(q)
        if len(ids) < 2:
            continue
        titles = list(ws._labels(rows).values())
        if not all(t.strip() for t in titles):
            raise ValueError("Need product titles")
        vectors = encode([q, *titles])
        out.append(attributes(q, titles, vectors[1:] @ vectors[0]))
    return out


def fit_edit(background, i, j, delta):
    refs = [a[i] - a[j] for a in background if len(a) > max(i, j)]
    if len(refs) < 2:
        raise ValueError("Need at least two background lists covering both ranks")
    return rank_vote(delta, np.asarray(refs)).tolist(), len(refs)


def feedback_scores(mode, f, base, edits):
    a = np.asarray([e["preference"] for e in edits])
    total = np.array([e["strength"] for e in edits]) @ a
    if mode == "feedback":
        return 2 * base + (f[:, :5] - f[0, :5]) @ (
            total[:5] / SIGN_SCALE / np.sqrt(len(edits))
        )
    return 0.7 * base + ((f - f[0]) / SCALE) @ unit(total)
