"""Learn a shared title signal from pair comparisons, correcting score selection bias."""

from hashlib import sha256

import numpy as np

from searchfix.update_model.subspace import AXES, features


def fingerprint(query):
    return sha256(query.encode()).hexdigest()


def fit(contrasts, gaps):
    """Residualize on the original margin before fitting a regularized pair ranker."""
    x = np.asarray(contrasts, dtype=float)
    d = np.asarray(gaps, dtype=float)
    if len(x) < 5:
        return None
    # In corrections, high-scoring candidates are disproportionately negatives.
    # Remove the component predictable solely from the original signed gap.
    x = x - np.outer(d, d @ x) / max(float(d @ d), 1e-12)
    w = np.linalg.solve(x.T @ x + 10 * np.eye(x.shape[1]), x.sum(axis=0))
    # Use only positive evidence for matching a query, never reward mismatches.
    w = np.maximum(w, 0)
    if np.linalg.norm(w) < 1e-8:
        return None
    return w / np.linalg.norm(w)


def strength(count):
    return 1.5 * count / (count + 80)


def learn(provider, rules, mode):
    from searchfix.fix.engines import BM25Provider

    active = [r for r in rules if r.enabled]
    if len({r.query for r in active}) < 5:
        return None
    ids = {
        str(doc.get("id", i) if isinstance(doc, dict) else i): i
        for i, doc in enumerate(provider.documents)
    }
    grouped = {}
    for r in active:
        pair = [ids[r.prefer], ids[r.over]]
        titles = [provider.documents[i] for i in pair]
        titles = [d.get("title") if isinstance(d, dict) else d for d in titles]
        if not all(isinstance(t, str) and t.strip() for t in titles):
            continue
        if isinstance(provider, BM25Provider):
            scores = provider.index.get_batch_scores(provider.tokenize(r.query), pair)
        else:
            scores = provider._scores(r.query, provider.encode(r.query), pair)
        p, n = features(r.query, titles)
        grouped.setdefault(r.query, []).append(np.r_[p - n, scores[0] - scores[1]])
    if len(grouped) < 5:
        return None
    rows = np.stack([np.mean(v, axis=0) for v in grouped.values()])
    w = fit(rows[:, :-1], rows[:, -1])
    if w is None:
        return None
    return dict(
        weights=w.tolist(),
        scale=min(strength(len(grouped)), 0.3 if mode == "conservative" else 1.5),
        sources=sorted({fingerprint(r.query) for r in active}),
    )


def validate(state):
    if state is None:
        return
    w = np.asarray(state["weights"], dtype=float)
    if (
        w.shape != (len(AXES),)
        or not 0 < state["scale"] <= 1.5
        or not np.isfinite(w).all()
        or (w < 0).any()
        or not isinstance(state["sources"], list)
        or not all(isinstance(q, str) and len(q) == 64 for q in state["sources"])
    ):
        raise ValueError("Invalid transfer model")


def apply(state, query, rows):
    if not state or len(rows) < 2 or fingerprint(query) in state["sources"]:
        return rows
    titles = [r.get("title") for r in rows]
    if not all(isinstance(t, str) and t.strip() for t in titles):
        return rows
    s = np.array([r["score"] for r in rows])
    v = features(query, titles) @ state["weights"]
    if v.std() < 1e-7:
        return rows
    delta = (v - v.mean()) / v.std() * state["scale"] * max(s.std(), 1e-7)
    return sorted(
        [dict(r, score=float(score)) for r, score in zip(rows, s + delta)],
        key=lambda r: -r["score"],
    )
