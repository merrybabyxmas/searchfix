"""Score personal preferences and protect the original top results."""

import numpy as np


def standard(x):
    return (x - x.mean(axis=-1, keepdims=True)) / np.maximum(
        x.std(axis=-1, keepdims=True), 1e-8
    )


def adjustment(similarity, count, strength=1.0):
    return strength * min(1.0, np.sqrt(count / 20)) * standard(similarity)


def protected_scores(scores, keep):
    """Candidates are in descending engine order. Preserve membership, then rerank."""
    if not scores.shape[-1]:
        return scores
    return scores + (np.arange(scores.shape[-1]) < np.asarray(keep)[..., None]) * (
        np.ptp(scores, axis=-1, keepdims=True) + 1
    )


EVIDENCE_POLICIES = ("adaptive", "tiered", "protected", "shield", "taper")


def protection(policy, k, size):
    ranks = np.arange(size)
    if policy == "taper":
        return 1.5 * np.sqrt(np.maximum(0, k - ranks) / k)
    if policy == "shield":
        return (ranks < k // 2).astype(float)
    if policy == "tiered":
        return 0.4 * (ranks < k // 2) + 0.4 * (ranks < int(0.9 * k))
    if policy == "protected":
        return 0.4 * (ranks < k // 2) + 1.2 * (ranks < int(0.8 * k))
    return np.zeros(size)


def reserve(confidence, k, policy):
    if policy == "open" or policy in EVIDENCE_POLICIES:
        return np.zeros_like(confidence, dtype=int)
    if policy in ("balanced", "constant", "auto"):
        return np.where(confidence < 0.025, int(0.7 * k), 0)
    if policy == "conservative":
        return np.where(confidence < 0.05, int(0.9 * k), int(0.5 * k))
    raise ValueError("Unknown protection policy")


def top_indices(total, keep, k):
    """Protect membership, then sort by score with original order as tie-breaker."""
    if not keep:
        return np.argsort(-total, kind="stable")[:k]
    selected = np.argsort(-protected_scores(total, keep), kind="stable")[:k]
    selected.sort()
    return selected[np.argsort(-total[selected], kind="stable")]


def evidence(dense, lex, central, weights=None):
    """Accumulate evidence in native cosine units, without inflating weak votes."""
    m = dense.shape[-2]
    coef = np.ones(m) if weights is None else weights
    semantic = np.einsum("...ij,i->...j", dense, coef)
    votes = np.einsum("...ij,i->...j", np.sign(lex), coef)
    aligned = np.where(semantic * votes > 0, votes, 0.0)
    signal = (0.35 * semantic + 0.25 * aligned) * min(1.0, 20 / m)
    active = np.ptp(signal, axis=-1, keepdims=True) > 1e-8
    return np.where(active, signal + 0.25 * central, 0.0)


def rank_collaborative(rows, space, total, count, strength, k):
    direction = strength * total / (8 + count)
    ranked = []
    for row in rows:
        j = space.index.get(row["id"])
        delta = 0.0 if j is None else float(space.vectors[j] @ direction)
        score = float(row["score"]) + delta
        if not np.isfinite(score):
            raise ValueError("Invalid score")
        ranked.append(dict(row, preference_delta=delta, personal_score=score))
    return sorted(ranked, key=lambda row: -row["personal_score"])[:k]


def rank_individual(rows, space, total, count, lexical, strength):
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("Invalid strength")
    rows = list(rows)
    if not rows:
        return []
    scores = np.asarray([row["score"] for row in rows], dtype=float)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Expected finite scores")
    known = np.array([row["id"] in space.index for row in rows])
    delta = np.zeros(len(rows))
    if count and known.sum() > 1 and strength:
        ids = [space.index[row["id"]] for row in rows if row["id"] in space.index]
        sim = space.vectors[ids] @ (total / count)
        if space.words is not None:
            w = space.words[ids]
            weights = np.fromiter((lexical.get(j, 0.0) for j in w.indices), dtype=float)
            lex = np.bincount(
                np.repeat(np.arange(len(ids)), np.diff(w.indptr)),
                weights=weights * w.data,
                minlength=len(ids),
            )
            sim = 2 * standard(sim) + standard(lex)
        if np.std(sim) > 1e-8:
            delta[known] = adjustment(sim, count, strength)
    final = standard(scores) + delta
    return [
        dict(
            rows[j],
            preference_delta=float(delta[j]),
            personal_score=float(final[j]),
        )
        for j in np.argsort(-final, kind="stable")
    ]
