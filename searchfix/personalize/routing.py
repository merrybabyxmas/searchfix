"""Per-feedback evidence computed on the candidates of one retrieval."""

import numpy as np

from searchfix.generalize.scopes import _encode
from searchfix.personalize.ranking import standard, top_indices


def select_feedback(edits, query, embed):
    vector = None
    for e in edits:
        if not e["enabled"] or not e["strength"] or query in e["exclude"]:
            continue
        force = query == e["source"] or query in e["include"]
        if not force and (e["minimum"] or e["exclude"]):
            if vector is None:
                vector = _encode(embed, [query])[0]
            pos = max(vector @ v for v in [e["source_vector"], *e["include"].values()])
            neg = max((vector @ v for v in e["exclude"].values()), default=-1.0)
            if pos + 1e-10 < e["minimum"] or pos <= neg + 0.025:
                continue
        yield e, force


def agreement_stats(dense, lex):
    """Input shape (..., edits, candidates). Ineligible edits are masked upstream."""
    count = dense.shape[-2]
    z = standard(dense)
    # Compare each edit with every other edit, excluding its self-vote.
    support = (z * (z.sum(-2, keepdims=True) - z)).mean(-1) / max(count - 1, 1)
    positive = lex > 0
    repeated = (positive & (positive.sum(-2, keepdims=True) > 1)).any(-1)
    return support, repeated, support.mean(-1)


def route(dense, lex, *, weights=None, force=None):
    support, repeated, confidence = agreement_stats(dense, lex)
    use = (support > 0) | repeated
    if force is not None:
        use |= force
    enabled = (confidence > -0.025) & (use.sum(-1) >= 2)
    if force is not None:
        enabled |= np.any(force, axis=-1)
    use = use & enabled[..., None]
    coef = use.astype(dense.dtype)
    if weights is not None:
        coef *= weights
    sem = np.einsum("...ij,...i->...j", dense, coef)
    title = np.einsum("...ij,...i->...j", lex, coef)
    signal = standard(2 * standard(sem) + standard(title))
    gain = np.minimum(1, np.sqrt(np.sum(coef**2, axis=-1) / 20))
    return signal * gain[..., None], use, support, repeated, confidence


def gate(scores, delta, keep, k, confidence, *, proposed=None):
    """Evaluate a proposed top-k against no action in standardized score units."""
    if proposed is None:
        proposed = top_indices(scores + delta, keep, k)
    weights = 1 / np.log2(2 + np.arange(k))
    weights /= weights.sum()
    reliability = float(np.clip(0.5 + confidence, 0, 1))
    gain = float(weights @ (delta[proposed] - delta[:k])) * reliability
    loss = max(0.0, float(weights @ (scores[:k] - scores[proposed])))
    churn = float(weights @ (proposed != np.arange(k)))
    risk = loss + 0.05 * churn
    return dict(gain=gain, risk=risk, utility=gain - risk, accepted=gain - risk > 1e-8)
