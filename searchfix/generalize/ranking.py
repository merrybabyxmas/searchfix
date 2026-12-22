"""Score candidates, transfer feedback and limit external reranking work."""

import json
import re
from pathlib import Path

import numpy as np

from searchfix.fix.editor import Result
from searchfix.fix.history import write_json


def tokens(s):
    return re.findall(r"[a-z]+|[0-9]+|[^\W\d_a-z]+", s.casefold())


def signals(query, title, semantic):
    q, t = tokens(query), tokens(title)
    words = set(q)
    nums = {w for w in words if w.isdigit()}

    def fraction(a, b):
        return len(a & set(b)) / max(1, len(a))

    # Title head is often more descriptive than tail specifications.
    return np.array(
        [
            fraction(words, t),
            fraction(words, t[:7]),
            fraction(nums, t),
            float(bool(q) and (" " + " ".join(q) + " ") in (" " + " ".join(t) + " ")),
            semantic,
        ]
    )


def prior(f):
    return f @ np.array([0.10, 0.15, 0.22, 0.065, 0.85])


def signal_matrix(query, titles, cosines):
    if cosines is None:
        cosines = np.zeros(len(titles))
    return np.asarray(
        [signals(query, t, c) for t, c in zip(titles, cosines, strict=True)],
        dtype=float,
    ).reshape(-1, 5)


def guarded(batch, query, titles, cosines=None, *, extra=None, budget=None, scale=1.0):
    """Supply raw cosine similarities in input order. Optional budget caps moved items."""
    if len(titles) != len(batch.ids):
        raise ValueError("Titles must align with batch")
    if not len(batch.ids):
        return Result(batch, batch.base(), np.array([], dtype=int), ())
    f = signal_matrix(query, titles, cosines)
    delta = scale * prior(f)
    if extra is not None:
        delta += f @ extra
    if not np.isfinite(delta).all():
        raise ValueError("Non-finite signals")
    s = batch.base()
    proposed = s + delta
    old = np.argsort(-s, kind="stable")
    new = np.argsort(-proposed, kind="stable")
    if budget is not None and (new != old).sum() > budget:
        return Result(batch, s, old, ())
    return Result(batch, proposed, new, ("guard",))


def promote(base, delta, limit=5, margin=0.08):
    """Only move one challenger into top slot. Preserve all other relative order."""
    old = np.argsort(-base, axis=-1, kind="stable")
    shortlist = old[..., :limit]
    trial = base + delta
    local = np.take_along_axis(trial, shortlist, axis=-1)
    ix = np.argmax(local, axis=-1, keepdims=True)
    winner = np.take_along_axis(shortlist, ix, axis=-1)
    advantage = np.take_along_axis(local, ix, axis=-1) - local[..., :1]
    new = base.copy()
    np.put_along_axis(
        new,
        winner,
        np.where(
            advantage >= margin,
            np.max(base, axis=-1, keepdims=True) + 1e-6,
            np.take_along_axis(base, winner, axis=-1),
        ),
        axis=-1,
    )
    return new


LABELS = ("coverage", "early", "numeric", "phrase", "semantic")


def features(batch, query, titles, cosines):
    if len(batch.ids) != len(titles):
        raise ValueError("Align titles with ids")
    f = signal_matrix(query, titles, cosines)
    if not np.isfinite(f).all() or np.any(abs(f[:, 4]) > 1.0001):
        raise ValueError("Expected finite cosine similarities")
    return f


class Transfer:
    """Observe representative ranked lists before teaching. Use one instance per engine."""

    def __init__(self):
        self.background = {}
        self.edits = {}

    def observe(self, batch, query, titles, cosines=None):
        if self.edits:
            raise ValueError("Freeze background before edits")
        f = features(batch, query, titles, cosines)[
            np.argsort(-batch.scores, kind="stable")
        ]
        n = len(f)
        count, total = self.background.get(n, (0, np.zeros_like(f)))
        self.background[n] = (count + 1, total + f)
        return self

    def prefer(self, name, batch, query, titles, positive, negative, cosines=None):
        if not isinstance(name, str) or not name or name in self.edits:
            raise ValueError("Supply a new nonempty edit name")
        f = features(batch, query, titles, cosines)
        a, b = batch.ids.index(str(positive)), batch.ids.index(str(negative))
        ranks = np.argsort(np.argsort(-batch.scores, kind="stable"))
        i, j = ranks[a], ranks[b]
        if i <= j:
            raise ValueError("Expected an inverted pair")
        null = np.zeros(5)
        n = 0
        for size, (count, total) in self.background.items():
            if size > i:
                null += total[i] - total[j]
                n += count
        if not n:
            raise ValueError("Need background observations covering these ranks")
        self.edits[name] = f[a] - f[b] - null / n
        return self

    def remove(self, name):
        del self.edits[name]

    @property
    def weights(self):
        return np.clip(
            sum(self.edits.values(), np.zeros(5)) / (10 + len(self.edits)), 0, 0.25
        )

    def explain(self):
        return dict(zip(LABELS, self.weights.tolist()))

    def rerank(self, batch, query, titles, cosines=None, *, mode="small"):
        f = features(batch, query, titles, cosines)
        base = batch.base()
        if mode not in ("small", "full", "transfer_only"):
            raise ValueError("Invalid mode")
        delta = f @ self.weights
        if mode != "transfer_only":
            delta += prior(f)
        if mode == "small" and len(base):
            scores = promote(base, delta)
        else:
            scores = base + delta
        return Result(
            batch, scores, np.argsort(-scores, kind="stable"), tuple(self.edits)
        )

    def save(self, path):
        write_json(path, self._payload())

    @classmethod
    def load(cls, path):
        return cls.loads(Path(path).read_text(encoding="utf8"))

    def dumps(self):
        return json.dumps(self._payload(), allow_nan=False)

    def _payload(self):
        return dict(
            version=1,
            background={k: [c, v.tolist()] for k, (c, v) in self.background.items()},
            edits={k: v.tolist() for k, v in self.edits.items()},
        )

    @classmethod
    def loads(cls, payload):
        p = json.loads(payload)
        if p["version"] != 1:
            raise ValueError("Unknown version")
        t = cls()
        for k, (c, v) in p["background"].items():
            z = np.asarray(v, dtype=float).reshape(int(k), 5)
            if not np.isfinite(z).all() or int(c) < 1:
                raise ValueError("Bad background")
            t.background[int(k)] = (int(c), z)
        for k, v in p["edits"].items():
            z = np.asarray(v, dtype=float).reshape(5)
            if not np.isfinite(z).all():
                raise ValueError("Bad edit")
            t.edits[k] = z
        return t


def plan(base, features, mode="adaptive", k=6):
    if k < 1:
        raise ValueError("positive k required")
    old = np.argsort(-base, axis=-1, kind="stable")
    proposal = base + 2 * prior(features)
    new = np.argsort(-proposal, axis=-1, kind="stable")
    if mode == "original":
        return old, np.minimum(k, np.isfinite(base).sum(axis=-1))
    if mode == "fixed":
        return new, np.minimum(k, np.isfinite(base).sum(axis=-1))
    if mode != "adaptive":
        raise ValueError("Unknown policy")
    # Spend half budget on queries whose top-three membership agrees.
    stable = (np.sort(old[..., :3], axis=-1) == np.sort(new[..., :3], axis=-1)).all(
        axis=-1
    )
    size = np.where(stable, max(1, k // 2), k)
    return new, np.minimum(size, np.isfinite(base).sum(axis=-1))


def rerank_budget(batch, query, titles, cosines, scorer, *, mode="adaptive", k=6):
    """scorer(query, selected_titles) -> higher-is-better sequence, in supplied order."""
    if len(titles) != len(batch.ids):
        raise ValueError("unaligned input")
    if not len(titles):
        return Result(batch, batch.base(), np.array([], int), ())
    features = signal_matrix(query, titles, cosines)
    if not np.isfinite(features).all():
        raise ValueError("invalid cosine")
    ranked, n = plan(batch.base(), features, mode, k)
    head = ranked[: int(n)]
    scores = np.asarray(list(scorer(query, [titles[i] for i in head])), dtype=float)
    if scores.shape != head.shape or not np.isfinite(scores).all():
        raise ValueError("invalid scorer output")
    out = np.r_[head[np.argsort(-scores, kind="stable")], ranked[len(head) :]]
    # Ordinal utility because the retriever and reranker have incompatible score units.
    return Result(batch, -np.argsort(out).astype(float), out, (f"{mode}:{n}",))
