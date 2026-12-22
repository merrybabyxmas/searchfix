from dataclasses import dataclass
from typing import Any

import numpy as np


def unit(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all() or np.linalg.norm(x) < 1e-12:
        raise ValueError("Expected finite nonzero vector")
    return x / np.linalg.norm(x)


@dataclass(frozen=True)
class Batch:
    ids: tuple
    scores: np.ndarray
    items: tuple
    vectors: Any = None

    @classmethod
    def arrays(cls, ids, scores=None, *, items=None, vectors=None, distance=False):
        ids = tuple(map(str, ids))
        n = len(ids)
        items = tuple(items) if items is not None else ids
        if len(set(ids)) != n or len(items) != n or any(i in ("", "None") for i in ids):
            raise ValueError("Provide unique nonempty IDs and aligned items")
        if scores is None:
            if distance:
                raise ValueError("Distances are missing")
            scores = -np.arange(n)
        s = np.array(scores, dtype=float, copy=True)
        if s.shape != (n,) or not np.isfinite(s).all():
            raise ValueError("Invalid scores")
        v = None
        if vectors is not None and n:
            v = np.stack([unit(x) for x in vectors])
            if len(v) != n:
                raise ValueError("Vectors must align with IDs")
            v.setflags(write=False)
        if distance:
            s *= -1
        s.setflags(write=False)
        return cls(ids, s, items, v)

    @classmethod
    def records(cls, rows, *, key="id", score="score", **kwargs):
        rows = tuple(rows)

        def read(r, f):
            if callable(f):
                return f(r)
            return r[f] if hasattr(r, "keys") else getattr(r, f)

        return cls.arrays(
            [read(r, key) for r in rows],
            None if score is None else [read(r, score) for r in rows],
            items=rows,
            **kwargs,
        )

    def base(self):
        s = self.scores
        if not len(s):
            return s.copy()
        span = np.ptp(s)
        return (s - s.min()) / (span if span > 0 else 1)


@dataclass(frozen=True)
class Result:
    batch: Batch
    scores: np.ndarray
    order: np.ndarray
    applied: tuple

    @property
    def items(self):
        return [self.batch.items[i] for i in self.order]

    @property
    def ids(self):
        return [self.batch.ids[i] for i in self.order]

    def diff(self):
        ranks = np.argsort(np.argsort(-self.batch.scores, kind="stable"))
        return [
            dict(
                id=self.batch.ids[i],
                before=int(ranks[i]) + 1,
                after=j + 1,
                delta=float(self.scores[i] - self.batch.base()[i]),
            )
            for j, i in enumerate(self.order)
            if ranks[i] != j
        ]


@dataclass(frozen=True)
class Edit:
    query: str
    prefer: str
    over: str
    direction: Any
    context: Any


class PairEditor:
    """One active pair per exact query. Nearest qualifying edit wins for new queries."""

    def __init__(self, *, margin=0.02, strength=0.25, threshold=None):
        if not (
            0 < margin <= 1
            and 0 <= strength <= 1
            and (threshold is None or 0 <= threshold <= 1)
        ):
            raise ValueError("Invalid hyperparameters")
        self.margin, self.strength, self.threshold = margin, strength, threshold
        self._active = {}

    def prefer(self, query, batch, positive, negative, *, context=None):
        """Create an edit for preview or commit."""
        a, b = map(batch.ids.index, (str(positive), str(negative)))
        if a == b:
            raise ValueError("Same document")
        direction = None
        if batch.vectors is not None:
            d = batch.vectors[a] - batch.vectors[b]
            if np.linalg.norm(d) > 1e-10:
                direction = unit(d)
                direction.setflags(write=False)
        c = None if context is None else unit(context)
        if c is not None:
            c.setflags(write=False)
        return Edit(query, str(positive), str(negative), direction, c)

    def commit(self, edit):
        if edit.query in self._active:
            raise ValueError("One edit per query. Revert before replacing.")
        self._active[edit.query] = edit
        return edit.query

    def remove(self, query):
        return self._active.pop(query)

    def preview(self, edit, query, batch, *, context=None):
        return self._apply(edit, query, batch, context)

    def rerank(self, query, batch, *, context=None):
        edit = self._active.get(query)
        if self.threshold is not None and edit is None and context is not None:
            c = unit(context)
            pool = [
                e
                for e in self._active.values()
                if e.context is not None and e.direction is not None
            ]
            edit = max(pool, key=lambda e: e.context @ c, default=None)
        return self._apply(edit, query, batch, context)

    def _apply(self, edit, query, batch, context):
        s = batch.base()
        same = edit is not None and edit.query == query
        gate = float(same)
        if (
            self.threshold is not None
            and not same
            and edit is not None
            and context is not None
            and edit.context is not None
        ):
            sim = float(edit.context @ unit(context))
            if sim >= self.threshold:
                gate = max(0.0, sim)
        used = ()
        if (
            gate
            and batch.vectors is not None
            and edit.direction is not None
            and self.strength
        ):
            s += gate * self.strength * (batch.vectors @ edit.direction)
            used = (edit.query,)
        if same and edit.prefer in batch.ids and edit.over in batch.ids:
            a, b = batch.ids.index(edit.prefer), batch.ids.index(edit.over)
            # Orthogonal projection onto the pair constraint, after optional transfer.
            shift = max(0.0, s[b] - s[a] + self.margin) / 2
            s[a] += shift
            s[b] -= shift
            used = (edit.query,)
        return Result(batch, s, np.argsort(-s, kind="stable"), used)
