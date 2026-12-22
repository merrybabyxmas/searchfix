"""Fit a query projection in the document vector space before top-k retrieval."""

from copy import copy, deepcopy

import numpy as np

from searchfix.fix.engines import _depth
from searchfix.fix.rules import Conflict
from searchfix.update_model import bm25, towers


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def records(documents):
    result = []
    seen = set()
    for i, doc in enumerate(documents):
        if isinstance(doc, str):
            doc = {"title": doc}
        row = dict(doc)
        key = str(row.get("id", i))
        if key in seen or key in ("", "None"):
            raise ValueError("Documents must have unique stable IDs")
        seen.add(key)
        row.setdefault("id", key)
        result.append(row)
    if not result:
        raise ValueError("Empty document catalog")
    return result


class VectorIndex:
    """Frozen document vectors plus a learned, low-rank query layer."""

    def __init__(
        self,
        encoder,
        documents,
        vectors,
        *,
        metric,
        depth,
        kind,
        lexical=None,
        weight=1.0,
    ):
        self.encoder = encoder
        self.documents = records(documents)
        self.depth = _depth(depth)
        self.transfer = None
        self.kind = kind
        self.metric = metric
        if metric not in ("cosine", "dot", "l2", "euclid"):
            raise ValueError("Expected cosine, dot, l2 or euclid")
        self.lexical = lexical
        self.weight = weight
        if not 0 < weight <= 1 or (lexical is None) != (weight == 1):
            raise ValueError(
                "Hybrid dense_weight must be between zero and one, exclusive"
            )
        matrix = np.asarray(vectors, dtype=float)
        if (
            matrix.ndim != 2
            or len(matrix) != len(self.documents)
            or not matrix.shape[1]
            or not np.isfinite(matrix).all()
        ):
            raise ValueError("Invalid document vectors")
        self.vectors = normalize(matrix) if metric == "cosine" else matrix.copy()
        self.vectors.flags.writeable = False
        self.anchors = np.empty((0, matrix.shape[1]))
        self.shifts = np.empty_like(self.anchors)
        self.powers = np.empty(0)

    def _query(self, q):
        x = towers.encode(self.encoder, [q])[0]
        if len(x) != self.vectors.shape[1]:
            raise ValueError("Query and document dimensions differ")
        return normalize(x) if self.metric == "cosine" else x

    def _kernel(self, x):
        sim = np.clip(self.anchors @ normalize(x), 0, 1)
        # Compact support keeps unrelated corrections from accumulating in anisotropic spaces.
        return np.where(
            self.powers == 0, (np.maximum(sim - 0.92, 0) / 0.08) ** 2, sim**self.powers
        )

    def encode(self, query):
        x = self._query(query)
        return x + self._kernel(x) @ self.shifts

    def _scores(self, query, vector, ids=None):
        docs = self.vectors if ids is None else self.vectors[ids]
        if self.metric in ("l2", "euclid"):
            diff = docs - vector
            squared = np.einsum("ij,ij->i", diff, diff)
            return -squared if self.metric == "l2" else -np.sqrt(squared)
        scores = docs @ vector
        if self.lexical is not None:
            terms = self.lexical.tokenize(query)
            if ids is None:
                sparse = self.lexical.index.get_scores(terms)
            else:
                sparse = np.asarray(self.lexical.index.get_batch_scores(terms, ids))
            scores = self.weight * scores + (1 - self.weight) * sparse
        return scores

    def get_scores(self, query):
        return self._scores(query, self.encode(query))

    def __call__(self, query):
        from searchfix.update_model.selective import rank

        return rank(self, query, self.get_scores(query))

    def updated(self, rules, generalize):
        out = copy(self)
        out.documents = deepcopy(self.documents)
        if self.lexical:
            out.lexical = copy(self.lexical)
            out.lexical.index = bm25.compile_index(self.lexical, rules, generalize)
            out.lexical.documents = out.documents
        lookup = {str(doc["id"]): i for i, doc in enumerate(self.documents)}
        constraints = []
        for rule in rules:
            if not rule.enabled:
                continue
            x = self._query(rule.query)
            ids = [lookup[rule.prefer], lookup[rule.over]]
            constraints.append((rule.query, x, ids))
        if not constraints:
            return out
        anchors = normalize(np.stack([x for _, x, _ in constraints]))
        start = len(self.anchors)
        out.anchors = np.vstack([self.anchors, anchors])
        out.shifts = np.vstack([self.shifts, np.zeros_like(anchors)])
        out.powers = np.r_[self.powers, np.full(len(anchors), 0 if generalize else 16)]
        # Cache the Gram matrix for modest feedback sets. Most rows are sparse.
        kernels = None
        if len(out.anchors) <= 2048:
            kernels = [out._kernel(x) for _, x, _ in constraints]
        # Cyclic projections account for other edits that activate on the same query.
        for _ in range(256):
            moved = False
            for j, (q, x, ids) in enumerate(constraints):
                k = kernels[j] if kernels is not None else out._kernel(x)
                nz = np.flatnonzero(k)
                v = x + k[nz] @ out.shifts[nz]
                p, n = out._scores(q, v, ids)
                diff = out.vectors[ids[0]] - out.vectors[ids[1]]
                if out.metric in ("euclid", "l2"):
                    if out.metric == "euclid":
                        p, n = -p * p, -n * n
                    diff = 2 * diff
                else:
                    diff = diff * out.weight
                if p - n >= 0.01 - 1e-9:
                    continue
                denom = (diff @ diff) * k[start + j]
                if denom < 1e-14:
                    raise Conflict(
                        "Cannot separate identical document vectors or a zero query"
                    )
                out.shifts[start + j] += (0.01 - p + n) * diff / denom
                moved = True
            if not moved:
                return out
        raise Conflict(
            "Conflicting projection constraints. Check duplicate query vectors."
        )


def dense(
    encoder,
    documents,
    *,
    document_encoder=None,
    metric="cosine",
    depth=100,
    kind="dense",
    lexical=None,
    weight=1.0,
):
    docs = records(documents)
    encoder = towers.resolve(encoder)
    tower = encoder if document_encoder is None else towers.resolve(document_encoder)
    vectors = towers.encode(tower, [d["title"] for d in docs])
    return VectorIndex(
        encoder,
        docs,
        vectors,
        metric=metric,
        depth=depth,
        kind=kind,
        lexical=lexical,
        weight=weight,
    )
