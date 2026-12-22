"""Learn a shared preference subspace and lift it into each query's neighborhood."""

import json
import re
from copy import copy, deepcopy
from pathlib import Path

import numpy as np

from searchfix.fix.history import _digest, write_json
from searchfix.fix.rules import StaleResult
from searchfix.generalize.feedback import rank_vote
from searchfix.generalize.scopes import _encode
from searchfix.update_model.encoder import EditableEncoder, _text, _unit

AXES = (
    "words",
    "early_words",
    "trigrams",
    "trigram_cosine",
    "word_cosine",
    "numbers",
    "phrase",
)


def _tokens(text):
    return re.findall(r"[a-z]+|[0-9]+|[^\W\d_a-z]+", text.casefold())


def _grams(tokens):
    return {
        s[i : i + 3] for t in tokens for s in [" " + t + " "] for i in range(len(s) - 2)
    }


def features(query, titles):
    words = _tokens(query)
    q = set(words)
    grams = _grams(words)
    nums = {t for t in q if t.isdigit()}
    rows = []
    for title in titles:
        tokens = _tokens(_text(title))
        terms = set(tokens)
        g = _grams(tokens)
        match = len(q & terms)
        overlap = len(grams & g)
        rows.append(
            [
                match / max(1, len(q)),
                len(q.intersection(tokens[:7])) / max(1, len(q)),
                overlap / max(1, len(grams)),
                overlap / np.sqrt(max(1, len(grams) * len(g))),
                match / np.sqrt(max(1, len(q) * len(terms))),
                len(nums & terms) / max(1, len(nums)),
                float(bool(words) and " ".join(words) in " ".join(tokens)),
            ]
        )
    return np.asarray(rows)


def basis(query, vector, titles, docs):
    """Rows span the candidate contrasts orthogonal to the input query."""
    f = features(query, titles)
    z = (f - f.mean(0)).T @ docs
    z -= np.outer(z @ vector, vector)
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    return np.divide(z, norms, out=np.zeros_like(z), where=norms > 1e-7)


def consensus(votes, *, rank=1):
    """Each row needs support from other queries. Return axes, weights, support."""
    n = len(votes)
    if n < 2:
        return np.empty((0, len(AXES))), np.zeros(len(AXES)), np.zeros(n)
    support = np.maximum(0, ((votes.sum(0) - votes) * votes).sum(1) / n)
    _, s, vt = np.linalg.svd(votes, full_matrices=False)
    axes = vt[:rank][s[:rank] > 1e-9]
    w = 0.08 * ((support @ votes) @ axes.T) @ axes / np.sqrt(n)
    return axes, w, support


def lift(q, b, w):
    """Limit the tangential edit length before restoring unit norm."""
    delta = np.asarray(w) @ b
    return q + delta / np.maximum(
        1, np.linalg.norm(delta, axis=-1, keepdims=True) / 0.45
    )


def calibrate(edits, history):
    """Match positions within unedited impressions. Retain no background titles."""
    if len(history) < 2:
        raise ValueError("Supply at least two unedited result lists")
    rows = {}
    for q, titles in history.items():
        if isinstance(titles, str):
            raise TypeError("Expected lists of titles in original rank order")
        ts = list(titles)
        if len(ts) >= 2:
            rows[q] = (ts, features(q, ts))
    votes = {}
    for e in edits:
        q = e["source"]
        if q not in rows:
            raise ValueError("Missing source impression: " + q)
        ts, f = rows[q]
        if ts.count(e["prefer"]) != 1 or ts.count(e["over"]) != 1:
            raise ValueError("Need both unique titles in the source impression")
        i, j = ts.index(e["prefer"]), ts.index(e["over"])
        ref = [a[i] - a[j] for _, a in rows.values() if len(a) > max(i, j)]
        if len(ref) < 2:
            raise ValueError("Insufficient background lists at these positions")
        votes[e["id"]] = dict(
            vote=rank_vote(f[i] - f[j], np.stack(ref)).tolist(),
            references=len(ref),
            ranks=[i + 1, j + 1],
        )
    return votes


class SubspaceEncoder:
    """Two-pass query encoder. retrieve(query, vector, depth) returns titles and vectors."""

    def __init__(self, editor, retrieve, index_id, votes, rank, depth):
        if not callable(retrieve):
            raise TypeError("Provide an unedited first-pass retriever")
        if (
            type(rank) is not int
            or not 1 <= rank <= len(AXES)
            or type(depth) is not int
            or depth < 2
        ):
            raise ValueError("Bad rank or depth")
        if editor.config["policy"] != "scoped":
            raise ValueError("Start from a scoped editor")
        self._editor = copy(editor)
        self._editor._data = deepcopy(editor._data)
        self._editor._cache = None
        self._retrieve = retrieve
        self._meta = dict(
            format="searchfix-subspace-1",
            index_id=_text(index_id),
            rank=rank,
            depth=depth,
            votes=votes,
        )
        self._refresh()

    @classmethod
    def fit(cls, editor, history, retrieve, *, index_id, rank=1, depth=20):
        return cls(
            editor, retrieve, index_id, calibrate(editor.edits, history), rank, depth
        )

    def _refresh(self):
        # One independent vote per source even when several pairs were corrected.
        grouped = {}
        self._sources = set()
        for e in self._editor.edits:
            if not e["enabled"] or not e["strength"]:
                continue
            q = e["source"]
            self._sources.add(q)
            v = self._meta["votes"][e["id"]]["vote"]
            grouped.setdefault(q, []).append(np.asarray(v) * e["strength"])
        votes = np.array([np.mean(grouped[q], axis=0) for q in sorted(grouped)])
        self._axes, self._weights, self._support = consensus(
            votes, rank=self._meta["rank"]
        )
        self._excluded = {
            q
            for e in self._editor.edits
            if e["enabled"] and e["strength"]
            for q in e["exclude"]
        }

    @property
    def version(self):
        return _digest([self._editor.version, self._meta])

    @property
    def edits(self):
        return self._editor.edits

    def report(self):
        return dict(
            version=self.version,
            rank=len(self._axes),
            axes=list(AXES),
            basis=self._axes.tolist(),
            weights=dict(zip(AXES, self._weights.tolist(), strict=True)),
            support=dict(
                zip(sorted(self._sources), self._support.tolist(), strict=True)
            ),
            votes=deepcopy(self._meta["votes"]),
        )

    def disable(self, uid):
        self._editor.disable(uid)
        self._refresh()

    def enable(self, uid):
        self._editor.enable(uid)
        self._refresh()

    def remove(self, uid):
        self._editor.remove(uid)
        del self._meta["votes"][uid]
        self._refresh()

    def encode_document(self, texts):
        return self._editor.encode_document(texts)

    def _one(self, q, x, *, direct=True):
        if direct and q in self._sources:
            return self._editor.encode(q), "source"
        if q in self._excluded or not np.any(self._weights):
            return x, "abstain"
        depth = self._meta["depth"]
        titles, docs = self._retrieve(q, x.astype(np.float32), depth)
        if isinstance(titles, str):
            raise ValueError("Expected a sequence of titles")
        titles = list(titles)
        if len(titles) < 2:
            return x, "short"
        if docs is None:
            docs = self.encode_document(titles)
        docs = np.asarray(docs, float)
        if docs.shape != (len(titles), len(x)):
            raise ValueError("Mismatched title and vector rows")
        b = basis(q, x, titles[:depth], _unit(docs[:depth]))
        return lift(x, b, self._weights), "shared"

    def encode(self, texts):
        single = isinstance(texts, str)
        ts = [texts] if single else list(texts)
        if not ts:
            raise ValueError("Empty query batch")
        x = _encode(self._editor._embed, [_text(t) for t in ts])
        out = np.stack([self._one(q, v)[0] for q, v in zip(ts, x, strict=True)])
        out = np.ascontiguousarray(_unit(out), dtype=np.float32)
        return out[0] if single else out

    def explain(self, query):
        x = _encode(self._editor._embed, [_text(query)])[0]
        y, route = self._one(query, x)
        return dict(
            route=route,
            shift_norm=float(np.linalg.norm(_unit(y[None])[0] - x)),
            weights=self.report()["weights"],
        )

    def export_bert(self, path, *, preserve=(), ridge=0.01):
        """Approximate only the shared shifts in a static FFN. No per-query gating."""
        from searchfix.update_model.weights import export_bert

        if not np.any(self._weights):
            raise ValueError("No shared directions")
        if self._excluded or any(e["include"] for e in self.edits):
            raise ValueError("Static export cannot preserve dynamic anchors")
        rows, keys, _ = self._editor._factors()
        shifts = np.stack(
            [
                self._one(e["source"], x, direct=False)[0] - x
                for e, x in zip(rows, keys, strict=True)
            ]
        )
        return export_bert(
            self._editor, path, preserve=preserve, ridge=ridge, shared_shifts=shifts
        )

    def save_pretrained(self, path, *, bundle=None):
        root = Path(path)
        if root.exists() and any(root.iterdir()):
            raise FileExistsError("Use a new directory")
        self._editor.save_pretrained(root / "editor", bundle=bundle)
        write_json(root / "subspace.json", dict(version=self.version, model=self._meta))

    @classmethod
    def from_pretrained(cls, path, *, retrieve, index_id, **options):
        root = Path(path)
        doc = json.loads((root / "subspace.json").read_text(encoding="utf8"))
        data = doc["model"]
        if data["format"] != "searchfix-subspace-1" or data["index_id"] != index_id:
            raise StaleResult("Wrong subspace format or index")
        editor = EditableEncoder.from_pretrained(root / "editor", **options)
        if _digest([editor.version, data]) != doc["version"]:
            raise ValueError("Corrupt subspace model")
        return cls(
            editor, retrieve, index_id, data["votes"], data["rank"], data["depth"]
        )
