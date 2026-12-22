"""One retrieval followed by a learned readout of frozen joint representations."""

import json
from pathlib import Path

import numpy as np

from searchfix.fix.history import write_json


class PairEncoder:
    """Frozen joint representation. The classifier's score is never used."""

    def __init__(
        self,
        model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        *,
        device="cpu",
        max_length=48,
        local_files_only=False,
        context_encoder=None,
    ):
        from transformers import AutoModel, AutoTokenizer

        if type(max_length) is not int or max_length < 4:
            raise ValueError("Expected max_length >= 4")
        self.max_length = max_length
        self.context_encoder = context_encoder
        self.tokenizer = AutoTokenizer.from_pretrained(
            model, local_files_only=local_files_only
        )
        self.net = (
            AutoModel.from_pretrained(
                model, local_files_only=local_files_only, use_safetensors=True
            )
            .to(device)
            .eval()
        )

    def encode_pairs(self, pairs):
        import torch

        chunks = []
        with torch.inference_mode():
            for start in range(0, len(pairs), 64):
                batch = self.tokenizer(
                    pairs[start : start + 64],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.net.device)
                chunks.append(
                    self.net(**batch).last_hidden_state[:, 0].float().cpu().numpy()
                )
        return np.concatenate(chunks)

    def __call__(self, query, titles):
        return self.encode_pairs([(query, t) for t in titles])

    def save_pretrained(self, path):
        self.net.save_pretrained(path, safe_serialization=True)
        self.tokenizer.save_pretrained(path)


def contrasts(rows, edits):
    """Subtract the background difference between the same two display positions."""
    means = {}
    result = []
    for key, i, j in edits:
        if key not in rows or min(i, j) < 0 or max(i, j) >= len(rows[key]) or i == j:
            raise ValueError("Invalid correction positions")
        if (i, j) not in means:
            pool = [h[i] - h[j] for h in rows.values() if len(h) > max(i, j)]
            means[i, j] = np.mean(pool, axis=0)
        result.append(rows[key][i] - rows[key][j] - means[i, j])
    return np.asarray(result, dtype=float)


def estimate(votes):
    """Rank-one mean direction. Remove self-agreement from squared resultant."""
    total = votes.sum(axis=0)
    power = float(total @ total)
    noise = float(np.square(votes).sum())
    if len(votes) < 2 or power <= noise:
        return np.zeros_like(total), 0.0
    return total / np.sqrt(power), 2 * (1 - noise / power)


def standard(x):
    return (x - x.mean(-1, keepdims=True)) / np.maximum(x.std(-1, keepdims=True), 1e-7)


def neighbors(docs):
    d = docs / np.maximum(np.linalg.norm(docs, axis=-1, keepdims=True), 1e-9)
    w = np.exp(d @ d.swapaxes(-1, -2) - 1)
    return w / w.sum(-1, keepdims=True)


def combine(scores, signal, kernel, strength):
    """Diffuse evidence inside this response. No second retrieval."""
    a = standard(scores)
    x = standard(signal)
    mass = np.exp(np.clip(0.85 * x + 0.4 * a, -30, 30))[..., None]
    first = kernel @ mass
    y = standard((first + 0.6 * (kernel @ first))[..., 0])
    return a + strength * (x + 2 * y)


class OnePassRanker:
    """Compile a snapshot from ordered impressions and (query, winner, loser) edits."""

    def __init__(self, encode_pairs, *, model_id):
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("Specify a model version")
        self.encode_pairs = encode_pairs
        self.model_id = model_id
        self.direction = np.empty(0)
        self.strength = 0.0
        self.count = 0

    def _encode(self, q, titles):
        h = np.asarray(self.encode_pairs(q, titles), dtype=float)
        if (
            h.ndim != 2
            or len(h) != len(titles)
            or not h.shape[1]
            or not np.isfinite(h).all()
        ):
            raise ValueError("Expected one finite vector per title")
        return h

    def fit(self, history, edits):
        lists = {q: list(ts) for q, ts in history.items() if not isinstance(ts, str)}
        if (
            len(lists) != len(history)
            or len(lists) < 2
            or any(len(ts) < 2 for ts in lists.values())
        ):
            raise ValueError(
                "Provide at least two ordered impressions each with two or more titles"
            )
        pairs = []
        used = set()
        for q, a, b in edits:
            ts = lists.get(q, [])
            if a == b or ts.count(a) != 1 or ts.count(b) != 1 or q in used:
                raise ValueError("Provide one unambiguous correction per source query")
            pairs.append((q, ts.index(a), ts.index(b)))
            used.add(q)
        if not pairs:
            return self.compile(np.empty((0, 0)))
        rows = {q: self._encode(q, ts) for q, ts in lists.items()}
        return self.compile(contrasts(rows, pairs))

    def compile(self, votes):
        """Use precomputed, rank-centered contrasts, one per distinct query."""
        v = np.asarray(votes, dtype=float)
        if v.ndim != 2 or (len(v) and not v.shape[1]) or not np.isfinite(v).all():
            raise ValueError("Expected a finite contrast matrix")
        self.direction, self.strength = estimate(v)
        self.count = len(v)
        return self

    def search(self, query, retrieve, *, k=10, depth=64):
        if not 1 <= k <= depth:
            raise ValueError("Require 1 <= k <= depth")
        rows = list(retrieve(query, depth))[:depth]
        if not self.strength or len(rows) < 2:
            return rows[:k]
        h = self._encode(query, [r["title"] for r in rows])
        s = np.array([r["score"] for r in rows], dtype=float)
        d = np.asarray([r["vector"] for r in rows], dtype=float)
        if (
            d.ndim != 2
            or not d.shape[1]
            or s.ndim != 1
            or not np.isfinite(d).all()
            or not np.isfinite(s).all()
        ):
            raise ValueError("Expected finite scores and vectors")
        scores = combine(s, h @ self.direction, neighbors(d), self.strength)
        return [rows[i] for i in np.argsort(-scores, kind="stable")[:k]]

    def save(self, path):
        payload = dict(
            schema="onepass/1",
            model=self.model_id,
            count=self.count,
            strength=self.strength,
            direction=self.direction.tolist(),
        )
        write_json(path, payload)

    @classmethod
    def load(cls, path, encode_pairs, *, model_id):
        data = json.loads(Path(path).read_text(encoding="utf8"))
        obj = cls(encode_pairs, model_id=model_id)
        if data["schema"] != "onepass/1" or data["model"] != model_id:
            raise ValueError("Snapshot or model mismatch")
        v = np.asarray(data["direction"], dtype=float)
        g = float(data["strength"])
        n = data["count"]
        if (
            v.ndim != 1
            or not np.isfinite(v).all()
            or not 0 <= g <= 2
            or type(n) is not int
            or n < 0
            or (g and (n < 2 or not np.isclose(np.linalg.norm(v), 1)))
        ):
            raise ValueError("Invalid readout")
        obj.direction, obj.strength, obj.count = v, g, n
        return obj
