"""Compile BM25Okapi into an editable inverted index of term impacts."""

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from searchfix.fix.history import write_json
from searchfix.fix.rules import Conflict

FORMAT = "searchfix/bm25-1"


def words(text):
    return re.findall(r"\w+", text.lower())


TOKENIZERS = {"split": str.split, "words": words}


def tokenizer(value):
    if callable(value):
        return value
    if value not in TOKENIZERS:
        raise ValueError("Choose 'split', 'words' or a callable tokenizer")
    return TOKENIZERS[value]


def _impact(index, i, term, position, k1, b, early):
    tf = index.doc_freqs[i][term]
    norm = 1 - b + b * index.doc_len[i] / index.avgdl
    base = index.idf[term] * (tf * (k1 + 1) / (tf + k1 * norm))
    # rank_bm25 retains unique terms in order of first appearance.
    return base * (1 + early / (1 + position / 4))


def _calibrate(index, pairs):
    """Only change saturation and prefix emphasis when pair votes justify it.

    Error-only feedback overrepresents verbose titles penalized by the original
    ranker. Keep length normalization fixed instead of optimizing it on errors.
    """
    default = (index.k1, index.b, 0.0)
    best, best_score = default, -math.inf
    for k1 in dict.fromkeys((index.k1, min(0.25, index.k1))):
        for early in (0.0, 0.5):
            params = k1, index.b, early

            def score(terms, i):
                return sum(
                    terms[t] * _impact(index, i, t, j, *params)
                    for j, t in enumerate(index.doc_freqs[i])
                    if t in terms
                )

            gaps = [score(terms, pos) - score(terms, neg) for terms, pos, neg in pairs]
            # One additional win per changed parameter, half credit for ties.
            wins = np.sign(np.round(gaps, 10)).sum() / 2
            wins -= sum(x != y for x, y in zip(params, default))
            if wins > best_score:
                best, best_score = params, wins
    return best


class BM25Index:
    """Precomputed BM25 impacts. A query sums postings before candidate selection."""

    def __init__(self, size, params, postings):
        self.corpus_size = size
        self.k1, self.b, self.early = params
        self.postings = postings

    def get_scores(self, query):
        scores = np.zeros(self.corpus_size)
        for term in query:
            if term in self.postings:
                ids, weights = self.postings[term]
                scores[ids] += weights
        return scores

    def get_batch_scores(self, query, doc_ids):
        ids = np.asarray(doc_ids, dtype=np.intp)
        if (ids < 0).any() or (ids >= self.corpus_size).any():
            raise IndexError("Document outside BM25 index")
        scores = np.zeros(len(ids))
        for term in query:
            if term in self.postings:
                rows, weights = self.postings[term]
                loc = np.searchsorted(rows, ids)
                valid = loc < len(rows)
                valid[valid] = rows[loc[valid]] == ids[valid]
                scores[valid] += weights[loc[valid]]
        return scores.tolist()


def _pairs(provider, rules):
    lookup = {}
    for i, doc in enumerate(provider.documents):
        if not isinstance(doc, (Mapping, str)):
            raise ValueError("Supply text or mapping records for model export")
        key = str(doc.get("id", i) if isinstance(doc, Mapping) else i)
        if key in lookup or key in ("", "None"):
            raise ValueError("Expected unique, nonempty document IDs")
        lookup[key] = i
    pairs = []
    for rule in rules:
        if not rule.enabled:
            continue
        terms = Counter(provider.tokenize(rule.query))
        if not terms or not all(isinstance(t, str) and t for t in terms):
            raise ValueError("BM25 edits require nonempty query tokens")
        pairs.append((terms, lookup[rule.prefer], lookup[rule.over]))
    return pairs


def _project(pairs, values):
    """Project sparse term-document weights onto pairwise score constraints."""
    constraints = []
    for terms, pos, neg in pairs:
        norm = 2 * sum(count**2 for count in terms.values())

        def score(i):
            return sum(n * values[t].get(i, 0) for t, n in terms.items())

        margin = 0.01 * max(1, abs(score(pos)), abs(score(neg)))
        constraints.append((terms, pos, neg, norm, margin))
    for _ in range(256):
        changed = False
        for terms, pos, neg, norm, margin in constraints:
            gap = sum(
                n * (values[t].get(pos, 0) - values[t].get(neg, 0))
                for t, n in terms.items()
            )
            if gap >= margin - 1e-9:
                continue
            changed = True
            for t, n in terms.items():
                shift = (margin - gap) * n / norm
                values[t][pos] = values[t].get(pos, 0) + shift
                values[t][neg] = values[t].get(neg, 0) - shift
        if not changed:
            return
    raise Conflict(
        "BM25 constraints did not converge. Check conflicting tokenized queries."
    )


def compile_index(provider, rules, generalize):
    base = provider.index
    pairs = _pairs(provider, rules)
    if isinstance(base, BM25Index):
        # A snapshot retains learned impacts, not raw term frequencies.
        # Keep its calibration and learn the shared title signal separately.
        params = base.k1, base.b, base.early
        values = defaultdict(
            dict,
            {
                t: dict(zip(i.tolist(), w.tolist()))
                for t, (i, w) in base.postings.items()
            },
        )
    else:
        from rank_bm25 import BM25Okapi

        if type(base) is not BM25Okapi:
            raise TypeError("Model updates require rank_bm25.BM25Okapi")
        if base.corpus_size != len(provider.documents):
            raise ValueError("Documents must follow BM25 index order")
        params = (
            _calibrate(base, pairs) if generalize and pairs else (base.k1, base.b, 0.0)
        )
        values = defaultdict(dict)
        for i, doc in enumerate(base.doc_freqs):
            for j, t in enumerate(doc):
                if not isinstance(t, str) or not t:
                    raise ValueError("BM25 vocabulary must contain nonempty strings")
                values[t][i] = _impact(base, i, t, j, *params)
    _project(pairs, values)
    postings = {}
    for t, row in values.items():
        ids = np.array(sorted(row), dtype=np.intp)
        weights = np.array([row[i] for i in ids], dtype=float)
        if not np.isfinite(weights).all():
            raise ValueError("Non-finite BM25 impact")
        postings[t] = ids, weights
    return BM25Index(len(provider.documents), params, postings)


def save(provider, directory):
    index = provider.index
    name = next((k for k, v in TOKENIZERS.items() if v is provider.tokenize), None)
    if name is None:
        raise ValueError("Portable export requires tokenize='words' or str.split")
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    write_json(
        path / "bm25.json",
        dict(
            format=FORMAT,
            tokenize=name,
            depth=provider.depth,
            documents=provider.documents,
            params=[index.k1, index.b, index.early],
            postings={
                t: [i.tolist(), w.tolist()] for t, (i, w) in index.postings.items()
            },
        ),
    )


def load(directory):
    data = json.loads((Path(directory) / "bm25.json").read_text(encoding="utf8"))
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError("Unknown BM25 snapshot format")
    if not {"documents", "params", "postings", "depth", "tokenize"} <= data.keys():
        raise ValueError("Incomplete BM25 snapshot")
    docs = data["documents"]
    params = data["params"]
    if (
        not isinstance(docs, list)
        or not docs
        or not isinstance(params, list)
        or len(params) != 3
        or not all(type(x) in (int, float) for x in params)
        or not isinstance(data["postings"], dict)
        or not data["postings"]
        or not np.isfinite(params).all()
    ):
        raise ValueError("Invalid BM25 metadata")
    keys = [
        str(d.get("id", i)) if isinstance(d, dict) else str(i)
        for i, d in enumerate(docs)
    ]
    if (
        len(set(keys)) != len(keys)
        or any(k in ("", "None") for k in keys)
        or any(not isinstance(d, (dict, str)) for d in docs)
    ):
        raise ValueError("Invalid BM25 documents")
    postings = {}
    for term, (rows, weights) in data["postings"].items():
        ids = np.asarray(rows)
        w = np.asarray(weights, dtype=float)
        if (
            not term
            or ids.ndim != 1
            or not len(ids)
            or ids.dtype.kind != "i"
            or ids.shape != w.shape
            or ids[0] < 0
            or ids[-1] >= len(docs)
            or np.any(ids[1:] <= ids[:-1])
            or not np.isfinite(w).all()
        ):
            raise ValueError("Invalid BM25 posting")
        postings[term] = ids, w
    return (
        BM25Index(len(docs), params, postings),
        docs,
        tokenizer(data["tokenize"]),
        data["depth"],
    )
