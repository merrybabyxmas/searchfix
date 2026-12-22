"""Finite, reviewable transfers between queries with explicit feedback."""

import math
import re
from dataclasses import dataclass

from searchfix.fix.results import Diff, table
from searchfix.fix.rules import Conflict, Rule, StaleResult, validate


def tokens(text):
    return set(re.findall(r"\w+", text.casefold()))


@dataclass(frozen=True)
class Impact:
    diff: Diff
    decision: str
    gain: float = 0.0
    risk: float = 0.0
    proposal: Rule | None = None
    source: str | None = None

    @property
    def query(self):
        return self.diff.query

    @property
    def utility(self):
        return self.gain - self.risk


class Preview:
    def __init__(
        self,
        ws,
        queries,
        judge,
        threshold,
        *,
        strategy="pair",
        targets_only=False,
        budget=None,
    ):
        if strategy not in ("pair", "evidence", "contrast", "validated"):
            raise ValueError("Unknown strategy")
        if budget is not None and (type(budget) is not int or budget < 1):
            raise ValueError("Positive feedback budget required")
        self._budget = budget
        self._sources = tuple(r for r in ws.rules if r.enabled and r.origin == "manual")
        if budget and len(self._sources) > budget:
            import numpy as np
            from sklearn.feature_extraction.text import TfidfVectorizer

            self._encoder = TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 4), dtype=np.float32
            )
            self._matrix = self._encoder.fit_transform(
                [r.query for r in self._sources]
            ).T.tocsr()
        self._strategy = strategy
        if isinstance(queries, str) or not math.isfinite(threshold) or threshold < 0:
            raise ValueError("Expected queries and a nonnegative threshold")
        self._ws = ws
        self._state = ws.head, ws.rules
        self._judge = judge
        self._threshold = threshold
        names = dict.fromkeys(
            [r.query for r in ws.committed + ws.rules] + list(queries)
        )
        if targets_only:
            names = dict.fromkeys(queries)
        self._snapshots = {}
        self.rows = tuple(self._evaluate(q) for q in names)

    def _neighbors(self, q):
        if not self._budget or len(self._sources) <= self._budget:
            return self._sources
        sim = (self._encoder.transform([q]) @ self._matrix).toarray().ravel()
        return tuple(
            self._sources[i] for i in (-sim).argsort(kind="stable")[: self._budget]
        )

    def _labels(self, query):
        if query not in self._snapshots:
            raw, rows = self._ws._source(query)
            self._snapshots[query] = raw, self._ws._labels(rows)
        return self._snapshots[query][1]

    def _score(self, query, doc, labels):
        value = float(self._judge(query, doc, labels[doc]))
        if not 0 <= value <= 1:
            raise ValueError("Judge must return a relevance in [0,1]")
        return value

    def _coverage(self, query, labels, terms):
        if self._judge is not None:
            return lambda doc: self._score(query, doc, labels)
        return lambda doc: len(terms & tokens(labels[doc])) / max(1, len(terms))

    def _evaluate(self, q):
        ws = self._ws
        raw, rows = ws._source(q)
        labels = ws._labels(rows)
        self._snapshots[q] = (raw, labels.copy())
        before = ws._order(q, raw, ws.committed)
        after = ws._order(q, raw, ws.rules)
        actual = Diff(q, before, after, labels)
        local = [r for r in ws.rules if r.query == q]
        if any(r.check(after) != "pass" for r in local):
            return Impact(actual, "failed check")
        if local or before != after:
            return Impact(actual, "draft" if actual.moves else "protected")
        if self._strategy == "validated":
            return self._validated(actual)
        if self._strategy == "contrast":
            return self._contrast(actual)
        if self._strategy == "evidence":
            return self._vote(actual)
        candidates = {}
        excluded = False
        for r in self._neighbors(q):
            if (
                not r.enabled
                or r.origin != "manual"
                or r.prefer not in after
                or r.over not in after
                or after.index(r.prefer) < after.index(r.over)
            ):
                continue
            if q in r.exclusions:
                excluded = True
                continue
            common = tokens(q) & tokens(r.query)
            if not common and self._judge is None:
                continue
            pair = r.prefer, r.over
            if pair not in candidates or len(common) > len(candidates[pair][1]):
                candidates[pair] = r, common
        if len(candidates) != 1:
            return Impact(
                actual,
                "ambiguous"
                if candidates
                else ("excluded" if excluded else "unchanged"),
            )
        r, common = next(iter(candidates.values()))
        rule = Rule(q, r.prefer, r.over, origin="transfer")
        proposed = ws._order(q, raw, (*ws.rules, rule))
        diff = Diff(q, before, proposed, labels)
        lo, hi = after.index(r.over), after.index(r.prefer)
        crossed = after[lo:hi]
        relevance = self._coverage(q, labels, tokens(q) - common)
        gain = relevance(r.prefer) - max(map(relevance, crossed))
        risk = min(1.0, 0.05 * (hi - lo) + (0.15 if lo == 0 else 0))
        status = "apply" if gain - risk > self._threshold else "hold"
        return Impact(diff, status, gain, risk, rule, r.query)

    def _validated(self, actual):
        """Promote a judge winner only if the judge supports prior corrections."""
        if self._judge is None:
            raise ValueError("validated requires a relevance judge")
        ids = actual.after
        q = actual.query
        if len(ids) < 2:
            return Impact(actual, "unchanged")

        signs = []
        for r in self._neighbors(q):
            if not r.enabled or r.origin != "manual" or q in r.exclusions:
                continue
            labels = self._labels(r.query)
            if r.prefer in labels and r.over in labels:
                signs.append(
                    (
                        self._score(r.query, r.prefer, labels)
                        > self._score(r.query, r.over, labels),
                        r.query,
                    )
                )
        n = len(signs)
        if not n:
            return Impact(actual, "unchanged")
        # One-sided Wilson lower bound with z=1. The sample is conditional
        # on reviewed errors, so it is not a population accuracy estimate.
        p = sum(x for x, _ in signs) / n
        lower = (p + 0.5 / n - math.sqrt(p * (1 - p) / n + 0.25 / n**2)) / (1 + 1 / n)
        scores = [self._score(q, d, actual.titles) for d in ids[:10]]
        j = max(range(len(scores)), key=scores.__getitem__)
        if not j:
            return Impact(actual, "unchanged")
        risk = 0.002 * j
        gain = (scores[j] - scores[0]) * (2 * lower - 1)
        rule = Rule(q, ids[j], ids[0], origin="transfer")
        diff = Diff(q, ids, self._ws._order(q, ids, (rule,)), actual.titles)
        return Impact(
            diff,
            "apply" if gain - risk > self._threshold else "hold",
            gain,
            risk,
            rule,
            max(signs)[1],
        )

    def _contrast(self, actual):
        from collections import Counter

        q = actual.query
        ids = actual.after
        ctx = tokens(q)
        if not ctx or len(ids) < 2:
            return Impact(actual, "unchanged")
        weights = Counter()
        support = []
        for r in self._neighbors(q):
            if not r.enabled or r.origin != "manual" or q in r.exclusions:
                continue
            src = tokens(r.query)
            common = src & ctx
            if not common:
                continue
            labels = self._labels(r.query)
            if r.prefer not in labels or r.over not in labels:
                continue
            a, b = tokens(labels[r.prefer]), tokens(labels[r.over])
            sim = len(common) / len(src | ctx)
            support.append((sim, r.query))
            for t in a ^ b:
                if t in ctx:
                    weights[t] += sim * (1.0 if t in a else -0.25)
                elif t not in src:
                    weights[t] += sim * (0.08 if t in a else -0.08)
        if not support or not weights:
            return Impact(actual, "unchanged")

        def feature(d):
            terms = tokens(actual.titles[d])
            score = sum(weights[t] for t in sorted(terms))
            return score / max(1.0, (len(terms) / 10) ** 0.5)

        coverage = self._coverage(q, actual.titles, ctx)
        top = ids[0]
        prior = feature(top)
        base = coverage(top)

        def cost(d, i):
            return 0.035 + 0.015 * i + max(0.0, base - coverage(d))

        best = max(range(1, len(ids)), key=lambda i: feature(ids[i]) - cost(ids[i], i))
        target = ids[best]
        gain = feature(target) - prior
        risk = cost(target, best)
        rule = Rule(q, target, top, origin="transfer")
        diff = Diff(q, ids, self._ws._order(q, ids, (rule,)), actual.titles)
        return Impact(
            diff,
            "apply" if gain - risk > self._threshold else "hold",
            gain,
            risk,
            rule,
            max(support)[1],
        )

    def _vote(self, actual):
        # Allow the preferred item to recur without the original rejected item.
        q = actual.query
        ids = actual.after
        context = tokens(q)
        votes = {}
        sources = {}
        for r in self._neighbors(q):
            if not r.enabled or r.origin != "manual" or q in r.exclusions:
                continue
            source = tokens(r.query)
            sim = len(context & source) / max(1, len(context | source))
            if not sim:
                continue
            for doc, sign in [(r.prefer, 1), (r.over, -1)]:
                if doc in ids:
                    votes[doc] = votes.get(doc, 0.0) + sign * sim
                    if sign > 0:
                        sources.setdefault(doc, r.query)
        if not sources or not ids:
            return Impact(actual, "unchanged")
        best = max(sources, key=lambda d: (votes[d], -ids.index(d)))
        if best == ids[0] or votes[best] <= 0:
            return Impact(actual, "unchanged")

        coverage = self._coverage(q, actual.titles, context)
        rank = ids.index(best)
        risk = (
            0.08
            + 0.015 * rank
            + max(0.0, max(map(coverage, ids[:rank])) - coverage(best))
        )
        gain = votes[best] - max(0.0, max(votes.get(d, 0.0) for d in ids[:rank]))
        rule = Rule(q, best, ids[0], origin="transfer")
        diff = Diff(q, ids, self._ws._order(q, ids, (rule,)), actual.titles)
        return Impact(
            diff,
            "apply" if gain - risk > self._threshold else "hold",
            gain,
            risk,
            rule,
            sources[best],
        )

    def apply(self, queries=None):
        """Only positive-utility transfers, atomically, after checking the snapshot."""
        ws = self._ws
        if self._state != (ws.head, ws.rules):
            raise StaleResult("Workspace changed")
        if any(row.decision == "failed check" for row in self.rows):
            raise Conflict("Resolve failed checks before applying proposals")
        allowed = {r.query: r for r in self.rows if r.decision == "apply"}
        selected = list(
            allowed
            if queries is None
            else dict.fromkeys([queries] if isinstance(queries, str) else queries)
        )
        if any(q not in allowed for q in selected):
            raise ValueError("Only approved proposals may be staged")
        draft = list(ws.rules)
        sources = dict.fromkeys(allowed[q].source for q in selected)
        if self._strategy != "pair" and selected:
            sources = dict.fromkeys(
                r.query for r in ws.rules if r.enabled and r.origin == "manual"
            )
        for q in [*sources, *selected]:
            raw, rows = ws._source(q)
            if q not in self._snapshots and any(
                r.check(raw) == "missing"
                for r in ws.rules
                if r.query == q and r.enabled
            ):
                raise StaleResult("Missing source")
            if q in self._snapshots and (raw, ws._labels(rows)) != self._snapshots[q]:
                raise StaleResult("Search results changed")
        draft.extend(allowed[q].proposal for q in selected)
        validate(draft)
        ws._rules = tuple(draft)
        ws._last.set(None)
        return len(selected)

    def _lines(self):
        for row in self.rows:
            d = row.diff
            yield (
                row.query,
                row.decision,
                d.before[0] if d.before else "-",
                d.after[0] if d.after else "-",
                len(d.moves),
                f"{row.utility:+.2f}",
            )

    def __str__(self):
        return "\n".join(" | ".join(map(str, row)) for row in self._lines())

    def _repr_html_(self):
        return table(
            "Preview (hold = hypothetical)",
            ("Query", "Decision", "Before", "Proposed", "Moves", "Utility"),
            self._lines(),
        )
