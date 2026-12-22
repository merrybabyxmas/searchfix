"""Review, version and replay edits on an external ranked list."""

from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import asdict, replace
from numbers import Integral

from searchfix.fix import history
from searchfix.fix.editor import Batch
from searchfix.fix.engines import adapt
from searchfix.fix.results import Diff, Report, Snapshot
from searchfix.fix.rules import Conflict, Rule, StaleResult, arrange, validate


def _get(row, key):
    if callable(key):
        return key(row)
    if isinstance(row, Mapping):
        return row[key]
    return getattr(row, key)


def _title(row):
    for k in ("title", "text", "page_content", "name"):
        try:
            return str(_get(row, k))
        except (AttributeError, KeyError):
            continue
    return ""


class Workspace:
    """Single-writer editor. Bind one candidate provider per search context."""

    def __init__(
        self, search_fn, *, key="id", title=None, adapter=None, stages=None, watch=()
    ):
        if not callable(search_fn):
            raise TypeError("Expected a synchronous query function")
        if isinstance(watch, str):
            raise TypeError("Pass a collection of queries")
        self.watch = tuple(dict.fromkeys(watch))
        self._fetch = search_fn
        self._key = key
        self._title = title
        self._adapter = adapter
        self._stages = dict(stages or {})
        if set(self._stages) & {"retrieved", "edited"}:
            raise ValueError("Reserved stage name")
        self._rules = ()
        self._log = []
        self._last = ContextVar("last_result", default=None)
        self._owner = object()

    @property
    def head(self):
        return self._log[-1].id if self._log else None

    @property
    def committed(self):
        return self._log[-1].rules if self._log else ()

    @property
    def dirty(self):
        return self.committed != self._rules

    def _resolve(self, rev):
        if rev is None:
            return self._rules
        if rev == "HEAD":
            return self.committed
        if rev == "raw":
            return ()
        return self._log[self._index(rev)].rules

    def _index(self, rev):
        for i, r in enumerate(self._log):
            if r.id == rev:
                return i
        raise KeyError(rev)

    def _source(self, q):
        ids, rows, _ = self._response(q)
        return ids, rows

    def _response(self, q):
        raw = self._fetch(q)
        if isinstance(self._adapter, str):
            raw = adapt(self._adapter, raw)
        elif self._adapter is not None:
            raw = self._adapter(raw)
        if isinstance(raw, Batch):
            ids, rows = raw.ids, raw.items
        else:
            rows = tuple(raw)
            ids = tuple(
                str(d if isinstance(d, (str, Integral)) else _get(d, self._key))
                for d in rows
            )
            if len(set(ids)) != len(ids) or any(x in ("", "None") for x in ids):
                raise ValueError("Expected unique stable IDs")
        return ids, dict(zip(ids, rows)), raw.scores if isinstance(raw, Batch) else None

    def _labels(self, rows):
        return {
            d: str(_get(v, self._title)) if self._title is not None else _title(v)
            for d, v in rows.items()
        }

    def _order(self, q, ids, rules):
        return arrange(ids, (r for r in rules if r.query == q))

    def __call__(self, query, *, revision=None):
        raw, rows = self._source(query)
        ids = self._order(query, raw, self._resolve(revision))
        titles = self._labels(rows)
        snap = Snapshot(
            query,
            ids,
            tuple(rows[d] for d in ids),
            tuple(titles[d] for d in ids),
            raw,
            self._owner,
        )
        if revision is None:
            self._last.set(snap)
        return snap

    def _stage(self, rule):
        draft = list(self._rules)
        for i, old in enumerate(draft):
            if old.key == rule.key:
                if rule.enabled:
                    draft[i] = rule
                break
        else:
            draft.append(rule)
        validate(draft)
        self._rules = tuple(draft)

    def prefer(self, query, *, positive, negative):
        """Stage a correction using stable IDs, including numeric IDs."""
        return self.fix(query, prefer=str(positive), over=str(negative))

    def preview(
        self, queries=None, *, judge=None, threshold=0.0, strategy="pair", budget=None
    ):
        """Compare HEAD to draft and evaluate possible transfers on watched queries."""
        from searchfix.generalize.evaluation import Preview

        return Preview(
            self,
            self.watch if queries is None else queries,
            judge,
            threshold,
            strategy=strategy,
            budget=budget,
        )

    def auto_apply(self, queries=None, **options):
        report = self.preview(queries, **options)
        report.apply()
        return report

    def exclude(self, query):
        """Exclude a query from current source pairs and withdraw their transfers."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Expected a query")
        pairs = {
            (r.prefer, r.over)
            for r in self.rules
            if r.enabled and r.origin == "manual" and r.query != query
        }
        if not pairs:
            raise ValueError("No source corrections")
        draft = []
        for r in self.rules:
            if r.origin == "transfer" and r.query == query and r.enabled:
                continue
            if (r.prefer, r.over) in pairs:
                if (
                    r.origin == "manual"
                    and r.enabled
                    and r.query != query
                    and query not in r.exclusions
                ):
                    r = replace(r, exclusions=(*r.exclusions, query))
            draft.append(r)
        self._rules = tuple(draft)
        self._last.set(None)

    def rollback(self, revision=None):
        """Append a restoration. Pending drafts require explicit discard."""
        if self.dirty:
            raise Conflict("Commit or discard pending changes first")
        if revision is None:
            if not self.head:
                raise ValueError("No revisions")
            revision = self._log[-1].parent or "raw"
        return self.checkout(revision)

    def personalize(self, query, profile, *, k=10, explain=False, revision=None):
        """Run one scored retrieval. Explicit checks take priority over personalization."""
        rules = self._resolve(revision)
        raw, rows, scores = self._response(query)
        if scores is None:
            try:
                scores = [_get(rows[d], "score") for d in raw]
            except (KeyError, AttributeError) as exc:
                raise ValueError(
                    "Personalization requires scores. Return id/title/score records or use an adapter."
                ) from exc
        candidates = [dict(id=d, score=s) for d, s in zip(raw, scores, strict=True)]
        hits, trace = profile.rerank(query, candidates, k=k, explain=True)
        local = [r for r in rules if r.query == query]
        order = self._order(query, raw, local)
        if any(r.check(order) != "pass" for r in local):
            raise Conflict("Explicit checks failed")
        if local:
            ids = order[:k]
            trace.update(
                abstained=True, override="explicit checks", reserved=0, decision=None
            )
            for info in trace["edits"].values():
                info.update(applied=False, reason="explicit checks")
        else:
            ids = tuple(hit["id"] for hit in hits)
        out = [rows[d] for d in ids]
        return (out, trace) if explain else out

    def compile(self, **options):
        """Freeze the current rules into a separately versioned serving model."""
        from searchfix.generalize.model import SearchModel

        return SearchModel.build(self, **options)

    def generalize(self, queries, **options):
        """Propose cross-query corrections without changing the workspace."""
        from searchfix.generalize.transfer import propose

        return propose(self, queries, **options)

    def fix(self, query, *, prefer, over):
        """Stage a pair and its regression check. Integer ranks require a current snapshot."""
        snap = query if isinstance(query, Snapshot) else self._last.get()
        q = query.query if isinstance(query, Snapshot) else query
        raw, rows = self._source(q)
        before = self._order(q, raw, self._rules)

        def identity(ref):
            if isinstance(ref, Integral):
                if (
                    snap is None
                    or snap.owner is not self._owner
                    or snap.query != q
                    or snap.ids != before
                    or snap.raw != raw
                ):
                    raise StaleResult(
                        "Refresh this query and check the displayed ranks"
                    )
                if isinstance(ref, bool) or not 1 <= ref <= len(before):
                    raise IndexError("Ranks start at 1")
                return before[ref - 1]
            if not isinstance(ref, str) or ref not in rows:
                raise KeyError(ref)
            return ref

        titles = self._labels(rows)
        self._stage(Rule(q, identity(prefer), identity(over)))
        self._last.set(None)
        return Diff(q, before, self._order(q, raw, self._rules), titles)

    def move(self, snapshot, *, rank, to):
        """Move a displayed row to a 1-based slot, preserving the other rows."""
        if not isinstance(snapshot, Snapshot) or snapshot.owner is not self._owner:
            raise StaleResult("Refresh this ranking before moving a row")
        q = snapshot.query
        raw = self._source(q)[0]
        if raw != snapshot.raw or self._order(q, raw, self.rules) != snapshot.ids:
            raise StaleResult("The results changed. Search again.")
        if any(type(v) is not int or not 1 <= v <= len(raw) for v in (rank, to)):
            raise IndexError("Use a displayed rank")
        if rank == to:
            return
        target = list(snapshot.ids)
        moved = target.pop(rank - 1)
        target.insert(to - 1, moved)
        pos = {d: i for i, d in enumerate(target)}
        draft = [
            r
            for r in self.rules
            if not (
                r.enabled
                and r.query == q
                and r.prefer in pos
                and r.over in pos
                and pos[r.prefer] > pos[r.over]
            )
        ]
        # A single upward jump is usually one preference. Only add more
        # constraints if earlier moves prevent the requested stable order.
        planned = self._order(q, raw, draft)
        if planned != tuple(target):
            if rank < to:
                pairs = [(d, moved) for d in target[rank - 1 : to - 1]]
            else:
                pairs = [(moved, target[to])]
            for a, b in pairs:
                if planned.index(a) > planned.index(b):
                    draft.append(Rule(q, a, b))
            if self._order(q, raw, draft) != tuple(target):
                edges = {r.key for r in draft if r.enabled}
                for a, b in zip(target, target[1:]):
                    rule = Rule(q, a, b)
                    if rule.key not in edges:
                        draft.append(rule)
        # Keep explicit checks. A conflicting move fails atomically.
        validate(draft)
        if len({r.key for r in draft}) != len(draft) or self._order(
            q, raw, draft
        ) != tuple(target):
            raise Conflict("This move conflicts with an existing check")
        self._rules = tuple(draft)
        self._last.set(None)

    def expect(self, query, *, prefer=None, over=None, contains=None, top_k=10):
        if contains is not None and prefer is None and over is None:
            rule = Rule(query, str(contains), top_k=top_k, enabled=False)
        elif prefer is not None and over is not None and contains is None:
            rule = Rule(query, str(prefer), str(over), enabled=False)
        else:
            raise ValueError("Provide prefer and over, or contains")
        self._stage(rule)
        return rule

    def remove(self, rule):
        """Explicitly drop a check, including any linked correction."""
        if rule not in self._rules:
            raise KeyError(rule)
        self._rules = tuple(r for r in self._rules if r != rule)

    @property
    def rules(self):
        return self._rules

    def diff(self, query=None, *, before="HEAD", after=None):
        left, right = self._resolve(before), self._resolve(after)

        def one(q):
            ids, rows = self._source(q)
            return Diff(
                q,
                self._order(q, ids, left),
                self._order(q, ids, right),
                self._labels(rows),
            )

        if query is not None:
            return one(query)
        return tuple(one(q) for q in sorted({r.query for r in left + right}))

    def test(self, *, revision=None):
        rules = self._resolve(revision)
        rows = []
        for q in sorted({r.query for r in rules}):
            ids = self._order(q, self._source(q)[0], rules)
            rows.extend(
                {**asdict(r), "status": r.check(ids)} for r in rules if r.query == q
            )
        return Report(tuple(rows))

    def conflicts(self):
        return tuple(row for row in self.test().rows if row["status"] == "fail")

    def commit(self, message):
        if not self.dirty:
            raise ValueError("Nothing staged")
        report = self.test()
        if not report.ok:
            raise Conflict(str(report))
        rev = history.Revision.create(self.head, message, self._rules)
        self._log.append(rev)
        return rev.id

    def log(self):
        return tuple(reversed(self._log))

    def discard(self):
        self._rules = self.committed
        self._last.set(None)

    def _restore(self, rules, message):
        if self.dirty:
            raise Conflict("Commit or discard pending changes first")
        validate(rules)
        self._rules = tuple(rules)
        try:
            return self.commit(message)
        except Exception:
            self.discard()
            raise

    def checkout(self, rev):
        return self._restore(self._resolve(rev), f"Restore {rev}")

    def undo(self):
        if self.dirty:
            self.discard()
            return self.head
        if not self._log:
            raise ValueError("No revisions")
        return self.revert(self.head)

    def revert(self, rev):
        i = self._index(rev)
        previous = self._log[i - 1].rules if i else ()

        def index(rs):
            return {r.key: r for r in rs}

        before, after, current = map(
            index, (previous, self._log[i].rules, self.committed)
        )
        for k in before.keys() | after.keys():
            if before.get(k) == after.get(k):
                continue
            if current.get(k) != after.get(k):
                raise Conflict("A subsequent revision changed this rule")
            if k in before:
                current[k] = before[k]
            else:
                current.pop(k)
        return self._restore(tuple(current.values()), f"Revert {rev}")

    def blame(self, query, doc_id):
        raw = self._source(query)[0]
        d = str(doc_id)
        if d not in raw:
            raise KeyError(d)
        trace = [("raw", raw.index(d) + 1)]
        for rev in self._log:
            pos = self._order(query, raw, rev.rules).index(d) + 1
            if pos != trace[-1][1]:
                trace.append((rev.id, pos))
        if self.dirty:
            trace.append(("draft", self._order(query, raw, self._rules).index(d) + 1))
        return trace

    def diagnose(self, query, expected=None):
        raw, _ = self._source(query)
        out = self._order(query, raw, self._rules)
        target = str(expected) if expected is not None else None
        stages = {name: tuple(map(str, fn(query))) for name, fn in self._stages.items()}
        stages.update(retrieved=raw, edited=out)
        ranks = {
            k: (v.index(target) + 1 if target in v else None) for k, v in stages.items()
        }
        transitions = []
        if target is not None:
            for (a, i), (b, j) in zip(list(ranks.items()), list(ranks.items())[1:]):
                if i is not None and (j is None or j > i):
                    transitions.append(
                        {"from": a, "to": b, "drop": None if j is None else j - i}
                    )
        if target is None:
            reason = "overview"
        elif target not in raw:
            reason = "missing_from_candidates"
        elif ranks["edited"] != ranks["retrieved"]:
            reason = "changed_by_rules"
        else:
            reason = "rank_drop" if transitions else "present"
        return dict(
            query=query,
            expected=target,
            reason=reason,
            ranks=ranks,
            drops=transitions,
            count=len(raw),
            changed=sum(a != b for a, b in zip(raw, out)),
            violations=[
                asdict(r)
                for r in self._rules
                if r.query == query and r.check(out) != "pass"
            ],
        )

    def _audit(self, apply):
        draft = list(self._rules)
        rows = []
        for q in sorted({r.query for r in draft}):
            raw = self._source(q)[0]
            for i, r in enumerate(draft):
                if r.query != q or not r.enabled:
                    continue
                reduced = draft.copy()
                reduced[i] = replace(r, enabled=False)
                ids = self._order(q, raw, reduced)
                if r.check(raw) == "missing":
                    state = "missing"
                elif all(t.check(ids) == "pass" for t in reduced if t.query == q):
                    state = "resolved" if r.check(raw) == "pass" else "redundant"
                    if apply:
                        draft = reduced
                else:
                    state = "needed"
                rows.append({**asdict(r), "status": state})
        if apply:
            self._rules = tuple(draft)
        return tuple(rows)

    def audit(self):
        return self._audit(False)

    def prune(self):
        """Stage safe removals sequentially, retaining every expectation."""
        return self._audit(True)

    def save(self, path):
        history.write(path, self._log, self._rules)

    @classmethod
    def load(cls, path, search_fn, **kwargs):
        obj = cls(search_fn, **kwargs)
        obj._log, obj._rules = history.read(path)
        return obj
