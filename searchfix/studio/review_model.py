"""Evaluate an immutable top-ten preview and rank human review opportunities."""

import csv
from collections import defaultdict
from io import StringIO
from math import log1p, log2
from statistics import mean

from searchfix.fix.rules import Rule, validate


def import_log(text, documents):
    if not isinstance(text, str):
        raise ValueError("Select a UTF-8 CSV")
    rows = csv.DictReader(StringIO(text.lstrip("\ufeff")))
    fields = {"query", "product_id", "rank", "clicked", "purchased"}
    if not fields.issubset(rows.fieldnames or []):
        raise ValueError(
            "Required columns: query, product_id, rank, clicked, purchased"
        )
    valid = {d["id"] for d in documents}
    result = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))
    for i, row in enumerate(rows, 2):
        try:
            q = row["query"].strip().lower()
            key = row["product_id"].strip()
            rank, click, buy = (int(row[k]) for k in ("rank", "clicked", "purchased"))
            if (
                not q
                or key not in valid
                or rank < 1
                or click not in (0, 1)
                or buy not in (0, 1)
            ):
                raise ValueError
        except (ValueError, TypeError, AttributeError):
            raise ValueError(
                f"Invalid query, product ID, rank or event at CSV row {i}"
            ) from None
        stats = result[q][key]
        for j, value in enumerate((1, click, buy, (rank > 1) * (click + 3 * buy))):
            stats[j] += value
    if not result:
        raise ValueError("Empty log")
    return dict(result)


def priorities(log, app, catalog):
    protected = {r.query for r in app.rules if r.enabled}
    out = []
    for q, items in log.items():
        if q in protected:
            continue
        impressions, clicks, orders, buried = map(sum, zip(*items.values()))
        # Review exposure and uncertainty, never convert clicks to training labels.
        score = log1p(impressions) * (
            1 + buried / (impressions + 2) + int(not clicks and not orders)
        )
        out.append(
            dict(query=q, views=impressions, clicks=clicks, orders=orders, score=score)
        )
    # Limit extra calls to a connected retriever.
    shortlist = sorted(out, key=lambda r: -r["score"])[:30]
    for row in shortlist:
        q = row["query"]
        ids = catalog.lookup(q)[:2]
        uncertainty = 0
        if len(ids) == 2:
            a, b = catalog.scores(q, ids)
            uncertainty = 1 - min(1, abs(a - b) / (abs(a) + abs(b) + 1e-9))
        row["uncertainty"] = round(uncertainty, 3)
        row["score"] *= 1 + uncertainty
    return sorted(shortlist, key=lambda r: -r["score"])


def decide(app, row, accept):
    """Only explicit human votes become feedback. Keep a rejected order intact."""
    q = row["query"]
    ids = row["ids"]
    if list(app(q).ids[:10]) != ids:
        raise ValueError("Ranking changed. Refresh the preview.")
    target = [ids[i] for i in row["perm"]]
    if target == ids:
        raise ValueError("There is no change to review")
    if any(r.query == q for r in app.rules):
        raise ValueError("Query already edited")
    if accept:
        from searchfix import SearchFix

        editor = SearchFix.from_pretrained(app._fetch)
        for i, k in enumerate(target):
            snap = editor(q)
            if snap.ids[i] != k:
                editor.move(snap, rank=snap.ids.index(k) + 1, to=i + 1)
        extra = editor.rules
    else:
        i = next(i for i, k in enumerate(target) if ids[i] != k)
        extra = (Rule(q, ids[i], target[i]),)
    draft = app.rules + extra
    validate(draft)
    app._rules = draft
    app._last.set(None)


def metrics(ids, labels):
    def dcg(grades):
        return sum(g / log2(i + 2) for i, g in enumerate(grades[:10]))

    gains = {"e": 3, "s": 1, "i": 0, "c": 0}
    ideal = dcg(sorted((gains[g] for g in labels.values()), reverse=True))
    if not ideal:
        return None
    return (
        dcg([gains.get(labels.get(k), 0) for k in ids]) / ideal,
        next((1 / i for i, k in enumerate(ids[:10], 1) if labels.get(k) == "e"), 0.0),
    )


def evaluate(app, catalog, forecasts, queries):
    expected = {}
    rows = []
    protected = {r.query for r in app.rules}
    by_query = {r["query"]: r for r in forecasts}
    from .runtime import progress

    unique = list(dict.fromkeys(queries))
    for n, q in enumerate(unique):
        if n % 10 == 0:
            progress("Evaluating queries", n, len(unique))
        if not q:
            continue
        current = app(q)
        before = list(current.raw[:10])
        after = list(current.ids[:10])
        if q in by_query:
            r = by_query[q]
            if before != r["ids"]:
                raise ValueError("Candidates changed. Evaluate again.")
            after = [before[i] for i in r["perm"]]
        labels = catalog.grades.get(q, {})
        prev = metrics(before, labels)
        new = metrics(after, labels)
        expected[q] = after
        rows.append(
            dict(
                query=q,
                edited=q in protected,
                changed=after != before,
                top=before[:1] != after[:1],
                before=prev,
                after=new,
                delta=None if prev is None else new[0] - prev[0],
                judged=sum(k in labels for k in after),
                size=len(after),
            )
        )

    def summary(group):
        judged = [r for r in group if r["before"] is not None]
        return dict(
            total=len(group),
            graded=len(judged),
            changed=sum(r["changed"] for r in group),
            top=sum(r["top"] for r in group),
            improved=sum(r["delta"] > 1e-10 for r in judged),
            degraded=sum(r["delta"] < -1e-10 for r in judged),
            coverage=sum(r["judged"] for r in group)
            / max(1, sum(r["size"] for r in group)),
            **{
                key: [mean(r[key][i] for r in judged) for i in range(2)]
                if judged
                else None
                for key in ("before", "after")
            },
        )

    return dict(
        all=summary(rows),
        unseen=summary([r for r in rows if not r["edited"]]),
        rows=sorted(rows, key=lambda r: r["delta"] or 0),
    ), expected
