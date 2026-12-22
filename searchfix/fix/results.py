import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from html import escape
from pathlib import Path


def table(title, columns, rows):
    def tr(cells, tag):
        return (
            "<tr>"
            + "".join(f"<{tag}>{escape(str(c))}</{tag}>" for c in cells)
            + "</tr>"
        )

    return (
        "<table><caption>"
        + escape(title)
        + "</caption><thead>"
        + tr(columns, "th")
        + "</thead><tbody>"
        + "".join(tr(r, "td") for r in rows)
        + "</tbody></table>"
    )


@dataclass(frozen=True)
class Snapshot(Sequence):
    query: str
    ids: tuple
    items: tuple = field(repr=False)
    labels: tuple = field(repr=False)
    raw: tuple = field(repr=False)
    owner: object = field(repr=False)
    scores: tuple = field(default=(), repr=False)
    user: str | None = field(default=None, repr=False)

    def __post_init__(self):
        if not self.scores:
            object.__setattr__(self, "scores", (None,) * len(self.ids))

    @property
    def titles(self):
        return self.labels

    def head(self, n=5):
        from dataclasses import replace

        if type(n) is not int or n < 0:
            raise ValueError("Expected a nonnegative row count")
        return replace(
            self,
            ids=self.ids[:n],
            items=self.items[:n],
            labels=self.labels[:n],
            scores=self.scores[:n],
        )

    def to_dict(self):
        """Return display rows, with original provider scores where available."""
        return [
            dict(rank=i, id=d, title=t, score=s)
            for i, (d, t, s) in enumerate(zip(self.ids, self.labels, self.scores), 1)
        ]

    def to_pandas(self):
        import pandas as pd

        return pd.DataFrame(self.to_dict(), columns=["rank", "id", "title", "score"])

    def __str__(self):
        return (
            "\n".join(
                f"{i}. {d}  {t}"
                for i, (d, t) in enumerate(zip(self.ids, self.labels), 1)
            )
            or "No results"
        )

    def __getitem__(self, i):
        return self.items[i]

    def __len__(self):
        return len(self.ids)

    def _repr_html_(self):
        return table(
            self.query,
            ("Rank", "ID", "Title", "Score"),
            (
                (n, i, t, "" if s is None else f"{s:.5g}")
                for n, (i, t, s) in enumerate(
                    zip(self.ids, self.labels, self.scores), 1
                )
            ),
        )


@dataclass(frozen=True)
class Diff:
    query: str
    before: tuple
    after: tuple
    titles: dict = field(repr=False)

    @property
    def moves(self):
        old = {v: i for i, v in enumerate(self.before, 1)}
        current = set(self.after)
        return [
            (d, old.get(d), j) for j, d in enumerate(self.after, 1) if old.get(d) != j
        ] + [(d, i, None) for d, i in old.items() if d not in current]

    def __str__(self):
        return (
            self.query
            + "\n"
            + (
                "\n".join(f"{i} → {j}  {d}  {self.titles[d]}" for d, i, j in self.moves)
                or "No change"
            )
        )

    def _repr_html_(self):
        pos = {v: i for i, v in enumerate(self.before, 1)}

        def rows():
            from itertools import zip_longest

            for j, (a, b) in enumerate(zip_longest(self.before, self.after), 1):
                d = pos.get(b, j) - j
                yield (
                    j,
                    f"{a} · {self.titles[a]}" if a else "—",
                    f"{b} · {self.titles[b]}" if b else "—",
                    ("↑" if d > 0 else "↓") + str(abs(d)) if d else "—",
                )

        return table(self.query, ("Rank", "Before", "After", "Move"), rows())

    def save(self, path):
        css = """body{font:16px system-ui;background:#f6f8fa;color:#152637;margin:5vw}
table{width:100%;background:white;border-collapse:collapse;box-shadow:0 2px 8px #1231}
caption{font-size:1.6em;font-weight:650;text-align:left;padding:1em 0}
th,td{padding:14px;text-align:left;border-bottom:1px solid #e2e8f0;overflow-wrap:anywhere}
th{background:#173047;color:white}td:nth-child(3){background:#eefaf6}
td:last-child{font-weight:700;color:#006451}"""
        Path(path).write_text(
            '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>SearchFix</title><style>'
            + css
            + "</style>"
            + self._repr_html_(),
            encoding="utf8",
        )


@dataclass(frozen=True)
class Report:
    rows: tuple

    @property
    def ok(self):
        return all(r["status"] == "pass" for r in self.rows)

    def __bool__(self):
        return self.ok

    def __str__(self):
        return (
            "\n".join(json.dumps(r, ensure_ascii=False) for r in self.rows)
            or "No checks"
        )
