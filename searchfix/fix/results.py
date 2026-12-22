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
            ("Rank", "ID", "Title"),
            ((n, i, t) for n, (i, t) in enumerate(zip(self.ids, self.labels), 1)),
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
        return [(d, old[d], j) for j, d in enumerate(self.after, 1) if old[d] != j]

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
            for j, (a, b) in enumerate(zip(self.before, self.after), 1):
                d = pos[b] - j
                yield (
                    j,
                    f"{a} · {self.titles[a]}",
                    f"{b} · {self.titles[b]}",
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
