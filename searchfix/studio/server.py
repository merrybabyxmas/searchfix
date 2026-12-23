"""Single-writer, loopback-only UI over the same public editing methods."""

import json
import secrets
import webbrowser
from collections import defaultdict
from dataclasses import asdict
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from searchfix.assets import resource
from searchfix.fix.history import write_json
from searchfix.update_model.bm25 import words

from .runtime import Progress, progress, reporter
from .visual import inspect_weights, projection


class Catalog:
    """Local editable demo catalog. Never writes to an external search service."""

    def __init__(self, documents):
        self.replace(documents)

    @staticmethod
    def sample():
        return json.loads(resource("data/catalog.json").read_text(encoding="utf8"))

    def replace(self, documents):
        from rank_bm25 import BM25Okapi

        rows = []
        seen = set()
        for d in documents:
            key, title = d["id"], d["title"]
            if not isinstance(key, str) or not key.strip() or key in seen:
                raise ValueError("Expected a unique ID per item")
            if not isinstance(title, str) or not title.strip():
                raise ValueError("Enter a nonempty title")
            seen.add(key)
            row = dict(id=key, title=title.strip())
            for field in ("source_query", "grade", "category"):
                if field in d and isinstance(d[field], str):
                    row[field] = d[field]
            if d.get("group") == "phones":
                row["group"] = "phones"
            rows.append(row)
        terms = [
            words(
                d["title"].partition(" - ")[0]
                if d.get("group") == "phones"
                else d["title"]
            )
            or [""]
            for d in rows
        ]
        self.index = BM25Okapi(terms) if rows else None
        self.documents = rows

        self.postings = defaultdict(list)
        self.grades = defaultdict(dict)
        for i, (row, tokens) in enumerate(zip(rows, terms)):
            for word in set(tokens):
                self.postings[word].append(i)
            if row.get("grade") in ("e", "s", "c", "i") and row.get("source_query"):
                self.grades[row["source_query"]][row["id"]] = row["grade"]
        self.lookup = lru_cache(64)(self._search)
        self.problems = {}
        for q, labels in self.grades.items():
            ids = self.lookup(q)
            if ids and labels.get(rows[ids[0]]["id"]) in ("i", "s", "c"):
                exact = next(
                    (
                        k
                        for k, i in enumerate(ids, 1)
                        if labels.get(rows[i]["id"]) == "e"
                    ),
                    None,
                )
                if exact:
                    self.problems[q] = [q, exact, labels[rows[ids[0]]["id"]]]

    def scores(self, q, ids):
        return self.index.get_batch_scores(words(q), list(ids))

    def _search(self, q):
        terms = words(q)
        ids = sorted({i for token in terms for i in self.postings.get(token, ())})
        if not ids:
            return ()
        scores = self.index.get_batch_scores(terms, ids)
        return tuple(i for _, i in sorted(zip(scores, ids), key=lambda pair: -pair[0]))

    def __call__(self, query):
        return [self.documents[i] for i in self.lookup(query)]

    def issues(self, app):
        # Only edited queries can differ from the cached catalog audit.
        flagged = self.problems.copy()
        for q in dict.fromkeys(
            r.query for r in app.rules if r.enabled and r.query in self.grades
        ):
            flagged.pop(q, None)
            ids = tuple(self.documents[i]["id"] for i in self.lookup(q))
            order = app._order(q, ids, app.rules)
            labels = self.grades[q]
            if order and labels.get(order[0]) in ("s", "i", "c"):
                exact = next(
                    (i for i, d in enumerate(order, 1) if labels.get(d) == "e"), None
                )
                if exact:
                    flagged[q] = [q, exact, labels[order[0]]]
        return sorted(flagged.values(), key=lambda item: item[1])

    def related(self, query):
        tokens = set(words(query))
        nearby = []
        for q in self.grades:
            other = set(words(q))
            score = len(other & tokens) / max(1, len(tokens | other))
            if q != query and score >= 0.25:
                nearby.append((-score, q))
        return [q for _, q in sorted(nearby)[:5]]

    def save(self, app, path):
        write_json(
            path,
            dict(
                format="searchfix-1",
                history=[asdict(r) for r in reversed(app.history())],
                draft=[asdict(r) for r in app.rules],
                catalog=self.documents,
                watch=app.watch,
            ),
            indent=2,
        )

    @classmethod
    def load(cls, path, defaults):
        path = Path(path)
        return cls(
            json.loads(path.read_text(encoding="utf8")).get("catalog", defaults)
            if path.exists()
            else defaults
        )


def server(app, path=None, *, pair_encoder=None, models=None):
    from searchfix.studio.impact import LiveImpact

    from .models import Selector
    from .release import publish
    from .review_model import decide, import_log, priorities

    audit = None
    log = {}
    seen = {}
    forecasts = {}
    queue = []

    impact = LiveImpact(pair_encoder) if pair_encoder is not None else None
    page = resource("templates/studio.html").read_bytes()
    logo = resource("images/logo_dark.png").read_bytes()
    key = secrets.token_urlsafe()
    snapshot = report = version = None

    catalog = app._fetch if isinstance(app._fetch, Catalog) else None
    selector = Selector(app, path, models) if catalog else None
    current = None
    if impact and catalog is None:
        raise TypeError("Live Cross-Encoder preview requires a Studio Catalog")

    def handle(data):
        nonlocal snapshot, report, version, current, app, catalog, path
        nonlocal audit, log, seen, forecasts, queue, impact
        action = data["action"]
        query = data["query"]
        if not isinstance(query, str):
            raise ValueError("Enter a search query")
        if catalog:
            query = query.strip().lower()
        if action == "impact":
            if (
                not impact
                or not version
                or version != data.get("version")
                or query != current
            ):
                raise ValueError("Outdated preview")
            result = impact.result()
            if result and result.get("phase") == "ready":
                forecasts = {r["query"]: r for r in result["rows"]}
                seen.update(dict.fromkeys(forecasts))
            return result
        if action != "search":
            if not version or data.get("version") != version or query != current:
                raise ValueError("Refresh the results before editing")
            if action == "weights" and query:
                provider = getattr(catalog, "provider", app._fetch)
                return inspect_weights(provider, query, app.rules)
            if action == "prioritize" and log:
                # Use a separate job so ranking the queue cannot replace the visible forecast.
                ranked = priorities(log, app, catalog)
                if (
                    impact
                    and ranked
                    and any(r.enabled and r.origin == "manual" for r in app.rules)
                ):
                    if impact.job:
                        impact.job.result()
                    worker = LiveImpact(impact.encoder, impact.device, impact.mode)
                    try:
                        worker.cache = impact.cache
                        worker._schedule(
                            app,
                            catalog,
                            True,
                            [r["query"] for r in ranked],
                            [],
                            audit=True,
                        )
                        scores = {
                            r["query"]: r["disagreement"]
                            for r in worker.job.result()["rows"]
                        }
                        for r in ranked:
                            r["disagreement"] = round(scores.get(r["query"], 0), 3)
                            r["score"] *= 1 + r["disagreement"]
                        ranked.sort(key=lambda r: -r["score"])
                    finally:
                        worker.close()
                queue = ranked
                return dict(active=queue)
            if action == "evaluate" and catalog:
                # Review exactly this version. A subsequent change invalidates the export.
                audit = None
                queries = list(
                    dict.fromkeys(
                        [
                            *catalog.grades,
                            *log,
                            *seen,
                            *app.watch,
                            *(r.query for r in app.rules),
                        ]
                    )
                )
                if not queries:
                    raise ValueError("Search or import a log first.")
                if not app.test().ok:
                    raise ValueError(
                        "Resolve missing or conflicting feedback before exporting."
                    )
                if impact:
                    if impact.job:
                        impact.job.result()
                        last = impact.result()
                        if last and last.get("rows"):
                            queries = list(
                                dict.fromkeys(
                                    [*queries, *(r["query"] for r in last["rows"])]
                                )
                            )
                    # Keep the preview job available to the current tab, including on an audit failure.
                    preview_job = impact.job
                    impact.job = None
                    try:
                        audit = impact.review(app, catalog, queries)
                    finally:
                        impact.job = preview_job
                else:
                    worker = LiveImpact(None)
                    try:
                        audit = worker.review(app, catalog, queries)
                    finally:
                        worker.close()
                report_data, model, _ = audit
                count = len(
                    {r.query for r in app.rules if r.enabled and r.origin == "manual"}
                )
                report_data["early"] = bool(model.axes is not None and count < 5)
                return report_data
            if action == "export" and audit:
                report_data, model, expected = audit
                if (
                    report_data["early"]
                    or report_data["all"]["degraded"]
                    or not report_data["all"]["graded"]
                ) and data.get("confirm") is not True:
                    raise ValueError("Review and acknowledge the risks before export.")
                for name, row in forecasts.items():
                    if expected.get(name) != [row["ids"][i] for i in row["perm"]]:
                        raise ValueError(
                            "The live forecast changed. Refresh before export."
                        )
                n = publish(data["name"], model, expected)
                return dict(verified=n, engines=selector.choices())
            if action == "generalization" and impact:
                selected = data.get("policy")
                if selected not in ("safe", "adaptive"):
                    raise ValueError("Invalid generalization mode")
                previous = impact
                enc = getattr(catalog, "studio_encoder", None) or pair_encoder
                impact = LiveImpact(enc, previous.device, selected)
                previous.close()
            elif action == "decision" and impact:
                target = data.get("target")
                if target not in forecasts or type(data.get("accept")) is not bool:
                    raise ValueError("Refresh this prediction before reviewing it.")
                decide(app, forecasts[target], data["accept"])
            elif action == "logs" and catalog:
                imported = import_log(data["csv"], catalog.documents)
                queue = priorities(imported, app, catalog)
                log = imported
            elif action == "switch" and selector:
                if path:
                    if isinstance(catalog, Catalog):
                        catalog.save(app, path)
                    else:
                        Path(path).parent.mkdir(parents=True, exist_ok=True)
                        app.save(path)
                elif app.rules or app.history():
                    raise ValueError(
                        "Save the workspace to a path before switching models."
                    )
                app, catalog, path = selector.select(
                    data["engine"], data.get("settings", {})
                )
                if impact:
                    impact.close()
                enc = getattr(catalog, "studio_encoder", None) or pair_encoder
                impact = (
                    LiveImpact(
                        enc,
                        selector.settings.get("device", "auto"),
                        impact.mode if impact else "safe",
                    )
                    if enc is not None
                    else None
                )
                query = ""
                seen, log, queue = {}, {}, []
                data.update(recent=[], probe="")
            elif action == "move" and snapshot is not None:
                app.move(snapshot, rank=data["rank"], to=data["to"])
            elif action == "move" and isinstance(catalog, Catalog):
                rows = catalog.documents.copy()
                a, b = data["rank"], data["to"]
                if not all(type(i) is int and 1 <= i <= len(rows) for i in (a, b)):
                    raise ValueError("Invalid position")
                rows.insert(b - 1, rows.pop(a - 1))
                catalog.replace(rows)
            elif action == "add" and isinstance(catalog, Catalog):
                replace = data.get("replace") is True
                if replace and (app.rules or app.history()):
                    raise ValueError(
                        "Start a fresh workspace to replace a catalog that has edit history."
                    )
                if not data["items"]:
                    raise ValueError("Supply at least one product")
                catalog.replace(([] if replace else catalog.documents) + data["items"])
                if replace:
                    app.watch = tuple(catalog.grades)[:3]
                    seen, log, queue = {}, {}, []
                    data.update(recent=[], probe="")
                query = ""
            elif action == "inspect" and catalog and query:
                if not data.get("probe", "").strip():
                    raise ValueError("Enter a query to check")
            elif action == "apply" and report is not None:
                report.apply(data["queries"])
            elif action == "commit":
                app.commit(data["message"].strip() or "Studio edit")
            elif action == "discard":
                app.discard()
            elif action == "rollback":
                app.rollback()
            elif action == "save" and path is not None:
                if isinstance(catalog, Catalog):
                    catalog.save(app, path)
                else:
                    Path(path).parent.mkdir(parents=True, exist_ok=True)
                    app.save(path)
            else:
                raise ValueError("Action unavailable")
            version = None
        audit = None
        forecasts = {}
        result = app(query) if query else None
        current = query
        snapshot = result
        if snapshot is not None:
            ranks = {d: i + 1 for i, d in enumerate(snapshot.raw)}
            hits = [
                [d, label, ranks[d]]
                for d, label in zip(snapshot.ids, snapshot.labels, strict=True)
            ]
        else:
            docs = getattr(app._fetch, "documents", ())
            hits = [
                [str(d.get("id", i)), str(d.get("title", d.get("name", ""))), i + 1]
                if isinstance(d, dict)
                else [str(i), str(d), i + 1]
                for i, d in enumerate(docs)
            ]
        watched = list(app.watch)
        provider = getattr(catalog, "provider", app._fetch)
        meta = dict(weights=projection(provider) is not None)
        if catalog:
            if query:
                seen[query] = None
            if log and action in ("decision", "move", "apply", "discard", "rollback"):
                queue = priorities(log, app, catalog)
            delta = set(app.rules) ^ set(app.committed)
            related = catalog.related(query) if query else []
            probe = data.get("probe", "").strip().lower()
            if query and probe and probe != query:
                related = list(dict.fromkeys([probe, *related]))
            watched = list(
                dict.fromkeys(
                    [query, *related, *data.get("recent", [])[:6], *app.watch]
                )
            )
            if probe:
                seen[probe] = None
            meta.update(
                active=queue,
                logCount=len(log),
                probe=probe,
                total=len(catalog.documents),
                drafts=list(
                    dict.fromkeys(
                        r.query for r in app.rules + app.committed if r in delta
                    )
                ),
                issues=catalog.issues(app),
                queries=list(catalog.grades),
                labels=catalog.grades.get(query, {}),
                related=related,
            )
            if not query:
                meta["categories"] = [
                    row.get("category", "Custom") for row in catalog.documents
                ]
        report = app.preview(watched) if query else None
        if impact:
            meta["policy"] = impact.mode
            meta["model"] = impact.schedule(
                app,
                catalog,
                query,
                [*watched, *(r["query"] for r in queue)],
                meta["issues"],
                probe=probe if catalog else "",
            )
        version = secrets.token_hex(12)
        return dict(
            **meta,
            query=query,
            version=version,
            watch=app.watch,
            dirty=app.dirty,
            save=path is not None,
            editable=isinstance(catalog, Catalog),
            engines=selector.choices() if selector else None,
            history=[r.message for r in app.history()[:5]],
            hits=hits,
            review=[
                dict(
                    query=r.query,
                    state=r.decision,
                    changes=[
                        [i + 1, r.diff.titles.get(a, a), r.diff.titles.get(b, b)]
                        for i, (a, b) in enumerate(zip(r.diff.before, r.diff.after))
                        if a != b and r.decision in ("draft", "apply")
                    ][:3],
                    top=[
                        r.diff.titles.get(seq[0]) or seq[0] if seq else "—"
                        for seq in (r.diff.before, r.diff.after)
                    ],
                )
                for r in report.rows
                if not catalog
                or r.query == query
                or r.query in related
                or (
                    r.query in data.get("recent", [])[:6]
                    and set(words(query)) & set(words(r.query))
                )
                or r.decision in ("apply", "hold", "draft", "failed check")
                or (r.query in app.watch and set(words(query)) & set(words(r.query)))
            ]
            if report
            else [],
        )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, body, kind="application/json", status=200):
            self.send_response(status)
            self.send_header(
                "Content-Type",
                kind if kind == "image/png" else kind + "; charset=utf-8",
            )
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; img-src 'self'; connect-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.headers.get("Host") != host:
                return self.send_error(404)
            if self.path == "/assets/images/logo_dark.png":
                return self.reply(logo, "image/png")
            if self.path == "/":
                return self.reply(page, "text/html")
            self.send_error(404)

        def stream(self, data):
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def emit(record):
                try:
                    self.wfile.write((json.dumps(record) + "\n").encode())
                except (BrokenPipeError, ConnectionResetError):
                    pass

            token = reporter.set(Progress(emit))
            try:
                stage = {
                    "switch": "Opening model",
                    "search": "Searching" if data.get("query") else "Loading catalog",
                    "add": "Indexing products",
                    "evaluate": "Evaluating draft",
                    "export": "Saving model",
                    "prioritize": "Scoring queries",
                }
                progress(stage.get(data.get("action"), "Working"))
                emit(dict(result=handle(data)))
            except Exception as exc:
                emit(dict(error=str(exc)))
            finally:
                reporter.reset(token)

        def do_POST(self):
            if (
                self.path != "/edit"
                or self.headers.get("Host") != host
                or self.headers.get("X-Studio") != key
                or self.headers.get("Origin", origin) != origin
            ):
                return self.send_error(403)
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 16 * 1024 * 1024:
                    raise ValueError("Invalid request size")
                data = json.loads(self.rfile.read(n))
                if self.headers.get("Accept") == "application/x-ndjson":
                    return self.stream(data)
                self.reply(json.dumps(handle(data)).encode())
            except Exception as exc:
                self.reply(json.dumps(dict(error=str(exc))).encode(), status=400)

    http = HTTPServer(("127.0.0.1", 0), Handler)
    host = f"127.0.0.1:{http.server_port}"
    origin = "http://" + host
    http.url = origin + "/#" + key
    if selector:
        close = http.server_close

        def shutdown():
            if impact:
                impact.close()
            close()

        http.server_close = shutdown
    return http


def launch(app, path, open_browser, pair_encoder=None, models=None):
    with server(app, path, pair_encoder=pair_encoder, models=models) as http:
        print(http.url, flush=True)
        if open_browser:
            webbrowser.open(http.url)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
