"""Run the three README stories with python -m searchfix.demo."""

import argparse
import base64
import gzip
import hashlib
import json
import re
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from searchfix.api import SearchFix
from searchfix.assets import resource
from searchfix.fix import engines
from searchfix.personalize.model import IndividualSpace
from searchfix.update_model.bm25 import words as tokens

REVISION = "e70e188295ea831f4979b99a49dc319830e44fb2"
DIGEST = "9542358cbd27f3d8ebcb41757384eb23e7c54a92ea2d8dbdc9e70d22ae5a0743"
SAMPLE = resource("data/esci.json")
# Zero-based JSONL line, source relevance bucket and product offset.
SLICES = {
    "phones": ["6579-i-1", "4334-e-1", "4330-i-1", "6212-c-3"],
    "controllers": ["8826-s-5", "8826-s-6"],
    "caps": ["7921-s-2", "7921-e-3"],
    "crayons": ["6700-e-3", "6700-c-0"],
    "sneakers": ["38-s-7", "7667-i-0", "7489-e-4", "8685-s-2"],
}


def load_products(source=None):
    if source is None:
        return json.loads(SAMPLE.read_text(encoding="utf8"))
    if source == "hub":
        from huggingface_hub import hf_hub_download

        source = hf_hub_download(
            "metarank/esci",
            "test-small.json.gz",
            repo_type="dataset",
            revision=REVISION,
        )
    if hashlib.sha256(Path(source).read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected the pinned Metarank ESCI test-small.json.gz")
    wanted = {int(key.split("-")[0]) for keys in SLICES.values() for key in keys}
    with gzip.open(source, "rt", encoding="utf8") as stream:
        events = {i: json.loads(line) for i, line in enumerate(stream) if i in wanted}
    products = []
    for group, keys in SLICES.items():
        for key in keys:
            line, bucket, offset = key.split("-")
            event = events[int(line)]
            products.append(
                dict(
                    id=key,
                    group=group,
                    title=event[bucket][int(offset)]["title"],
                    source_query=event["query"],
                )
            )
    return products


QUERIES = {
    "rag": ["When is Thanksgiving?", "Thanksgiving 2026", "Thanksgiving 2023"],
    "shop": [
        "iphone 11 pro max",
        "iphone 11 pro max unlocked",
        "iphone 11 pro max case",
    ],
}


def calendar():
    import holidays

    rows = []
    for year in (2023, 2026):
        for day, name in sorted(
            holidays.US(years=year, observed=False, language="en_US").items()
        ):
            rows.append(
                dict(id=day.isoformat(), name=name, title=f"{name} · US {year}")
            )
    return rows


SHOP_QUERY, *SHOP_WATCH = QUERIES["shop"]
PHONE_ID, CASE_ID = "4334-e-1", "6579-i-1"


def _shop_provider(products):
    from rank_bm25 import BM25Okapi

    # Index short titles while displaying complete product descriptions.
    index = BM25Okapi([tokens(p["title"].partition(" - ")[0]) for p in products])
    return engines.bm25(index, products, tokenize=tokens, depth=4)


@lru_cache(maxsize=1)
def _bundled_shop():
    return _shop_provider(load_products())


def retrieve(query):
    """BM25 provider for the bundled ESCI examples and CLI checks."""
    return _bundled_shop()(query)


def editor(case, products):
    from rank_bm25 import BM25Okapi

    if case == "shop":
        return SearchFix.from_pretrained(_shop_provider(products), watch=SHOP_WATCH), (
            PHONE_ID,
            CASE_ID,
        )
    if case != "rag":
        raise ValueError("Unknown demo editor")
    docs = calendar()
    # Model an index with no year metadata. Equal matches keep source order.
    index = BM25Okapi([tokens(d["name"]) for d in docs])
    pair = tuple(d["id"] for d in reversed(docs) if d["name"] == "Thanksgiving Day")
    return SearchFix.from_pretrained(
        index, docs, tokenize=tokens, depth=4, watch=QUERIES[case][1:]
    ), pair


def corrections(case, step, products):
    search, (positive, negative) = editor(case, products)
    query, *watch = QUERIES[case]
    if step:
        search.prefer(query, positive=positive, negative=negative)
    plan = search.preview()
    if step >= 2:
        plan.apply([watch[0]])
        search.commit("Approve the related search")
    if step == 3:
        search.rollback()
    rows = []
    for q in QUERIES[case]:
        before = search(q, revision="raw")
        after = search(q)
        row = dict(
            query=q,
            before=before.labels[0],
            after=after.labels[0],
            ranking=[
                dict(
                    title=d["title"],
                    id=d["id"],
                    score=round(d["score"], 3),
                    old=before.ids.index(d["id"]) + 1,
                )
                for d in after
                if d["score"] > 0
            ],
        )
        if case == "rag":
            # Extract the answer from the highest-ranked calendar document.
            doc = after.items[0]
            row["answer"] = f"{doc['name']} falls on {doc['id']}."
        if step == 1:
            row["decision"] = next(r.decision for r in plan.rows if r.query == q)
        rows.append(row)
    return rows


def personal_search(products):
    """Build the ESCI search provider and catalog without any profile data."""
    from rank_bm25 import BM25Okapi
    from sklearn.feature_extraction.text import TfidfVectorizer

    rows = [d for d in products if d["group"] != "phones"]
    titles = [d["title"] for d in rows]
    vectors = TfidfVectorizer().fit_transform(titles).toarray()
    catalog = IndividualSpace.fit(
        [d["id"] for d in rows],
        [d["group"] for d in rows],
        vectors,
        titles=titles,
        version="esci-demo-1",
    )
    index = BM25Okapi([tokens(d["title"]) for d in products])
    return SearchFix.from_pretrained(
        index, products, tokenize=tokens, catalog=catalog, depth=4
    )


def personal(count, products):
    search = personal_search(products)
    base = search("sneakers")
    result = []
    for name, side in [("Mia", 0), ("Leo", 1)]:
        user = search.user(name)
        votes = []
        for group in ("controllers", "caps", "crayons")[:count]:
            pair = [d for d in products if d["group"] == group]
            chosen, other = pair[side], pair[1 - side]
            user.prefer(chosen["id"], other["id"])
            votes.append(chosen["title"])
        hits, trace = user("sneakers", k=4, explain=True)
        result.append(
            dict(
                name=name,
                votes=votes,
                accepted=bool((trace["decision"] or {}).get("accepted")),
                ranking=[
                    dict(
                        id=d["id"],
                        title=d["title"],
                        old=base.ids.index(d["id"]) + 1,
                        score=round(d["score"], 3),
                    )
                    for d in hits
                ],
            )
        )
    return result


def run(case, step, products):
    if case not in (*QUERIES, "personal") or step not in range(4):
        raise ValueError("Unknown demo state")
    if case == "personal":
        return personal(step, products)
    return corrections(case, step, products)


def replay(products):
    return {
        case: [run(case, step, products) for step in range(4)]
        for case in (*QUERIES, "personal")
    }


def render(data=None):
    logo = base64.b64encode(resource("images/logo_dark.png").read_bytes()).decode()
    return (
        resource("templates/demo.html")
        .read_text(encoding="utf8")
        .replace("__LOGO__", logo)
        .replace(
            "__DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
        )
    )


def server(products):
    page = render().encode()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get("Host") != host:
                return self.send_error(403)
            m = re.fullmatch(r"/run/(rag|shop|personal)/([0-3])", self.path)
            if self.path == "/":
                body, kind = page, "text/html"
            elif m:
                body = json.dumps(run(m[1], int(m[2]), products)).encode()
                kind = "application/json"
            else:
                return self.send_error(404)
            self.send_response(200)
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'",
            )
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    http = HTTPServer(("127.0.0.1", 0), Handler)
    host = f"127.0.0.1:{http.server_port}"
    http.url = f"http://{host}/"
    return http


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        help="hub or a local ESCI test-small.json.gz (default: bundled extract)",
    )
    parser.add_argument("--no-browser", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--export", type=Path, help="Write an offline HTML replay")
    group.add_argument(
        "--check", action="store_true", help="Print the three runs as JSON"
    )
    group.add_argument(
        "--studio", choices=list(QUERIES), help="Open the same index in Studio"
    )
    args = parser.parse_args()
    products = load_products(args.source)
    if args.check:
        print(json.dumps(replay(products), ensure_ascii=False, indent=2))
    elif args.export:
        args.export.write_text(render(replay(products)), encoding="utf8")
    elif args.studio:
        print("Search for", QUERIES[args.studio][0], flush=True)
        editor(args.studio, products)[0].studio(open_browser=not args.no_browser)
    else:
        with server(products) as http:
            print(http.url, flush=True)
            if not args.no_browser:
                webbrowser.open(http.url)
            try:
                http.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
