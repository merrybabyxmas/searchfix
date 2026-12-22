"""Run Studio on Amazon ESCI or inspect a verified Studio export."""

import argparse
import json
import os
from importlib.util import find_spec
from pathlib import Path

from searchfix import SearchFix
from searchfix.demo import SHOP_QUERY, SHOP_WATCH
from searchfix.studio.connections import MODELS
from searchfix.studio.server import Catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("studio-catalog.json"))
    parser.add_argument(
        "--check", type=Path, help="Load an exported model and print its top ten"
    )
    parser.add_argument("--query", default=SHOP_QUERY)
    parser.add_argument(
        "--exact",
        action="store_true",
        help="Skip Cross-Encoder loading for the initial catalog",
    )
    args = parser.parse_args()
    if args.check:
        result = SearchFix.from_pretrained(args.check)(args.query)
        for rank, (key, title) in enumerate(
            zip(result.ids[:10], result.labels[:10]), 1
        ):
            print(rank, key, title)
        return
    path = args.workspace
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf8"))
        search = SearchFix.load(
            path, engine=Catalog(data["catalog"]), watch=data.get("watch", SHOP_WATCH)
        )
    else:
        search = SearchFix.from_pretrained(Catalog(Catalog.sample()), watch=SHOP_WATCH)
    encoder = os.getenv(
        "SEARCHFIX_PAIR_ENCODER", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    if args.exact or not all(find_spec(m) for m in ("torch", "transformers")):
        encoder = None
    if not encoder:
        print("Exact edits only. Install the encoder extra for live transfer.")
    print(
        f"Try {SHOP_QUERY}. Evaluate & export creates a model under models/. Ctrl+C stops Studio."
    )
    search.studio(path=path, models=MODELS, pair_encoder=encoder or None)


if __name__ == "__main__":
    main()
