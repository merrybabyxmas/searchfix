"""01. Fix search

Use one phone and case from Amazon ESCI to correct BM25 results, review
related queries and export BM25, dense and hybrid search models.
"""

import argparse
from tempfile import TemporaryDirectory

from rank_bm25 import BM25Okapi

from searchfix import SearchFix
from searchfix.demo import (
    CASE_ID,
    PHONE_ID,
    SHOP_QUERY,
    SHOP_WATCH,
    load_products,
    retrieve,
    tokens,
)


def fix_results():
    """Save reviewed rules and verify that an in-memory rollback restores the case."""

    search = SearchFix(retrieve, watch=SHOP_WATCH)
    print("Before", search(SHOP_QUERY).labels[0])
    search.prefer(SHOP_QUERY, positive=PHONE_ID, negative=CASE_ID)
    review = search.preview()
    print(review)
    review.apply([SHOP_WATCH[0]])
    search.commit("Show the device first for phone searches")
    search.save("edits.json")

    live = SearchFix.load("edits.json", engine=retrieve)
    print("After", live(SHOP_QUERY).labels[0])
    assert live(SHOP_WATCH[0]).ids[0] == PHONE_ID
    assert live(SHOP_WATCH[1]).ids[0] == CASE_ID
    live.rollback()
    assert live(SHOP_QUERY).ids[0] == CASE_ID

    print("Rollback (in memory)", live(SHOP_QUERY).labels[0])


def export(editor):
    """All factories return the same editor and the same callable model."""
    editor.prefer(SHOP_QUERY, positive=PHONE_ID, negative=CASE_ID)
    editor.commit("Prefer the phone")
    model = editor.update_model(revision="HEAD")
    with TemporaryDirectory() as folder:
        model.save_pretrained(folder)
        restored = SearchFix.from_pretrained(folder)
    assert not restored.rules
    ids = restored(SHOP_QUERY).ids
    assert ids.index(PHONE_ID) < ids.index(CASE_ID)
    for q in [SHOP_QUERY, *SHOP_WATCH]:
        assert restored(q).ids == model(q).ids
        print(
            q, "before", editor(q, revision="raw").ids[0], "after", restored(q).ids[0]
        )
    return restored


def fix_models(minilm):
    products = load_products()
    index = BM25Okapi([tokens(p["title"].partition(" - ")[0]) for p in products])
    print("\nBM25")
    model = export(SearchFix.from_bm25(index, products, tokenize="words"))
    assert model(SHOP_WATCH[0]).ids[0] == PHONE_ID
    assert model(SHOP_WATCH[1]).ids[0] == CASE_ID
    if minilm:
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    else:
        from sklearn.feature_extraction.text import TfidfVectorizer

        encoder = TfidfVectorizer().fit([p["title"] for p in products])
    print("\nDense")
    export(SearchFix.from_dense(encoder, products))
    print("\nHybrid")
    export(SearchFix.from_hybrid(index, products, encoder, tokenize="words"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--minilm",
        action="store_true",
        help="Use MiniLM instead of TF-IDF (requires the encoder extra)",
    )
    args = parser.parse_args()
    print("1. Review BM25 rankings")
    fix_results()
    fix_models(args.minilm)


if __name__ == "__main__":
    main()
