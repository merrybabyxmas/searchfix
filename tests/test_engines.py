"""Response formats, factory methods and offline SDK lifecycles."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from searchfix import PairEditor, SearchFix
from searchfix.fix.engines import adapt


@pytest.mark.parametrize(
    "name,response,distance",
    [
        (
            "elasticsearch",
            {"hits": {"hits": [{"_id": "a", "_score": 2}, {"_id": "b", "_score": 1}]}},
            False,
        ),
        (
            "opensearch",
            {"hits": {"hits": [{"_id": "a", "_score": 2}, {"_id": "b", "_score": 1}]}},
            False,
        ),
        ("pinecone", NS(matches=[NS(id="a", score=2), NS(id="b", score=1)]), False),
        ("chroma", {"ids": [["a", "b"]], "distances": [[1, 2]]}, False),
        ("milvus", [[dict(id="a", distance=1), dict(id="b", distance=2)]], True),
        (
            "weaviate",
            NS(
                objects=[
                    NS(uuid="a", metadata=NS(distance=1)),
                    NS(uuid="b", metadata=NS(distance=2)),
                ]
            ),
            False,
        ),
        ("redis", NS(docs=[NS(id="a", score="2"), NS(id="b", score="1")]), False),
        (
            "typesense",
            dict(
                hits=[
                    dict(document=dict(id="a"), text_match=2),
                    dict(document=dict(id="b"), text_match=1),
                ]
            ),
            False,
        ),
        ("flashrank", [dict(id="a", score=2), dict(id="b", score=1)], False),
    ],
)
def test_response_format(name, response, distance):
    b = adapt(name, response, distance=distance)
    assert_editable(b)


def assert_editable(b):
    sf = PairEditor()
    assert b.scores[0] > b.scores[1]
    a, c = b.ids[:2]
    sf.commit(sf.prefer("q", b, c, a))
    ids = sf.rerank("q", b).ids
    assert ids.index(c) < ids.index(a)


TITLES = ["pixel phone case", "pixel phone", "pixel phone charger", "running shoe"]
V = np.array([[1.0, 0.0], [0.8, 0.6], [0.6, 0.8], [0.0, 1.0]], dtype="float32")
Q = np.array([[1.0, 0.0]], dtype="float32")


DOCS = [
    dict(id=str(i), title=t) for i, t in enumerate(["red", "blue", "gold", "green"])
]


def encode(q):
    return Q


def assert_factory(s):
    snap = s("red")
    assert snap.ids[0] == "0"
    s.prefer("red", positive="1", negative="0")
    assert s("red").ids[0] == "1"
    s.commit("test")
    s.rollback()
    assert s("red").ids == snap.ids


@pytest.mark.integration
def test_bm25_factory():
    from rank_bm25 import BM25Okapi

    assert_factory(
        SearchFix.from_pretrained(BM25Okapi([[d["title"]] for d in DOCS]), DOCS)
    )


@pytest.mark.parametrize("metric", ["IndexFlatL2", "IndexFlatIP"])
@pytest.mark.integration
def test_faiss_factory(metric):
    import faiss

    index = getattr(faiss, metric)(2)
    index.add(V)
    assert_factory(SearchFix.from_pretrained(index, DOCS, encoder=encode))


@pytest.fixture(scope="module")
def qdrant():
    from contextlib import closing

    from qdrant_client import QdrantClient, models

    with closing(QdrantClient(":memory:")) as client:
        client.create_collection(
            "demo",
            vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
        )
        client.upsert(
            "demo",
            points=[
                models.PointStruct(id=i, vector=v.tolist(), payload=doc)
                for i, (v, doc) in enumerate(zip(V, DOCS, strict=True))
            ],
        )
        yield client


@pytest.mark.integration
def test_qdrant_factory(qdrant):
    assert_factory(SearchFix.from_pretrained(qdrant, encoder=encode, collection="demo"))


@pytest.mark.integration
def test_langchain_factory():
    from langchain_core.documents import Document
    from langchain_core.runnables import RunnableLambda

    assert_factory(
        SearchFix.from_pretrained(
            RunnableLambda(
                lambda q: [Document(id=d["id"], page_content=d["title"]) for d in DOCS]
            )
        )
    )


def test_elastic_contract():
    class Client:
        def search(self, index, query, size):
            assert query == {"match": {"title": "red"}}
            return {
                "hits": {
                    "hits": [dict(_id=d["id"], _source=d, _score=1.0) for d in DOCS]
                }
            }

    assert_factory(SearchFix.from_pretrained(Client(), index="test"))


def lifecycle(provider, tmp_path, **kwargs):
    adapter = kwargs.get("adapter")
    if adapter:
        raw = provider("case")
        batch = adapter(raw) if callable(adapter) else adapt(adapter, raw)
        assert_editable(batch)
    app = SearchFix.from_pretrained(provider, **kwargs)
    initial = app("pixel phone")
    assert len(initial) >= 3
    move = app.fix(initial, prefer=3, over=1)
    assert move.after[0] == initial.ids[2]
    assert app.test().ok
    rev = app.commit("Review")
    app.save(tmp_path / "rules.json")
    fresh = SearchFix.load(tmp_path / "rules.json", provider, **kwargs)
    assert fresh.test().ok
    assert fresh("pixel phone").ids == move.after
    assert fresh.diagnose("pixel phone", initial.ids[2])["ranks"]["edited"] == 1
    fresh.revert(rev)
    assert fresh("pixel phone").ids == initial.ids
    fresh.prefer("pixel phone", positive=initial.ids[2], negative=initial.ids[0])
    assert fresh.preview().rows[0].diff.after == move.after
    fresh.commit("Replay via prefer")
    fresh.rollback()
    assert fresh("pixel phone").ids == initial.ids


@pytest.mark.integration
def test_rank_bm25(tmp_path):
    from rank_bm25 import BM25Okapi

    index = BM25Okapi([t.split() for t in TITLES])

    def search(q):
        return [
            TITLES[i] for i in np.argsort(-index.get_scores(q.split()), kind="stable")
        ]

    lifecycle(search, tmp_path)


@pytest.mark.integration
def test_bm25s_live(tmp_path):
    import bm25s

    index = bm25s.BM25()
    index.index(bm25s.tokenize(TITLES, show_progress=False), show_progress=False)

    def search(q):
        return index.retrieve(
            bm25s.tokenize([q], show_progress=False), k=4, show_progress=False
        )

    lifecycle(search, tmp_path, adapter="bm25s")


@pytest.mark.integration
def test_faiss_live(tmp_path):
    import faiss

    index = faiss.IndexFlatL2(2)
    index.add(V)
    lifecycle(
        lambda q: index.search(Q, 5),
        tmp_path,
        adapter=lambda r: adapt("faiss", r, distance=True),
    )


@pytest.mark.integration
def test_qdrant_live(tmp_path, qdrant):
    lifecycle(
        lambda q: qdrant.query_points("demo", query=Q[0].tolist()),
        tmp_path,
        adapter="qdrant",
    )


@pytest.mark.integration
def test_langchain_store(tmp_path):
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings
    from langchain_core.vectorstores import InMemoryVectorStore

    class Encoder(Embeddings):
        def embed_documents(self, texts):
            return V.tolist()

        def embed_query(self, text):
            return Q[0].tolist()

    store = InMemoryVectorStore(Encoder())
    store.add_documents(
        [Document(id=str(i), page_content=t) for i, t in enumerate(TITLES)]
    )
    lifecycle(
        lambda q: store.similarity_search_with_score(q, k=4),
        tmp_path,
        adapter="langchain",
    )


@pytest.mark.integration
def test_llamaindex_store(tmp_path):
    from llama_index.core.schema import NodeWithScore, TextNode
    from llama_index.core.vector_stores import SimpleVectorStore, VectorStoreQuery

    store = SimpleVectorStore()
    nodes = [
        TextNode(id_=str(i), text=t, embedding=V[i].tolist())
        for i, t in enumerate(TITLES)
    ]
    store.add(nodes)

    def search(q):
        result = store.query(
            VectorStoreQuery(query_embedding=Q[0].tolist(), similarity_top_k=4)
        )
        return [
            NodeWithScore(node=nodes[int(i)], score=s)
            for i, s in zip(result.ids, result.similarities)
        ]

    lifecycle(search, tmp_path, adapter="llamaindex")


@pytest.mark.integration
class TestBM25Model:
    def test_scores_and_portable_export(self, tmp_path):
        import json
        import subprocess
        import sys

        from searchfix.demo import SHOP_QUERY, SHOP_WATCH, editor, load_products, tokens

        search, (phone, case) = editor("shop", load_products())
        index = search.index
        original = index.get_scores(tokens(SHOP_QUERY))
        search.prefer(SHOP_QUERY, positive=phone, negative=case)
        assert search(SHOP_WATCH[0]).ids[0] == case
        np.testing.assert_allclose(
            search.update_model(revision="HEAD").index.get_scores(tokens(SHOP_QUERY)),
            original,
        )
        search.commit("Prefer phone")
        search.save_pretrained(tmp_path, revision="HEAD")
        model = SearchFix.from_pretrained(tmp_path)
        assert not model.rules and not model.head
        assert model(SHOP_WATCH[0].upper(), revision="raw").ids[0] == phone
        assert model(SHOP_WATCH[1]).ids[0] == case
        assert len(model(SHOP_QUERY)) == 4
        changed = model.index.get_scores(tokens(SHOP_QUERY))
        assert changed[1] > changed[0] and original[1] < original[0]
        np.testing.assert_array_equal(original, index.get_scores(tokens(SHOP_QUERY)))
        path = tmp_path / "bm25.json"
        assert "rules" not in json.loads(path.read_text())
        subprocess.run(
            [
                sys.executable,
                "-c",
                """
import sys
sys.modules["rank_bm25"] = None
from searchfix import SearchFix
model = SearchFix.from_pretrained(sys.argv[1])
assert model("iphone 11 pro max unlocked").ids[0] == sys.argv[2]
""",
                str(tmp_path),
                phone,
            ],
            check=True,
        )
        model.prefer(SHOP_QUERY, positive=case, negative=phone)
        assert model.update_model()(SHOP_QUERY).ids[0] == case
        assert search(SHOP_QUERY).ids[0] == phone

    def test_before_top_k_and_custom_parameters(self, tmp_path):
        from rank_bm25 import BM25Okapi

        docs = ["red red", "blue", "gold", "green"]
        base = BM25Okapi([t.split() for t in docs], k1=1.1, b=0.3)
        s = SearchFix.from_pretrained(base, docs, depth=2)
        for query in ("red red", "green", "unseen", "red blue"):
            q = query.split()
            np.testing.assert_allclose(
                s.update_model().index.get_scores(q), base.get_scores(q)
            )
        s.prefer("red", positive=1, negative=0)
        updated = s.update_model()
        assert updated.index.get_scores(["red"]).argmax() == 1
        top = SearchFix.from_pretrained(updated.index, docs, depth=1)
        top.save_pretrained(tmp_path)
        assert SearchFix.from_pretrained(tmp_path)("red").ids == ("1",)
        with pytest.raises(ValueError, match="tokenize"):
            SearchFix.from_pretrained(
                base, docs, tokenize=lambda q: q.split()
            ).save_pretrained(tmp_path)

    def test_conflicting_tokens(self):
        from rank_bm25 import BM25Okapi

        from searchfix import Conflict

        search = SearchFix.from_pretrained(
            BM25Okapi([["a"], ["b"], ["c"]]), ["a", "b", "c"]
        )
        search.prefer("a b", positive=0, negative=1)
        search.prefer("b a", positive=1, negative=0)
        with pytest.raises(Conflict):
            search.update_model()

    def test_shared_calibration(self):
        from rank_bm25 import BM25Okapi

        docs = [f"item{i} phone" for i in range(5)] + [
            f"phone item{i}" for i in range(5)
        ]
        docs.extend(["other"] * 12)
        s = SearchFix.from_pretrained(BM25Okapi([t.split() for t in docs]), docs)
        for i in range(4):
            s.prefer(f"item{i}", positive=i, negative=i + 5)
        model = s.update_model(generalize=True)
        assert model.index.early > 0
        scores = model.index.get_batch_scores(["item4"], [9, 4, 9])
        assert scores[1] > scores[0] == scores[2]

    def test_reject_invalid_postings(self, tmp_path):
        import json

        from rank_bm25 import BM25Okapi

        s = SearchFix.from_pretrained(BM25Okapi([["red"], ["blue"]]), ["red", "blue"])
        s.save_pretrained(tmp_path)
        path = tmp_path / "bm25.json"
        data = json.loads(path.read_text())
        data["postings"]["red"][0][0] = 2
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="posting"):
            SearchFix.from_pretrained(tmp_path)


def roundtrip(editor, path, query="red", **options):
    original = editor(query).ids
    first, second = original[:2]
    editor.prefer(query, positive=second, negative=first)
    assert editor(query).ids[0] == second
    editor.commit("Reverse top two")
    model = editor.update_model(revision="HEAD", generalize=True, **options)
    assert editor(query, revision="raw").ids == original
    assert not model.rules and model(query).ids.index(second) < model(query).ids.index(
        first
    )
    model.save_pretrained(path)
    restored = SearchFix.from_pretrained(path)
    for q in (query, query + " sale", "green"):
        assert restored(q).ids == model(q).ids
        if hasattr(model.index, "vectors"):
            np.testing.assert_allclose(
                restored.index.get_scores(q), model.index.get_scores(q), atol=1e-5
            )
    restored.prefer(query, positive=first, negative=second)
    ids = restored.update_model()(query).ids
    assert ids.index(first) < ids.index(second)
    return model


@pytest.mark.integration
@pytest.mark.parametrize(
    "kind",
    [
        "dense",
        "two_tower",
        "hybrid",
        "faiss_ip",
        "faiss_l2",
        "qdrant_COSINE",
        "qdrant_DOT",
        "qdrant_EUCLID",
        "langchain",
        "llamaindex",
        "provider",
    ],
)
def test_portable_model(kind, tmp_path):
    from sklearn.feature_extraction.text import TfidfVectorizer

    titles = [d["title"] for d in DOCS]
    enc = TfidfVectorizer().fit(titles)
    matrix = enc.transform(titles).toarray().astype("float32")
    if kind == "dense":
        editor = SearchFix.from_pretrained(enc, DOCS)
    elif kind == "two_tower":
        editor = SearchFix.from_pretrained(
            (enc, lambda texts: enc.transform(texts) * 2), DOCS, metric="dot"
        )
    elif kind == "hybrid":
        from rank_bm25 import BM25Okapi

        editor = SearchFix.from_pretrained(
            [BM25Okapi([[t] for t in titles]), enc], DOCS
        )
    elif kind.startswith("faiss"):
        import faiss

        index = (faiss.IndexFlatIP if kind == "faiss_ip" else faiss.IndexFlatL2)(4)
        index.add(matrix)
        editor = SearchFix.from_pretrained(index, DOCS, encoder=enc)
    elif kind.startswith("qdrant_"):
        from qdrant_client import QdrantClient, models

        client = QdrantClient(":memory:")
        client.create_collection(
            "colors",
            vectors_config=models.VectorParams(
                size=4, distance=models.Distance[kind.split("_")[1]]
            ),
        )
        client.upsert(
            "colors",
            points=[
                models.PointStruct(id=i, vector=v.tolist(), payload=DOCS[i])
                for i, v in enumerate(matrix)
            ],
        )
        editor = SearchFix.from_pretrained(client, encoder=enc, collection="colors")
    elif kind == "langchain":
        from langchain_core.documents import Document
        from langchain_core.runnables import RunnableLambda

        documents = [Document(id=str(i), page_content=t) for i, t in enumerate(titles)]
        editor = SearchFix.from_pretrained(
            RunnableLambda(lambda q: documents[:2]), documents
        )
    elif kind == "llamaindex":
        from llama_index.core import VectorStoreIndex
        from llama_index.core.embeddings import MockEmbedding
        from llama_index.core.schema import TextNode

        nodes = [
            TextNode(id_=str(i), text=t, embedding=v.tolist())
            for i, (t, v) in enumerate(zip(titles, matrix))
        ]
        index = VectorStoreIndex(nodes, embed_model=MockEmbedding(embed_dim=4))
        editor = SearchFix.from_pretrained(
            index.as_retriever(similarity_top_k=4), nodes, encoder=enc
        )
    else:
        editor = SearchFix.from_pretrained(lambda q: DOCS, DOCS)
    model = roundtrip(editor, tmp_path)
    if kind.startswith("qdrant_"):
        client.close()
    offline = SearchFix.from_pretrained(tmp_path)
    assert len(offline("green")) == 4
    assert offline("red sale").ids[0] == model("red").ids[0]
    if kind not in ("llamaindex",):
        assert offline("red sale").ids[0] != "0"


@pytest.mark.integration
def test_export_guards(tmp_path):
    from sklearn.feature_extraction.text import TfidfVectorizer

    with pytest.raises(TypeError, match="complete"):
        SearchFix.from_pretrained(lambda q: DOCS).save_pretrained(tmp_path)
    with pytest.raises(TypeError, match="callbacks"):
        SearchFix.from_pretrained(
            lambda texts: V, DOCS, backend="dense"
        ).save_pretrained(tmp_path)
    partial = SearchFix.from_pretrained(lambda q: DOCS, DOCS[:1])
    partial.prefer("red", positive="1", negative="0")
    with pytest.raises(ValueError, match="missing"):
        partial.save_pretrained(tmp_path)
    assert not list(tmp_path.iterdir())
    enc = TfidfVectorizer().fit([d["title"] for d in DOCS])
    app = SearchFix.from_pretrained(enc, DOCS)
    app.prefer("red", positive="1", negative="0")
    app.save_pretrained(tmp_path)
    with pytest.raises(FileExistsError):
        app.save_pretrained(tmp_path)
    with np.load(tmp_path / "index.npz") as data:
        arrays = dict(data)
    arrays["shifts"][0, 0] = np.nan
    np.savez(tmp_path / "index.npz", **arrays)
    with pytest.raises(ValueError, match="projection"):
        SearchFix.from_pretrained(tmp_path)


@pytest.mark.integration
def test_elasticsearch_server(tmp_path):
    import os
    from uuid import uuid4

    from elasticsearch import Elasticsearch

    if not (url := os.getenv("SEARCHFIX_TEST_ES")):
        pytest.skip("Set SEARCHFIX_TEST_ES to an isolated test instance")
    name = "searchfix-" + uuid4().hex
    with Elasticsearch(url) as client:
        client.indices.create(index=name)
        try:
            docs = [
                dict(id=str(i), title=t)
                for i, t in enumerate(["red red", "red blue", "gold", "green"])
            ]
            for row in docs:
                client.index(index=name, id=row["id"], document=row)
            client.indices.refresh(index=name)
            editor = SearchFix.from_pretrained(client, docs, index=name)
            model = roundtrip(editor, tmp_path)
        finally:
            client.indices.delete(index=name)
    assert SearchFix.from_pretrained(tmp_path)("red").ids == model("red").ids


@pytest.mark.torch
@pytest.mark.parametrize("kind", ["bert", "sentence_transformer"])
def test_transformer_bundle(kind, tmp_path):
    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import BertConfig, BertModel, BertTokenizerFast

    torch.manual_seed(42)
    source = tmp_path / "source"
    source.mkdir()
    vocab = source / "vocab.txt"
    vocab.write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nred\nblue\ngold\ngreen\nsale\n"
    )
    tokenizer = BertTokenizerFast(vocab_file=str(vocab))
    tokenizer.save_pretrained(source)
    base = BertModel(
        BertConfig(
            vocab_size=10,
            hidden_size=24,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
        )
    )
    base.save_pretrained(source)
    if kind == "bert":
        editor = SearchFix.from_pretrained(base, DOCS, tokenizer=tokenizer)
    else:
        editor = SearchFix.from_pretrained(
            SentenceTransformer(str(source), local_files_only=True), DOCS
        )
    roundtrip(editor, tmp_path / "saved")

    def weight(model):
        tower = model.index.encoder
        base = tower.model if kind == "bert" else tower[0].auto_model
        return base.encoder.layer[-1].output.dense.weight.detach().clone()

    original = weight(editor)
    updated = editor.update_model(update_weights=True)
    assert not len(updated.index.shifts)
    assert not torch.equal(weight(updated), original)
    assert torch.equal(weight(editor), original)
    updated.save_pretrained(tmp_path / "weights")
    loaded = SearchFix.from_pretrained(tmp_path / "weights")
    assert torch.equal(weight(loaded), weight(updated))
    assert loaded("red").ids == updated("red").ids


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["bm25", "dense", "hybrid"])
def test_shared_title_ranking(tmp_path, kind):
    from rank_bm25 import BM25Okapi
    from sklearn.feature_extraction.text import TfidfVectorizer

    queries = [f"phone item{i}" for i in range(30)]
    docs = [title for q in queries for title in ("case for " + q, q + " unlocked")]
    idx = BM25Okapi([t.split() for t in docs])
    enc = TfidfVectorizer().fit(docs)
    if kind == "bm25":
        editor = SearchFix.from_pretrained(idx, docs)
    elif kind == "dense":
        editor = SearchFix.from_pretrained(enc, docs)
    else:
        editor = SearchFix.from_pretrained([idx, enc], docs)
    for i, q in enumerate(queries[:-1]):
        editor.prefer(q, positive=2 * i + 1, negative=2 * i)
    with pytest.raises(ValueError, match="generalize"):
        editor.update_model(generalize="typo")
    for mode in (True, "conservative"):
        model = editor.update_model(generalize=mode)
        model.save_pretrained(tmp_path / str(mode))
        restored = SearchFix.from_pretrained(tmp_path / str(mode))
        assert restored(queries[-1]).ids == model(queries[-1]).ids
        for i, q in enumerate(queries[:-1]):
            ids = restored(q).ids
            assert ids.index(str(2 * i + 1)) < ids.index(str(2 * i))
        assert not restored.rules


def test_selection_bias_and_limited_support():
    from searchfix.update_model.transfer import apply, fit
    from searchfix.update_model.vector import VectorIndex

    d = np.arange(1, 8, dtype=float)
    assert fit(np.outer(d, [1, 2]), d) is None
    assert fit(np.ones((4, 7)), d[:4]) is None
    rows = [dict(title="phone case", score=1.0), dict(title="phone", score=0.99)]
    state = dict(weights=[0, 0, 0, 0, 1, 0, 0], scale=0.3, sources=[])
    adjusted = apply(state, "phone", rows)
    assert adjusted[0]["score"] < 1 and rows[0]["score"] == 1
    model = VectorIndex(encode, DOCS, V, metric="cosine", kind="dense", depth=4)
    from searchfix.fix.rules import Rule

    changed = model.updated([Rule("red", "1", "0")], True)
    assert changed._kernel(np.array([0.8, 0.6]))[0] == 0
    assert changed._kernel(Q[0])[0] == pytest.approx(1)


def test_selective_inversions():
    from searchfix.update_model.selective import directions, order

    baseline = np.array([1.0, 0.0])
    signal = np.array([[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]])
    assert order(baseline, signal, None, False) == [1, 0]
    assert order(baseline, signal, None, True) == [0, 1]
    assert order(baseline, signal * 0.01, None, False) == [0, 1]
    signal[1, 0] = -1
    assert order(baseline, signal, None, False) == [0, 1]
    v = np.tile([1.0, 0.0], (60, 1))
    assert not directions(v, v, -v, np.ones(60)).any()
    v[::2] *= -1
    assert not directions(v, -v, np.zeros_like(v), np.ones(60)).any()


@pytest.mark.torch
def test_selective_bundle(tmp_path):
    from transformers import BertConfig, BertModel, BertTokenizerFast

    from searchfix import PairEncoder

    source = tmp_path / "source"
    source.mkdir()
    vocab = source / "vocab.txt"
    vocab.write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nred\nblue\ngold\ngreen\nsale\n"
    )
    BertTokenizerFast(vocab_file=str(vocab)).save_pretrained(source)
    BertModel(
        BertConfig(
            vocab_size=10,
            hidden_size=24,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
        )
    ).save_pretrained(source)
    from sentence_transformers import SentenceTransformer

    tower = SentenceTransformer(str(source), local_files_only=True)
    editor = SearchFix.from_pretrained(tower, ["red", "blue", "green", "gold"])
    pe = PairEncoder(source, local_files_only=True, context_encoder=tower)
    with pytest.raises(ValueError, match="needs feedback"):
        editor.update_model(generalize=True, pair_encoder=pe)
    editor.prefer("red", positive=1, negative=0)
    single = editor.update_model(generalize=True, pair_encoder=pe)
    assert single("red").ids.index("1") < single("red").ids.index("0")
    assert single("green").ids == editor("green").ids
    for query in ("blue", "gold", "green", "sale"):
        editor.prefer(query, positive=1, negative=0)
    fitted = editor.update_model(generalize=True, pair_encoder=pe)
    assert not fitted.rules
    assert fitted._fetch.transfer.mode == "safe"
    with pytest.raises(ValueError, match="mode"):
        editor.update_model(mode="unknown")
    adaptive = editor.update_model(mode="adaptive", pair_encoder=pe)
    assert adaptive._fetch.transfer.feedback is None
    legacy = tmp_path / "legacy"
    editor.save_pretrained(legacy, mode="adaptive", pair_encoder=pe)
    import json

    manifest = legacy / "model.json"
    data = json.loads(manifest.read_text())
    assert data["transfer"].pop("mode") == "adaptive"
    manifest.write_text(json.dumps(data))
    old = SearchFix.from_pretrained(legacy)
    for query in ["red", "blue sale", "gold", "green sale"]:
        assert old(query).ids == adaptive(query).ids
    path = tmp_path / "saved"
    fitted.save_pretrained(path)
    loaded = SearchFix.from_pretrained(path)
    for q in ("red", "blue", "gold", "green", "sale", "blue sale"):
        result = loaded(q).ids
        assert result == fitted(q).ids
        if q != "blue sale":
            assert result.index("1") < result.index("0")
    np.save(path / "context.npy", np.zeros((1, 2)))
    with pytest.raises(ValueError, match="context"):
        SearchFix.from_pretrained(path)
