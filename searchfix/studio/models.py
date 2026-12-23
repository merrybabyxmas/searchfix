"""Local model choices. Clients and executable callbacks stay in Python."""

import hashlib
import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from searchfix import SearchFix
from searchfix.update_model.bm25 import words
from searchfix.update_model.vector import VectorIndex, records

from .runtime import devices, progress, resolve_device

OPTIONS = {
    "catalog": "Catalog (BM25)",
    "bm25": "BM25Okapi",
    "dense": "Dense (TF-IDF)",
    "sentence_transformer": "SentenceTransformer",
    "bert": "BERT",
    "two_tower": "Two-Tower",
    "hybrid": "Hybrid (BM25 + dense)",
    "faiss": "FAISS (Flat IP)",
    "qdrant": "Qdrant (in memory)",
    "elasticsearch": "Elasticsearch",
    "langchain": "LangChain",
    "llamaindex": "LlamaIndex",
    "provider": "Custom provider",
}


def browse():
    """The operating system chooses a trusted folder, never a remote request path."""
    cmd = (
        [
            "osascript",
            "-e",
            'POSIX path of (choose folder with prompt "Select a trusted SearchFix model folder")',
        ]
        if sys.platform == "darwin"
        else [
            sys.executable,
            "-c",
            "from tkinter.filedialog import askdirectory; print(askdirectory(title='Select a trusted SearchFix model folder'))",
        ]
    )
    result = subprocess.run(cmd, capture_output=True, text=True)
    if not result.stdout.strip():
        raise ValueError(
            "No folder selected. You can also copy a model folder into models/ and refresh."
        )
    return Path(result.stdout.strip())


def local(name, docs, settings):
    from rank_bm25 import BM25Okapi

    titles = [d["title"] for d in docs]
    if name in ("bm25", "hybrid"):
        index = BM25Okapi([words(t) or [""] for t in titles])
        if name == "bm25":
            return SearchFix.from_pretrained(index, docs, tokenize="words")
    if name == "dense":
        from sklearn.feature_extraction.text import TfidfVectorizer

        return SearchFix.from_pretrained(
            TfidfVectorizer(
                analyzer="char_wb", ngram_range=(2, 4), max_features=1024
            ).fit(titles),
            docs,
        )
    if name == "elasticsearch":
        from elasticsearch import Elasticsearch

        if not os.getenv("SEARCHFIX_ES_URL") or not os.getenv("SEARCHFIX_ES_INDEX"):
            raise ValueError(
                "Set SEARCHFIX_ES_URL and SEARCHFIX_ES_INDEX for an existing index with matching IDs and titles."
            )
        client = Elasticsearch(
            os.environ["SEARCHFIX_ES_URL"], api_key=os.getenv("SEARCHFIX_ES_KEY")
        )
        return SearchFix.from_pretrained(
            client, docs, index=os.environ["SEARCHFIX_ES_INDEX"]
        )
    if name in ("langchain", "llamaindex", "provider"):
        raise ValueError(
            f"Register {name} in connections.py using SearchFix.from_pretrained()."
        )

    def checkpoint(key):
        ref = settings.get(key, "").strip()
        if (
            not ref
            or ".." in ref
            or ref.startswith(("/", ".", "\\"))
            or ":" in ref
            or "\\" in ref
        ):
            raise ValueError("Use a Hugging Face model ID or a folder under encoders/.")
        root = Path("encoders").resolve()
        path = (root / ref).resolve()
        if path.is_relative_to(root) and path.is_dir():
            return str(path)
        if Path(ref).exists() or ref.count("/") != 1:
            raise ValueError("Expected owner/model or a local folder under encoders/.")
        return ref

    import numpy as np

    from searchfix.update_model.towers import BertTower, encode

    device = resolve_device(settings.get("device", "auto"))
    progress("Loading encoder")

    def load(key):
        ref = checkpoint(key)
        if name == "bert":
            tower = BertTower(ref)
            tower.model.to(device)
            return tower
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(ref, device=device)

    encoder = load("encoder")
    document = load("document") if name == "two_tower" else encoder
    chunks = []
    progress("Encoding products", 0, len(titles))
    for start in range(0, len(titles), 64):
        batch = titles[start : start + 64]
        vectors = (
            document.encode(batch, normalize_embeddings=True)
            if name in ("faiss", "qdrant")
            else encode(document, batch)
        )
        chunks.append(vectors)
        progress("Encoding products", start + len(batch), len(titles))
    if not chunks:
        raise ValueError("Import products before loading an encoder.")
    vectors = np.concatenate(chunks)
    progress("Building search index")
    if name not in ("faiss", "qdrant"):
        from searchfix.fix import engines

        hybrid = name == "hybrid"
        return SearchFix(
            VectorIndex(
                encoder,
                docs,
                vectors,
                metric="cosine",
                depth=100,
                kind="dense" if name == "sentence_transformer" else name,
                lexical=engines.bm25(index, docs, words, 100) if hybrid else None,
                weight=0.5 if hybrid else 1.0,
            )
        )
    if name == "faiss":
        import faiss

        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        model = SearchFix.from_pretrained(index, docs, encoder=encoder)
        model._fetch.studio_snapshot = True
        return model
    if name == "qdrant":
        from qdrant_client import QdrantClient, models

        client = QdrantClient(":memory:")
        client.create_collection(
            "products",
            vectors_config=models.VectorParams(
                size=vectors.shape[1], distance=models.Distance.COSINE
            ),
        )
        client.upload_collection(
            "products", vectors=vectors, payload=docs, ids=range(len(docs))
        )
        # Qdrant point IDs must be integers or UUIDs. Preserve merchant IDs separately.
        model = SearchFix.from_pretrained(
            client, encoder=encoder, collection="products"
        )
        model._fetch.studio_snapshot = True
        snapshot = model._fetch.materialize

        def materialize():
            index = snapshot()
            index.documents = [docs[int(row["id"])] for row in index.documents]
            return index

        model._fetch.materialize = materialize
        fetch = model._fetch.fetch
        model._fetch.fetch = lambda q: [
            dict(r, id=docs[int(r["id"])]["id"]) for r in fetch(q)
        ]
        return model
    raise ValueError("Unsupported model")


class RankedCatalog:
    """Cache the selected provider's exact candidate order and scores."""

    def __init__(self, provider, documents, base):
        self.documents = [dict(d, id=str(d["id"])) for d in records(documents)]
        self.grades = base.grades
        self.related = base.related
        self.provider = provider
        self.ids = {d["id"]: i for i, d in enumerate(self.documents)}
        self.ranked = lru_cache(128)(self._rank)

    def _rank(self, q):
        out = {}
        for i, row in enumerate(self.provider(q)):
            key = str(row["id"])
            if key not in self.ids or self.ids[key] in out:
                raise ValueError(
                    "Search results must have unique IDs matching the loaded catalog."
                )
            out[self.ids[key]] = float(row.get("score", -i))
        return out

    def __call__(self, q):
        return [dict(self.documents[i], score=v) for i, v in self.ranked(q).items()]

    def lookup(self, q):
        return tuple(self.ranked(q))

    def scores(self, q, ids):
        return [self.ranked(q)[i] for i in ids]

    def issues(self, app):
        # Never run hundreds of remote queries just to open a model.
        return []


class Selector:
    def __init__(self, app, path, factories):
        self.base = app
        self.path = Path(path) if path else None
        self.factories = factories or {}
        self.active = "catalog"
        self.label = OPTIONS["catalog"]
        self.saved = {}
        self.settings = {}

    def choices(self):
        self.saved = {
            f"saved:{p.parent.name}": p.parent
            for p in sorted(Path("models").glob("*/model.json"))
        }
        return dict(
            options={**OPTIONS, **{k: k for k in self.factories if k not in OPTIONS}},
            devices=devices(),
            settings=self.settings,
            encoders=sorted(p.name for p in Path("encoders").glob("*") if p.is_dir()),
            registered=list(self.factories),
            saved=list(self.saved),
            active=self.active,
            label=self.label,
        )

    def select(self, name, settings):
        from .server import Catalog

        settings = dict(settings)
        device = resolve_device(settings.get("device", "auto"))
        progress("Opening model")
        if name == "catalog":
            self.settings = settings
            self.active = name
            self.label = OPTIONS[name]
            return self.base, self.base._fetch, self.path
        docs = self.base._fetch.documents
        label = OPTIONS.get(name, name)
        identity = [name, {k: v for k, v in settings.items() if k != "device"}]
        if name == "elasticsearch":
            identity.extend(
                os.getenv(k) for k in ("SEARCHFIX_ES_URL", "SEARCHFIX_ES_INDEX")
            )
        if name == "browse" or name in self.saved:
            folder = browse() if name == "browse" else self.saved[name]
            model = SearchFix.from_pretrained(folder)
            docs = model._fetch.documents
            label = "Saved model " + folder.name
            identity = [
                str(folder.resolve()),
                (folder / "model.json").stat().st_mtime_ns,
            ]
        elif name in self.factories:
            model = self.factories[name]([dict(d) for d in docs])
        elif name in OPTIONS:
            model = local(name, docs, settings)
        else:
            raise ValueError("Choose a listed model")
        if not isinstance(model, SearchFix) or model.rules:
            raise ValueError("Supply a base SearchFix engine or load a compiled model.")
        normalized = [dict(d, id=str(d["id"])) for d in records(docs)]
        from .release import StudioModel

        restored = isinstance(model._fetch, StudioModel)
        if name == "browse" or name in self.saved:
            provider = model._fetch
            if restored:
                if hasattr(provider.encoder, "net"):
                    model_net = getattr(provider.encoder, "scorer", None)
                    (model_net if model_net is not None else provider.encoder.net).to(
                        device
                    )
                    context = getattr(provider.encoder, "context_encoder", None)
                    if hasattr(context, "to"):
                        context.to(device)
                    elif hasattr(context, "model"):
                        context.model.to(device)
                provider = getattr(provider.catalog, "provider", None)
            tower = getattr(provider, "encoder", None)
            if hasattr(tower, "to"):
                tower.to(device)
            elif hasattr(tower, "model"):
                tower.model.to(device)
        progress("Preparing workspace")
        catalog = (
            model._fetch.catalog
            if restored
            else RankedCatalog(model._fetch, normalized, Catalog(normalized))
        )
        if restored:
            catalog.studio_encoder = model._fetch.encoder
        path = None
        if self.path:
            digest = hashlib.sha256(
                json.dumps([identity, normalized], sort_keys=True).encode()
            ).hexdigest()[:20]
            path = self.path.parent / "workspaces" / (digest + ".json")
        opts = dict(
            watch=self.base.watch
            if docs is self.base._fetch.documents
            else tuple(catalog.grades)[:3]
        )
        app = (
            SearchFix.load(path, catalog, **opts)
            if path and path.exists()
            else SearchFix.from_pretrained(catalog, **opts)
        )
        if restored and not (path and path.exists()) and model._fetch.rules:
            app._rules = model._fetch.rules
            app.commit("Imported Studio model")
        self.active = name
        self.settings = settings
        self.label = label
        return app, catalog, path
