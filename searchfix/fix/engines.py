"""Bind external retrievers and normalize responses without importing their SDKs."""

from collections.abc import Mapping

import numpy as np

from searchfix.fix.editor import Batch


def get(x, key):
    return x[key] if hasattr(x, "keys") else getattr(x, key)


def adapt(
    kind, response, *, distance=False, vectors=None, index=0, key=None, score=None
):
    """Use distance=True for smaller-is-better scores. Opaque items survive via Result.items."""
    opts = dict(distance=distance, vectors=vectors)
    if kind in ("elasticsearch", "opensearch"):
        hits = get(get(response, "hits"), "hits")
        return Batch.records(hits, key=key or "_id", score=score or "_score", **opts)
    if kind == "qdrant":
        r = response if isinstance(response, (tuple, list)) else get(response, "points")
        return Batch.records(r, key=key or "id", score=score or "score", **opts)
    if kind == "pinecone":
        return Batch.records(
            get(response, "matches"), key=key or "id", score=score or "score", **opts
        )
    if kind == "chroma":
        ids = get(response, "ids")[index]
        ds = get(response, "distances")[index]
        return Batch.arrays(
            ids,
            ds,
            items=[dict(id=i, distance=d) for i, d in zip(ids, ds)],
            distance=True,
            vectors=vectors,
        )
    if kind in ("faiss", "bm25s"):
        values, ids = response if kind == "faiss" else response[::-1]
        ids, values = np.asarray(ids), np.asarray(values)
        if ids.ndim == 2:
            ids, values = ids[index], values[index]
        if ids.ndim != 1 or ids.shape != values.shape:
            raise ValueError("Expected one aligned result row")
        if kind == "faiss" and (ids == -1).any():
            keep = ids != -1
            if vectors is not None:
                vectors = np.asarray(vectors)[keep]
            ids, values = ids[keep], values[keep]
        return Batch.arrays(ids, values, distance=distance, vectors=vectors)
    if kind == "langchain":
        return Batch.records(
            response,
            key=key or (lambda r: r[0].id),
            score=score or (lambda r: r[1]),
            **opts,
        )
    if kind == "llamaindex":
        return Batch.records(
            response,
            key=key or (lambda r: r.node.node_id),
            score=score or "score",
            **opts,
        )
    if kind == "milvus":
        return Batch.records(
            response[index], key=key or "id", score=score or "distance", **opts
        )
    if kind == "weaviate":
        return Batch.records(
            get(response, "objects"),
            key=key or "uuid",
            score=score or (lambda r: r.metadata.distance),
            distance=True,
            vectors=vectors,
        )
    if kind == "typesense":
        return Batch.records(
            get(response, "hits"),
            key=key or (lambda r: r["document"]["id"]),
            score=score or "text_match",
            **opts,
        )
    if kind == "redis":
        return Batch.records(
            get(response, "docs"), key=key or "id", score=score or "score", **opts
        )
    if kind in ("flashrank", "records", "ordered"):
        return Batch.records(
            response,
            key=key or "id",
            score=None if kind == "ordered" else score or "score",
            **opts,
        )
    raise ValueError("Unknown shape. Use Batch.records with key and score functions.")


def _record(doc, i, score):
    data = dict(doc) if isinstance(doc, Mapping) else {"title": str(doc)}
    data.setdefault("id", str(i))
    return dict(data, score=float(score))


def _vector(encoder, q):
    from searchfix.update_model.towers import encode

    return np.ascontiguousarray(encode(encoder, [q]), dtype="float32")


def _depth(k):
    if type(k) is not int or k < 1:
        raise ValueError("Positive integer depth required")
    return k


def bm25(index, documents, tokenize, depth):
    """Bind a callable BM25 retriever for both workspaces and model export."""
    from searchfix.update_model.bm25 import tokenizer

    return BM25Provider(index, documents, tokenizer(tokenize), depth)


class BM25Provider:
    def __init__(self, index, documents, tokenize, depth):
        self.index = index
        self.documents = tuple(documents)
        self.tokenize = tokenize
        self.depth = _depth(depth)
        self.transfer = None

    def __call__(self, query):
        scores = np.asarray(self.index.get_scores(self.tokenize(query)))
        if scores.shape != (len(self.documents),):
            raise ValueError("Documents must follow BM25 index order")
        from searchfix.update_model.selective import rank

        return rank(self, query, scores)


class Connected:
    """Keep live requests separate from explicit full-catalog snapshots."""

    def __init__(self, fetch, materialize):
        self.fetch = fetch
        self.materialize = materialize

    def __call__(self, query):
        return self.fetch(query)


def faiss(index, documents, encoder, depth, distance):
    from searchfix.update_model import towers
    from searchfix.update_model.vector import VectorIndex

    _depth(depth)
    encoder = towers.resolve(encoder)
    documents = tuple(documents)
    if distance is None:
        if getattr(index, "metric_type", None) not in (0, 1):
            raise ValueError("Specify distance=True or False for this index")
        distance = index.metric_type == 1

    def fetch(q):
        values, ids = index.search(_vector(encoder, q), depth)
        return [
            _record(documents[int(i)], i, -s if distance else s)
            for i, s in zip(ids[0], values[0], strict=True)
            if i != -1
        ]

    def snapshot():
        import faiss

        if (
            not isinstance(index, faiss.IndexFlat)
            or index.metric_type != int(distance)
            or index.ntotal != len(documents)
        ):
            raise ValueError(
                "Export requires aligned FAISS Flat IP or L2 with sequential IDs"
            )
        return VectorIndex(
            encoder,
            documents,
            index.reconstruct_n(0, index.ntotal),
            metric="l2" if distance else "dot",
            depth=depth,
            kind="faiss",
        )

    result = Connected(fetch, snapshot)
    result.documents = documents
    return result


def qdrant(client, collection, encoder, depth, distance):
    from searchfix.update_model import towers
    from searchfix.update_model.vector import VectorIndex

    _depth(depth)
    encoder = towers.resolve(encoder)

    def metric():
        config = client.get_collection(collection).config.params.vectors
        if isinstance(config, dict) or config.distance.value not in (
            "Cosine",
            "Dot",
            "Euclid",
        ):
            raise ValueError("Expected unnamed Cosine, Dot or Euclid vectors")
        return config.distance.value.lower()

    if distance is None:
        distance = metric() == "euclid"

    def fetch(q):
        hits = client.query_points(
            collection_name=collection,
            query=_vector(encoder, q)[0].tolist(),
            limit=depth,
            with_payload=True,
        )
        return [
            dict(
                p.payload or {},
                id=str(p.id),
                score=float(-p.score if distance else p.score),
            )
            for p in hits.points
        ]

    def snapshot():
        mode = metric()
        if distance != (mode == "euclid"):
            raise ValueError("Distance flag conflicts with collection metric")
        docs, vectors, offset = [], [], None
        while True:
            points, offset = client.scroll(
                collection_name=collection,
                offset=offset,
                limit=256,
                with_payload=True,
                with_vectors=True,
            )
            for p in points:
                docs.append(dict(p.payload or {}, id=str(p.id)))
                vectors.append(p.vector)
            if offset is None:
                break
        return VectorIndex(
            encoder, docs, vectors, depth=depth, metric=mode, kind="qdrant"
        )

    return Connected(fetch, snapshot)


def catalog_provider(fetch, documents, encoder, depth):
    """Rebuild a local retriever only from an explicitly supplied corpus."""
    _depth(depth)
    docs = None if documents is None else list(documents)

    def snapshot():
        from searchfix.update_model.vector import dense, records

        if docs is None:
            raise ValueError(
                "Supply the complete data= catalog to build an independent local model"
            )
        rows = records(docs)
        if encoder is not None:
            return dense(encoder, rows, depth=depth)
        from rank_bm25 import BM25Okapi

        from searchfix.update_model.bm25 import words

        corpus = [words(d["title"]) for d in rows]
        if not any(corpus):
            raise ValueError("Cannot index empty titles")
        return bm25(BM25Okapi(corpus), rows, "words", depth)

    result = Connected(fetch, snapshot)
    result.documents = docs
    return result


def retriever(source, documents, encoder, depth, *, llama=False):
    def record(doc):
        if isinstance(doc, (Mapping, str)):
            return doc
        if llama:
            return dict(id=doc.node_id, title=doc.get_content())
        key = getattr(doc, "id", None) or doc.metadata.get("id")
        if key is None:
            raise ValueError("Document.id or metadata['id'] required")
        return dict(id=key, title=doc.page_content)

    def fetch(q):
        hits = source.retrieve(q) if llama else source.invoke(q)
        return [
            dict(record(hit.node if llama else hit), score=-i, document=hit)
            for i, hit in enumerate(hits)
            if i < depth
        ]

    docs = None if documents is None else map(record, documents)
    return catalog_provider(fetch, docs, encoder, depth)


def elastic(client, index, field, depth, documents, encoder):
    def fetch(q):
        result = client.search(index=index, query={"match": {field: q}}, size=depth)
        return [
            dict(h.get("_source", {}), id=str(h["_id"]), score=float(h["_score"]))
            for h in result["hits"]["hits"]
        ]

    if documents is not None and field != "title":
        documents = [dict(d, title=d[field]) for d in documents]
    return catalog_provider(fetch, documents, encoder, depth)
