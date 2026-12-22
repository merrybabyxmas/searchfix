"""Resolve one model, without importing optional SDKs until they are needed."""

from pathlib import Path

from searchfix.fix import engines


def identify(model, data, options):
    if isinstance(model, (str, Path)):
        if data is None or (Path(model) / "model.json").is_file():
            return "saved"
        return "bert" if "tokenizer" in options else "dense"
    if isinstance(model, list):
        return "hybrid"
    if isinstance(model, tuple):
        return "two_tower"
    if "tokenizer" in options:
        return "bert"
    if callable(getattr(model, "query_points", None)):
        return "qdrant"
    if callable(getattr(model, "search", None)):
        return "elasticsearch" if "index" in options else "faiss"
    for method, kind in (
        ("get_scores", "bm25"),
        ("invoke", "langchain"),
        ("retrieve", "llamaindex"),
        ("encode", "dense"),
        ("transform", "dense"),
    ):
        if callable(getattr(model, method, None)):
            return kind
    if callable(model):
        if hasattr(model, "config") and hasattr(model, "forward"):
            return "bert"
        return "provider"
    raise TypeError("Unknown model. Specify backend= or pass a search function.")


def catalog(data, id_col, text_col):
    if hasattr(data, "columns") and hasattr(data, "to_dict"):
        if not data.columns.is_unique:
            raise ValueError("Duplicate DataFrame columns")
        if id_col not in data or text_col not in data:
            raise ValueError(
                "DataFrame requires id and title columns or id_col and text_col"
            )
        if (
            data[id_col].isna().any()
            or data[text_col].isna().any()
            or data[id_col].astype(str).duplicated().any()
        ):
            raise ValueError("DataFrame requires unique IDs and non-null titles")
        data = data.to_dict(orient="records")
    if id_col == text_col:
        raise ValueError("Use different ID and text columns")
    if (id_col, text_col) == ("id", "title"):
        return data
    result = []
    for row in data:
        if id_col not in row or text_col not in row:
            raise ValueError("Missing id_col or text_col")
        result.append(dict(row, id=row[id_col], title=row[text_col]))
    return result


def connect(model, data, *, backend=None, id_col="id", text_col="title", **options):
    kind = backend or identify(model, data, options)
    workspace = {
        k: options.pop(k)
        for k in tuple(options)
        if k in ("catalog", "mode", "key", "title", "watch", "adapter", "stages")
    }
    if data is None and (id_col, text_col) != ("id", "title"):
        raise ValueError("Column mapping needs data")
    if kind == "saved":
        from searchfix.update_model import bundle

        if data is not None:
            raise ValueError("A saved model already contains data")
        provider = bundle.load(model)
        kind = getattr(
            provider,
            "kind",
            "bm25" if isinstance(provider, engines.BM25Provider) else "studio",
        )
    else:
        docs = None if data is None else catalog(data, id_col, text_col)
        depth = engines._depth(options.pop("depth", 100))
        if (
            kind in ("bm25", "dense", "bert", "hybrid", "two_tower", "faiss")
            and docs is None
        ):
            raise ValueError(f"{kind} requires data in index order")
        if kind in ("hybrid", "two_tower") and (
            not isinstance(model, (tuple, list)) or len(model) != 2
        ):
            raise ValueError(f"{kind} requires two models")
        if kind == "bm25":
            provider = engines.bm25(
                model, docs, options.pop("tokenize", str.split), depth
            )
        elif kind in ("dense", "bert", "hybrid", "two_tower"):
            from searchfix.update_model import towers
            from searchfix.update_model.vector import dense, records

            kwargs = {}
            if kind == "hybrid":
                docs = records(docs)
                index, model = model
                kwargs["lexical"] = engines.bm25(
                    index, docs, options.pop("tokenize", str.split), depth
                )
                kwargs["weight"] = options.pop("dense_weight", 0.5)
            elif kind == "two_tower":
                model, doc_encoder = model
                kwargs["document_encoder"] = towers.resolve(doc_encoder)
            elif kind == "bert":
                model = towers.BertTower(model, options.pop("tokenizer", None))
            provider = dense(
                model,
                docs,
                kind=kind,
                depth=depth,
                metric=options.pop("metric", "cosine"),
                **kwargs,
            )
        elif kind in ("faiss", "qdrant"):
            encoder = options.pop("encoder", None)
            if encoder is None:
                raise ValueError(f"{kind} requires encoder=")
            distance = options.pop("distance", None)
            if kind == "faiss":
                provider = engines.faiss(model, docs, encoder, depth, distance)
            else:
                collection = options.pop("collection", None)
                if not collection or docs is not None:
                    raise ValueError("Use collection= instead of data with Qdrant")
                provider = engines.qdrant(model, collection, encoder, depth, distance)
        elif kind in ("elasticsearch", "langchain", "llamaindex", "provider"):
            encoder = options.pop("encoder", None)
            if kind == "elasticsearch":
                index = options.pop("index", None)
                if not index:
                    raise ValueError("Elasticsearch requires index=")
                provider = engines.elastic(
                    model, index, options.pop("field", "title"), depth, docs, encoder
                )
            elif kind == "provider":
                if not callable(model):
                    raise TypeError("Expected a synchronous query function")
                if docs is None and encoder is None:
                    provider = model
                else:
                    provider = engines.catalog_provider(model, docs, encoder, depth)
            else:
                provider = engines.retriever(
                    model, docs, encoder, depth, llama=kind == "llamaindex"
                )
        else:
            raise ValueError(f"Unknown backend: {kind}")
    if options:
        raise TypeError(f"Unexpected options for {kind}: {', '.join(options)}")
    return provider, kind, workspace
