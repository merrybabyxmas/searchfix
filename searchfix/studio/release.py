"""Typed local Studio snapshots. Never deserialize Python callbacks or clients."""

import re
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from searchfix.fix.engines import BM25Provider
from searchfix.fix.history import write_json
from searchfix.fix.rules import Rule, arrange, validate
from searchfix.update_model import bundle, selective, towers
from searchfix.update_model.ranking import PairEncoder
from searchfix.update_model.scope import Feedback

from .runtime import progress

FORMAT = "searchfix/studio-1"


def permutation(scores, axes, encode, context=None):
    if len(scores) < 2 or axes is None or not axes.any():
        return list(range(len(scores)))
    return selective.order(np.asarray(scores), encode() @ axes.T, context, False)


class StudioModel:
    """Frozen retriever, durable feedback and the same top-ten policy as Studio."""

    def __init__(self, catalog, rules, axes, encoder, context=None):
        self.catalog = catalog
        self.documents = catalog.documents
        self.rules = tuple(rules)
        validate(self.rules)
        self.axes = axes
        self.encoder = encoder
        self.context = context

    def __call__(self, q):
        q = q.strip().lower()
        ids = self.catalog.lookup(q)
        docs = self.documents
        rules = [r for r in self.rules if r.query == q]
        if rules:
            index = {docs[i]["id"]: i for i in ids}
            ids = [index[d] for d in arrange(index, rules)]
        elif self.axes is not None:
            top = ids[:10]
            titles = [docs[i]["title"] for i in top]
            context = self.context[list(top)] if self.context is not None else None

            def encode():
                return self.encoder(q, titles)

            if isinstance(self.axes, Feedback):
                if not self.axes.shares_terms(q):
                    return [docs[i] for i in ids]
                perm, _ = self.axes.rank(
                    q,
                    titles,
                    encode,
                    context=context,
                    request=self.encoder.context([q])[0]
                    if self.axes.anchors is not None
                    else None,
                    relevance=getattr(self.encoder, "relevance", None),
                )
            else:
                # Retain the exact serving policy of older snapshots.
                perm = permutation(
                    self.catalog.scores(q, top) if top else [],
                    self.axes,
                    encode,
                    context,
                )
            ids = [top[i] for i in perm] + list(ids[10:])
        return [docs[i] for i in ids]

    def save(self, path, expected):
        path = Path(path)
        if path.exists():
            raise FileExistsError("Choose a new model name")
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            root = Path(tmp) / "release"
            root.mkdir()
            provider = getattr(self.catalog, "provider", None)
            data = dict(format=FORMAT, rules=[asdict(r) for r in self.rules])
            if provider is None:
                data["catalog"] = self.documents
            else:
                # For a raw Okapi index retain the exact score function including tie breaks.
                from rank_bm25 import BM25Okapi

                if (
                    isinstance(provider, BM25Provider)
                    and type(provider.index) is BM25Okapi
                ):
                    from searchfix.update_model.bm25 import words

                    if provider.tokenize is not words:
                        raise ValueError(
                            "Open a compiled BM25 model or use the Studio BM25 preset."
                        )
                    data["okapi"] = dict(
                        documents=self.documents,
                        depth=provider.depth,
                        params={
                            k: getattr(provider.index, k)
                            for k in ("k1", "b", "epsilon")
                        },
                    )
                else:
                    if hasattr(provider, "materialize"):
                        if not getattr(provider, "studio_snapshot", False):
                            raise ValueError(
                                "Live clients require an explicit portable snapshot before export."
                            )
                        provider = provider.materialize()
                    if not bundle.compiled(provider):
                        provider = bundle.update(provider, (), False)
                    bundle.save(provider, root / "base")
                    data["base"] = True
            if self.axes is not None:
                if not isinstance(self.encoder, PairEncoder):
                    raise ValueError("Export needs a portable PairEncoder.")
                self.encoder.save_pretrained(root / "pair_encoder")
                data["max_length"] = self.encoder.max_length
                data["mode"] = "safe" if isinstance(self.axes, Feedback) else "adaptive"
                if isinstance(self.axes, Feedback):
                    data["feedback"] = self.axes.save()
                else:
                    data["axes"] = self.axes.tolist()
                if self.context is not None:
                    np.save(root / "context.npy", self.context, allow_pickle=False)
                    data["context"] = towers.save(
                        self.encoder.context_encoder, root / "context_encoder"
                    )
            write_json(root / "model.json", data)
            progress("Reloading saved model")
            restored = bundle.load(root)
            for n, (q, ids) in enumerate(expected.items()):
                if n % 10 == 0:
                    progress("Verifying rankings", n, len(expected))
                if [d["id"] for d in restored(q)[:10]] != ids:
                    raise ValueError(
                        f"Reloaded top ten differ for {q!r}. No model published."
                    )
            root.rename(path)
        return len(expected)


def load(root, data):
    from .models import RankedCatalog
    from .server import Catalog

    if "catalog" in data:
        catalog = Catalog(data["catalog"])
    else:
        if "okapi" in data:
            from rank_bm25 import BM25Okapi

            from searchfix.update_model.bm25 import words

            meta = data["okapi"]
            docs = meta["documents"]
            provider = BM25Provider(
                BM25Okapi([words(d["title"]) or [""] for d in docs], **meta["params"]),
                docs,
                words,
                meta["depth"],
            )
        elif data.get("base") and not (root / "base").is_symlink():
            provider = bundle.load(root / "base", allow_studio=False)
        else:
            raise ValueError("Missing base index")
        catalog = RankedCatalog(
            provider, provider.documents, Catalog(provider.documents)
        )
    axes = encoder = context = None
    if "axes" in data or "feedback" in data:
        encoder = PairEncoder(
            root / "pair_encoder", local_files_only=True, max_length=data["max_length"]
        )
        if "mode" in data and data["mode"] != (
            "safe" if "feedback" in data else "adaptive"
        ):
            raise ValueError("Invalid transfer mode")
        dim = encoder.net.config.hidden_size
        if "feedback" in data:
            axes = Feedback.load(data["feedback"], dim)
        else:
            axes = np.asarray(data["axes"], float)
            if axes.shape != (3, dim) or not np.isfinite(axes).all():
                raise ValueError("Invalid transfer axes")
        if data.get("context"):
            encoder.context_encoder = towers.load(
                data["context"], root / "context_encoder"
            )
            context = np.load(root / "context.npy", allow_pickle=False)
            if (
                context.ndim != 2
                or len(context) != len(catalog.documents)
                or not np.isfinite(context).all()
            ):
                raise ValueError("Invalid context")
        if (
            isinstance(axes, Feedback)
            and axes.anchors is not None
            and (context is None or context.shape[1] != axes.anchors.shape[2])
        ):
            raise ValueError("Missing or incompatible semantic context")
    return StudioModel(
        catalog, [Rule(**r) for r in data["rules"]], axes, encoder, context
    )


def publish(name, model, expected):
    if not isinstance(name, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name
    ):
        raise ValueError("Use 1–64 letters, numbers, underscores or hyphens.")
    return model.save(Path("models") / name, expected)
