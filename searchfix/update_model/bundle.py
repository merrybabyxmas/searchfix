"""Portable search models. Never serialize clients, callbacks or workspace state."""

import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from searchfix.fix.engines import BM25Provider, Connected
from searchfix.fix.history import restore, write_json
from searchfix.update_model import bm25, selective, towers, transfer
from searchfix.update_model.vector import VectorIndex

FORMAT = "searchfix/model-1"


def update(provider, rules, generalize, *, pair_encoder=None, mode="safe"):
    if isinstance(provider, Connected):
        provider = provider.materialize()
    if isinstance(provider, (VectorIndex, BM25Provider)):
        keys = {
            str(d.get("id", i)) if isinstance(d, dict) else str(i)
            for i, d in enumerate(provider.documents)
        }
        if any(
            r.enabled and (r.prefer not in keys or r.over not in keys) for r in rules
        ):
            raise ValueError("Feedback IDs are missing from the export catalog")
    if pair_encoder is not None:
        if not isinstance(provider, (VectorIndex, BM25Provider)):
            raise TypeError("Selective transfer requires a local catalog")
        if provider.transfer is not None:
            raise ValueError(
                "Fit selective transfer from the original model and complete feedback"
            )
        out = update(provider, (), False)
        out.transfer = selective.learn(provider, rules, pair_encoder, generalize, mode)
        return out
    if isinstance(getattr(provider, "transfer", None), selective.Selective):
        if any(r.enabled for r in rules):
            raise ValueError(
                "Rebuild selective transfer from the original model and complete feedback"
            )
        return provider
    if isinstance(provider, VectorIndex):
        out = provider.updated(rules, generalize)
    elif isinstance(provider, BM25Provider):
        index = bm25.compile_index(provider, rules, generalize)
        out = BM25Provider(
            index, deepcopy(provider.documents), provider.tokenize, provider.depth
        )
    else:
        raise TypeError(
            "Use SearchFix.from_pretrained() with a complete catalog to update a model"
        )
    state = transfer.learn(provider, rules, generalize) if generalize else None
    out.transfer = state or provider.transfer
    if out.transfer and rules:
        sources = set(out.transfer["sources"])
        if provider.transfer:
            sources.update(provider.transfer["sources"])
        sources.update(transfer.fingerprint(r.query) for r in rules if r.enabled)
        out.transfer = dict(out.transfer, sources=sorted(sources))
    return out


def compiled(provider):
    if isinstance(provider, VectorIndex):
        return provider.lexical is None or compiled(provider.lexical)
    return isinstance(provider, BM25Provider) and isinstance(
        provider.index, bm25.BM25Index
    )


def save(provider, directory):
    path = Path(directory).absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        root = Path(tmp) / "model"
        root.mkdir()
        if isinstance(provider, BM25Provider):
            bm25.save(provider, root)
            data = dict(kind="bm25")
        else:
            tower = towers.save(provider.encoder, root / "encoder")
            data = dict(
                kind=provider.kind,
                tower=tower,
                metric=provider.metric,
                weight=provider.weight,
                depth=provider.depth,
            )
            if provider.lexical:
                bm25.save(provider.lexical, root)
            else:
                data["documents"] = provider.documents
            np.savez(
                root / "index.npz",
                vectors=provider.vectors,
                anchors=provider.anchors,
                shifts=provider.shifts,
                powers=provider.powers,
            )
        data["policies"] = [asdict(r) for r in getattr(provider, "policies", ())]
        state = provider.transfer
        if isinstance(state, selective.Selective):
            state = state.save(root)
        write_json(root / "model.json", dict(data, format=FORMAT, transfer=state))
        if path.exists():
            if not path.is_dir() or any(path.iterdir()):
                raise FileExistsError("Choose a new or empty model directory")
            path.rmdir()
        root.rename(path)


def load(directory, *, allow_studio=True):
    root = Path(directory)
    data = json.loads((root / "model.json").read_text(encoding="utf8"))
    if (
        allow_studio
        and isinstance(data, dict)
        and data.get("format") == "searchfix/studio-1"
    ):
        from searchfix.studio.release import load as load_studio

        return load_studio(root, data)
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError("Unknown search model format")
    policies = restore(data.get("policies", []))
    if any(not r.action for r in policies):
        raise ValueError("Invalid display policy")
    kind = data["kind"]
    state = data.get("transfer")
    is_selective = isinstance(state, dict) and state.get("kind") == "selective"
    if not is_selective:
        transfer.validate(state)
    if kind == "bm25":
        model = BM25Provider(*bm25.load(root))
        model.transfer = (
            selective.load(root, state, len(model.documents)) if is_selective else state
        )
        model.policies = policies
        return model
    if kind not in ("dense", "bert", "two_tower", "hybrid", "faiss", "qdrant"):
        raise ValueError("Unknown search model kind")
    lexical = BM25Provider(*bm25.load(root)) if kind == "hybrid" else None
    docs = lexical.documents if lexical else data["documents"]
    with np.load(root / "index.npz", allow_pickle=False) as arrays:
        model = VectorIndex(
            towers.load(data["tower"], root / "encoder"),
            docs,
            arrays["vectors"],
            metric=data["metric"],
            depth=data["depth"],
            kind=kind,
            lexical=lexical,
            weight=data["weight"],
        )
        a, s, p = (arrays[k] for k in ("anchors", "shifts", "powers"))
        if (
            p.ndim != 1
            or a.shape != s.shape
            or a.shape != (p.size, model.vectors.shape[1])
            or not np.isin(p, [0, 2, 16]).all()
            or not np.isfinite(a).all()
            or not np.isfinite(s).all()
        ):
            raise ValueError("Invalid query projection")
        model.anchors, model.shifts, model.powers = a, s, p
        model.transfer = (
            selective.load(root, state, len(model.documents)) if is_selective else state
        )
    model.policies = policies
    return model
