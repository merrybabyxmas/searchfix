"""Low-rank updates to normalized query embeddings. Documents stay frozen."""

import json
from copy import copy, deepcopy
from pathlib import Path

import numpy as np

from searchfix.fix.history import _digest, write_json
from searchfix.fix.rules import StaleResult
from searchfix.generalize.scopes import EditableScopes, _encode, _update_scopes


def _unit(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms < 1e-10):
        raise ValueError("Degenerate edited embedding")
    return x / norms


def _text(s):
    if not isinstance(s, str) or not s.strip():
        raise ValueError("Expected nonempty text")
    return s


class EditableEncoder(EditableScopes):
    """Use prefer() in place. edit_scopes() and apply_map() return independent copies."""

    def __init__(self, embed, *, encoder_id, mode="scoped", document_embed=None):
        if mode not in ("scoped", "linear"):
            raise ValueError("Choose scoped or linear")
        self._embed = embed
        self._docs = document_embed if document_embed is not None else embed
        self._base = None
        self._data = dict(
            format="searchfix-encoder-1",
            encoder_id=_text(encoder_id),
            mode=mode,
            edits=[],
        )
        self._cache = None

    @property
    def config(self):
        return dict(policy=self._data["mode"], encoder_id=self._data["encoder_id"])

    @property
    def _protected(self):
        return set()

    @property
    def edits(self):
        return tuple(
            {
                k: deepcopy(e[k])
                for k in (
                    "id",
                    "source",
                    "prefer",
                    "over",
                    "include",
                    "exclude",
                    "minimum",
                    "strength",
                    "enabled",
                )
            }
            for e in self._data["edits"]
        )

    def prefer(
        self, query, positive, negative, *, margin=0.05, minimum=None, strength=1.0
    ):
        """Compute the minimum-norm shift reaching margin before renormalization."""
        q, a, b = map(_text, (query, positive, negative))
        linear = self._data["mode"] == "linear"
        if minimum is None:
            minimum = 0 if linear else 0.45
        if not (0 < margin <= 2 and 0 <= minimum <= 1 and 0 <= strength <= 5) or (
            linear and minimum
        ):
            raise ValueError("Invalid margin, scope or strength")
        uid = _digest([q, a, b])[:20]
        if any(e["id"] == uid for e in self._data["edits"]):
            raise ValueError("Duplicate edit")
        x = _encode(self._embed, [q])[0]
        p, n = _encode(self._docs, [a, b])
        if x.shape != p.shape or (
            self._data["edits"]
            and len(x) != len(self._data["edits"][0]["source_vector"])
        ):
            raise ValueError("Embedding dimension mismatch")
        diff = p - n
        norm2 = float(diff @ diff)
        if norm2 < 1e-10:
            raise ValueError("Indistinguishable documents")
        gap = float(x @ diff)
        shift = max(0.0, margin - gap) * diff / norm2
        self._data["edits"].append(
            dict(
                id=uid,
                source=q,
                prefer=a,
                over=b,
                source_vector=x.tolist(),
                shift=shift.tolist(),
                gap=gap,
                margin=float(margin),
                minimum=float(minimum),
                strength=float(strength),
                include={},
                exclude={},
                enabled=True,
            )
        )
        self._cache = None
        return uid

    @classmethod
    def from_workspace(
        cls, ws, embed, *, encoder_id, mode="scoped", document_embed=None, **options
    ):
        obj = cls(
            embed, encoder_id=encoder_id, mode=mode, document_embed=document_embed
        )
        return obj.with_feedback(ws, **options)

    def with_feedback(self, source, *, margin=0.05, minimum=None, strength=None):
        """Return a copy importing manual pairs, including SearchModel anchors."""
        from searchfix.generalize.model import SearchModel

        obj = copy(self)
        obj._data = deepcopy(self._data)
        obj._cache = None
        compiled = isinstance(source, SearchModel)
        ws = source._ws if compiled else source
        edits = (
            source.edits
            if compiled
            else [
                dict(source=r.query, prefer=r.prefer, over=r.over)
                for r in ws.rules
                if r.enabled and r.origin == "manual"
            ]
        )
        for e in edits:
            q = e["source"]
            _, rows = ws._source(q)
            labels = ws._labels(rows)
            if e["prefer"] not in labels or e["over"] not in labels:
                raise StaleResult(q)
            if (
                compiled
                and self._data["mode"] == "linear"
                and (e["include"] or e["exclude"] or e["minimum"])
            ):
                raise ValueError("Use scoped mode for existing scopes")
            uid = obj.prefer(
                q,
                labels[e["prefer"]],
                labels[e["over"]],
                margin=margin,
                minimum=e.get("minimum") if minimum is None else minimum,
                strength=e.get("strength", 1.0) if strength is None else strength,
            )
            if compiled:
                _update_scopes(
                    obj._data["edits"],
                    {uid: {name: list(e[name]) for name in ("include", "exclude")}},
                    obj._embed,
                )
        return obj

    def disable(self, uid):
        self._find(uid)["enabled"] = False
        self._cache = None

    def enable(self, uid):
        self._find(uid)["enabled"] = True
        self._cache = None

    def remove(self, uid):
        self._data["edits"].remove(self._find(uid))
        self._cache = None

    def edit_scopes(self, changes):
        if self._data["mode"] == "linear":
            raise ValueError("Linear weights cannot represent scopes")
        obj = super().edit_scopes(changes)
        obj._cache = None
        return obj

    def map(self, queries, path="encoder.html", *, method="auto"):
        if self._data["mode"] == "linear":
            raise ValueError("Linear weights cannot represent scopes")
        return super().map(queries, path, method=method)

    def _factors(self):
        if self._cache is None:
            rows = [
                e for e in self._data["edits"] if e["enabled"] and e["strength"] > 0
            ]
            keys = np.asarray([e["source_vector"] for e in rows])
            shifts = np.asarray([np.asarray(e["shift"]) * e["strength"] for e in rows])
            self._cache = (rows, keys, shifts)
        return self._cache

    def _coefficients(self, texts, x):
        rows, keys, _ = self._factors()
        if not rows:
            return np.zeros((len(x), 0))
        sim = x @ keys.T
        if self._data["mode"] == "linear":
            return sim
        # Each include anchor can carry the same shift to its own neighborhood.
        minimum = np.array([e["minimum"] for e in rows])
        coeff = np.where(sim + 1e-10 >= minimum, sim**2, 0.0)
        for j, e in enumerate(rows):
            if not e["include"] and not e["exclude"]:
                continue
            pos = sim[:, j]
            if e["include"]:
                pos = np.maximum(
                    pos, (x @ np.array(list(e["include"].values())).T).max(1)
                )
            neg = (
                (x @ np.array(list(e["exclude"].values())).T).max(1)
                if e["exclude"]
                else -1.0
            )
            ok = (pos + 1e-10 >= e["minimum"]) & (pos > neg + 0.025)
            coeff[:, j] = np.where(ok, pos**2, 0.0)
            for i, t in enumerate(texts):
                if t == e["source"] or t in e["include"]:
                    coeff[i, j] = 1.0
                elif t in e["exclude"]:
                    coeff[i, j] = 0.0
        return coeff

    def _run(self, texts):
        x = _encode(self._embed, texts)
        rows, _, shifts = self._factors()
        c = self._coefficients(texts, x)
        return (_unit(x + c @ shifts) if rows else x), c

    def _batch(self, texts, doc):
        single = isinstance(texts, str)
        ts = [texts] if single else list(texts)
        if not ts:
            raise ValueError("Empty batch")
        for t in ts:
            _text(t)
        y = _encode(self._docs, ts) if doc else self._run(ts)[0]
        y = np.ascontiguousarray(y, dtype=np.float32)
        return y[0] if single else y

    def encode(self, texts):
        return self._batch(texts, False)

    def encode_document(self, texts):
        return self._batch(texts, True)

    def explain(self, query):
        _, c = self._run([_text(query)])
        rows, _, shifts = self._factors()
        return [
            dict(
                id=e["id"],
                coefficient=float(c[0, j]),
                shift_norm=float(abs(c[0, j]) * np.linalg.norm(shifts[j])),
            )
            for j, e in enumerate(rows)
            if c[0, j] != 0
        ]

    def projection(self):
        """Return the shared query projection, in output-by-input orientation."""
        if self._data["mode"] != "linear":
            raise ValueError("Dynamic scopes cannot be merged into one matrix")
        rows, keys, shifts = self._factors()
        if not self._data["edits"]:
            raise ValueError("Need an edit to determine dimensions")
        identity = np.eye(len(self._data["edits"][0]["source_vector"]))
        return identity + shifts.T @ keys if rows else identity

    def merge_linear(self, layer):
        """Return a copy of the final torch linear projection, before normalization."""
        import torch

        w = self.projection()
        if not isinstance(layer, torch.nn.Linear) or layer.out_features != len(w):
            raise ValueError("Need a compatible final Linear")
        out = deepcopy(layer)
        with torch.no_grad():
            a = torch.as_tensor(w, device=layer.weight.device, dtype=layer.weight.dtype)
            out.weight.copy_(a @ layer.weight)
            if layer.bias is not None:
                out.bias.copy_(a @ layer.bias)
        return out

    def export_bert(self, path, *, preserve=(), ridge=0.01):
        """Approximate backbone edit. Return source checks for the exported copy."""
        from searchfix.update_model.weights import export_bert

        return export_bert(self, path, preserve=preserve, ridge=ridge)

    def export_sentence_transformer(self, path):
        """Native static query tower. Leave original documents and base model alone."""
        import torch
        from sentence_transformers.models import Dense, Normalize

        w = self.projection()
        if self._base is None:
            raise ValueError("Load a SentenceTransformer first")
        model = deepcopy(self._base)
        last = (
            model[-2]
            if len(model) > 1 and isinstance(model[-1], Normalize)
            else model[-1]
        )
        if isinstance(last, Dense) and isinstance(
            last.activation_function, torch.nn.Identity
        ):
            last.linear = self.merge_linear(last.linear)
        else:
            layer = Dense(
                len(w), len(w), bias=False, activation_function=torch.nn.Identity()
            )
            ref = next(model.parameters())
            layer.to(device=ref.device, dtype=ref.dtype)
            with torch.no_grad():
                layer.linear.weight.copy_(torch.as_tensor(w))
            model.add_module(str(len(model)), layer)
        if not isinstance(model[-1], Normalize):
            model.add_module(str(len(model)), Normalize())
        Path(path).mkdir(parents=True, exist_ok=False)
        model.save(str(path))

    def save_pretrained(self, path, *, bundle=None):
        """Save a portable adapter, bundling the base by default for native models."""
        root = Path(path)
        if root.exists() and any(root.iterdir()):
            raise FileExistsError("Use a new or empty model directory")
        root.mkdir(parents=True, exist_ok=True)
        if bundle is None:
            bundle = self._base is not None
        if bundle:
            if self._base is None:
                raise ValueError("Custom callables need rebinding")
            self._base.save(str(root / "base"))
        write_json(
            root / "searchfix.json", dict(version=self.version, model=self._data)
        )

    @classmethod
    def from_pretrained(
        cls,
        path,
        *,
        embed=None,
        encoder_id=None,
        document_embed=None,
        mode=None,
        base_model=None,
        **options,
    ):
        root = Path(path)
        file = root / "searchfix.json"
        data = None
        if file.is_file():
            doc = json.loads(file.read_text(encoding="utf8"))
            data = doc["model"]
            if (
                data["format"] != "searchfix-encoder-1"
                or _digest(data) != doc["version"]
            ):
                raise ValueError("Corrupt encoder")
            if mode is not None and mode != data["mode"]:
                raise ValueError("Wrong mode")
            if encoder_id is not None and encoder_id != data["encoder_id"]:
                raise ValueError("Wrong encoder")
            mode = data["mode"]
            if embed is not None and not encoder_id:
                raise ValueError("Name the rebound encoder")
            encoder_id = data["encoder_id"]
        if base_model is not None and (embed is not None or data is None):
            raise ValueError("Supply a base model for a saved adapter only")
        base = None
        if embed is None:
            if document_embed is not None:
                raise ValueError("Supply both query and document callbacks")
            if data is not None and base_model is None and not (root / "base").is_dir():
                raise ValueError("Rebind the original embed and encoder_id")
            from sentence_transformers import SentenceTransformer

            base = SentenceTransformer(
                str(base_model or (root / "base" if data else path)), **options
            )
            embed = base.encode
        elif data is None or options:
            raise ValueError("Use the constructor for a custom encoder")
        obj = cls(
            embed,
            encoder_id=encoder_id or str(path),
            mode=mode or "scoped",
            document_embed=document_embed,
        )
        obj._base = base
        if data is not None:
            obj._data = data
            rows = data["edits"]
            if rows and not np.allclose(
                _encode(embed, [e["source"] for e in rows]),
                [e["source_vector"] for e in rows],
                atol=1e-5,
            ):
                raise ValueError("Encoder output changed")
        return obj
