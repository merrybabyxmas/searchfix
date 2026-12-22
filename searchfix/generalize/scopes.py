"""Shared vector normalization and scope edits for catalog and query models."""

import json
from copy import copy, deepcopy
from pathlib import Path

import numpy as np

from searchfix.fix.history import _digest
from searchfix.fix.rules import StaleResult


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def _encode(embed, texts):
    x = np.asarray(embed(list(texts)), float)
    if x.ndim != 2 or len(x) != len(texts) or not np.isfinite(x).all():
        raise ValueError("Bad embedding matrix")
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norm < 1e-10):
        raise ValueError("Empty embedding")
    return x / norm


def _update_scopes(edits, changes, embed):
    byid = {e["id"]: e for e in edits}
    for key, opts in changes.items():
        e = byid[key]
        if (
            opts.get("minimum") or opts.get("include") or opts.get("exclude")
        ) and not e["source_vector"]:
            raise ValueError("Anchors need a source query and encoder")
        if set(opts) - {"include", "exclude", "minimum", "strength", "reset"}:
            raise ValueError("Unsupported field")
        for name in ("minimum", "strength"):
            if name in opts:
                e[name] = float(opts[name])
        if not 0 <= e["minimum"] <= 1 or not 0 <= e["strength"] <= 5:
            raise ValueError("Bad scope parameters")
        if opts.get("reset"):
            e.update(include={}, exclude={})
        for name in ("include", "exclude"):
            qs = opts.get(name, [])
            if not isinstance(qs, (list, tuple)) or not all(
                isinstance(q, str) and q.strip() for q in qs
            ):
                raise ValueError("Expected query list")
        if set(opts.get("include", [])) & set(opts.get("exclude", [])):
            raise ValueError("Conflicting scope anchors")
        if e["source"] in opts.get("exclude", []):
            raise ValueError("Source cannot be excluded")
        for name, other in [("include", "exclude"), ("exclude", "include")]:
            qs = list(dict.fromkeys(opts.get(name, [])))
            if not qs:
                continue
            vectors = _encode(embed, qs)
            if vectors.shape[1] != len(e["source_vector"]):
                raise ValueError("Embedding dimension changed")
            for q, v in zip(qs, vectors):
                e[other].pop(q, None)
                e[name][q] = v.tolist()


class ScopeMap:
    """Apply a map only to the snapshot it was drawn from."""

    def map(self, queries, path="regions.html", *, method="auto"):
        from searchfix.studio.scopes import render

        return render(self, queries, path, method)

    def apply_map(self, path):
        patch = json.loads(Path(path).read_text(encoding="utf8"))
        if patch["version"] != self.version:
            raise StaleResult("Map belongs to a different version")
        return self.edit_scopes(patch["changes"])


class EditableScopes(ScopeMap):
    """Shared mutable feedback records with copy-on-edit scope changes."""

    @property
    def version(self):
        return _digest(self._data)

    def _find(self, key):
        for edit in self._data["edits"]:
            if edit["id"] == key:
                return edit
        raise KeyError(key)

    def edit_scopes(self, changes):
        obj = copy(self)
        obj._data = deepcopy(self._data)
        _update_scopes(obj._data["edits"], changes, self._embed)
        return obj
