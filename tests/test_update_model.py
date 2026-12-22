"""Encoder updates, shared subspaces and one-pass ranking."""

import json

import numpy as np
import pytest

from searchfix import (
    EditableEncoder,
    OnePassRanker,
    SearchFix,
    StaleResult,
    SubspaceEncoder,
)
from searchfix.update_model.ranking import contrasts, estimate
from searchfix.update_model.subspace import basis, consensus, features

TABLE = {
    "phone": [1.0, 0.0, 0.0],
    "phone pro": [0.99, 0.1, 0],
    "case": [1.0, 0.0, 0.0],
    "device": [0.8, 0.6, 0.0],
    "other": [0.0, 0.0, 1.0],
    "neighbor": [0.0, 0.01, 1.0],
    "alt": [0.0, 1.0, 0.0],
}


def embed(texts):
    return [TABLE[t] for t in texts]


def new(mode="scoped"):
    return EditableEncoder(embed, encoder_id="demo", mode=mode)


class TestEncoder:
    def test_query_projection(self):
        model = new()
        docs = model.encode_document(["device", "case"])
        orig = model.encode("phone")
        uid = model.prefer("phone", "device", "case")
        assert (docs @ orig).argmax() == 1
        assert (docs @ model.encode("phone")).argmax() == 0
        assert model.explain("phone pro")[0]["id"] == uid
        assert model.explain("other") == []
        assert np.array_equal(docs, model.encode_document(["device", "case"]))
        version = model.version
        model.disable(uid)
        assert np.array_equal(orig, model.encode("phone"))
        model.enable(uid)
        assert version == model.version
        model.remove(uid)
        assert model.version == new().version

    def test_map(self, tmp_path):
        model = new()
        uid = model.prefer("phone", "device", "case")
        assert model.map(
            ["other", "neighbor"], tmp_path / "scope.html", method="pca"
        ).exists()
        patch = tmp_path / "edit.json"
        patch.write_text(
            json.dumps(
                dict(
                    version=model.version,
                    changes={uid: dict(include=["other"], exclude=["phone pro"])},
                )
            )
        )
        changed = model.apply_map(patch)
        assert changed.explain("neighbor") and not model.explain("neighbor")
        assert not changed.explain("phone pro")
        with pytest.raises(StaleResult):
            changed.apply_map(patch)
        with pytest.raises(ValueError):
            model.edit_scopes({uid: dict(exclude=["phone"])})
        with pytest.raises(ValueError):
            changed.projection()

    @pytest.mark.parametrize("mode", ["linear", "scoped"])
    def test_roundtrip(self, tmp_path, mode):
        m = new(mode)
        m.prefer("phone", "device", "case")
        m.save_pretrained(tmp_path)
        restored = EditableEncoder.from_pretrained(
            tmp_path, embed=embed, encoder_id="demo"
        )
        assert np.array_equal(m.encode(list(TABLE)), restored.encode(list(TABLE)))
        with pytest.raises(ValueError):
            EditableEncoder.from_pretrained(tmp_path, embed=embed, encoder_id="wrong")
        with pytest.raises(ValueError):
            EditableEncoder.from_pretrained(
                tmp_path, embed=lambda ts: [[0, 1, 0]] * len(ts), encoder_id="demo"
            )
        f = tmp_path / "searchfix.json"
        f.write_text(f.read_text().replace("device", "test"))
        with pytest.raises(ValueError):
            EditableEncoder.from_pretrained(tmp_path, embed=embed, encoder_id="demo")

    def test_linear(self):
        m = new("linear")
        m.prefer("phone", "device", "case")
        m.prefer("other", "alt", "other")
        w = m.projection()
        assert np.linalg.matrix_rank(w - np.eye(3)) == 2
        z = m.encode_document(list(TABLE)) @ w.T
        np.testing.assert_allclose(
            z / np.linalg.norm(z, axis=1, keepdims=True),
            m.encode(list(TABLE)),
            atol=1e-6,
        )
        with pytest.raises(ValueError):
            m.edit_scopes({})

    def test_workspace(self):
        ws = SearchFix.from_pretrained(
            lambda q: [dict(id=title, title=title) for title in ("case", "device")]
        )
        ws.fix("phone", prefer="device", over="case")
        m = EditableEncoder.from_workspace(ws, embed, encoder_id="demo")
        assert m.edits[0]["source"] == "phone"
        assert m.explain("phone")

    def test_independent(self):
        m = new()
        a = m.prefer("phone", "device", "case")
        b = m.prefer("other", "alt", "other")
        assert [r["id"] for r in m.explain("phone")] == [a]
        assert [r["id"] for r in m.explain("other")] == [b]
        with pytest.raises(ValueError):
            m.prefer("phone", "case", "case")
        with pytest.raises(ValueError):
            m.prefer("phone", "device", "case")

    @pytest.mark.torch
    def test_torch_merge(self):
        torch = pytest.importorskip("torch")
        m = new("linear")
        m.prefer("phone", "device", "case")
        layer = torch.nn.Linear(4, 3)
        orig = layer.weight.detach().clone()
        merged = m.merge_linear(layer)
        x = torch.randn(8, 4)
        torch.testing.assert_close(
            merged(x), layer(x) @ torch.tensor(m.projection(), dtype=x.dtype).T
        )
        assert torch.equal(layer.weight, orig)

    def test_migrate(self):
        ws = SearchFix.from_pretrained(
            lambda q: [dict(id=title, title=title) for title in ("case", "device")]
        )
        ws.fix("phone", prefer="device", over="case")
        compiled = ws.compile(embed=embed, encoder_id="demo")
        scoped = compiled.edit_scopes(
            {compiled.edits[0]["id"]: dict(include=["other"], exclude=["phone pro"])}
        )
        blank = new()
        m = blank.with_feedback(scoped)
        assert not blank.edits
        assert m.explain("neighbor") and not m.explain("phone pro")
        with pytest.raises(ValueError):
            new("linear").with_feedback(scoped)

    def test_prefer_save_enable_and_remove(self, tmp_path):
        encoder = new()
        event = encoder.prefer("phone", positive="device", negative="case")
        encoder.disable(event)
        encoder.save_pretrained(tmp_path)
        loaded = EditableEncoder.from_pretrained(
            tmp_path, embed=embed, encoder_id="demo"
        )
        loaded.enable(event)
        assert loaded.explain("phone")[0]["id"] == event
        loaded.remove(event)
        assert not loaded.edits


def embed_products(ts):
    return [[1.0, 0.0, 0.0] if "wrong" not in t else [0.8, 0.6, 0.0] for t in ts]


def retrieve(q, v, k):
    return [q + " wrong", q + " exact", "unrelated wrong"], np.array(
        [[0.8, 0.6, 0], [1.0, 0.0, 0.0], [0.3, 0.0, 0.9]]
    )


def sample():
    m = EditableEncoder(embed_products, encoder_id="demo")
    h = {}
    for t in ("red", "blue", "pink"):
        h[t] = ["wrong item", t + " shoe"]
        m.prefer(t, h[t][1], h[t][0])
    h["spare"] = ["spare toy", "wrong"]
    h["old"] = ["old glass", "gone"]
    return m, h


def fitted():
    m, h = sample()
    return SubspaceEncoder.fit(m, h, retrieve, index_id="v1")


class TestSubspace:
    def test_consensus(self):
        v = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        axes, w, s = consensus(v)
        assert len(axes) == 1 and s[-1] == 0 and w[0] > 0 and w[-1] == 0
        np.testing.assert_allclose(w, -consensus(-v)[1])
        assert not consensus(np.array([v[0], -v[1]]))[1].any()

    def test_tangent(self):
        q = np.array([1.0, 0.0, 0.0])
        ts, d = retrieve("aaa", q, 3)
        b = basis("aaa", q, ts, d)
        np.testing.assert_allclose(b @ q, 0, atol=1e-10)
        assert np.isfinite(features("()", ["!", "폰 7"])).all()

    def test_persistence(self, tmp_path):
        m = fitted()
        z = m.encode(["test", "red"])
        assert m.explain("red")["route"] == "source"
        assert m.explain("test")["route"] == "shared"
        assert not np.array_equal(m.encode_document("test"), z[0])
        m.save_pretrained(tmp_path)
        options = dict(embed=embed_products, encoder_id="demo", retrieve=retrieve)
        with pytest.raises(StaleResult):
            SubspaceEncoder.from_pretrained(tmp_path, index_id="bad", **options)
        restored = SubspaceEncoder.from_pretrained(tmp_path, index_id="v1", **options)
        np.testing.assert_array_equal(z, restored.encode(["test", "red"]))

    def test_reversible(self):
        m = fitted()
        version = m.version
        a, b, _ = m.edits
        m.disable(a["id"])
        m.disable(b["id"])
        assert m.explain("new")["route"] == "abstain"
        m.enable(b["id"])
        m.enable(a["id"])
        assert version == m.version
        m.remove(a["id"])
        assert a["id"] not in m.report()["votes"]

    def test_inadequate_history(self):
        m, h = sample()
        with pytest.raises(ValueError):
            SubspaceEncoder.fit(m, {}, retrieve, index_id="v1")
        h["blue"] = ["wrong item", "unrelated"]
        with pytest.raises(ValueError):
            SubspaceEncoder.fit(m, h, retrieve, index_id="v1")

    def test_exclusion(self):
        m, h = sample()
        a = m.edits[0]
        changed = m.edit_scopes({a["id"]: {"exclude": ["green"]}})
        s = SubspaceEncoder.fit(changed, h, retrieve, index_id="v1")
        assert s.explain("green")["route"] == "abstain"
        assert s.explain("black")["route"] == "shared"


def encode(q, ts):
    return np.array([[int(t), 0.0] for t in ts])


def model():
    return OnePassRanker(encode, model_id="mock-1")


class TestRanking:
    def test_one_call_and_roundtrip(self, tmp_path):
        h = {"a": ["0", "1"], "b": ["0", "2"], "c": ["3", "0"]}
        m = model().fit(h, [("a", "1", "0"), ("b", "2", "0")])
        assert m.direction[0] == pytest.approx(1)
        f = tmp_path / "snapshot.json"
        m.save(f)
        clone = OnePassRanker.load(f, encode, model_id="mock-1")
        calls = []

        def backend(q, k):
            calls.append((q, k))
            return [
                dict(title=str(i), vector=[1 - i, i], score=1 - i) for i in range(2)
            ]

        assert clone.search("new", backend, k=1)[0]["title"] == "1"
        assert calls == [("new", 64)]
        with pytest.raises(ValueError):
            OnePassRanker.load(f, encode, model_id="other")
        assert clone.fit(h, []).search("new", backend, k=1)[0]["title"] == "0"

    def test_matched_rank_and_sign(self):
        rows = {k: np.array([[0.0, 1.0], [v, 3.0]]) for k, v in enumerate([1, 2, -3])}
        x = contrasts(rows, [(0, 1, 0), (1, 1, 0)])
        np.testing.assert_allclose(x, [[1, 0], [2, 0]])
        assert estimate(x)[1] > 0
        assert estimate(x[:1])[1] == 0
        assert estimate(np.array([x[0], -x[0]]))[1] == 0
        assert estimate(-x)[0][0] == -1

    def test_reject_ambiguous(self):
        h = {"a": ["0", "1"], "b": ["0", "0", "1"]}
        for edits in [[("a", "0", "1")] * 2, [("b", "1", "0")], [("a", "1", "9")]]:
            with pytest.raises(ValueError):
                model().fit(h, edits)
        with pytest.raises(ValueError):
            model().compile([[np.nan]])
        with pytest.raises(ValueError):
            model().search("q", None, k=65)
