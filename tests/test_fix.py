"""Pair edits, ordering constraints and workspace history."""

from itertools import permutations

import numpy as np
import pytest
from helpers import retrieve

from searchfix import (
    Batch,
    Conflict,
    PairEditor,
    SearchFix,
    StaleResult,
)
from searchfix.fix.engines import adapt
from searchfix.fix.rules import Rule, arrange, validate


class TestPairEditor:
    @pytest.mark.parametrize("seed", range(30))
    def test_projection(self, seed):
        rng = np.random.default_rng(seed)
        s = rng.normal(size=20)
        batch = Batch.arrays(range(20), s)
        a, b = np.argmin(s), np.argmax(s)
        sf = PairEditor()
        e = sf.prefer("a", batch, a, b)
        out = sf.preview(e, "a", batch)
        assert np.isclose(out.scores[a] - out.scores[b], sf.margin)
        assert np.isclose(out.scores.sum(), batch.base().sum())
        assert np.count_nonzero(out.scores != batch.base()) == 2
        sf.commit(e)
        assert sf.rerank("a", batch).ids == out.ids
        assert sf.rerank("b", batch).ids == list(map(str, np.argsort(-s)))
        sf.remove("a")
        assert np.array_equal(sf.rerank("a", batch).scores, batch.base())
        assert np.array_equal(s, batch.scores)

    def test_gate(self):
        b = Batch.arrays(["a", "b"], [1, 1], vectors=np.eye(2))
        t = Batch.arrays(["c", "d"], [1, 1], vectors=np.eye(2))
        for threshold in [None, 0.65]:
            sf = PairEditor(threshold=threshold)
            e = sf.prefer("q", b, "b", "a", context=[1, 0])
            sf.commit(e)
            assert sf.rerank("q", t).ids == ["d", "c"]
            assert sf.rerank("r", t, context=[1, 0]).ids[0] == (
                "d" if threshold else "c"
            )
            assert sf.rerank("r", t, context=[0, 1]).ids[0] == "c"
            with pytest.raises(ValueError):
                sf.commit(e)

    def test_validation(self):
        with pytest.raises(ValueError):
            Batch.arrays(["a", "a"], [0, 1])
        with pytest.raises(ValueError):
            Batch.arrays(["a"], [np.nan])
        assert PairEditor().rerank("x", Batch.arrays([])).items == []
        assert PairEditor().rerank("x", Batch.arrays(["a", "b"], [2, 2])).ids == [
            "a",
            "b",
        ]
        assert adapt("ordered", [{"id": "z"}, {"id": "a"}]).ids == ("z", "a")
        assert adapt("faiss", ([[1, 2, 999]], [[3, 4, -1]]), distance=True).ids == (
            "3",
            "4",
        )


@pytest.fixture
def engine():
    db = {"phone": ["case", "film", "phone", "charger"], "other": ["a", "b"]}
    return db, SearchFix.from_pretrained(db.__getitem__)


class TestWorkspace:
    def test_workflow(self, engine, tmp_path):
        db, s = engine
        r = s("phone")
        assert list(r) == db["phone"]
        diff = s.fix(r, prefer=3, over=1)
        assert diff.moves[0] == ("phone", 3, 1)
        assert s("phone")[0] == "phone" and s("phone", revision="HEAD")[0] == "case"
        assert s.test().ok and len(s.test().rows) == 1
        sha = s.commit("fix")
        assert s.blame("phone", "phone") == [("raw", 3), (sha, 1)]
        assert not s.diff("phone").moves
        assert s.diff("phone", before="raw").moves
        s.fix("other", prefer="b", over="a")
        path = tmp_path / "rules.json"
        s.save(path)
        t = SearchFix.load(path, db.__getitem__)
        assert t.dirty and t.head == sha
        t.undo()
        assert t("other").ids == ("a", "b")
        t.undo()
        assert t("phone")[0] == "case"
        t.checkout(sha)
        assert t("phone")[0] == "phone"
        assert t("phone", revision="raw")[0] == "case"

    def test_selective_revert(self, engine):
        _, s = engine
        s.fix("phone", prefer="phone", over="case")
        rev = s.commit("one")
        s.fix("other", prefer="b", over="a")
        s.commit("two")
        s.revert(rev)
        assert s("phone")[0] == "case" and s("other")[0] == "b"
        with pytest.raises(Conflict):
            s.revert(rev)

    def test_cycle(self, engine):
        _, s = engine
        for a, b in [("film", "case"), ("phone", "film")]:
            s.fix("phone", prefer=a, over=b)
        with pytest.raises(Conflict, match="cycle"):
            s.fix("phone", prefer="case", over="phone")
        assert s.test().ok and len(s.rules) == 2
        s.expect("phone", contains="case", top_k=1)
        assert s.conflicts()
        with pytest.raises(Conflict):
            s.commit("bad")
        assert s.head is None

    def test_stale(self, engine):
        db, s = engine
        with pytest.raises(StaleResult):
            s.fix("phone", prefer=3, over=1)
        r = s("phone")
        db["phone"].reverse()
        with pytest.raises(StaleResult):
            s.fix(r, prefer=3, over=1)
        with pytest.raises(IndexError):
            s.fix(s("phone"), prefer=0, over=1)
        with pytest.raises(KeyError):
            s.fix("phone", prefer="absent", over="case")
        with pytest.raises(StaleResult):
            SearchFix.from_pretrained(db.get).fix(r, prefer=3, over=1)

    def test_audit(self, engine):
        db, s = engine
        s.fix("phone", prefer="phone", over="case")
        rev = s.commit("fix")
        assert s.audit()[0]["status"] == "needed"
        db["phone"] = ["phone", "case"]
        assert s.audit()[0]["status"] == "resolved" and not s.dirty
        s.prune()
        s.commit("prune")
        assert not s.rules[0].enabled and s.test().ok
        db["phone"].reverse()
        assert not s.test().ok
        with pytest.raises(Conflict):
            s.revert(rev)
        s.undo()
        assert s.test().ok
        db["phone"].pop()
        assert s.prune()[0]["status"] == "missing" and not s.dirty
        assert s.test().rows[0]["status"] == "missing"

    def test_transitive_pruning(self, engine):
        _, s = engine
        for a, b in [("phone", "case"), ("phone", "film"), ("film", "case")]:
            s.fix("phone", prefer=a, over=b)
        assert s.prune()[0]["status"] == "redundant"
        assert s.test().ok and not s.rules[0].enabled

    def test_escaped(self, tmp_path):
        s = SearchFix.from_pretrained(
            lambda q: [dict(id="a", title="<script>"), dict(id="b", title="&")]
        )
        d = s.fix("<img>", prefer="b", over="a")
        f = tmp_path / "preview.html"
        d.save(f)
        assert "<script>" not in f.read_text() and "&lt;img&gt;" in f.read_text()
        assert "<script>" not in s("<img>")._repr_html_()

    def test_diagnosis(self):
        s = SearchFix.from_pretrained(
            lambda q: ["1", "2"], stages={"dense": lambda q: [3, 2, 1]}
        )
        assert s.diagnose("q", 3)["reason"] == "missing_from_candidates"
        s.fix("q", prefer="2", over="1")
        assert s.diagnose("q", 2)["ranks"] == dict(dense=2, retrieved=2, edited=1)
        assert s.diagnose("q")["changed"] == 2

    def test_many_dags(self):
        ids = tuple("abcd")
        for seq in permutations(ids):
            edges = [Rule("q", a, b) for i, a in enumerate(seq) for b in seq[i + 1 :]]
            for mask in range(64):
                rules = [e for i, e in enumerate(edges) if mask >> i & 1]
                validate(rules)
                result = arrange(ids, rules)
                assert sorted(result) == sorted(ids)
                assert all(r.check(result) == "pass" for r in rules)
                assert arrange(result, rules) == result

    def test_custom(self):
        s = SearchFix.from_pretrained(lambda q: [{"sku": 2}, {"sku": 1}], key="sku")
        s.fix("q", prefer="1", over="2")
        assert s("q")[0]["sku"] == 1
        assert SearchFix.from_pretrained(lambda q: Batch.arrays([], []))("q").ids == ()
        with pytest.raises(ValueError):
            SearchFix.from_pretrained(lambda q: ["x", "x"])("q")

    def test_stage_drop(self):
        s = SearchFix.from_pretrained(
            lambda q: ["x", "y"], stages={"first": lambda q: ["y", "x"]}
        )
        report = s.diagnose("books", "y")
        assert report["reason"] == "rank_drop" and report["drops"][0]["drop"] == 1

    def test_failed_restore_is_atomic(self, engine):
        db, s = engine
        s.fix("phone", prefer="phone", over="case")
        first = s.commit("one")
        s.remove(s.rules[0])
        s.commit("remove")
        db["phone"].remove("phone")
        with pytest.raises(Conflict):
            s.checkout(first)
        assert s.rules == () and not s.dirty

    def test_draft_does_not_change_served_state(self, engine):
        _, s = engine
        s("phone")
        s.fix("phone", prefer=3, over=1)
        assert s("phone", revision="HEAD").ids[0] == "case"
        assert not s("other").ids[0] == "b"
        assert s("phone").ids[0] == "phone"


class TestStorage:
    def test_failed_snapshot_write_keeps_previous_file(self, tmp_path, monkeypatch):
        from searchfix.fix import history

        path = tmp_path / "rules.json"
        editor = SearchFix.from_pretrained(retrieve)
        editor.save(path)
        original = path.read_bytes()
        editor.prefer("pixel 8", positive="device", negative="case")

        def fail(*args):
            raise OSError("Write failed")

        monkeypatch.setattr(history.os, "replace", fail)
        with pytest.raises(OSError, match="Write failed"):
            editor.save(path)
        assert path.read_bytes() == original
        assert list(tmp_path.iterdir()) == [path]
