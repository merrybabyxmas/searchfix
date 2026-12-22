"""Transfer edits to related queries and inspect the proposed changes."""

import json

import numpy as np
import pytest
from helpers import apple_results, judge, region_results, scores
from helpers import query_results as retrieve

from searchfix import (
    Batch,
    Conflict,
    SearchFix,
    SearchModel,
    StaleResult,
    Transfer,
    cross_encoder,
    guarded,
    reason_extractor,
    rerank_budget,
)
from searchfix.generalize.extraction import features
from searchfix.generalize.feedback import rank_vote
from searchfix.generalize.ranking import promote


def demo(fn=retrieve, **options):
    ws = SearchFix.from_pretrained(fn)
    ws.fix(ws("pixel 8"), prefer=2, over=1)
    ws.commit("Manual")
    plan = ws.generalize(
        ["pixel 8", "pixel 9", "phone 15"],
        score=scores,
        background=["unrelated 7"],
        mode="transfer_only",
        **options,
    )
    return ws, plan


class TestReview:
    def test_feedback_roundtrip(self, tmp_path):
        ws, p = demo(verify=cross_encoder(judge))
        assert p.passed == ("pixel 9", "phone 15") and not ws.dirty
        path = tmp_path / "selected.json"
        path.write_text(json.dumps(dict(review=p.id, queries=["pixel 9"])))
        assert p.apply_file(path) == 1
        rev = ws.commit("Reviewed")
        ws.save(path)
        app = SearchFix.load(path, retrieve)
        assert app("pixel 9").ids[0].endswith("-b") and app("phone 15").ids[0].endswith(
            "-a"
        )
        assert app.rules[-1].origin == "transfer"
        assert (
            len(app.generalize(["phone 15"], background=["unrelated 7"]).model.edits)
            == 1
        )
        app.revert(rev)
        assert app("pixel 9").ids[0].endswith("-a")
        frozen = Transfer.loads(p.model.dumps())
        assert (
            app.generalize(
                ["pixel 10"], mode="transfer_only", model=frozen, score=scores
            )
            .proposals[0]
            .rank
            == 2
        )

    def test_reject(self):
        ws, p = demo(verify=cross_encoder(judge, margin=1))
        assert not p.passed
        with pytest.raises(ValueError):
            p.apply("pixel 9")
        assert not ws.dirty

    def test_atomic(self):
        changed = set()

        def fn(q):
            rows = retrieve(q)
            if q in changed:
                rows[0]["title"] = "replacement"
            return rows

        ws, p = demo(fn)
        changed.add("phone 15")
        with pytest.raises(StaleResult):
            p.apply(["pixel 9", "phone 15"])
        assert not ws.dirty
        ws.expect("other", contains="other-a")
        with pytest.raises(StaleResult):
            p.apply("pixel 9")

    def test_review(self, tmp_path):
        ws, p = demo()
        assert not p.passed
        target = tmp_path / "selection.json"
        target.write_text('{"review":"other","queries":[]}')
        with pytest.raises(StaleResult):
            p.apply_file(target)
        assert not ws.dirty
        assert "PCA" in p.map(tmp_path / "map.html", method="pca").read_text(
            encoding="utf8"
        )

    def test_escape(self, tmp_path):
        def fn(q):
            rows = retrieve(q)
            rows[0]["title"] = "</script><script>alert(0)</script>"
            return rows

        _, p = demo(fn)
        assert p.proposals and "<script>alert" not in p.map(
            tmp_path / "m.html"
        ).read_text(encoding="utf8")

    def test_refine(self):
        _, p = demo(refine=lambda q, t: [0, 1, 2])
        assert p.proposals[0].rank == 3
        with pytest.raises(ValueError):
            demo(refine=lambda q, t: [0])
        with pytest.raises(ValueError):
            demo(verify=lambda *a: "yes")
        with pytest.raises(ValueError):
            demo(verify=cross_encoder(lambda q, t: [float("nan")] * len(t)))

    def test_protect(self):
        ws, _ = demo()
        ws.expect("phone 15", contains="phone 15-a")
        assert not ws.generalize(
            ["phone 15"], score=scores, background=["unrelated 7"]
        ).proposals
        assert ws.generalize("q").proposals == ws.generalize(["q"]).proposals
        with pytest.raises(ValueError):
            ws.generalize(["other"], sources=["unknown"])

    @pytest.mark.parametrize(
        "votes,expected",
        [
            (["A", "B"], "pass"),
            (["B", "A"], "reject"),
            (["A", "A"], "review"),
            (["bad", "B"], "review"),
        ],
    )
    def test_llm(self, votes, expected):
        from searchfix import llm_judge

        prompts = []

        def complete(prompt):
            prompts.append(json.loads(prompt.splitlines()[-1]))
            return votes.pop(0)

        assert llm_judge(complete)("q", "phone", ["case"]) == expected
        assert prompts[0]["A"] == prompts[1]["B"] == "phone"

    def test_live(self):
        calls = []

        def fn(q):
            calls.append(q)
            return retrieve(q)

        ws, review = demo(fn, verify=cross_encoder(judge))
        assert review.live("pixel 9").ids[0].endswith("-a")
        assert review.live("pixel 11").ids[0].endswith("-b")
        assert calls.count("pixel 11") == 1 and len(ws.rules) == 1
        ws.undo()
        with pytest.raises(StaleResult):
            review.live("pixel 12")
        ws, p = demo()
        with pytest.raises(ValueError):
            p.live("pixel 12")
        ws, p = demo(verify=lambda *args: "review")
        assert p.live("pixel 12").ids[0].endswith("-a")


class TestPreview:
    def test_flow(self, tmp_path):
        ws = SearchFix.from_pretrained(
            lambda q: apple_results(),
            watch=["apple phone", "apple fruit", "apple phone new"],
        )
        ws.prefer("apple", positive="b", negative="a")
        report = ws.preview()
        assert [r.decision for r in report.rows] == ["draft", "apply", "hold", "apply"]
        assert ws("apple phone").ids == ("a", "b")
        assert "hold" in report._repr_html_()
        with pytest.raises(ValueError):
            report.apply("apple fruit")
        assert report.apply() == 2
        assert ws("apple phone").ids == ("b", "a")
        ws.exclude("apple phone new")
        assert ws.preview(["apple phone new"]).rows[-1].decision == "excluded"
        with pytest.raises(Conflict):
            ws.rollback()
        first = ws.commit("Fix apple")
        ws.save(tmp_path / "a")
        loaded = SearchFix.load(tmp_path / "a", lambda q: apple_results())
        assert loaded.preview(["apple phone new"]).rows[-1].decision == "excluded"
        loaded.rollback()
        assert loaded("apple").ids == ("a", "b")
        loaded.rollback(first)
        assert loaded("apple phone").ids == ("b", "a")
        assert loaded.diff("apple", before="raw").moves

    def test_stale_atomic(self):
        data = {
            q: apple_results() for q in ["apple", "apple phone", "apple phone black"]
        }
        ws = SearchFix.from_pretrained(data.__getitem__, watch=list(data))
        ws.prefer("apple", positive="b", negative="a")
        plan = ws.preview()
        data["apple phone black"][0]["title"] = "changed"
        with pytest.raises(StaleResult):
            plan.apply()
        assert len(ws.rules) == 1
        ws.expect("apple phone", contains="a")
        with pytest.raises(StaleResult):
            plan.apply()
        assert ws.preview().rows[1].decision == "protected"

    def test_judge(self):
        ws = SearchFix.from_pretrained(lambda q: apple_results())
        ws.prefer("apple", positive="b", negative="a")
        with pytest.raises(ValueError):
            ws.preview(["mobile"], judge=lambda *args: float("nan"))
        ws.auto_apply(["mobile"], judge=lambda q, d, title: int(d == "b"))
        assert ws("mobile").ids[0] == "b"
        assert ws("other").ids[0] == "a"

    def test_stale_source_and_failed_preview(self):
        data = {q: apple_results() for q in ["apple", "apple phone"]}
        ws = SearchFix.from_pretrained(data.__getitem__, watch=list(data))
        ws.prefer("apple", positive="b", negative="a")
        plan = ws.preview()
        data["apple"].pop()
        with pytest.raises(StaleResult):
            plan.apply()
        with pytest.raises(Conflict):
            ws.auto_apply()
        assert len(ws.rules) == 1


class TestEvaluation:
    def test_independent_judge_and_exclusion(self):
        def get(q):
            return [dict(id=q + s, title=s) for s in ["pad", "mouse"]]

        ws = SearchFix.from_pretrained(get, watch=["new"])
        for i in range(5):
            ws.prefer(str(i), positive=f"{i}mouse", negative=f"{i}pad")

        def judge(q, d, t):
            return float(t == "mouse")

        assert ws.preview(strategy="validated", judge=judge).apply() == 1
        assert ws("new").ids[0] == "newmouse"
        ws.exclude("new")
        assert ws.preview(strategy="validated", judge=judge).apply() == 0
        assert ws("new").ids[0] == "newpad"
        with pytest.raises(ValueError):
            ws.preview(strategy="validated")

    def test_transfer_guard(self):
        data = {
            "blue mouse": [dict(id="a", title="pad"), dict(id="b", title="blue mouse")],
            "blue mouse pro": [
                dict(id="x", title="pad"),
                dict(id="y", title="blue mouse pro"),
            ],
        }
        ws = SearchFix.from_pretrained(data.__getitem__, watch=["blue mouse pro"])
        ws.prefer("blue mouse", positive="b", negative="a")
        plan = ws.preview(strategy="contrast")
        assert plan.rows[-1].decision == "apply"
        data["blue mouse"][1]["title"] = "changed"
        with pytest.raises(StaleResult):
            plan.apply()

    @pytest.mark.integration
    def test_nearest_budget(self):
        app = SearchFix.from_pretrained(
            lambda q: [dict(id="a", title="case"), dict(id="b", title="phone")]
        )
        for q in ("banana", "phone", "phone sale"):
            app.prefer(q, positive="b", negative="a")
        report = app.preview(
            ["phone sale today"],
            budget=2,
            strategy="validated",
            judge=lambda q, d, t: float(t == "phone"),
        )
        assert {r.query for r in report._neighbors("phone sale today")} == {
            "phone sale",
            "phone",
        }
        assert report.apply() == 1


def provider(q):
    rows = retrieve(q)
    if q.startswith("bg"):
        rows[1]["title"] = "unrelated"
    return rows


def fit(reverse=False, **kw):
    w = SearchFix.from_pretrained(provider)
    snap = w("phone 15")
    w.fix(snap, prefer=1 if reverse else 2, over=2 if reverse else 1)
    return w.compile(
        policy="feedback", background=["bg1", "bg2", "bg3"], score="score", **kw
    )


class TestFeedback:
    def test_label_reversal(self):
        a = fit()
        b = fit(True)
        assert a("phone 16").ids[0] == "phone 16-b"
        assert b("phone 16").ids[0] == "phone 16-a"
        assert a("phone 15").ids[0] == "phone 15-b"
        np.testing.assert_allclose(
            a.contributions()[0]["vote"], -np.array(b.contributions()[0]["vote"])
        )
        assert a.contributions()[0]["references"] == 3

    def test_placebo(self):
        bg = np.array([[1, 1, 0], [2, 3, 0], [2, -1, 0], [2, 7, 0]], float)
        np.testing.assert_allclose(rank_vote(bg, bg).mean(0), 0, atol=1e-12)
        np.testing.assert_allclose(rank_vote(bg, bg), -rank_vote(-bg, -bg))

    def test_neutral(self):
        w = SearchFix.from_pretrained(provider)
        m = w.compile(policy="feedback", background=["bg1", "bg2"])
        assert m("phone 16").ids == m("phone 16").raw
        assert m.shortlist(["phone 16"], 1) == ()
        w.fix(w("phone 15"), prefer=2, over=1)
        for bg in (None, ["bg1"], ["bg1", "bg1"]):
            with pytest.raises(ValueError):
                w.compile(policy="feedback", background=bg)

    @pytest.mark.parametrize("policy", ["feedback", "percentile"])
    def test_roundtrip(self, policy, tmp_path):
        w = SearchFix.from_pretrained(provider)
        w.fix(w("phone 15"), prefer=2, over=1)
        m = w.compile(policy=policy, score="score", background=["bg1", "bg2"])
        path = tmp_path / "model.json"
        m.save(path)
        n = SearchModel.load(path, provider)
        assert n.contributions() == m.contributions()
        assert "bg1" not in path.read_text()
        assert n("phone 16").ids == m("phone 16").ids
        assert n.shortlist(["phone 16", "phone 17"], 1) == m.shortlist(
            ["phone 16", "phone 17"], 1
        )
        assert (
            n.edit_scopes({n.edits[0]["id"]: dict(exclude=["phone 16"])})(
                "phone 16"
            ).ids
            == n("phone 16").raw
        )
        assert json.loads(path.read_text())["version"] == m.version


def compile_model(fn):
    ws = SearchFix.from_pretrained(retrieve)
    ws.fix(ws("phone 15"), prefer=2, over=1)
    return ws.compile(
        policy="reason", reasoner=fn, score="score", background=["bg1", "bg2"]
    )


class TestExtraction:
    def test_once(self, tmp_path):
        prompts = []

        def complete(prompt):
            prompts.append(prompt)
            return '{"code":"R"}'

        cache = {}
        m = compile_model(reason_extractor(complete, cache=cache))
        assert m.reasons()[0]["supported"]
        assert (
            compile_model(reason_extractor(complete, cache=cache)).version == m.version
        )
        path = tmp_path / "model.json"
        m.save(path)
        loaded = SearchModel.load(path, retrieve)
        assert loaded.reasons() == m.reasons()
        assert loaded("phone 16").ids == m("phone 16").ids
        assert loaded("phone 15").ids[0] == "phone 15-b"
        assert len(prompts) == 1

    def test_requested_accessory(self):
        ts = ["Pixel case", "Pixel"]
        assert features("Pixel", ts, [0, 0])[:, 0].tolist() == [-1, 0]
        assert features("Pixel case", ts, [0, 0])[:, 0].tolist() == [0, 0]
        assert features("Pixel 케이스", ts, [0, 0])[:, 0].tolist() == [0, 0]

    def test_abstention(self):
        a = compile_model(lambda *args: "U")
        b = compile_model(lambda *args: "X")
        assert not a.reasons()[0]["supported"]
        assert not b.reasons()[0]["supported"]
        assert a.explain("phone 16") == b.explain("phone 16")

    @pytest.mark.parametrize(
        "raw", ["{}", '{"code":"other"}', '{"code":"N","script":"print(1)"}', "invalid"]
    )
    def test_bad_input(self, raw):
        with pytest.raises(ValueError):
            compile_model(reason_extractor(lambda prompt: raw))


def build(**options):
    w = SearchFix.from_pretrained(region_results)
    w.fix("pixel 8", prefer="phone", over="case")
    return w, w.compile(score="score", minimum=0.55, **options)


class TestScopes:
    def test_scope_and_version(self, tmp_path):
        ws, m = build()
        key = m.edits[0]["id"]
        q = "google smartphone used"
        n = m.edit_scopes(
            {key: dict(include=["google smartphone"], exclude=["pixel 8 cover"])}
        )
        assert n.parent == m.version and m.version != n.version
        assert not m.matches(q) and n.matches(q)
        assert n(q).ids[0] == "phone" and m(q).ids[0] == "case"
        assert n.diff(m, q)[0].moves
        assert n("pixel 8 cover blue").ids == m("pixel 8 cover blue").raw
        ws.discard()
        assert n("pixel 8").ids[0] == "phone"
        path = tmp_path / "m.json"
        n.save(path)
        loaded = SearchModel.load(path, region_results)
        assert loaded.version == n.version
        assert loaded.explain(q) == n.explain(q)
        assert loaded.matches("pixel 8 cover blue") == {}
        assert loaded.shortlist([q, q, "pixel 8"], 1)[0]["query"] == q

    def test_independent(self):
        ws, _ = build()
        ws.fix("pixel 9", prefer="phone", over="case")
        m = ws.compile(minimum=0.9)
        a, b = m.edits
        n = m.edit_scopes({a["id"]: dict(include=["galaxy"])})
        assert list(n.matches("galaxy")) == [a["id"]]
        assert n.edits[1] == b
        assert not n.edit_scopes({a["id"]: dict(strength=0)}).matches("galaxy")
        assert n.edit_scopes({a["id"]: dict(strength=0)})("pixel 8").ids[0] == "phone"
        assert (
            n.suggest_scopes().edits[0]["include"]["galaxy"]
            == n.edits[0]["include"]["galaxy"]
        )

    def test_patch(self, tmp_path):
        _, m = build()
        key = m.edits[0]["id"]
        h = m.map(
            ["</script><script>attack</script>", "phone"],
            tmp_path / "page.html",
            method="pca",
        )
        assert "<script>attack" not in h.read_text(encoding="utf8")
        patch = tmp_path / "edit.json"
        patch.write_text(
            json.dumps(
                dict(
                    version=m.version,
                    changes={key: dict(include=["google smartphone"], reset=True)},
                )
            )
        )
        n = m.apply_map(patch)
        assert n("google smartphone used").ids[0] == "phone"
        with pytest.raises(StaleResult):
            n.apply_map(patch)
        with pytest.raises(ValueError):
            m.edit_scopes({key: dict(include=["a"], exclude=["a"])})
        with pytest.raises(ValueError):
            m.edit_scopes({key: dict(exclude=["pixel 8"])})
        with pytest.raises(ValueError):
            m.edit_scopes({key: dict(minimum=2)})
        assert not m.edits[0]["include"]

    def test_rebind(self, tmp_path):
        def enc(ts):
            return np.ones((len(ts), 3))

        _, m = build(base_id="prod", embed=enc, encoder_id="e")
        path = tmp_path / "model"
        m.save(path)
        with pytest.raises(ValueError):
            SearchModel.load(path, region_results)
        with pytest.raises(ValueError):
            SearchModel.load(
                path,
                region_results,
                base_id="prod",
                embed=lambda ts: -enc(ts),
                encoder_id="e",
            )
        assert (
            SearchModel.load(
                path, region_results, base_id="prod", embed=enc, encoder_id="e"
            ).version
            == m.version
        )
        doc = json.loads(path.read_text())
        doc["model"]["config"]["strength"] = 0
        path.write_text(json.dumps(doc))
        with pytest.raises(ValueError):
            SearchModel.load(
                path, region_results, base_id="prod", embed=enc, encoder_id="e"
            )

    @pytest.mark.parametrize("policy", ["local", "balanced", "evidence"])
    def test_verifier(self, policy):
        _, m = build(policy=policy, verify=lambda *args: "reject", verifier_id="gate")
        q = "google smartphone"
        n = m.edit_scopes({m.edits[0]["id"]: dict(include=[q])})
        assert n(q).ids == n(q).raw
        assert n("pixel 8").ids[0] == "phone"

    def test_default_protect(self):
        ws, m = build(policy="evidence")
        ws.expect("google smartphone", contains="case", top_k=1)
        n = ws.compile(policy="evidence", minimum=0, score="score")
        assert n.explain("google smartphone")["reason"] == "protected"
        assert m.explain("unrelated word")["reason"] == "outside"
        with pytest.raises(ValueError):
            ws.compile(top_only=False, verify=lambda *a: "pass", verifier_id="x")


b = Batch.arrays(["a", "b", "c"], [0.90, 0.88, 0.60])

titles = ["case", "phone 15", "clock"]

q = "phone 15"

cs = [0.3, 0.9, 0.1]


class TestRanking:
    def test_roundtrip_and_removal(self, tmp_path):
        t = Transfer().observe(b, q, ["x", "x", "x"])
        t.prefer("one", b, q, titles, "b", "a", cs)
        assert t.explain()["coverage"] > 0
        path = tmp_path / "transfer.json"
        t.save(path)
        t2 = Transfer.load(path)
        assert t2.explain() == Transfer.loads(t.dumps()).explain()
        assert t2.explain() == t.explain()
        t2.remove("one")
        assert not t2.edits and not t2.weights.any()
        assert t2.rerank(b, q, titles, cs, mode="transfer_only").ids == list(b.ids)
        with pytest.raises(ValueError):
            t.observe(b, q, titles)
        with pytest.raises(ValueError):
            t2.prefer("bad", b, q, titles, "a", "b")

    @pytest.mark.parametrize("seed", range(15))
    def test_relative_order(self, seed):
        r = np.random.default_rng(seed)
        s = r.random(20)
        d = r.random(20)
        a = np.argsort(-s)
        z = np.argsort(-promote(s, d))
        assert list(z[1:]) == [i for i in a if i != z[0]]
        assert z[0] in a[:5]

    def test_budget(self):
        seen = []

        def model(q, ts):
            seen.extend(ts)
            return list(range(len(ts)))

        out = rerank_budget(b, q, titles, cs, model, k=2, mode="fixed")
        assert len(seen) == 2 and sorted(out.ids) == sorted(b.ids)
        assert guarded(b, q, titles, cs, scale=2).ids[0] == "b"
        with pytest.raises(ValueError):
            rerank_budget(b, q, titles, cs, lambda q, t: [])
        with pytest.raises(ValueError):
            Transfer().rerank(b, q, titles, [1, 2, 3])
