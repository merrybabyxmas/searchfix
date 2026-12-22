"""Individual and collaborative profiles, scope selection and routing."""

import json

import numpy as np
import pytest
from helpers import apple_results

from searchfix import (
    CollaborativeProfile,
    CollaborativeSpace,
    IndividualProfile,
    IndividualSpace,
    PersonalProfile,
    SearchFix,
    StaleResult,
)
from searchfix.generalize.scopes import unit
from searchfix.personalize.features import (
    contrasts,
    project,
    residualize,
    transfer_vectors,
)
from searchfix.personalize.ranking import evidence, protected_scores
from searchfix.personalize.routing import gate, route


def sample(titles=True):
    return IndividualSpace.fit(
        list("abcd"),
        [1, 1, 2, 2],
        [[1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1]],
        version="v1",
        titles=["tea mint", "tea lime", "gum mint", "gum lime"] if titles else None,
    )


class TestIndividual:
    @pytest.mark.integration
    @pytest.mark.parametrize("use_titles", [True, False])
    def test_private_profiles(self, tmp_path, use_titles):
        x = sample(use_titles)
        p = x.profile().prefer("a", "b")
        q = x.profile(["b"])
        f = tmp_path / "space.npz"
        g = tmp_path / "alice.json"
        x.save(f)
        p.save(g)
        restored = IndividualProfile.load(g, IndividualSpace.load(f))
        rows = [dict(id=i, score=0) for i in "dce"]
        assert restored.rerank(rows) == p.rerank(rows)
        calls = []

        def fetch(query, k):
            calls.append((query, k))
            return rows

        assert restored.search("gum", fetch)[0]["id"] == "c"
        assert calls == [("gum", 256)]
        assert q.search("gum", fetch)[0]["id"] == "d"
        assert x.profile().search("gum", fetch)[0]["id"] == "d"
        assert p.search("gum", fetch, strength=0)[0]["id"] == "d"
        assert p.rerank([]) == []
        with pytest.raises(ValueError):
            CollaborativeSpace.load(f)
        with pytest.raises(ValueError):
            IndividualProfile.load(g, sample(not use_titles))
        with pytest.raises(ValueError):
            p.rerank([dict(id="a", score=np.nan)])
        assert p.count == 1

    def test_matrix_equivalence(self):
        rng = np.random.default_rng(12)
        r = contrasts(rng.normal(size=(18, 5)), np.repeat(np.arange(6), 3))
        x = project(r)
        brute = unit(unit(r) @ unit(r).T)
        np.testing.assert_allclose(x @ x.T, brute @ brute.T, atol=1e-7)
        assert np.isfinite(project(np.zeros_like(r))).all()
        with pytest.raises(ValueError):
            project(r, rank=-1)
        with pytest.raises(ValueError):
            contrasts(r, [1])

    @pytest.mark.integration
    def test_sparse_batch_matches(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        from searchfix.personalize.ranking import standard

        rng = np.random.default_rng(10)
        names = [
            "fresh apple",
            "apple green",
            "sea fruit",
            "salty mix",
            "small soda",
            "soda fruit",
        ]
        x = IndividualSpace.fit(
            list("abcdef"),
            [1, 1, 1, 2, 2, 2],
            rng.normal(size=(6, 4)),
            version="2",
            titles=names,
        )
        p = x.profile(["a", "b", "c"])
        words = TfidfVectorizer(dtype=np.float32).fit_transform(names).toarray()
        lex = words[3:] @ words[:3].sum(0)
        z = x.vectors[3:] @ x.vectors[:3].mean(0)
        ref = standard(2 * standard(z) + standard(lex)) * np.sqrt(3 / 20)
        rows = p.rerank([dict(id=i, score=1) for i in "def"])
        np.testing.assert_allclose(
            [row["preference_delta"] for row in sorted(rows, key=lambda d: d["id"])],
            ref,
            atol=1e-5,
        )


@pytest.mark.integration
class TestCollaborative:
    def test_projection(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(30, 6))
        a = np.repeat([0, 1], 15)
        b = rng.normal(size=(30, 2))
        weight = rng.uniform(size=30)
        y = residualize(x, a, weight, b)
        for k in [0, 1]:
            i = a == k
            np.testing.assert_allclose(
                np.column_stack([np.ones(sum(i)), b[i]]).T @ (weight[i, None] * y[i]),
                0,
                atol=1e-12,
            )
        weight[a == 1] = 0
        pred = transfer_vectors(x, a, weight, y)
        y[a == 1] = 99
        np.testing.assert_allclose(pred, transfer_vectors(x, a, weight, y))

    def test_shared_fit(self):
        ids = list("abcdefgh")
        g = [0] * 4 + [1] * 4
        events = [(u, k) for u in range(30) for k in ("ae" if u % 2 else "bf")]
        space = CollaborativeSpace.fit(
            ids, g, events, relevance=np.zeros(8), version="v1", rank=1
        )
        assert space.vectors[0] @ space.vectors[4] > 0
        assert space.vectors[0] @ space.vectors[5] < 0
        assert not space.vectors[7].any()

    def test_user_roundtrip_and_isolation(self, tmp_path):
        space = CollaborativeSpace(
            ["a", "b", "x", "y"], [[1], [-1], [1], [-1]], version="v1"
        )
        p = space.profile(["a"]).prefer("a", "b")
        other = space.profile(["b"])
        rows = [dict(id=k, score=0) for k in ["y", "x", "missing"]]
        calls = []

        def retrieve(q, k):
            calls.append((q, k))
            return rows

        f = tmp_path / "p.json"
        model = tmp_path / "model.npz"
        p.save(f)
        space.save(model)
        copy = CollaborativeProfile.load(f, CollaborativeSpace.load(model))
        res = copy.search("new", retrieve)
        assert calls == [("new", 64)] and res[0]["id"] == "x"
        assert res[1]["preference_delta"] == 0 and "personal_score" not in rows[0]
        assert other.search("new", retrieve)[0]["id"] == "y"
        assert space.profile().search("new", retrieve)[0]["id"] == "y"
        with pytest.raises(ValueError):
            CollaborativeProfile.load(f, CollaborativeSpace(["a"], [[0]], version="v2"))
        with pytest.raises(ValueError):
            p.prefer("a", "a")
        assert p.count == 2

    def test_bulk_unseen_group(self):
        g = np.repeat([0, 1, 2], 2)
        users = np.repeat(np.arange(20), 2)
        items = np.tile([0, 2, 1, 3], 10)
        features = np.tile([[1.0, 0.0], [0.0, 1.0]], (3, 1))
        space = CollaborativeSpace.from_catalog(
            list("abcdef"),
            g,
            users,
            items,
            relevance=np.zeros(6),
            version="test",
            rank=1,
            embeddings=features,
        )
        assert space.vectors[0] @ space.vectors[4] > 0
        assert space.vectors[0] @ space.vectors[5] < 0


def space():
    return IndividualSpace(
        list("abcdefgh"),
        [[1, 0], [1, 0], [0, 1], [0, 1], [1, 0], [-1, 0], [0, 1], [0, -1]],
        version="test",
    )


def embed(qs):
    vectors = {"tea": [1, 0], "gum": [0, 1], "chewing gum": [0.02, 1], "oil": [-1, 0]}
    return np.array([vectors[q] for q in qs])


class TestProfile:
    def test_disjoint_and_one_call(self):
        p = space().personal_profile()
        keys = [p.like(k) for k in "abcd"]
        calls = []

        def get(q, k):
            calls.append(q)
            return [dict(id=i, score=0) for i in ("fe" if q == "one" else "hg")]

        for q, first, active in [("one", "e", keys[:2]), ("two", "g", keys[2:])]:
            result, trace = p.search(q, get, k=2, explain=True)
            assert result[0]["id"] == first
            assert [k for k, r in trace["edits"].items() if r["applied"]] == active
        assert calls == ["one", "two"]
        p.disable(keys[0])
        assert p.search("one", get, explain=True)[1]["abstained"]
        p.enable(keys[0])
        assert p.search("one", get)[0]["id"] == "e"
        p.remove(keys[0])
        assert p.search("one", get)[0]["id"] == "f"

    def test_map_and_snapshot(self, tmp_path):
        p = space().personal_profile(embed=embed, encoder_id="test")
        key = p.prefer("a", "f", source="tea", minimum=0.8)
        rows = [dict(id=k, score=0) for k in "fe"]

        def first(p, q):
            return p.rerank(q, rows)[0]["id"]

        assert first(p, "tea") == "e" and first(p, "gum") == "f"
        path = p.map(["gum", "oil"], tmp_path / "scope.html", method="pca")
        assert "자동 판단 후보" in path.read_text()
        patch = tmp_path / "changes.json"
        patch.write_text(
            json.dumps(
                dict(
                    version=p.version,
                    changes={key: dict(include=["gum"], exclude=["oil"])},
                )
            )
        )
        q = p.apply_map(patch)
        assert first(q, "gum") == "e" and first(q, "oil") == "f"
        assert first(p, "gum") == "f"
        with pytest.raises(StaleResult):
            q.apply_map(patch)
        path = tmp_path / "v.json"
        q.save(path)
        restored = PersonalProfile.load(path, space(), embed=embed, encoder_id="test")
        assert q.version == restored.version
        assert first(restored, "gum") == "e"
        with pytest.raises(ValueError):
            PersonalProfile.load(path, space())
        with pytest.raises(ValueError):
            q.edit_scopes({key: dict(exclude=["tea"])})
        q.like("b", source="tea", minimum=0.8)
        assert first(q, "chewing gum") == "f"
        q = q.edit_scopes({q.edits[-1]["id"]: dict(include=["gum"])})
        assert first(q, "chewing gum") == "e"

    def test_empty_conflict_and_invalid(self):
        p = space().personal_profile()
        assert p.rerank("x", [], explain=True)[1]["abstained"]
        key = p.like("a")
        with pytest.raises(ValueError):
            p.like("a")
        with pytest.raises(ValueError):
            p.edit_scopes({key: dict(exclude=["x"])})
        p.like("f")
        rows = [dict(id=k, score=0) for k in "fe"]
        assert p.rerank("x", rows, explain=True)[1]["abstained"]
        with pytest.raises(ValueError):
            p.search("q", None, k=0)
        with pytest.raises(ValueError):
            space().personal_profile(policy="unknown")

    def test_cap_and_batch(self):
        p = space().personal_profile(policy="conservative")
        p.like("a")
        p.like("b")
        rows = [dict(id=k, score=0.0) for k in "fhge"]
        hits, trace = p.rerank("q", rows, k=2, explain=True)
        assert trace["reserved"] == 1 and {r["id"] for r in hits} == {"f", "e"}
        assert all("personal_score" not in r for r in rows)
        rng = np.random.default_rng(815)
        x = rng.normal(size=(3, 7, 16))
        y = rng.random(x.shape)
        for a, b in zip(
            route(x, y),
            zip(*(route(u, v) for u, v in zip(x, y, strict=True)), strict=True),
            strict=True,
        ):
            np.testing.assert_allclose(a, np.array(b))

    def test_constant_gain(self, tmp_path):
        p = space().personal_profile(policy="constant")
        for key in "ab":
            p.like(key)
        p.save(tmp_path / "profile.json")
        restored = PersonalProfile.load(tmp_path / "profile.json", space())
        hits = restored.rerank("one", [dict(id=i, score=0) for i in "fe"], k=2)
        assert hits[0]["preference_delta"] == pytest.approx(1)


def _reference_acceptance(base, delta, keep, k, agreement):
    """Independent vectorized reference for the serving decision."""
    w = 1 / np.log2(2 + np.arange(k))
    w /= w.sum()
    total = base + delta
    ix = np.argsort(-protected_scores(total, keep), kind="stable", axis=-1)[..., :k]
    ix.sort(axis=-1)
    idx = np.argsort(-np.take_along_axis(total, ix, -1), axis=-1, kind="stable")
    sel = np.take_along_axis(ix, idx, -1)
    gain = ((np.take_along_axis(delta, sel, -1) - delta[..., :k]) * w).sum(
        -1
    ) * np.clip(0.5 + agreement, 0, 1)
    loss = ((base[:k] - base[sel]) * w).sum(-1)
    return (
        gain - np.maximum(loss, 0) - 0.05 * ((sel != np.arange(k)) * w).sum(-1) > 1e-8
    )


class TestRouting:
    def test_match_batch(self):
        rng = np.random.default_rng(234)
        for m in [5, 10, 15, 20]:
            b = -np.sort(rng.normal(size=32))
            d = rng.normal(size=(40, m, 32))
            lexical = rng.uniform(-1, 1, d.shape)
            agreement = rng.uniform(-0.5, 1, 40)
            keep = rng.integers(0, 10, 40)
            center = rng.normal(size=32)
            v = evidence(d, lexical, center)
            expected = []
            for j in range(len(d)):
                np.testing.assert_allclose(v[j], evidence(d[j], lexical[j], center))
                expected.append(gate(b, v[j], keep[j], 10, agreement[j])["accepted"])
            assert _reference_acceptance(b, v, keep, 10, agreement).tolist() == expected

    @pytest.mark.parametrize(
        "policy", ["adaptive", "tiered", "shield", "protected", "taper"]
    )
    def test_profile(self, policy, tmp_path):
        space = IndividualSpace(
            list("abxy"), [[1.0, 0], [1.0, 0], [-1.0, 0], [1.0, 0]], version="s"
        )
        user = space.personal_profile(policy=policy)
        rows = [dict(id=d, score=0) for d in "xy"]
        assert user.rerank("q", rows)[0]["id"] == "x"
        for d in "ab":
            user.like(d)
        user.save(tmp_path / "u")
        p = PersonalProfile.load(tmp_path / "u", space)
        assert p.rerank("q", rows)[0]["id"] == ("x" if policy == "protected" else "y")
        assert p.rerank("q", rows, strength=1.0) == user.rerank("q", rows)
        assert p.rerank("q", rows, strength=0)[0]["id"] == "x"
        assert p.rerank("q", []) == []

    def test_protected_selection_matches_reference_with_ties(self):
        from searchfix.personalize.ranking import top_indices

        scores = np.array([1, 2, 2, 0, 3, 3], dtype=float)
        for k in range(1, len(scores) + 1):
            for keep in range(k + 1):
                members = (
                    list(range(keep))
                    + sorted(range(keep, len(scores)), key=lambda i: -scores[i])[
                        : k - keep
                    ]
                )
                expected = sorted(members, key=lambda i: (-scores[i], i))
                assert top_indices(scores, keep, k).tolist() == expected


class TestGate:
    def test_profile_gate(self):
        p = IndividualSpace(
            list("abcd"), [[-1, 0], [1, 0], [1, 0], [1, 0]], version="test"
        ).personal_profile(policy="auto")
        p.like("c")
        p.like("d")
        data = apple_results()
        calls = []
        ws = SearchFix.from_pretrained(lambda q: calls.append(q) or data)
        hits, trace = ws.personalize("apple", p, explain=True)
        assert (
            hits[0]["id"] == "b" and trace["decision"]["accepted"] and len(calls) == 1
        )
        data[0]["score"] = 10
        hits, trace = ws.personalize("apple", p, explain=True)
        assert hits[0]["id"] == "a" and trace["abstained"]
        data[0]["score"] = 0
        ws.prefer("apple", positive="a", negative="b")
        assert ws.personalize("apple", p)[0]["id"] == "a"

    def test_gate_rejects_costly_change(self):

        scores = np.array([1.0, 0.0, -1.0])
        trace = gate(scores, np.array([0.0, 1.1, 0.0]), 0, 2, 0.0)
        assert trace["risk"] > trace["gain"] > 0 and not trace["accepted"]
