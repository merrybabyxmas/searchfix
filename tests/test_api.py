"""Public API, command line and executable documentation."""

import json
import re
from pathlib import Path

import pytest
from helpers import WATCH, catalog, pens, retrieve

from searchfix import (
    PersonalProfile,
    SearchFix,
    Workspace,
)
from searchfix.cli import main


def test_rules_and_reload(tmp_path):
    s = SearchFix(engine=retrieve, watch=WATCH)
    assert isinstance(s, Workspace)
    s.prefer("pixel 8", positive="device", negative="case", generalize=True)
    assert s(WATCH[0]).ids[0] == "device" and s(WATCH[1]).ids[0] == "case"
    s.commit("phone")
    path = tmp_path / "rules.sfix"
    s.save(path)
    fresh = SearchFix.load(path, engine=retrieve)
    assert fresh.watch == tuple(WATCH) and fresh.head == s.head
    fresh.rollback()
    assert fresh(WATCH[0]).ids[0] == "case"


def test_transaction():
    def fetch(q):
        if q == "broken":
            raise RuntimeError
        return retrieve(q)

    s = SearchFix(fetch, watch=["broken"])
    with pytest.raises(RuntimeError):
        s.prefer("pixel 8", positive="device", negative="case", generalize=True)
    assert not s.rules


@pytest.mark.parametrize(
    "mode,policy", [("auto", "tiered"), ("safe", "taper"), ("aggressive", "adaptive")]
)
def test_private(tmp_path, mode, policy):
    s = SearchFix(pens, catalog=catalog(), mode=mode)
    me = s.user("private-name")
    assert isinstance(me.profile, PersonalProfile)
    event = me.dislike("blue")
    me.like("red")
    assert s.user("other")("pen", k=2)[0]["id"] == "b"
    s.prefer("special", positive="a", negative="b")
    path = tmp_path / "private.sfix"
    s.save(path)
    fresh = SearchFix.load(path, pens)
    assert fresh.dirty and fresh.mode == mode
    u = fresh.user("private-name")
    assert u.profile._data["policy"] == policy
    assert u("pen", k=2) == me("pen", k=2)
    if mode != "safe":
        assert u("pen", k=2)[0]["id"] == "a"
    u.remove(event)
    assert len(u.profile.edits) == 1
    public = tmp_path / "rules.json"
    fresh.save(public)
    assert "private-name" not in public.read_text()
    with pytest.raises(ValueError):
        SearchFix.load(public, pens).user("other")


def test_negative_and_one_request():
    calls = []

    def fetch(q):
        calls.append(q)
        return pens(q)

    s = SearchFix(fetch, catalog=catalog(), mode="aggressive")
    me = s.user("test")
    e = me.dislike("blue")
    assert me("pen", k=2)[0]["id"] == "a"
    assert calls == ["pen"]
    me.remove(e)
    assert me("pen", k=2)[0]["id"] == "b"
    me.prefer("red", "blue")
    assert me("pen", k=2)[0]["id"] == "a"


def test_invalid():
    with pytest.raises(ValueError):
        SearchFix(pens, mode="typo")
    with pytest.raises(TypeError):
        SearchFix(pens, engine=pens)
    with pytest.raises(ValueError):
        SearchFix(pens).prefer("q", positive="a", negative="b", generalize=True)


def test_public_imports():
    import searchfix

    expected = set(
        """
        SearchFix Workspace IndividualSpace Conflict StaleResult Batch Edit Result
        PairEditor PersonalProfile IndividualProfile SearchModel cross_encoder llm_judge
        EditableEncoder SubspaceEncoder CollaborativeProfile CollaborativeSpace OnePassRanker
        PairEncoder Transfer guarded reason_extractor rerank_budget
    """.split()
    )
    assert expected == set(searchfix.__all__)
    for name in expected:
        assert getattr(searchfix, name) is not None


def test_editor_imports_only_required_modules():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from searchfix import SearchFix
editor = SearchFix(lambda q: [])
assert "searchfix.personalize.model" not in sys.modules
assert "searchfix.studio.server" not in sys.modules
from searchfix import IndividualSpace
catalog = IndividualSpace(["a", "b"], [[1, 0], [0, 1]], version="1")
SearchFix(lambda q: [], catalog=catalog).user("alex").like("a")
for module in ("generalize.model", "generalize.transfer", "update_model.encoder", "generalize.extraction", "update_model.subspace", "update_model.ranking"):
    assert "searchfix." + module not in sys.modules, module
""",
        ],
        check=True,
    )


def test_personal_event_lifecycle(tmp_path):
    search = SearchFix(pens, catalog=catalog())
    user = search.user("alex")
    event = user.prefer(positive="red", negative="blue")
    user.disable(event)
    assert not user.profile.edits[0]["enabled"]
    path = tmp_path / "profile.sfix"
    search.save(path)
    fresh = SearchFix.load(path, pens).user("alex")
    fresh.enable(event)
    assert fresh.profile.edits[0]["enabled"]
    fresh.remove(event)
    assert not fresh.profile.edits


def test_cli(tmp_path, monkeypatch, capsys):
    path = tmp_path / "db.json"
    provider = tmp_path / "myprovider.py"
    provider.write_text("def search(q):return ['a','b']")
    monkeypatch.syspath_prepend(str(tmp_path))
    s = SearchFix(lambda q: ["a", "b"])
    s.fix("q", prefer="b", over="a")
    s.save(path)
    call = ["test", str(path), "--provider", "myprovider:search", "--json"]
    assert main(call) == 1
    assert main(call + ["--draft"]) == 0
    s.commit("go")
    s.save(path)
    assert main(call) == 0
    assert main(["log", str(path)]) == 0
    assert main(["diff", *call[1:]]) == 0
    assert main(["audit", *call[1:]]) == 0
    assert main(["test", str(path), "--provider", "no_such_mod:lookup"]) == 2
    payload = json.loads(path.read_text())
    payload["history"][0]["parent"] = "broken"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        SearchFix.load(path, s)


def test_readme_quickstart():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf8")
    assert "pip install searchfix" in readme
    for name in ("01_Fix_Search", "02_Connect_Models", "03_Improve_Ranking"):
        path = f"examples/{name}.ipynb"
        notebook = json.loads((root / path).read_text(encoding="utf8"))
        assert notebook["metadata"]["colab"]["name"] == Path(path).name
        for guide in ("guide_eng.md", "guide_kor.md"):
            assert f"../{path}" in (root / "docs" / guide).read_text(encoding="utf8")
        url = f"https://colab.research.google.com/github/merrybabyxmas/searchfix/blob/main/{path}"
        assert (
            f"[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})"
            in readme
        )


@pytest.mark.integration
class TestWalkthroughs:
    @pytest.mark.parametrize("path", ["docs/guide_eng.md", "docs/guide_kor.md"])
    def test_quickstart(self, path, tmp_path, monkeypatch):
        markdown = (Path(__file__).resolve().parents[1] / path).read_text(
            encoding="utf8"
        )
        blocks = re.findall(r"```python\n(.*?)\n```", markdown, re.S)
        monkeypatch.chdir(tmp_path)
        scope = {}
        for block in blocks:
            exec(compile(block, path, "exec"), scope)
        assert {r.query: r.decision for r in scope["review"].rows} == {
            "iphone 11 pro max": "draft",
            "iphone 11 pro max unlocked": "apply",
            "iphone 11 pro max case": "hold",
        }
        assert (
            scope["search"]("iphone 11 pro max", revision="HEAD").ids[0] == "4334-e-1"
        )
        assert scope["live"]("iphone 11 pro max").ids[0] == "6579-i-1"
        assert (
            main(["test", "edits.json", "--provider", "searchfix.demo:retrieve"]) == 0
        )

    @pytest.mark.parametrize("choice", ["Red", "Blue", "Skip"])
    def test_notebook_choices(self, choice):
        from searchfix.demo import load_products, personal_search

        path = Path(__file__).resolve().parents[1] / "examples/01_Fix_Search.ipynb"
        cells = json.loads(path.read_text(encoding="utf8"))["cells"]
        [cell] = [
            c for c in cells if "personal-choice" in c["metadata"].get("tags", [])
        ]
        products = load_products()
        scope = dict(
            personal_search=personal_search,
            products=products,
            gamepad=choice,
            hat=choice,
            crayon_choice=choice,
        )
        for name in ("controller", "cap", "crayon"):
            scope[name] = tuple(p["id"] for p in products if p["group"] == name + "s")
        exec("".join(cell["source"]), scope)
        user = scope["me"]
        assert len(user.profile.edits) == (0 if choice == "Skip" else 3)
        assert ("Red" if choice == "Red" else "Blue") in user("sneakers")[0]["title"]
