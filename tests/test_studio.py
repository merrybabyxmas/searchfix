"""Studio, demo stories and end-to-end browser interactions."""

import json
from contextlib import contextmanager
from pathlib import Path
from shutil import which
from threading import Thread

import pytest

from searchfix import SearchFix
from searchfix.demo import (
    CASE_ID,
    PHONE_ID,
    SHOP_QUERY,
    SHOP_WATCH,
    load_products,
    render,
    replay,
    retrieve,
    run,
)
from searchfix.demo import server as demo_server


@pytest.fixture(scope="module")
def stories():
    return replay(load_products())


@pytest.mark.integration
class TestDemo:
    @pytest.mark.parametrize(
        "case,old,new",
        [("rag", "2023-11-23", "2026-11-26"), ("shop", "6579-i-1", "4334-e-1")],
    )
    def test_correction(self, stories, case, old, new):
        raw, draft, approved, rollback = stories[case]

        def first(rows):
            return [r["ranking"][0]["id"] for r in rows]

        assert first(raw) == [old] * 3
        assert first(draft) == [new, old, old]
        assert [r["decision"] for r in draft] == ["draft", "apply", "hold"]
        assert first(approved) == [new, new, old]
        assert approved[2] == raw[2]
        assert rollback == raw
        if case == "rag":
            assert new in approved[0]["answer"]
            assert old in approved[2]["answer"]

    def test_profiles(self, stories):
        for count, (mia, leo) in enumerate(stories["personal"]):
            assert len(mia["votes"]) == len(leo["votes"]) == count
            for person in (mia, leo):
                assert all("sneaker" not in title.lower() for title in person["votes"])
            assert leo["ranking"][0]["id"] == "7489-e-4"
            assert mia["ranking"][0]["id"] == ("8685-s-2" if count == 3 else "7489-e-4")
        assert run("personal", 0, load_products()) == stories["personal"][0]

    def test_replay(self, stories):
        assert json.dumps(stories, ensure_ascii=False) in render(stories)
        assert "__DATA__" not in render()
        with pytest.raises(ValueError):
            run("shop", 4, load_products())

    def test_wrong_source(self, tmp_path):
        bad = tmp_path / "test.gz"
        bad.write_bytes(b"incorrect")
        with pytest.raises(ValueError, match="pinned"):
            load_products(bad)


def test_studio_logo_is_bundled():
    from searchfix.assets import resource

    page = resource("templates/studio.html").read_text(encoding="utf8")
    assert 'src="/assets/images/logo_dark.png"' in page
    for name in ("logo.png", "logo_dark.png"):
        assert resource("images/" + name).read_bytes().startswith(b"\x89PNG")


@pytest.fixture(scope="module")
def browser():
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=which("chromium"))
        yield browser
        browser.close()


@contextmanager
def running(http):
    with http:
        thread = Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:
            yield http.url
        finally:
            http.shutdown()
            thread.join()


@pytest.fixture
def page(browser, width):
    page = browser.new_page(viewport={"width": width, "height": 925})
    page.set_default_timeout(8000)
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    yield page
    page.close()
    assert not errors, errors


@pytest.mark.browser
@pytest.mark.parametrize("width", [1180, 390])
@pytest.mark.parametrize("offline", [False, True], ids=["live", "offline"])
def test_demo_browser(page, offline):
    if offline:
        page.goto((Path(__file__).resolve().parents[1] / "docs" / "demo.html").as_uri())
        check_stories(page)
    else:
        with running(demo_server(load_products())) as url:
            page.goto(url)
            check_stories(page)


def check_stories(page):
    for case in ("rag", "shop", "personal"):
        page.click(f'[data-case="{case}"]')
        for i in range(4):
            page.wait_for_selector("#step")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            body = page.inner_text("#results")
            if i == 0:
                first = body.splitlines()[2]
            elif case != "personal":
                if i == 1:
                    assert "Suggested" in body and "Hold" in body
                if i == 2:
                    assert "Updated" in body and "Unchanged" in body
                if i == 3:
                    assert first == body.splitlines()[2]
            elif i == 3:
                top = [
                    s.locator(".row").first.inner_text()
                    for s in page.locator("section").all()
                ]
                assert "Red" in top[0] and "Blue" in top[1]
            if i < 3:
                page.locator("#actions button").nth(
                    i + 1 if case == "personal" else 0
                ).click()


@pytest.mark.browser
@pytest.mark.parametrize("width", [1280, 390])
def test_studio_browser(page, tmp_path, width):
    from searchfix.studio.server import server

    path = tmp_path / "rules.json"
    app = SearchFix.from_pretrained(retrieve, watch=SHOP_WATCH)
    with running(server(app, path)) as url:
        page.set_viewport_size({"width": width, "height": 850})
        page.goto(url)
        assert page.locator("nav img").evaluate(
            "el => el.complete && el.naturalWidth > 0"
        )
        page.fill("#query", SHOP_QUERY)

        def click(selector):
            with page.expect_response("**/edit") as response:
                page.locator(selector).first.click()
            assert response.value.ok, response.value.text()
            page.locator("#status", has_text="Working…").wait_for(state="hidden")
            assert page.locator("#status").get_attribute("class") != "error"

        click("form button")
        source = page.locator("#hits .grip").nth(1).bounding_box()
        target = page.locator("#hits .grip").first.bounding_box()
        page.mouse.move(source["x"] + 8, source["y"] + 12)
        page.mouse.down()
        page.mouse.move(target["x"] + 8, target["y"] + 12, steps=8)
        page.wait_for_selector("#hits .row.slot:first-child")
        assert app(SHOP_QUERY).ids[0] == CASE_ID
        with page.expect_response("**/edit") as response:
            page.mouse.up()
        assert response.value.ok
        page.locator("#status", has_text="Working…").wait_for(state="hidden")
        assert app(SHOP_QUERY).ids[0] == PHONE_ID
        check = page.locator("#review input")
        assert check.is_checked() and page.is_enabled("#apply")
        check.uncheck()
        assert page.is_disabled("#apply")
        check.check()
        click("#apply")
        assert app(SHOP_WATCH[0]).ids[0] == PHONE_ID
        assert page.is_hidden("#apply")
        assert "Added to draft" in page.inner_text("#status")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        click("#commit")
        click("#save")
        assert SearchFix.load(path, retrieve).head == app.head
        click("#rollback")
        assert app(SHOP_QUERY).ids[0] == CASE_ID
        with page.expect_response("**/edit"):
            page.locator("#hits .grip").nth(1).press("ArrowUp")
        page.locator("#status", has_text="Working…").wait_for(state="hidden")
        click("#discard")
        assert not app.dirty


def test_position_moves():
    from searchfix.fix.rules import StaleResult

    app = SearchFix.from_pretrained(lambda q: list("abcdef"))
    target = list("abcdef")
    previous = app("test")
    for src, dst in [(1, 6), (4, 2), (2, 5), (5, 2), (1, 3), (3, 1), (6, 1)]:
        target.insert(dst - 1, target.pop(src - 1))
        app.move(app("test"), rank=src, to=dst)
        assert list(app("test").ids) == target
    with pytest.raises(StaleResult):
        app.move(previous, rank=1, to=2)
    app.discard()
    assert app("test").ids == tuple("abcdef")


@pytest.mark.browser
@pytest.mark.parametrize("width", [1280, 390])
def test_editable_catalog(page, tmp_path, width):
    from searchfix.studio.server import Catalog, server

    path = tmp_path / "desk.json"
    app = SearchFix.from_pretrained(Catalog(load_products()), watch=SHOP_WATCH)
    with running(server(app, path)) as url:
        page.goto(url)
        page.wait_for_selector("#hits .row")
        assert page.locator("#hits .row").count() == len(load_products())
        assert page.locator("#hits").evaluate("x=>x.scrollHeight>x.clientHeight")
        page.click("#add")
        page.fill("#titles", "Test speaker")
        page.set_input_files(
            "#file",
            dict(
                name="sample.csv",
                mimeType="text/csv",
                buffer=b'id,title\nx,"Test, speaker"\ny,Test speaker three',
            ),
        )
        page.click("#insert")
        page.locator("#data").wait_for(state="hidden")
        assert page.locator("#hits .row").count() == len(load_products()) + 3
        page.fill("#query", "speaker")
        page.click("form button")
        page.wait_for_selector("#hits .grip")
        page.locator("#title", has_text="speaker").wait_for()
        before = app("speaker").ids
        with page.expect_response("**/edit"):
            page.locator("#hits .grip").first.press("End")
        assert app("speaker").ids == before[1:] + before[:1]
        page.click("#commit")
        page.locator("#status", has_text="Committed").wait_for()
        page.click("#save")
        page.locator("#status", has_text="Saved").wait_for()
        restored = SearchFix.load(path, Catalog.load(path, []))
        assert restored("speaker").ids == app("speaker").ids


@pytest.mark.browser
@pytest.mark.parametrize("width", [1280, 390])
def test_store_review(page, width, tmp_path):
    from searchfix.studio.server import Catalog, server

    catalog = Catalog(Catalog.sample())
    assert len(catalog.documents) == 5000
    app = SearchFix.from_pretrained(catalog, watch=SHOP_WATCH)
    with running(server(app, tmp_path / "store.json")) as url:
        page.goto(url)

        def wait_for(id, text):
            page.locator("#" + id, has_text=text).wait_for()

        wait_for("size", "5,000")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert page.locator("#watch, #scope").count() == 0
        assert "Exact edits only" not in page.inner_text("body")
        assert "\u00b7" not in page.inner_text("body")
        pending = int(page.inner_text("#pending"))
        assert pending > 5
        page.fill("#queueFind", "trolley backpack")
        page.click("#inbox button")
        wait_for("title", "trolley backpack")
        page.click("#guide button")
        assert page.locator("#hits .found .e").inner_text() == "Exact"
        page.locator("#hits .row b").nth(1).click()
        page.fill("#goRank", "1")
        page.click("#confirmRank")
        wait_for("pending", str(pending - 1))
        assert page.locator("#hits .row").first.locator(".e").is_visible()
        page.click("#compare")
        assert page.locator("#hits .row").first.locator(".c").is_visible()
        page.click("#compare")
        page.click("#discard")
        wait_for("pending", str(pending))
        page.fill("#query", SHOP_QUERY)
        page.click("form button")
        wait_for("title", SHOP_QUERY)
        page.locator("#hits .grip").nth(1).press("ArrowUp")
        wait_for("edits", "1")
        page.fill("#probe", "iphone 11 pro max unlocked renewed")
        page.click("#check")
        wait_for("status", "Checked")
        assert page.locator("[data-probe=true]").get_attribute("data-state") == "apply"
        assert page.is_disabled("#apply")
        page.check("[data-probe=true] input")
        page.click("#apply")
        wait_for("edits", "2")
        assert app("iphone 11 pro max unlocked renewed").ids[0] == PHONE_ID
        assert app(SHOP_WATCH[1]).ids[0] == CASE_ID
        page.click("#commit")
        wait_for("status", "Committed")
        page.click("#save")
        wait_for("status", "Saved")
        path = tmp_path / "store.json"
        saved = SearchFix.load(path, Catalog.load(path, []))
        assert saved(SHOP_QUERY).ids[0] == PHONE_ID


@pytest.mark.browser
@pytest.mark.parametrize("width", [1280, 390])
def test_model_switch_and_preview(page, width, tmp_path, monkeypatch):
    import numpy as np

    from searchfix.studio import models
    from searchfix.studio.server import Catalog, server

    class Probe:
        context_encoder = None

        def encode_pairs(self, pairs):
            return np.array(
                [[float("Unlocked" in t), float("Case" in t), 1.0] for q, t in pairs]
            )

    monkeypatch.chdir(tmp_path)
    catalog = Catalog(load_products())
    base = SearchFix.from_pretrained(catalog, watch=SHOP_WATCH)
    saved = models.local("bm25", catalog.documents, {})
    before = saved(SHOP_QUERY)
    saved.move(before, rank=2, to=1)
    saved.save_pretrained("models/fixed")
    (tmp_path / "models/bad").mkdir()
    (tmp_path / "models/bad/model.json").write_text("{}")
    with running(server(base, tmp_path / "desk.json", pair_encoder=Probe())) as url:
        page.goto(url)
        page.wait_for_selector("#hits .grip")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")

        def search():
            page.fill("#query", SHOP_QUERY)
            page.click("form button")
            page.locator("#title", has_text=SHOP_QUERY).wait_for()

        def choose(k):
            page.click("#engineButton")
            if k.startswith("saved:"):
                page.select_option("#sourceType", "saved")
                page.select_option("#savedModel", k)
            else:
                page.select_option("#engine", k)
            page.click("#useModel")
            page.locator("#chooser").wait_for(state="hidden")

        search()
        page.locator("#hits .grip").nth(1).press("ArrowUp")
        page.wait_for_selector("#modelRows .forecast")
        assert base(SHOP_WATCH[0]).ids[0] == CASE_ID
        assert page.input_value("#policy") == "safe"
        for policy, description in [
            ("adaptive", "more broadly"),
            ("safe", "Limit changes"),
        ]:
            page.select_option("#policy", policy)
            page.locator("#policyHelp", has_text=description).wait_for()
            page.wait_for_selector("#modelRows .forecast")
            assert base(SHOP_WATCH[0]).ids[0] == CASE_ID
        choose("dense")
        search()
        page.locator("#hits .grip").nth(1).press("ArrowUp")
        page.wait_for_selector("#modelRows .forecast")
        choose("saved:fixed")
        search()
        assert page.locator("#hits .row").first.inner_text().find(before.ids[1]) >= 0
        page.click("#engineButton")
        page.select_option("#sourceType", "saved")
        page.select_option("#savedModel", "saved:bad")
        page.click("#useModel")
        page.locator("#loadNote", has_text="Unknown").wait_for()
        page.click("#cancelModel")
        choose("dense")
        search()
        page.wait_for_selector("#modelRows .forecast")
        choose("catalog")
        search()
        page.wait_for_selector("#modelRows .forecast")
        page.click("#discard")
        page.locator("#sampleCount", has_text="0 ").wait_for()
        assert page.locator(".forecast").count() == 0


@pytest.mark.browser
@pytest.mark.parametrize("width", [390])
def test_import_templates(page, width, tmp_path):
    from searchfix.studio.server import Catalog, server

    app = SearchFix.from_pretrained(Catalog(load_products()))
    with running(server(app, tmp_path / "x.json")) as url:
        page.goto(url)
        page.click("#add")
        page.select_option("#format", "JSON")
        rows = json.loads(page.inner_text("#example"))
        assert rows[0]["id"] == "P001"
        page.select_option("#format", "CSV")
        page.set_input_files(
            "#file",
            dict(
                name="products.csv",
                mimeType="text/csv",
                buffer=page.inner_text("#example").encode(),
            ),
        )
        page.select_option("#mode", "replace")
        page.once("dialog", lambda dialog: dialog.accept())
        page.click("#insert")
        page.locator("#data").wait_for(state="hidden")
        assert app._fetch.documents == rows
        page.click("#add")
        page.set_input_files(
            "#file",
            dict(
                name="data.json",
                mimeType="application/json",
                buffer=json.dumps(rows).encode(),
            ),
        )
        page.click("#insert")
        page.locator("#warning", has_text="unique").wait_for()
        assert app._fetch.documents == rows


@pytest.mark.integration
def test_review_metrics_and_logs():
    from searchfix.studio.review_model import (
        decide,
        evaluate,
        import_log,
        metrics,
        priorities,
    )
    from searchfix.studio.server import Catalog

    c = Catalog(load_products())
    a = SearchFix.from_pretrained(c)
    log = "query,product_id,rank,clicked,purchased\n"
    with pytest.raises(ValueError, match="row 2"):
        import_log(log + "q,bad,0,0,0", c.documents)
    events = import_log(log + f"{SHOP_QUERY},{PHONE_ID},2,1,1", c.documents)
    assert priorities(events, a, c)[0]["orders"] == 1
    assert not a.rules
    labels = {PHONE_ID: "e", CASE_ID: "c"}
    c.grades[SHOP_QUERY] = labels
    assert metrics([PHONE_ID, CASE_ID], labels) == (1.0, 1.0)
    assert metrics([PHONE_ID], {}) is None
    ids = list(a(SHOP_QUERY).ids)
    proposal = dict(query=SHOP_QUERY, ids=ids, perm=[1, 0, *range(2, len(ids))])
    for vote in (True, False):
        decide(a, proposal, vote)
        assert a(SHOP_QUERY).ids[0] == (PHONE_ID if vote else CASE_ID)
        assert a.dirty and not priorities(events, a, c)
        with pytest.raises(ValueError):
            decide(a, proposal, vote)
        audit, _ = evaluate(a, c, [], [SHOP_QUERY])
        assert audit["all"]["improved"] == int(vote)
        assert audit["unseen"]["total"] == 0
        a.discard()
    c.grades[SHOP_QUERY] = {PHONE_ID: "c", CASE_ID: "e"}
    audit, _ = evaluate(a, c, [proposal], [SHOP_QUERY])
    assert audit["unseen"]["degraded"] == 1


@pytest.mark.integration
def test_export_verifies_ids_and_preserves_versions(tmp_path, monkeypatch):
    from searchfix.studio.impact import LiveImpact
    from searchfix.studio.models import Selector
    from searchfix.studio.release import publish
    from searchfix.studio.server import Catalog

    monkeypatch.chdir(tmp_path)
    c = Catalog(load_products())
    app = SearchFix.from_pretrained(c)
    app.move(app(SHOP_QUERY), rank=2, to=1)
    worker = LiveImpact(None)
    try:
        _, model, expected = worker.review(app, c, [SHOP_QUERY, *SHOP_WATCH])
        with pytest.raises(ValueError, match="differ"):
            model.save(tmp_path / "wrong", {SHOP_QUERY: []})
        assert not (tmp_path / "wrong").exists()
        with pytest.raises(ValueError):
            publish("../x", model, expected)
        publish("v1", model, expected)
        with pytest.raises(FileExistsError):
            publish("v1", model, expected)
        selector = Selector(app, None, {})
        selector.choices()
        edited, catalog, _ = selector.select("saved:v1", {})
        edited.move(edited(SHOP_WATCH[0]), rank=2, to=1)
        _, new, expected = worker.review(edited, catalog, [SHOP_QUERY, *SHOP_WATCH])
        publish("v2", new, expected)
        assert SearchFix.from_pretrained("models/v1")(SHOP_WATCH[0]).ids[0] == CASE_ID
        assert SearchFix.from_pretrained("models/v2")(SHOP_WATCH[0]).ids[0] == PHONE_ID
    finally:
        worker.close()


@pytest.mark.browser
@pytest.mark.parametrize("width", [1280, 390])
def test_studio_log_and_release(page, width, tmp_path, monkeypatch):
    from searchfix.studio.server import Catalog, server

    monkeypatch.chdir(tmp_path)
    app = SearchFix.from_pretrained(Catalog(load_products()), watch=SHOP_WATCH)
    with running(server(app, path=tmp_path / "desk.json")) as url:
        page.goto(url)
        page.click("#logs")
        page.set_input_files(
            "#logFile",
            dict(
                name="clicks.csv",
                mimeType="text/csv",
                buffer=f"query,product_id,rank,clicked,purchased\n{SHOP_QUERY},{PHONE_ID},2,1,1".encode(),
            ),
        )
        page.click("#importLogs")
        page.locator("#priority button").first.click()
        page.locator("#title", has_text=SHOP_QUERY).wait_for()
        page.locator("#hits .grip").nth(1).press("ArrowUp")
        page.locator("#edits", has_text="1").wait_for()
        page.click("#evaluate")
        page.wait_for_selector("#reportBody")
        page.fill("#modelName", "store-v1")
        if page.is_visible("#ack"):
            assert page.is_disabled("#exportModel")
            page.check("#ack")
        page.click("#exportModel")
        page.locator("#analysisNote", has_text="verified").wait_for()
        assert (
            SearchFix.from_pretrained("models/store-v1")(SHOP_QUERY).ids[0] == PHONE_ID
        )
        page.click("#closeReport")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")


@pytest.mark.torch
@pytest.mark.parametrize("policy", ["safe", "adaptive"])
def test_studio_transfer_roundtrip(tmp_path, policy):
    from transformers import BertConfig, BertModel, BertTokenizerFast

    from searchfix import PairEncoder
    from searchfix.studio.impact import LiveImpact
    from searchfix.studio.models import RankedCatalog, local
    from searchfix.studio.server import Catalog

    source = tmp_path / "source"
    source.mkdir()
    vocab = source / "vocab.txt"
    vocab.write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nred\nblue\nsale\nphone\ncase\n"
    )
    BertTokenizerFast(vocab_file=str(vocab)).save_pretrained(source)
    BertModel(
        BertConfig(
            vocab_size=10,
            hidden_size=24,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
        )
    ).save_pretrained(source)
    docs = load_products()
    cat = RankedCatalog(local("bm25", docs, {})._fetch, docs, Catalog(docs))
    app = SearchFix.from_pretrained(cat)
    worker = LiveImpact(PairEncoder(source, local_files_only=True), mode=policy)
    api = local("bm25", docs, {})
    api.move(api(SHOP_QUERY), rank=2, to=1)
    updated = api.update_model(mode=policy, pair_encoder=worker.encoder)
    updated.save_pretrained(tmp_path / "api")
    loaded = SearchFix.from_pretrained(tmp_path / "api")
    if policy == "safe":
        assert loaded("milk").ids == api("milk").ids
    assert loaded(SHOP_QUERY).ids == updated(SHOP_QUERY).ids
    try:
        for n, q in enumerate(("red", "blue", "sale", "phone", "case"), 1):
            app.move(app(q), rank=2, to=1)
            if n not in (1, 5):
                continue
            worker.schedule(app, cat, q, SHOP_WATCH, [], probe=SHOP_WATCH[0])
            live = worker.job.result(timeout=20)["rows"]
            assert live and live[0]["query"] == SHOP_WATCH[0]
            _, model, expected = worker.review(
                app, cat, [*SHOP_WATCH, *(r.query for r in app.rules)]
            )
            path = tmp_path / f"v{n}"
            model.save(path, expected)
            restored = SearchFix.from_pretrained(path)
            for row in live:
                assert (
                    tuple(row["ids"][j] for j in row["perm"])
                    == restored(row["query"]).ids[:10]
                )
    finally:
        worker.close()


def test_runtime_device_selection_and_progress(monkeypatch):
    import sys
    from types import SimpleNamespace

    from searchfix.studio import runtime

    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 2,
        get_device_name=lambda i: f"Test {i}",
    )
    mps = SimpleNamespace(is_available=lambda: True)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=cuda, backends=SimpleNamespace(mps=mps)),
    )
    runtime.devices.cache_clear()
    try:
        assert runtime.resolve_device("auto") == "cuda:0"
        assert runtime.resolve_device("cuda:1") == "cuda:1"
        assert runtime.resolve_device("cpu") == "cpu"
        with pytest.raises(ValueError, match="unavailable"):
            runtime.resolve_device("cuda:2")
        cuda.is_available = lambda: False
        runtime.devices.cache_clear()
        assert runtime.resolve_device("auto") == "mps"
        mps.is_available = lambda: False
        runtime.devices.cache_clear()
        assert runtime.resolve_device("auto") == "cpu"
    finally:
        runtime.devices.cache_clear()
    ticks = iter([1, 3, 4])
    monkeypatch.setattr(runtime, "monotonic", lambda: next(ticks))
    events = []
    report = runtime.Progress(events.append)
    report("Index", 0, 100)
    report("Index", 25, 100)
    report("Verify")
    assert [r["eta"] for r in events] == [None, 6, None]


@pytest.mark.browser
@pytest.mark.parametrize("width", [1280, 390])
def test_studio_device_progress_and_flow(page, width, tmp_path, monkeypatch):
    from time import sleep

    from searchfix.studio import models
    from searchfix.studio.runtime import progress
    from searchfix.studio.server import Catalog, server

    monkeypatch.chdir(tmp_path)
    (tmp_path / "encoders" / "my-local").mkdir(parents=True)
    app = SearchFix.from_pretrained(Catalog(load_products()))
    settings = []

    def load(name, docs, options):
        settings.append(options)
        progress("Encoding products", 0, 14)
        sleep(0.1)
        progress("Encoding products", 7, 14)
        sleep(0.65)
        return SearchFix.from_pretrained(Catalog(docs))

    monkeypatch.setattr(models, "local", load)
    with running(server(app, tmp_path / "shop.json")) as url:
        page.goto(url)
        page.wait_for_selector("#hits .row")
        assert page.is_visible("#network")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.click("#engineButton")
        page.select_option("#engine", "two_tower")
        page.select_option("#device", "cpu")
        page.select_option("#encoderPreset", "my-local")
        page.select_option("#docEncoderPreset", "")
        page.fill("#docEncoder", "owner/other")
        page.click("#useModel")
        page.locator("#chooser .progress small", has_text="7 / 14").wait_for()
        page.locator("#chooser").wait_for(state="hidden")
        assert settings == [
            dict(device="cpu", encoder="my-local", document="owner/other")
        ]
        assert page.locator(".progress").count() == 0


@pytest.mark.torch
def test_bert_weight_preview_isolated(tmp_path, monkeypatch):
    import torch
    from transformers import BertConfig, BertModel, BertTokenizerFast

    from searchfix.studio.models import local
    from searchfix.studio.visual import inspect_weights

    monkeypatch.chdir(tmp_path)
    root = Path("encoders/small")
    root.mkdir(parents=True)
    vocab = root / "vocab.txt"
    vocab.write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\napple\nphone\ncase\niphone\n11\npro\nmax\nquad\nlock\nfor\n"
    )
    BertTokenizerFast(vocab_file=str(vocab)).save_pretrained(root)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        BertModel(
            BertConfig(
                vocab_size=15,
                hidden_size=24,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
            )
        ).save_pretrained(root)
    app = local("bert", load_products()[:3], dict(encoder="small", device="cpu"))
    before = app(SHOP_QUERY)
    app.move(before, rank=2, to=1)
    original = app._fetch.get_scores(SHOP_QUERY)
    report = inspect_weights(app._fetch, SHOP_QUERY, app.rules)
    assert report["changed"] and any(any(row) for row in report["edges"])
    assert report["scores"][before.ids[1]][1] > report["scores"][before.ids[0]][1]
    assert (original == app._fetch.get_scores(SHOP_QUERY)).all()


def test_feedback_scopes_are_local_and_respect_exclusions():
    import numpy as np

    from searchfix.update_model.scope import Feedback

    def encode(pairs):
        return np.array(
            [[1.0 if "wool" in t else 0, 1.0 if "phone" in t else 0] for _, t in pairs]
        )

    examples = [
        ("coat", "wool coat"),
        ("coat", "hooded coat"),
        ("case", "phone case"),
        ("case", "tablet case"),
    ]
    model = Feedback.fit(encode, examples, [("wool coat coat",), ()])
    model = Feedback.load(json.loads(json.dumps(model.save())), 2)

    def skip():
        pytest.fail("unrelated queries should not run the pair encoder")

    titles = ["hooded coat", "wool coat"]
    for q in (
        "milk",
        "car",
        "iphone 11 pro max unlocked",
        "hooded coat",
        "wool coat coat",
    ):
        assert model.rank(q, titles, skip) == ([0, 1], [])
    assert model.rank("wool coat", titles, lambda: encode(examples[:2])[::-1]) == (
        [1, 0],
        ["coat"],
    )
    reverse = Feedback.fit(encode, examples[:2] + list(reversed(examples[:2])))
    assert reverse.rank("coat coat", titles, lambda: encode(examples[:2])[::-1]) == (
        [0, 1],
        [],
    )


@pytest.mark.integration
def test_coat_preview_limits_automatic_queries_and_honors_check():
    import numpy as np

    from searchfix.studio.impact import LiveImpact
    from searchfix.studio.server import Catalog

    class Probe:
        context_encoder = None

        def encode_pairs(self, pairs):
            return np.array([[float("Dockers" in title), 1.0] for _, title in pairs])

    cat = Catalog(Catalog.sample())
    app = SearchFix.from_pretrained(cat)
    app.move(app("coat"), rank=2, to=1)
    worker = LiveImpact(Probe())
    other = ["car", "milk", "iphone 11 pro max unlocked"]
    try:
        worker.schedule(app, cat, "coat", [*other, "wool coat"], [])
        rows = worker.job.result(timeout=10)["rows"]
        assert "wool coat" in {r["query"] for r in rows}
        assert not set(other).intersection(r["query"] for r in rows)
        worker.schedule(app, cat, "coat", other, [], probe="milk")
        row = worker.job.result(timeout=10)["rows"][0]
        assert row["query"] == "milk" and not row["related"]
        assert row["perm"] == list(range(len(row["ids"])))
        _, model, _ = worker.review(app, cat, other)
        for q in other:
            assert model(q) == cat(q)
    finally:
        worker.close()


def test_semantic_scope_and_local_votes():
    import numpy as np

    from searchfix.update_model.scope import Feedback, _consensus

    # A shared term is required. Two sources support the request and one is unrelated.
    vectors = {
        "running shoes": [1, 0, 0],
        "trainers": [1, 0, 0],
        "running trainers": [1, 0, 0],
        "light": [0.8, 0.6, 0],
        "heavy": [0.8, -0.6, 0],
        "milk": [0, 0, 1],
        "whole": [0, 0.6, 0.8],
        "skim": [0, -0.6, 0.8],
    }

    def embed(texts):
        return np.array([vectors[t] for t in texts])

    def encode(rows):
        return embed([t for _, t in rows])

    pairs = [
        ("running shoes", "light"),
        ("running shoes", "heavy"),
        ("trainers", "light"),
        ("trainers", "heavy"),
        ("milk", "skim"),
        ("milk", "whole"),
    ]
    model = Feedback.fit(encode, pairs, context=embed)
    model = Feedback.load(json.loads(json.dumps(model.save())), 3)

    def rank(model):
        ctx = embed(["heavy", "light"])
        return model.rank(
            "running trainers",
            ["heavy", "light"],
            lambda: ctx,
            context=ctx,
            request=embed(["running trainers"])[0],
            relevance=lambda _: np.array([0.0, 7.0]),
        )

    assert not model.route(["sneakers"], embed(["running trainers"])).any()
    assert rank(model) == ([1, 0], ["running shoes", "trainers"])
    filtered = Feedback.fit(
        encode, pairs, [[], ["running trainers"], []], context=embed
    )
    assert rank(filtered) == ([1, 0], ["running shoes"])
    no_match = Feedback.fit(encode, pairs[:4], context=embed)
    assert no_match.rank(
        "milk",
        ["whole", "skim"],
        lambda: pytest.fail("unrelated pair"),
        request=embed(["milk"])[0],
    ) == ([0, 1], [])
    assert np.allclose(
        _consensus(np.array([[1.0, 0.0], [-1.0, 0.0]]), np.array([0.5, 0.5])), 0
    )
    assert rank(Feedback.fit(encode, pairs[:2] + pairs[2:4][::-1], context=embed)) == (
        [0, 1],
        [],
    )
