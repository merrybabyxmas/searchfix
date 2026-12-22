<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/merrybabyxmas/searchfix/main/searchfix/assets/images/logo_dark.png">
    <img src="https://raw.githubusercontent.com/merrybabyxmas/searchfix/main/searchfix/assets/images/logo.png" alt="SearchFix" width="320">
  </picture>
</p>

<p align="center">
  <strong>Fix search rankings without retraining your model.</strong><br>
  Move a result up, review related queries and undo the change at any time.
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#studio">Studio</a> ·
  <a href="#fix-a-ranking-in-python">Python</a> ·
  <a href="https://github.com/merrybabyxmas/searchfix/blob/main/docs/guide_eng.md">English</a> ·
  <a href="https://github.com/merrybabyxmas/searchfix/blob/main/docs/guide_kor.md">한국어</a>
</p>

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="https://raw.githubusercontent.com/merrybabyxmas/searchfix/main/docs/assets/toon2_mobile.webp">
    <img src="https://raw.githubusercontent.com/merrybabyxmas/searchfix/main/docs/assets/toon2.webp" width="920" alt="Shopping — A phone, please. A shopper searches for a phone and gets buried in cases. Put phones first for phone searches and keep cases first for case searches. The answer is SearchFix.">
  </picture>
</p>

## Quickstart

Install the core library on Python 3.10 or newer.

```sh
pip install searchfix
```

[**Download the offline demo**](https://github.com/merrybabyxmas/searchfix/blob/main/docs/demo.html?raw=true) and open it in your browser. No Python required.

For the interactive demo, install the optional dependencies.

```sh
python -m pip install "searchfix[demo]"
python -m searchfix.demo
```

Press **Ctrl+C** to stop the server. The demo uses US holiday records and a small Amazon ESCI product sample. [About the data](https://github.com/merrybabyxmas/searchfix/blob/main/docs/guide_eng.md#demo)

<details>
<summary>RAG · Help a chatbot find the current holiday calendar</summary>

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="https://raw.githubusercontent.com/merrybabyxmas/searchfix/main/docs/assets/toon1_mobile.webp">
    <img src="https://raw.githubusercontent.com/merrybabyxmas/searchfix/main/docs/assets/toon1.webp" width="920" alt="RAG — Which handbook? A chatbot quotes the dusty 2023 leave policy. Move the 2026 handbook above it. The answer is SearchFix.">
  </picture>
</p>

</details>

<details>
<summary>Personalization · Rank the same sneakers differently for two shoppers</summary>

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="https://raw.githubusercontent.com/merrybabyxmas/searchfix/main/docs/assets/toon3_mobile.webp">
    <img src="https://raw.githubusercontent.com/merrybabyxmas/searchfix/main/docs/assets/toon3.webp" width="920" alt="Personalization — Same query, different kicks. Two people search for sneakers. Their likes put red low-tops first for one person and blue high-tops first for the other. The answer is SearchFix.">
  </picture>
</p>

The demo simulates two shoppers’ choices. To make your own choices, run `python examples/03_personalization.py`.

</details>

## Fix a ranking in Python

A search for **iphone 11 pro max** returns a case first. You want the phone first for device searches, while someone searching for a case should still see the case.

After the [quickstart](#quickstart) install, run these snippets in one Python session or run `python examples/01_fix_search.py`.

### 1. Move the phone above the case

```python
from searchfix import SearchFix
from searchfix.demo import CASE_ID, PHONE_ID, retrieve

query = "iphone 11 pro max"
watch = ["iphone 11 pro max unlocked", "iphone 11 pro max case"]
search = SearchFix(retrieve, watch=watch)

search.prefer(query, positive=PHONE_ID, negative=CASE_ID)
print(search(query).labels[0])  # Apple iPhone 11 Pro Max
```

### 2. Review related queries

The draft affects only the original query. Preview the queries in `watch` before extending the edit.

```python
review = search.preview()
print(review)
```

| Query | First result | Decision |
| --- | --- | --- |
| iphone 11 pro max | Case → **Phone** | Your edit |
| iphone 11 pro max **unlocked** | Case → **Phone** | Suggested |
| iphone 11 pro max **case** | Case | Keep original |

### 3. Approve and save

Accept the suggestion for **unlocked**. Saving writes the rules to `edits.json` in the current directory.

```python
review.apply(["iphone 11 pro max unlocked"])
search.commit("Show the phone first for device searches")
search.save("edits.json")
```

<details>
<summary><strong>Load committed results and roll back</strong></summary>

Searches include drafts by default. Use `revision="HEAD"` to serve only committed changes.

```python
live = SearchFix.load("edits.json", engine=retrieve)
results = live(query, revision="HEAD").items

live.rollback()
live.save("edits.json")
```

Rollback creates a new revision in memory. The final `save()` persists the rollback.

</details>

> **Keep saved files private.** JSON includes queries, IDs, drafts and history. A [`.sfix` snapshot](https://github.com/merrybabyxmas/searchfix/blob/main/docs/guide_eng.md#saving-and-rollback) can also contain the catalog and personal profiles. Both formats are unencrypted.

## Export a search model

Use the same API with BM25, dense, hybrid and two-tower search. Here the edited scores travel with the model, so serving needs no live search service.

```python
from rank_bm25 import BM25Okapi
from searchfix import SearchFix
from searchfix.demo import CASE_ID, PHONE_ID, load_products, tokens

docs = load_products()
index = BM25Okapi([tokens(d["title"].partition(" - ")[0]) for d in docs])
editor = SearchFix.from_bm25(index, docs, tokenize="words")
editor.prefer("iphone 11 pro max", positive=PHONE_ID, negative=CASE_ID)

model = editor.update_model()
model.save_pretrained("phone_model")
restored = SearchFix.from_pretrained("phone_model")
assert restored("iphone 11 pro max unlocked").ids[0] == PHONE_ID
```

Switch the factory to `SearchFix.from_dense(encoder, docs)` or `SearchFix.from_hybrid(index, docs, encoder, tokenize="words")`. Keep the rest unchanged.

FAISS and Qdrant export full vector snapshots. Elasticsearch and framework retrievers require a complete authorized catalog to rebuild locally. Remote filters and permissions stay with the service. [Export options and limits](https://github.com/merrybabyxmas/searchfix/blob/main/docs/guide_eng.md#what-the-directory-contains) · [한국어](https://github.com/merrybabyxmas/searchfix/blob/main/docs/guide_kor.md#저장되는-모델과-조건)

With preferences for five or more queries, you can [learn when to rerank new queries](https://github.com/merrybabyxmas/searchfix/blob/main/docs/guide_eng.md#learn-a-direction-from-preferences) using a frozen pair encoder.

## Studio

Run the Studio example from the repository.

```sh
git clone https://github.com/merrybabyxmas/searchfix.git
cd searchfix
python -m pip install -e ".[demo,encoder]"
python examples/02_gui.py
```

Studio opens 5,000 [Amazon ESCI products](https://huggingface.co/datasets/metarank/esci) in your browser. The first run downloads an English MiniLM Cross-Encoder. Use `--exact` for rule edits with the demo dependencies alone.

1. Search **iphone 11 pro max**. Drag the phone above the case.
2. **Check** `iphone 11 pro max unlocked renewed`. Expand a prediction to **Accept order** or **Reject change**. Both decisions update the draft.
3. **Evaluate & export** compares all reviewed queries and unedited queries separately. Inspect losses before exporting to a new folder such as `models/shop-v1`.
4. **Model → Saved SearchFix model** reopens that folder for another round of edits. **Save** keeps a workspace. **Export model** writes a standalone search model and checks every evaluated top ten after reload.

```sh
python examples/02_gui.py --check models/shop-v1 --query "iphone 11 pro max"
```

Import products under **Add data** or upload an impression CSV under **Search logs** to prioritize queries for review. See the [Studio guide](https://github.com/merrybabyxmas/searchfix/blob/main/docs/guide_eng.md#studio) or [한국어 가이드](https://github.com/merrybabyxmas/searchfix/blob/main/docs/guide_kor.md#studio) for file formats and export limits.

## Connect your search engine

Pass a function that returns ranked candidates with stable IDs to `SearchFix(retrieve)`. For a standalone model, start with a `SearchFix.from_*` factory.

Read `.items` in the returned order. Rule edits preserve the original scores, so sorting by score again can undo your edit.

| Goal | Where to start |
| --- | --- |
| Connect BM25, FAISS, Qdrant, Elasticsearch, LangChain or LlamaIndex | [Integrations](https://github.com/merrybabyxmas/searchfix/blob/main/docs/guide_eng.md#integrations) |
| Update scores and save a local search model | [Model export](https://github.com/merrybabyxmas/searchfix/blob/main/docs/guide_eng.md#export-a-search-model) |
| Edit a precomputed batch | [`PairEditor`](https://github.com/merrybabyxmas/searchfix/blob/main/searchfix/fix/editor.py) |
| Apply feedback to unseen queries | [`search.compile()`](https://github.com/merrybabyxmas/searchfix/blob/main/docs/guide_eng.md#related-queries) |
| Personalize results for one user | [Personalization guide](https://github.com/merrybabyxmas/searchfix/blob/main/docs/guide_eng.md#personalization) · [Example](https://github.com/merrybabyxmas/searchfix/blob/main/examples/03_personalization.py) |
| Edit a query embedding | [Model guide](https://github.com/merrybabyxmas/searchfix/blob/main/docs/guide_eng.md#models) · [Example](https://github.com/merrybabyxmas/searchfix/blob/main/examples/01_fix_search.py) |

---

[Examples](https://github.com/merrybabyxmas/searchfix/tree/main/examples/) · [English guide](https://github.com/merrybabyxmas/searchfix/blob/main/docs/guide_eng.md) · [한국어 가이드](https://github.com/merrybabyxmas/searchfix/blob/main/docs/guide_kor.md) · [Contributing](https://github.com/merrybabyxmas/searchfix/blob/main/.github/CONTRIBUTING.md) · [Apache 2.0](LICENSE)
