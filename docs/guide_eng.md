# SearchFix guide

[SearchFix](../README.md) &emsp; [한국어](guide_kor.md) &emsp; [Examples](../examples/)

[Quickstart](#quickstart) &emsp; [Studio](#studio) &emsp; [Related queries](#related-queries) &emsp; [Saving and rollback](#saving-and-rollback) &emsp; [Integrations](#integrations) &emsp; [Personalization](#personalization) &emsp; [Models](#models) &emsp; [Demo](#demo)

## Quickstart

Use Python 3.10+ and run the commands from the repository root. Run the first three Python snippets in order in the same session.

For the core package, run `python -m pip install .`. Use `.[demo]` for the examples below or `.[all]` for all optional features, including model editing and search engine integrations.

```sh
python -m pip install ".[demo]"
```

Run the first cell of any notebook, then choose an example. The Python snippets below save edits to `edits.json` in the current directory.

[01 Fix Search](../examples/01_Fix_Search.ipynb) &emsp; [02 Connect Models](../examples/02_Connect_Models.ipynb) &emsp; [03 Improve Ranking](../examples/03_Improve_Ranking.ipynb)

The BM25 example indexes short Amazon ESCI titles and returns a case first. Move the phone ahead of it using stable product IDs.

```python
from searchfix import SearchFix
from searchfix.demo import retrieve

search = SearchFix.from_pretrained(
    retrieve, watch=["iphone 11 pro max unlocked", "iphone 11 pro max case"]
)
before = search("iphone 11 pro max")
search.move(before, rank=2, to=1)
print(search("iphone 11 pro max").titles[0])
```

For precomputed candidates, use `PairEditor()` with a `Batch`. Call `editor.prefer(query, batch, positive, negative)`, then preview and commit the returned edit.

For a visual selection, use the displayed result directly with `search.move(result, rank=2, to=1)`. Positions start at 1. If the list changes, fetch it again before editing.

## Studio

```sh
python -m pip install searchfix
python -m searchfix.studio
```

**Ranking flow** links original positions to the top three results as you drag. The bars show rank. With a supported BERT query tower, **Weight preview** runs the current query's comparisons on a copy. The middle connections show grouped changes in the last feed-forward layer. The cards keep your draft order and show before/after model scores. This preview does not change the base model or export its weights.

Choose **Server device** in the model menu. **Auto** uses the first visible CUDA GPU, then Apple MPS, then CPU. The setting applies to Studio-managed neural encoders. BM25 and TF-IDF use CPU. Registered providers control their own placement. The progress bar estimates time remaining from completed batches. Downloads without a known size show elapsed time.

For neural encoders and Cross-Encoder previews, run `python -m pip install "searchfix[encoder]"` and restart Studio.

### Review a ranking

The sample contains 5,000 titles from [Amazon ESCI via Metarank](https://huggingface.co/datasets/metarank/esci). **Needs review** uses sample judgments. Choose a query or search **iphone 11 pro max**. Drag the phone above the case or use the arrow keys. Click **Products** to return to the full catalog. Dragging items there changes only the catalog order.

With a Cross-Encoder, **Search impact** previews up to five searches. Type another query and click **Check**. After swapping the first two results for `coat`, try `wool coat` and `milk`. **Outside scope** means the original order stays in place. **Based on** names the searches behind a proposed move.

Use **Generalization** to switch between **Safe** (default) and **Adaptive**. Safe checks each edit separately. Adaptive transfers the shared preference across queries, including searches with no common terms. Switching recomputes predictions, preserves edits and invalidates the previous evaluation. Evaluate again before export. A new session starts in Safe. Exported rankings keep their selected policy.

**Accept order** adds the displayed order to your draft. **Reject change** keeps the original order and records your preference at the first changed rank. Only manual decisions inform future previews. **Apply** adds rules without teaching the Cross-Encoder.

Studio uses English MiniLM by default. Set `SEARCHFIX_PAIR_ENCODER` to a trusted local model or start with `--exact` to skip the preview in the initial catalog. Check the evaluation before exporting. A proposal can still hurt relevance.

### Prioritize feedback

**Search logs** accepts UTF-8 CSV with one product impression per row. Use existing product IDs, one-based ranks and binary events.

```csv
query,product_id,rank,clicked,purchased
iphone 11 pro max,6579-i-1,1,0,0
iphone 11 pro max,4334-e-1,2,1,1
```

Studio shortlists up to 30 unedited queries using impression counts, no engagement and lower-ranked clicks or purchases. It prioritizes small first-place score margins and disagreement across learned directions. Reopen **Search logs** after editing to rescore the queue. Position bias can affect these signals. Only human judgments teach the model. Logs are session-only and reset on model switch. Avoid personal data. External retrievers receive queries for review and evaluation.

### Evaluate and export

**Evaluate & export** checks labeled, logged, visited, previewed and edited queries, including watched queries. Larger sets may take minutes. The baseline is the underlying retriever. The second breakdown excludes queries with explicit rules or checks. Use a separate test set to measure generalization.

- NDCG@10 uses gains of 3 for exact and 1 for substitute. Other and unjudged results score zero. MRR@10 uses the first exact result. Both exclude queries without positive judgments. Check judgment coverage.
- The changes list opens individual queries, starting with the largest NDCG losses. Without labels only ranking changes are known. Confirm the warning for losses, missing quality scores or provisional transfer.
- **Commit** records a revision. **Save** persists the workspace, including drafts. **Discard** drops uncommitted edits. **Undo commit** restores an earlier revision. Start a separate session with `--workspace another.json`.
- **Export model** includes current draft rules, the local base index and any fitted top-ten reranker. The folder contains product data and feedback. Studio reloads a temporary copy and verifies ordered top-ten IDs for every evaluated query before publishing. Existing folders are never overwritten.
- Use `SearchFix.from_pretrained("models/shop-v1")` for serving or `python -m searchfix.studio --check models/shop-v1 --query "iphone 11 pro max"`. For another edit cycle open **Model → Saved SearchFix model**. Studio restores the underlying retriever and feedback so the previous adjustment is not applied twice. Export as a new version.

Supported Studio snapshots include Catalog, BM25Okapi, TF-IDF, SentenceTransformer, BERT, Two-Tower, Hybrid and the local FAISS and Qdrant presets. Live Elasticsearch, framework and callback connections require a separate portable index. Studio exports retain explicit rules and a top-ten ranking layer. The Python weight-update API below has different semantics.

### Models and products

Open the model menu in the top bar. **Base model** indexes the current catalog. **Saved SearchFix model** opens a trusted directory produced by `save_pretrained()` with its own products. Keep the whole folder including model.json. To skip the system picker, copy it under models/ and refresh. Switching saves the current workspace if a path is configured. Each engine has separate edits. Save stores workspace history and leaves model weights intact.

Use **Catalog → Add data** to download templates. Import UTF-8 titles one per line, CSV with an id,title header or JSON such as `[{"id":"p1","title":"Wireless headphones"}]`. Only title is required. Supply unique IDs for stable references, category for display and source_query with grade (e/s/c/i) for review. Replacement requires a workspace with no edit history.

Install `pip install -e ".[all]"` for the full example. Specify a Hugging Face ID or directory under encoders/. Set SEARCHFIX_ES_URL and SEARCHFIX_ES_INDEX with optional SEARCHFIX_ES_KEY to use a matching Elasticsearch index with the same _id and title fields. External retrievers receive searches and preview queries. The LangChain and LlamaIndex examples wrap catalog BM25. Register a custom factory on a Catalog workspace with `studio(models={"provider": lambda docs: SearchFix.from_pretrained(fetch, docs)})`.

## Related queries

The first edit affects only the original query. Preview the queries in `watch` and approve the one that also asks for a phone.

```python
review = search.preview()
print(review)
review.apply(["iphone 11 pro max unlocked"])
assert search("iphone 11 pro max unlocked").ids[0] == "4334-e-1"
assert search("iphone 11 pro max case").ids[0] == "6579-i-1"
```

Use `search.exclude(query)` to block automatic suggestions for a query. To stage eligible suggestions immediately, pass `generalize=True` to `prefer` with a watch list. Review the draft before committing.

| Preview strategy | When to use it |
| --- | --- |
| `pair` | Both corrected IDs appear in the candidates. This is the default. |
| `evidence` | The preferred ID still appears but its competitor may change. |
| `contrast` | Use differences between titles when product IDs change. |
| `validated` | Supply `judge(query, id, title)` returning a score from 0 to 1. Preview may call it repeatedly. |

Use `search.preview(strategy="contrast")` to select a strategy. For new queries, compile the edits with `search.compile()` and edit their scopes with [SearchModel](../searchfix/generalize/model.py).

## Saving and rollback

```python
search.commit("Show the phone first")
search.save("edits.json")

live = SearchFix.load("edits.json", engine=retrieve)
assert live("iphone 11 pro max", revision="HEAD").ids[0] == "4334-e-1"
live.rollback()
assert live("iphone 11 pro max").ids[0] == "6579-i-1"
```

By default a search includes drafts. Use `revision="HEAD"` for committed rules or `revision="raw"` for the provider order. Resolve pending edits with `commit` or `discard` before rolling back. Rollback appends a revision in memory. Save again to keep it.

| File | Contents |
| --- | --- |
| `.json` | Shared rules, drafts and revision history. Supply the watch list again on load. |
| `.sfix` | Also includes watch queries, mode, catalog and private profiles. |

Both files are unencrypted. Keep them private. Reconnect the original provider and adapters on load. Use one writer and separate serving instances. Check the saved rules from the command line using a trusted provider module.

```sh
python -m searchfix log edits.json
python -m searchfix test edits.json --provider searchfix.demo:retrieve
python -m searchfix audit edits.json --provider searchfix.demo:retrieve --json
```

## Integrations

Replace `retrieve` with a function that accepts one query and returns ordered candidates with stable IDs. Apply access control and filters upstream. Read the corrected list from `.items` in its returned order. Sorting again by the original score can undo the edit.

| Provider | Connection |
| --- | --- |
| BM25Okapi | `SearchFix.from_pretrained(index, data, tokenize="words")` |
| SentenceTransformer / TF-IDF | `SearchFix.from_pretrained(model, data)` |
| Hugging Face | `SearchFix.from_pretrained("BAAI/bge-small-en-v1.5", data)` |
| BERT | `SearchFix.from_pretrained(model, data, tokenizer=tokenizer)` |
| FAISS | `SearchFix.from_pretrained(index, data, encoder=encoder)` |
| Qdrant | `SearchFix.from_pretrained(client, collection="products", encoder=encoder)` |
| Elasticsearch | `SearchFix.from_pretrained(client, data, index="products")` |
| LangChain / LlamaIndex | `SearchFix.from_pretrained(retriever, data)` |
| Hybrid | `SearchFix.from_pretrained([bm25, encoder], data, dense_weight=0.5)` |
| Two-Tower | `SearchFix.from_pretrained((query_encoder, doc_encoder), data)` |
| Custom | `SearchFix.from_pretrained(retrieve, data)` |
| Batch encoder | `SearchFix.from_pretrained(encode, data, backend="dense")` |
| SearchFix | `SearchFix.from_pretrained("./fixed_model")` |

Pass ordered records or a pandas DataFrame with unique `id` and `title` columns. Use `id_col="sku", text_col="name"` for other names. Keep index order. Set `depth` for retrieval and `top_k` for display after editing. Plain functions default to search providers. Set `backend="dense"` for a batch encoder or `backend="provider"` to force a search function. Use `adapter="bm25s"` for raw responses. Install `.[engines]` for SDKs and `.[encoder]` for transformers.

- Inspect `search.info()`, then call `search(query, top_k=5)` or `search([q1, q2])`. Results expose `.head(3)`, `.ids`, `.titles`, original `.scores`, `.to_dict()` and `.to_pandas()`.
- On a fresh result, use `search.move(result, rank=2, to=1)`, `search.swap(result, rank=1, with_rank=3)`, `search.pin(result, rank=1)` or `search.remove(result, rank=2)`. Pins and hidden items are query-specific display rules included in model exports.
- Use `search.preview(query)` for impact and `search.explain(query)` for ranks and rules. With `watch=[...]`, `search.generalize()` proposes transfers for review before application.
- After `search.commit("Fix ranking")`, use `search.history()`, `search.undo()` and `search.redo()`. Calling `search.reset()` stages clearing all rules. Commit or discard to finish.
- Move a row in `result = search(query, user="alice")`, then call `search.commit("My order", user="alice")`. Private edits persist in `.sfix` workspaces and stay out of shared models.

### Export a search model

Keep the editing steps and change the model passed to `from_pretrained` to switch providers.

```python
from rank_bm25 import BM25Okapi
from searchfix import SearchFix
from searchfix.demo import CASE_ID, PHONE_ID, load_products, tokens

products = load_products()
index = BM25Okapi([tokens(p["title"].partition(" - ")[0]) for p in products])
editor = SearchFix.from_pretrained(index, products, tokenize="words")
editor.prefer("iphone 11 pro max", positive=PHONE_ID, negative=CASE_ID)
editor.commit("Show the phone before the case")
updated = editor.update_model(revision="HEAD")
updated.save_pretrained("phone_index")

model = SearchFix.from_pretrained("phone_index")
assert model("iphone 11 pro max unlocked").ids[0] == PHONE_ID
assert model("iphone 11 pro max case").ids[0] == CASE_ID
```

Use `editor.update_model()` for an independent in-memory copy. The model adjusts term weights for the two documents before selecting candidates. The original index stays intact. Queries sharing tokens can change, including queries you did not review. Check important queries separately. Use ordinary rules for exact scopes and exclusions.

The default includes active draft edits. Pass `revision="HEAD"` for committed edits. With `generalize=True`, feedback can also adjust term saturation and the weight of early terms across the catalog. Validate on held-out queries before enabling it.

Export requires `rank_bm25.BM25Okapi`, JSON-compatible documents in index order and either `str.split` or `"words"` (lowercase word tokens). Keep `bm25.json` private. It stores documents, learned postings, tokenizer and depth. Loading needs only SearchFix and NumPy. You can edit postings again. Global recalibration needs the original index. Keep a separate workspace for history, profiles and rollback.

### Generalizing beyond an edited pair

`update_model(generalize=True)` keeps vector shifts local to very similar queries. With at least five distinct queries and usable titles, it also fits a shared ranking signal from title matches after accounting for the original score gaps. The model applies it only to new queries within the retrieved `depth`. Read the final order from `model(query)`. The low-level index returns first-stage scores.

Use `generalize="conservative"` to cap the shared adjustment at 0.3 standard deviations of the candidate scores. This reduces movement but cannot guarantee improvements. Evaluate unrelated queries separately. Retrain from the complete workspace when adding feedback. The default vector model directory contains hashes of edited queries and should be kept private.

### Limit each edit to related searches

Install `searchfix[encoder]` and move a result in the original editor. Every document needs a title.

```python
def build_selective_model(editor, mode="safe"):
    from searchfix import SearchFix

    model = editor.update_model(mode=mode)
    path = f"selective_{mode}"
    model.save_pretrained(path)
    return SearchFix.from_pretrained(path)
```

Pass `mode="adaptive"` for the v0.3.1 shared direction. With fewer than five distinct queries it uses the old Studio preview estimator. Check small samples carefully. Use `editor.save_pretrained(path, mode="safe")` for direct export. The equivalent full call is `editor.update_model(generalize=True, pair_encoder=PairEncoder())`. Without a mode or pair encoder, existing lightweight calls are unchanged. Rebuild each policy from the original editor. Adaptive scores up to the retrieval depth in Python. Studio uses the top ten in both modes.

The default PairEncoder uses all-MiniLM-L6-v2 to match a search to individual edits. It fits a separate vector for each query and its preferred and rejected titles. Safe requires a shared query term, similar intent and matching products. Otherwise the order stays unchanged.

Only matching edits contribute to the preference estimate. A drag across several rows counts as one source. Studio lists those searches under **Based on** or **Shared preference from** when the order changes. The MS MARCO Cross-Encoder scores relevance separately. SearchFix can promote candidates into the first three positions when the score gap is large enough. Explicit edits take priority.

The export includes feedback queries, exclusions and product titles. Keep it private. Models exported before this change retain their old ranking policy. Export again from the editor to use scopes.

Combining a mode with `generalize="conservative"` requires a larger margin to move a result. Use `True` to allow more changes. The first run downloads both English models. Each new search needs one query embedding. Only eligible searches run the Cross-Encoder on at most ten results in Safe. For custom checkpoints, pass `PairEncoder(path, context_encoder=encoder)` to enable semantic matching. Without that encoder, custom checkpoints use word overlap. The default pair encoder targets English and ships inside the saved directory. Reloading requires the encoder dependencies. This path keeps backbone weights frozen and is incompatible with `update_weights=True`. Rebuild from the original editor with all feedback when adding edits.

### What the directory contains

- **BM25** stores term impacts and documents. **Hybrid** combines BM25 scores with dense dot products over normalized inputs before top-k selection. Use the same tokenization as the source index.
- **Dense and Two-Tower** save fixed document vectors, the query encoder and a learned query projection. The document tower is unnecessary for serving this snapshot. For BERT, SearchFix uses attention-mask mean pooling. A comparison does not guarantee first place.
- **Backbone editing** is optional. Run `editor.update_model(update_weights=True)` on a fresh compatible FP32 BERT tower, including BERT-based SentenceTransformers. It modifies a copy of the final feed-forward layer and checks every active pair. It raises if the change is unnecessary or cannot be verified. Document vectors stay fixed.
- **FAISS and Qdrant** become local exhaustive vector indexes. Use sequential Flat IP/L2 or an unnamed Cosine, Dot or Euclid collection. Freeze writes during export. Qdrant reads every point. Budget memory for the full matrix.
- **Elasticsearch, LangChain, LlamaIndex and custom functions** need a complete authorized `data=` catalog for export. SearchFix rebuilds local BM25 by default or dense search with `encoder=`. It cannot reproduce remote analyzers, filters, access controls or arbitrary ranking code. Reapply permissions before serving. The source is never written to.

Use a new or empty folder. `save_pretrained()` can also compile directly from the editor. Load only trusted directories. A portable query encoder must be a standard local SentenceTransformer, BERT with tokenizer or fitted scikit-learn TfidfVectorizer with built-in analyzers. Install the corresponding runtime to reload. A Python callable works in memory only. Keep `save()` and `SearchFix.load(..., engine=...)` for the editable workspace.

## Personalization

In [01 Fix Search](../examples/01_Fix_Search.ipynb), run the setup cell and open section 11. Choose Red, Blue or Skip for each pair to see how your choices change the sneaker ranking.

For your catalog, call `IndividualSpace.fit(ids, groups, embeddings, version="v1")` with aligned rows. Add `titles` with the `.[personalize]` extra. Provide higher-is-better scores. Use `auto` for the default policy, `safe` for stronger protection of the original ranking or `aggressive` to remove the rank bonus.

Use `user = search.user(user_id)` on an editor with a catalog. Record a choice with `event = user.prefer(positive_id, negative_id)` or a single vote with `user.like(id)` or `user.dislike(id)`. Personal edits take effect immediately. Pause an event with `user.disable(event)`, resume it with `user.enable(event)` or delete it with `user.remove(event)`. Save the snapshot again to keep the change. Rolling back shared rules does not undo personal feedback. Explicit shared rules take priority.

Try one reversible choice on the demo catalog.

```python
from searchfix.demo import load_products, personal_search

shop = personal_search(load_products())
user = shop.user("alex")
event = user.prefer(positive="8826-s-5", negative="8826-s-6")
hits, trace = user("sneakers", k=4, explain=True)
user.disable(event)
user.enable(event)
user.remove(event)
```

## Models

| Task | Entry point |
| --- | --- |
| Edit the scope of each personal choice | [PersonalProfile](../searchfix/personalize/profile.py) |
| Build profiles from shared purchase histories | [CollaborativeSpace](../searchfix/personalize/model.py) |
| Compile transferable rules from feedback | [search.compile](../searchfix/fix/workspace.py) |
| Extract a reason with a model callback | [reason_extractor](../searchfix/generalize/extraction.py) |
| Edit and save query embeddings | [EditableEncoder](../searchfix/update_model/encoder.py) |
| Share correction directions across queries | [SubspaceEncoder](../searchfix/update_model/subspace.py) |
| Rerank one set of retrieved candidates | [OnePassRanker](../searchfix/update_model/ranking.py) |

Ordinary rule edits leave encoder weights unchanged. In [02 Connect Models](../examples/02_Connect_Models.ipynb), set `PRETRAINED=True` and use `st` in place of `tfidf` in `from_pretrained` to try MiniLM. Install `.[map]` for UMAP. Only send queries and titles to approved model providers.

Use `prefer()` to record a comparison. Pass product IDs to the search editor and user profile, and document text to the encoder. Use `edit_scopes({event_id: {"include": ["phone"]}})` on a compiled model, scoped encoder or personal profile. Keep the returned copy.

Search models and encoders use `save_pretrained()` and `from_pretrained()`. Transfer uses `dumps()` and `loads()` for JSON strings. Install `.[personalize]` to fit a space from shared choices.

## Demo

```sh
python -m pip install ".[demo]"
python -m searchfix.demo
```

Try the calendar, phone and sneaker stories in your browser. Add `--source hub` to rebuild the product sample from Hugging Face or `--check` for JSON output. The [offline replay](demo.html?raw=true) uses saved results.

Dates come from [Python Holidays](https://holidays.readthedocs.io/). The [14 listings](../searchfix/assets/data/esci.json) retain titles and source queries from [Metarank ESCI](https://huggingface.co/datasets/metarank/esci/tree/e70e188295ea831f4979b99a49dc319830e44fb2) under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). We added groups and positional IDs. Shopper choices are simulated.
