<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/merrybabyxmas/searchfix/main/searchfix/assets/images/logo_dark.png">
    <img src="https://raw.githubusercontent.com/merrybabyxmas/searchfix/main/searchfix/assets/images/logo.png" alt="SearchFix" width="320">
  </picture>
</p>

<p align="center">
  <strong>Fix search rankings without retraining your model.</strong><br>
  Move a result, preview the impact on related searches, and undo changes anytime.
</p>

<p align="center">
  <a href="https://pypi.org/project/searchfix/">PyPI</a> ·
  <a href="https://github.com/merrybabyxmas/searchfix/blob/main/docs/guide_eng.md">English guide</a> ·
  <a href="https://github.com/merrybabyxmas/searchfix/blob/main/docs/guide_kor.md">한국어 가이드</a>
</p>

## Quickstart

Install SearchFix with Python 3.10 or later.

```sh
pip install searchfix
```

## Try it in Colab

Start with **01 Fix Search**. Run the first cell once, then jump to any example.

| Notebook | What you'll do | |
| :--- | :--- | :---: |
| [**01 Fix Search**](https://github.com/merrybabyxmas/searchfix/blob/main/examples/01_Fix_Search.ipynb) | Move a phone above its case, preview related searches, and undo the edit. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/merrybabyxmas/searchfix/blob/main/examples/01_Fix_Search.ipynb) |
| [**02 Connect Models**](https://github.com/merrybabyxmas/searchfix/blob/main/examples/02_Connect_Models.ipynb) | Connect BM25, FAISS, or a transformer, then edit, save, and reload the model. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/merrybabyxmas/searchfix/blob/main/examples/02_Connect_Models.ipynb) |
| [**03 Improve Ranking**](https://github.com/merrybabyxmas/searchfix/blob/main/examples/03_Improve_Ranking.ipynb) | Compare rankings after 1, 3, and 5 edits and test how feedback affects new queries. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/merrybabyxmas/searchfix/blob/main/examples/03_Improve_Ranking.ipynb) |

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="https://raw.githubusercontent.com/merrybabyxmas/searchfix/main/docs/assets/toon2_mobile.webp">
    <img src="https://raw.githubusercontent.com/merrybabyxmas/searchfix/main/docs/assets/toon2.webp" width="920" alt="Shopping — A phone, please. A shopper searches for a phone and gets buried in cases. Put phones first for phone searches and keep cases first for case searches. The answer is SearchFix.">
  </picture>
</p>

## Move the phone above its case

This example uses the unified API on **main**. Run it in [Colab](https://colab.research.google.com/github/merrybabyxmas/searchfix/blob/main/examples/02_Connect_Models.ipynb) or install it locally.

```sh
pip install "git+https://github.com/merrybabyxmas/searchfix.git@main" pandas rank-bm25
```

```python
import pandas as pd
from rank_bm25 import BM25Okapi
from searchfix import SearchFix
from searchfix.demo import load_products, tokens

query = "iphone 11 pro max"
data = pd.DataFrame(load_products())[["id", "title"]]
model = BM25Okapi([tokens(title) for title in data.title])
data.head(3)
```

| | id | title |
|---:|---|---|
| 0 | 6579-i-1 | Quad Lock Case for iPhone 11 Pro Max |
| 1 | 4334-e-1 | Apple iPhone 11 Pro Max, US Version, 256GB, Midnight - Unlocked (Renewed) |
| 2 | 4330-i-1 | OTTERBOX ALPHA GLASS SERIES Screen Protector for iPhone 11 Pro Max - CLEAR |

```python
# Search → move the phone from #2 to #1
search = SearchFix.from_pretrained(model, data)
before = search(query)
search.move(before, rank=2, to=1)
search.commit("Show the phone before the case")

# Update → save → reload
path = "./fixed_model"
model = search.update_model()
model.save_pretrained(path)

loaded = SearchFix.from_pretrained(path)
loaded(query).head(2)
```

| Rank | Before | After reload |
|---:|---|---|
| 1 | Quad Lock Case | **Apple iPhone 11 Pro Max** |
| 2 | Apple iPhone 11 Pro Max | Quad Lock Case |
