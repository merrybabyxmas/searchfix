<details open>
<summary><strong>Why I built SearchFix</strong> · English · Scroll sideways →</summary>

<table>
  <tr>
    <td align="center"><img src="docs/story/en/01.png" width="304" alt="Why I built SearchFix"><br><sub>                                     1 / 8                                     </sub></td>
    <td align="center"><img src="docs/story/en/02.png" width="304" alt="The model usually gets the ranking right. Say, 99% of the time."><br><sub>                                     2 / 8                                     </sub></td>
    <td align="center"><img src="docs/story/en/03.png" width="304" alt="Sometimes I’d rank things differently. That’s the other 1%."><br><sub>                                     3 / 8                                     </sub></td>
    <td align="center"><img src="docs/story/en/04.png" width="304" alt="Retraining for that 1% takes more code, data and compute."><br><sub>                                     4 / 8                                     </sub></td>
    <td align="center"><img src="docs/story/en/05.png" width="304" alt="Could I just fix the ranking myself?"><br><sub>                                     5 / 8                                     </sub></td>
    <td align="center"><img src="docs/story/en/06.png" width="304" alt="Move C above B, changing A B C to A C B."><br><sub>                                     6 / 8                                     </sub></td>
    <td align="center"><img src="docs/story/en/07.png" width="304" alt="Use SearchFix with LangChain, Sentence Transformers, BERT, FAISS or BM25."><br><sub>                                     7 / 8                                     </sub></td>
    <td align="center"><img src="docs/story/en/08.png" width="304" alt="So I built SearchFix. Thanks for reading!"><br><sub>                                     8 / 8                                     </sub></td>
  </tr>
</table>

</details>

<details>
<summary><strong>SearchFix를 개발한 이유</strong> · 한국어 · 옆으로 밀어 보기 →</summary>

<table>
  <tr>
    <td align="center"><img src="docs/story/ko/01.png" width="304" alt="SearchFix를 개발한 이유"><br><sub>                                     1 / 8                                     </sub></td>
    <td align="center"><img src="docs/story/ko/02.png" width="304" alt="지금 모델들은 이미 추천을 잘 해준다. 99% 정도는."><br><sub>                                     2 / 8                                     </sub></td>
    <td align="center"><img src="docs/story/ko/03.png" width="304" alt="하지만 아주 약간은 내 생각과 다르기도 하다. 1% 정도."><br><sub>                                     3 / 8                                     </sub></td>
    <td align="center"><img src="docs/story/ko/04.png" width="304" alt="그 1%를 위해 코드 작성과 데이터셋 구축, 학습을 반복하는 건 비효율적이다."><br><sub>                                     4 / 8                                     </sub></td>
    <td align="center"><img src="docs/story/ko/05.png" width="304" alt="모델을 간편하게 수정할 수 없을까?"><br><sub>                                     5 / 8                                     </sub></td>
    <td align="center"><img src="docs/story/ko/06.png" width="304" alt="C를 B 위로 직접 옮겨 A B C 순위를 A C B로 바꾼다."><br><sub>                                     6 / 8                                     </sub></td>
    <td align="center"><img src="docs/story/ko/07.png" width="304" alt="LangChain, Sentence Transformers, BERT, FAISS, BM25 등과 호환되도록 했다."><br><sub>                                     7 / 8                                     </sub></td>
    <td align="center"><img src="docs/story/ko/08.png" width="304" alt="그래서 SearchFix를 만들었습니다. 감사합니다!"><br><sub>                                     8 / 8                                     </sub></td>
  </tr>
</table>

</details>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/merrybabyxmas/searchfix/main/searchfix/assets/images/logo_dark.png">
    <img src="https://raw.githubusercontent.com/merrybabyxmas/searchfix/main/searchfix/assets/images/logo.png" alt="SearchFix" width="320">
  </picture>
</p>

<p align="center">
  <strong>Fix search rankings without retraining your model.</strong><br>
  Drag a result into place. Check what changes for similar searches.
</p>

<p align="center">
  <a href="https://pypi.org/project/searchfix/">PyPI</a> &emsp;
  <a href="https://github.com/merrybabyxmas/searchfix/blob/main/docs/guide_eng.md">English guide</a> &emsp;
  <a href="https://github.com/merrybabyxmas/searchfix/blob/main/docs/guide_kor.md">한국어 가이드</a>
</p>

<p align="center">
  <a href="docs/assets/sneakers.gif"><img src="docs/assets/sneakers.gif" width="49%" alt="Men's blue trainers — move the men's sneakers from second to first, above the women's high tops."></a>
  <a href="docs/assets/screen-protector.gif"><img src="docs/assets/screen-protector.gif" width="49%" alt="iPhone 11 Pro Max 화면 보호필름 — move the screen protector from third to first, above the phone and case."></a>
</p>

<p align="center">
  <sub>Both demos show how a single edit changes MiniLM weights and search scores.</sub>
</p>

## Quickstart

Install SearchFix with Python 3.10 or later.

```sh
pip install searchfix
```

Open [Studio](docs/guide_eng.md#studio) and try a search across 5,000 sample products.

```sh
python -m searchfix.studio
```

For neural models and GPU selection, install `pip install "searchfix[encoder]"`.

## Try it in Colab

Start with **01 Fix Search**. Run the first cell once, then jump to any example. The three notebooks also ship with the Python package. To locate the installed copies, run `python -c "from importlib.resources import files; print(files('searchfix') / 'examples')"`. Copy them to a writable folder before editing.

| Notebook | What you'll do | |
| :--- | :--- | :---: |
| [**01 Fix Search**](https://github.com/merrybabyxmas/searchfix/blob/main/examples/01_Fix_Search.ipynb) | Move a phone above its case, preview related searches, and undo the edit. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/merrybabyxmas/searchfix/blob/main/examples/01_Fix_Search.ipynb) |
| [**02 Connect Models**](https://github.com/merrybabyxmas/searchfix/blob/main/examples/02_Connect_Models.ipynb) | Connect a search engine, save Safe and Adaptive models, and verify their rankings after reload. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/merrybabyxmas/searchfix/blob/main/examples/02_Connect_Models.ipynb) |
| [**03 Improve Ranking**](https://github.com/merrybabyxmas/searchfix/blob/main/examples/03_Improve_Ranking.ipynb) | Compare Safe and Adaptive on new queries after 1, 3, and 5 edits. | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/merrybabyxmas/searchfix/blob/main/examples/03_Improve_Ranking.ipynb) |

## Move the phone above its case

Run this example in [Colab](https://colab.research.google.com/github/merrybabyxmas/searchfix/blob/main/examples/02_Connect_Models.ipynb) or install the example dependencies locally.

```sh
pip install searchfix pandas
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

## Choose how edits affect other searches

Install `pip install "searchfix[encoder]"` for Cross-Encoder generalization. In Studio, use **Generalization** in the impact panel. Switching modes refreshes predictions and clears the previous evaluation. Review the results again before exporting.

| Mode | Behavior |
| --- | --- |
| **Safe** (default for Cross-Encoder generalization) | Require a shared query term, similar intent and supporting products. Two scores must agree before a candidate moves into the top three. |
| **Adaptive** | Use the shared ranking direction from v0.3.1. It can affect unrelated queries. Check a sample of them before export. |

Build each model from the same edited search instance. The default models target English and download on first use.

```python
def compare_modes(search):
    from searchfix import PairEncoder

    safe = search.update_model(generalize=True, pair_encoder=PairEncoder())
    adaptive = search.update_model(mode="adaptive")
    return safe, adaptive
```

The shortcut `search.update_model(mode="safe")` selects the default encoder. You can also call `search.save_pretrained("safe_model", mode="safe")` and reload with `SearchFix.from_pretrained("safe_model")`. A saved model keeps its policy. Rebuild from the editor to switch. Existing `update_model()` and `generalize=True` calls without a mode or pair encoder keep their lightweight behavior.
