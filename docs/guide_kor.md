# SearchFix 사용 가이드

[SearchFix](../README.md) &emsp; [English](guide_eng.md) &emsp; [Examples](../examples/)

[시작하기](#시작하기) &emsp; [Studio](#studio) &emsp; [관련 검색어](#관련-검색어) &emsp; [저장과 복원](#저장과-복원) &emsp; [검색기 연결](#검색기-연결) &emsp; [개인화](#개인화) &emsp; [모델 편집](#모델-편집) &emsp; [데모](#데모)

## 시작하기

Python 3.10 이상에서 저장소 루트로 이동하세요. 처음 세 개의 Python 코드 블록은 같은 세션에서 차례로 실행하세요.

기본 패키지는 `python -m pip install .`로 설치합니다. 아래 예제에는 `.[demo]`를, 모델 편집과 외부 검색 엔진 연동을 포함한 전체 기능에는 `.[all]`을 사용하세요.

```sh
python -m pip install ".[demo]"
```

원하는 노트북의 첫 셀을 실행한 뒤 실습을 선택하세요. 아래 Python 예제는 현재 폴더에 `edits.json`을 저장합니다.

[01 Fix Search](../examples/01_Fix_Search.ipynb) &emsp; [02 Connect Models](../examples/02_Connect_Models.ipynb) &emsp; [03 Improve Ranking](../examples/03_Improve_Ranking.ipynb)

Amazon ESCI 상품의 짧은 제목으로 BM25 검색을 실행하면 케이스가 먼저 나옵니다. 상품 ID를 지정해 휴대폰을 케이스보다 앞으로 옮겨 보세요.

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

화면에 표시한 결과를 기준으로 수정할 때는 `search.move(result, rank=2, to=1)`을 사용하세요. 순위는 1부터 시작합니다. 목록이 바뀌었다면 다시 조회한 뒤 수정하세요.

미리 검색해 둔 후보가 있다면 `Batch`와 `PairEditor()`를 사용하세요. `editor.prefer(query, batch, positive, negative)`가 반환한 수정안을 미리 보고 확정할 수 있습니다.

## Studio

```sh
python -m pip install searchfix
python -m searchfix.studio
```

**Ranking flow**는 드래그할 때 원래 순위와 현재 상위 3개를 연결합니다. 막대는 순위를 나타냅니다. BERT 기반 쿼리 인코더에서 **Weight preview**를 선택하면 현재 검색어의 피드백을 복사본에 적용합니다. 가운데 연결선은 마지막 FFN 가중치의 그룹별 변화를 보여줍니다. 카드는 편집 순서를 유지하고 수정 전후 모델 점수를 표시합니다. 미리보기 가중치는 원본이나 내보내기 파일에 반영되지 않습니다.

상단 모델 메뉴에서 **Server device**를 선택하세요. **Auto**는 서버의 첫 번째 CUDA GPU, Apple MPS, CPU 순으로 선택합니다. Studio가 관리하는 신경망 인코더에 적용되며 BM25와 TF-IDF는 CPU에서 실행됩니다. 직접 등록한 검색기는 자체 설정을 따릅니다. 진행률은 완료한 배치의 처리 속도로 남은 시간을 추정합니다. 다운로드 크기를 모르는 동안에는 경과 시간을 표시합니다.

신경망 인코더와 Cross-Encoder 미리보기를 사용하려면 `python -m pip install "searchfix[encoder]"`를 실행하고 Studio를 다시 시작하세요.

### 순위 검토

기본 상품은 [Amazon ESCI](https://huggingface.co/datasets/metarank/esci)에서 가져온 제목 5,000개입니다. **Needs review**는 샘플 정답을 이용합니다. **iphone 11 pro max**를 검색하고 휴대폰을 케이스 위로 드래그하거나 방향키를 누르세요. **Products**를 누르면 전체 목록으로 돌아갑니다. 여기서 바꾼 순서는 카탈로그에만 반영됩니다.

Cross-Encoder를 연결하면 **Search impact**에서 검색어를 최대 5개까지 미리 봅니다. `coat`의 1위와 2위를 바꾼 뒤 `wool coat`와 `milk`를 각각 입력하고 **Check**를 누르세요. **Outside scope**는 원래 순위를 유지한다는 뜻입니다. 순위가 바뀌면 **Based on**에서 어떤 검색어의 피드백을 썼는지 확인하세요.

**Generalization**에서 기본값인 **Safe**와 **Adaptive**를 전환합니다. Safe는 각 피드백의 적용 범위를 확인하고 Adaptive는 공통 단어가 없는 검색어에도 선호를 전파할 수 있습니다. 전환하면 수정 내역은 유지되며 예측을 다시 계산하고 이전 평가를 초기화합니다. 내보내기 전에 다시 평가하세요. 새 세션은 Safe로 시작하고 내보낸 모델은 선택한 정책을 유지합니다.

**Accept order**를 누르면 제안 순서를 초안에 반영합니다. **Reject change**를 누르면 기존 순위를 유지하고 처음 달라진 위치의 원래 상품을 선호한다고 기록합니다. **Apply**로 추가한 규칙은 다음 예측에 쓰지 않습니다.

기본 모델은 영어 MiniLM입니다. 로컬 모델 경로는 `SEARCHFIX_PAIR_ENCODER`로 지정하세요. `--exact`로 시작하면 초기 카탈로그에서는 미리보기를 끕니다. 비슷한 검색어에서도 품질이 떨어질 수 있으니 내보내기 전에 평가 결과를 확인하세요.

### 피드백 우선순위

**Search logs**에 UTF-8 CSV를 넣으세요. 한 행은 상품 노출 한 건입니다. 기존 상품 ID, 1부터 시작하는 순위, 0 또는 1로 표시한 클릭과 구매 여부를 사용합니다. 아래는 형식 예시입니다.

```csv
query,product_id,rank,clicked,purchased
iphone 11 pro max,6579-i-1,1,0,0
iphone 11 pro max,4334-e-1,2,1,1
```

노출 수, 반응이 없는 검색, 하위 상품 클릭과 구매로 미편집 검색어를 최대 30개 추립니다. 1위와 2위의 점수 차이가 작거나 학습된 방향 사이에 의견 차이가 크면 우선순위를 높입니다. 편집 후 **Search logs**를 다시 열면 다시 계산합니다. 노출 위치에 따라 클릭률이 달라질 수 있어 로그를 정답으로 사용하지 않습니다. 로그는 세션에만 유지하며 모델 전환 시 초기화합니다. 개인정보는 제외하세요. 외부 검색기를 선택하면 검토하거나 평가할 검색어를 해당 서비스에 보냅니다.

### 평가와 내보내기

**Evaluate & export**는 정답이나 로그가 있는 검색어를 평가합니다. 직접 검색하거나 미리 본 검색어도 포함합니다. 관찰 목록과 수정 이력까지 모아 중복을 제거합니다. 규모에 따라 몇 분이 걸릴 수 있습니다. 기본 검색기와 현재 초안을 비교하며, **Unedited**는 명시적 규칙이나 검사가 있는 검색어를 제외한 진단용 지표입니다. 독립적인 실험용 평가셋은 별도로 분리하세요.

- NDCG@10은 정확 일치 3점, 대체재 1점, 그 외와 미판정 상품 0점입니다. MRR@10은 첫 정확 일치 상품의 역순위입니다. 두 지표 모두 양의 정답이 없는 검색어를 제외합니다. 판정된 상품 비율도 확인하세요.
- 하락 폭이 큰 검색어부터 열어볼 수 있습니다. 정답이 없으면 순위 변동만 확인할 수 있습니다. 하락, 잠정 예측, 평가 점수 부재 시 경고를 확인해야 내보낼 수 있습니다.
- **Commit**은 이력을 만들고 **Save**는 초안을 포함한 작업 상태를 저장합니다. **Discard**는 초안을 취소하고 **Undo commit**은 이전 버전을 복원합니다. 별도 작업은 `--workspace another.json`으로 시작합니다.
- **Export model**은 현재 초안 규칙, 로컬 인덱스, 학습된 상위 10개 재정렬 모델을 새 폴더에 저장합니다. 상품과 피드백이 포함됩니다. 임시 폴더에서 다시 로드해 평가한 모든 검색어의 상위 10개 ID와 순서가 일치할 때만 저장됩니다. 기존 폴더는 덮어쓰지 않습니다.
- 서비스에서는 `SearchFix.from_pretrained("models/shop-v1")`으로 로드합니다. 터미널에서는 `python -m searchfix.studio --check models/shop-v1 --query "iphone 11 pro max"`로 확인합니다. **Model → Saved SearchFix model**에서 다시 열면 보정을 중복 적용하지 않도록 원본 검색기와 피드백을 복원합니다. 다음 버전은 다른 이름으로 저장하세요.

Studio는 Catalog, BM25Okapi, TF-IDF, SentenceTransformer, BERT, Two-Tower, Hybrid, 로컬 FAISS와 Qdrant 프리셋을 내보낼 수 있습니다. 외부 Elasticsearch, 프레임워크, 콜백 연결은 별도의 로컬 인덱스가 필요합니다. Studio는 규칙과 재정렬 계층을 보존합니다. 아래 Python API의 가중치 수정은 별도 기능입니다.

### 모델과 상품 선택

- 상단 모델 메뉴를 연다. **Base model**은 현재 상품을 색인한다. **Saved SearchFix model**은 신뢰할 수 있는 `save_pretrained()` 폴더를 연다. `model.json`과 인덱스 파일을 함께 둔다. 시스템 폴더 선택기를 쓸 수 없으면 `models/이름/`에 복사한 뒤 페이지를 새로 고친다. 모델을 바꾸면 현재 작업을 저장하고 별도 기록을 연다. **Save**는 작업 기록을 저장하며 원본 가중치는 유지한다.
- 기본 **Catalog**에서 **Add data**를 연다. UTF-8 TXT는 한 줄에 한 제목, CSV는 첫 줄에 `id,title`, JSON은 `[{"id":"p1","title":"Wireless headphones"}]` 형식을 사용한다. 제목만 필수다. 중복 ID는 허용하지 않는다. 선택 필드인 category는 표시용이며 source_query와 grade(e/s/c/i)는 검토용이다. 교체는 편집 이력이 없을 때만 가능하다.
- 전체 연결 예제는 `pip install -e ".[all]"`로 설치한다. 인코더는 Hugging Face ID 또는 `encoders/` 아래의 폴더 이름으로 지정한다. Elasticsearch는 SEARCHFIX_ES_URL 및 SEARCHFIX_ES_INDEX와 필요시 SEARCHFIX_ES_KEY를 설정한다. 색인의 _id와 title이 상품과 일치해야 한다. 외부 검색기에는 조회 및 미리보기 검색어가 전송된다. LangChain과 LlamaIndex의 예제는 로컬 BM25를 호출한다. 직접 연결하려면 `studio(models={"provider": lambda docs: SearchFix.from_pretrained(fetch, docs)})`처럼 Catalog 기반 Studio에 팩토리를 전달한다.

## 관련 검색어

최초 수정은 원래 검색어에만 적용됩니다. `watch`에 등록한 검색어를 검토하고 휴대폰을 찾는 검색어만 승인하세요.

```python
review = search.preview()
print(review)
review.apply(["iphone 11 pro max unlocked"])
assert search("iphone 11 pro max unlocked").ids[0] == "4334-e-1"
assert search("iphone 11 pro max case").ids[0] == "6579-i-1"
```

자동 제안에서 제외할 검색어에는 `search.exclude(query)`를 사용하세요. 등록한 검색어에 대한 제안을 바로 초안에 반영하려면 `prefer`에 `generalize=True`를 전달하세요. 확정 전에는 초안을 검토하세요.

| 제안 방식 | 사용 조건 |
| --- | --- |
| `pair` | 두 상품 ID가 후보에 모두 있을 때 사용합니다. 기본값입니다. |
| `evidence` | 선호한 상품은 같고 비교 대상이 달라질 수 있습니다. |
| `contrast` | 상품 ID가 달라지면 제목의 차이를 활용합니다. |
| `validated` | 0~1 점수를 반환하는 `judge(query, id, title)` 함수를 연결합니다. 검토 중 여러 번 호출될 수 있습니다. |

`search.preview(strategy="contrast")`로 제목 차이를 기준으로 제안을 확인하세요. 새로운 검색어에도 규칙을 적용하려면 `search.compile()`로 [SearchModel](../searchfix/generalize/model.py)을 만들고 피드백별 범위를 편집하세요.

## 저장과 복원

```python
search.commit("Show the phone first")
search.save("edits.json")

live = SearchFix.load("edits.json", engine=retrieve)
assert live("iphone 11 pro max", revision="HEAD").ids[0] == "4334-e-1"
live.rollback()
assert live("iphone 11 pro max").ids[0] == "6579-i-1"
```

기본 조회에는 초안이 포함됩니다. 확정한 규칙은 `revision="HEAD"`, 원래 검색 순서는 `revision="raw"`로 조회하세요. 되돌리기 전에 초안을 `commit`으로 확정하거나 `discard`로 취소하세요. 복원 이력은 메모리에 추가되므로 유지하려면 다시 저장하세요.

| 파일 | 저장 범위 |
| --- | --- |
| `.json` | 공통 규칙, 초안, 변경 이력. 불러올 때 검토할 검색어 목록을 다시 전달하세요. |
| `.sfix` | 검토할 검색어 목록, 모드, 카탈로그, 사용자별 프로필까지 포함합니다. |

두 형식 모두 암호화되지 않으므로 비공개로 관리하세요. 로드할 때 원래 검색 함수와 어댑터를 다시 연결하세요. 저장은 한 곳에서 담당하고 서비스 조회용 인스턴스는 분리하세요. 신뢰하는 검색 모듈을 지정해 아래 명령으로 저장된 규칙을 확인할 수 있습니다.

```sh
python -m searchfix log edits.json
python -m searchfix test edits.json --provider searchfix.demo:retrieve
python -m searchfix audit edits.json --provider searchfix.demo:retrieve --json
```

## 검색기 연결

검색어 하나를 받아 고유 ID가 있는 후보를 순서대로 반환하는 함수로 `retrieve`를 교체하세요. 권한 검사와 필터링은 검색기에서 먼저 처리하세요. `.items`의 반환 순서를 유지하세요. 원래 점수로 다시 정렬하면 교정이 풀릴 수 있습니다.

| 검색기 | 연결 방법 |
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

`data`에는 인덱스와 같은 순서로 고유한 `id`와 `title`이 있는 레코드나 pandas DataFrame을 넣습니다. 열 이름이 다르면 `id_col="sku", text_col="name"`을 지정하세요. `depth`는 후보 수, `top_k`는 편집 후 표시할 개수입니다. 일반 함수는 검색기로 해석합니다. 모호하면 `backend="provider"` 또는 `backend="dense"`로 지정하세요. 원시 응답은 `adapter="bm25s"`처럼 연결합니다. SDK는 `.[engines]`, 트랜스포머는 `.[encoder]`로 설치하세요.

- `search.info()`로 연결 방식을 확인하고 `search(query, top_k=5)` 또는 `search([q1, q2])`로 검색합니다. 결과는 `.head(3)`, `.ids`, `.titles`, `.scores`, `.to_dict()`, `.to_pandas()`로 살펴봅니다. 점수는 원 검색기의 값입니다.
- 매번 새로 조회한 `result`로 `search.move(result, rank=2, to=1)`, `search.swap(result, rank=1, with_rank=3)`, `search.pin(result, rank=1)`, `search.remove(result, rank=2)` 중 하나를 실행하세요. 고정과 숨김은 해당 검색어에서만 작동하며 모델에 함께 저장됩니다.
- `search.preview(query)`로 영향을 보고 `search.explain(query)`로 순위와 규칙을 확인합니다. `search.generalize()`는 `watch=[...]` 검색어에 대한 제안만 만듭니다. 검토한 뒤 적용하세요.
- `search.commit("Fix ranking")` 후 `search.history()`, `search.undo()`, `search.redo()`로 이력을 관리합니다. `search.reset()`은 전체 규칙 제거를 준비합니다. `commit` 또는 `discard`로 마무리하세요.
- `result = search(query, user="alice")`에서 이동한 뒤 `search.commit("My order", user="alice")`로 개인 순위를 저장합니다. 개인 수정은 `.sfix` 작업 공간에만 보존되며 공유 모델에는 포함되지 않습니다.

### 검색 모델 내보내기

아래 예제에서 검색기 생성 줄만 바꾸면 다른 모델에도 같은 순서로 적용할 수 있습니다.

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

메모리에서 독립 모델을 만들려면 `editor.update_model()`를 사용하세요. 원본 인덱스를 유지하고 후보를 뽑기 전에 두 문서의 단어별 점수 기여도를 조정합니다. 단어를 공유하는 다른 검색어도 바뀔 수 있으므로 중요한 검색어는 별도로 검증하세요. 정확한 검색어 범위나 제외 조건이 필요하면 기존 규칙 방식을 사용하세요.

기본으로 활성화된 초안까지 반영합니다. 확정한 수정만 사용하려면 `revision="HEAD"`를 지정하세요. `generalize=True`를 지정하면 피드백에 따라 전체 카탈로그의 반복 단어 포화도와 앞쪽 단어의 가중치도 조정합니다. 적용 전 별도 검색어로 검증하세요.

내보내려면 `rank_bm25.BM25Okapi`, 인덱스 순서에 맞는 JSON 호환 문서와 `str.split` 또는 `"words"`(소문자 단어 추출)가 필요합니다. `bm25.json`에는 문서, 수정된 단어별 점수, 토큰화 방식, 후보 수가 저장되므로 비공개로 보관하세요. SearchFix와 NumPy만으로 복원하고 다시 편집할 수 있습니다. 전체 가중치를 다시 조정하려면 원본 인덱스가 필요합니다. 이력, 프로필, 롤백을 위한 작업 공간은 따로 저장하세요.

### 새로운 검색어로 일반화하기

`update_model(generalize=True)`는 벡터 수정의 영향을 매우 유사한 검색어로 제한합니다. 제목을 사용할 수 있는 서로 다른 검색어가 5개 이상이면 원래 점수 차이의 영향을 제거한 뒤 제목 일치 특성의 가중치도 학습합니다. 이 가중치는 기존에 수정하지 않은 검색어에서 `depth` 이내의 후보에만 적용합니다. 최종 순위는 `model(query)`로 확인하세요. 내부 인덱스는 1차 검색 점수를 반환합니다.

`generalize="conservative"`는 추가 점수의 표준편차를 후보 점수 표준편차의 0.3배로 제한합니다. 순위 변동을 줄여도 개선이 보장되지는 않으므로 별도 검색어로 검증하세요. 피드백을 추가할 때는 전체 이력이 있는 편집기에서 다시 학습하세요. 저장 폴더에는 수정한 검색어의 해시도 포함되므로 비공개로 보관하세요.

### 피드백마다 적용 범위 정하기

`searchfix[encoder]`를 설치하고 원본 편집기에서 순위를 한 번 이상 바꾸세요. 모든 상품에 제목이 필요합니다.

```python
def build_selective_model(editor, mode="safe"):
    from searchfix import SearchFix

    model = editor.update_model(mode=mode)
    path = f"selective_{mode}"
    model.save_pretrained(path)
    return SearchFix.from_pretrained(path)
```

기존 v0.3.1 공통 선호 방식을 쓰려면 `mode="adaptive"`를 지정하세요. 서로 다른 피드백 검색어가 5개 미만이면 기존 Studio 미리보기 추정 방식을 사용하므로 결과를 주의해서 확인하세요. `editor.save_pretrained(path, mode="safe")`로 바로 내보낼 수도 있습니다. Safe의 기본 인코더 호출은 `editor.update_model(generalize=True, pair_encoder=PairEncoder())`와 같습니다. 모드와 쌍 인코더를 생략한 기존 경량 API의 동작은 유지합니다. 모드별로 원본 편집기에서 새로 만드세요. Python에서 Adaptive는 검색 깊이까지, Studio에서는 두 모드 모두 상위 10개까지 평가합니다.

기본 PairEncoder는 all-MiniLM-L6-v2로 검색어와 두 상품의 제목을 읽습니다. 올린 상품과 내린 상품을 구분해 피드백마다 별도의 벡터를 학습합니다. Safe에서는 공통 단어가 있고 검색 의도와 후보 상품이 모두 비슷할 때만 순위를 다시 계산합니다.

조건을 통과한 피드백만 모아 선호를 추정합니다. 한 검색어에서 여러 상품을 지나쳐도 한 번의 의견으로 계산합니다. 순위가 바뀌면 Studio의 **Based on** 또는 **Shared preference from**에 참고한 검색어가 표시됩니다. MS MARCO Cross-Encoder는 관련성을 따로 평가합니다. 점수 차이가 충분한 상품만 상위 세 자리로 올립니다. 직접 수정한 순위가 우선합니다.

내보낸 모델에는 피드백을 준 검색어와 제외한 검색어, 상품 제목이 들어갑니다. 폴더를 비공개로 관리하세요. 기존에 저장한 모델은 이전 방식을 유지합니다. 새 방식을 쓰려면 편집기에서 다시 내보내세요.

모드와 함께 `generalize="conservative"`를 지정하면 교체에 필요한 점수 차이를 높입니다. 더 많은 변경을 허용하려면 `True`를 사용하세요. 첫 실행 때 모델 두 개를 내려받습니다. 새 검색어는 매번 임베딩하고 조건을 통과한 검색어만 Safe에서 상위 10개 상품에 Cross-Encoder를 실행합니다. 별도 체크포인트에는 `PairEncoder(path, context_encoder=encoder)`로 의미 인코더를 연결하세요. 생략하면 단어가 겹치는지 확인합니다. 기본 쌍 인코더는 영어용이며 저장 폴더에 포함됩니다. 다시 불러올 때도 인코더 의존성이 필요합니다. 원본 가중치는 유지하며 `update_weights=True`와 함께 사용할 수 없습니다. 피드백이 늘면 원본 편집기에서 전체 이력으로 다시 만드세요.

### 저장되는 모델과 조건

- **BM25**는 단어별 점수와 문서를 저장합니다. **Hybrid**는 후보를 자르기 전에 BM25 점수와 정규화된 입력 기반 내적 점수를 가중합합니다. 원본과 같은 토큰화 방식을 사용하세요.
- **Dense와 Two-Tower**는 고정된 문서 벡터, 검색어 인코더, 피드백으로 얻은 검색어 변환 가중치를 저장합니다. 저장한 문서를 검색할 때 문서 인코더는 필요 없습니다. BERT는 패딩을 제외한 평균 풀링을 사용합니다. 두 상품의 상대 순위만 지정하므로 1위까지 보장하지는 않습니다.
- **내부 가중치 수정**은 선택 사항입니다. 호환되는 FP32 BERT 또는 BERT 기반 SentenceTransformer의 원본 편집기에서 `editor.update_model(update_weights=True)`를 호출하세요. 복사본의 마지막 FFN 가중치를 수정하고 모든 활성 비교를 검증합니다. 수정이 불필요하거나 검증에 실패하면 오류를 반환합니다. 문서 벡터는 유지합니다.
- **FAISS와 Qdrant**는 전체 벡터를 로컬에서 전수 검색하는 모델로 변환합니다. 순차 ID의 Flat IP/L2 또는 이름 없는 Cosine, Dot, Euclid 컬렉션을 지원합니다. 내보내는 동안 쓰기를 중지하세요. Qdrant의 모든 포인트를 읽으므로 전체 행렬을 담을 메모리가 필요합니다.
- **Elasticsearch, LangChain, LlamaIndex와 사용자 함수**는 내보낼 때 접근이 허용된 전체 문서가 `data=`에 필요합니다. 로컬 BM25로 재구축하며 `encoder=`를 주면 벡터 검색으로 재구축합니다. 원격 분석기, 필터, 권한, 임의의 랭킹 코드는 복제되지 않습니다. 서비스에서 권한 검사를 다시 적용하세요. 원본에는 쓰지 않습니다.

새 폴더나 빈 폴더에 저장하세요. 편집기에서 바로 `save_pretrained()`를 호출해도 됩니다. 신뢰하는 경로만 로드하세요. 독립 저장할 검색어 인코더는 표준 SentenceTransformer, 토크나이저를 갖춘 BERT 또는 내장 분석기를 쓰는 학습된 TfidfVectorizer여야 합니다. 복원 시 해당 라이브러리를 설치하세요. 임의의 파이썬 함수는 메모리에서만 지원합니다. 수정 이력은 `save()`와 `SearchFix.load(..., engine=...)`로 관리하세요.

## 개인화

[01 Fix Search](../examples/01_Fix_Search.ipynb)의 첫 셀을 실행하고 11번에서 컨트롤러, 모자, 크레용별로 Red, Blue, Skip을 선택하세요. 취향에 따라 운동화 순위가 어떻게 달라지는지 확인할 수 있습니다.

실제 데이터는 ID, 상품군, 임베딩의 행 순서를 맞춰 `IndividualSpace.fit(ids, groups, embeddings, version="v1")`으로 구성하세요. 제목도 활용하려면 `.[personalize]`를 설치하고 `titles`를 전달하세요. 검색 점수는 클수록 관련성이 높아야 합니다. 기본 모드는 `auto`입니다. 상위 결과를 더 보호하려면 `safe`, 기존 순위에 대한 가산점을 없애려면 `aggressive`를 사용하세요.

카탈로그를 연결한 후 `user = search.user(user_id)`로 프로필을 열고 `event = user.prefer(positive_id, negative_id)`로 선택을 기록하세요. 한 상품에는 `user.like(id)` 또는 `user.dislike(id)`를 사용하세요. 개인 피드백은 즉시 반영됩니다. `user.disable(event)`로 잠시 끄고 `user.enable(event)`로 다시 켤 수 있습니다. 삭제하려면 `user.remove(event)`를 호출하세요. 변경 후에는 다시 저장하세요. 공통 규칙을 롤백해도 개인 피드백은 유지됩니다. 명시한 공통 규칙이 우선합니다.

데모 상품으로 한 가지 선호를 기록하고 되돌려 보세요.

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

## 모델 편집

| 목적 | 시작점 |
| --- | --- |
| 개인 피드백별 적용 범위 편집 | [PersonalProfile](../searchfix/personalize/profile.py) |
| 공통 구매 이력으로 프로필 생성 | [CollaborativeSpace](../searchfix/personalize/model.py) |
| 피드백에서 다른 검색어용 규칙 생성 | [search.compile](../searchfix/fix/workspace.py) |
| 모델로 수정 이유 추출 | [reason_extractor](../searchfix/generalize/extraction.py) |
| 검색어 임베딩 편집과 저장 | [EditableEncoder](../searchfix/update_model/encoder.py) |
| 여러 검색어의 공통 수정 방향 활용 | [SubspaceEncoder](../searchfix/update_model/subspace.py) |
| 한 번 조회한 후보 재정렬 | [OnePassRanker](../searchfix/update_model/ranking.py) |

일반 규칙 수정은 인코더 가중치를 변경하지 않습니다. [02 Connect Models](../examples/02_Connect_Models.ipynb)에서 MiniLM을 사용하려면 첫 셀에서 `PRETRAINED=True`로 설정한 뒤 `from_pretrained`의 `tfidf`를 `st`로 바꾸세요. UMAP에는 `.[map]`이 필요합니다. 검색어와 제목은 승인된 모델 제공자에게만 전송하세요.

우선순위 비교는 `prefer()`로 기록합니다. 검색 편집기와 사용자 프로필에는 상품 ID를, 인코더에는 문서 텍스트를 전달하세요. 컴파일한 모델, 적용 범위를 지원하는 인코더, 개인 프로필은 `edit_scopes({event_id: {"include": ["phone"]}})`로 범위를 바꿀 수 있습니다. 반환된 복사본을 사용하세요.

검색 모델과 인코더는 `save_pretrained()`와 `from_pretrained()`를 지원합니다. Transfer에서 JSON 문자열은 `dumps()`와 `loads()`로 처리합니다. 공통 선택 이력으로 선호 공간을 만들려면 `.[personalize]`를 설치하세요.

## 데모

```sh
python -m pip install ".[demo]"
python -m searchfix.demo
```

브라우저에서 달력, 휴대폰, 운동화 사례를 실행하세요. Hugging Face 원본에서 상품을 다시 추출하려면 `--source hub`, JSON 출력에는 `--check`를 붙이세요. [오프라인 데모](demo.html?raw=true)는 저장된 결과를 재생합니다.

날짜는 [Python Holidays](https://holidays.readthedocs.io/)에서 가져옵니다. [상품 14개](../searchfix/assets/data/esci.json)는 [Metarank ESCI](https://huggingface.co/datasets/metarank/esci/tree/e70e188295ea831f4979b99a49dc319830e44fb2)의 제목과 검색어를 [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)에 따라 추출하고 상품군과 위치 기반 ID를 추가한 자료입니다. 사용자의 선택은 시연용으로 구성했습니다.
