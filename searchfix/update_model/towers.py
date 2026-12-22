"""Query towers that can run without a live vector store or a Python pickle."""

from copy import deepcopy
from pathlib import Path

import numpy as np


def encode(tower, texts):
    if hasattr(tower, "encode"):
        result = tower.encode(texts)
    elif hasattr(tower, "transform"):
        result = tower.transform(texts)
    else:
        result = tower(texts)
    if hasattr(result, "toarray"):
        result = result.toarray()
    matrix = np.asarray(result, dtype=np.float64)
    if (
        matrix.ndim != 2
        or len(matrix) != len(texts)
        or not matrix.shape[1]
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("Expected a finite embedding matrix with one row per text")
    return matrix


def resolve(encoder):
    if isinstance(encoder, (str, Path)):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(str(encoder))
    return encoder


class BertTower:
    """Attention-mask mean pooling over a Hugging Face base model."""

    def __init__(self, model, tokenizer=None, *, local=False):
        if isinstance(model, (str, Path)):
            from transformers import AutoModel, AutoTokenizer

            if tokenizer is None:
                tokenizer = AutoTokenizer.from_pretrained(
                    str(model), local_files_only=local
                )
            model = AutoModel.from_pretrained(
                str(model),
                local_files_only=local,
                **({"use_safetensors": True} if local else {}),
            )
        if tokenizer is None:
            raise ValueError("Pass tokenizer= with a BERT model instance")
        self.model = deepcopy(model).eval() if model.training else model
        self.tokenizer = tokenizer

    def encode(self, texts):
        import torch

        chunks = []
        with torch.inference_mode():
            for start in range(0, len(texts), 32):
                batch = self.tokenizer(
                    texts[start : start + 32],
                    padding=True,
                    truncation=True,
                    max_length=min(
                        self.model.config.max_position_embeddings,
                        self.tokenizer.model_max_length,
                    ),
                    return_tensors="pt",
                ).to(self.model.device)
                hidden = self.model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1)
                chunks.append(
                    ((hidden * mask).sum(1) / mask.sum(1).clamp_min(1))
                    .float()
                    .cpu()
                    .numpy()
                )
        return np.concatenate(chunks)


def save(tower, root):
    if isinstance(tower, BertTower):
        tower.model.save_pretrained(root, safe_serialization=True)
        tower.tokenizer.save_pretrained(root)
        return {"kind": "bert"}
    if type(tower).__module__.startswith("sentence_transformers."):
        from sentence_transformers import SentenceTransformer

        if isinstance(tower, SentenceTransformer):
            tower.save(str(root), safe_serialization=True)
            return {"kind": "sentence_transformer"}
    if type(tower).__module__.startswith("sklearn."):
        from sklearn.feature_extraction.text import TfidfVectorizer

        if type(tower) is TfidfVectorizer:
            params = tower.get_params()
            params.pop("vocabulary")
            params["dtype"] = np.dtype(params["dtype"]).name
            if (
                any(callable(x) for x in params.values())
                or params["input"] != "content"
            ):
                raise TypeError("Only built-in TF-IDF text analyzers are portable")
            return dict(
                kind="tfidf",
                params=params,
                vocabulary={k: int(v) for k, v in tower.vocabulary_.items()},
                idf=tower.idf_.tolist() if tower.use_idf else None,
            )
    raise TypeError(
        "Portable query towers require SentenceTransformer, BERT or a fitted TfidfVectorizer. Python callbacks cannot be exported."
    )


def load(config, root):
    kind = config["kind"]
    if kind in ("bert", "sentence_transformer") and not root.is_dir():
        raise ValueError("Missing local query encoder")
    if kind == "bert":
        return BertTower(root, local=True)
    if kind == "sentence_transformer":
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(
            str(root), local_files_only=True, trust_remote_code=False
        )
    if kind == "tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer

        params = dict(config["params"])
        if params["input"] != "content" or params["dtype"] not in (
            "float32",
            "float64",
        ):
            raise ValueError("Invalid TF-IDF configuration")
        params["dtype"] = np.dtype(params["dtype"]).type
        params["ngram_range"] = tuple(params["ngram_range"])
        tower = TfidfVectorizer(vocabulary=config["vocabulary"], **params)
        tower.fit([""])
        if config["idf"] is not None:
            tower.idf_ = np.asarray(config["idf"], dtype=params["dtype"])
        return tower
    raise ValueError("Unknown query tower")
