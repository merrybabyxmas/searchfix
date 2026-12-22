"""Opt-in approximate edit of an existing BERT FFN. No autograd or optimizer."""

from copy import deepcopy
from pathlib import Path

import numpy as np

from searchfix.generalize.scopes import _encode


def export_bert(editor, path, *, preserve=(), ridge=0.01, shared_shifts=None):
    """Fit pooled FFN shifts, checking actual source margins after LayerNorm."""
    import torch
    from sentence_transformers.models import Normalize, Pooling

    if (
        shared_shifts is None and editor.config["policy"] != "linear"
    ) or editor._base is None:
        raise ValueError("Use a native linear encoder without dynamic gates")
    if isinstance(preserve, str) or not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Expected a list of anchors and positive ridge")
    model = deepcopy(editor._base).eval()
    transformer = getattr(model[0], "auto_model", None)
    if (
        len(model) not in (2, 3)
        or (len(model) == 3 and not isinstance(model[2], Normalize))
        or not isinstance(model[1], Pooling)
        or not model[1].pooling_mode_mean_tokens
        or getattr(getattr(transformer, "config", None), "model_type", None) != "bert"
        or getattr(model, "default_prompt_name", None)
        or getattr(model, "truncate_dim", None)
    ):
        raise ValueError("Requires a plain BERT mean-pooling encoder")
    layer = transformer.encoder.layer[-1].output.dense
    if (
        not isinstance(layer, torch.nn.Linear)
        or layer.out_features != model.get_sentence_embedding_dimension()
        or layer.weight.dtype != torch.float32
    ):
        raise ValueError("Requires an fp32 BERT FFN with matching embedding dimension")
    edits, _, shifts = editor._factors()
    if shared_shifts is not None:
        shifts = shared_shifts
    if not edits or not np.any(shifts):
        raise ValueError("No nonzero edits")
    qs = [e["source"] for e in edits]
    anchors = list(dict.fromkeys(preserve))
    if set(anchors) & set(qs) or not all(
        isinstance(q, str) and q.strip() for q in anchors
    ):
        raise ValueError("Supply distinct, non-source anchor queries")
    texts = qs + anchors
    keys = []
    # Capture the actual input to the final FFN projection, before its residual.
    with torch.no_grad():
        for start in range(0, len(texts), 16):
            batch = model.tokenize(texts[start : start + 16])
            batch = {k: v.to(layer.weight.device) for k, v in batch.items()}
            mask = batch["attention_mask"].unsqueeze(-1).float()

            def capture(module, args):
                keys.append(
                    ((args[0] * mask).sum(1) / mask.sum(1)).cpu().double().numpy()
                )

            handle = layer.register_forward_pre_hook(capture)
            try:
                model(batch)
            finally:
                handle.remove()
    k = np.vstack(keys)
    target = np.pad(shifts, ((0, len(anchors)), (0, 0)))
    gram = k @ k.T
    reg = ridge * np.trace(gram) / len(k)
    dw = np.linalg.solve(gram + reg * np.eye(len(k)), target).T @ k
    original = layer.weight.detach().clone()
    change = torch.as_tensor(dw, dtype=original.dtype, device=original.device)
    diff = _encode(editor._docs, [e["prefer"] for e in edits]) - _encode(
        editor._docs, [e["over"] for e in edits]
    )
    wanted = np.array([e["margin"] for e in edits])

    def evaluate():
        gap = (_encode(model.encode, qs) * diff).sum(1)
        return float(np.mean(np.maximum(0, wanted - gap) ** 2)), int((gap > 0).sum())

    before, passed = evaluate()
    best = (before, 0.0, passed)
    with torch.no_grad():
        for step in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
            layer.weight.copy_(original + step * change)
            loss, correct = evaluate()
            if correct >= passed and loss < best[0]:
                best = loss, step, correct
        if not best[1]:
            raise ValueError("No verified source improvement. No model exported")
        layer.weight.copy_(original + best[1] * change)
    Path(path).mkdir(parents=True, exist_ok=False)
    model.save(str(path))
    return dict(
        layer=f"encoder.layer.{len(transformer.encoder.layer) - 1}.output.dense.weight",
        shape=list(original.shape),
        sources=len(qs),
        anchors=len(anchors),
        scale=best[1],
        loss_before=before,
        loss_after=best[0],
        correct_before=passed,
        correct_after=best[2],
    )


def fit_backbone(index, rules):
    """Move a fitted query projection into a copy of the last BERT FFN."""
    from copy import copy

    import torch

    from searchfix.update_model.towers import BertTower

    out = copy(index)
    tower = out.encoder = deepcopy(index.encoder)
    if isinstance(tower, BertTower):
        base = tower.model
    elif type(tower).__module__.startswith("sentence_transformers."):
        base = getattr(tower[0], "auto_model", None)
    else:
        raise ValueError("Weight updates require a BERT query tower")
    if getattr(getattr(base, "config", None), "model_type", None) != "bert":
        raise ValueError("Weight updates require a BERT backbone")
    layer = base.encoder.layer[-1].output.dense
    if (
        layer.weight.dtype != torch.float32
        or layer.out_features != out.vectors.shape[1]
    ):
        raise ValueError("Expected an fp32 BERT FFN matching the index dimension")
    active = [r for r in rules if r.enabled]
    if not active or len(index.anchors) != len(active):
        raise ValueError("Fit weights from the original tower with active feedback")
    ids = {str(d["id"]): i for i, d in enumerate(index.documents)}
    keys = []

    def capture(module, args):
        keys.append(args[0][0].mean(0).detach().cpu().double().numpy())

    handle = layer.register_forward_pre_hook(capture)
    try:
        # Single-query batches avoid padding and tower-specific batch sorting.
        x = np.stack([out._query(r.query) for r in active])
    finally:
        handle.remove()
    if len(keys) != len(active):
        raise ValueError("Unsupported BERT execution path")
    targets = np.stack([out._kernel(v) @ out.shifts for v in x])
    if not np.any(targets):
        raise ValueError("No weight change required for these preferences")
    keys = np.stack(keys)
    gram = keys @ keys.T
    ridge = 0.01 * np.trace(gram) / len(keys)
    delta = np.linalg.solve(gram + ridge * np.eye(len(keys)), targets).T @ keys
    delta = torch.as_tensor(delta, device=layer.weight.device, dtype=layer.weight.dtype)
    out.anchors, out.shifts, out.powers = (
        out.anchors[:0],
        out.shifts[:0],
        out.powers[:0],
    )
    original = layer.weight.detach().clone()

    def satisfied(rule):
        scores = out._scores(
            rule.query, out._query(rule.query), [ids[rule.prefer], ids[rule.over]]
        )
        return scores[0] > scores[1] + 1e-6

    with torch.no_grad():
        for scale in (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64):
            layer.weight.copy_(original + scale * delta)
            if all(satisfied(r) for r in active):
                return out
    raise ValueError(
        "BERT weight update could not satisfy all comparisons. Use the default projection."
    )
