"""A query-local score update and an optional transfer from joint latent contrasts."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from searchfix.fix.engines import BM25Provider, _record
from searchfix.update_model import bm25, towers, transfer
from searchfix.update_model.ranking import PairEncoder, standard


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def directions(positive, negative, control, gap):
    """One vote per source query. Crossed titles control for generic relevance."""
    votes = unit(positive - negative)
    truncated = np.mean(gap > 0) < 0.05
    if truncated:
        # When the entire sample consists of mistakes, a negative label
        # predicts a high original score by construction.
        votes = votes - np.outer(gap, gap @ votes) / max(float(gap @ gap), 1e-9)
        contrasts = votes + 0.5 * unit(positive - control)
    else:
        contrasts = votes
    groups = np.arange(len(contrasts)) % 3
    # Require support after leaving out each third of the source queries.
    axes = unit(np.stack([contrasts[groups != i].mean(0) for i in range(3)]))
    # Calibrate to a typical observed contrast, before per-list standardization.
    # A tiny spread among unrelated candidates should not trigger an inversion.
    held = axes[groups]
    delta = positive - negative
    scale = np.median(np.abs(np.sum(held * delta, axis=1)))
    if not np.any(votes) or scale < 1e-9:
        return np.zeros_like(axes)
    # On mixed feedback require evidence for the direction out of fold.
    # Mistake-only samples are truncated by the base ranker, so their
    # unadjusted agreement cannot be used as an estimate of preference.
    if not truncated:
        agreement = np.sum(held * votes, axis=1)
        if agreement.sum() <= np.linalg.norm(agreement):
            return np.zeros_like(axes)
    return axes / scale


def fit_axes(encode, examples, controls, sizes, gaps, *, preview=False):
    """Average multiple comparisons per query before estimating transfer."""

    def average(encoded):
        return np.stack(
            [block.mean(0) for block in np.split(encoded, np.cumsum(sizes)[:-1])]
        )

    gaps = np.asarray(gaps)
    means = average(encode(examples).reshape(len(examples) // 2, 2, -1))
    if preview and len(sizes) < 5:
        # A preview only. No independent folds are available for very small samples.
        diff = means[:, 0] - means[:, 1]
        direction = unit(unit(diff).mean(0))
        scale = np.median(abs(diff @ direction))
        if scale < 1e-9:
            direction = np.zeros_like(direction)
        return np.tile(direction / max(scale, 1e-9), (3, 1))
    control = average(encode(controls)) if np.mean(gaps > 0) < 0.05 else None
    return directions(means[:, 0], means[:, 1], control, gaps)


def order(scores, projections, context, conservative):
    """Move a challenger only on a supported inversion, keeping all other ties stable."""
    base = standard(scores)
    signal = standard(projections.mean(axis=1))
    if context is not None:
        similarity = context @ context.T
        support = np.log(np.exp(similarity) @ np.exp(0.5 * signal))
        signal = signal + 0.5 * standard(support)
    proposal = base + 1.4 * signal
    margin = 1.7 if conservative else 0.65
    available = np.ones(len(scores), dtype=bool)
    result = []
    for _ in range(len(scores)):
        first = available.argmax()
        best = proposal.argmax()
        if proposal[best] - proposal[first] > margin and np.all(
            projections[best] - projections[first] > 0.25
        ):
            pick = best
        else:
            pick = first
        available[pick] = False
        proposal[pick] = -np.inf
        result.append(int(pick))
    return result


@dataclass
class Selective:
    encoder: PairEncoder
    axes: np.ndarray | None
    context: np.ndarray | None
    offsets: dict
    conservative: bool
    feedback: object = None
    mode: str = "safe"

    def save(self, root):
        self.encoder.save_pretrained(root / "pair_encoder")
        if self.context is not None:
            np.save(root / "context.npy", self.context, allow_pickle=False)
        return dict(
            kind="selective",
            mode=self.mode,
            **(
                {"feedback": self.feedback.save()}
                if self.feedback is not None
                else {"axes": self.axes.tolist()}
            ),
            offsets=self.offsets,
            conservative=self.conservative,
            context=self.context is not None,
            query_encoder=(
                towers.save(self.encoder.context_encoder, root / "context_encoder")
                if self.feedback is not None and self.feedback.anchors is not None
                else None
            ),
            max_length=self.encoder.max_length,
        )


def load(root, state, size):
    folder = Path(root) / "pair_encoder"
    if not folder.is_dir():
        raise ValueError("Missing local pair encoder")
    encoder = PairEncoder(folder, local_files_only=True, max_length=state["max_length"])
    from .scope import Feedback

    feedback = axes = None
    if "feedback" in state:
        feedback = Feedback.load(state["feedback"], encoder.net.config.hidden_size)
    else:
        axes = np.asarray(state["axes"], float)
        if (
            axes.shape != (3, encoder.net.config.hidden_size)
            or not np.isfinite(axes).all()
        ):
            raise ValueError("Invalid transfer axes")
    context = (
        np.load(root / "context.npy", allow_pickle=False) if state["context"] else None
    )
    if context is not None and (
        context.ndim != 2 or len(context) != size or not np.isfinite(context).all()
    ):
        raise ValueError("Invalid transfer context")
    if feedback is not None and feedback.anchors is not None:
        if (
            context is None
            or context.shape[1] != feedback.anchors.shape[2]
            or not state.get("query_encoder")
        ):
            raise ValueError("Missing or incompatible semantic context")
        encoder.context_encoder = towers.load(
            state["query_encoder"], root / "context_encoder"
        )
    offsets = state["offsets"]
    for key, row in offsets.items():
        if (
            len(key) != 64
            or not isinstance(row, dict)
            or any(
                not i.isdecimal() or int(i) >= size or not np.isfinite(value)
                for i, value in row.items()
            )
        ):
            raise ValueError("Invalid query adjustments")
    policy = state.get("mode", "safe" if feedback is not None else "adaptive")
    if (
        policy not in ("safe", "adaptive")
        or (feedback is not None and policy != "safe")
        or (feedback is None and policy == "safe" and axes.any())
    ):
        raise ValueError("Invalid transfer mode")
    return Selective(
        encoder, axes, context, offsets, state["conservative"], feedback, policy
    )


def learn(provider, rules, encoder, mode, policy="safe"):
    if isinstance(encoder, (str, Path)):
        encoder = PairEncoder(encoder, semantic=policy == "safe")
    if not isinstance(encoder, PairEncoder):
        raise TypeError("Pass a PairEncoder or a model path")
    docs = provider.documents
    titles = [d.get("title") if isinstance(d, dict) else d for d in docs]
    if not all(isinstance(t, str) and t.strip() for t in titles):
        raise ValueError(
            "Selective transfer requires a nonempty title for every document"
        )
    lookup = {
        str(d.get("id", i) if isinstance(d, dict) else i): i for i, d in enumerate(docs)
    }
    grouped = {}
    for rule in rules:
        if rule.enabled:
            grouped.setdefault(rule.query, []).append(
                (lookup[rule.prefer], lookup[rule.over])
            )
    from .scope import Feedback

    if not grouped:
        raise ValueError("Selective transfer needs feedback")
    offsets = {}
    examples = []
    exclusions = []
    for rule in rules:
        if rule.enabled and rule.origin == "manual":
            exclusions.append(rule.exclusions)
            examples.extend(
                (rule.query, titles[lookup[key]]) for key in (rule.prefer, rule.over)
            )
    controls, sizes, gaps = [], [], []
    previous = list(grouped.values())[-1][0][0]
    if policy == "adaptive":
        examples = []
    for query, pairs in grouped.items():
        ids = list(dict.fromkeys(i for pair in pairs for i in pair))
        if isinstance(provider, BM25Provider):
            scores = provider.index.get_batch_scores(provider.tokenize(query), ids)
        else:
            scores = provider._scores(query, provider.encode(query), ids)
        original = dict(zip(ids, scores))
        values = {query: original.copy()}
        bm25._project([({query: 1}, p, n) for p, n in pairs], values)
        offsets[transfer.fingerprint(query)] = {
            str(i): float(values[query][i] - original[i]) for i in ids
        }
        if policy == "adaptive":
            gaps.append(np.mean([original[p] - original[n] for p, n in pairs]))
            for p, n in pairs:
                examples.extend([(query, titles[p]), (query, titles[n])])
                controls.append((query, titles[previous]))
            previous = pairs[0][0]
            sizes.append(len(pairs))
    feedback = (
        Feedback.fit(
            encoder.encode_pairs,
            examples,
            exclusions,
            encoder.context if encoder.context_encoder is not None else None,
        )
        if examples and policy == "safe"
        else None
    )
    axes = None if feedback else np.zeros((3, encoder.net.config.hidden_size))
    if policy == "adaptive":
        axes = fit_axes(
            encoder.encode_pairs, examples, controls, sizes, gaps, preview=True
        )
    context = None
    if encoder.context_encoder is not None and not (
        policy == "adaptive" and encoder.auto_context
    ):
        context = unit(
            towers.encode(towers.resolve(encoder.context_encoder), titles)
        ).astype("float32")
    return Selective(
        encoder, axes, context, offsets, mode == "conservative", feedback, policy
    )


def rank(provider, query, scores):
    from searchfix.fix.rules import arrange

    rows = _rank(provider, query, scores)
    policies = [r for r in getattr(provider, "policies", ()) if r.query == query]
    if not policies:
        return rows
    by_id = {str(d["id"]): d for d in rows}
    return [by_id[i] for i in arrange(tuple(by_id), policies)]


def _rank(provider, query, scores):
    state = provider.transfer
    learned = isinstance(state, Selective)
    source = state.offsets.get(transfer.fingerprint(query)) if learned else None
    if source is not None:
        for i, delta in source.items():
            scores[int(i)] += delta
    ids = np.argsort(-scores, kind="stable")[: provider.depth]
    rows = [_record(provider.documents[i], i, scores[i]) for i in ids]
    if not learned:
        return transfer.apply(state, query, rows)
    if source is not None or len(rows) < 2:
        return rows
    if state.feedback is not None:
        if not state.feedback.shares_terms(query):
            return rows
        ids = ids[:10]
    titles = [r["title"] for r in rows[: len(ids)]]
    context = None if state.context is None else state.context[ids]
    if state.feedback is not None:
        permutation, _ = state.feedback.rank(
            query,
            titles,
            lambda: state.encoder(query, titles),
            state.conservative,
            context,
            request=state.encoder.context([query])[0]
            if state.feedback.anchors is not None
            else None,
            relevance=state.encoder.relevance,
        )
    elif state.axes.any():
        projections = state.encoder(query, titles) @ state.axes.T
        permutation = order(scores[ids], projections, context, state.conservative)
    else:
        return rows
    return [
        dict(rows[j], score=rows[i]["score"]) for i, j in enumerate(permutation)
    ] + rows[len(permutation) :]
