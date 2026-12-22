"""Read-only summaries of the query tower. Never mutate the serving index."""

import numpy as np

from searchfix.update_model.towers import BertTower
from searchfix.update_model.vector import VectorIndex

from .runtime import progress


def projection(index):
    if not isinstance(index, VectorIndex):
        return None
    encoder = index.encoder
    if isinstance(encoder, BertTower):
        model = encoder.model
    elif type(encoder).__module__.startswith("sentence_transformers.") and hasattr(
        encoder, "__getitem__"
    ):
        model = getattr(encoder[0], "auto_model", None)
    else:
        return None
    if getattr(getattr(model, "config", None), "model_type", None) == "bert":
        return model.encoder.layer[-1].output.dense
    return None


def inspect_weights(index, query, rules):
    """Measure the last FFN on a copy fitted to this query's comparisons."""
    from searchfix.update_model.weights import fit_backbone

    source = projection(index)
    if source is None or source.in_features < 6 or source.out_features < 5:
        raise ValueError("Select a BERT-based query encoder.")
    active = [rule for rule in rules if rule.enabled and rule.query == query]
    progress("Preparing query", 0, 3)
    edited = index
    if active:
        progress("Fitting preview copy", 1, 3)
        edited = fit_backbone(index.updated(active, False), active)
    target = projection(edited)
    progress("Measuring activations", 2, 3)

    def measure(provider, layer):
        values = []

        def capture(module, inputs, output):
            for x in (inputs[0], output):
                values.append(x.detach().float().square().mean((0, 1)).cpu().numpy())

        hook = layer.register_forward_hook(capture)
        try:
            scores = provider.get_scores(query)
        finally:
            hook.remove()
        return values, scores

    previous, before = measure(index, source)
    _, original = previous
    (updated, output), after = measure(edited, target) if active else (previous, before)
    delta = (target.weight.detach() - source.weight.detach()).float().cpu().numpy()
    # Sort by signed change along the largest response to avoid cancellation.
    h = np.array_split(np.argsort(delta[np.linalg.norm(delta, axis=1).argmax()]), 6)
    o = np.array_split(np.argsort(delta[:, np.linalg.norm(delta, axis=0).argmax()]), 5)

    def rms(values, groups):
        return [float(np.sqrt(values[g].mean())) for g in groups]

    visible = np.union1d(np.argsort(-before)[:100], np.argsort(-after)[:100])
    return dict(
        changed=bool(active),
        inputs=rms(updated, h),
        outputs=rms(output, o),
        baseline=rms(original, o),
        edges=[[float(delta[np.ix_(j, i)].mean()) for j in o] for i in h],
        scores={
            str(index.documents[i]["id"]): [float(before[i]), float(after[i])]
            for i in visible
        },
    )
