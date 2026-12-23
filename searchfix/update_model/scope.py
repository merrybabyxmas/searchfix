"""Route individual comparisons before scoring any unseen query."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .bm25 import words
from .selective import unit


def affinity(source, query):
    a, b = set(words(source)), set(words(query))
    if not a or not b:
        return 0.0
    shared = a & b
    if not (a <= b or b <= a):
        return 0.0
    return len(shared) / len(a | b)


def _consensus(votes, weights):
    """Ridge fit to local pair differences, using only accepted comparisons."""
    # Solve in the smaller space. Opposite votes have zero net effect.
    if len(votes) == 1:
        return votes[0]
    if len(votes) > votes.shape[1]:
        return 2 * np.linalg.solve(
            np.eye(votes.shape[1]) + votes.T @ (weights[:, None] * votes),
            weights @ votes,
        )
    root = np.sqrt(weights)
    design = root[:, None] * votes
    return 2 * design.T @ np.linalg.solve(np.eye(len(root)) + design @ design.T, root)


@dataclass
class Feedback:
    pairs: list
    vectors: np.ndarray
    exclusions: tuple = ()
    anchors: np.ndarray | None = None

    @classmethod
    def fit(cls, encode, examples, exclusions=(), context=None):
        pairs = [(q, a, b) for (q, a), (_, b) in zip(examples[::2], examples[1::2])]
        h = encode(examples)
        anchors = None
        if context is not None:
            texts = [text for pair in pairs for text in pair]
            anchors = context(texts).reshape(len(pairs), 3, -1)
        return cls(pairs, unit(h[::2] - h[1::2]), tuple(exclusions), anchors)

    def save(self):
        return dict(
            pairs=self.pairs,
            vectors=self.vectors.tolist(),
            exclusions=self.exclusions,
            anchors=self.anchors.tolist() if self.anchors is not None else None,
        )

    @classmethod
    def load(cls, data, dim):
        pairs = data["pairs"]
        vectors = np.asarray(data["vectors"], dtype=float)
        if (
            not pairs
            or vectors.shape != (len(pairs), dim)
            or not np.isfinite(vectors).all()
            or any(
                not isinstance(p, list)
                or len(p) != 3
                or not all(isinstance(t, str) for t in p)
                for p in pairs
            )
        ):
            raise ValueError("Invalid scoped feedback")
        exclusions = data.get("exclusions", [])
        if exclusions and (
            len(exclusions) != len(pairs)
            or any(
                not isinstance(a, list) or not all(isinstance(q, str) for q in a)
                for a in exclusions
            )
        ):
            raise ValueError("Invalid scope exclusions")
        anchors = None
        if data.get("anchors") is not None:
            anchors = np.asarray(data["anchors"], dtype="float32")
            if (
                anchors.ndim != 3
                or anchors.shape[:2] != (len(pairs), 3)
                or not anchors.shape[2]
                or not np.isfinite(anchors).all()
            ):
                raise ValueError("Invalid semantic anchors")
        return cls(pairs, vectors, tuple(exclusions), anchors)

    @cached_property
    def neighborhoods(self):
        """Fit one neighborhood per comparison."""
        q, p, n = self.anchors.transpose(1, 0, 2)
        products = unit(p + n)
        # Ridge update from the source query toward the chosen product.
        # Minimize 2||v-q||² + (v.p-1)² + (v.n)² in the two-item span.
        x = self.anchors[:, 1:]
        gram = x @ x.swapaxes(1, 2)
        residual = np.array([1.0, 0.0]) - np.einsum("ijk,ik->ij", x, q)
        beta = np.linalg.solve(gram + 2 * np.eye(2), residual[..., None])[..., 0]
        prototype = unit(q + np.einsum("ij,ijk->ik", beta, x))
        # A weak connection between the source query and its products narrows the scope.
        radius = np.clip(0.55 + 0.12 * (1 - (q * products).sum(1)), 0.55, 0.80)
        return prototype, radius, products

    @cached_property
    def source_terms(self):
        return tuple(set(words(q)) for q, _, _ in self.pairs)

    def shares_terms(self, query):
        terms = set(words(query))
        return any(terms & source for source in self.source_terms)

    def route(self, queries, embeddings):
        """Rows are queries, columns are comparisons."""
        prototype, radius, _ = self.neighborhoods
        q, p, n = self.anchors.transpose(1, 0, 2)
        rejection = np.maximum(0.0, embeddings @ (n - p).T - ((n - p) * q).sum(1))
        weights = np.maximum(0.0, embeddings @ prototype.T - radius - 0.65 * rejection)
        # Prevent a product match alone from overriding a different query intent.
        weights *= embeddings @ q.T >= 0.60
        # Semantic matches also need a shared query term.
        tokens = [set(words(name)) for name in queries]
        for j, source_terms in enumerate(self.source_terms):
            weights[:, j] *= [bool(source_terms & t) for t in tokens]
        if self.exclusions:
            for j, excluded in enumerate(self.exclusions):
                if excluded:
                    weights[:, j] *= [name not in excluded for name in queries]
        return weights

    def semantic_order(
        self, query, titles, encode, context, request, relevance, conservative
    ):
        original = list(range(len(titles)))
        weights = self.route([query], request[None, :])[0]
        if not weights.any():
            return original, []
        if context is None:
            raise ValueError("Missing semantic product embeddings")
        # Query and candidate population must independently support the same edit.
        _, p, n = self.anchors.transpose(1, 0, 2)
        _, _, products = self.neighborhoods
        weights *= np.maximum(0.0, products @ unit(context.mean(0)) - 0.25)
        active = np.flatnonzero(weights)
        if not len(active):
            return original, []
        # One drag can cross several results. Limit its total weight to one vote.
        by_source = {}
        for i in active:
            by_source.setdefault(self.pairs[i][0], []).append(i)
        for ii in by_source.values():
            weights[ii] *= weights[ii].max() / weights[ii].sum()
        w = weights[active] / weights[active].sum()
        features = encode()
        # Estimate the local preferred-minus-rejected direction in both spaces.
        # Do not renormalize the means: opposing preferences cancel.
        direction = _consensus(unit(p[active] - n[active]), w)
        pair_direction = _consensus(self.vectors[active], w)
        if np.linalg.norm(direction) < 1e-6 and np.linalg.norm(pair_direction) < 1e-6:
            return original, []
        residual = features @ pair_direction
        residual = (residual - residual.mean()) / max(0.5, float(residual.std()))
        direction_score = context @ direction
        preference = 1.25 * direction_score + 0.20 * residual
        intent = context @ (w @ products[active])
        similarity = context @ request
        density = context @ context.mean(0)
        logits = relevance(features) if relevance is not None else None
        if logits is None:
            logits = np.zeros(len(titles))
        direct = np.array(
            [
                sum(
                    weight
                    * (int(title == self.pairs[k][1]) - int(title == self.pairs[k][2]))
                    for weight, k in zip(w, active)
                )
                for title in titles
            ]
        )
        # A promotion must clear both the product-aware and relevance margins.
        scores = (
            0.5 * logits
            + 15 * similarity
            + 10 * density
            + np.log([max(1, len(t)) for t in titles])
            + 2.5 * intent
            + preference
            + 2 * direct
        )
        alternate = (
            logits
            + 15 * similarity
            + 5 * density
            + 3 * intent
            + 2.5 * direction_score
            + 0.1 * residual
        )
        # Keep ties and the remaining tail stable. Each subsequent move costs more.
        order = original.copy()
        for i in range(min(3, len(order) - 1)):
            j = i + int(scores[order[i:]].argmax())
            if scores[order[j]] - scores[order[i]] <= 2.5 + i + float(
                conservative
            ) or alternate[order[j]] - alternate[order[i]] <= 4.0 + i + float(
                conservative
            ):
                continue
            winner = titles[order[j]]
            if any(
                winner == self.pairs[k][2]
                and self.pairs[k][1] in (titles[r] for r in order[i:j])
                for k in active
            ):
                continue
            order.insert(i, order.pop(j))
        return order, sorted(by_source) if order != original else []

    def rank(
        self,
        query,
        titles,
        encode,
        conservative=False,
        context=None,
        *,
        request=None,
        relevance=None,
    ):
        """Skip the pair encoder when no comparison matches."""
        original = list(range(len(titles)))
        if len(titles) < 2:
            return original, []
        if self.anchors is not None:
            if request is None:
                raise ValueError("Missing semantic query or product embeddings")
            return self.semantic_order(
                query, titles, encode, context, request, relevance, conservative
            )
        target = set(words(query))
        support = []
        for index, ((source, good, bad), axis) in enumerate(
            zip(self.pairs, self.vectors)
        ):
            if self.exclusions and query in self.exclusions[index]:
                continue
            weight = affinity(source, query)
            if not weight:
                continue
            added = target - set(words(source))
            positive, negative = set(words(good)), set(words(bad))
            # The preferred product must support every new qualifier.
            if not added <= positive:
                continue
            support.append(
                (
                    source,
                    good,
                    bad,
                    axis,
                    weight,
                    added,
                    positive - negative - target,
                    negative - positive - target,
                )
            )
        if not support:
            return original, []
        features = encode()
        tokens = [set(words(t)) for t in titles]
        votes = {}
        for i in range(len(titles) - 1):
            for j in range(i + 1, min(i + 4, len(titles))):
                contrast = unit(features[j] - features[i])
                evidence = {}
                for source, good, bad, axis, weight, added, plus, minus in support:
                    if not added <= tokens[j]:
                        continue
                    if good in titles[i:j] and titles[j] == bad:
                        evidence.clear()
                        break
                    if good in titles[i:j] or titles[j] == bad:
                        continue
                    same = titles[j] == good
                    if i == 0 and not same:
                        continue
                    if not same and titles[i] != bad:
                        if weight < 0.5 or not (plus & tokens[j] or minus & tokens[i]):
                            continue
                    score = float(contrast @ axis)
                    threshold = 0.15 if same else 0.55
                    if context is not None:
                        # Similar candidate substitutes need less evidence.
                        threshold += 0.05 * (1 - float(context[i] @ context[j]))
                    if score < threshold + (0.1 if conservative else 0):
                        continue
                    evidence[source] = max(evidence.get(source, 0), weight * score)
                if evidence:
                    votes[i, j] = evidence
        if not votes:
            return original, []
        i, j = max(votes, key=lambda k: sum(votes[k].values()) / (k[0] + 1) ** 0.5)
        original.insert(i, original.pop(j))
        return original, sorted(votes[i, j])
