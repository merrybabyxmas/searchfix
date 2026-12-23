"""Read-only, latest-revision preview. The model worker never accesses a live editor."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from searchfix.update_model.ranking import DEFAULT_MODEL, PairEncoder
from searchfix.update_model.scope import Feedback, affinity
from searchfix.update_model.selective import fit_axes

from .release import StudioModel, permutation
from .runtime import Progress, progress, reporter, resolve_device


class LiveImpact:
    def __init__(self, encoder, device="auto", mode="safe"):
        if mode not in ("safe", "adaptive"):
            raise ValueError("Invalid generalization mode")
        self.mode = mode
        self.device = device
        self.progress = None
        self.encoder = encoder
        self.pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="studio-preview"
        )
        self.cache = OrderedDict()
        self.job = None
        self.serial = 0
        self.context_cache = OrderedDict()
        self.axes = None

    def close(self):
        self.serial += 1
        self.pool.shutdown(wait=False, cancel_futures=True)

    def schedule(self, app, catalog, query, watched, issues, probe=""):
        try:
            return self._schedule(app, catalog, query, watched, issues, probe=probe)
        except Exception as exc:
            return dict(
                phase="error",
                count=len(
                    {r.query for r in app.rules if r.enabled and r.origin == "manual"}
                ),
                message=f"Preview unavailable for this catalog: {exc}"[:220],
            )

    def review(self, app, catalog, queries):
        from .review_model import evaluate

        self._schedule(app, catalog, True, queries, [], audit=True)
        if self.job is None:
            axes = None
            rows = []
        else:
            rows = self.job.result()["rows"]
            axes = self.axes
        report, expected = evaluate(app, catalog, rows, queries)
        context = None
        if axes is not None and self.use_context():
            context = np.vstack(
                [
                    self.context([d["title"] for d in catalog.documents[i : i + 256]])
                    for i in range(0, len(catalog.documents), 256)
                ]
            )
        return (
            report,
            StudioModel(catalog, app.rules, axes, self.encoder, context),
            expected,
        )

    def _schedule(self, app, catalog, query, watched, issues, audit=False, probe=""):
        self.serial += 1
        self.progress = None
        if self.job:
            self.job.cancel()
            self.job = None
        grouped = {}
        protected = set()
        for r in app.rules:
            protected.add(r.query)
            if r.enabled and r.origin == "manual":
                grouped.setdefault(r.query, []).append((r.prefer, r.over, r.exclusions))
        status = dict(count=len(grouped), phase="idle")
        if not grouped or not query or self.encoder is None:
            return status
        docs = catalog.documents
        lookup = {d["id"]: i for i, d in enumerate(docs)}
        examples = [
            (q, docs[lookup[item]]["title"])
            for q, pairs in grouped.items()
            for pair in pairs
            for item in pair[:2]
        ]
        exclusions = [pair[2] for pairs in grouped.values() for pair in pairs]
        adaptive = None
        if self.mode == "adaptive":
            controls, sizes, gaps = [], [], []
            previous = list(grouped.values())[-1][0][0]
            for name, pairs in grouped.items():
                indices = [lookup[item] for pair in pairs for item in pair[:2]]
                scores = np.asarray(catalog.scores(name, indices)).reshape(-1, 2)
                gaps.append(float(np.mean(scores[:, 0] - scores[:, 1])))
                sizes.append(len(pairs))
                controls.extend([(name, docs[lookup[previous]]["title"])] * len(pairs))
                previous = pairs[0][0]
            adaptive = (controls, sizes, gaps)
        targets = []
        queries = dict.fromkeys([*watched, *[v[0] for v in issues]])
        semantic = (
            isinstance(self.encoder, str) and self.encoder == DEFAULT_MODEL
        ) or getattr(self.encoder, "context_encoder", None) is not None
        if not audit:
            # Always answer an explicit check, including an out-of-scope one.
            # Never send arbitrary recent searches through a remote provider.
            queries.update(dict.fromkeys(getattr(catalog, "grades", {})))
            if probe:
                queries[probe] = None
            weights = {
                q: max(affinity(source, q) for source in grouped)
                for q in queries
                if q and q not in protected
            }
            ordered = sorted(weights, key=lambda q: (q != probe, -weights[q]))
            if adaptive:
                queries = [
                    q
                    for q in ordered
                    if not hasattr(catalog, "provider") or q in watched or q == probe
                ][:5]
            elif semantic and not hasattr(catalog, "provider"):
                # Snapshot local hits on the editor thread. The worker scores
                # query embeddings in batches before evaluating the best five.
                queries = ordered[:256]
            elif semantic:
                # Bound calls to external services to explicitly watched queries.
                allowed = set(watched)
                queries = [q for q in ordered if q in allowed or q == probe][:5]
            else:
                queries = [q for q in ordered if weights[q] or q == probe][:5]
        for n, q in enumerate(queries):
            if audit and n % 10 == 0:
                progress("Retrieving candidates", n, len(queries))
            if not q or q in protected:
                continue
            ids = catalog.lookup(q)[:10]
            titles = [docs[i]["title"] for i in ids]
            targets.append(
                (
                    q,
                    titles,
                    [docs[i]["id"] for i in ids],
                    catalog.scores(q, ids) if adaptive and ids else [],
                )
            )
        self.job = self.pool.submit(
            self.predict,
            self.serial,
            examples,
            exclusions,
            targets,
            audit,
            probe,
            reporter.get() if audit else None,
            adaptive,
        )
        return dict(status, phase="loading")

    def result(self):
        if self.job is None:
            return dict(phase="idle")
        if not self.job.done():
            return dict(phase="loading", progress=self.progress)
        try:
            return self.job.result()
        except Exception as exc:
            return dict(phase="error", message=str(exc)[:220])

    def encode(self, pairs, serial):
        missing = list(dict.fromkeys(k for k in pairs if k not in self.cache))
        for i in range(0, len(missing), 16):
            if serial != self.serial:
                raise RuntimeError("Superseded preview")
            batch = missing[i : i + 16]
            self.cache.update(zip(batch, self.encoder.encode_pairs(batch), strict=True))
        values = np.stack([self.cache[k] for k in pairs])
        for k in pairs:
            self.cache.move_to_end(k)
        while len(self.cache) > 4096:
            self.cache.popitem(last=False)
        return values

    def use_context(self):
        return self.encoder.context_encoder is not None and not (
            self.mode == "adaptive" and getattr(self.encoder, "auto_context", False)
        )

    def warmup(self):
        if isinstance(self.encoder, str):
            self.encoder = PairEncoder(
                self.encoder,
                device=resolve_device(self.device),
                semantic=self.mode == "safe",
            )

    def context(self, titles):
        from searchfix.update_model import towers
        from searchfix.update_model.selective import unit

        tower = self.encoder.context_encoder
        if tower is None:
            return None
        if isinstance(tower, str):
            tower = towers.resolve(tower)
            self.encoder.context_encoder = tower
        pending = [t for t in titles if t not in self.context_cache]
        if pending:
            values = unit(towers.encode(tower, pending)).astype("float32")
            self.context_cache.update(zip(pending, values, strict=True))
        result = np.stack([self.context_cache[t] for t in titles])
        while len(self.context_cache) > 4096:
            self.context_cache.popitem(last=False)
        return result

    def predict(
        self,
        serial,
        examples,
        exclusions,
        targets,
        audit,
        probe,
        notify_audit=None,
        adaptive=None,
    ):
        start = perf_counter()
        self.warmup()

        def encode(pairs):
            return self.encode(pairs, serial)

        semantic = not adaptive and self.use_context()
        axes = (
            fit_axes(encode, examples, *adaptive, preview=True)
            if adaptive
            else Feedback.fit(
                encode, examples, exclusions, self.context if semantic else None
            )
        )
        rows = []
        self.axes = axes

        def notify(event):
            if serial == self.serial:
                self.progress = event
                if notify_audit and (
                    event["done"] % 10 == 0 or event["done"] == event["total"]
                ):
                    notify_audit(event["stage"], event["done"], event["total"])

        track = Progress(notify)
        requests = {}
        if semantic and targets:
            ranked = []
            for start_index in range(0, len(targets), 64):
                if serial != self.serial:
                    raise RuntimeError("Superseded preview")
                track("Matching search intent", start_index, len(targets))
                batch = targets[start_index : start_index + 64]
                names = [row[0] for row in batch]
                embeddings = self.context(names)
                requests.update(zip(names, embeddings))
                if not audit:
                    for weight, row in zip(
                        axes.route(names, embeddings).max(axis=1), batch
                    ):
                        if weight > 0 or row[0] == probe:
                            ranked.append((row[0] != probe, -weight, row))
            if not audit:
                targets = [row for _, _, row in sorted(ranked)[:5]]
        track("Checking related searches", 0, len(targets))
        for q, titles, ids, scores in targets:
            if serial != self.serial:
                raise RuntimeError("Superseded preview")
            if adaptive:
                features = (
                    encode([(q, t) for t in titles])
                    if len(titles) > 1 and axes.any()
                    else None
                )
                perm = permutation(
                    scores,
                    axes,
                    lambda: features,
                    self.context(titles) if titles and self.use_context() else None,
                )
                disagreement = 0.0
                if features is not None:
                    winners = np.argmax(features @ axes.T, axis=0)
                    disagreement = 1.0 - float(np.bincount(winners).max()) / len(
                        winners
                    )
                rows.append(
                    dict(
                        query=q,
                        titles=titles,
                        perm=perm,
                        ids=ids,
                        disagreement=disagreement,
                    )
                )
                track("Checking other searches", len(rows), len(targets))
                continue
            request = requests.get(q)
            if semantic:
                matched = axes.route([q], request[None, :])[0] > 0
            else:
                matched = [bool(affinity(s, q)) for s, _, _ in axes.pairs]
            related = any(matched)
            features = None

            def candidate_features():
                nonlocal features
                features = encode([(q, t) for t in titles])
                return features

            perm, sources = axes.rank(
                q,
                titles,
                candidate_features,
                context=self.context(titles) if related and titles else None,
                request=request,
                relevance=getattr(self.encoder, "relevance", None),
            )
            disagreement = 0.0
            if features is not None:
                winners = np.argmax(features @ axes.vectors[matched].T, axis=0)
                disagreement = 1.0 - float(np.bincount(winners).max()) / len(winners)
            rows.append(
                dict(
                    query=q,
                    titles=titles,
                    perm=perm,
                    sources=sources,
                    related=features is not None,
                    ids=ids,
                    disagreement=disagreement,
                )
            )
            track("Checking related searches", len(rows), len(targets))
        return dict(
            phase="ready",
            semantic=semantic,
            rows=rows,
            ms=round(1000 * (perf_counter() - start)),
        )
