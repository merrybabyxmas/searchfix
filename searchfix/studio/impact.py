"""Read-only, latest-revision preview. The model worker never accesses a live editor."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from searchfix.update_model.bm25 import words
from searchfix.update_model.ranking import PairEncoder
from searchfix.update_model.selective import fit_axes

from .release import StudioModel, permutation
from .runtime import Progress, progress, reporter, resolve_device


class LiveImpact:
    def __init__(self, encoder, device="auto"):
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

    def schedule(self, app, catalog, query, watched, issues):
        try:
            return self._schedule(app, catalog, query, watched, issues)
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
        if axes is not None and self.encoder.context_encoder is not None:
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

    def _schedule(self, app, catalog, query, watched, issues, audit=False):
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
                grouped.setdefault(r.query, []).append((r.prefer, r.over))
        status = dict(count=len(grouped), phase="idle")
        if not grouped or not query or self.encoder is None:
            return status
        docs = catalog.documents
        lookup = {d["id"]: i for i, d in enumerate(docs)}
        examples, controls, sizes, gaps = [], [], [], []
        previous = list(grouped.values())[-1][0][0]
        for q, pairs in grouped.items():
            ids = [lookup[item] for pair in pairs for item in pair]
            scores = np.array(catalog.scores(q, ids)).reshape(-1, 2)
            gaps.append(float(np.mean(scores[:, 0] - scores[:, 1])))
            sizes.append(len(pairs))
            examples.extend((q, docs[i]["title"]) for i in ids)
            controls.extend([(q, docs[lookup[previous]]["title"])] * len(pairs))
            previous = pairs[0][0]
        targets = []
        queries = dict.fromkeys([*watched, *[v[0] for v in issues]])
        if not audit and not any(q and q not in protected for q in queries):
            # A new unlabelled catalog has no search log. Probe title phrases.
            for pairs in reversed(list(grouped.values())):
                for item in pairs[0]:
                    tokens = words(docs[lookup[item]]["title"])
                    for phrase in (" ".join(tokens[:2]), *tokens[:2]):
                        if phrase and phrase not in protected:
                            queries[phrase] = None
                if len(queries) > 5:
                    break
        for n, q in enumerate(queries):
            if audit and n % 10 == 0:
                progress("Retrieving candidates", n, len(queries))
            if not q or q in protected:
                continue
            ids = catalog.lookup(q)[:10]
            titles = [docs[i]["title"] for i in ids]
            scores = catalog.scores(q, ids) if ids else []
            targets.append((q, titles, scores, [docs[i]["id"] for i in ids]))
            if not audit and len(targets) == 5:
                break
        self.job = self.pool.submit(
            self.predict,
            self.serial,
            examples,
            controls,
            sizes,
            gaps,
            targets,
            reporter.get() if audit else None,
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

    def warmup(self):
        if isinstance(self.encoder, str):
            self.encoder = PairEncoder(self.encoder, device=resolve_device(self.device))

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
        self, serial, examples, controls, sizes, gaps, targets, notify_audit=None
    ):
        start = perf_counter()
        self.warmup()

        def encode(pairs):
            return self.encode(pairs, serial)

        axes = fit_axes(encode, examples, controls, sizes, gaps, preview=True)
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
        track("Checking related searches", 0, len(targets))
        for q, titles, scores, ids in targets:
            if serial != self.serial:
                raise RuntimeError("Superseded preview")
            features = (
                encode([(q, t) for t in titles])
                if len(titles) > 1 and axes.any()
                else None
            )
            perm = permutation(
                scores, axes, lambda: features, self.context(titles) if titles else None
            )
            disagreement = 0.0
            if features is not None:
                winners = np.argmax(features @ axes.T, axis=0)
                disagreement = 1.0 - float(np.bincount(winners).max()) / len(winners)
            rows.append(
                dict(
                    query=q,
                    titles=titles,
                    perm=perm,
                    ids=ids,
                    disagreement=disagreement,
                )
            )
            track("Checking related searches", len(rows), len(targets))
        return dict(
            phase="ready",
            abstain=not axes.any(),
            rows=rows,
            ms=round(1000 * (perf_counter() - start)),
        )
