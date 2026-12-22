"""Portable reranker. Only numbers, text, and rules are serialized."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from searchfix.fix import history
from searchfix.fix.history import _digest, write_json
from searchfix.fix.results import Snapshot
from searchfix.fix.rules import StaleResult
from searchfix.generalize import extraction, feedback, routing
from searchfix.generalize.ranking import signal_matrix
from searchfix.generalize.scopes import ScopeMap, _encode, _update_scopes


def _hash(texts):
    a = np.zeros((len(texts), 512))
    for v, t in zip(a, texts):
        s = " " + t.casefold().strip() + " "
        for i in range(len(s) - 2):
            v[
                int.from_bytes(
                    hashlib.sha256(s[i : i + 3].encode()).digest()[:2], "big"
                )
                % 512
            ] += 1
    return a


def _weight(x):
    return x / max(np.linalg.norm(x), 1e-9)


def _check(c):
    if c["policy"] not in (
        "local",
        "balanced",
        "evidence",
        "feedback",
        "percentile",
        "reason",
    ):
        raise ValueError("Invalid policy")
    if not 0 <= c["minimum"] <= 1 or not 0 <= c["strength"] <= 5:
        raise ValueError("Bad scope parameters")
    if c["score"] is not None and not isinstance(c["score"], str):
        raise TypeError("Use a numeric field name")
    if c["depth"] is not None and (type(c["depth"]) is not int or c["depth"] < 2):
        raise ValueError("Depth must be at least 2")


class SearchModel(ScopeMap):
    """Copy-on-edit, versioned search pipeline. Rebind external code on load."""

    @classmethod
    def build(
        cls,
        ws,
        *,
        embed=None,
        encoder_id=None,
        base_id="default",
        minimum=None,
        background=None,
        reasoner=None,
        strength=1.0,
        policy="local",
        score=None,
        depth=5,
        verify=None,
        verifier_id=None,
        top_only=True,
    ):
        if not isinstance(base_id, str) or not base_id:
            raise ValueError("Name the provider")
        if embed is not None and not encoder_id:
            raise ValueError("Name the encoder version")
        if embed is None and encoder_id is not None:
            raise ValueError("Provide the encoder")
        if bool(verify) != bool(verifier_id):
            raise ValueError("Name and supply the verifier together")
        if verify and not top_only:
            raise ValueError("Verification requires top_only")
        if (policy == "reason") != (reasoner is not None):
            raise ValueError("Provide reasoner only with reason policy")
        signed = policy in ("feedback", "percentile", "reason")
        if minimum is None:
            minimum = 0.0 if signed else 0.45
        if not signed and background is not None:
            raise ValueError(
                "Background is used by feedback, reason and percentile only"
            )
        config = dict(
            base_id=base_id,
            encoder_id=encoder_id,
            verifier_id=verifier_id,
            minimum=minimum,
            strength=strength,
            policy=policy,
            score=score,
            depth=depth,
            top_only=top_only,
        )
        _check(config)
        encode = embed or _hash
        if signed:
            refs = feedback.background_lists(
                ws, background, lambda texts: _encode(encode, texts)
            )
        edits = []
        from dataclasses import asdict

        for r in ws.rules:
            if not r.enabled or r.origin != "manual":
                continue
            ids, rows = ws._source(r.query)
            if r.prefer not in ids or r.over not in ids:
                raise StaleResult(r.query)
            labels = ws._labels(rows)
            ts = [labels[r.prefer], labels[r.over]]
            if not all(t.strip() for t in ts):
                raise ValueError("Need product titles")
            vs = _encode(encode, [r.query, *ts])
            direction = _weight(vs[1] - vs[2])
            a, b = signal_matrix(r.query, ts, vs[1:] @ vs[0])
            # Features are query-relative while the product contrast is directional.
            w = _weight((a - b) * [1, 1, 1, 1, 4])
            edits.append(
                dict(
                    id=_digest(r.key)[:16],
                    source=r.query,
                    prefer=r.prefer,
                    over=r.over,
                    source_vector=vs[0].tolist(),
                    direction=direction.tolist(),
                    weights=w.tolist(),
                    include={},
                    exclude={},
                    minimum=minimum,
                    strength=strength,
                )
            )
            if signed:
                pair = feedback.attributes(r.query, ts, vs[1:] @ vs[0])
                edits[-1]["preference"], edits[-1]["reference_count"] = (
                    feedback.fit_edit(
                        refs, ids.index(r.prefer), ids.index(r.over), pair[0] - pair[1]
                    )
                )
            if policy == "reason":
                code = reasoner(r.query, *ts)
                ra, rb = extraction.features(r.query, ts, vs[1:] @ vs[0])
                edits[-1].update(code=code, support=extraction.evidence(code, ra - rb))
        payload = dict(
            format="searchfix-model-1",
            parent=None,
            config=config,
            rules=[asdict(r) for r in ws.rules],
            edits=edits,
        )
        return cls(ws, encode, verify, payload)

    def __init__(self, ws, embed, verify, payload):
        self._data = payload
        self._embed = embed
        self._verify = verify
        self._rules = history.restore(payload["rules"])
        self._ws = ws
        self._protected = {r.query for r in self._rules}
        self.version = _digest(payload)
        self._gates = routing.build_gates(payload["edits"])

    @property
    def edits(self):
        return tuple(
            {
                k: deepcopy(e[k])
                for k in (
                    "id",
                    "source",
                    "prefer",
                    "over",
                    "minimum",
                    "strength",
                    "include",
                    "exclude",
                )
            }
            for e, _, _ in self._gates
        )

    def edit_scopes(self, changes):
        """Apply changes keyed by feedback ID and return a new model."""
        data = deepcopy(self._data)
        data["parent"] = self.version
        _update_scopes(data["edits"], changes, self._embed)
        return type(self)(self._ws, self._embed, self._verify, data)

    @property
    def parent(self):
        return self._data["parent"]

    @property
    def config(self):
        return deepcopy(self._data["config"])

    def suggest_scopes(self):
        """Return a separate candidate model. Preserve manual anchors on conflicts."""
        return self.edit_scopes(routing.suggest_scopes(self._gates))

    def diff(self, other, queries):
        """Compare two versions on a single provider response per query."""
        from searchfix.fix.results import Diff

        if isinstance(queries, str):
            queries = [queries]
        if self.config["base_id"] != other.config["base_id"]:
            raise ValueError("Different base providers")
        out = []
        for q in queries:
            source = self._ws._source(q)
            a = self._compute(q, source)[0]
            b = other._compute(q, source)[0]
            if a.ids != b.ids:
                out.append(Diff(q, a.ids, b.ids, dict(zip(a.ids, a.labels))))
        return tuple(out)

    def matches(self, q):
        return {
            e["id"]: s
            for e, s in routing.route(self._gates, q, _encode(self._embed, [q])[0])
        }

    def _compute(self, q, source=None):
        from searchfix.fix.workspace import _get

        ids, rows = self._ws._source(q) if source is None else source
        labels = self._ws._labels(rows)
        cfg = self._data["config"]

        advantage = 0.0
        details = {}

        def output(order, reason, hits=()):
            return Snapshot(
                q,
                order,
                tuple(rows[d] for d in order),
                tuple(labels[d] for d in order),
                ids,
                self,
            ), dict(
                query=q,
                reason=reason,
                advantage=advantage,
                regions=[e["id"] for e, s in hits],
                before=ids,
                after=order,
                **details,
            )

        if q in self._protected:
            return output(self._ws._order(q, ids, self._rules), "protected")
        if len(ids) < 2:
            return output(ids, "short")
        v = _encode(self._embed, [q])[0]
        hits = routing.route(self._gates, q, v)
        if not hits and cfg["policy"] != "balanced":
            return output(ids, "outside")
        n = min(len(ids), cfg["depth"] or len(ids))
        ts = [labels[d] for d in ids[:n]]
        if not all(t.strip() for t in ts):
            raise ValueError("Need product titles")
        docs = _encode(self._embed, ts)
        f = signal_matrix(q, ts, docs @ v)
        scores = (
            np.arange(len(ids), 0, -1, dtype=float)
            if cfg["score"] is None
            else np.array([_get(rows[d], cfg["score"]) for d in ids], float)
        )
        if not np.isfinite(scores).all() or np.any(np.diff(scores) > 0):
            raise ValueError("Scores must be finite and descending")
        base = (scores[:n] - scores[0]) / (np.ptp(scores) or 1.0)
        adjusted = base.copy()
        if cfg["policy"] == "balanced":
            adjusted += f @ np.array([0.23, 0.38, 0.46, 0.14, 2.5])
        if cfg["policy"] in ("feedback", "percentile", "reason"):
            adjusted = feedback.feedback_scores(
                "feedback" if cfg["policy"] == "reason" else cfg["policy"],
                feedback.attributes(q, ts, docs @ v),
                base,
                [e for e, _ in hits],
            )
            if cfg["policy"] == "reason":
                bonus = extraction.bonus(q, ts, docs @ v, [e for e, _ in hits])
                details["reason_bonus"] = dict(
                    zip(ids[:n], bonus.tolist(), strict=True)
                )
                adjusted += bonus
        elif hits:
            total = 0.0
            extra = np.zeros(n)
            for e, s in hits:
                vote = (f * [1, 1, 1, 1, 4]) @ e["weights"] * 0.14 + docs @ e[
                    "direction"
                ] * 0.42
                extra += s**3 * vote * e["strength"]
                total += s**3
            if cfg["policy"] == "evidence":
                # Only transfer positive evidence for matching attributes.
                # Preserve signed product contrasts locally, never penalize exact matches globally.
                X = np.array([np.maximum(0, e["weights"]) for e, s in hits])
                relevance = np.array([s**2 for e, s in hits])
                mass = relevance @ X
                support = (relevance * np.array([e["strength"] for e, s in hits])) @ X
                # Shrink toward a shared match prior *only inside* selected regions.
                avg = np.average([e["strength"] for e, s in hits], weights=relevance)
                calibrated = 2 * (support + 0.25 * avg) / (mass + 0.25 + 0.08)
                adjusted += f @ (calibrated * [0.23, 0.38, 0.46, 0.14, 2.5])
                adjusted += extra / max(total, 1.0)
            else:
                adjusted += extra / max(total, 0.18)
        idx = np.argsort(-adjusted, kind="stable")
        j = int(idx[0])
        advantage = float(adjusted[j] - adjusted[0])
        if cfg["top_only"]:
            if not j:
                return output(ids, "kept", hits)
            if self._verify:
                result = self._verify(q, ts[j], tuple(ts[:j]))
                if (result[0] if isinstance(result, tuple) else result) != "pass":
                    return output(ids, "abstain", hits)
            order = (ids[j],) + ids[:j] + ids[j + 1 :]
        else:
            order = tuple(ids[i] for i in idx) + ids[n:]
        return output(order, "ranked" if order != ids else "kept", hits)

    def __call__(self, q):
        return self._compute(q)[0]

    def explain(self, q):
        return self._compute(q)[1]

    def reasons(self):
        return tuple(
            dict(
                id=e["id"],
                query=e["source"],
                code=e["code"],
                meaning=extraction.KINDS[e["code"]],
                supported=any(e["support"]),
            )
            for e, _, _ in self._gates
            if "code" in e
        )

    def contributions(self):
        """Signed rank-matched evidence, before aggregation or product scoring."""
        return tuple(
            dict(
                id=e["id"],
                query=e["source"],
                references=e["reference_count"],
                vote=tuple(
                    e["preference"][:5]
                    if self.config["policy"] in ("feedback", "reason")
                    else e["preference"]
                ),
            )
            for e, _, _ in self._gates
            if "preference" in e
        )

    def shortlist(self, queries, limit):
        """Offline review queue. Select at most limit new promotions by score gap."""
        if (
            type(limit) is not int
            or limit < 0
            or isinstance(queries, str)
            or not self.config["top_only"]
        ):
            raise ValueError(
                "Supply a query collection and a nonnegative top-only budget"
            )
        rows = [self.explain(q) for q in dict.fromkeys(queries)] if limit else []
        return tuple(
            sorted(
                (r for r in rows if r["reason"] == "ranked"),
                key=lambda r: -r["advantage"],
            )[:limit]
        )

    def save(self, path):
        write_json(path, dict(version=self.version, model=self._data))

    @classmethod
    def load(
        cls,
        path,
        search_fn,
        *,
        embed=None,
        encoder_id=None,
        base_id="default",
        verify=None,
        verifier_id=None,
        **kwargs,
    ):
        from searchfix.fix.workspace import Workspace

        doc = json.loads(Path(path).read_text(encoding="utf8"))
        data = doc["model"]
        if data["format"] != "searchfix-model-1" or _digest(data) != doc["version"]:
            raise ValueError("Corrupt or incompatible model")
        c = data["config"]
        _check(c)
        if (
            (encoder_id, base_id, verifier_id)
            != (c["encoder_id"], c["base_id"], c["verifier_id"])
            or bool(embed) != bool(encoder_id)
            or bool(verify) != bool(verifier_id)
        ):
            raise ValueError("Rebind matching encoder, provider and verifier")
        fn = embed or _hash
        if data["edits"]:
            es = data["edits"]
            if not np.allclose(
                _encode(fn, [e["source"] for e in es]),
                [e["source_vector"] for e in es],
                atol=1e-5,
            ):
                raise ValueError("Encoder output changed")
        return cls(Workspace(search_fn, **kwargs), fn, verify, data)
