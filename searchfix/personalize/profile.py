"""Aggregate and individually editable user profiles."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from searchfix.fix.history import write_json
from searchfix.generalize.scopes import EditableScopes
from searchfix.personalize.feedback import (
    candidate_signals,
    choice_vector,
    record_event,
    update_terms,
)
from searchfix.personalize.ranking import (
    EVIDENCE_POLICIES,
    evidence,
    protection,
    rank_collaborative,
    rank_individual,
    reserve,
    standard,
    top_indices,
)
from searchfix.personalize.routing import agreement_stats, gate, route, select_feedback


class CollaborativeProfile:
    """One user's aggregate. Supply comparable base log-scores, larger is better."""

    def __init__(self, space):
        self.space = space
        self.total = np.zeros(space.vectors.shape[1])
        self.count = 0

    def prefer(self, positive, negative):
        return self._record(positive, over=negative)

    def like(self, item):
        return self._record(item)

    def _record(self, chosen, *, over=None):
        v = choice_vector(self.space, chosen, over)
        self.total += v
        self.count += 1
        return self

    def _payload(self):
        return dict(
            schema=self.space.profile_schema,
            version=self.space.version,
            total=self.total.tolist(),
            count=self.count,
        )

    def save(self, path):
        write_json(path, self._payload())

    @classmethod
    def load(cls, path, space):
        profile = space.profile()
        if type(profile) is not cls:
            raise ValueError("Profile type does not match the catalog")
        profile._restore(json.loads(Path(path).read_text(encoding="utf8")))
        return profile

    def _restore(self, data):
        v = np.asarray(data["total"], dtype=float)
        n = data["count"]
        if (
            data["schema"] != self.space.profile_schema
            or data["version"] != self.space.version
            or v.shape != self.total.shape
            or not np.isfinite(v).all()
            or type(n) is not int
            or n < 0
            or (not n and np.any(v))
        ):
            raise ValueError("Invalid or incompatible profile")
        self.count, self.total = n, v

    def search(self, query, retrieve, *, k=10, depth=64, strength=0.7):
        """One call. Retrieve already eligible candidates with id and score keys."""
        if not 1 <= k <= depth or not np.isfinite(strength) or strength < 0:
            raise ValueError("Invalid depth, k or strength")
        rows = list(retrieve(query, depth))[:depth]
        return rank_collaborative(rows, self.space, self.total, self.count, strength, k)


class IndividualProfile(CollaborativeProfile):
    """Supports positive choices and explicit preferred-over-rejected pairs."""

    def __init__(self, space):
        super().__init__(space)
        self.lexical = {}

    def _record(self, chosen, *, over=None):
        super()._record(chosen, over=over)
        update_terms(self.space, self.lexical, chosen, over)
        return self

    def _payload(self):
        return dict(
            super()._payload(),
            terms=self.space.words.shape[1] if self.space.words is not None else 0,
            lexical=list(self.lexical.items()),
        )

    def _restore(self, data):
        super()._restore(data)
        if data["terms"] != (
            self.space.words.shape[1] if self.space.words is not None else 0
        ):
            raise ValueError("Incompatible vocabulary")
        for j, value in data["lexical"]:
            if (
                type(j) is not int
                or not 0 <= j < data["terms"]
                or not np.isfinite(float(value))
                or not self.count
            ):
                raise ValueError("Invalid lexical profile")
            self.lexical[j] = float(value)

    def rerank(self, rows, *, strength=1.0):
        return rank_individual(
            rows, self.space, self.total, self.count, self.lexical, strength
        )

    def search(self, query, retrieve, *, k=10, depth=256, strength=1.0):
        if not 1 <= k <= depth or not np.isfinite(strength) or strength < 0:
            raise ValueError("Invalid k, depth or strength")
        return self.rerank(list(retrieve(query, depth))[:depth], strength=strength)[:k]


class PersonalProfile(EditableScopes):
    """Retain private feedback IDs so each event can be routed, edited or removed."""

    config = {"policy": "routed"}
    _protected = ()

    def __init__(self, space, *, embed=None, encoder_id=None, policy="balanced"):
        reserve(0.0, 10, policy)
        if (embed is None) != (encoder_id is None) or (
            embed is not None
            and (
                not callable(embed)
                or not isinstance(encoder_id, str)
                or not encoder_id.strip()
            )
        ):
            raise ValueError("Supply both embed and a stable encoder_id")
        self.space = space
        self._embed = embed
        self._data = dict(
            schema="scoped-solo/1",
            catalog=space.version,
            encoder=encoder_id,
            policy=policy,
            edits=[],
        )

    @property
    def edits(self):
        return tuple(
            {k: deepcopy(v) for k, v in e.items() if k != "source_vector"}
            for e in self._data["edits"]
        )

    def prefer(self, positive, negative, *, source=None, minimum=0.0, strength=1.0):
        """Record an ordered pair and return its event ID."""
        return self._record(
            positive, over=negative, source=source, minimum=minimum, strength=strength
        )

    def like(self, item, **options):
        return self._record(item, **options)

    def dislike(self, item, **options):
        return self._record(item, negative=True, **options)

    def _record(self, chosen, **options):
        return record_event(
            self.space, self._data["edits"], self._embed, chosen, **options
        )

    def disable(self, key):
        self._find(key)["enabled"] = False

    def enable(self, key):
        self._find(key)["enabled"] = True

    def remove(self, key):
        self._data["edits"].remove(self._find(key))

    def map(self, queries, path="regions.html", *, method="auto"):
        if not self._embed or any(not e["source"] for e in self.edits):
            raise ValueError("Map requires embed and a source query per event")
        return super().map(queries, path, method=method)

    def save(self, path):
        write_json(path, self._data)

    @classmethod
    def load(cls, path, space, *, embed=None, encoder_id=None):
        data = json.loads(Path(path).read_text(encoding="utf8"))
        if (
            data["schema"] != "scoped-solo/1"
            or data["catalog"] != space.version
            or data["encoder"] != encoder_id
        ):
            raise ValueError("Incompatible catalog or encoder")
        obj = cls(space, embed=embed, encoder_id=encoder_id, policy=data["policy"])
        for e in data["edits"]:
            uid = obj._record(
                e["prefer"],
                over=e["over"],
                negative=e.get("negative", False),
                source=e["source"],
                minimum=e["minimum"],
                strength=e["strength"],
            )
            if uid != e["id"] or type(e["enabled"]) is not bool:
                raise ValueError("Invalid event")
            if not e["enabled"]:
                obj.disable(uid)
            if e["include"] or e["exclude"]:
                obj = obj.edit_scopes(
                    {uid: {k: list(e[k]) for k in ["include", "exclude"]}}
                )
        return obj

    def rerank(self, query, rows, *, k=10, strength=1.0, explain=False):
        if (
            not isinstance(query, str)
            or not query.strip()
            or k < 1
            or strength < 0
            or not np.isfinite(strength)
        ):
            raise ValueError("Invalid request")
        rows = list(rows)
        scores = np.array([r["score"] for r in rows], dtype=float)
        if scores.ndim != 1 or not np.isfinite(scores).all():
            raise ValueError("Invalid scores")
        order = np.argsort(-scores, kind="stable")
        rows = [rows[j] for j in order]
        k = min(k, len(rows))
        scores = standard(scores[order]) if rows else scores
        known = np.array([r["id"] in self.space.index for r in rows], dtype=bool)
        ids = [self.space.index[r["id"]] for r in rows if r["id"] in self.space.index]
        eligible = (
            list(select_feedback(self._data["edits"], query, self._embed))
            if len(ids) > 1 and strength
            else []
        )
        delta = np.zeros_like(scores)
        keep = 0
        info = (
            {e["id"]: dict(applied=False, reason="outside_scope") for e in self.edits}
            if explain
            else {}
        )
        agreement = None
        policy = self._data["policy"]
        robust = policy in EVIDENCE_POLICIES
        if eligible:
            dense, lex, weights = candidate_signals(self.space, eligible, ids)
            w = self.space.words
            if robust:
                support, shared, agreement = agreement_stats(dense, lex)
                center = 0.0
                if w is not None:
                    mat = w[ids]
                    center = standard(
                        np.asarray(mat @ np.asarray(mat.mean(0)).ravel()).ravel()
                    )
                raw = evidence(dense, lex, center, weights)
                use = np.ptp(dense, axis=-1) > 1e-8
                use |= np.ptp(lex, axis=-1) > 1e-8
            else:
                force = np.array([f for _, f in eligible])
                raw, use, support, shared, agreement = route(
                    dense, lex, weights=weights, force=force
                )
                if policy == "constant":
                    raw = standard(raw)
            delta[known] = raw * strength
            if robust and np.ptp(delta) > 1e-8:
                delta += protection(policy, k, len(delta)) * strength
            if np.ptp(delta) > 1e-8:
                keep = int(reserve(agreement, k, policy))
            if explain:
                for j, (e, f) in enumerate(eligible):
                    info[e["id"]] = dict(
                        applied=bool(use[j]),
                        support=float(support[j]),
                        shared=bool(shared[j]),
                        reason="anchor"
                        if f
                        else "evidence"
                        if robust and use[j]
                        else "consensus"
                        if use[j]
                        else "insufficient_support",
                    )
        total = scores + delta
        selected = top_indices(total, keep, k)
        decision = None
        if (policy == "auto" or robust) and agreement is not None:
            decision = gate(
                scores,
                delta,
                keep,
                k,
                agreement + (0.5 if robust else 0.0),
                proposed=selected,
            )
            if not decision["accepted"]:
                total = scores
                selected = np.arange(k)
                delta.fill(0.0)
                keep = 0
                for event in info.values():
                    if event["applied"]:
                        event.update(applied=False, reason="utility_gate")
        hits = [
            dict(
                rows[j],
                preference_delta=float(delta[j]),
                personal_score=float(total[j]),
            )
            for j in selected
        ]
        if explain:
            return hits, dict(
                query=query,
                agreement=None if agreement is None else float(agreement),
                reserved=keep,
                decision=decision,
                edits=info,
                abstained=not len(delta) or np.ptp(delta) < 1e-8,
            )
        return hits

    def search(self, query, retrieve, *, k=10, depth=256, strength=1.0, explain=False):
        if (
            not 1 <= k <= depth
            or not isinstance(query, str)
            or not query.strip()
            or strength < 0
            or not np.isfinite(strength)
        ):
            raise ValueError("Invalid request")
        return self.rerank(
            query,
            list(retrieve(query, depth))[:depth],
            k=k,
            strength=strength,
            explain=explain,
        )
