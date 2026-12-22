"""Fit and persist catalog models independently of user feedback."""

from pathlib import Path

import numpy as np

from searchfix.personalize.features import (
    choice_space,
    contrasts,
    project,
    residualize,
    transfer_vectors,
)
from searchfix.personalize.profile import (
    CollaborativeProfile,
    IndividualProfile,
    PersonalProfile,
)


class _Catalog:
    def __init__(self, ids, vectors, *, version):
        ids = list(ids)
        if (
            not ids
            or not all(isinstance(x, str) and x for x in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("Catalog IDs must be distinct nonempty strings")
        v = np.asarray(vectors, dtype=float)
        if (
            v.ndim != 2
            or len(v) != len(ids)
            or not v.shape[1]
            or not np.isfinite(v).all()
            or not isinstance(version, str)
            or not version
        ):
            raise ValueError("Invalid vectors or version")
        self.index = {x: i for i, x in enumerate(ids)}
        self.vectors = v.copy()
        self.vectors.setflags(write=False)
        self.version = version

    def save(self, path):
        with Path(path).open("wb") as f:
            np.savez_compressed(
                f,
                ids=list(self.index),
                vectors=self.vectors,
                version=self.version,
                schema=self.space_schema,
            )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if data["schema"].item() != cls.space_schema:
                raise ValueError("Unknown space schema")
            return cls(
                data["ids"].tolist(), data["vectors"], version=data["version"].item()
            )


class CollaborativeSpace(_Catalog):
    """Shared residual directions. Catalog IDs and version are explicit."""

    space_schema = "preference/1"
    profile_schema = "profile/1"

    @classmethod
    def fit(cls, ids, groups, events, *, relevance, version, rank=24, seed=17):
        """events yields (reference user, chosen item ID). No user IDs are stored."""
        ids = list(ids)
        if len(ids) != len(groups):
            raise ValueError("Expected one group per item")
        lookup = {k: i for i, k in enumerate(ids)}
        users, items = zip(*((u, lookup[i]) for u, i in events), strict=True)
        return cls.from_catalog(
            ids,
            groups,
            users,
            items,
            rank=rank,
            seed=seed,
            relevance=relevance,
            version=version,
        )

    @classmethod
    def from_catalog(
        cls,
        ids,
        groups,
        users,
        item_indices,
        *,
        relevance,
        version,
        rank=24,
        seed=17,
        embeddings=None,
        ridge=5000.0,
    ):
        """Bulk fit, optionally infer axes for choice sets with zero observations."""
        vectors, _, counts = choice_space(
            users, item_indices, groups, rank=rank, seed=seed
        )
        out = residualize(vectors, groups, counts, relevance)
        if embeddings is not None:
            cold = ~np.isin(groups, np.asarray(groups)[counts > 0])
            inferred = transfer_vectors(embeddings, groups, counts, out, ridge=ridge)
            out[cold] = residualize(inferred, groups, np.ones(len(out)), relevance)[
                cold
            ]
        return cls(ids, out, version=version)

    def profile(self, choices=()):
        result = CollaborativeProfile(self)
        for key in choices:
            result.like(key)
        return result


class IndividualSpace(_Catalog):
    """Catalog transform with no user-event input. Version each refit separately."""

    space_schema = "solo/1"
    profile_schema = "solo-profile/1"

    def __init__(self, ids, vectors, *, version):
        super().__init__(ids, vectors, version=version)
        self.words = None

    @classmethod
    def fit(cls, ids, groups, embeddings, *, version, rank=None, titles=None):
        z = contrasts(embeddings, groups)
        obj = cls(ids, project(z, rank), version=version)
        if titles is not None:
            from sklearn.feature_extraction.text import TfidfVectorizer

            names = list(titles)
            if len(names) != len(obj.index):
                raise ValueError("Supply a title per item")
            obj.words = TfidfVectorizer(dtype=np.float32).fit_transform(names)
        return obj

    def save(self, path):
        if self.words is None:
            return super().save(path)
        w = self.words
        with Path(path).open("wb") as f:
            np.savez_compressed(
                f,
                ids=list(self.index),
                vectors=self.vectors,
                version=self.version,
                schema=self.space_schema,
                weights=w.data,
                indices=w.indices,
                indptr=w.indptr,
                shape=w.shape,
            )

    @classmethod
    def load(cls, path):
        obj = super().load(path)
        with np.load(path, allow_pickle=False) as data:
            if "weights" in data:
                from scipy.sparse import csr_matrix

                w = csr_matrix(
                    (data["weights"], data["indices"], data["indptr"]),
                    shape=tuple(data["shape"]),
                )
                w.check_format(full_check=True)
                if w.shape[0] != len(obj.index) or not np.isfinite(w.data).all():
                    raise ValueError("Invalid lexical catalog")
                obj.words = w
        return obj

    def personal_profile(self, *, embed=None, encoder_id=None, policy="balanced"):
        return PersonalProfile(self, embed=embed, encoder_id=encoder_id, policy=policy)

    def profile(self, choices=()):
        result = IndividualProfile(self)
        for key in choices:
            result.like(key)
        return result
