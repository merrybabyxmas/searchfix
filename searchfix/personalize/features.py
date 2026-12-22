"""Build item representations from shared choices or frozen catalog embeddings."""

import numpy as np

from searchfix.generalize.scopes import unit


def choice_space(users, items, groups, *, rank=16, seed=17, iterations=4):
    """Fit on reference events. Columns are catalog items, one choice set per item."""
    from scipy.sparse import csr_matrix

    users = np.asarray(users)
    items = np.asarray(items)
    groups = np.asarray(groups)
    if (
        users.ndim != 1
        or items.shape != users.shape
        or groups.ndim != 1
        or not len(users)
        or not np.issubdtype(items.dtype, np.integer)
        or items.min() < 0
        or items.max() >= len(groups)
    ):
        raise ValueError("Expected aligned events indexing the item catalog")
    _, uid = np.unique(users, return_inverse=True)
    _, gid = np.unique(groups, return_inverse=True)
    n, m = uid.max() + 1, len(groups)
    if not 1 <= rank <= min(n, m) or iterations < 0:
        raise ValueError("Invalid rank or iteration count")
    ones = np.ones(len(items), dtype="f")
    X = csr_matrix((ones, (uid, items)), shape=(n, m))
    B = csr_matrix((ones, (uid, gid[items])), shape=(n, gid.max() + 1))
    count = np.bincount(items, minlength=m)
    mass = np.bincount(gid, weights=count)
    p = count / np.maximum(1, mass[gid])
    P = csr_matrix((p.astype("f"), (gid, np.arange(m))), shape=(len(mass), m))
    left = ((10 + np.bincount(uid)) ** -0.5).astype("f")[:, None]
    right = ((50 + count) ** -0.5).astype("f")[:, None]

    # Apply normalized X - B @ P without materializing a users by items array.
    def forward(v):
        z = v * right
        return left * (X @ z - B @ (P @ z))

    def transpose(u):
        y = u * left
        return right * (X.T @ y - P.T @ (B.T @ y))

    v = np.random.default_rng(seed).standard_normal(
        (m, min(rank + 12, m, n)), dtype="f"
    )
    for _ in range(iterations):
        v = np.linalg.qr(transpose(forward(v)), mode="reduced")[0]
    q = np.linalg.qr(forward(v), mode="reduced")[0]
    vectors, singular, _ = np.linalg.svd(transpose(q), full_matrices=False)
    vectors[:, singular < 1e-6] = 0
    return vectors[:, :rank] * right * np.sqrt(len(items)), singular[:rank], count


def residualize(vectors, groups, mass, relevance):
    """Remove each group's constant and fixed-score columns by weighted projection."""
    x = np.asarray(vectors, dtype=float)
    g = np.asarray(groups)
    y = np.asarray(relevance, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    w = np.asarray(mass, dtype=float)
    if (
        x.ndim != 2
        or y.ndim != 2
        or g.shape != (len(x),)
        or len(y) != len(x)
        or w.shape != g.shape
        or np.any(w < 0)
        or not all(np.isfinite(t).all() for t in [x, y, w])
    ):
        raise ValueError("Invalid aligned catalog, background mass or fixed scores")
    out = np.zeros_like(x)
    for k in np.unique(g):
        ids = np.flatnonzero((g == k) & (w > 0))
        if not len(ids):
            continue
        design = np.column_stack([np.ones(len(ids)), y[ids]])
        weights = np.sqrt(w[ids, None])
        coef = np.linalg.lstsq(weights * design, weights * x[ids], rcond=1e-8)[0]
        out[ids] = x[ids] - design @ coef
    return out


def transfer_vectors(embeddings, groups, mass, vectors, *, ridge=10.0):
    """Ridge transfer to entire unseen groups using frozen document vectors."""
    e = np.asarray(embeddings, dtype=float)
    w = np.asarray(mass, dtype=float)
    v = np.asarray(vectors, dtype=float)
    if (
        ridge <= 0
        or not np.isfinite(ridge)
        or e.ndim != 2
        or v.ndim != 2
        or w.shape != (len(e),)
        or len(v) != len(e)
        or not np.isfinite(v).all()
        or not np.any(w > 0)
    ):
        raise ValueError(
            "Expected aligned training catalog and positive regularization"
        )
    f = residualize(e, groups, w, np.zeros(len(e)))
    scale = np.sqrt(w[:, None])
    design = f * scale
    coef = np.linalg.solve(
        design.T @ design + ridge * np.eye(e.shape[1]), design.T @ (scale * v)
    )
    return e @ coef


def contrasts(embeddings, groups):
    """Remove the typical product of each category in a common vector space."""
    e = np.asarray(embeddings, dtype=float)
    g = np.asarray(groups)
    if (
        e.ndim != 2
        or not e.size
        or g.shape != (len(e),)
        or not np.isfinite(e).all()
        or (np.linalg.norm(e, axis=1) < 1e-10).any()
    ):
        raise ValueError("Expected finite nonzero item vectors and aligned categories")
    e = unit(e)
    _, ix = np.unique(g, return_inverse=True)
    means = np.zeros((ix.max() + 1, e.shape[1]))
    np.add.at(means, ix, e)
    means /= np.bincount(ix)[:, None]
    return e - means[ix]


def project(residual, rank=None):
    """Embed each contrast by its similarities to all catalog contrasts via PCA."""
    x = unit(residual)
    if rank is not None and (type(rank) is not int or not 1 <= rank <= x.shape[1]):
        raise ValueError("Invalid rank")
    values, basis = np.linalg.eigh(x.T @ x)
    order = np.argsort(-values)[:rank]
    # Clip round-off below zero in the positive semidefinite Gram matrix.
    return unit((x @ basis[:, order]) * np.sqrt(np.maximum(values[order], 0)))
