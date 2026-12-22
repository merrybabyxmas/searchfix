"""Project queries for display using UMAP or PCA. Routing uses the original vectors."""

import numpy as np


def project(qs, embed, method):
    if method not in ("auto", "pca", "umap"):
        raise ValueError("Expected auto, pca or umap")
    if len(qs) < 2:
        return [[0.5, 0.5]] * len(qs), "Single point"
    if embed is None:
        import hashlib

        x = np.zeros((len(qs), 256))
        for a, q in zip(x, qs):
            s = " " + q.casefold() + " "
            for i in range(len(s) - 2):
                a[hashlib.sha256(s[i : i + 3].encode()).digest()[0]] += 1
    else:
        x = np.asarray(embed(qs), dtype=float)
    if x.ndim != 2 or len(x) != len(qs) or not np.isfinite(x).all() or not x.shape[1]:
        raise ValueError("Invalid query embeddings")
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    if method != "pca" and len(x) >= 5:
        try:
            from umap import UMAP
        except ImportError:
            if method == "umap":
                raise
        else:
            coords = UMAP(
                n_neighbors=min(10, len(x) - 1),
                random_state=42,
                n_jobs=1,
                metric="cosine",
                init="random",
            ).fit_transform(x)
            method = "UMAP"
    if method != "UMAP":
        method = "PCA"
        x = x - x.mean(0)
        coords = x @ np.linalg.svd(x, full_matrices=False)[2][:2].T
        if coords.shape[1] == 1:
            coords = np.c_[coords, np.zeros(len(x))]
    coords = (coords - coords.min(0)) / np.maximum(np.ptp(coords, axis=0), 1e-9)
    if not np.isfinite(coords).all():
        raise ValueError("Invalid projection")
    return coords.tolist(), method
