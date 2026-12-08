# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""SeqBin-XGB, the fixed-featurisation comparator of R3-A (round-3 amendment §3.7).

- **Bins.** 256 k-means bins of the frozen embedding φ, fitted on the union of the NEON-development and
  EMP-freshwater windows (the same window set as the PCA of ``embed.py``; k-means with ``random_state`` 0,
  ``n_init`` 4).
- **Features.** A sample's abundance histogram over the bins: the relative abundance π of its windows, summed per
  nearest bin. An OOV window goes to its nearest bin like every other window.
- **Learner.** XGB per target with the project's default parameters (``baselines.DEFAULTS["xgb"]``) and the seed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

N_BINS = 256


def fit_bins(phi: np.ndarray, *, n_bins: int = N_BINS) -> np.ndarray:
    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=n_bins, n_init=4, random_state=0).fit(np.asarray(phi, np.float64))
    return km.cluster_centers_.astype(np.float32)


def histogram(bags, centroids: np.ndarray, ids) -> np.ndarray:
    """[len(ids) x n_bins] abundance histogram."""
    from scipy import sparse
    from sklearn.metrics import pairwise_distances_argmin

    b = pairwise_distances_argmin(bags.phi, centroids)          # chunked; nearest bin of every window

    onehot = sparse.csr_matrix((np.ones(len(b)), (np.arange(len(b)), b)), shape=(len(b), len(centroids)))
    return np.asarray((bags.pi[bags.rows(ids)] @ onehot).todense(), np.float32)


@dataclass
class SeqBinState:
    centroids: np.ndarray
    seed: int
    targets: list
    models: dict = field(default_factory=dict)


def fit(bags, samples: pd.DataFrame, train_ids, centroids, *, targets, seed: int = 0, n_jobs: int = 4) -> SeqBinState:
    from sentinel.models.microbe import baselines as B
    from sentinel.models.microbe import prefit as PF

    X = histogram(bags, centroids, train_ids)
    st = SeqBinState(centroids, int(seed), list(targets))
    for t in targets:
        y = samples.loc[np.asarray(train_ids), t].to_numpy(float)
        ok = np.isfinite(y)
        if ok.sum() >= 10:
            st.models[t] = PF._xgb(dict(B.DEFAULTS), seed, n_jobs).fit(X[ok], y[ok])
    return st


def predict(st: SeqBinState, bags, ids) -> pd.DataFrame:
    X = histogram(bags, st.centroids, ids)
    out = pd.DataFrame(np.nan, index=pd.Index(np.asarray(ids), name="sample_id"), columns=st.targets)
    for t, m in st.models.items():
        out[t] = m.predict(X)
    return out
