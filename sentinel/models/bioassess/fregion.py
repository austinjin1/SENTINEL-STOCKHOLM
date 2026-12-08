# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M5-F region-context controls (protocol §8 item 9; comparator table §6 and its 2026-11-10T23:51Z line).

**Region descriptors.** The descriptor of a row is the PCA-20 projection of the mean Hellinger profile of its
region-context rows.
- Context rows follow the mirror rule of §9.1 (`ftrack.mirror_pick`), the same rows as the candidates:
  - a scored row: the other eligible rows of its region unit and scored period;
  - a training row: the other rows of its training pseudo-region.
- The Hellinger taxon list and the PCA basis are fitted on training pseudo-regions only:
  - taxa: the invertebrate taxa in at least 10 training rows (the comparator rule of §1);
  - PCA basis: the mean profiles of the training pseudo-regions.
- With fewer than 21 training pseudo-regions, the PCA has (number of pseudo-regions − 1) components and the remaining
  descriptor columns are 0.
- **Training pseudo-regions:** one fixed grid of the candidate's episodic rule (random side 50–150 km, random origin;
  `bioset_ma.pseudo_regions`), drawn with seed 0 over the fold's training rows.

**Region-offset model.**
- A ridge regression (`sklearn` `Ridge`, intercept not penalised) of the pseudo-region mean residual of the strongest
  baseline ensemble on the 20 descriptors of each training pseudo-region (its own mean profile), standardised with
  training pseudo-region statistics.
- The residuals of the training rows are out-of-fold: 5 folds grouped by pseudo-region, seed 0. The runner refits the
  ensemble's members on the other folds.
- α = 10, and the second variant: α chosen per target by leave-one-pseudo-region-out CV over {0.1, 1, 10, 100, 1000},
  the lowest mean squared error, a tie taking the larger α.
- The prediction of a scored row is the ensemble's prediction plus the offset of its own descriptor.

Nothing here reads a label of a scored row.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from sentinel.models.bioassess import bioset_ma as MA
from sentinel.models.bioassess import ftrack as F

N_DESC = 20
CAP = int(MA.DEFAULTS["region_max"])          # 256, the candidate's region-context cap
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
ALPHA_FIXED = 10.0
N_OOF = 5


def training_pseudo_regions(S: pd.DataFrame, ids, seed: int = 0) -> pd.Series:
    """One fixed grid of the candidate's episodic rule over the training rows ``ids`` (seed 0)."""
    ids = pd.Index(ids)
    rng = np.random.default_rng(seed)
    lab = MA.pseudo_regions(S.loc[ids, "lat"].to_numpy(float), S.loc[ids, "lon"].to_numpy(float), rng,
                            km=tuple(MA.DEFAULTS["pseudo_region_km"]))
    return pd.Series(np.asarray(lab).astype(str), index=ids)


def oof_folds(regions: pd.Series, k: int = N_OOF, seed: int = 0) -> pd.Series:
    """Fold number (0..k-1) of every training row: the pseudo-regions are shuffled with ``seed`` and dealt round-robin,
    so whole pseudo-regions stay together (5 folds grouped by pseudo-region, seed 0)."""
    u = np.array(sorted(set(regions.astype(str))))
    perm = np.random.default_rng(seed).permutation(len(u))
    fold_of = {u[j]: i % k for i, j in enumerate(perm)}
    return regions.astype(str).map(fold_of).astype(int)


@dataclass
class RegionDescriptors:
    """Taxon list, pseudo-region mean profiles and the PCA basis of one fold (training pseudo-regions only)."""

    taxa_: list = field(default_factory=list)
    mean_: np.ndarray | None = None
    comp_: np.ndarray | None = None
    region_desc_: pd.DataFrame | None = None

    def fit(self, TB, train_ids, regions: pd.Series) -> "RegionDescriptors":
        from sentinel.models.bioassess import fdev as FV

        ids = pd.Index(train_ids)
        inv = ids[TB.S.loc[ids, "has_inv"].to_numpy(bool)]
        prev = TB.prevalence("invertebrate", inv)
        self.taxa_ = list(prev[prev >= FV.MIN_TAXON_ROWS].sort_values(ascending=False, kind="stable").index)
        H, _ = TB.hellinger("invertebrate", inv, self.taxa_, 0.0)
        reg = regions.reindex(inv).astype(str).to_numpy()
        P = pd.DataFrame(H, index=inv).groupby(reg).mean()          # one mean profile per training pseudo-region
        n_reg = len(P)
        k = int(min(N_DESC, max(n_reg - 1, 0)))
        self.mean_ = P.to_numpy(float).mean(axis=0)
        if k > 0:
            from sklearn.decomposition import PCA

            p = PCA(n_components=k, svd_solver="full").fit(P.to_numpy(float))
            comp = p.components_
            comp = comp * np.where(comp[np.arange(k), np.abs(comp).argmax(1)] < 0, -1.0, 1.0)[:, None]
            self.comp_ = comp
        else:
            self.comp_ = np.zeros((0, len(self.taxa_)))
        self.region_desc_ = pd.DataFrame(self.project(P.to_numpy(float)), index=P.index)
        return self

    def project(self, profiles: np.ndarray) -> np.ndarray:
        """PCA projection, padded with zero columns to N_DESC."""
        Z = (np.asarray(profiles, float) - self.mean_) @ self.comp_.T if len(self.comp_) else \
            np.zeros((len(profiles), 0))
        return np.hstack([Z, np.zeros((len(Z), N_DESC - Z.shape[1]))])

    def row_descriptors(self, TB, ids, groups, *, seed: int = 0, region_index: dict | None = None) -> np.ndarray:
        """Descriptors of the rows ``ids`` whose region-context group is ``groups`` (one label per row). The context
        of a row is the other invertebrate rows of its group, capped at CAP by the one mirror-rule sample of the group
        (`ftrack.mirror_pick`; ``region_index`` gives the group's index k, as for the candidates). A row without
        other context rows gets the zero descriptor."""
        ids = pd.Index(ids)
        g = pd.Series(np.asarray(groups, object), index=ids).astype(str)
        has = TB.S.loc[ids, "has_inv"].to_numpy(bool)
        H, _ = TB.hellinger("invertebrate", ids, self.taxa_, 0.0)
        out = np.zeros((len(ids), N_DESC))
        for kk, name in enumerate(sorted(set(g))):
            pos = np.flatnonzero((g == name).to_numpy())
            cand = pos[has[pos]]                                    # context rows carry an invertebrate list
            if len(cand) == 0:
                continue
            if len(cand) > CAP:
                k = kk if region_index is None else int(region_index[name])
                C = np.sort(cand[F.mirror_pick(ids[cand].to_numpy(object), k, seed, CAP)])
            else:
                C = cand
            tot, n = H[C].sum(axis=0), len(C)
            inC = np.isin(pos, C)
            prof = np.where(inC[:, None], (tot - H[pos]) / max(n - 1, 1), tot / n)
            ok = ~(inC & (n <= 1))
            out[pos[ok]] = self.project(prof[ok])
        return out


def standardise(train: np.ndarray, *others):
    mu, sd = train.mean(axis=0), train.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return [(x - mu) / sd for x in (train, *others)]


def choose_alpha(Xr: np.ndarray, r: np.ndarray) -> float:
    """Second variant: leave-one-pseudo-region-out CV over ALPHAS; lowest MSE, a tie takes the larger α."""
    from sklearn.linear_model import Ridge

    best, best_mse = None, np.inf
    n = len(r)
    for a in ALPHAS:
        err = []
        for i in range(n):
            m = np.ones(n, bool)
            m[i] = False
            Xs, xi = standardise(Xr[m], Xr[i:i + 1])
            err.append(float(Ridge(alpha=a).fit(Xs, r[m]).predict(xi)[0] - r[i]) ** 2)
        mse = float(np.mean(err))
        if mse < best_mse - 1e-15 or (abs(mse - best_mse) <= 1e-15 and (best is None or a > best)):
            best, best_mse = a, mse
    return float(best)


def offset_fit_predict(region_desc: pd.DataFrame, region_resid: pd.Series, row_desc: np.ndarray,
                       alpha: float | str = ALPHA_FIXED) -> tuple[np.ndarray, dict]:
    """The region-offset of each scored row: ridge of the training pseudo-region mean residual on the pseudo-region
    descriptors, standardised with training pseudo-region statistics. ``alpha``: a number, or "cv" (second
    variant)."""
    from sklearn.linear_model import Ridge

    idx = region_resid.index.intersection(region_desc.index)
    Xr, r = region_desc.loc[idx].to_numpy(float), region_resid.loc[idx].to_numpy(float)
    if len(idx) < 2:
        return np.zeros(len(row_desc)), {"alpha": None, "n_regions": int(len(idx))}
    a = choose_alpha(Xr, r) if alpha == "cv" else float(alpha)
    Xs, Xq = standardise(Xr, np.asarray(row_desc, float))
    model = Ridge(alpha=a).fit(Xs, r)                       # sklearn's intercept is not penalised
    return model.predict(Xq), {"alpha": a, "n_regions": int(len(idx))}


__all__ = ["N_DESC", "CAP", "ALPHAS", "ALPHA_FIXED", "N_OOF", "training_pseudo_regions", "oof_folds",
           "RegionDescriptors", "choose_alpha", "offset_fit_predict", "standardise"]
