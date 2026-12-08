# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The SeqShare-X residual r(x) = s · Σ_k π_k g_θ(φ_k) of R3-A (round-3 amendment §3.2; all constants fixed there).

**Inputs.**
- **Bags.** A bag is one sample's relative abundance π over all of its retained 150-bp windows, OOV windows included.
- **φ.** The frozen 64-d embedding of each window (``embed.py``).
- **Clusters.** The ≤ 4-mismatch cluster of each window (``hamming.greedy_clusters``). They are the units of
  clustered vocabulary dropout (VD).

**g_θ.** Linear(64, 32) → ReLU → Linear(32, T).
- AdamW, learning rate 1e-3, weight decay 1e-3, batch 64, at most 200 epochs.
- Early stopping, patience 20, on 15 % of the training domains (at least 2; seed 0; ``splits.inner_validation``,
  unit "domain"). The validation loss is computed without VD; the constants do not say otherwise.

**Targets.** The anchor's development-LODO out-of-fold residuals on the family's targets, standardised per target on
the training rows. The loss is a masked MSE.

**VD.**
- In each epoch, for each training sample, every window of a removed cluster is dropped before pooling, and π is
  renormalised.
- Each (sample, cluster) is removed independently with probability 0.30. This reading is declared in round-3
  deviations 04 (R3-A review F12).
- The draw is a counter-based hash of (training seed, epoch, sample row, cluster). It can therefore be evaluated
  only for the clusters present in a batch, and it gives exactly the same mask as a draw over every cluster. That
  equality is the speed-up of review F2, proved in ``tests/test_microbe_r3_residual.py``.

**s ∈ {0, 0.25, 0.5, 1}.** Chosen by 5-fold inner CV grouped by domain on the training rows. The criterion is the
mean pooled Spearman over the family's targets of anchor + s · r, under the VD draw of the same seed. A tie goes to
the smaller s. **s = 0 means the residual is off** (kill rule, §3.8).

The ablations are switched by flags (§3.1):
- ``vd=False``: VD off;
- ``seq_off=True``: a learned per-unit vector replaces g_θ(φ_k); an unseen unit contributes 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse

HIDDEN = 32
LR = 1e-3
WD = 1e-3
BATCH = 64
MAX_EPOCHS = 200
PATIENCE = 20
VD_RATE = 0.30
S_GRID = (0.0, 0.25, 0.5, 1.0)
INNER_FOLDS = 5


@dataclass
class Bags:
    ids: pd.Index                      # sample ids, row order
    pi: sparse.csr_matrix              # [samples x windows] relative abundance (rows sum to 1)
    phi: np.ndarray                    # [windows x 64]
    cluster: np.ndarray                # [windows] VD cluster id (an OOV window has its own id)
    windows: np.ndarray = field(default_factory=lambda: np.zeros(0, object))

    def rows(self, ids) -> np.ndarray:
        r = self.ids.get_indexer(pd.Index(np.asarray(ids)))
        if (r < 0).any():
            raise KeyError("ids outside the bags")
        return r


def make_bags(tokens150: pd.DataFrame, ids, phi_of: dict, cluster_of: dict, *, embed_fn=None) -> Bags:
    """``tokens150``: (sample_id, w150, count). ``phi_of`` and ``cluster_of`` map windows to their embedding and
    cluster. A window missing from ``phi_of`` is embedded with ``embed_fn``; one missing from ``cluster_of`` gets a
    fresh id."""
    t = tokens150[tokens150["sample_id"].isin(set(map(str, ids)))]
    wins = np.array(sorted(t["w150"].unique()), object)
    widx = pd.Index(wins)
    missing = [w for w in wins if w not in phi_of]
    if missing:
        if embed_fn is None:
            raise KeyError(f"{len(missing)} windows have no embedding")
        for w, v in zip(missing, embed_fn(missing)):
            phi_of[w] = v
    phi = np.stack([phi_of[w] for w in wins]).astype(np.float32) if len(wins) else np.zeros((0, 64), np.float32)
    nxt = max(cluster_of.values(), default=-1) + 1
    cl = np.empty(len(wins), np.int64)
    for i, w in enumerate(wins):
        if w in cluster_of:
            cl[i] = cluster_of[w]
        else:
            cl[i] = nxt
            nxt += 1
    sid = pd.Index(list(map(str, ids)))
    r = sid.get_indexer(t["sample_id"].astype(str))
    c = widx.get_indexer(t["w150"])
    m = sparse.csr_matrix((t["count"].to_numpy(float), (r, c)), shape=(len(sid), len(wins)))
    m.sum_duplicates()
    tot = np.asarray(m.sum(1)).ravel()
    pi = sparse.diags(np.divide(1.0, tot, out=np.zeros_like(tot), where=tot > 0)) @ m
    return Bags(sid, pi.tocsr(), phi, cl, wins)


def _torch():
    import torch

    torch.set_num_threads(4)          # host CPU rule of 2026-12-08
    return torch


class _Net:
    """g_θ (or the seq-off per-unit table) with the pooled forward pass."""

    def __init__(self, T: int, n_windows: int, seq_off: bool, seed: int, device: str):
        torch = _torch()
        torch.manual_seed(seed)
        nn = torch.nn
        self.seq_off = seq_off
        if seq_off:
            self.table = nn.Embedding(n_windows, T)
            nn.init.zeros_(self.table.weight)
            self.mod = self.table
        else:
            self.mod = nn.Sequential(nn.Linear(64, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, T))
        self.mod.to(device)
        self.device = device

    def window_out(self, phi_rows, cols):
        torch = _torch()
        if self.seq_off:
            return self.table(torch.as_tensor(cols, device=self.device))
        return self.mod(torch.as_tensor(phi_rows, device=self.device))


_GOLD = np.uint64(0x9E3779B97F4A7C15)
_M1, _M2 = np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)
_C_ROW, _C_CL = np.uint64(0xD6E8FEB86659FD93), np.uint64(0xA0761D6478BD642F)
EVAL_EPOCH = 1_000_000                                   # the fixed "epoch" of the s-selection criterion's VD draw


def _mix(x: np.ndarray) -> np.ndarray:
    """splitmix64 finaliser (uint64 arithmetic wraps by design)."""
    with np.errstate(over="ignore"):
        z = x + _GOLD
        z = (z ^ (z >> np.uint64(30))) * _M1
        z = (z ^ (z >> np.uint64(27))) * _M2
        return z ^ (z >> np.uint64(31))


def vd_keep(seed: int, epoch: int, rows: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    """[len(rows) x len(clusters)] keep-mask: cluster c of sample row r survives epoch e of seed s with
    probability 0.70, independently, from a hash of (s, e, r, c). The value for a pair does not depend on which
    other rows or clusters are drawn."""
    with np.errstate(over="ignore"):
        key = _mix(np.uint64(int(seed) & 0xFFFFFFFF) * np.uint64(1_000_003) + np.uint64(int(epoch) & 0xFFFFFFFF))
        r = np.asarray(rows, np.int64).astype(np.uint64)[:, None] * _C_ROW
        c = np.asarray(clusters, np.int64).astype(np.uint64)[None, :] * _C_CL
        h = _mix(key ^ r ^ _mix(c))
    u = (h >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))
    return (u >= VD_RATE).astype(np.float64)


def _pool(net: _Net, bags: Bags, rows: np.ndarray, vd: tuple | None):
    """Σ_k π_k g(φ_k) for ``rows``. With ``vd = (seed, epoch)``, each row drops the windows of its removed
    clusters, renormalised. The mask is evaluated only for the clusters present in the batch."""
    torch = _torch()
    sub = bags.pi[rows]
    cols = np.unique(sub.indices)
    P = sub[:, cols].toarray()
    if vd is not None:
        ucl, inv = np.unique(bags.cluster[cols], return_inverse=True)
        P = P * vd_keep(vd[0], vd[1], rows, ucl)[:, inv]
        s = P.sum(1, keepdims=True)
        P = np.divide(P, s, out=np.zeros_like(P), where=s > 0)
    G = net.window_out(bags.phi[cols], cols)
    return torch.as_tensor(P, dtype=torch.float32, device=net.device) @ G


@dataclass
class Fitted:
    net: object
    mu: np.ndarray
    sd: np.ndarray
    targets: list
    s: float = 1.0
    seq_off: bool = False
    meta: dict = field(default_factory=dict)


def fit_g(bags: Bags, samples: pd.DataFrame, train_ids, resid: pd.DataFrame, *, seed: int, vd: bool = True,
          seq_off: bool = False, device: str = "cpu") -> Fitted:
    """g_θ on ``train_ids``. ``resid`` = anchor OOF residuals [ids x targets], NaN where the label is missing."""
    torch = _torch()
    from sentinel.models.microbe.splits import inner_validation

    targets = list(resid.columns)
    fit_ids, val_ids = inner_validation(samples, train_ids, frac=0.15, seed=0, min_sites=2, unit="domain")
    R = resid.reindex(pd.Index(np.asarray(train_ids)))
    mu = np.nanmean(R.to_numpy(float), 0)
    sd = np.nanstd(R.to_numpy(float), 0)
    sd = np.where(sd > 0, sd, 1.0)

    def ystd(ids):
        return (resid.reindex(pd.Index(np.asarray(ids))).to_numpy(float) - mu) / sd

    net = _Net(len(targets), bags.phi.shape[0], seq_off, seed, device)
    opt = torch.optim.AdamW(net.mod.parameters(), lr=LR, weight_decay=WD)
    rng = np.random.default_rng(seed)
    fr, vr = bags.rows(fit_ids), bags.rows(val_ids)
    yf, yv = ystd(fit_ids), ystd(val_ids)
    best, best_state, wait = np.inf, None, 0

    def loss_on(rows, y, vdk):
        out = _pool(net, bags, rows, vdk)
        yt = torch.as_tensor(np.nan_to_num(y), dtype=torch.float32, device=device)
        m = torch.as_tensor(np.isfinite(y), dtype=torch.float32, device=device)
        return ((out - yt) ** 2 * m).sum() / m.sum().clamp(min=1.0)

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(len(fr))
        for b in range(0, len(order), BATCH):
            idx = order[b:b + BATCH]
            opt.zero_grad()
            loss = loss_on(fr[idx], yf[idx], (seed, epoch) if vd else None)
            loss.backward()
            opt.step()
        with torch.no_grad():
            v = float(loss_on(vr, yv, None)) if len(vr) else 0.0
        if v < best - 1e-9:
            best, wait = v, 0
            best_state = {k: x.detach().clone() for k, x in net.mod.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    if best_state is not None:
        net.mod.load_state_dict(best_state)
    return Fitted(net, mu, sd, targets, seq_off=seq_off, meta={"epochs": epoch + 1, "val_loss": best,
                                                                "n_fit": len(fit_ids), "n_val": len(val_ids)})


def residual(f: Fitted, bags: Bags, ids, *, vd_seed: int | None = None) -> pd.DataFrame:
    """r(x)/s in label units (unstandardised), optionally under a VD draw (the s-selection criterion)."""
    torch = _torch()
    rows = bags.rows(ids)
    vdk = None if vd_seed is None else (vd_seed, EVAL_EPOCH)
    with torch.no_grad():
        out = _pool(f.net, bags, rows, vdk).cpu().numpy() if len(rows) else np.zeros((0, len(f.targets)))
    return pd.DataFrame(out * f.sd + f.mu, index=pd.Index(np.asarray(ids), name="sample_id"), columns=f.targets)


def select_s(bags: Bags, samples: pd.DataFrame, train_ids, resid: pd.DataFrame, anchor_oof: pd.DataFrame,
             y: pd.DataFrame, *, seed: int, vd: bool = True, seq_off: bool = False, device: str = "cpu") -> dict:
    """The bound s by 5-fold inner CV grouped by domain (criterion: mean pooled Spearman over the targets of
    anchor + s · r under the VD draw of the same seed; ties to the smaller s)."""
    from scipy.stats import spearmanr
    from sklearn.model_selection import GroupKFold

    train_ids = np.asarray(train_ids)
    dom = samples.loc[train_ids, "domain_id"].astype(str).to_numpy()
    k = min(INNER_FOLDS, len(np.unique(dom)))
    preds = {s: [] for s in S_GRID}
    idxs = []
    for tr, va in GroupKFold(n_splits=k).split(train_ids, groups=dom):
        f = fit_g(bags, samples, train_ids[tr], resid, seed=seed, vd=vd, seq_off=seq_off, device=device)
        r = residual(f, bags, train_ids[va], vd_seed=seed if vd else None)
        a = anchor_oof.reindex(pd.Index(train_ids[va]))[f.targets]
        for s in S_GRID:
            preds[s].append(a + s * r)
        idxs.append(train_ids[va])
    yy = y.reindex(pd.Index(np.concatenate(idxs)))
    score = {}
    for s in S_GRID:
        p = pd.concat(preds[s]).reindex(yy.index)
        rhos = []
        for t in p.columns:
            ok = np.isfinite(yy[t].to_numpy(float)) & np.isfinite(p[t].to_numpy(float))
            if ok.sum() >= 3:
                rhos.append(spearmanr(yy[t].to_numpy(float)[ok], p[t].to_numpy(float)[ok]).correlation)
        score[s] = float(np.nanmean(rhos)) if rhos else float("nan")
    best = max(S_GRID, key=lambda s: (np.nan_to_num(score[s], nan=-np.inf), -s))
    return {"s": best, "criterion": score}
