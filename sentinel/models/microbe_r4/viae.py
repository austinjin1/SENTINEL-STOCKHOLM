# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""R4-A VIA-E: a vocabulary-invariant assemblage encoder (M3 round-4 DEVELOPMENT code).

**Why this exists.** Round 3's diagnosis (registry, see the round-4 amendment §1) is that finer
taxonomic/sequence resolution buys a median +0.015 R² over genus-level tables on development
LODO, and *loses* under the cross-release (pipeline/vocabulary) shift: median -0.123 R² on
``release_002_to_001``. Every round-3 arm indexes the vocabulary -- an ESV-CLR column per
window, or a genus column per taxonomy assignment -- so a window the training set never saw
contributes nothing.

**What VIA-E changes.** A sample is a *weighted set* ``{(phi_k, pi_k)}``: phi_k is the frozen,
label-free 64-d embedding of the window (R3-A prep v2 -- 5-mer profile, L1-normalised, PCA-64
fitted on NEON-development + EMP-freshwater windows, no England sequence), pi_k its relative
abundance. The model never sees a window *identity* and has no per-window parameter, so an
unseen variant lands near its neighbours in phi-space and still contributes. That is the
information claim, and ``--arm`` switches it off (see ``ARMS``).

**Multi-target trunk.** One encoder, T heads. Seven of M3's 16 determinands sit below R^2 0.27
on development; a shared trunk lets them borrow from the strong ones, which a per-target GBM
cannot. Round 3 fitted every arm per target.

Development only. No holdout row is loaded by anything in this module.
"""

from __future__ import annotations

import numpy as np

try:
    import torch
    import torch.nn as nn
except Exception:  # torch is only needed to fit; the featuriser below is pure numpy
    torch = None
    nn = object  # type: ignore

# Arms. `phi` selects what vector each window carries:
#   "real"    -- the frozen label-free embedding (the claim)
#   "random"  -- a FROZEN random vector per window, drawn once per SEED from the real phi's own
#                per-dimension mean and standard deviation. Zero trainable parameters are added and
#                the pooling arithmetic is bit-for-bit the same as "real"; the ONLY thing that
#                differs is whether a window's vector carries information about its sequence. This
#                is the equal-capacity sequence-free control.
#   "learned" -- a free nn.Embedding per window. Retained for the record only; see ARMS_DESCRIPTIVE.
ARMS = {
    "viae": dict(phi="real", vd=True, multi=True),
    # DECISIVE ablation: equal capacity, no sequence information.
    "viae_randphi": dict(phi="random", vd=True, multi=True),
    "viae_vdoff": dict(phi="real", vd=False, multi=True),
    "viae_single": dict(phi="real", vd=True, multi=False),
}

# NOT counted toward the cap and NOT usable for any attribution. `viae_seqoff` adds
# 128,724 x 64 = 8.24M free trainable parameters to a model fitted on ~1,300 samples, where `viae`
# has no per-window parameter at all, so `viae - viae_seqoff` confounds "sequence information" with
# a ~70x capacity increase. It is also HANDICAPPED relative to a round-3 table: an unseen window
# does NOT contribute zero, because `self.phi(0)` is the nonzero constant GELU(W2*GELU(b1)+b2) and
# the unseen window's abundance still enters `wsum` and the attention softmax, which are not
# renormalised. Both defects push `viae - viae_seqoff` up, i.e. toward the claim. It is kept only
# because folds were already fitted and the defect is instructive; `viae_randphi` replaces it.
ARMS_DESCRIPTIVE = {
    "viae_seqoff": dict(phi="learned", vd=True, multi=True),
}
ALL_ARMS = {**ARMS, **ARMS_DESCRIPTIVE}


def frozen_random_phi(phi_real, seed: int):
    """A frozen random vector per window, matched to ``phi_real``'s per-dimension mean and sd.

    Matching the marginal moments matters: without it the contrast against ``phi="real"`` would
    confound input *scale* with input *information*. Nothing here is fitted and nothing is trained: the
    table is a constant input and is never in the optimiser's parameter list.

    **Scope of the draw (re-review C7).** The seed is ``990_000 + seed``, so the table is identical across
    all 19 folds of a seed and differs between seeds — drawn once per **seed**, not per fold. That is
    deliberate: it holds the control fixed within a seed, so a fold-to-fold difference cannot come from a
    redrawn table.

    **What is matched and what is not (re-review C8).** Per-dimension mean and standard deviation are
    matched (verified to within ~0.3 % of each dimension's sd on 64 of 64 dimensions). The draw is
    Gaussian, so higher moments and the shape of each PCA component's distribution are **not** matched.
    That is not a capacity confound — capacity is exactly equal — but if ``viae`` beats ``viae_randphi``
    the write-up must say that scale and capacity were matched while distributional shape was not.
    """
    import numpy as np

    mu = phi_real.mean(axis=0, keepdims=True)
    sd = phi_real.std(axis=0, keepdims=True)
    rng = np.random.default_rng(990_000 + seed)
    return (rng.standard_normal(phi_real.shape, dtype=np.float32) * sd + mu).astype(np.float32)


class SetEncoder(nn.Module):
    """Abundance-weighted DeepSets pooling over a sample's window set, then T linear heads.

    Pooling is the concatenation of three abundance-weighted statistics of ``h(phi_k)`` --
    mean, standard deviation and an attention-weighted mean -- so the representation is
    permutation-invariant and does not depend on how many windows a sample happens to carry.
    """

    def __init__(self, d_in: int = 64, d_h: int = 128, d_z: int = 128, n_targets: int = 16,
                 multi: bool = True, p_drop: float = 0.1):
        super().__init__()
        self.multi = multi
        self.phi = nn.Sequential(nn.Linear(d_in, d_h), nn.GELU(), nn.Linear(d_h, d_h), nn.GELU())
        self.att = nn.Linear(d_h, 1)
        self.trunk = nn.Sequential(nn.Linear(3 * d_h, d_z), nn.GELU(), nn.Dropout(p_drop),
                                   nn.Linear(d_z, d_z), nn.GELU())
        if multi:
            self.head = nn.Linear(d_z, n_targets)
        else:
            self.head = nn.ModuleList([nn.Linear(d_z, 1) for _ in range(n_targets)])

    def forward(self, phi, w, mask):
        """phi [B,K,d_in]; w [B,K] non-negative abundance weights; mask [B,K] bool."""
        h = self.phi(phi)                                   # [B,K,d_h]
        w = w * mask
        wsum = w.sum(1, keepdim=True).clamp_min(1e-8)
        p = (w / wsum).unsqueeze(-1)                        # [B,K,1]
        mean = (p * h).sum(1)
        var = (p * (h - mean.unsqueeze(1)) ** 2).sum(1)
        sd = var.clamp_min(1e-8).sqrt()
        a = self.att(h).squeeze(-1)
        a = a.masked_fill(~mask.bool(), float("-inf"))
        a = torch.softmax(a, dim=1).unsqueeze(-1)
        attn = (a * h).sum(1)
        z = self.trunk(torch.cat([mean, sd, attn], dim=1))
        if self.multi:
            return self.head(z)
        return torch.cat([hd(z) for hd in self.head], dim=1)


def masked_mse(pred, y, ymask):
    """Mean squared error over observed targets only; returns a scalar and the observed count."""
    d = (pred - y) ** 2 * ymask
    n = ymask.sum().clamp_min(1.0)
    return d.sum() / n, n


def vocab_dropout(w: np.ndarray, clusters: np.ndarray, rng: np.random.Generator,
                  frac: float = 0.30) -> np.ndarray:
    """Zero every window of a random ``frac`` of clusters, per sample (round-3 amendment §3.2 VD).

    ``w`` [K] abundance of one sample's windows, ``clusters`` [K] their cluster ids.
    """
    cl = np.unique(clusters[w > 0])
    if cl.size == 0:
        return w
    drop = rng.random(cl.size) < frac
    if not drop.any():
        return w
    out = w.copy()
    out[np.isin(clusters, cl[drop])] = 0.0
    return out


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pooled R^2 against the mean of ``y_true``; NaN-safe over the observed rows."""
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if m.sum() < 3:
        return float("nan")
    yt, yp = y_true[m], y_pred[m]
    ss_res = float(((yt - yp) ** 2).sum())
    ss_tot = float(((yt - yt.mean()) ** 2).sum())
    return float("nan") if ss_tot <= 0 else 1.0 - ss_res / ss_tot
