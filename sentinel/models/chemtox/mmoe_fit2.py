"""MMoE comparator, fit v2: a fair epoch budget and a **grouped** inner split.

New module. The pinned ``arch_v2_mmoe`` (architecture) and ``arch_v3_mmoe`` (``grid``,
``DEVIATIONS``) are **imported, never edited** — addendum 01 pins them.

Two defects in fit v1, both of which made the comparator weaker than it should be. F2 reads claim
condition (a) against this arm, so a handicapped MMoE quietly flatters our candidate.

1. **The epoch budget bound instead of convergence.** Every complete T1 configuration of the v1 run
   reached the 60-epoch cap without early stopping; best fold-mean 1.4192 against
   ``lightgbm_noemb``'s 1.2080. Here ``max_epochs`` defaults to **300** with ``patience`` 25, and
   :class:`FittedMMoE2` records ``stopped_early`` so a budget-bound fit is visible in the registry
   rather than inferred.
2. **A random inner split for early stopping** (reviewer note 9). The arm's job is to generalise to
   unseen chemistry, so stopping on rows that share chemistry with the training side is optimistic.
   The inner split here is **grouped by hold-out unit**, matching what the fold itself holds out.

Nothing else changes: same architecture, same features, same fold-clean chronic rows, same
heteroscedastic NLL and output-space ordering.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn

from sentinel.models.chemtox import arch_v2_harness as H
from sentinel.models.chemtox.arch_v2_mmoe import MMoE, MMoEConfig, MMoEError, TASKS
from sentinel.models.chemtox.arch_v3_mmoe import DEVIATIONS, heteroscedastic_nll

__all__ = ["MMoETrain2", "FittedMMoE2", "fit_mmoe2", "predict_mmoe2", "DEVIATIONS2"]

DEVIATIONS2 = tuple(DEVIATIONS) + (
    "fit v2: max_epochs 300 / patience 25 with early stopping, after v1 proved budget-bound",
    "fit v2: the inner early-stopping split is GROUPED by holdout_unit, not random",
)


@dataclass
class MMoETrain2:
    n_experts: int = 4
    expert_hidden: int = 128
    expert_out: int = 64
    tower_hidden: int = 64
    dropout: float = 0.0
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 1024
    max_epochs: int = 300
    patience: int = 25
    chronic_weight: float = 1.0
    seed: int = 0

    def arch(self, n_features: int) -> MMoEConfig:
        return MMoEConfig(n_features=n_features, n_experts=self.n_experts,
                          expert_hidden=self.expert_hidden, expert_out=self.expert_out,
                          tower_hidden=self.tower_hidden, dropout=self.dropout,
                          tasks=TASKS, enforce_ordering=True)


@dataclass
class FittedMMoE2:
    model: MMoE
    columns: list[str]
    centre: float
    scale: float
    mu_x: np.ndarray
    sd_x: np.ndarray
    n_train_rows: int
    n_aux: int
    fit_seconds: float
    epochs_run: int
    max_epochs: int
    stopped_early: bool
    best_val: float
    inner_split: str
    device: str
    name: str = "mmoe"


def _standardise(X):
    mu = np.nanmean(X, axis=0); sd = np.nanstd(X, axis=0)
    sd[~np.isfinite(sd) | (sd < 1e-8)] = 1.0
    mu[~np.isfinite(mu)] = 0.0
    return np.nan_to_num((X - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0), mu, sd


def _grouped_inner_split(groups: np.ndarray, seed: int, frac: float = 0.1):
    """Hold out whole groups for early stopping, so stopping is not optimistic."""
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n_val = max(1, int(round(frac * len(uniq))))
    val_groups = set(uniq[:n_val].tolist())
    is_val = np.fromiter((g in val_groups for g in groups), dtype=bool, count=len(groups))
    if is_val.all() or not is_val.any():          # degenerate: fall back to a row split
        idx = rng.permutation(len(groups))
        cut = max(1, int(0.9 * len(idx)))
        is_val = np.zeros(len(groups), dtype=bool)
        is_val[idx[cut:]] = True
        return ~is_val, is_val, "row split (too few groups)"
    return ~is_val, is_val, "grouped by holdout_unit"


def fit_mmoe2(track: str, train: pd.DataFrame, block, *, emb_columns: Sequence[str],
              aux: pd.DataFrame | None, params: dict, seed: int = 0,
              device: str | None = None, threads: int = 6) -> FittedMMoE2:
    t0 = time.perf_counter()
    torch.manual_seed(seed); np.random.seed(seed)
    torch.set_num_threads(min(int(threads), 4))  # CPU policy 2026-12-08
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg = MMoETrain2(seed=seed, **{k: v for k, v in params.items()
                                   if k in MMoETrain2.__dataclass_fields__})

    cols = H.feature_columns_for("xgboost_emb", block, emb_columns=emb_columns)
    Xa = H.design(train, block, cols).to_numpy(dtype=np.float32)
    ya = pd.to_numeric(train[H.TARGET], errors="coerce").to_numpy(dtype=np.float32)
    if aux is not None and len(aux):
        Xc = H.design(aux, block, cols).to_numpy(dtype=np.float32)
        yc = pd.to_numeric(aux[H.TARGET], errors="coerce").to_numpy(dtype=np.float32)
        if not np.isfinite(yc).all():
            raise MMoEError("a chronic row has no finite target")
    else:
        Xc = np.zeros((0, Xa.shape[1]), dtype=np.float32); yc = np.zeros((0,), dtype=np.float32)

    Xall, mu_x, sd_x = _standardise(np.vstack([Xa, Xc]))
    Xa_s, Xc_s = Xall[:len(Xa)], Xall[len(Xa):]
    centre, scale = float(np.mean(ya)), float(np.std(ya)) or 1.0

    groups = (pd.to_numeric(train["holdout_unit"], errors="coerce").fillna(-1)
              .astype(int).to_numpy() if "holdout_unit" in train.columns
              else np.arange(len(Xa_s)))
    tr_m, va_m, split_note = _grouped_inner_split(groups, seed)

    model = MMoE(cfg.arch(Xa.shape[1])).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.max_epochs, 1))

    def T(a):
        return torch.as_tensor(a, dtype=torch.float32, device=dev)

    Xtr, ytr = T(Xa_s[tr_m]), T((ya[tr_m] - centre) / scale)
    Xva, yva = T(Xa_s[va_m]), T((ya[va_m] - centre) / scale)
    Xch, ych = T(Xc_s), T((yc - centre) / scale)

    best, best_state, bad, epochs = math.inf, None, 0, 0
    for epoch in range(cfg.max_epochs):
        model.train()
        perm = torch.randperm(len(Xtr), device=dev)
        for s in range(0, len(perm), cfg.batch_size):
            b = perm[s:s + cfg.batch_size]
            out = model(Xtr[b])
            loss = heteroscedastic_nll(out["acute"], out["log_sigma_acute"], ytr[b])
            if len(Xch):
                cb = torch.randint(0, len(Xch), (min(cfg.batch_size, len(Xch)),), device=dev)
                oc = model(Xch[cb])
                loss = loss + cfg.chronic_weight * heteroscedastic_nll(
                    oc["chronic"], oc["log_sigma_chronic"], ych[cb])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        epochs = epoch + 1
        model.eval()
        with torch.no_grad():
            v = float(torch.sqrt(torch.mean((model(Xva)["acute"] - yva) ** 2)).item())
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        if not model.ordering_holds(model(Xva)):
            raise MMoEError("the output-space ordering chronic <= acute was violated")

    return FittedMMoE2(model=model, columns=list(cols), centre=centre, scale=scale,
                       mu_x=mu_x, sd_x=sd_x, n_train_rows=int(len(Xa) + len(Xc)),
                       n_aux=int(len(Xc)), fit_seconds=time.perf_counter() - t0,
                       epochs_run=epochs, max_epochs=cfg.max_epochs,
                       stopped_early=bool(epochs < cfg.max_epochs), best_val=best,
                       inner_split=split_note, device=str(dev))


def predict_mmoe2(fitted: FittedMMoE2, frame: pd.DataFrame, block) -> np.ndarray:
    X = H.design(frame, block, fitted.columns).to_numpy(dtype=np.float32)
    X = np.nan_to_num((X - fitted.mu_x) / fitted.sd_x, nan=0.0, posinf=0.0, neginf=0.0)
    dev = next(fitted.model.parameters()).device
    with torch.no_grad():
        z = fitted.model(torch.as_tensor(X, dtype=torch.float32, device=dev))["acute"]
    return z.detach().cpu().numpy() * fitted.scale + fitted.centre
