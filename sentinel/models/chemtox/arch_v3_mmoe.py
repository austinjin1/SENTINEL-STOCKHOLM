"""Training and prediction for the **MMoE comparator** — the missing half of the pinned module.

New module. ``arch_v2_mmoe.py`` is pinned (`348921c7…`) and holds the architecture: ``MMoEConfig``,
``MMoE`` (shared experts, per-task gates, per-task towers, heteroscedastic sigma) and
``ordered_outputs`` (L3's constraint in **output space**: ``chronic = acute − softplus(raw)``). It
is **imported, never modified**. What it never had is a fit loop, so ``arch_v2_arms.build_arm``
raises ``ArmNotImplemented`` for ``"mmoe"`` and the arm has 0 registry rows. This module supplies
the loop, the grid and the GPU path.

Why it matters: ruling **F2** reads claim condition (a) against whichever of ``mmoe`` and
``gpboost_published`` scores lower at pool validation. Neither existed, so **condition (a) could
not be read on any block**. This closes half of that.

Status under ruling **D3** (A5 and re-implementations)
-----------------------------------------------------
Wu et al. 2026 (*J. Chem. Inf. Model.* 66(20):13302-13312, DOI 10.1021/acs.jcim.6c02487) is
paywalled and publishes no code we have opened, so this is a **faithful re-implementation** and any
claim must name it "re-implemented after Wu et al. 2026". **Deviations, listed as D3 requires:**

1. **Tasks.** L3 has six tasks (fish / crustaceans / algae × EC50 / EC10). Ours are the two endpoint
   families of the stamped amendment's targets, ``("acute", "chronic")``, because the arch-v2
   universe is not split by organism group. Declared in the pinned ``TASKS``.
2. **Representation.** L3 fuses descriptors + fingerprints + a 2D GNN. Ours is the project's parity
   block plus the frozen MoLFormer embedding — the same inputs every other R4 arm receives, because
   A4 parity outranks fidelity to the paper's encoder. The GNN is absent.
3. **Ordering.** Kept exactly as L3 does it, in output space, via the pinned ``ordered_outputs``.
4. **Uncertainty.** Heteroscedastic Gaussian NLL per task, as L3 reports; the pinned towers already
   emit ``(value, log_sigma)``.
5. **Optimiser / schedule.** AdamW with cosine decay and early stopping on the fold's own training
   split; the paper's exact schedule is not available to copy.

An independent reviewer must check this module **before the first fit**, per D3. The runner refuses
to start unless ``--reviewed-by`` is passed, so that cannot be skipped silently.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from sentinel.models.chemtox import arch_v2_harness as H
from sentinel.models.chemtox.arch_v2_mmoe import MMoE, MMoEConfig, MMoEError, TASKS

__all__ = ["MMoETrainConfig", "FittedMMoE", "grid", "fit_mmoe", "predict_mmoe",
           "heteroscedastic_nll", "DEVIATIONS"]

DEVIATIONS = (
    "tasks are (acute, chronic), not L3's six organism-group x endpoint tasks",
    "representation is the project parity block + frozen MoLFormer embedding (A4 parity); "
    "L3's 2D GNN branch is absent",
    "optimiser AdamW + cosine decay + early stopping; the paper's schedule is unavailable",
)


@dataclass
class MMoETrainConfig:
    """Everything the fit loop needs that the pinned architecture config does not carry."""

    n_experts: int = 4
    expert_hidden: int = 128
    expert_out: int = 64
    tower_hidden: int = 64
    dropout: float = 0.0
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 1024
    max_epochs: int = 60
    patience: int = 8
    chronic_weight: float = 1.0
    seed: int = 0

    def arch(self, n_features: int) -> MMoEConfig:
        return MMoEConfig(n_features=n_features, n_experts=self.n_experts,
                          expert_hidden=self.expert_hidden, expert_out=self.expert_out,
                          tower_hidden=self.tower_hidden, dropout=self.dropout,
                          tasks=TASKS, enforce_ordering=True)


#: The declared grid. Index 0 is the default, as every other arch-v2 family does it; the draws are
#: deterministic under the split seed so the grid is reproducible and countable.
_SPACE = {
    "n_experts": (2, 4, 8),
    "expert_hidden": (64, 128, 256),
    "expert_out": (32, 64, 128),
    "tower_hidden": (32, 64, 128),
    "dropout": (0.0, 0.1, 0.2),
    "lr": (3e-4, 1e-3, 3e-3),
    "weight_decay": (1e-4, 1e-2),
    "batch_size": (512, 1024, 2048),
    "chronic_weight": (0.25, 0.5, 1.0),
}


def grid(track: str, *, seed: int = 20261110) -> list[dict]:
    """``32`` configurations on T1 and ``16`` on T6, per the stamped caps. Index 0 = defaults."""
    n = {"T1": 32, "T6": 16}.get(track)
    if n is None:
        raise MMoEError(f"track must be 'T1' or 'T6', got {track!r}")
    rng = np.random.default_rng(seed + (0 if track == "T1" else 1))
    out: list[dict] = [{}]
    seen = {()}
    while len(out) < n:
        draw = {k: v[int(rng.integers(len(v)))] for k, v in _SPACE.items()}
        key = tuple(sorted(draw.items()))
        if key in seen:
            continue
        seen.add(key)
        out.append(draw)
    return out


def heteroscedastic_nll(value: Tensor, log_sigma: Tensor, target: Tensor) -> Tensor:
    """Gaussian NLL with a predicted per-row sigma, as L3 reports. ``log_sigma`` is clamped so a
    collapsing sigma cannot drive the loss to -inf."""
    ls = log_sigma.clamp(-6.0, 4.0)
    inv_var = torch.exp(-2.0 * ls)
    return (0.5 * inv_var * (value - target) ** 2 + ls).mean()


@dataclass
class FittedMMoE:
    model: MMoE
    columns: list[str]
    centre: float
    scale: float
    n_train_rows: int
    n_aux: int
    fit_seconds: float
    epochs_run: int
    best_val: float
    device: str
    note: str

    # the harness's parity_record reads these names off a Fitted; mirror them
    name: str = "mmoe"
    track: str = ""
    aux_target: str | None = "H3"


def _standardise(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    sd[~np.isfinite(sd) | (sd < 1e-8)] = 1.0
    mu[~np.isfinite(mu)] = 0.0
    return np.nan_to_num((X - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0), mu, sd


def fit_mmoe(track: str, train: pd.DataFrame, block, *, emb_columns: Sequence[str],
             aux: pd.DataFrame | None, params: dict, seed: int = 0,
             device: str | None = None, threads: int = 6) -> FittedMMoE:
    """Fit the MMoE comparator on the fold's acute rows plus its **fold-clean** chronic rows.

    Parity (A4): the feature columns are the same parity-block + embedding set every R4 arm gets,
    and the chronic rows are the same fold-clean auxiliary frame ``r3_multitask_stack_gbm``
    receives — never a different or larger set.
    """
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(min(int(threads), 4))  # CPU policy 2026-12-08
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    cfg = MMoETrainConfig(seed=seed, **{k: v for k, v in params.items()
                                        if k in MMoETrainConfig.__dataclass_fields__})
    cols = H.feature_columns_for("xgboost_emb", block, emb_columns=emb_columns)
    Xa = H.design(train, block, cols).to_numpy(dtype=np.float32)
    ya = pd.to_numeric(train[H.TARGET], errors="coerce").to_numpy(dtype=np.float32)
    n_aux = 0
    if aux is not None and len(aux):
        Xc = H.design(aux, block, cols).to_numpy(dtype=np.float32)
        yc = pd.to_numeric(aux[H.TARGET], errors="coerce").to_numpy(dtype=np.float32)
        if not np.isfinite(yc).all():
            raise MMoEError("a chronic row has no finite target")
        n_aux = int(len(Xc))
    else:
        Xc = np.zeros((0, Xa.shape[1]), dtype=np.float32)
        yc = np.zeros((0,), dtype=np.float32)

    Xall, mu, sd = _standardise(np.vstack([Xa, Xc]))
    Xa_s, Xc_s = Xall[:len(Xa)], Xall[len(Xa):]
    centre = float(np.mean(ya))
    scale = float(np.std(ya)) or 1.0

    model = MMoE(cfg.arch(Xa.shape[1])).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.max_epochs, 1))

    # an inner split of the fold's TRAINING rows only, for early stopping. No validation row and no
    # auxiliary row of the scored fold is involved.
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(Xa_s))
    cut = max(1, int(0.9 * len(idx)))
    tr_i, va_i = idx[:cut], idx[cut:]
    if not len(va_i):
        tr_i, va_i = idx, idx[:1]

    def tens(x):
        return torch.as_tensor(x, dtype=torch.float32, device=dev)

    Xtr, ytr = tens(Xa_s[tr_i]), tens((ya[tr_i] - centre) / scale)
    Xva, yva = tens(Xa_s[va_i]), tens((ya[va_i] - centre) / scale)
    Xch, ych = tens(Xc_s), tens((yc - centre) / scale)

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

    fitted = FittedMMoE(model=model, columns=list(cols), centre=centre, scale=scale,
                        n_train_rows=int(len(Xa) + len(Xc)), n_aux=n_aux,
                        fit_seconds=time.perf_counter() - t0, epochs_run=epochs,
                        best_val=best, device=str(dev),
                        note="re-implemented after Wu et al. 2026 (D3); pool acute rows + "
                             "fold-clean chronic rows, ordering in output space")
    fitted.track = track
    fitted._mu, fitted._sd = mu, sd       # type: ignore[attr-defined]
    return fitted


def predict_mmoe(fitted: FittedMMoE, frame: pd.DataFrame, block) -> np.ndarray:
    """The acute head on the fold's validation rows, back on the log10 target scale."""
    X = H.design(frame, block, fitted.columns).to_numpy(dtype=np.float32)
    X = np.nan_to_num((X - fitted._mu) / fitted._sd,                 # type: ignore[attr-defined]
                      nan=0.0, posinf=0.0, neginf=0.0)
    dev = next(fitted.model.parameters()).device
    with torch.no_grad():
        out = fitted.model(torch.as_tensor(X, dtype=torch.float32, device=dev))
        z = out["acute"].detach().cpu().numpy()
    return z * fitted.scale + fitted.centre
