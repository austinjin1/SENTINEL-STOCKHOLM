"""TRIDENT-2 retrained from source on our training side — the mandatory published comparator.

New module. Nothing pinned is edited.

Why it is retrained rather than scored
--------------------------------------
TRIDENT-2 (Käll et al., bioRxiv 2026-09-29, DOI 10.64898/2026.09.23.753795; code
``github.com/StyrbjornKall/TRIDENT_2``, Apache-2.0, HEAD ``e5ad83a5``) trained on 560,780
ECOTOX-derived assays that cover our rows. **Scoring its released weights on our blocks would
measure memorisation**, so ruling **S4** requires a retrain that:

* starts only from **label-free pretrained components** — here the frozen MoLFormer-XL embedding
  already cached for this round, which saw structures and no toxicity label, and never any
  toxicity-trained weights (not TRIDENT-1, not TRIDENT-2, not ours);
* runs **per track**, on the same training side as P1;
* has a pre-declared tuning budget inside the 44 GPU-h cap;
* never has its released weights scored on our blocks.

What it reproduces, read off its own code (D9)
----------------------------------------------
Verified in the clone at HEAD ``e5ad83a5``:

* the regression criterion is ``nn.MSELoss()`` or ``nn.L1Loss()``
  (``training/train_utils.py:742-748``) — a **point** loss, no censored term anywhere in the tree;
* ``endpoint_constraint_loss`` (``model/model_utils.py:58-81``) is a hinge **between two point
  predictions**: ``F.relu(preds["NOEC"] + margin - preds["LOEC"]).mean()`` plus the EC10/EC50 pair,
  scaled by ``wrong_ordering_penalty_weight`` (default 0.1, margin 1e-3);
* a ``TaxonomicRankingLoss`` penalises the MSE between an ancestor-taxon prediction and the mean of
  its descendants' predictions, weighted by ``lambda_hier``;
* duration enters as ``log10(duration)``, a plain input feature.

All four are reproduced here, with the paper's default weights where the code states them.

Declared deviations (ruling D3)
-------------------------------
1. **Encoder.** The published model fine-tunes a ChemBERTa-family SMILES transformer. Ours is a
   trainable MLP on **the parity block only - no pretrained embedding at all** (addendum 02 S2:
   the cached MoLFormer vectors covered 69 % of round-3 rows, and the lever is measured negative,
   so no arm receives it). S4 forbids any toxicity-trained initialisation. This is the largest
   deviation, it may make the comparator weaker than the paper's, it is disclosed beside every
   result, and it must never be read as "we beat TRIDENT-2".
2. **Scale.** Trained on our track's training side, not on 560,780 assays.
3. **Tasks.** Four heads, ``NOEC``/``LOEC``/``EC10``/``EC50``, as its ordering loss assumes.
4. **Schedule.** AdamW with cosine decay and early stopping; the paper's exact schedule is not
   available to copy.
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
from sentinel.models.chemtox import ladder_data as LD

__all__ = ["Trident2Error", "TASKS", "Trident2Config", "Trident2Net", "FittedTrident2",
           "endpoint_constraint_loss", "taxonomic_ranking_loss", "grid", "fit_trident2",
           "predict_trident2", "DEVIATIONS", "training_row_mask", "EXTRA_FEATURES"]

#: The four heads its ordering loss assumes, in the paper's order.
TASKS = ("NOEC", "LOEC", "EC10", "EC50")

#: Which reported endpoint trains which head. NOEL/LOEL are the same quantities under other names.
_ENDPOINT_TO_TASK = {"NOEC": "NOEC", "NOEL": "NOEC", "LOEC": "LOEC", "LOEL": "LOEC",
                     "EC10": "EC10", "EC50": "EC50", "LC50": "EC50", "MATC": "LOEC"}

DEVIATIONS = (
    "encoder: a trainable MLP on the parity block only - NO pretrained embedding (addendum 02 "
    "S2) - not a fine-tuned ChemBERTa; S4 forbids toxicity-trained initialisation",
    "scale: our track's training side, not 560,780 assays",
    "tasks: four heads (NOEC, LOEC, EC10, EC50), as its ordering loss assumes",
    "schedule: AdamW + cosine decay + early stopping; the paper's schedule is unavailable",
)


#: The feature columns this arm adds to the parity block's list, by name. Its design matrix is
#: ``H.design(...)`` plus ``log10(duration_h)``, appended in :func:`fit_trident2`; naming it here
#: lets the F4 parity gate record what the arm's design REALLY holds without restating the code.
EXTRA_FEATURES = ("log10_duration_h",)


class Trident2Error(ValueError):
    """A declared rule about the TRIDENT-2 re-implementation was violated."""


def training_row_mask(frame: pd.DataFrame) -> np.ndarray:
    """**The rows this comparator trains on** — a boolean mask over ``frame``, no fitting.

    Its code filters ``conc_sign`` but scores whatever passes on its POINT value; we keep the
    uncensored rows that map to one of its four heads, which is the comparable and the more
    favourable choice for it.

    :func:`fit_trident2` selects its rows through this function, and so does the F4 parity gate
    when it derives this arm's **realised** row usage before any arm of the fold is fitted (lead
    determination 2026-12-16, clause 15). One definition, two readers.
    """
    ep = frame["endpoint_norm"].astype("string").fillna("")
    has_task = ep.map(_ENDPOINT_TO_TASK).notna().to_numpy()
    uncensored = ~frame["censored"].astype(bool).to_numpy()
    return has_task & uncensored


@dataclass
class Trident2Config:
    n_features: int
    hidden: int = 512
    depth: int = 3
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 1024
    max_epochs: int = 60
    patience: int = 8
    loss_function: str = "L1Loss"                 # its default when the name does not match
    wrong_ordering_penalty_weight: float = 0.1    # its default
    ordering_margin: float = 1e-3                 # its default
    lambda_hier: float = 0.1                      # TaxonomicRankingLoss weight
    seed: int = 0


def endpoint_constraint_loss(preds: dict[str, Tensor], weight: float = 0.1,
                             margin: float = 1e-3) -> Tensor:
    """Its ``endpoint_constraint_loss``, as written: a hinge between two POINT predictions.

    ``relu(lower + margin - higher)`` for the NOEC/LOEC and EC10/EC50 pairs. This is the object P1
    replaces: it penalises a violation between two estimates rather than changing what is estimated.
    """
    zero = next(iter(preds.values())).sum() * 0.0
    pen = zero
    if "NOEC" in preds and "LOEC" in preds:
        pen = pen + torch.relu(preds["NOEC"] + margin - preds["LOEC"]).mean()
    if "EC10" in preds and "EC50" in preds:
        pen = pen + torch.relu(preds["EC10"] + margin - preds["EC50"]).mean()
    return weight * pen


def taxonomic_ranking_loss(pred: Tensor, parent_codes: Tensor, lambda_hier: float = 0.1) -> Tensor:
    """Its hierarchical-consistency loss: MSE between a parent's mean and its children's mean.

    The released code predicts the parent taxon's response from its own embedding; without a taxon
    embedding table here, the parent's prediction is the group mean, which is the same consistency
    statement with one fewer parameter. Declared as part of deviation 1.
    """
    if not len(pred):
        return pred.sum() * 0.0
    uniq = torch.unique(parent_codes)
    if len(uniq) < 2:
        return pred.sum() * 0.0
    terms = []
    for g in uniq:
        m = parent_codes == g
        if int(m.sum()) < 2:
            continue
        child = pred[m]
        terms.append((child.mean() - child).pow(2).mean())
    if not terms:
        return pred.sum() * 0.0
    return lambda_hier * torch.stack(terms).mean()


class Trident2Net(nn.Module):
    """Frozen-embedding trunk + four point heads, plus ``log10 duration`` as an input feature."""

    def __init__(self, cfg: Trident2Config) -> None:
        super().__init__()
        self.cfg = cfg
        layers: list[nn.Module] = []
        d = cfg.n_features
        for _ in range(max(1, cfg.depth)):
            layers += [nn.Linear(d, cfg.hidden), nn.ReLU(), nn.Dropout(cfg.dropout)]
            d = cfg.hidden
        self.trunk = nn.Sequential(*layers)
        self.heads = nn.ModuleDict({t: nn.Linear(d, 1) for t in TASKS})

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        z = self.trunk(x)
        return {t: self.heads[t](z).squeeze(-1) for t in TASKS}


_SPACE = {
    "hidden": (256, 512, 1024),
    "depth": (2, 3, 4),
    "dropout": (0.0, 0.1, 0.2),
    "lr": (3e-4, 1e-3, 3e-3),
    "loss_function": ("L1Loss", "MSELoss"),
    "wrong_ordering_penalty_weight": (0.0, 0.1, 0.3),
    "lambda_hier": (0.0, 0.1, 0.3),
    "batch_size": (512, 1024),
}


def grid(n: int = 8, *, seed: int = 20261207) -> list[dict]:
    """A pre-declared budget of ``n`` configurations; index 0 is the paper's defaults (S4)."""
    rng = np.random.default_rng(seed + 7)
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


@dataclass
class FittedTrident2:
    model: Trident2Net
    columns: list[str]
    centre: float
    scale: float
    mu_x: np.ndarray
    sd_x: np.ndarray
    n_rows: int
    fit_seconds: float
    epochs_run: int
    best_val: float
    device: str
    rows_by_task: dict


def _standardise(X):
    mu = np.nanmean(X, axis=0); sd = np.nanstd(X, axis=0)
    sd[~np.isfinite(sd) | (sd < 1e-8)] = 1.0
    mu[~np.isfinite(mu)] = 0.0
    return np.nan_to_num((X - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0), mu, sd


def fit_trident2(train: pd.DataFrame, block, *, emb_columns: Sequence[str],
                 params: dict | None = None, seed: int = 0, threads: int = 6,
                 device: str | None = None) -> FittedTrident2:
    """Retrain the comparator on one track's training side. Point targets, as its code does."""
    t0 = time.perf_counter()
    params = dict(params or {})
    torch.manual_seed(seed); np.random.seed(seed)
    torch.set_num_threads(min(int(threads), 4))  # CPU policy 2026-12-08
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    f = train.copy()
    ep = f["endpoint_norm"].astype("string").fillna("")
    f["_task"] = ep.map(_ENDPOINT_TO_TASK)
    if not int(f["_task"].notna().sum()):
        raise Trident2Error("no row maps to a TRIDENT-2 task")
    # The rows come from training_row_mask(), which is also what the F4 parity gate calls to derive
    # this arm's realised row usage before any arm of the fold is fitted (determination
    # 2026-12-16, clause 15). Previously the predicate lived only here and the gate had no way to
    # ask for it.
    f = f[training_row_mask(train)].copy()
    y = pd.to_numeric(f[LD.TARGET], errors="coerce").to_numpy(dtype=np.float32)
    if not np.isfinite(y).all():
        raise Trident2Error("a training row has no finite target")

    cols = H.feature_columns_for("xgboost_emb", block, emb_columns=emb_columns)
    Xr = H.design(f, block, cols).to_numpy(dtype=np.float32)
    # duration as log10 hours, exactly as train_adore.py does it
    dur = np.log10(pd.to_numeric(f["duration_h"], errors="coerce").fillna(48.0)
                   .clip(lower=1e-3).to_numpy(dtype=np.float32))
    Xr = np.hstack([Xr, dur[:, None]])
    X, mu_x, sd_x = _standardise(Xr)
    centre, scale = float(np.mean(y)), float(np.std(y)) or 1.0
    task_idx = {t: np.flatnonzero(f["_task"].to_numpy() == t) for t in TASKS}
    parent = pd.factorize(f["genus"].astype(str) if "genus" in f.columns
                          else f["latin_name"].astype(str))[0].astype(np.int64)

    cfg = Trident2Config(n_features=X.shape[1], seed=seed,
                         **{k: v for k, v in params.items()
                            if k in Trident2Config.__dataclass_fields__
                            and k not in ("n_features", "seed")})
    model = Trident2Net(cfg).to(dev)
    crit = nn.MSELoss() if cfg.loss_function == "MSELoss" else nn.L1Loss()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.max_epochs, 1))

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    cut = max(1, int(0.9 * len(idx)))
    tr_i, va_i = idx[:cut], (idx[cut:] if len(idx) - cut else idx[:1])

    def T(a, dt=torch.float32):
        return torch.as_tensor(a, dtype=dt, device=dev)

    Xt, yt, pt = T(X), T((y - centre) / scale), T(parent, torch.int64)
    task_of = f["_task"].to_numpy()

    def batch_loss(rows: np.ndarray) -> Tensor:
        preds = model(Xt[rows])
        total = preds["EC50"].sum() * 0.0
        for t in TASKS:
            m = np.flatnonzero(task_of[rows] == t)
            if len(m):
                total = total + crit(preds[t][T(m, torch.int64)], yt[rows][T(m, torch.int64)])
        total = total + endpoint_constraint_loss(
            preds, cfg.wrong_ordering_penalty_weight, cfg.ordering_margin)
        if cfg.lambda_hier > 0:
            total = total + taxonomic_ranking_loss(preds["EC50"], pt[rows], cfg.lambda_hier)
        return total

    best, best_state, bad, epochs = math.inf, None, 0, 0
    for epoch in range(cfg.max_epochs):
        model.train()
        perm = rng.permutation(tr_i)
        for s in range(0, len(perm), cfg.batch_size):
            b = perm[s:s + cfg.batch_size]
            loss = batch_loss(b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        epochs = epoch + 1
        model.eval()
        with torch.no_grad():
            v = float(batch_loss(va_i).item())
        if v < best - 1e-6:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return FittedTrident2(model=model, columns=list(cols), centre=centre, scale=scale,
                         mu_x=mu_x, sd_x=sd_x, n_rows=int(len(X)),
                         fit_seconds=time.perf_counter() - t0, epochs_run=epochs,
                         best_val=best, device=str(dev),
                         rows_by_task={t: int(len(v)) for t, v in task_idx.items()})


def predict_trident2(fitted: FittedTrident2, frame: pd.DataFrame, block) -> np.ndarray:
    """The head matching each row's own endpoint, on the log10 target scale."""
    f = frame.copy()
    ep = f["endpoint_norm"].astype("string").fillna("")
    task = ep.map(_ENDPOINT_TO_TASK).fillna("EC50").to_numpy()
    X = H.design(f, block, fitted.columns).to_numpy(dtype=np.float32)
    dur = np.log10(pd.to_numeric(f["duration_h"], errors="coerce").fillna(48.0)
                   .clip(lower=1e-3).to_numpy(dtype=np.float32))
    X = np.hstack([X, dur[:, None]])
    X = np.nan_to_num((X - fitted.mu_x) / fitted.sd_x, nan=0.0, posinf=0.0, neginf=0.0)
    dev = next(fitted.model.parameters()).device
    with torch.no_grad():
        preds = fitted.model(torch.as_tensor(X, dtype=torch.float32, device=dev))
    out = np.zeros(len(f), dtype=float)
    for t in TASKS:
        m = task == t
        if m.any():
            out[m] = preds[t].detach().cpu().numpy()[m]
    return out * fitted.scale + fitted.centre
