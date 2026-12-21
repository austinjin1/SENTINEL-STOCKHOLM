"""P1 **ChemTox-LADDER**: one latent threshold, interval likelihood, ordering by construction.

New module. Nothing pinned is edited.

The claim (amendment §1), and where each piece lives
----------------------------------------------------
``theta(chem, species, duration)`` is **one** latent chronic effect threshold. Every ECOTOX row is
an **interval observation** of it (:mod:`ladder_data`), and the orderings that are true *by
definition* hold by construction rather than by penalty:

* ``NOEC <= theta <= LOEC`` holds because NOEC and LOEC are *bounds on theta*, not two predictions
  to be ordered. Nothing enforces it; there is nothing to violate.
* ``log10 EC50 = theta + softplus(u_acr)`` makes chronic <= acute non-negative by construction, and
  ``u_acr`` is a reported quantity with an interval.
* ``EC10`` gets a **free** offset, because it is not ordered against LOEC by definition
  (amendment §1).
* duration enters **only** through a monotone saturating law, never the trunk.

The duration law
----------------
``theta(t) = theta_inf - log10(1 - exp(-k t))``, clamped, computed in fp32 inside an
autocast-disabled block, and unit-tested against an fp64 reference from 1 h to 26,298 h. It is
monotone non-increasing in ``t`` analytically, so the model cannot predict that longer exposure is
less toxic.

The five modes (ablations A0-A4, amendment §4)
----------------------------------------------
One trunk, one data pipeline; only the target construction and the loss change, so a difference is
attributable.

=======  =================================================================================
``A0``   drop-censored: only exact observations. What every published ECOTOX model does.
``A1``   point targets + endpoint one-hots, no latent, no chain. The TRIDENT-2 / Wu / R3 form.
``A2``   the interval, but a **hinge** (residual clipping) — Chemprop's ``bounded-mse`` form.
``A3``   the candidate: a proper **Tobit** likelihood via ``log_ndtr``.
``A4``   intervals and a Tobit term, but the ordering imposed as a **relu penalty** between
         separate heads instead of by construction. TRIDENT-2's regulariser.
=======  =================================================================================

``A2`` exists because Chemprop ships ``bounded-mse`` as residual clipping, which is a hinge and not
a likelihood: it has no CDF term, so it gives no calibration and **zero gradient on confident
errors at bounded rows**. If ``A2 ~= A3`` the contribution is the data construction alone, which is
a smaller but still reportable result.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from sentinel.models.chemtox import arch_v2_harness as H
from sentinel.models.chemtox import ladder_data as LD

__all__ = ["LadderError", "MODES", "LadderConfig", "DurationLaw", "LadderNet", "FittedLadder",
           "tobit_nll", "hinge_loss", "grid", "prepare_ladder", "PreparedLadder", "fit_ladder", "predict_ladder", "SQRT2"]

MODES = ("A0", "A1", "A2", "A3", "A4")
SQRT2 = math.sqrt(2.0)
_LOG10 = math.log(10.0)


class LadderError(ValueError):
    """A declared rule about the LADDER model was violated."""


@dataclass
class LadderConfig:
    n_features: int
    mode: str = "A3"
    hidden: int = 256
    depth: int = 2
    dropout: float = 0.0
    latent: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 1024
    max_epochs: int = 60
    patience: int = 8
    sigma_floor: float = 0.05
    duration_law: bool = True
    ordering_penalty_weight: float = 0.1       # A4 only
    seed: int = 0

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise LadderError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.n_features <= 0:
            raise LadderError("n_features must be positive")


# ====================================================================== the duration law

class DurationLaw(nn.Module):
    """``theta(t) = theta_inf - log10(1 - exp(-k t))``, monotone non-increasing in ``t``.

    ``k`` comes from a per-row log-rate, bounded so ``k t`` stays in a range where ``-expm1(-kt)``
    is representable: fp16 ``expm1`` near zero loses all precision, so the body is forced to fp32
    with autocast disabled. ``t`` is in hours.
    """

    def __init__(self, log_k_min: float = -8.0, log_k_max: float = 2.0) -> None:
        super().__init__()
        self.log_k_min, self.log_k_max = float(log_k_min), float(log_k_max)

    def forward(self, theta_inf: Tensor, log_k_raw: Tensor, t_hours: Tensor) -> Tensor:
        with torch.autocast(device_type=theta_inf.device.type, enabled=False):
            theta_inf = theta_inf.float()
            log_k = (self.log_k_min
                     + (self.log_k_max - self.log_k_min) * torch.sigmoid(log_k_raw.float()))
            t = t_hours.float().clamp(min=1e-3)
            kt = (torch.exp(log_k) * t).clamp(min=1e-7, max=60.0)
            # correction = -log10(1 - exp(-kt)) = -log(-expm1(-kt))/log(10).
            # It is >= 0 and DECREASING in kt, so theta_inf + correction is decreasing in t:
            # a short exposure needs a HIGHER concentration (less toxic) and the curve falls to the
            # incipient value theta_inf. Adding it, not subtracting it, is the direction that makes
            # longer exposure more toxic; the fp64 unit test is what pins the sign.
            correction = -torch.log(-torch.expm1(-kt)) / _LOG10
            return theta_inf + correction

    @staticmethod
    def reference_fp64(theta_inf: float, k: float, t: float) -> float:
        """An independent fp64 reference for the unit test: ``theta_inf - log10(1 - exp(-kt))``."""
        return theta_inf - math.log10(1.0 - math.exp(-k * t))


# ====================================================================== losses

def _log_ndtr(x: Tensor) -> Tensor:
    """``log Phi(x)``, stable in both tails. ``torch.special.log_ndtr`` is the point of this module:
    clamping ``1 - Phi`` instead gives **zero gradient on confident errors at bounded rows**."""
    return torch.special.log_ndtr(x)


def tobit_nll(mu: Tensor, log_sigma: Tensor, lo: Tensor, hi: Tensor, kind_code: Tensor,
              sigma_floor: float = 0.05) -> Tensor:
    """**A3**: a proper censored Gaussian likelihood.

    ``kind_code``: 0 exact, 1 lower (``theta > lo``), 2 upper (``theta <= hi``), 3 both.
    """
    sigma = torch.nn.functional.softplus(log_sigma) + sigma_floor
    ls = torch.log(sigma)
    out = torch.zeros_like(mu)

    m = kind_code == 0
    if m.any():
        z = (lo[m] - mu[m]) / sigma[m]
        out[m] = 0.5 * z ** 2 + ls[m] + 0.5 * math.log(2.0 * math.pi)
    m = kind_code == 1                                  # P(theta > lo) = 1 - Phi(z) = Phi(-z)
    if m.any():
        out[m] = -_log_ndtr(-(lo[m] - mu[m]) / sigma[m])
    m = kind_code == 2                                  # P(theta <= hi) = Phi(z)
    if m.any():
        out[m] = -_log_ndtr((hi[m] - mu[m]) / sigma[m])
    m = kind_code == 3                                  # P(lo < theta <= hi)
    if m.any():
        a = (lo[m] - mu[m]) / sigma[m]
        b = (hi[m] - mu[m]) / sigma[m]
        # log(Phi(b) - Phi(a)) computed as log Phi(b) + log1p(-exp(logPhi(a)-logPhi(b)))
        lpb, lpa = _log_ndtr(b), _log_ndtr(a)
        diff = torch.clamp(lpa - lpb, max=-1e-7)
        out[m] = -(lpb + torch.log1p(-torch.exp(diff)))
    return out.mean()


def hinge_loss(mu: Tensor, lo: Tensor, hi: Tensor, kind_code: Tensor) -> Tensor:
    """**A2**: residual clipping, Chemprop's ``bounded-mse`` form. No CDF, so no calibration."""
    target = torch.where(kind_code == 2, hi, lo)
    pred = mu.clone()
    pred = torch.where((kind_code == 1) & (mu > lo), target, pred)   # satisfied lower bound
    pred = torch.where((kind_code == 2) & (mu < hi), target, pred)   # satisfied upper bound
    both_ok = (kind_code == 3) & (mu > lo) & (mu <= hi)
    pred = torch.where(both_ok, target, pred)
    target = torch.where(kind_code == 3, torch.clamp(mu, min=lo.clamp(min=-1e30),
                                                     max=hi.clamp(max=1e30)), target)
    return torch.mean((pred - target) ** 2)


# ====================================================================== the net

class LadderNet(nn.Module):
    """Trunk -> (theta_inf, log_k, log_sigma, u_acr, delta_ec10). Duration never enters the trunk."""

    def __init__(self, cfg: LadderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        layers: list[nn.Module] = []
        d = cfg.n_features
        for _ in range(max(1, cfg.depth)):
            layers += [nn.Linear(d, cfg.hidden), nn.ReLU()]
            if cfg.dropout > 0:
                layers.append(nn.Dropout(cfg.dropout))
            d = cfg.hidden
        layers += [nn.Linear(d, cfg.latent), nn.ReLU()]
        self.trunk = nn.Sequential(*layers)
        self.theta_inf = nn.Linear(cfg.latent, 1)
        self.log_k = nn.Linear(cfg.latent, 1)
        self.log_sigma = nn.Linear(cfg.latent, 1)
        self.u_acr = nn.Linear(cfg.latent, 1)          # acute-to-chronic offset, softplus'd
        self.delta_ec10 = nn.Parameter(torch.zeros(1))  # free, not ordered by definition
        self.law = DurationLaw()
        if cfg.mode == "A1":
            # the published form: one unconstrained head, endpoint identity supplied as features
            self.point_head = nn.Linear(cfg.latent, 1)
        if cfg.mode == "A4":
            # separate heads, ordering imposed as a penalty instead of by construction
            self.acute_head = nn.Linear(cfg.latent, 1)

    def forward(self, x: Tensor, t_hours: Tensor, is_acute: Tensor,
                is_ec10: Tensor) -> dict:
        z = self.trunk(x)
        log_sigma = self.log_sigma(z).squeeze(-1)
        if self.cfg.mode == "A1":
            return {"mu": self.point_head(z).squeeze(-1), "log_sigma": log_sigma,
                    "acr": torch.zeros_like(log_sigma)}
        theta_inf = self.theta_inf(z).squeeze(-1)
        if self.cfg.duration_law:
            theta = self.law(theta_inf, self.log_k(z).squeeze(-1), t_hours)
        else:
            theta = theta_inf
        acr = nn.functional.softplus(self.u_acr(z).squeeze(-1))
        if self.cfg.mode == "A4":
            mu_acute = self.acute_head(z).squeeze(-1)       # unconstrained; penalised later
        else:
            mu_acute = theta + acr                          # by construction, acute >= chronic
        mu = torch.where(is_acute > 0, mu_acute, theta + is_ec10 * self.delta_ec10)
        return {"mu": mu, "log_sigma": log_sigma, "acr": acr, "theta": theta,
                "mu_acute": mu_acute}

    def ordering_holds(self, out: dict) -> bool:
        if "theta" not in out:
            return True
        return bool(torch.all(out["mu_acute"] >= out["theta"] - 1e-4))


# ====================================================================== grid

_SPACE = {
    "hidden": (128, 256, 512),
    "depth": (1, 2, 3),
    "dropout": (0.0, 0.1, 0.2),
    "latent": (32, 64, 128),
    "lr": (3e-4, 1e-3, 3e-3),
    "weight_decay": (1e-4, 1e-2),
    "batch_size": (512, 1024, 2048),
    "sigma_floor": (0.02, 0.05, 0.1),
}


def grid(n: int = 16, *, seed: int = 20261207) -> list[dict]:
    """``n`` configurations, index 0 the default, deterministic under the round-3 seed."""
    rng = np.random.default_rng(seed)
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


# ====================================================================== fit / predict

@dataclass
class FittedLadder:
    model: LadderNet
    columns: list[str]
    centre: float
    scale: float
    mu_x: np.ndarray
    sd_x: np.ndarray
    mode: str
    n_obs: int
    censored_fraction: float
    fit_seconds: float
    epochs_run: int
    best_val: float
    device: str
    interval_report: dict = field(default_factory=dict)


_KIND_CODE = {"exact": 0, "lower": 1, "upper": 2, "both": 3}


def _codes(iv: LD.Intervals) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    code = np.array([_KIND_CODE[k] for k in iv.kind], dtype=np.int64)
    lo = np.where(np.isfinite(iv.lo), iv.lo, 0.0).astype(np.float32)
    hi = np.where(np.isfinite(iv.hi), iv.hi, 0.0).astype(np.float32)
    return code, lo, hi


def _standardise(X: np.ndarray):
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    sd[~np.isfinite(sd) | (sd < 1e-8)] = 1.0
    mu[~np.isfinite(mu)] = 0.0
    return np.nan_to_num((X - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0), mu, sd


@dataclass
class PreparedLadder:
    """Everything a fit needs that does NOT depend on the hyper-parameters.

    SPEED ONLY (CPU policy, 2026-12-07). The interval construction, the design matrix and the
    standardisation cost far more than a fit's epochs, and they depend only on (fold, mode) — so a
    runner prepares once per fold and mode and reuses it across that entry's configurations.
    No stamped quantity changes: ``fit_ladder`` computes exactly the same arrays whether it is
    handed a bundle or builds one, and the equivalence is asserted by
    ``test_prepared_fit_matches_an_unprepared_fit``.
    """

    cols: list[str]
    X: np.ndarray
    mu_x: np.ndarray
    sd_x: np.ndarray
    lo_s: np.ndarray
    hi_s: np.ndarray
    code: np.ndarray
    t_h: np.ndarray
    is_acute: np.ndarray
    is_ec10: np.ndarray
    centre: float
    scale: float
    n_obs: int
    censored_fraction: float
    interval_report: dict


def prepare_ladder(train: pd.DataFrame, block, *, emb_columns: Sequence[str],
                   mode: str = "A3") -> PreparedLadder:
    """Build the hyper-parameter-independent arrays for one (fold, mode)."""
    # The mode's construction comes from LD.MODE_SWITCHES, which is also what the F4 parity gate
    # reads to derive this mode's REALISED row usage before anything is fitted (lead determination
    # 2026-12-16, clause 15). One definition, two readers: the gate cannot certify a construction
    # that differs from the one this fit then uses.
    iv = LD.intervals_for_mode(train, mode=mode)
    if not len(iv):
        raise LadderError(f"mode {mode}: no observations survived the construction")
    frame = iv.frame
    cols = H.feature_columns_for("xgboost_emb", block, emb_columns=emb_columns)
    if mode == "A1":
        ep_cols = H._endpoint_columns([frame])
        frame = H._add_endpoint_columns(frame, ep_cols, chronic=True)
        cols = list(cols) + list(ep_cols)
    Xr = H.design(frame, block, cols).to_numpy(dtype=np.float32)
    X, mu_x, sd_x = _standardise(Xr)
    code, lo, hi = _codes(iv)
    if mode == "A1":
        pt = LD.as_point_targets(iv).astype(np.float32)
        lo, hi = pt.copy(), pt.copy()
        code = np.zeros(len(pt), dtype=np.int64)
    anchor_v = np.where(code == 2, hi, lo)
    finite = np.isfinite(anchor_v)
    centre = float(np.mean(anchor_v[finite])) if finite.any() else 0.0
    scale = float(np.std(anchor_v[finite])) or 1.0
    t_h = pd.to_numeric(frame["duration_h"], errors="coerce").fillna(48.0) \
        .clip(lower=1e-3).to_numpy(dtype=np.float32)
    return PreparedLadder(
        cols=list(cols), X=X, mu_x=mu_x, sd_x=sd_x,
        lo_s=((lo - centre) / scale).astype(np.float32),
        hi_s=((hi - centre) / scale).astype(np.float32), code=code, t_h=t_h,
        is_acute=(iv.family == "acute").astype(np.float32),
        is_ec10=(iv.endpoint == "EC10").astype(np.float32),
        centre=centre, scale=scale, n_obs=int(len(X)),
        censored_fraction=iv.censored_fraction(), interval_report=iv.report)


def fit_ladder(train: pd.DataFrame, block, *, emb_columns: Sequence[str], mode: str = "A3",
               params: dict | None = None, seed: int = 0, threads: int = 6,
               device: str | None = None,
               prepared: "PreparedLadder | None" = None) -> FittedLadder:
    """Fit one LADDER mode on a training side. ``train`` must carry the target column."""
    t0 = time.perf_counter()
    params = dict(params or {})
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(min(int(threads), 4))  # CPU policy 2026-12-08
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    prep = prepared if prepared is not None else prepare_ladder(
        train, block, emb_columns=emb_columns, mode=mode)
    cols, X, mu_x, sd_x = prep.cols, prep.X, prep.mu_x, prep.sd_x
    code, lo_s, hi_s = prep.code, prep.lo_s, prep.hi_s
    centre, scale = prep.centre, prep.scale
    t_h, is_acute, is_ec10 = prep.t_h, prep.is_acute, prep.is_ec10
    if False:   # the pre-refactor inline construction, now in prepare_ladder
        pass
    if mode == "A1" and False:
        pass

    cfg = LadderConfig(n_features=X.shape[1], mode=mode, seed=seed,
                       **{k: v for k, v in params.items()
                          if k in LadderConfig.__dataclass_fields__
                          and k not in ("n_features", "mode", "seed")})
    model = LadderNet(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.max_epochs, 1))

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    cut = max(1, int(0.9 * len(idx)))
    tr_i, va_i = idx[:cut], (idx[cut:] if len(idx) - cut else idx[:1])

    def T(a, dt=torch.float32):
        return torch.as_tensor(a, dtype=dt, device=dev)

    pack = lambda i: (T(X[i]), T(t_h[i]), T(is_acute[i]), T(is_ec10[i]),
                      T(lo_s[i]), T(hi_s[i]), T(code[i], torch.int64))
    Xtr, ttr, atr, etr, lotr, hitr, ctr = pack(tr_i)
    Xva, tva, ava, eva, lova, hiva, cva = pack(va_i)

    def loss_of(out, lo_b, hi_b, c_b):
        if cfg.mode == "A1":
            # F1: A1 is the PUBLISHED POINT form - every observation read at its reported value
            # (ladder_data.as_point_targets), scored by plain MSE with endpoint one-hots in the
            # features. It must NOT share A3's censored likelihood, or "is the interval doing
            # anything?" is answered by A0 alone and kill rule 2 fires on the wrong comparison.
            return torch.mean((out["mu"] - lo_b) ** 2)
        if cfg.mode == "A2":
            return hinge_loss(out["mu"], lo_b, hi_b, c_b)
        base = tobit_nll(out["mu"], out["log_sigma"], lo_b, hi_b, c_b, cfg.sigma_floor)
        if cfg.mode == "A4" and "theta" in out:
            viol = torch.relu(out["theta"] - out["mu_acute"]).mean()
            base = base + cfg.ordering_penalty_weight * viol
        return base

    best, best_state, bad, epochs = math.inf, None, 0, 0
    for epoch in range(cfg.max_epochs):
        model.train()
        perm = torch.randperm(len(Xtr), device=dev)
        for s in range(0, len(perm), cfg.batch_size):
            b = perm[s:s + cfg.batch_size]
            out = model(Xtr[b], ttr[b], atr[b], etr[b])
            loss = loss_of(out, lotr[b], hitr[b], ctr[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        epochs = epoch + 1
        model.eval()
        with torch.no_grad():
            v = float(loss_of(model(Xva, tva, ava, eva), lova, hiva, cva).item())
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
    if cfg.mode not in ("A1", "A4"):
        with torch.no_grad():
            if not model.ordering_holds(model(Xva, tva, ava, eva)):
                raise LadderError("acute >= chronic failed although it is by construction")

    return FittedLadder(model=model, columns=list(cols), centre=centre, scale=scale,
                        mu_x=mu_x, sd_x=sd_x, mode=mode, n_obs=prep.n_obs,
                        censored_fraction=prep.censored_fraction,
                        fit_seconds=time.perf_counter() - t0, epochs_run=epochs,
                        best_val=best, device=str(dev), interval_report=prep.interval_report)


def predict_ladder(fitted: FittedLadder, frame: pd.DataFrame, block) -> np.ndarray:
    """Predict on the log10 target scale for the rows' own endpoint family and duration."""
    f = frame.copy()
    ep = f["endpoint_norm"].astype("string").fillna("")
    is_acute = ep.isin(LD.ACUTE_ENDPOINTS).to_numpy(dtype=np.float32)
    is_ec10 = (ep == "EC10").to_numpy(dtype=np.float32)
    if fitted.mode == "A1":
        ep_cols = [c for c in fitted.columns if c.startswith("endpoint")]
        f = H._add_endpoint_columns(f, ep_cols, chronic=True)
    X = H.design(f, block, fitted.columns).to_numpy(dtype=np.float32)
    X = np.nan_to_num((X - fitted.mu_x) / fitted.sd_x, nan=0.0, posinf=0.0, neginf=0.0)
    t_h = pd.to_numeric(f["duration_h"], errors="coerce").fillna(48.0) \
        .clip(lower=1e-3).to_numpy(dtype=np.float32)
    dev = next(fitted.model.parameters()).device
    with torch.no_grad():
        out = fitted.model(torch.as_tensor(X, dtype=torch.float32, device=dev),
                           torch.as_tensor(t_h, dtype=torch.float32, device=dev),
                           torch.as_tensor(is_acute, dtype=torch.float32, device=dev),
                           torch.as_tensor(is_ec10, dtype=torch.float32, device=dev))
        mu = out["mu"].detach().cpu().numpy()
    return mu * fitted.scale + fitted.centre
