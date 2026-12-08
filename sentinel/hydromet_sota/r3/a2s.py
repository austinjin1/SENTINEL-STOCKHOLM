# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""C1 δ-A2S-T and its free-head ablation (round-3 amendment §5.1; ``round3_config.json`` ``arms.C1``).

The process cores are M6's existing implementations, **imported read-only and never re-transcribed**:

* configuration **A**: ``sentinel.models.hydromet.physics.air2stream_simulate`` (frozen; parameters a1, a2, a3, a5, a6
  within ``A2S_BOUNDS``);
* configuration **B**: ``sentinel.hydromet_sota.physics.air2stream_q_simulate`` (adds a4 within ``Q_BOUNDS``; the
  increments are scaled by θ^(−a4), θ = Q̂ / mean(Q̂)).

What is new (the signature of the route file): one static network maps the 40 schema attributes of every reach to
its bounded thermal-inertia parameters, trained end to end through the integrator across all reaches, so that no
reach is calibrated on its own. The **free head** (ablation i) keeps everything except the physics: the integrator is
replaced by a GRU over the same dynamic inputs.

Batching: the frozen integrators take one day-of-year vector for the whole batch, so a batch is a set of locations
sharing one window of dates (the sampler draws one window end per batch).
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from ...models.hydromet.physics import A2S_BOUNDS, A2S_PARAMS, air2stream_simulate
from ..physics import Q_BOUNDS, Q_PARAMS, air2stream_q_simulate


class StaticEncoder(nn.Module):
    """40 standardised statics → 32-d reach embedding (GELU, LayerNorm); Gaussian attribute noise while training."""

    def __init__(self, n_static: int, hidden=(64, 32), noise_sigma: float = 0.3):
        super().__init__()
        layers, d = [], n_static
        for h in hidden:
            layers += [nn.Linear(d, h), nn.GELU(), nn.LayerNorm(h)]
            d = h
        self.net = nn.Sequential(*layers)
        self.noise_sigma = float(noise_sigma)
        self.out_dim = d

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if self.training and self.noise_sigma > 0:
            z = z + self.noise_sigma * torch.randn_like(z)
        return self.net(z)


class DielHead(nn.Module):
    """Daily amplitude A_t = softplus(w·h + b1·(tmax−tmin)_t + b2·cloud_t + b0) / δ_t and a reach phase φ ∈ [12, 18] h.
    Daily maximum = T̄_w + A_t; a sample at local solar hour h reads T̄_w + A_t·cos(2π(h − φ)/24)."""

    def __init__(self, d: int):
        super().__init__()
        self.w = nn.Linear(d, 1)
        self.b = nn.Linear(2, 1, bias=False)
        self.phase = nn.Linear(d, 1)

    def forward(self, h, drange, cloud, inv_delta=None):
        a = nn.functional.softplus(self.w(h) + self.b(torch.stack([drange, cloud], dim=-1)).squeeze(-1))
        if inv_delta is not None:
            a = a * inv_delta
        phi = 12.0 + 6.0 * torch.sigmoid(self.phase(h)).squeeze(-1)
        return a, phi


def trailing7(x: torch.Tensor) -> torch.Tensor:
    """Strict trailing 7-day mean along time (first 6 days NaN), as the label definition."""
    k = torch.ones(1, 1, 7, dtype=x.dtype, device=x.device) / 7.0
    y = nn.functional.conv1d(x.unsqueeze(1), k).squeeze(1)
    pad = torch.full((x.shape[0], 6), float("nan"), dtype=x.dtype, device=x.device)
    return torch.cat([pad, y], dim=1)


class DeltaA2S(nn.Module):
    """C1. ``config`` "A" (θ ≡ 1) or "B" (flow-scaled)."""

    def __init__(self, n_static: int, config: str = "A", hidden=(64, 32), noise_sigma: float = 0.3):
        super().__init__()
        if config not in ("A", "B"):
            raise ValueError("config must be 'A' or 'B'")
        self.config = config
        self.names = A2S_PARAMS if config == "A" else Q_PARAMS
        self.bounds = A2S_BOUNDS if config == "A" else Q_BOUNDS
        self.enc = StaticEncoder(n_static, hidden, noise_sigma)
        self.param_head = nn.Linear(self.enc.out_dim, len(self.names))
        self.diel = DielHead(self.enc.out_dim)

    def params(self, h: torch.Tensor) -> dict:
        raw = self.param_head(h)
        return {k: self.bounds[k][0] + (self.bounds[k][1] - self.bounds[k][0]) * torch.sigmoid(raw[:, i])
                for i, k in enumerate(self.names)}

    def forward(self, z, ta, drange, cloud, doy, theta=None) -> dict:
        """``z`` (S, n_static); ``ta``, ``drange``, ``cloud`` and ``theta`` (S, T); ``doy`` (T,) numpy, shared by the
        batch. Returns daily mean, amplitude, daily maximum, 7-DADMax, phase and the parameters."""
        h = self.enc(z)
        p = self.params(h)
        if self.config == "A":
            tw = air2stream_simulate(ta, doy, p)
            inv_delta = None
        else:
            if theta is None:
                raise ValueError("configuration B needs theta = Qhat / mean(Qhat)")
            tw = air2stream_q_simulate(ta, theta, doy, p)
            inv_delta = torch.pow(theta.clamp(1e-3, 1e3), -p["a4"][:, None])
        amp, phi = self.diel(h, drange, cloud, inv_delta)
        dmax = tw + amp
        return {"tw": tw, "amp": amp, "dmax": dmax, "d7": trailing7(dmax), "phi": phi, "params": p}


class FreeHead(nn.Module):
    """Ablation (i): the same encoder, inputs, diel head and outputs; a GRU replaces the air2stream integrator."""

    def __init__(self, n_static: int, config: str = "A", hidden=(64, 32), noise_sigma: float = 0.3, gru: int = 32,
                 ta_scale: float = 10.0):
        super().__init__()
        self.config = config
        self.enc = StaticEncoder(n_static, hidden, noise_sigma)
        n_in = 3 + (1 if config == "B" else 0)            # ta, sin(doy), cos(doy) (+ log theta)
        self.h0 = nn.Linear(self.enc.out_dim, gru)
        self.rnn = nn.GRU(n_in, gru, batch_first=True)
        self.out = nn.Linear(gru, 1)
        self.diel = DielHead(self.enc.out_dim)
        self.ta_scale = float(ta_scale)

    def forward(self, z, ta, drange, cloud, doy, theta=None) -> dict:
        h = self.enc(z)
        d = torch.as_tensor(np.asarray(doy, float), dtype=ta.dtype, device=ta.device)
        ang = 2 * math.pi * d / 365.25
        x = [ta / self.ta_scale, torch.sin(ang).expand_as(ta), torch.cos(ang).expand_as(ta)]
        if self.config == "B":
            x.append(torch.log(theta.clamp(1e-3, 1e3)))
        y, _ = self.rnn(torch.stack(x, dim=-1), self.h0(h).unsqueeze(0).contiguous())
        tw = self.out(y).squeeze(-1) * self.ta_scale
        amp, phi = self.diel(h, drange, cloud, None)
        dmax = tw + amp
        return {"tw": tw, "amp": amp, "dmax": dmax, "d7": trailing7(dmax), "phi": phi, "params": {}}


def instantaneous(out: dict, hour: torch.Tensor) -> torch.Tensor:
    """Value at local solar hour ``hour`` (S, T; NaN where no sample) through the diel operator."""
    return out["tw"] + out["amp"] * torch.cos(2 * math.pi * (hour - out["phi"][:, None]) / 24.0)


def build(arm: str, n_static: int, config: str, **kw) -> nn.Module:
    return {"c1": DeltaA2S, "free_head": FreeHead}[arm](n_static, config=config, **kw)
