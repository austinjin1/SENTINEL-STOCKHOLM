# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""C1-B's stable integration (lead ruling, row ``d701cd1a5fce``, 2026-12-08; deviations entry 08).

**The rule.** It is the same as Pc-Q's in ``r3.a2sq_stable`` (code-pin v8). With k = a3·θ^−a4:
- where k <= 2, the frozen explicit Air2StreamQ step;
- where k > 2, the exact one-day solution E + (Tw − E)·exp(−k).
C1-B and C2 adopt it before any England number.

**The torch form here is graph-safe.** It has no host synchronisation and no data-dependent branch:
- both steps are computed on every day, and ``torch.where`` picks one, so on a day with k <= 2 the output is exactly
  the frozen expression's value;
- on CPU it is bit-identical to v8's branching torch form.

**How C1-B uses it:**
- :func:`installed` replaces ``r3.a2s.air2stream_q_simulate``, the name ``DeltaA2S`` calls, with the stable step:
  - eager with ``fast=False``;
  - with ``fast=True``, CUDA-graphed (``torch.cuda.make_graphed_callables``), as ``r3.fast`` graphs the frozen step,
    for training with gradients on CUDA. Without gradients, on CPU, or with ``tw0``, it runs eager.
- ``sentinel.hydromet_sota.physics`` (Pc-Q's module global) is not touched.
- ``FreeHead`` (free head B) calls no integrator, since a GRU replaces it, so nothing here applies to it.
"""

from __future__ import annotations

import contextlib
import math

import numpy as np
import torch

from .. import physics as PHQ
from . import a2s as M

K_LIMIT = 2.0
FROZEN = PHQ.air2stream_q_simulate
if M.air2stream_q_simulate is not FROZEN:
    raise ImportError("r3.a2s.air2stream_q_simulate is not the frozen physics function at import")

_GRAPHED: dict = {}


def simulate(ta, theta, doy, params, tw0=None):
    """Torch only: the frozen ``air2stream_q_simulate``'s torch path, with the exact step where k > K_LIMIT."""
    if not isinstance(ta, torch.Tensor):
        raise TypeError("a2s_stable_c1.simulate is the torch form; Pc-Q's numpy form is r3.a2sq_stable")
    S, T = ta.shape
    a1, a2, a3, a5, a6, a4 = (params[k] for k in PHQ.Q_PARAMS)
    doy_t = doy if isinstance(doy, torch.Tensor) else \
        torch.as_tensor(np.asarray(doy, float), dtype=ta.dtype, device=ta.device)
    season = torch.cos(2 * math.pi * (doy_t[None, :] / 365.25 - a6[:, None]))
    scale = torch.pow(theta.clamp(1e-3, 1e3), -a4[:, None])
    k = a3[:, None] * scale
    use = k > K_LIMIT
    a3_safe = torch.where(use, a3[:, None].expand(S, T), torch.ones_like(k))
    eq_all = (a1[:, None] + a2[:, None] * ta + a5[:, None] * season) / a3_safe
    decay = torch.exp(-torch.where(use, k, torch.zeros_like(k)))
    prev = ta[:, :30].mean(dim=1).clamp(min=0.0) if tw0 is None else tw0
    out = []
    for t in range(T):
        nxt = prev + (a1 + a2 * ta[:, t] - a3 * prev + a5 * season[:, t]) * scale[:, t]
        nxt = torch.where(use[:, t], eq_all[:, t] + (prev - eq_all[:, t]) * decay[:, t], nxt)
        prev = torch.relu(nxt)
        out.append(prev)
    return torch.stack(out, dim=1)


def k_stats(params: dict, theta: torch.Tensor) -> dict:
    """k = a3·θ^−a4 on every (site, day) cell, computed as the integrator computes it: its maximum and the cells
    above K_LIMIT."""
    k = params["a3"][:, None] * torch.pow(theta.clamp(1e-3, 1e3), -params["a4"][:, None])
    return {"k_max": float(k.max()), "cells": int(k.numel()), "cells_k_over_limit": int((k > K_LIMIT).sum())}


def _doy_tensor(doy, ta: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(np.asarray(doy, float), dtype=ta.dtype, device=ta.device)


def _graphed(ta, theta, params):
    key = (tuple(ta.shape), str(ta.device))
    if key in _GRAPHED:
        return _GRAPHED[key]
    keys = PHQ.Q_PARAMS

    def core(ta_, th_, doy_, *ps):
        return simulate(ta_, th_, doy_, dict(zip(keys, ps)))

    sample = (ta.detach().clone(), theta.detach().clone(),
              torch.full((ta.shape[1],), 100.0, dtype=ta.dtype, device=ta.device))
    sample = sample + tuple(params[k].detach().clone().requires_grad_(True) for k in keys)
    _GRAPHED[key] = (torch.cuda.make_graphed_callables(core, sample), keys)
    return _GRAPHED[key]


def _fast(ta, theta, doy, params, tw0=None):
    if tw0 is not None or not ta.is_cuda or not torch.is_grad_enabled():
        return simulate(ta, theta, doy, params, tw0)
    g, keys = _graphed(ta, theta, params)
    return g(ta, theta, _doy_tensor(doy, ta), *(params[k] for k in keys))


@contextlib.contextmanager
def installed(fast: bool = False):
    """``r3.a2s.air2stream_q_simulate`` is the stable step inside the block (graphed for training if ``fast``), and
    the frozen function again after it, even on error."""
    if M.air2stream_q_simulate is not FROZEN:
        raise RuntimeError("r3.a2s.air2stream_q_simulate is not the frozen function: refusing to install over another")
    M.air2stream_q_simulate = _fast if fast else simulate
    try:
        yield
    finally:
        M.air2stream_q_simulate = FROZEN
