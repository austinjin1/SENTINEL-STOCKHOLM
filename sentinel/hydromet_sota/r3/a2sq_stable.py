# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Pc-Q's numerically stable integration of the frozen Air2StreamQ equations (lead ruling 2026-12-08; deviations
entry 08).

**The frozen integrator.** ``sentinel.hydromet_sota.physics.air2stream_q_simulate`` integrates

    dTw/dt = (a1 + a2·Ta + a5·cos(2π(doy/365.25 − a6)) − a3·Tw) / θ^a4

with one explicit Euler step per day, clipped at 0:

    Tw[t] = max(Tw[t−1] + (a1 + a2·Ta[t] − a3·Tw[t−1] + a5·s[t]) · θ[t]^−a4, 0).

Write k[t] = a3·θ[t]^−a4, and E[t] = (a1 + a2·Ta[t] + a5·s[t]) / a3, the equilibrium the day's forcing drives towards.
The step is then Tw[t] = E[t] + (Tw[t−1] − E[t])·(1 − k[t]). It is stable only while |1 − k[t]| ≤ 1, that is k ≤ 2
(explicit Euler's stability limit for a linear relaxation).

At low-flow sites θ falls to about 0.02. With a4 = 2, θ^−a4 then reaches about 2,500, k ≫ 2, and the recursion runs
away (reviewer, 2026-12-08).

**The stable scheme.** :func:`air2stream_q_simulate_stable` keeps everything but the step rule:
- On a step with k ≤ ``K_LIMIT`` = 2 it takes the frozen explicit step, as the same expression. Wherever every step so
  far is stable, the outputs therefore equal the frozen ones.
- On a step with k > 2 it takes the exact solution of the same linear equation over the day, with the day's forcing
  held as the frozen step holds it: Tw[t] = max(E[t] + (Tw[t−1] − E[t])·exp(−k[t]), 0). This is stable for any k.
- Unchanged: the equations, the parameters, θ (clipped to [1e-3, 1e3] as frozen), the forcing (forward-filled as
  frozen), the start value and the clip at 0. numpy and torch (autograd for the calibration).

:func:`installed` swaps it into ``sentinel.hydromet_sota.physics`` for one process. ``Air2StreamQ.calibrate`` and
``Air2StreamQ.predict_full`` call the integrator through that module-global name, so calibration and prediction use
the same scheme. C1-B and free head B import the frozen function by name (``r3.a2s``, ``r3.fast``), and nothing here
touches them.

With :data:`DIAG_ON`, every numpy call also runs the frozen integrator on the identical inputs and appends one
record to :data:`DIAG`:
- (a) the largest |stable − frozen| over the cells whose steps so far are all stable;
- (b) the stable output's range, and its cells outside :data:`PHYS_RANGE`;
- (c) the same for the frozen output.
"""

from __future__ import annotations

import contextlib
import math

import numpy as np

from .. import physics as PHQ

K_LIMIT = 2.0                  # explicit Euler is stable for the linear relaxation while k = a3·θ^−a4 <= 2
PHYS_RANGE = (0.0, 45.0)       # °C: the reviewer's "physically impossible" line (> 45 °C), and the frozen clip at 0
FROZEN = PHQ.air2stream_q_simulate
if FROZEN.__module__ != PHQ.__name__ or FROZEN.__name__ != "air2stream_q_simulate":
    raise ImportError("sentinel.hydromet_sota.physics.air2stream_q_simulate is not the frozen function at import")

DIAG_ON = False
DIAG: list = []


def _range_stats(x: np.ndarray, lo: float, hi: float) -> dict:
    fin = np.isfinite(x)
    out = (~fin) | (x < lo) | (x > hi)
    return {"max": float(np.max(x[fin])) if fin.any() else None, "min": float(np.min(x[fin])) if fin.any() else None,
            "n_nonfinite": int((~fin).sum()), "n_out_of_range": int(out.sum()),
            "n_rows_out_of_range": int(out.any(axis=1).sum())}


def air2stream_q_simulate_stable(ta, theta, doy, params, tw0=None):
    """The frozen ``air2stream_q_simulate`` (same signature, numpy or torch) with the exact step where k > K_LIMIT."""
    try:
        import torch

        is_t = isinstance(ta, torch.Tensor)
    except ImportError:   # pragma: no cover
        is_t = False
    S, T = ta.shape
    a1, a2, a3, a5, a6, a4 = (params[k] for k in PHQ.Q_PARAMS)
    if not is_t:
        ta0 = ta
        ta = PHQ._ffill(ta)
        season = np.cos(2 * np.pi * (np.asarray(doy, float)[None, :] / 365.25 - np.asarray(a6)[:, None]))
        scale = np.power(np.clip(theta, 1e-3, 1e3), -np.asarray(a4)[:, None])
        a1n, a2n, a3n, a5n = (np.asarray(v, float) for v in (a1, a2, a3, a5))
        k = a3n[:, None] * scale
        use = k > K_LIMIT
        any_use = use.any(axis=0)
        tw = np.empty((S, T))
        prev = np.maximum(ta[:, :30].mean(axis=1), 0.0) if tw0 is None else np.asarray(tw0, float)
        for t in range(T):
            nxt = prev + (a1 + a2 * ta[:, t] - a3 * prev + a5 * season[:, t]) * scale[:, t]
            if any_use[t]:
                u = use[:, t]
                eq = (a1n[u] + a2n[u] * ta[u, t] + a5n[u] * season[u, t]) / a3n[u]
                nxt = np.where(u, 0.0, nxt)
                nxt[u] = eq + (prev[u] - eq) * np.exp(-k[u, t])
            prev = np.maximum(nxt, 0.0)
            tw[:, t] = prev
        if DIAG_ON:
            with np.errstate(over="ignore", invalid="ignore"):          # the frozen recursion may run away
                ref = FROZEN(ta0, theta, doy, params, tw0)
            stable_prefix = ~np.logical_or.accumulate(use, axis=1)
            diff = np.abs(np.where(stable_prefix, tw - ref, 0.0))
            DIAG.append({"rows": int(S), "days": int(T), "k_limit": K_LIMIT,
                         "steps_k_over_limit": int(use.sum()), "rows_k_over_limit": int(use.any(axis=1).sum()),
                         "cells_stable_prefix": int(stable_prefix.sum()),
                         "a_max_abs_diff_stable_prefix": float(np.nanmax(diff)) if diff.size else 0.0,
                         "b_stable": _range_stats(tw, *PHYS_RANGE), "c_frozen": _range_stats(ref, *PHYS_RANGE)})
        return tw
    doy_t = torch.as_tensor(np.asarray(doy, float), dtype=ta.dtype, device=ta.device)
    season = torch.cos(2 * math.pi * (doy_t[None, :] / 365.25 - a6[:, None]))
    scale = torch.pow(theta.clamp(1e-3, 1e3), -a4[:, None])
    k = a3[:, None] * scale
    use = (k > K_LIMIT).detach()
    any_use = use.any(dim=0).cpu().numpy()
    if any_use.any():
        a3_safe = torch.where(use, a3[:, None].expand(S, T), torch.ones_like(k))
        eq_all = (a1[:, None] + a2[:, None] * ta + a5[:, None] * season) / a3_safe
        decay = torch.exp(-torch.where(use, k, torch.zeros_like(k)))
    prev = ta[:, :30].mean(dim=1).clamp(min=0.0) if tw0 is None else tw0
    out = []
    for t in range(T):
        nxt = prev + (a1 + a2 * ta[:, t] - a3 * prev + a5 * season[:, t]) * scale[:, t]
        if any_use[t]:
            nxt = torch.where(use[:, t], eq_all[:, t] + (prev - eq_all[:, t]) * decay[:, t], nxt)
        prev = torch.relu(nxt)
        out.append(prev)
    return torch.stack(out, dim=1)


@contextlib.contextmanager
def installed(diag: bool = False):
    """``physics.air2stream_q_simulate`` is the stable scheme inside the block, and the frozen one after it, even on
    error. ``diag``: record the per-call checks in :data:`DIAG`."""
    global DIAG_ON
    if PHQ.air2stream_q_simulate is not FROZEN:
        raise RuntimeError("physics.air2stream_q_simulate is not the frozen function: refusing to install over another")
    PHQ.air2stream_q_simulate = air2stream_q_simulate_stable
    DIAG_ON = bool(diag)
    try:
        yield air2stream_q_simulate_stable
    finally:
        PHQ.air2stream_q_simulate = FROZEN
        DIAG_ON = False


def summarise(records: list) -> dict:
    """Totals over a list of :data:`DIAG` records (one fold)."""
    if not records:
        return {"calls": 0}
    tot = lambda key, sub=None: int(sum((r[key] if sub is None else r[key][sub]) for r in records))  # noqa: E731
    mx = lambda key: max((r[key]["max"] for r in records if r[key]["max"] is not None), default=None)  # noqa: E731
    return {"calls": len(records), "k_limit": K_LIMIT, "phys_range": list(PHYS_RANGE),
            "steps_k_over_limit": tot("steps_k_over_limit"), "rows_k_over_limit": tot("rows_k_over_limit"),
            "cells_stable_prefix": tot("cells_stable_prefix"),
            "a_max_abs_diff_stable_prefix": max(r["a_max_abs_diff_stable_prefix"] for r in records),
            "b_stable_max": mx("b_stable"), "b_stable_out_of_range": tot("b_stable", "n_out_of_range"),
            "b_stable_nonfinite": tot("b_stable", "n_nonfinite"),
            "c_frozen_max": mx("c_frozen"), "c_frozen_out_of_range": tot("c_frozen", "n_out_of_range"),
            "c_frozen_nonfinite": tot("c_frozen", "n_nonfinite"), "per_call": records}
