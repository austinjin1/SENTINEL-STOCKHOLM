# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The amplitude and output guard of lead ruling E-1a (row ``7cbcf71e0d7d``, 2026-12-08; rulings E-1 ``94e23d91c498``
and C-2), for every England number.

**F1, the factor cap.** C1-B's diel amplitude is ``softplus(·) × θ^−a4`` (``r3/a2s.py``, ``DielHead``). Under
:func:`installed`, the factor is ``min(θ^−a4, F1_CAP)``.
- ``F1_CAP`` = 5.047735691070557 (exact float32): the largest factor on any US development cell, fit, early-stopping
  or scored, six folds (row ``f77c3e99b658``).
- It sits on the one ``DielHead`` path that C1-B and C2 share. ``FreeHead`` passes no factor, so it is untouched.
- It is bit-identical wherever the factor is <= the cap.

**F3′ and F4′, the output bounds.** :func:`bound_outputs` applies them identically to every arm's output, at the final
output stage: ``tw ≤ T``, ``dmax ≤ D`` and ``d7 ≤ D``.
- D and T are float32 maxima of every arm's registered US development predictions and the observed US maxima.
- They are computed after the GBM selections (``scripts/eval/hydromet_r3_e1a_bounds.py``), registered with the
  record's sha256, and read back by :func:`load_bounds`, which checks that sha256.
- They are bit-identical wherever an output is <= its bound. NaN stays NaN. :func:`bound_outputs` also returns, per
  key, the number of cells where the bound binds, for the England label (ruling E-1a, item 5).

**C-2.** The pinned C1-B runner trains inside ``r3.fast.fast_integrators``. That context puts the graphed frozen step
into ``r3.a2s``, and on CPU it falls back to ``physics.air2stream_q_simulate``, the frozen step. So a wrapper that only
installed the stable step would train on the frozen one and predict with the stable one, with no error.
:func:`installed` closes that gap. Inside it:
- ``r3.a2s.air2stream_q_simulate`` is the stable step (``r3.a2s_stable_c1``);
- ``r3.fast.fast_integrators`` is replaced by :func:`_stable_fast_integrators`, which installs the graphed stable step
  (``a2s_stable_c1._fast``; eager stable on CPU or without gradients).
On exit, everything is restored, even on error.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import a2s as M
from . import a2s_stable_c1 as S
from . import fast as FAST

F1_CAP = np.float32(5.047735691070557)
BOUND_KEYS = {"tw": "T", "dmax": "D", "d7": "D"}
BOUNDS_EXPERIMENT = "hydromet_round3/e1a_bounds"
_FROZEN_DIEL_FORWARD = M.DielHead.forward
_FROZEN_FAST_INTEGRATORS = FAST.fast_integrators


def _diel_forward_capped(self, h, drange, cloud, inv_delta=None):
    """The frozen ``DielHead.forward`` with the factor capped at F1_CAP; ``None`` (FreeHead, configuration A) passes."""
    if inv_delta is not None:
        inv_delta = torch.minimum(inv_delta, torch.tensor(F1_CAP, dtype=inv_delta.dtype, device=inv_delta.device))
    return _FROZEN_DIEL_FORWARD(self, h, drange, cloud, inv_delta)


@contextlib.contextmanager
def _stable_fast_integrators(enabled: bool = True):
    """``r3.fast.fast_integrators`` while the guard is installed: the graphed STABLE step (C-2)."""
    if not enabled:
        yield
        return
    old = (M.air2stream_simulate, M.air2stream_q_simulate)
    M.air2stream_simulate, M.air2stream_q_simulate = FAST._fast_a2s, S._fast
    try:
        yield
    finally:
        M.air2stream_simulate, M.air2stream_q_simulate = old


@contextlib.contextmanager
def installed():
    """The stable step, the F1 cap and the C-2 fix, for one process. Everything is restored on exit, even on error.
    It refuses to install over another patch."""
    if M.DielHead.forward is not _FROZEN_DIEL_FORWARD or FAST.fast_integrators is not _FROZEN_FAST_INTEGRATORS:
        raise RuntimeError("DielHead.forward or fast.fast_integrators is not the frozen one: refusing to install")
    with S.installed(fast=False):
        M.DielHead.forward = _diel_forward_capped
        FAST.fast_integrators = _stable_fast_integrators
        try:
            yield
        finally:
            M.DielHead.forward = _FROZEN_DIEL_FORWARD
            FAST.fast_integrators = _FROZEN_FAST_INTEGRATORS


def bound_outputs(pred: dict, D, T) -> tuple[dict, dict]:
    """F3′ and F4′ on one arm's output dict (numpy arrays): ``tw ≤ T``, ``dmax ≤ D`` and ``d7 ≤ D``. Other keys pass
    unchanged, and NaN stays NaN. Returns the bounded copy and, per bounded key, the cells where the bound binds."""
    lim = {"D": np.float32(D), "T": np.float32(T)}
    out, binds = dict(pred), {}
    for k, which in BOUND_KEYS.items():
        if k in pred:
            x = np.asarray(pred[k])
            b = lim[which].astype(x.dtype) if x.dtype.kind == "f" else lim[which]
            binds[k] = int(np.count_nonzero(np.isfinite(x) & (x > b)))
            out[k] = np.minimum(x, b)
    return out, binds


def load_bounds(rows: list) -> tuple[np.float32, np.float32, str]:
    """(D, T, row id) from the one current ``hydromet_round3/e1a_bounds`` row, whose record must have the sha256 the
    row records."""
    superseded = {r.get("supersedes") for r in rows if r.get("supersedes")}
    cur = [r for r in rows if r.get("experiment") == BOUNDS_EXPERIMENT and r["id"] not in superseded]
    if len(cur) != 1:
        raise RuntimeError(f"{len(cur)} current E-1a bounds rows (exactly 1 required)")
    rec = Path(cur[0]["artifacts"][0])
    if hashlib.sha256(rec.read_bytes()).hexdigest() != (cur[0].get("extra") or {}).get("record_sha256"):
        raise RuntimeError("the E-1a bounds record differs from its recorded sha256")
    body = json.loads(rec.read_text())
    return np.float32(body["D"]), np.float32(body["T"]), cur[0]["id"]


def range_check(capped: dict, ordinary: dict, D, T) -> dict:
    """Ruling E-1a's θ = 1e-3 range test on bounded outputs ``capped``, against an ordinary-θ run ``ordinary`` of the
    same sites in the same order. For tw and d7, a pass requires all of:
    - no ±inf;
    - a NaN mask identical to the ordinary run's: the windowed prediction's leading days and d7's first days, nothing
      more. A NaN-producing guarded path therefore fails, even though ``np.minimum`` would pass NaN through;
    - every finite value within its bound (tw <= T, d7 <= D).
    After ``bound_outputs`` the last is true by construction; the first two are not (reviewer, 2026-12-08)."""
    res, ok = {}, True
    for k, lim in (("tw", T), ("d7", D)):
        x, o = np.asarray(capped[k]), np.asarray(ordinary[k])
        fin = np.isfinite(x)
        b = np.float32(lim).astype(x.dtype) if x.dtype.kind == "f" else np.float32(lim)
        r = {"inf_cells": int(np.isinf(x).sum()), "nan_cells": int(np.isnan(x).sum()),
             "nan_mask_equals_ordinary": bool(x.shape == o.shape and np.array_equal(np.isnan(x), np.isnan(o))),
             "within_bound": bool((x[fin] <= b).all()) if fin.any() else True,
             "max": float(x[fin].max()) if fin.any() else None}
        r["pass"] = r["inf_cells"] == 0 and r["nan_mask_equals_ordinary"] and r["within_bound"]
        ok &= r["pass"]
        res[k] = r
    res["pass"] = bool(ok)
    return res
