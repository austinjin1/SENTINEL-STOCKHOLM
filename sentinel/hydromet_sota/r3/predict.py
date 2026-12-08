# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Windowed prediction of the round-3 neural arms (independent review of code-pin v2, F5; lead ruling 2026-12-07).

Both neural arms (C1-B and the free head B) are predicted the way they are trained: 730-day windows whose first 365
days are spin-up (``r3.train.WINDOW`` / ``LOSS_DAYS``). Each day from day 365 of the frame on is predicted exactly once,
by the window in whose last 365 days it falls (stride 365; one extra window ends on the frame's last day). The first
365 days of the frame have no prediction (NaN), as for R-TDc's 365-day sequences. One protocol for C1 and its
ablation, so the contrast is not decided by how either is run.
"""

from __future__ import annotations

import numpy as np

from . import train as TRN

KEYS = ("tw", "dmax", "d7", "amp")


def window_plan(T: int, window: int = TRN.WINDOW, keep: int = TRN.LOSS_DAYS) -> list:
    """[(start, end_exclusive, keep_from)]: every day in [window - keep, T) is in exactly one [keep_from, end)."""
    if T < window:
        raise ValueError(f"frame of {T} days is shorter than one {window}-day window")
    plan, end, covered = [], window, window - keep
    while end <= T:
        plan.append((end - window, end, covered))
        covered, end = end, end + keep
    if covered < T:
        plan.append((T - window, T, covered))
    return plan


def predict_windowed(model, pool, idx, sc, dev, theta=None, chunk: int = 256) -> dict:
    """(n, T) arrays of ``KEYS`` for pool locations ``idx`` (NaN before day ``window - keep``); eval mode, no grad."""
    import torch

    model.eval()
    idx = np.asarray(idx, int)
    T = len(pool.dates)
    out = {k: np.full((len(idx), T), np.nan, dtype="float32") for k in KEYS}
    plan = window_plan(T)
    with torch.no_grad():
        for c in range(0, len(idx), chunk):
            sites = idx[c:c + chunk]
            z = TRN.z_tensor(pool, sites, sc, dev)
            for s0, s1, k0 in plan:
                t = lambda a: torch.tensor(np.ascontiguousarray(a[sites, s0:s1]), dtype=torch.float32,  # noqa: E731
                                           device=dev)
                th = t(theta) if theta is not None else None
                o = model(z, t(pool.ta), t(pool.drange), t(pool.cloud), pool.doy[s0:s1], th)
                for k in KEYS:
                    out[k][c:c + len(sites), k0:s1] = o[k][:, k0 - s0:].float().cpu().numpy()
    return out
