# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""G1c-Ta's hour-resolved members: option (A) for the G1c-Ta defect (deviations entry 07).

The frozen round-2 ``gso_mt.gbm_ref.InstGBM`` crosses the hour harmonics with three same-day forcings,
``INTERACT = (f_tmax_c_m1, f_tmin_c_m1, f_srad_wm2_m1)``. G1c-Ta's inputs (deviations 03, D24) exclude ``f_srad_wm2_*``
but keep the four solar channels. The frozen class therefore cannot be built on them: under code-pin v6, all six folds
raised ``ValueError`` at the first derived candidate. Only the derived form builds ``InstGBM``.

In ``gso_mt.solar``, the clear-sky channel is ``rso`` and the cloud ratio is ``clip(srad / rso, 0, 1.2)``. Both come
from the same site-cell ``srad_wm2`` forcing as ``f_srad_wm2_m1`` (its lag-0 trailing one-day mean;
``gso_mt.data.load_v2_train`` and ``models.hydromet.features``). So ``f_solar_cloud_ratio * f_solar_clearsky_wm2``:
- equals ``f_srad_wm2_m1`` wherever ``0 <= srad <= 1.2 * rso``, up to float32 rounding;
- is ``1.2 * rso`` where the clip binds.

:class:`InstGBMTa` uses that product as the third interaction column. It adds no information outside G1c-Ta's inputs,
and the block keeps the frozen width (``N_EXTRA``). Everything else is the frozen class.

:func:`installed` swaps it into ``gbm_ref`` for one process, used only for G1c-Ta.
``GBMRef.fit`` builds ``InstGBM`` through its module-global name (``gbm_ref.py`` line 408, its only construction).
"""

from __future__ import annotations

import contextlib

import numpy as np

from ..gso_mt import gbm_ref as G

TA_INTERACT = ("f_tmax_c_m1", "f_tmin_c_m1")
SRAD_FROM = ("f_solar_cloud_ratio", "f_solar_clearsky_wm2")
FROZEN = G.InstGBM
if FROZEN.__module__ != G.__name__ or FROZEN.__qualname__ != "InstGBM":
    raise ImportError("gbm_ref.InstGBM is not the frozen class at import")


class InstGBMTa(FROZEN):
    """The frozen ``InstGBM`` with srad in the hour interaction rebuilt from G1c-Ta's two solar channels."""

    interaction = [*TA_INTERACT, "*".join(SRAD_FROM)]

    def __init__(self, var: str, columns, cfg, seed: int = 0):
        # the frozen __init__ indexes f_srad_wm2_m1, so its attribute set is repeated here, not called
        self.var, self.j, self.columns, self.cfg, self.seed = var, G.INST.index(var), list(columns), cfg, seed
        self.ix = [self.columns.index(c) for c in TA_INTERACT]
        self.ix_srad = [self.columns.index(c) for c in SRAD_FROM]
        self.model, self.it, self.cap, self.share, self.info = None, None, None, 0.0, {}

    def x3(self, base: np.ndarray) -> np.ndarray:
        """(n, 3): tmax, tmin and cloud ratio x clear-sky, the frozen block's three same-day forcings."""
        b = np.asarray(base)
        return np.concatenate([b[:, self.ix], (b[:, self.ix_srad[0]] * b[:, self.ix_srad[1]])[:, None]], axis=1)

    def design(self, fs, si, ti, hour, kind) -> np.ndarray:
        base = fs.design_matrix(si, ti, self.columns)
        return np.concatenate([base, G.hour_block(hour, self.x3(base), kind)], axis=1)

    def fit(self, v2, fs, *, cap, share: float, log=print):
        super().fit(v2, fs, cap=cap, share=share, log=log)
        self.info["interaction"] = list(self.interaction)
        return self

    def mean_over(self, fs, si, ti, hours, chunk: int = 250_000) -> np.ndarray:
        """The frozen ``mean_over`` with :meth:`x3` in place of the frozen column pick."""
        out = np.empty(len(si))
        for c in range(0, len(si), chunk):
            base = fs.design_matrix(si[c:c + chunk], ti[c:c + chunk], self.columns)
            n, K = base.shape
            X = np.concatenate([base, np.zeros((n, G.N_EXTRA), dtype="float32")], axis=1)
            x3 = self.x3(base)
            acc = np.zeros(n)
            for h in hours:
                X[:, K:] = G.hour_block(np.full(n, float(h)), x3, np.zeros(n))
                acc += self.model.predict(X)
            out[c:c + n] = acc / len(hours)
        return out


@contextlib.contextmanager
def installed():
    """``gbm_ref.InstGBM`` is :class:`InstGBMTa` inside the block and the frozen class again after it, even on error."""
    if G.InstGBM is not FROZEN:
        raise RuntimeError("gbm_ref.InstGBM is not the frozen class: refusing to install over another patch")
    G.InstGBM = InstGBMTa
    try:
        yield InstGBMTa
    finally:
        G.InstGBM = FROZEN
