# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Round-3 reference arms in the common schema (amendment §6), run through the FROZEN round-2 code.

The frozen baselines (``sentinel.models.hydromet.baselines``, ``sentinel.hydromet_sota.physics``) read a
``HydroMetData`` and a ``FeatureSet``. :class:`PoolData` and :class:`PoolFS` expose the same surface over the round-3
US pool (:class:`sentinel.hydromet_sota.r3.pool.R3Pool`: train-role rows, train block only), so the frozen calibration,
donor weighting, 7-DADMax offset and DO ratio run unchanged. The only round-3 change is the one the amendment names:
**donors over the schema statics** (the 40 RiverATLAS attributes, with the same log1p transform C1's encoder uses).

* **Pc:** :class:`PcSchema` — ``Air2StreamRegional`` (k = 10 donors, 300 Adam iterations, donor NSE >= 0.5, >= 365
  observed days) with :class:`WeightedDOSatRatio` over its Tw for DO.
* **Pc-Q:** :class:`PcQSchema` — ``Air2StreamQ`` with the fold's clean-stop Q-hat (built separately).
"""

from __future__ import annotations

import numpy as np

from ...models.hydromet.baselines import Air2StreamRegional
from ..physics import Air2StreamQ, WeightedDOSatRatio
from . import train as TRN

VARS = ("temp_c_mean", "temp_c_max", "temp_c_7dadm", "do_mgl_mean", "do_mgl_min")


class PoolData:
    """The ``HydroMetData`` surface the frozen baselines use, over an :class:`R3Pool`. Only the train block exists."""

    blocks = ("train",)

    def __init__(self, pool):
        self.pool = pool
        self.sites = list(pool.sites)
        self.roles = np.array(["train"] * len(self.sites))
        self.basin_group = np.asarray(pool.basin_group)
        self.dates = pool.dates
        self.static = pool.static
        self.y = np.stack([pool.y[v] for v in VARS], axis=-1).astype("float32")

    def vi(self, v: str) -> int:
        return VARS.index(v)

    def block_mask(self, block: str) -> np.ndarray:
        if block != "train":
            raise PermissionError(f"block {block!r}: the round-3 pool holds the train block only")
        return np.ones(len(self.dates), bool)

    def target_mask(self, v: str, block: str, site_idx=None, *, approved_only: bool = False) -> np.ndarray:
        if approved_only:      # the round-3 pool carries no provisional flags (0 provisional cells measured): refuse
            raise NotImplementedError("PoolData has no provisional flags; approved_only cannot be honoured")
        m = np.isfinite(self.y[:, :, self.vi(v)]) & self.block_mask(block)[None, :]
        if site_idx is not None:
            keep = np.zeros(len(self.sites), bool)
            keep[np.asarray(site_idx, int)] = True
            m &= keep[:, None]
        return m


class PoolFS:
    """The ``FeatureSet`` surface ``_air_temp`` reads: same-day daily-mean air temperature (the schema's tmean_c)."""

    def __init__(self, pool):
        self.dyn = np.asarray(pool.ta, "float32")[:, :, None]
        self.dyn_names = ["f_tmean_c_m1"]


def schema_attr_cols(pool) -> list:
    return [c for c in pool.static.columns if c != "elev_m"]


class _SchemaDonors:
    """Donor distance over the 40 schema statics (log1p on the heavy-tailed ones, as for C1's encoder)."""

    attr_cols: list = []

    def _attr_matrix(self, data, idx) -> np.ndarray:
        return TRN.static_matrix(data.static.iloc[np.asarray(idx, int)], self.attr_cols)


class PcSchema(_SchemaDonors, Air2StreamRegional):
    name = "pc_schema"

    def __init__(self, attr_cols, **kw):
        super().__init__(**kw)
        self.attr_cols = list(attr_cols)


class PcQSchema(_SchemaDonors, Air2StreamQ):
    name = "pcq_schema"

    def __init__(self, attr_cols, qhat_log, **kw):
        super().__init__(qhat_log, **kw)
        self.attr_cols = list(attr_cols)


def do_head(temp_model, label: str) -> WeightedDOSatRatio:
    return WeightedDOSatRatio(temp_model, label)
