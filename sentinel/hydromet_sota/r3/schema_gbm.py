# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Common-schema GBM inputs and the per-fold clean-stop Q-hat of M6 round 3 (amendment §5.1 ``core_B``, §6).

* :func:`schema_featureset` — the frozen causal features (``sentinel.models.hydromet.features.forcing_features``) of
  the 11 site-cell forcing channels, the 40 schema statics, the frozen calendar harmonics and the 4 solar channels:
  the T-E schema substitute of G1 (``configs/hydromet_sota/v2/schema_variant.yaml``, ``substitutes.g1``).
* :class:`FoldData` — the ``HydroMetData`` surface the frozen ``QStack`` reads, with the round-3 HUC4 basin groups.
* :func:`fold_qhat` — the frozen ``QStack.fit_oof(stop_on="fit_holdout")`` refitted inside LORO fold k on the fold's
  fit locations, in the round-2 discharge-input configuration (the frozen ``configs/hydromet/baselines_ws_gbmbag.yaml``
  LightGBM settings, 6 threads, <= 1000 rows per site, seed 0). It returns log Q-hat: out of fold at the fit locations,
  from the full model everywhere else (region k and the early-stopping groups included). No row of region k or of
  the early-stopping groups is fitted or stopped on.
"""

from __future__ import annotations

import dataclasses
import types

import numpy as np

from ...core import paths
from ...models.hydromet.baselines import LGBMConfig
from ...models.hydromet.data import FORCING_VARS, doy_harmonics
from ...models.hydromet.features import FeatureSet, forcing_features
from .. import gbm as G
from .. import physics as PHQ
from ..gso_mt import data as VD
from ..gso_mt.gbm_ref import v2_inputs
from . import loro as L

QSTACK_CONFIG = paths.REPO_ROOT / "configs" / "hydromet" / "baselines_ws_gbmbag.yaml"


def schema_featureset(forc, static, solar, dates) -> FeatureSet:
    """``static``: elev_m + the 40 schema statics (elev_m feeds the frozen DO-saturation feature only)."""
    F = len(FORCING_VARS)
    dyn, names = forcing_features(np.asarray(forc)[:, :, :F], static["elev_m"].to_numpy(), 0)
    st = static[[c for c in static.columns if c != "elev_m"]].reset_index(drop=True)
    return v2_inputs(FeatureSet(dyn, names, st, doy_harmonics(dates), 0), np.asarray(solar, "float32"), None)


class FoldData:
    """What ``QStack.fit_oof`` reads of a ``HydroMetData``: sites, basin groups, the train block and the (S, T) shape."""

    blocks = ("train",)

    def __init__(self, sites, basin_group, dates):
        self.sites = list(sites)
        self.basin_group = np.asarray(basin_group)
        self.dates = dates
        self.y = np.broadcast_to(np.float32(np.nan), (len(self.sites), len(dates), 1))

    def block_mask(self, block: str) -> np.ndarray:
        if block != "train":
            raise PermissionError(f"block {block!r}: the round-3 pool holds the train block only")
        return np.ones(len(self.dates), bool)


def qstack_config() -> LGBMConfig:
    import yaml

    base = yaml.safe_load(QSTACK_CONFIG.read_text())
    # 4 threads (lead CPU rule, 2026-12-08; the round-2 discharge-input jobs used 6; the fit is otherwise unchanged)
    return dataclasses.replace(LGBMConfig(**{**base["lgbm"], "n_jobs": 4}), max_rows_per_site=1000)


def fold_qhat(r, fs: FeatureSet, fold: str, *, seed: int = 0, log=print):
    """``r``: :class:`sentinel.hydromet_sota.r3.rtd.R3V2`. Returns (log Q-hat (S, T) float32, QStack info)."""
    fit_idx, es_idx, _ = L.fold_sets(r, fold)
    aux_q = r.v2.daily[:, :, VD.DAILY.index("logq")]
    qs = G.QStack(fs.columns(), qstack_config(), seed=seed)
    qhat = qs.fit_oof(FoldData(r.sites, r.basin_group, r.v2.data.dates), fs, aux_q, fit_idx, es_idx, log=log,
                      stop_on="fit_holdout")
    if qs.info.get("qhat_provenance") != "qhat_clean_stop":
        raise RuntimeError(f"Q-hat provenance {qs.info.get('qhat_provenance')}: a clean stop is required")
    return qhat, {**qs.info, "fold": fold, "n_fit_locations": int(len(fit_idx)), "n_es_sites": int(len(es_idx))}


def theta_from_qhat(qhat_log) -> np.ndarray:
    """θ exactly as the frozen ``Air2StreamQ.set_qhat`` (Pc-Q) builds it from the same Q-hat (review F6, parity):
    Q = max(exp(log Q-hat) - 0.01, 1e-3), θ = Q / mean(Q) per location, non-finite θ -> 1 (NaN-safe). The frozen
    method itself is called."""
    holder = types.SimpleNamespace()
    PHQ.Air2StreamQ.set_qhat(holder, qhat_log)
    return np.asarray(holder._theta, dtype="float32")
