"""The pre-declared configuration grids of the arch-v2 CPU entries (amendment §5.1, §5.4, §5.5).

New module, no I/O. Each searched entry has exactly its cap of configurations (32 on T1, 16 on T6,
re-derived from ``configs/chemtox/arch_v2.yaml`` and never typed here); fixed entries have one.
**Index 0 of every searched entry is the family's default** — the configuration the fit-timing
probe measures — and the rest are drawn once, deterministically, under the split seed, from the
space declared below. The grid is a function of (entry, track) only: nothing about the data and no
validation number enters it, and a test asserts the count and the determinism.

A configuration is a plain dict of estimator parameters forwarded to ``arch_v2_build.build``.
"""

from __future__ import annotations

import hashlib

import numpy as np

from sentinel.models.chemtox import arch_v2 as A
from sentinel.models.chemtox import arch_v2_arms as ARMS

__all__ = ["GridError", "SPACES", "family_of", "grid", "n_configs"]


class GridError(ValueError):
    """A grid rule was violated."""


#: entry -> estimator family (which space it draws from)
_FAMILY = {
    "r1_monotone_gbm": "lightgbm", "r3_multitask_stack_gbm": "lightgbm",
    # the rx arms take their parameters through the PINNED RxGbmConfig dataclass, which accepts
    # only its own field names (n_estimators, learning_rate, num_leaves, max_depth, subsample,
    # colsample); a LightGBM/CatBoost-named parameter is refused at construction. Found by the
    # upper-end timing sweep: index 0 (the default) constructed, indices 1-31 would not have.
    "rx_lightgbm": "rx_gbm", "rx_lightgbm_dur": "rx_gbm", "lightgbm_noemb": "rx_gbm",
    "rx_catboost": "rx_gbm",
    "r2_aft_gbm": "xgboost_aft", "xgboost_emb": "xgboost", "xgboost_emb_dur": "xgboost",
    "rf_emb": "rf", "rf_emb_dur": "rf",
}

#: The declared spaces: name -> (choices). Index 0 of the grid is the family default (empty dict,
#: i.e. the builder's own defaults), so no drawn configuration repeats it.
SPACES = {
    "lightgbm": {"n_estimators": (200, 400, 800, 1200), "learning_rate": (0.02, 0.05, 0.1),
                 "num_leaves": (15, 31, 63, 127), "min_child_samples": (10, 20, 50),
                 "colsample_bytree": (0.5, 0.8, 1.0), "subsample": (0.7, 1.0),
                 "reg_lambda": (0.0, 1.0, 10.0)},
    # RxGbmConfig's own fields only (see _FAMILY). max_depth -1 = unlimited for LightGBM and
    # depth 6 for CatBoost, as the pinned builder maps it.
    "rx_gbm": {"n_estimators": (300, 600, 1200), "learning_rate": (0.02, 0.05, 0.1),
               "num_leaves": (15, 31, 63, 127), "max_depth": (-1, 6, 10),
               "subsample": (0.7, 1.0), "colsample": (0.5, 0.8, 1.0)},
    "xgboost": {"n_estimators": (250, 500, 1000), "learning_rate": (0.02, 0.05, 0.1),
                "max_depth": (4, 6, 8), "subsample": (0.7, 1.0), "colsample_bytree": (0.5, 0.8, 1.0),
                "min_child_weight": (1, 5, 20)},
    "xgboost_aft": {"num_boost_round": (150, 300, 600), "learning_rate": (0.02, 0.05, 0.1),
                    "max_depth": (4, 6, 8), "aft_loss_distribution_scale": (0.5, 1.0, 2.0),
                    "distribution": ("normal", "logistic")},
    "rf": {"n_estimators": (200, 300, 600), "max_features": (0.3, 0.5, "sqrt"),
           "min_samples_leaf": (1, 3, 10), "max_depth": (None, 20)},
}

# LightGBM's `subsample` only acts with subsample_freq > 0; the family default leaves it off.


def family_of(entry: str) -> str:
    if entry not in _FAMILY:
        raise GridError(f"{entry!r} has no configuration grid (GPU entry, fixed baseline or "
                        f"not-buildable arm)")
    return _FAMILY[entry]


def n_configs(entry: str, track: str) -> int:
    """The entry's configuration count on the track, from the pinned config file."""
    es = ARMS.entries(ARMS.load_config(), track)
    if entry not in es:
        raise GridError(f"{entry!r} is not an entry of track {track}")
    return int(es[entry]["configs"])


def grid(entry: str, track: str) -> list[dict]:
    """Every configuration of the entry on the track, index 0 the family default."""
    fam = family_of(entry)
    n = n_configs(entry, track)
    space = SPACES[fam]
    seed = int.from_bytes(hashlib.sha256(f"{A.SPLIT_SEED}:{track}:{entry}".encode()).digest()[:4],
                          "big")
    rng = np.random.default_rng(seed)
    out: list[dict] = [{}]
    seen = {()}
    keys = sorted(space)
    tries = 0
    while len(out) < n:
        tries += 1
        if tries > 10_000:
            raise GridError(f"{entry}/{track}: the space cannot yield {n} distinct configurations")
        cfg = {k: space[k][int(rng.integers(len(space[k])))] for k in keys}
        if fam == "lightgbm" and cfg.get("subsample", 1.0) < 1.0:
            cfg["subsample_freq"] = 1          # LightGBM's subsample only acts with a frequency
        sig = tuple(sorted((k, str(v)) for k, v in cfg.items()))
        if sig in seen:
            continue
        seen.add(sig)
        out.append(cfg)
    return out
