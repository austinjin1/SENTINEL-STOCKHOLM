# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Round-3 cross-validation folds (`docs/preregistration/sonde_round3_amendment.md` §6).

- **Split:** a 3-fold basin-group split of the train+val-role sites that have an hourly table, seed 20261207. It uses
  the stamped `data_v2.basin_folds`: whole basin groups, round-robin after a seeded shuffle; the same recipe as the
  round-v2 folds.
- **Early stopping:** per fold, 15 % of the in-fold basin groups (seed 20261207 + fold) are early-stopping sites,
  never fit sites. Out-of-fold sites are the scoring sites.
- **Numbering:** folds are numbered 1–3. Fold 1 runs first (stop rule S-1, §7).
- **Purity:** the split depends only on site ids, roles, basin groups and the hourly-table flag. No value is read.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from sentinel.data.reserved import assert_no_reserved
from sentinel.models.sonde_v2.data_v2 import basin_folds

SEED = 20261207
K = 3
ES_FRACTION = 0.15
ROLES = ("train", "val")


def make_folds(data, has_hourly: np.ndarray) -> dict:
    sites = np.asarray(data.sites)
    pool = data.site_idx(list(ROLES))
    pool = pool[np.asarray(has_hourly)[pool]]
    assert_no_reserved(list(sites[pool]), where="round-3 folds")
    basin = np.array([str(data.split.basin_group.get(s, s)) for s in sites])
    fid = basin_folds(pool, basin, K, SEED) + 1                                      # 1..3
    folds = {}
    for f in range(1, K + 1):
        held, inner = pool[fid == f], pool[fid != f]
        g = np.unique(basin[inner])
        es_g = set(np.random.default_rng(SEED + f).choice(g, max(1, int(round(ES_FRACTION * g.size))),
                                                          replace=False))
        es = inner[np.isin(basin[inner], list(es_g))]
        fit = inner[~np.isin(basin[inner], list(es_g))]
        folds[f] = {"fit": sorted(sites[fit].tolist()), "es": sorted(sites[es].tolist()),
                    "oof": sorted(sites[held].tolist()),
                    "n_groups": {"fit": int(np.unique(basin[fit]).size), "es": int(np.unique(basin[es]).size),
                                 "oof": int(np.unique(basin[held]).size)}}
    rec = {"seed": SEED, "k": K, "es_fraction": ES_FRACTION, "roles": list(ROLES), "n_pool_sites": int(pool.size),
           "n_pool_groups": int(np.unique(basin[pool]).size), "folds": folds}
    rec["sha256"] = hashlib.sha256(json.dumps(rec["folds"], sort_keys=True).encode()).hexdigest()
    return rec


def indices(data, names: list[str]) -> np.ndarray:
    pos = {s: i for i, s in enumerate(data.sites)}
    return np.array([pos[s] for s in names], dtype=np.int64)
