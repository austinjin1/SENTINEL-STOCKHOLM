# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Statistics of the TF25 look (entry 23 §23.2 A2 and §23.8). Pure functions on arrays; no file is read.

**Targets, populations and metrics, as on validation** (`harness.score_block`; review F1). One helper,
:func:`metric_target` / :func:`population_mask`, serves every caller:
- **Secchi, turbidity, TSS, chl-a:** the frozen primary metric and population (`lite.evaluate`). Secchi and chl-a
  use lake/reservoir rows; turbidity and TSS use every class. Chl-a is balanced accuracy of trophic classes.
- **FNU and SSC:** the MdSA family of their alias (`harness.REG_ALIAS`: FNU → turbidity, SSC → TSS), over every
  class.

**A2 estimand.** For each water body u with rows where the label and both predictions are finite:
- MdSA_u(m) = 100 · (10^median_i |p_m,i − y_i| − 1), with log10 predictions and labels;
- d_u = MdSA_u(a) − MdSA_u(b).

The estimate is the mean of d_u over units, so every water body has the same weight. Its CI is a cluster bootstrap
over units (B = 10,000; percentile 95 %). Resampling units with replacement and averaging their d_u is exactly the
cluster bootstrap of this estimand, because d_u depends only on the rows of u.

**Natural row-weighted MdSA.** The frozen paired comparison is ``lite.evaluate.compare_one_sided``, run on the alias
target, with the same B. It is reported beside A2 with equal prominence, as its own registry row. A label would need
both to have the same sign (§23.2).

**One-sided p** is read from the correct tail. **Holm** runs over a declared family
(``lite.evaluate.holm_with_ci``): a comparison is rejected only if Holm rejects and the CI excludes 0 on the
"a better" side.

**N2** (`lite_national_protocol.md`): a result is interpretable only with ≥ 10 chips per target, and a paired
comparison also needs ≥ 5 water bodies.

**Every-seed rule (DS-10):** each FP32 seed must be better than the comparator on its own.

No cell of TF25 is confirmatory (§23.2), so every output here is descriptive.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..lite import evaluate as E
from . import harness as H

N_BOOT = 10_000
SEED = 0
N2_MIN_CHIPS = 10
N2_MIN_UNITS = 5
MDSA_TARGETS = ("secchi", "turbidity", "turb_fnu", "tss", "ssc")
SCORE_ALIAS = dict(H.REG_ALIAS)                   # turb_fnu -> turbidity, ssc -> tss (validation's mapping)


def metric_target(t: str) -> str:
    """The target whose frozen metric scores ``t``: FNU and SSC take the MdSA family of their alias."""
    return SCORE_ALIAS.get(t, t)


def population_mask(t: str, site_class) -> np.ndarray:
    """The scored population of ``t``: the frozen primary population for the four original targets, every class for
    FNU and SSC (as ``harness.score_block``)."""
    sc = np.asarray(site_class).astype(str)
    if t in SCORE_ALIAS:
        return np.ones(len(sc), bool)
    return E.primary_mask(t, sc)


def population_name(t: str) -> str:
    return "all" if t in SCORE_ALIAS else E.PRIMARY_POPULATION[t]


def unit_mdsa(y_log, p_log, groups) -> pd.Series:
    """MdSA (%) per unit on rows where both values are finite; index = unit."""
    y, p = np.asarray(y_log, float), np.asarray(p_log, float)
    ok = np.isfinite(y) & np.isfinite(p)
    e = pd.Series(np.abs(p[ok] - y[ok]), index=np.asarray(groups)[ok])
    med = e.groupby(level=0).median()
    return 100.0 * (np.power(10.0, med) - 1.0)


def a2_compare(y_log, p_a, p_b, groups, *, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """The A2 estimand for a against b (MdSA targets; lower is better)."""
    y, pa, pb = (np.asarray(x, float) for x in (y_log, p_a, p_b))
    g = np.asarray(groups).astype(str)
    ok = np.isfinite(y) & np.isfinite(pa) & np.isfinite(pb)
    if not ok.any():
        return {"estimand": "A2", "diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"),
                "p_one_sided": float("nan"), "ci_excludes_0_better": False, "a_better_point": False,
                "n": 0, "n_units": 0, "n_boot": n_boot, "seed": seed}
    ma, mb = unit_mdsa(y[ok], pa[ok], g[ok]), unit_mdsa(y[ok], pb[ok], g[ok])
    d = (ma - mb.reindex(ma.index)).to_numpy(float)
    point = float(d.mean())
    rs = np.random.default_rng(seed)
    pick = rs.integers(0, d.size, size=(n_boot, d.size))
    boots = d[pick].mean(axis=1)
    lo, hi = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
    return {"estimand": "A2", "diff": point, "ci_low": lo, "ci_high": hi, "p_one_sided": float(np.mean(boots >= 0)),
            "ci_excludes_0_better": bool(hi < 0), "a_better_point": bool(point < 0), "n": int(ok.sum()),
            "n_units": int(d.size), "mdsa_a_unit_mean": float(ma.mean()), "mdsa_b_unit_mean": float(mb.mean()),
            "n_boot": n_boot, "seed": seed}


def row_compare(target: str, y_log, p_a, p_b, groups, *, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """The natural row-weighted comparison: the frozen ``compare_one_sided`` on the alias target, B = n_boot."""
    r = E.compare_one_sided(metric_target(target), y_log, p_a, p_b, np.asarray(groups).astype(str), n_boot=n_boot,
                            seed=seed)
    r["estimand"] = "row_weighted"
    r["metric_target"] = metric_target(target)
    return r


def n2_flags(n_rows: int, n_units: int, *, paired: bool) -> dict:
    ok_rows = n_rows >= N2_MIN_CHIPS
    ok_units = (n_units >= N2_MIN_UNITS) if paired else True
    return {"n": int(n_rows), "n_units": int(n_units), "interpretable": bool(ok_rows and ok_units),
            "reason": None if ok_rows and ok_units else
            ("fewer than 10 chips" if not ok_rows else "fewer than 5 water bodies")}


def compare_pair(target: str, y_log, p_a, p_b, groups, *, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Both estimands for one (target, a, b) on identical rows, with N2 flags and the sign agreement."""
    y, pa, pb = (np.asarray(x, float) for x in (y_log, p_a, p_b))
    ok = np.isfinite(y) & np.isfinite(pa) & np.isfinite(pb)
    units = int(pd.unique(np.asarray(groups).astype(str)[ok]).size)
    out = {"target": target, "metric_target": metric_target(target),
           "row_weighted": row_compare(target, y, pa, pb, groups, n_boot=n_boot, seed=seed),
           "n2": n2_flags(int(ok.sum()), units, paired=True)}
    if target in MDSA_TARGETS:
        out["a2"] = a2_compare(y, pa, pb, groups, n_boot=n_boot, seed=seed)
        rw, a2 = out["row_weighted"]["diff"], out["a2"]["diff"]
        out["same_sign"] = bool(np.isfinite(rw) and np.isfinite(a2) and np.sign(rw) == np.sign(a2))
    return out


def holm_family(results: dict, estimand: str) -> dict:
    """Holm over a declared family {key: compare_pair output} on one estimand; adds ``holm`` and ``reject``."""
    sub = {k: r[estimand] for k, r in results.items() if estimand in r}
    if sub:
        E.holm_with_ci(sub)
    return results


def every_seed(per_seed: dict, estimand: str = "a2") -> dict:
    """{seed: compare_pair output} -> whether every seed's point difference is better than 0 on that estimand
    (below 0 for MdSA; above 0 for balanced accuracy)."""
    diffs = {s: r.get(estimand, {}).get("diff", float("nan")) for s, r in per_seed.items()}
    hib = any(r.get("metric_target", r.get("target")) == "chla" for r in per_seed.values())
    better = [np.isfinite(v) and (v > 0 if hib else v < 0) for v in diffs.values()]
    return {"diffs": diffs, "n_better": int(sum(better)), "every_seed_better": bool(diffs) and all(better)}


def log_mean(preds: list[np.ndarray]) -> np.ndarray:
    """Log-space mean of log10 predictions (the 3-seed ensemble μ); NaN where any member is NaN."""
    return np.mean(np.vstack([np.asarray(p, float) for p in preds]), axis=0)


__all__ = ["N_BOOT", "SEED", "N2_MIN_CHIPS", "N2_MIN_UNITS", "MDSA_TARGETS", "SCORE_ALIAS", "metric_target",
           "population_mask", "population_name", "unit_mdsa", "a2_compare", "row_compare", "n2_flags", "compare_pair",
           "holm_family", "every_seed", "log_mean"]
