# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M1-H3 scoring (`docs/preregistration/sonde_round3_amendment.md` §2.3, §2.6, §7; `sonde_round3_lead_rulings.md`
S4). Pure functions; no I/O.

- **CRPS of a row:** 2 × mean pinball loss over the 19 levels 0.05 … 0.95, quantiles sorted (as in the stamped scorer
  and step 1).
- **Skill:** per site with ≥ `MIN_ROWS` scored rows, 1 − mean CRPS(candidate) / mean CRPS(reference). The statistic
  is the median over sites.
- **Interval:** HUC4 cluster bootstrap. Units are drawn with replacement; every site of a drawn unit enters, once per
  draw. B = 10,000.
- **Decision (S4):** the lower bound of the two-sided 95 % interval must be > 0 at every lead, against every
  reference, in each of 3 seeds. Holm runs across the confirmatory variables.
  - A variable's p is the intersection–union maximum, over leads × seeds × references, of the one-sided bootstrap p
    for skill ≤ 0.
  - Holm uses α = 0.025 one-sided: rank i (of m) passes if p(i) ≤ α/(m − i + 1), stopping at the first failure.
- **Natural estimand (§2.3):** the pooled, row-weighted skill 1 − Σ CRPS(candidate) / Σ CRPS(reference). A label
  also needs its point estimate > 0 at every lead.
- **S-1 (§7):** the candidate's mean over leads of the median per-site skill against GBM-hourly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TAUS = np.round(np.arange(0.05, 0.951, 0.05), 2)
MIN_ROWS = 30
B_DEFAULT = 10_000
SEED_DEFAULT = 20261207
ALPHA = 0.025


def crps_q19(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """y (n,), q (n, 19) → (n,) CRPS approximation; NaN where y or any quantile is not finite."""
    y = np.asarray(y, dtype=np.float64)
    q = np.sort(np.asarray(q, dtype=np.float64), axis=1)
    d = y[:, None] - q
    out = 2 * np.mean(np.maximum(TAUS * d, (TAUS - 1) * d), axis=1)
    bad = ~np.isfinite(y) | ~np.isfinite(q).all(1)
    out[bad] = np.nan
    return out


@dataclass
class SiteTable:
    """Per-site sums for one (variable, lead, candidate, reference) on the common rows."""
    site: np.ndarray        # (S,) site ids
    unit: np.ndarray        # (S,) cluster unit (HUC4) of each site
    n: np.ndarray           # (S,) scored rows
    sum_c: np.ndarray       # (S,) Σ CRPS candidate
    sum_r: np.ndarray       # (S,) Σ CRPS reference


def site_table(site, unit_of_site: dict, crps_c: np.ndarray, crps_r: np.ndarray) -> SiteTable:
    """Rows with both CRPS finite are kept (common rows); sites with < MIN_ROWS kept rows are dropped."""
    ok = np.isfinite(crps_c) & np.isfinite(crps_r)
    df = pd.DataFrame({"s": np.asarray(site)[ok], "c": crps_c[ok], "r": crps_r[ok]})
    g = df.groupby("s").agg(n=("c", "size"), c=("c", "sum"), r=("r", "sum"))
    g = g[g["n"] >= MIN_ROWS]
    return SiteTable(site=g.index.to_numpy(), unit=np.array([unit_of_site[s] for s in g.index]),
                     n=g["n"].to_numpy(), sum_c=g["c"].to_numpy(), sum_r=g["r"].to_numpy())


def median_site_skill(t: SiteTable) -> float:
    return float(np.median(1 - t.sum_c / t.sum_r)) if t.site.size else float("nan")


def pooled_skill(t: SiteTable) -> float:
    return float(1 - t.sum_c.sum() / t.sum_r.sum()) if t.site.size else float("nan")


def cluster_bootstrap(t: SiteTable, *, B: int = B_DEFAULT, seed: int = SEED_DEFAULT) -> dict:
    """HUC4-unit bootstrap of the median per-site skill and the pooled skill."""
    skill = 1 - t.sum_c / t.sum_r
    units, inv = np.unique(t.unit, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(units.size)]
    rng = np.random.default_rng(seed)
    med, pooled = np.empty(B), np.empty(B)
    for b in range(B):
        draw = rng.integers(0, units.size, units.size)
        idx = np.concatenate([members[k] for k in draw])
        med[b] = np.median(skill[idx])
        pooled[b] = 1 - t.sum_c[idx].sum() / t.sum_r[idx].sum()
    lo, hi = np.percentile(med, [2.5, 97.5])
    p_one = (1 + np.sum(med <= 0)) / (B + 1)
    return {"point": median_site_skill(t), "ci95": [float(lo), float(hi)], "p_one_sided": float(p_one),
            "pooled_point": pooled_skill(t), "pooled_ci95": [float(x) for x in np.percentile(pooled, [2.5, 97.5])],
            "n_sites": int(t.site.size), "n_units": int(units.size), "B": B, "seed": seed}


def iut_p(results: list[dict]) -> float:
    """Intersection–union p of one variable: the max one-sided p over its (lead, seed, reference) results."""
    return float(max(r["p_one_sided"] for r in results))


def variable_passes(results: list[dict]) -> bool:
    """S4: every (lead, seed, reference) lower 95 % bound > 0, and every pooled point estimate > 0 (§2.3)."""
    return all(r["ci95"][0] > 0 for r in results) and all(r["pooled_point"] > 0 for r in results)


def holm(pvals: dict, alpha: float = ALPHA) -> dict:
    """{variable: p} → {variable: reject?} by Holm's step-down at family-wise ``alpha``."""
    order = sorted(pvals, key=lambda v: pvals[v])
    m, out, stop = len(order), {}, False
    for i, v in enumerate(order):
        if not stop and pvals[v] <= alpha / (m - i):
            out[v] = True
        else:
            stop = True
            out[v] = False
    return out


def decide(per_variable: dict[str, list[dict]], confirmatory: list[str]) -> dict:
    """Family decision for M1-H3. ``per_variable[v]`` holds one bootstrap result per (lead, seed, reference). A label
    for v needs: v confirmatory, Holm rejection on its IUT p, and :func:`variable_passes`."""
    p = {v: iut_p(per_variable[v]) for v in confirmatory}
    rej = holm(p) if p else {}
    return {v: {"confirmatory": v in confirmatory, "iut_p": p.get(v), "holm_reject": rej.get(v, False),
                "all_bounds_and_signs": variable_passes(per_variable[v]),
                "label": bool(v in confirmatory and rej.get(v, False) and variable_passes(per_variable[v]))}
            for v in per_variable}


def s1_statistic(per_lead_tables: list[SiteTable]) -> float:
    """S-1: mean over leads of the median per-site skill of SONDE-HX C1 against GBM-hourly (fold 1, OOF rows)."""
    return float(np.mean([median_site_skill(t) for t in per_lead_tables]))
