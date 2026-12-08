# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Label-free power bound of the England look (deviations 02 §0 and §5.3; lead ruling M1).

**Inputs:** the frozen models' England predictions (label-free) and the letter groups.

- **ICC bound.** The between-group share of variance of a model's England predictions: the one-way ANOVA ICC(1) for
  unequal group sizes, clipped to [0, 1]. A head's bound is the largest ICC over the SENTINEL models scored on it.
- **Design effect.** deff = 1 + (m̄ − 1)·ICC, where m̄ = Σ n_g² / N is the size-weighted mean group size (86 in §0).
  n_eff = N / deff.
- **SE(ρ)** = (1 − ρ0²) / √(n_eff − 3), at ρ0 = 0.2.
- **MDE(Δρ)** = (z_{1−α/2} + z_power)·SE(ρ)·√(2(1 − r)), with r = 0.8, power 0.8, and Holm over the 8 added
  determinands (two-sided α = 0.05/8 = 0.00625, z = 2.73).
- **Rule (dev02 §0).** A determinand with MDE(Δρ) > 0.20 is descriptive for every Δρ comparison. With fewer than 2
  confirmatory determinands, H3 makes no comparative claim.

The §0 table is reproduced by ``tests/test_microbe_ea_power.py``: N = 1,620, m̄ = 86, ICC 0.02–0.20 → MDE 0.09–0.23.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

RHO0 = 0.2
R_PAIRED = 0.8
POWER = 0.8
K_HOLM = 8
ALPHA = 0.05
MDE_MAX = 0.20


def icc1(values, groups) -> float:
    """One-way ANOVA ICC(1) for unequal group sizes, clipped to [0, 1] (NaN rows dropped)."""
    v = pd.Series(np.asarray(values, float))
    g = pd.Series(np.asarray(groups))
    ok = v.notna().to_numpy()
    v, g = v[ok], g[ok]
    sizes = v.groupby(g.to_numpy()).size()
    k, n = len(sizes), len(v)
    if k < 2 or n <= k:
        return float("nan")
    means = v.groupby(g.to_numpy()).transform("mean")
    msb = float((sizes * (v.groupby(g.to_numpy()).mean() - v.mean()) ** 2).sum() / (k - 1))
    msw = float(((v - means) ** 2).sum() / (n - k))
    n0 = (n - float((sizes ** 2).sum()) / n) / (k - 1)
    den = msb + (n0 - 1) * msw
    if den <= 0:
        return 0.0
    return float(min(1.0, max(0.0, (msb - msw) / den)))


def mbar(sizes) -> float:
    s = np.asarray(list(sizes), float)
    return float((s ** 2).sum() / s.sum())


def mde(icc: float, n: int, m_bar: float, *, k_holm: int = K_HOLM) -> dict:
    deff = 1 + (m_bar - 1) * icc
    n_eff = n / deff
    se = (1 - RHO0 ** 2) / np.sqrt(max(n_eff - 3, 1e-9))
    z = norm.ppf(1 - ALPHA / k_holm / 2) + norm.ppf(POWER)
    return {"icc": icc, "deff": deff, "n_eff": n_eff, "se_rho": float(se),
            "mde_delta_rho": float(z * se * np.sqrt(2 * (1 - R_PAIRED)))}


def confirmatory(mdes: dict) -> list:
    """The heads whose MDE(Δρ) is at most 0.20 (dev02 §0)."""
    return sorted(h for h, m in mdes.items() if np.isfinite(m["mde_delta_rho"]) and m["mde_delta_rho"] <= MDE_MAX)
