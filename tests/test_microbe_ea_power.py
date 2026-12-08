# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Label-free power bound of the England look (sentinel/models/microbe_ea/power.py). SYNTHETIC numbers only."""

import numpy as np
import pytest

from sentinel.models.microbe_ea import power as PW


@pytest.mark.parametrize("icc,deff,neff,se,mde", [(0.02, 2.7, 598, 0.039, 0.09), (0.05, 5.3, 307, 0.055, 0.12),
                                                  (0.10, 9.5, 170, 0.074, 0.17), (0.20, 18.1, 90, 0.103, 0.23)])
def test_the_dev02_section0_table_is_reproduced(icc, deff, neff, se, mde):
    r = PW.mde(icc, 1620, 86.434)        # Σn²/N of the 22 groups of ea_partition.json (label-free counts)
    assert r["deff"] == pytest.approx(deff, abs=0.06)
    assert r["n_eff"] == pytest.approx(neff, rel=0.02)
    assert r["se_rho"] == pytest.approx(se, abs=0.0015)
    assert round(r["mde_delta_rho"], 2) == mde


def test_icc_is_zero_without_and_one_with_pure_group_structure():
    g = np.repeat(list("ABCDEF"), 20)
    rng = np.random.default_rng(0)
    assert PW.icc1(rng.normal(size=len(g)), g) < 0.05
    assert PW.icc1(np.repeat(np.arange(6.0), 20), g) == 1.0
    mixed = np.repeat(rng.normal(size=6), 20) + rng.normal(scale=1.0, size=len(g))
    assert 0.2 < PW.icc1(mixed, g) < 0.9


def test_mbar_and_the_rule():
    assert PW.mbar([10, 30]) == pytest.approx((100 + 900) / 40)
    assert PW.confirmatory({"a": {"mde_delta_rho": 0.19}, "b": {"mde_delta_rho": 0.21},
                            "c": {"mde_delta_rho": float("nan")}}) == ["a"]
