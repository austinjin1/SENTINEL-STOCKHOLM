# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""R4-A helpers (``sentinel.hydromet_sota.r4.pigbm``): A2 residualisation is exact and invertible; X-KNN's donor
climatology obeys the same nested exclusion as the donor series. Synthetic data only."""

import dataclasses

import numpy as np
import pytest

from sentinel.hydromet_sota.gso_mt.data import DAILY
from sentinel.hydromet_sota.r4 import donor_phys as DP
from sentinel.hydromet_sota.r4 import pigbm as PG

from test_hydromet_r4_donor_phys import FOLD, _pool


@dataclasses.dataclass
class _V2:
    daily: np.ndarray
    inst_val: np.ndarray
    hourly: np.ndarray
    hourly_row: np.ndarray


def _v2(seed=0, S=4, T=60):
    rs = np.random.default_rng(seed)
    daily = rs.normal(15, 4, (S, T, len(DAILY)))
    inst = rs.normal(15, 4, (S, T, 2))
    hourly = rs.normal(15, 4, (2, T, 24, 2))
    return _V2(daily, inst, hourly, np.array([1, -1, 0, -1]))


def test_residualise_then_add_back_is_identity_on_labels():
    v2 = _v2()
    tw = np.random.default_rng(1).normal(12, 3, v2.daily.shape[:2])
    r = PG.residualise(v2, tw)
    jm, jx, j7, jdo = DAILY.index("T_mean"), DAILY.index("T_max"), DAILY.index("T_7dadm"), DAILY.index("DO_mean")
    assert np.allclose(r.daily[:, :, jm] + tw, v2.daily[:, :, jm])
    assert np.allclose(r.daily[:, :, jx] + tw, v2.daily[:, :, jx])
    assert np.array_equal(r.daily[:, :, jdo], v2.daily[:, :, jdo])                 # DO untouched
    back = PG.add_back({"tw": r.daily[:, :, jm], "d7": r.daily[:, :, j7]}, tw)
    assert np.allclose(back["tw"], v2.daily[:, :, jm], atol=1e-4)
    ok = np.isfinite(back["d7"])
    assert ok[:, 7:].all() and np.allclose(back["d7"][ok], v2.daily[:, :, j7][ok], atol=1e-4)
    assert np.allclose(r.inst_val[:, :, 0] + tw, v2.inst_val[:, :, 0])
    assert np.array_equal(r.inst_val[:, :, 1], v2.inst_val[:, :, 1])
    assert np.allclose(r.hourly[1, :, :, 0] + tw[0][:, None], v2.hourly[1, :, :, 0])  # site 0 -> hourly row 1
    assert np.allclose(r.hourly[0, :, :, 0] + tw[2][:, None], v2.hourly[0, :, :, 0])  # site 2 -> hourly row 0


def test_derived_7dadm_consistency():
    """7-DADMax derived from residual daily maxima plus trailing7(tw) equals trailing7 of the full daily maxima."""
    rs = np.random.default_rng(3)
    tmax = rs.normal(20, 3, (3, 50))
    tw = rs.normal(15, 2, (3, 50))
    lhs = PG._trail7(tmax - tw) + PG._trail7(tw)
    rhs = PG._trail7(tmax)
    ok = np.isfinite(rhs)
    assert np.allclose(lhs[ok], rhs[ok])


def test_shape_mismatch_refused():
    with pytest.raises(ValueError):
        PG.residualise(_v2(), np.zeros((3, 60)))


def _calib(pool):
    reg = np.asarray(pool.region)
    tr = np.flatnonzero(reg != FOLD)
    return DP.calibrate_fold(pool, FOLD, tr[:-2], tr[-2:], device="cpu", threads=1, iters=20)


def test_x_knn_nested_exclusion():
    pool = _pool()
    cal = _calib(pool)
    base = PG.nested_donor_climatology(pool, cal, FOLD, n_d=3)
    p2 = _pool()
    j = np.asarray(p2.region) == "R1"
    for v in p2.y:
        p2.y[v][j] += 4.0
    alt = PG.nested_donor_climatology(p2, cal, FOLD, n_d=3)          # same calibration, region-1 labels moved
    assert np.array_equal(base["tw_clim"][j], alt["tw_clim"][j], equal_nan=True)
    assert np.array_equal(base["d7_clim"][j], alt["d7_clim"][j], equal_nan=True)
    r2 = np.asarray(p2.region) == "R2"
    assert not np.allclose(base["tw_clim"][r2], alt["tw_clim"][r2])
    p3 = _pool()
    k = np.asarray(p3.region) == FOLD
    for v in p3.y:
        p3.y[v][k] += 7.0
    alt3 = PG.nested_donor_climatology(p3, cal, FOLD, n_d=3)
    assert np.array_equal(base["tw_clim"], alt3["tw_clim"], equal_nan=True)
    assert np.isfinite(base["tw_clim"]).all()
