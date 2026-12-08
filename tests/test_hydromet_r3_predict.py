# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Windowed prediction (review F5) and θ parity with Pc-Q (review F6)."""

import types

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from sentinel.hydromet_sota import physics as PHQ  # noqa: E402
from sentinel.hydromet_sota.r3 import predict as PR  # noqa: E402
from sentinel.hydromet_sota.r3 import schema_gbm as SG  # noqa: E402
from sentinel.hydromet_sota.r3 import train as TRN  # noqa: E402


@pytest.mark.parametrize("T", [730, 731, 1094, 1095, 5844])
def test_window_plan_covers_every_day_after_spin_up_exactly_once(T):
    plan = PR.window_plan(T)
    hits = np.zeros(T, int)
    for s0, s1, k0 in plan:
        assert s1 - s0 == TRN.WINDOW and 0 <= s0 and s1 <= T
        assert s1 - k0 <= TRN.LOSS_DAYS                      # kept days are within the window's last 365
        hits[k0:s1] += 1
    assert (hits[:TRN.WINDOW - TRN.LOSS_DAYS] == 0).all() and (hits[TRN.WINDOW - TRN.LOSS_DAYS:] == 1).all()


class _Pos(torch.nn.Module):
    """Outputs the day's position inside its window (tw) and the window's own air temperature (dmax)."""

    def forward(self, z, ta, drange, cloud, doy, theta=None):
        pos = torch.arange(ta.shape[1], dtype=ta.dtype).expand_as(ta)
        return {"tw": pos, "dmax": ta, "d7": ta * 0 + (theta if theta is not None else 0), "amp": ta * 0}


def test_predict_windowed_keeps_the_last_365_days_of_each_window():
    S, T = 3, 1200
    rs = np.random.default_rng(0)
    pool = types.SimpleNamespace(dates=pd.date_range("2006-01-01", periods=T), doy=np.arange(T) % 365 + 1,
                                 ta=rs.normal(size=(S, T)).astype("float32"), drange=np.ones((S, T), "float32"),
                                 cloud=np.ones((S, T), "float32"),
                                 static=pd.DataFrame({"elev_m": [1.0] * S, "x": [0.0, 1.0, 2.0]}))
    sc = TRN.Scales(np.zeros(1), np.ones(1), {}, {})
    theta = rs.uniform(0.5, 2.0, (S, T)).astype("float32")
    out = PR.predict_windowed(_Pos(), pool, np.arange(S), sc, "cpu", theta=theta, chunk=2)
    assert np.isnan(out["tw"][:, :365]).all() and np.isfinite(out["tw"][:, 365:]).all()
    assert (out["tw"][:, 365:] >= TRN.WINDOW - TRN.LOSS_DAYS).all()         # never a spin-up position
    np.testing.assert_array_equal(out["dmax"][:, 365:], pool.ta[:, 365:])   # each day its own input
    np.testing.assert_array_equal(out["d7"][:, 365:], theta[:, 365:])       # θ passed per window


def test_theta_is_the_frozen_pc_q_theta_and_nan_safe():
    rs = np.random.default_rng(1)
    q = rs.normal(1.0, 1.5, (4, 50))
    q[1, 10:20] = np.nan
    q[2] = np.nan                                                            # a location without any Q-hat
    th = SG.theta_from_qhat(q)
    ref = PHQ.Air2StreamQ(q)._theta
    np.testing.assert_allclose(th, ref.astype("float32"), rtol=0, atol=0)
    assert np.isfinite(th).all() and (th[2] == 1.0).all() and (th[1, 10:20] == 1.0).all()
    low = SG.theta_from_qhat(np.log(np.array([[0.005, 1.0, 2.0]]) + 0.01))   # Q below 1e-3 is floored, as in Pc-Q
    assert low[0, 0] > 0
