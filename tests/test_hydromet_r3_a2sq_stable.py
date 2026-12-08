# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Pc-Q's stable integration of the frozen Air2StreamQ equations (``sentinel.hydromet_sota.r3.a2sq_stable``;
synthetic arrays only). The lead's required tests (2026-12-08):
- (a) wherever the frozen explicit scheme is stable, the outputs equal the frozen code's;
- (b) no prediction leaves the physical range;
- (c) the same check fails on the frozen integrator.
The real-data form of (b) and (c) on R1–R6 is ``scripts/eval/hydromet_r3_pcq_stability_check.py``."""

import numpy as np
import pytest
import torch

from sentinel.hydromet_sota import physics as PHQ
from sentinel.hydromet_sota.r3 import a2s as C1
from sentinel.hydromet_sota.r3 import a2sq_stable as ST

LO, HI = ST.PHYS_RANGE


def _inputs(S=40, T=1100, seed=0, low=0.02):
    """Seasonal air temperature; θ near 1 at every site, and a low-flow episode (θ x ``low``) at every second site.
    Parameters are typical calibrated values: the equilibrium 3 + Ta + 2 cos(...) stays below 45 °C."""
    rs = np.random.default_rng(seed)
    doy = (np.arange(T) % 365) + 1
    ta = 12 + 12 * np.sin(2 * np.pi * (doy - 110) / 365)[None, :] + rs.normal(0, 2, (S, T))
    ta[:, 5:8] = np.nan                                                    # gaps are forward-filled as frozen
    theta = np.exp(rs.normal(0, 0.3, (S, T)))
    theta[::2, 400:470] *= low
    p = {"a1": np.full(S, 0.3), "a2": np.full(S, 0.1), "a3": np.full(S, 0.1), "a5": np.full(S, 0.2),
         "a6": np.full(S, 0.6), "a4": rs.uniform(1.5, 2.0, S)}
    return ta, theta, doy, p


def _k(theta, p):
    return p["a3"][:, None] * np.power(np.clip(theta, 1e-3, 1e3), -p["a4"][:, None])


def test_a_numpy_equals_the_frozen_code_bitwise_wherever_every_step_so_far_is_stable():
    ta, theta, doy, p = _inputs()
    st = ST.air2stream_q_simulate_stable(ta, theta, doy, p)
    fr = ST.FROZEN(ta, theta, doy, p)
    prefix = ~np.logical_or.accumulate(_k(theta, p) > ST.K_LIMIT, axis=1)
    assert prefix.sum() > 0.5 * prefix.size and (~prefix).sum() > 1000         # both sets are large: not vacuous
    assert np.array_equal(st[prefix], fr[prefix])
    stable_rows = prefix.all(axis=1)
    assert stable_rows.sum() == 20 and np.array_equal(st[stable_rows], fr[stable_rows])


def test_a_torch_equals_the_frozen_code_wherever_every_step_so_far_is_stable():
    ta, theta, doy, p = _inputs(S=12, T=700)
    tt = lambda x: torch.tensor(x, dtype=torch.float32)  # noqa: E731
    ta_t = tt(PHQ._ffill(ta))
    pt = {k: tt(v) for k, v in p.items()}
    st = ST.air2stream_q_simulate_stable(ta_t, tt(theta), doy, pt).numpy()
    fr = ST.FROZEN(ta_t, tt(theta), doy, pt).numpy()
    k = (pt["a3"][:, None] * torch.pow(tt(theta).clamp(1e-3, 1e3), -pt["a4"][:, None])).numpy()
    prefix = ~np.logical_or.accumulate(k > ST.K_LIMIT, axis=1)
    assert prefix.sum() > 0 and (~prefix).sum() > 0
    assert np.array_equal(st[prefix], fr[prefix])


def test_b_stable_output_stays_physical_and_c_frozen_output_does_not():
    for low in (0.02, 1e-3):                                               # 1e-3: the frozen clip of θ
        ta, theta, doy, p = _inputs(low=low)
        st = ST.air2stream_q_simulate_stable(ta, theta, doy, p)
        assert np.isfinite(st).all() and st.min() >= LO and st.max() <= HI                     # (b)
        with np.errstate(over="ignore", invalid="ignore"):
            fr = ST.FROZEN(ta, theta, doy, p)
        bad = ~np.isfinite(fr) | (fr < LO) | (fr > HI)
        assert bad.sum() > 100                                             # (c): the check fails on the frozen code


def test_the_exact_step_is_the_limit_of_explicit_substeps():
    """One day with held forcing, k = 50: the exact step equals explicit Euler with ever finer sub-steps."""
    a1, a2, a3, a5, ta, s, tw0, scale = 0.3, 0.1, 0.1, 0.2, 25.0, 0.5, 4.0, 500.0
    k = a3 * scale
    E = (a1 + a2 * ta + a5 * s) / a3
    exact = E + (tw0 - E) * np.exp(-k)
    x = tw0
    n = 200_000
    for _ in range(n):
        x = x + (a1 + a2 * ta - a3 * x + a5 * s) * scale / n
    assert abs(exact - x) < 1e-3
    p = {"a1": np.array([a1]), "a2": np.array([a2]), "a3": np.array([a3]), "a5": np.array([a5]), "a6": np.array([0.0]),
         "a4": np.array([1.0])}
    doy = np.array([0.0])                                                  # cos(2π(0 − 0)) = 1
    one = ST.air2stream_q_simulate_stable(np.array([[ta]]), np.array([[1 / scale]]), doy, p, tw0=np.array([tw0]))
    E1 = (a1 + a2 * ta + a5 * 1.0) / a3
    assert np.isclose(one[0, 0], E1 + (tw0 - E1) * np.exp(-k), rtol=1e-12)


def test_torch_gradients_are_finite_at_the_extreme_theta():
    ta, theta, doy, p = _inputs(S=8, T=500, low=1e-3)
    pt = {k: torch.tensor(v, dtype=torch.float32, requires_grad=True) for k, v in p.items()}
    sim = ST.air2stream_q_simulate_stable(torch.tensor(PHQ._ffill(ta), dtype=torch.float32),
                                          torch.tensor(theta, dtype=torch.float32), doy, pt)
    assert torch.isfinite(sim).all() and float(sim.max()) <= HI
    ((sim - 15.0) ** 2).mean().backward()
    assert all(torch.isfinite(v.grad).all() for v in pt.values())


def test_installed_swaps_only_the_physics_global_restores_it_and_leaves_c1_alone():
    assert PHQ.air2stream_q_simulate is ST.FROZEN
    with ST.installed():
        assert PHQ.air2stream_q_simulate is ST.air2stream_q_simulate_stable
        assert C1.air2stream_q_simulate is ST.FROZEN                      # C1-B and free head B keep the frozen code
        with pytest.raises(RuntimeError, match="refusing"):
            with ST.installed():
                pass
    assert PHQ.air2stream_q_simulate is ST.FROZEN
    with pytest.raises(KeyError):
        with ST.installed():
            raise KeyError("x")
    assert PHQ.air2stream_q_simulate is ST.FROZEN and ST.DIAG_ON is False


def test_diagnostics_record_a_b_c_for_each_numpy_call():
    ta, theta, doy, p = _inputs()
    ST.DIAG.clear()
    with ST.installed(diag=True):
        PHQ.air2stream_q_simulate(ta, theta, doy, p)
    s = ST.summarise(ST.DIAG)
    ST.DIAG.clear()
    assert s["calls"] == 1 and s["a_max_abs_diff_stable_prefix"] == 0.0 and s["rows_k_over_limit"] == 20
    assert s["b_stable_out_of_range"] == 0 and s["b_stable_nonfinite"] == 0
    assert s["c_frozen_out_of_range"] > 100
