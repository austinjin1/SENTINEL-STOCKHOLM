# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""C1-B's stable integration (``sentinel.hydromet_sota.r3.a2s_stable_c1``; lead ruling d701cd1a5fce, 2026-12-08).
Synthetic arrays only. The real-data proofs are ``scripts/eval/hydromet_r3_c1b_stable_repredict.py`` (bitwise
LORO-dev, k) and ``scripts/eval/hydromet_r3_fast_stable_equivalence.py`` (CUDA graphs on two batches, speed).
GPU tests run only with ``SENTINEL_GPU_TESTS=1``."""

import os

import numpy as np
import pytest
import torch

from sentinel.hydromet_sota import physics as PHQ
from sentinel.hydromet_sota.r3 import a2s as M
from sentinel.hydromet_sota.r3 import a2s_stable_c1 as S
from sentinel.hydromet_sota.r3 import a2sq_stable as ST8

HI = 45.0


def _inputs(S_=24, T=900, seed=0, low=0.02, a4=(1.0, 2.0)):
    rs = np.random.default_rng(seed)
    doy = (np.arange(T) % 365) + 1
    ta = 12 + 12 * np.sin(2 * np.pi * (doy - 110) / 365)[None, :] + rs.normal(0, 2, (S_, T))
    theta = np.exp(rs.normal(0, 0.3, (S_, T)))
    theta[::2, 300:380] *= low
    p = {"a1": np.full(S_, 0.3), "a2": np.full(S_, 0.1), "a3": np.full(S_, 0.1), "a5": np.full(S_, 0.2),
         "a6": np.full(S_, 0.6), "a4": rs.uniform(*a4, S_)}
    tt = lambda x: torch.tensor(x, dtype=torch.float32)  # noqa: E731
    return tt(ta), tt(theta), doy, {k: tt(v) for k, v in p.items()}


def _prefix(theta, p):
    k = p["a3"][:, None] * torch.pow(theta.clamp(1e-3, 1e3), -p["a4"][:, None])
    return ~np.logical_or.accumulate((k > S.K_LIMIT).numpy(), axis=1)


def test_the_graph_safe_form_equals_v8s_rule_bitwise_on_both_branches():
    ta, theta, doy, p = _inputs()
    a = S.simulate(ta, theta, doy, p)
    b = ST8.air2stream_q_simulate_stable(ta, theta, doy, p)
    assert (~_prefix(theta, p)).sum() > 500                                # the exact step is exercised
    assert torch.equal(a, b)


def test_it_equals_the_frozen_code_bitwise_wherever_every_step_so_far_is_stable():
    ta, theta, doy, p = _inputs()
    a = S.simulate(ta, theta, doy, p).numpy()
    f = S.FROZEN(ta, theta, doy, p).numpy()
    pre = _prefix(theta, p)
    assert pre.sum() > 0.5 * pre.size and np.array_equal(a[pre], f[pre])


def test_range_down_to_theta_1e3_passes_and_the_frozen_step_fails():
    """The lead's test 2: theta down to 1e-3 (the frozen clip) with a4 = 1.22 gives theta^-a4 of about 4,400."""
    ta, theta, doy, p = _inputs(low=1e-3, a4=(1.22, 1.22))
    theta[::2, 300:380] = 1e-3
    a = S.simulate(ta, theta, doy, p)
    assert torch.isfinite(a).all() and float(a.min()) >= 0.0 and float(a.max()) <= HI
    f = S.FROZEN(ta, theta, doy, p)
    bad = (~torch.isfinite(f)) | (f > HI)
    assert int(bad.sum()) > 100


def test_installed_swaps_only_the_c1_name_and_restores_it():
    assert M.air2stream_q_simulate is S.FROZEN and PHQ.air2stream_q_simulate is S.FROZEN
    with S.installed():
        assert M.air2stream_q_simulate is S.simulate and PHQ.air2stream_q_simulate is S.FROZEN
        with pytest.raises(RuntimeError, match="refusing"):
            with S.installed():
                pass
    assert M.air2stream_q_simulate is S.FROZEN
    with pytest.raises(KeyError):
        with S.installed(fast=True):
            raise KeyError("x")
    assert M.air2stream_q_simulate is S.FROZEN


def test_delta_a2s_is_unchanged_where_k_stays_stable_and_free_head_is_untouched():
    torch.manual_seed(0)
    T, B, NS = 400, 16, 40
    doy = (np.arange(T) % 365) + 1
    rs = np.random.default_rng(1)
    z = torch.tensor(rs.normal(size=(B, NS)), dtype=torch.float32)
    ta = torch.tensor(10 + 10 * np.sin(2 * np.pi * doy / 365)[None, :] + rs.normal(0, 2, (B, T)), dtype=torch.float32)
    dr = torch.full((B, T), 8.0)
    cl = torch.full((B, T), 0.7)
    # theta in [0.8, 1.25]: with a3 <= 1 and a4 <= 2 (Q_BOUNDS) k <= 0.8^-2 < 2, the case this test is about
    th = torch.tensor(np.clip(np.exp(rs.normal(0, 0.1, (B, T))), 0.8, 1.25), dtype=torch.float32)
    for arm in ("c1", "free_head"):
        m = M.build(arm, n_static=NS, config="B").eval()
        with torch.no_grad():
            ref = m(z, ta, dr, cl, doy, th)
            with S.installed():
                new = m(z, ta, dr, cl, doy, th)
        if arm == "c1":
            st = S.k_stats(ref["params"], th)
            assert st["cells_k_over_limit"] == 0 and st["k_max"] > 0
        for key in ("tw", "dmax", "d7", "amp"):
            assert torch.equal(torch.nan_to_num(ref[key], nan=-1.0), torch.nan_to_num(new[key], nan=-1.0)), (arm, key)


@pytest.mark.skipif(os.environ.get("SENTINEL_GPU_TESTS") != "1" or not torch.cuda.is_available(),
                    reason="GPU test: set SENTINEL_GPU_TESTS=1")
def test_gpu_graphed_equals_eager_on_both_branches():
    ta, theta, doy, p = _inputs(S_=32, T=730)
    dev = torch.device("cuda")
    ta, theta = ta.to(dev), theta.to(dev)
    pe = {k: v.to(dev).clone().requires_grad_(True) for k, v in p.items()}
    pg = {k: v.to(dev).clone().requires_grad_(True) for k, v in p.items()}
    e = S.simulate(ta, theta, doy, pe)
    g = S._fast(ta, theta, doy, pg)
    assert torch.allclose(e, g, rtol=1e-5, atol=1e-5 * float(e.abs().max()))
    e.sum().backward()
    g.sum().backward()
    for k in pe:
        assert torch.allclose(pe[k].grad, pg[k].grad, rtol=1e-4, atol=1e-4 * float(pe[k].grad.abs().max() + 1e-12))
