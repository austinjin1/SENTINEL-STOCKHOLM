# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""C1 δ-A2S-T and its free head (round-3 amendment §5.1). Synthetic tensors only; code paths, no results."""

import numpy as np
import pytest
import torch

from sentinel.hydromet_sota.physics import Q_BOUNDS
from sentinel.hydromet_sota.r3 import a2s as M
from sentinel.models.hydromet.physics import A2S_BOUNDS, air2stream_simulate


def _batch(S=4, T=730, seed=0):
    rs = np.random.default_rng(seed)
    doy = (np.arange(T) % 365) + 1
    season = 12 * np.sin(2 * np.pi * (doy - 110) / 365.25)
    ta = torch.tensor(10 + season[None, :] + rs.normal(0, 2, (S, T)), dtype=torch.float32)
    drange = torch.tensor(rs.uniform(4, 12, (S, T)), dtype=torch.float32)
    cloud = torch.tensor(rs.uniform(0.2, 1.0, (S, T)), dtype=torch.float32)
    theta = torch.tensor(np.exp(rs.normal(0, 0.5, (S, T))), dtype=torch.float32)
    z = torch.tensor(rs.normal(0, 1, (S, 40)), dtype=torch.float32)
    return z, ta, drange, cloud, doy, theta


@pytest.mark.parametrize("config", ["A", "B"])
def test_parameters_stay_inside_the_frozen_bounds(config):
    torch.manual_seed(0)
    m = M.DeltaA2S(40, config=config).eval()
    z = torch.randn(64, 40) * 5
    p = m.params(m.enc(z))
    bounds = A2S_BOUNDS if config == "A" else Q_BOUNDS
    assert set(p) == set(bounds)
    for k, (lo, hi) in bounds.items():
        assert torch.all(p[k] >= lo) and torch.all(p[k] <= hi)


@pytest.mark.parametrize("config", ["A", "B"])
def test_gradients_are_finite_through_730_steps(config):
    torch.manual_seed(0)
    m = M.DeltaA2S(40, config=config).train()
    z, ta, dr, cl, doy, th = _batch()
    out = m(z, ta, dr, cl, doy, th if config == "B" else None)
    for k in ("tw", "amp", "dmax"):
        assert out[k].shape == ta.shape and torch.isfinite(out[k]).all()
    loss = out["tw"][:, 365:].pow(2).mean() + torch.nan_to_num(out["d7"][:, 365:]).pow(2).mean()
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_core_A_is_exactly_the_frozen_integrator():
    torch.manual_seed(0)
    m = M.DeltaA2S(40, config="A").eval()
    z, ta, dr, cl, doy, _ = _batch(S=3, T=400)
    out = m(z, ta, dr, cl, doy)
    ref = air2stream_simulate(ta, doy, {k: v.detach() for k, v in out["params"].items()})
    assert torch.allclose(out["tw"].detach(), ref, atol=0, rtol=0)


def test_core_B_with_theta_one_reduces_to_A_dynamics():
    torch.manual_seed(0)
    a = M.DeltaA2S(40, config="A").eval()
    b = M.DeltaA2S(40, config="B").eval()
    b.enc.load_state_dict(a.enc.state_dict())
    with torch.no_grad():
        b.param_head.weight[:5] = a.param_head.weight
        b.param_head.bias[:5] = a.param_head.bias
    z, ta, dr, cl, doy, _ = _batch(S=3, T=300)
    ones = torch.ones_like(ta)
    assert torch.allclose(a(z, ta, dr, cl, doy)["tw"], b(z, ta, dr, cl, doy, ones)["tw"], atol=1e-5)


@pytest.mark.parametrize("config", ["A", "B"])
def test_free_head_has_the_same_interface_and_finite_gradients(config):
    torch.manual_seed(0)
    m = M.FreeHead(40, config=config).train()
    z, ta, dr, cl, doy, th = _batch(S=4, T=500)
    out = m(z, ta, dr, cl, doy, th if config == "B" else None)
    assert out["tw"].shape == ta.shape and out["params"] == {}
    out["tw"].mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_trailing7_is_strict_and_the_diel_operator_peaks_at_the_daily_max():
    x = torch.arange(10.0).unsqueeze(0)
    t7 = M.trailing7(x)
    assert torch.isnan(t7[0, :6]).all() and torch.isclose(t7[0, 6], torch.tensor(3.0))
    torch.manual_seed(0)
    m = M.DeltaA2S(40, config="A").eval()
    z, ta, dr, cl, doy, _ = _batch(S=2, T=50)
    out = m(z, ta, dr, cl, doy)
    at_peak = M.instantaneous(out, out["phi"][:, None].expand_as(out["tw"]))
    assert torch.allclose(at_peak, out["dmax"], atol=1e-5)
