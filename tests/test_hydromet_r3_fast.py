# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Lead K1 ruling R2 (2026-12-07): the optimised training step (CUDA graphs of the frozen integrators,
``sentinel.hydromet_sota.r3.fast``) reproduces the eager loss and every gradient on a fixed batch, rtol 1e-5.

* ``test_graphed_step_reproduces_eager_loss_and_every_gradient`` needs a GPU. It takes one through the lock helper
  (``sentinel.core.gpu``, ``SENTINEL_GPUS``, without waiting) and is skipped when none is free or when
  ``SENTINEL_GPU_TESTS`` is not ``1``; ``scripts/eval/hydromet_r3_fast_equivalence.py`` runs the same check at the
  training window (730 days, batch 256) and records it.
* The CPU tests check the fallbacks (no gradients, CPU tensors) and that the context restores the eager functions.

Tolerances: the ruling's rtol 1e-5; atol 0 for the loss and 1e-5 x the tensor's largest gradient magnitude for each
gradient tensor (elements at numerical zero are compared on their tensor's scale).
"""

import copy
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sentinel.hydromet_sota.r3 import a2s as M  # noqa: E402
from sentinel.hydromet_sota.r3 import fast as FAST  # noqa: E402
from sentinel.hydromet_sota.r3 import train as TRN  # noqa: E402


def _batch(dev, B=32, T=120, NS=6, seed=0):
    rs = np.random.default_rng(seed)
    doy = ((np.arange(T) + 200) % 365) + 1
    ta = 10 + 10 * np.sin(2 * np.pi * doy / 365.25)[None, :] + rs.normal(0, 2, (B, T))
    f = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)  # noqa: E731
    obs = rs.uniform(size=(B, T)) < 0.4
    tw = 0.8 * ta + 2
    grab = rs.uniform(size=(B, T)) < 0.05
    b = {"z": f(rs.normal(size=(B, NS))), "ta": f(ta), "drange": f(rs.uniform(4, 12, (B, T))),
         "cloud": f(rs.uniform(0.3, 1.0, (B, T))), "doy": doy,
         "temp_c_mean": f(np.where(obs, tw, np.nan)), "temp_c_max": f(np.where(obs, tw + 1.5, np.nan)),
         "temp_c_7dadm": f(np.where(obs, tw + 1.2, np.nan)), "inst_t": f(np.where(grab, tw + 0.5, np.nan)),
         "inst_hour": f(np.where(grab, rs.uniform(6, 18, (B, T)), np.nan))}
    theta = f(np.exp(rs.normal(0, 0.5, (B, T))))
    sc = TRN.Scales(np.zeros(NS), np.ones(NS), {}, {"temp_c_mean": 6.0, "temp_c_max": 6.5, "temp_c_7dadm": 6.2,
                                                     "inst_t": 6.0})
    w = {k: np.ones(B) for k in ("temp_c_mean", "temp_c_max", "temp_c_7dadm", "inst_t")}
    return b, theta, sc, w


def _step(model, b, th, sc, w, fast):
    model.zero_grad()
    torch.manual_seed(7)                                        # the same attribute noise in both runs
    with FAST.fast_integrators(fast):
        out = model(b["z"], b["ta"], b["drange"], b["cloud"], b["doy"], th)
        loss = TRN.loss_fn(out, b, sc, w, np.arange(len(b["z"])))
    loss.backward()
    return loss.detach(), {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def _compare(le, ge, lc, gc):
    assert torch.isfinite(le)
    torch.testing.assert_close(lc, le, rtol=1e-5, atol=0.0)
    assert set(gc) == set(ge) and len(ge) > 0
    for n in ge:
        torch.testing.assert_close(gc[n], ge[n], rtol=1e-5, atol=1e-5 * float(ge[n].abs().max()), msg=n)


@pytest.fixture
def locked_gpu():
    if os.environ.get("SENTINEL_GPU_TESTS") != "1" or not torch.cuda.is_available():
        pytest.skip("GPU test: set SENTINEL_GPU_TESTS=1 (the card is taken through the lock helper)")
    from sentinel.core import gpu as GPU

    try:
        GPU.acquire_gpu("hydromet_r3_test_fast", wait=False, min_free_mb=10000)
    except Exception as e:                                       # no free card: skip rather than wait
        pytest.skip(f"no free GPU through the lock helper: {e}")
    return torch.device("cuda")


@pytest.mark.parametrize("config", ["A", "B"])
def test_graphed_step_reproduces_eager_loss_and_every_gradient(config, monkeypatch, locked_gpu):
    monkeypatch.setattr(TRN, "WINDOW", 120)
    monkeypatch.setattr(TRN, "LOSS_DAYS", 60)
    b, theta, sc, w = _batch(locked_gpu)
    th = theta if config == "B" else None
    torch.manual_seed(0)
    eager = M.build("c1", n_static=b["z"].shape[1], config=config).to(locked_gpu).train()
    graphed = copy.deepcopy(eager)
    le, ge = _step(eager, b, th, sc, w, False)
    for _ in range(2):                                           # capture on the first call, replay on the second
        lc, gc = _step(graphed, b, th, sc, w, True)
        _compare(le, ge, lc, gc)


@pytest.mark.parametrize("config", ["A", "B"])
def test_cpu_and_no_grad_fall_back_to_the_eager_frozen_function(config, monkeypatch):
    monkeypatch.setattr(TRN, "WINDOW", 120)
    monkeypatch.setattr(TRN, "LOSS_DAYS", 60)
    b, theta, sc, w = _batch(torch.device("cpu"))
    th = theta if config == "B" else None
    torch.manual_seed(0)
    eager = M.build("c1", n_static=b["z"].shape[1], config=config).train()
    other = copy.deepcopy(eager)
    _compare(*_step(eager, b, th, sc, w, False), *_step(other, b, th, sc, w, True))
    with torch.no_grad(), FAST.fast_integrators():
        out = other(b["z"], b["ta"], b["drange"], b["cloud"], b["doy"], th)
    assert torch.isfinite(out["tw"]).all()
    assert not any(k[2] == "cpu" for k in FAST._GRAPHED)         # nothing is ever captured on the CPU


def test_context_restores_the_eager_integrators():
    before = (M.air2stream_simulate, M.air2stream_q_simulate)
    with FAST.fast_integrators():
        assert M.air2stream_simulate is not before[0]
    assert (M.air2stream_simulate, M.air2stream_q_simulate) == before
    with FAST.fast_integrators(False):
        assert M.air2stream_simulate is before[0]
