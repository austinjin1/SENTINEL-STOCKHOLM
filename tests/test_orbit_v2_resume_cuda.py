# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Checkpoint / resume of ``orbit_v2.train.run_epochs_ema`` on a CUDA device.

The CPU test (``test_orbit_v2_model.py::test_checkpoint_resume_is_bit_identical``) cannot see a device bug: there
``map_location`` is the CPU. On a card, loading the checkpoint with ``map_location=device`` moved the saved RNG states
onto the card and ``torch.set_rng_state`` refused them (``TypeError: RNG state must be a torch.ByteTensor``), so
every Atlas network that needed a second segment stopped at its first resume (2026-12-08). The card is taken through
the lock helper (``sentinel.core.gpu``; run with ``SENTINEL_GPUS`` naming the permitted cards); without a free card
the test is skipped.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sentinel.models.orbit import satwq as V1
from sentinel.models.orbit.data import TARGETS
from sentinel.models.orbit_v2 import train as TR


@pytest.fixture(scope="module")
def card():
    # the lock helper sets CUDA_VISIBLE_DEVICES, so it must run before anything initialises CUDA
    try:
        from sentinel.core import gpu as G

        G.acquire_gpu("test_orbit_v2_resume_cuda", wait=False)
    except Exception as e:                                 # no card, no free card, or no driver
        pytest.skip(f"no CUDA card from the lock helper: {e}")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return "cuda"


def _toy_set(n=96, seed=0, nt=len(TARGETS)):
    r = np.random.default_rng(seed)
    refl = r.uniform(0.5, 3.0, (n, 8, 12)).astype(np.float32)
    n_pix = r.integers(2, 9, n)
    for i in range(n):
        refl[i, n_pix[i]:] = np.nan
    y = (refl[:, 0, :nt] - 1.5 + 0.1 * r.standard_normal((n, nt))).astype(np.float32)
    y[r.random((n, nt)) < 0.2] = np.nan
    return V1.Batchable(refl, n_pix, r.integers(-3, 4, (n, 8, 2)).astype(np.float32),
                        np.tile(np.linspace(0.44, 2.2, 12, dtype=np.float32), (n, 1)),
                        r.standard_normal((n, 7)).astype(np.float32), r.standard_normal((n, 5)).astype(np.float32), y)


def _net(seed, device):
    torch.manual_seed(seed)
    return V1.SatWQNet(n_geo=7, n_ctx=5, d=16, n_layers=1, n_heads=2).to(device)


AUG = {"mult_noise": 0.02, "add_noise": 0.001, "band_add_noise": 0.0005, "p_rgbn": 0.1, "p_band_drop": 0.1,
       "p_ctx_drop": 0.5, "p_pixel_subset": 0.3}


def test_resume_on_a_card_continues_the_run(tmp_path, card):
    """A run cut into one-epoch segments (time budget 0 s) on a card resumes at every segment and ends where the
    uninterrupted run ends: same epochs, same losses and inner criterion, same returned (best EMA) weights."""
    ds, inner = _toy_set(), _toy_set(64, seed=9)
    kw = dict(epochs=4, lr=1e-3, batch=16, device=card, seed=5, aug=AUG, y_mean=np.zeros(4), y_std=np.ones(4),
              log=lambda *_: None)
    a = _net(0, card)
    ra = TR.run_epochs_ema(a, ds, inner_set=inner, select_idx=[0, 3], ckpt=tmp_path / "a.pt", ckpt_every=5, **kw)
    assert ra["complete"]
    n_calls = 0
    while True:
        n_calls += 1
        b = _net(0 if n_calls == 1 else 99, card)         # a resumed call must take everything from the checkpoint
        rb = TR.run_epochs_ema(b, ds, inner_set=inner, select_idx=[0, 3], ckpt=tmp_path / "b.pt", ckpt_every=5,
                               max_seconds=0.0, **kw)
        if rb["complete"]:
            break
        assert n_calls < 10
    assert n_calls == 4 and [h["epoch"] for h in rb["history"]] == list(range(4))
    np.testing.assert_allclose([h["train_nll"] for h in rb["history"]], [h["train_nll"] for h in ra["history"]],
                               rtol=1e-4)
    np.testing.assert_allclose([h["inner_mdsa"] for h in rb["history"]], [h["inner_mdsa"] for h in ra["history"]],
                               rtol=1e-3)
    assert rb["best_epoch"] == ra["best_epoch"]
    for k, v in a.state_dict().items():
        assert torch.allclose(v, b.state_dict()[k], atol=1e-4), k


def test_resumed_optimizer_step_counters_stay_where_an_uninterrupted_run_keeps_them(tmp_path, card, monkeypatch):
    """AdamW keeps its step counters on the CPU (not capturable, not fused). Loading the checkpoint onto the card
    moved them there; after a resume they must be where a fresh run puts them."""
    ds = _toy_set()
    kw = dict(epochs=3, lr=1e-3, batch=16, device=card, seed=5, aug=AUG, y_mean=np.zeros(4), y_std=np.ones(4),
              log=lambda *_: None)
    TR.run_epochs_ema(_net(0, card), ds, inner_set=None, select_idx=[0, 3], ckpt=tmp_path / "c.pt",
                      max_seconds=0.0, **kw)
    st = torch.load(tmp_path / "c.pt", map_location="cpu", weights_only=False)
    assert st["torch_rng"].dtype == torch.uint8 and st["torch_rng"].device.type == "cpu"
    seen = []
    orig = torch.optim.AdamW.load_state_dict

    def spy(self, sd):
        orig(self, sd)
        seen.extend(s["step"].device.type for s in self.state.values() if "step" in s)

    monkeypatch.setattr(torch.optim.AdamW, "load_state_dict", spy)
    TR.run_epochs_ema(_net(99, card), ds, inner_set=None, select_idx=[0, 3], ckpt=tmp_path / "c.pt",
                      max_seconds=0.0, **kw)
    assert seen and set(seen) == {"cpu"}
