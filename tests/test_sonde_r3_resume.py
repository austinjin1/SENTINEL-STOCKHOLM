# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Entry 19 (the entry-17 re-check's R1): a fit that stops on its time budget and resumes is bitwise the
uninterrupted fit. The test compares the batches (in order), the per-epoch losses, the parameters, the best checkpoint
and the optimiser state. It covers every arm trained by `train_hx.train`. CPU; synthetic rows.

How the stop is made:
- It uses the real budget path. A fake clock jumps 3 h after every epoch, so each call of `train` runs one epoch and
  returns "budget". The next call is the same call, and it resumes from last.pt.
- Before each call, the process's global random streams are reseeded with a new value, as in a new process.
- A run is 3 epochs of 6 batches. The loader look-ahead is 2 × 2 threads = 4 batches (re-check low item 1).

On entry 18's code this test fails. On every resume, the permutation stream restarted at seed + 1000·stage + epoch,
and torch's stream restarted at the stage seed.

A second test guards that no random draw happens in a loader thread (re-check low item 2)."""

import copy
import random
import threading
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from sentinel.models.sonde_r3 import mf2lstm_ref as MF
from sentinel.models.sonde_r3 import padron as P
from sentinel.models.sonde_r3 import train_hx as TR
from sentinel.models.sonde_r3.hx_data import HX_VARS, N_FC_CH, HXHourly, HXTensors

N, NDYN, NSTAT, F2, NH, NHUC = 40, 9, 6, 10, 23, 24
EPOCHS, BATCH, EPOCH_ROWS = 3, 4, 24                      # 6 batches per epoch > the look-ahead of 4


class RowHXT:
    """Fixed synthetic rows; batch(si, ti) returns exactly rows si (as in tests/test_sonde_r3_prefetch.py)."""

    def __init__(self, path_before: int, seed: int = 0):
        r = np.random.default_rng(seed)
        V = len(HX_VARS)
        yh = r.normal(size=(N, 5, V)).astype(np.float32)
        yh[r.random(yh.shape) < 0.3] = np.nan
        path = r.normal(size=(N, path_before + 72, V)).astype(np.float32)
        path[r.random(path.shape) < 0.3] = np.nan
        self.rows = {"x_dyn": r.normal(size=(N, 365, NDYN)).astype(np.float32),
                     "x_static": r.normal(size=(N, NSTAT)).astype(np.float32), "huc": r.integers(0, NHUC, N),
                     "nwp_x": [r.normal(size=(N, 7, F2)).astype(np.float32)], "nwp_m": [np.ones((N, 7), bool)],
                     "x_fdet": r.normal(size=(N, 7, 4)).astype(np.float32),
                     "x_hourly": r.normal(size=(N, 336, NH)).astype(np.float32), "has_hourly": np.ones(N, bool),
                     "fc_h": r.normal(size=(N, 72, N_FC_CH)).astype(np.float32), "yh": yh,
                     "ah": r.normal(size=(N, 5, V)).astype(np.float32),
                     "yd": r.normal(size=(N, 7, 9)).astype(np.float32), "yh_path": path}
        self.ten = type("T", (), {"st": type("S", (), {"n_huc": NHUC})()})()
        self.dates = pd.date_range("2015-01-04", periods=40, freq="D")

    def batch(self, si, ti, use="train"):
        return {k: ([x[si] for x in v] if isinstance(v, list) else v[si]) for k, v in self.rows.items()}


ARMS = [("sonde_hx", (0, 1, 2, 3, 4), {"hidden_d": 8, "hidden_h": 8, "hidden_f": 8, "nwp_d": 8}, 0, {}),
        ("rnh_hourly", (0,), {"head": "cmal", "hidden": 8, "nwp_d": 8}, 0, {}),
        ("lstm_hourly", (2,), {"hidden": 8, "nwp_d": 8}, 0, {}),
        ("mf_lstm_nwp", (2,), MF.CONFIGS["M1"]["model"], MF.PATH_BEFORE, {}),
        ("padron_tft", (0,), P.CONFIGS["padron_tft"]["P1"]["model"], 0, {"micro_batch": 2}),
        ("padron_rnned", (2,), P.CONFIGS["padron_rnned"]["P1"]["model"], P.PATH_BEFORE, {})]
FIT, ES = (np.arange(32), np.zeros(32, np.int64)), (np.arange(32, 40), np.zeros(8, np.int64))


def _cfg(arm, targets, kw, extra, threads=2):
    return TR.HXTrainConfig(arm=arm, config="x", targets=targets, model_kw=kw, batch=BATCH, epoch_rows=EPOCH_ROWS,
                            max_epochs=EPOCHS, patience=EPOCHS, es_max_samples=None, eval_batch=5,
                            loader_threads=threads, **extra)


def _reseed(s):
    """Move every global stream somewhere new, as a fresh process would have it."""
    torch.manual_seed(s)
    np.random.seed(s)
    random.seed(s)


def _equal(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b, equal_nan=True)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    return a == b


@pytest.mark.parametrize("arm,targets,kw,pb,extra", ARMS, ids=[a[0] for a in ARMS])
def test_resumed_fit_is_bitwise_the_uninterrupted_fit(tmp_path, monkeypatch, arm, targets, kw, pb, extra):
    clock = SimpleNamespace(t=1.0e9)
    monkeypatch.setattr(TR, "time", SimpleNamespace(time=lambda: clock.t))

    def stop_after_each_epoch(m):                        # the budget is spent once an epoch is logged
        if m.startswith("[train] stage"):
            clock.t += 3 * 3600

    seen = {"a": [], "b": []}
    orig = TR.accumulate
    run = {"k": "a"}

    def spy(model, nps, cfg, device, scaler, amp):
        seen[run["k"]].append(copy.deepcopy(nps))
        return orig(model, nps, cfg, device, scaler, amp)
    monkeypatch.setattr(TR, "accumulate", spy)
    cfg, h = _cfg(arm, targets, kw, extra), RowHXT(pb)

    _reseed(1)
    ra = TR.train(cfg, h, FIT, ES, tmp_path / "a", use="train", device="cpu", log=lambda m: None)
    assert ra["status"] == "done" and ra["epochs"] == EPOCHS               # uninterrupted: one call

    run["k"], status = "b", []
    for k in range(EPOCHS + 2):
        _reseed(100 + k)
        rb = TR.train(cfg, h, FIT, ES, tmp_path / "b", use="train", device="cpu", log=stop_after_each_epoch)
        status.append(rb["status"])
        if rb["status"] == "done":
            break
    assert status == ["budget"] * (EPOCHS - 1) + ["done"]                # one epoch per call, then resumes

    assert len(seen["a"]) == len(seen["b"]) == EPOCHS * EPOCH_ROWS // BATCH
    for i, (na, nb) in enumerate(zip(seen["a"], seen["b"])):
        assert _equal(na, nb), f"batch {i} differs"                      # the same batches, in order
    assert [(e["train"], e["es"]) for e in ra["history"]] == [(e["train"], e["es"]) for e in rb["history"]]
    la, lb = torch.load(tmp_path / "a" / "last.pt"), torch.load(tmp_path / "b" / "last.pt")
    assert _equal(la["model"], lb["model"])                              # parameters, bitwise
    assert _equal(la["opt"]["state"], lb["opt"]["state"])                # optimiser moments, bitwise
    assert _equal(torch.load(tmp_path / "a" / "best.pt"), torch.load(tmp_path / "b" / "best.pt"))


# ---- re-check low item 2: no random draw in a loader thread ----------------------------------------------------

NP_DRAWS = ("random", "rand", "randn", "randint", "random_sample", "normal", "uniform", "choice", "permutation",
            "shuffle", "integers", "standard_normal", "binomial", "poisson", "exponential", "beta", "gamma")
TORCH_DRAWS = ("rand", "randn", "randint", "randperm", "rand_like", "randn_like", "randint_like", "bernoulli",
               "normal", "multinomial", "poisson", "manual_seed", "seed")
TENSOR_DRAWS = ("uniform_", "normal_", "bernoulli_", "random_", "exponential_", "geometric_", "log_normal_",
                "cauchy_")
PY_DRAWS = ("random", "uniform", "randint", "randrange", "choice", "choices", "shuffle", "sample", "gauss",
            "normalvariate", "seed")


def _guard(f, name):
    main = threading.main_thread()

    def g(*a, **k):
        if threading.current_thread() is not main:
            raise AssertionError(f"random draw {name} in a loader thread")
        return f(*a, **k)
    return g


class _GuardedGenerator:
    """A numpy Generator whose every method checks the calling thread (the epoch permutation's generator)."""

    def __init__(self, r):
        self._r = r

    def __getattr__(self, name):
        return _guard(getattr(self._r, name), f"Generator.{name}")


def _guard_all(monkeypatch):
    real_default_rng = np.random.default_rng
    monkeypatch.setattr(np.random, "default_rng",
                        _guard(lambda *a, **k: _GuardedGenerator(real_default_rng(*a, **k)), "np.random.default_rng"))
    for n in NP_DRAWS:
        if hasattr(np.random, n):
            monkeypatch.setattr(np.random, n, _guard(getattr(np.random, n), f"np.random.{n}"))
    for n in TORCH_DRAWS:
        monkeypatch.setattr(torch, n, _guard(getattr(torch, n), f"torch.{n}"))
    for n in TENSOR_DRAWS:
        monkeypatch.setattr(torch.Tensor, n, _guard(getattr(torch.Tensor, n), f"Tensor.{n}"))
    monkeypatch.setattr(torch.nn.functional, "dropout", _guard(torch.nn.functional.dropout, "F.dropout"))
    for n in PY_DRAWS:
        monkeypatch.setattr(random, n, _guard(getattr(random, n), f"random.{n}"))


def _real_hxt(path_before):
    """The real batch builder (HXTensors.batch) on synthetic hourly data, as in tests/test_sonde_r3_review_fixes.py."""
    S, T, V = 3, 900, len(HX_VARS)
    r = np.random.default_rng(0)

    class FakeTen:
        variables = ["a", "b", "c"]
        data = SimpleNamespace(cube=SimpleNamespace(sites=["A", "B", "C"],
                                                    dates=pd.date_range("2015-01-01", periods=T, freq="D")))

        def batch(self, si, ti, use):
            n = len(si)
            return {"x_dyn": np.zeros((n, 365, 9 + 2), np.float32), "x_hourly": np.zeros((n, 336, 16), np.float32)}

    x = (10 + 2 * r.normal(size=(S, T * 24, V))).astype(np.float32)
    cm = np.full((S, V, 24, 12), 10.0, np.float32)
    hx = HXHourly(d0=pd.Timestamp("2015-01-01"), T=T, x=x, clim_mean=cm, clim_sd=np.full_like(cm, 2.0),
                  ref_end_day=np.array([[100] * V, [100] * V, [500] * V]), has=np.ones(S, bool))
    h = HXTensors(FakeTen(), hx, np.array([40.0, 41.0, 42.0]), np.array([-90.0, -91.0, -92.0]), {})
    from sentinel.models.sonde_v2.nwp import F_IDX
    prod = np.zeros((S, T, 7, 5), np.float32)
    prod[..., F_IDX["tmax_c"]], prod[..., F_IDX["tmin_c"]], prod[..., F_IDX["srad_wm2"]] = 20.0, 8.0, 200.0
    h.set_raw_product("train", prod)
    h.set_scale_floor((r.integers(0, S, 600), r.integers(200, T - 10, 600)))
    h.path_before = path_before
    return h


def test_no_random_draw_in_a_loader_thread(tmp_path, monkeypatch):
    h = _real_hxt(MF.PATH_BEFORE)                        # built before the guards (its fixture draws)
    _guard_all(monkeypatch)

    # 1. The guard is live: a draw planted in a loader job is caught, for each kind of stream.
    planted = [lambda j: np.random.default_rng(j).random(), lambda j: np.random.normal(), lambda j: torch.rand(1),
               lambda j: torch.zeros(3).bernoulli_(0.5), lambda j: torch.nn.functional.dropout(torch.ones(3), 0.5),
               lambda j: random.random()]
    for f in planted:
        with pytest.raises(AssertionError, match="in a loader thread"):
            list(TR.prefetch(f, range(6), 2))
        f(0)                                              # the same draw in the main thread is allowed

    # 2. A training run with background loading (2 threads, 6 batches per epoch, 2 epochs; an arm with dropout):
    #    the permutation, the initialisation and every dropout mask are drawn in the main thread.
    r = TR.train(_cfg("lstm_hourly", (2,), {"hidden": 8, "nwp_d": 8}, {}), RowHXT(0), FIT, ES, tmp_path / "g",
                 use="train", device="cpu", log=lambda m: None)
    assert r["status"] == "done" and r["epochs"] == EPOCHS

    # 3. The real loader job, HXTensors.batch (with the MF-LSTM target path), run in loader threads, draws nothing
    #    from any global stream: torch, numpy and Python states are unchanged.
    si, ti = np.repeat(np.arange(3), 8), np.tile(np.arange(300, 780, 60), 3)
    jobs = [np.arange(a, a + 4) for a in range(0, si.size, 4)]
    before = (torch.get_rng_state(), np.random.get_state(), random.getstate())
    out = list(TR.prefetch(lambda j: h.batch(si[j], ti[j], "train"), jobs, 2))
    after = (torch.get_rng_state(), np.random.get_state(), random.getstate())
    assert len(out) == len(jobs) == 6 and "yh_path" in out[0]
    assert torch.equal(before[0], after[0]) and _equal(list(before[1]), list(after[1])) and before[2] == after[2]
