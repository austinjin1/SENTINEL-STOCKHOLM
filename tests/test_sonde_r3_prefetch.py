# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Entry 17 (rulings 05 S5-2): background batch loading is bitwise-identical to synchronous loading.
At fixed seeds, the test compares two epochs' batches, losses and parameters for every kind of arm. Each epoch has
6 steps, more than the look-ahead of 2 × 2 threads, so the loader refills during training, and the second epoch
draws its own permutation (entry 19; the entry-17 re-check's note 1). The arms:
- the multi-term SONDE-HX loss;
- a CMAL head;
- an own loss (the RNN-ED);
- micro-batches (the TFT).
It also compares prediction. CPU; synthetic rows."""

import copy

import numpy as np
import pytest
import torch

from sentinel.models.sonde_r3 import padron as P
from sentinel.models.sonde_r3 import train_hx as TR
from sentinel.models.sonde_r3.hx_data import HX_VARS, N_FC_CH

N, NDYN, NSTAT, F2, NH, NHUC = 40, 9, 6, 10, 23, 24


class RowHXT:
    """Fixed synthetic rows; batch(si, ti) returns exactly rows si (a deterministic function of the rows)."""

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
        import pandas as pd
        self.dates = pd.date_range("2015-01-04", periods=40, freq="D")

    def batch(self, si, ti, use="train"):
        return {k: ([x[si] for x in v] if isinstance(v, list) else v[si]) for k, v in self.rows.items()}


ARMS = [("sonde_hx", (0, 1, 2, 3, 4), {"hidden_d": 8, "hidden_h": 8, "hidden_f": 8, "nwp_d": 8}, 0, {}),
        ("rnh_hourly", (0,), {"head": "cmal", "hidden": 8, "nwp_d": 8}, 0, {}),
        ("padron_rnned", (2,), P.CONFIGS["padron_rnned"]["P1"]["model"], P.PATH_BEFORE, {}),
        ("padron_tft", (0,), P.CONFIGS["padron_tft"]["P1"]["model"], 0, {"micro_batch": 2})]


def _run(arm, targets, kw, pb, extra, threads, tmp):
    h = RowHXT(pb)
    seen = []
    orig = TR.accumulate

    def spy(model, nps, cfg, device, scaler, amp):
        seen.append(copy.deepcopy(nps))
        return orig(model, nps, cfg, device, scaler, amp)
    TR.accumulate = spy
    try:
        cfg = TR.HXTrainConfig(arm=arm, config="x", targets=targets, model_kw=kw, batch=4, epoch_rows=24,
                               max_epochs=2, patience=2, es_max_samples=None, eval_batch=3, loader_threads=threads,
                               **extra)
        fit, es = (np.arange(32), np.zeros(32, np.int64)), (np.arange(32, 40), np.zeros(8, np.int64))
        r = TR.train(cfg, h, fit, es, tmp, use="train", device="cpu", log=lambda m: None)
        p = TR.predict(cfg, h, tmp, np.arange(N), np.zeros(N, np.int64), use="train", device="cpu")
    finally:
        TR.accumulate = orig
    return seen, r, torch.load(tmp / "last.pt")["model"], p


@pytest.mark.parametrize("arm,targets,kw,pb,extra", ARMS, ids=[a[0] for a in ARMS])
def test_background_loading_is_bitwise_identical(tmp_path, arm, targets, kw, pb, extra):
    a = _run(arm, targets, kw, pb, extra, 0, tmp_path / "sync")
    b = _run(arm, targets, kw, pb, extra, 2, tmp_path / "bg")
    sa, sb = a[0], b[0]
    assert len(sa) == len(sb) == 12                                     # 2 epochs × (24 rows / batch 4)
    for na, nb in zip(sa, sb):                                          # the same batches, in order
        assert len(na) == len(nb)
        for da, db in zip(na, nb):
            for k in da:
                va, vb = da[k], db[k]
                if isinstance(va, list):
                    assert all(np.array_equal(x, y, equal_nan=True) for x, y in zip(va, vb))
                else:
                    assert np.array_equal(va, vb, equal_nan=True)
    ha, hb = a[1]["history"], b[1]["history"]
    assert [(e["train"], e["es"]) for e in ha] == [(e["train"], e["es"]) for e in hb]   # losses, exactly
    assert set(a[2]) == set(b[2]) and all(torch.equal(a[2][k], b[2][k]) for k in a[2])   # parameters, bitwise
    for k in a[3]:                                                       # predictions, bitwise
        assert np.array_equal(a[3][k], b[3][k], equal_nan=True)
