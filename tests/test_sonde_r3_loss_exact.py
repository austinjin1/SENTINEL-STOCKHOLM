# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Entry 15 (lead conditions (a) and (b)): every arm's early-stopping loss is the exact masked mean over all rows.
- It is invariant to the inference batch size.
- It equals the loss computed on all rows in one pass.
Synthetic rows with missing targets; CPU."""

import numpy as np
import pytest
import torch

from sentinel.models.sonde_r3 import mf2lstm_ref as MF
from sentinel.models.sonde_r3 import padron as P
from sentinel.models.sonde_r3 import train_hx as TR
from sentinel.models.sonde_r3.hx_data import HX_VARS, N_FC_CH

N, NDYN, NSTAT, F2, NH, NHUC = 7, 9, 6, 10, 23, 24


class RowHXT:
    """Fixed synthetic rows: batch(si, ti) returns exactly the rows si, whatever the chunking."""

    def __init__(self, path_before: int, seed: int = 0):
        r = np.random.default_rng(seed)
        V = len(HX_VARS)
        yh = r.normal(size=(N, 5, V)).astype(np.float32)
        yh[r.random(yh.shape) < 0.3] = np.nan                           # 30 % missing targets, uneven over rows
        yh[0] = np.nan                                                    # a row with no target at all
        yd = r.normal(size=(N, 7, 9)).astype(np.float32)
        yd[r.random(yd.shape) < 0.4] = np.nan
        path = r.normal(size=(N, path_before + 72, V)).astype(np.float32)
        path[r.random(path.shape) < 0.3] = np.nan
        self.rows = {"x_dyn": r.normal(size=(N, 365, NDYN)).astype(np.float32),
                     "x_static": r.normal(size=(N, NSTAT)).astype(np.float32), "huc": r.integers(0, NHUC, N),
                     "nwp_x": [r.normal(size=(N, 7, F2)).astype(np.float32)], "nwp_m": [np.ones((N, 7), bool)],
                     "x_fdet": r.normal(size=(N, 7, 4)).astype(np.float32),
                     "x_hourly": r.normal(size=(N, 336, NH)).astype(np.float32), "has_hourly": np.ones(N, bool),
                     "fc_h": r.normal(size=(N, 72, N_FC_CH)).astype(np.float32), "yh": yh,
                     "ah": r.normal(size=(N, 5, V)).astype(np.float32), "yd": yd, "yh_path": path}

    def batch(self, si, ti, use="train"):
        return {k: ([x[si] for x in v] if isinstance(v, list) else v[si]) for k, v in self.rows.items()}


ARMS = [("sonde_hx", (0, 1, 2, 3, 4), {"hidden_d": 8, "hidden_h": 8, "hidden_f": 8, "nwp_d": 8}, 0),
        ("rnh_hourly", (0,), {"head": "cmal", "hidden": 8, "nwp_d": 8}, 0),
        ("rnh_hourly", (1,), {"head": "quantile", "hidden": 8, "nwp_d": 8}, 0),
        ("lstm_hourly", (2,), {"hidden": 8, "nwp_d": 8}, 0),
        ("padron_tft", (2,), P.CONFIGS["padron_tft"]["P1"]["model"], 0),
        ("padron_rnned", (2,), P.CONFIGS["padron_rnned"]["P1"]["model"], P.PATH_BEFORE),
        ("mf_lstm_nwp", (2,), MF.CONFIGS["M1"]["model"], MF.PATH_BEFORE)]


@pytest.mark.parametrize("arm,targets,kw,pb", ARMS, ids=[f"{a[0]}_{a[2].get('head', '')}" for a in ARMS])
def test_early_stopping_loss_is_exact_and_batch_invariant(arm, targets, kw, pb):
    h = RowHXT(pb)
    cfg = TR.HXTrainConfig(arm=arm, config="x", targets=targets, model_kw=kw)
    torch.manual_seed(0)
    m = TR.build_model(cfg, h.batch(np.arange(2), None), NHUC).eval()
    si, ti = np.arange(N), np.zeros(N, np.int64)
    one = TR.evaluate_loss(m, h, si, ti, cfg, "train", "cpu", bs=N)       # one pass over all rows
    m.eval()                                     # evaluate_loss hands the model back in train mode (for the loop)
    with torch.no_grad():
        bt = TR.to_torch(h.batch(si, ti), "cpu", cfg.targets)
        direct = float(TR.loss_fn(m, m(bt), bt, cfg))
    assert np.isfinite(one) and abs(one - direct) <= 1e-5 * max(1.0, abs(direct))
    for bs in (1, 2, 3):                                                  # invariant to the inference batch
        assert abs(TR.evaluate_loss(m, h, si, ti, cfg, "train", "cpu", bs=bs) - one) <= 1e-5 * max(1.0, abs(one))
