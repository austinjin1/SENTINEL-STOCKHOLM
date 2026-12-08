# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Tests of the round-3 networks and training loop on synthetic batches (CPU; no real data)."""

import numpy as np
import torch

from sentinel.models.sonde_r3 import nets_hx as N
from sentinel.models.sonde_r3 import train_hx as TR
from sentinel.models.sonde_r3.hx_data import HX_VARS, N_FC_CH

B, C, NDYN, NSTAT, F2, NH = 6, 365, 20, 11, 10, 12


def _batch(n=B, seed=0):
    r = np.random.default_rng(seed)
    yh = r.normal(size=(n, 5, len(HX_VARS))).astype(np.float32)
    yh[0, 0, 0] = np.nan
    return {"x_dyn": r.normal(size=(n, C, NDYN)).astype(np.float32),
            "x_static": r.normal(size=(n, NSTAT)).astype(np.float32), "huc": r.integers(0, 24, n),
            "nwp_x": [r.normal(size=(n, 7, F2)).astype(np.float32)], "nwp_m": [np.ones((n, 7), bool)],
            "x_fdet": r.normal(size=(n, 7, 4)).astype(np.float32),
            "x_hourly": r.normal(size=(n, 336, NH)).astype(np.float16), "has_hourly": np.ones(n, bool),
            "fc_h": r.normal(size=(n, 72, N_FC_CH)).astype(np.float32), "yh": yh,
            "ah": r.normal(size=(n, 5, len(HX_VARS))).astype(np.float32),
            "yd": r.normal(size=(n, 7, 9)).astype(np.float32)}


class _St:
    n_huc = 24


class _Ten:
    st = _St()


class FakeHXT:
    ten = _Ten()

    def batch(self, si, ti, use="pp"):
        return _batch(len(si), seed=int(si[0]) if len(si) else 0)


def _hx(**kw):
    torch.manual_seed(0)
    return N.SondeHX(NDYN, NSTAT, 24, [F2], NH, len(HX_VARS), 3, hidden_d=16, hidden_h=8, hidden_f=8, nwp_d=8, **kw)


def _bt(b):
    return TR.to_torch(b, "cpu", tuple(range(len(HX_VARS))))


def test_sonde_hx_shapes_monotone_and_daily_order():
    m = _hx().eval()
    out = m(_bt(_batch()))
    assert out["qh"].shape == (B, 5, len(HX_VARS), 19) and out["qd"].shape == (B, 7, 9, 19)
    assert torch.all(out["qh"].diff(dim=-1) >= -1e-6)
    qd = out["qd"]
    for j in range(3):
        assert torch.all(qd[:, :, 3 * j + 1] <= qd[:, :, 3 * j] + 1e-5)
        assert torch.all(qd[:, :, 3 * j + 2] >= qd[:, :, 3 * j] - 1e-5)


def test_ablations_switch_inputs_off():
    b1, b2 = _batch(seed=1), _batch(seed=1)
    b2["nwp_x"] = [b2["nwp_x"][0] * 5 + 3]
    from sentinel.models.sonde_r3.hx_data import FC_NWP_CHANNELS
    nwp_ch = list(FC_NWP_CHANNELS)
    b2["fc_h"][..., nwp_ch] = b2["fc_h"][..., nwp_ch] * 5 + 3          # forecast fields and flag only (F6)
    m4 = _hx(use_nwp=False).eval()
    assert torch.allclose(m4(_bt(b1))["qh"], m4(_bt(b2))["qh"])          # A4 ignores the forecasts
    m_full = _hx().eval()
    assert not torch.allclose(m_full(_bt(b1))["qh"], m_full(_bt(b2))["qh"])
    b3 = _batch(seed=1)
    b3["x_hourly"] = (b3["x_hourly"].astype(np.float32) * 3 + 1).astype(np.float16)
    m1 = _hx(hourly_hindcast=False).eval()
    assert torch.allclose(m1(_bt(b1))["qh"], m1(_bt(b3))["qh"])          # A1 ignores the hourly hindcast
    m2 = _hx(hourly_decoder=False).eval()
    assert m2(_bt(b1))["qh"].shape == (B, 5, len(HX_VARS), 19)           # A2 runs


def test_references_shapes():
    torch.manual_seed(0)
    r1 = N.RNHHourly(NDYN, NSTAT, 24, [F2], hidden=8, nwp_d=8, head="cmal").eval()
    out = r1(TR.to_torch(_batch(), "cpu", (0,)))
    assert set(out) == {"qh_par"} and out["qh_par"]["mu"].shape[:3] == (B, 5, 1)
    r2 = N.RNHHourly(NDYN, NSTAT, 24, [F2], hidden=8, nwp_d=8, head="quantile").eval()
    assert r2(TR.to_torch(_batch(), "cpu", (0,)))["qh"].shape == (B, 5, 1, 19)
    l1 = N.LSTMHourly(NDYN, NSTAT, 24, NH, [F2], hidden=8, nwp_d=8).eval()
    assert l1(TR.to_torch(_batch(), "cpu", (2,)))["qh"].shape == (B, 5, 1, 19)


def test_train_resume_budget_and_predict(tmp_path):
    hxt = FakeHXT()
    fit = (np.arange(40), np.zeros(40, np.int64))
    es = (np.arange(40, 50), np.zeros(10, np.int64))
    cfg = TR.HXTrainConfig(arm="sonde_hx", config="C1", batch=8, max_epochs=2, patience=2, epoch_rows=16,
                           model_kw={"hidden_d": 16, "hidden_h": 8, "hidden_f": 8, "nwp_d": 8})
    r = TR.train(cfg, hxt, fit, es, tmp_path / "c1", use="pp", device="cpu", max_minutes=30, log=lambda m: None)
    assert r["status"] == "done" and (tmp_path / "c1" / "best.pt").exists() and r["epochs"] == 2
    assert TR.train(cfg, hxt, fit, es, tmp_path / "c1", use="pp", device="cpu", log=lambda m: None)["status"] == "done"
    rb = TR.train(cfg, hxt, fit, es, tmp_path / "c1b", use="pp", device="cpu", max_minutes=0.0, log=lambda m: None)
    assert rb["status"] in ("budget", "done")
    p = TR.predict(cfg, hxt, tmp_path / "c1", np.arange(5), np.zeros(5, np.int64), use="fc", device="cpu")
    assert p["qh"].shape == (5, 5, len(HX_VARS), 19) and p["qd"].shape == (5, 7, 9, 19)


def test_task_weights_reweight_the_targets():
    from sentinel.models.sonde_v2.nets import pinball
    b = _bt(_batch())
    m = _hx().eval()
    out = m(b)
    only0 = (1.0,) + (0.0,) * (len(HX_VARS) - 1)                    # the stamped pinball is a weighted mean
    cfg = TR.HXTrainConfig(arm="sonde_hx", config="C1", daily_weight=0.0, task_weights=only0)
    assert torch.isclose(TR.loss_fn(m, out, b, cfg), pinball(out["qh"][:, :, :1], b["yh"][..., :1]), rtol=1e-5)
    uni = TR.HXTrainConfig(arm="sonde_hx", config="C1", daily_weight=0.0, task_weights=(3.0,) * len(HX_VARS))
    assert torch.isclose(TR.loss_fn(m, out, b, uni),
                         TR.loss_fn(m, out, b, TR.HXTrainConfig(arm="sonde_hx", config="C1", daily_weight=0.0)))
    assert TR.HXTrainConfig(arm="sonde_hx", config="C1").epoch_rows == 800 * 256


def test_single_target_slices_daily_columns():
    b = TR.to_torch(_batch(), "cpu", (2,))                               # DO only (PRIMARY index 2)
    assert b["yh"].shape[-1] == 1 and b["yd"].shape[-1] == 3


def test_rnh_hands_off_from_h_and_c():                               # review F3
    torch.manual_seed(0)
    r = N.RNHHourly(NDYN, NSTAT, 24, [F2], hidden=8, nwp_d=8, head="quantile").eval()
    assert r.handoff.in_features == 16 and r.handoff.out_features == 16
    b = TR.to_torch(_batch(), "cpu", (0,))
    h, c, _ = r.hind(b, return_cell=True)
    h0, c0 = r.handoff(torch.cat([h, c], -1)).chunk(2, -1)
    h0b, c0b = r.handoff(torch.cat([h, c + 1.0], -1)).chunk(2, -1)
    assert not torch.allclose(h0, h0b) and not torch.allclose(c0, c0b)      # c_T reaches the forecast LSTM


def test_lstm_hourly_reads_the_daily_context():                      # review F4
    torch.manual_seed(0)
    cfg = TR.HXTrainConfig(arm="lstm_hourly", config="L1", targets=(2,), model_kw={"hidden": 8, "nwp_d": 8})
    m = TR.build_model(cfg, _batch(), 24).eval()
    b1, b2 = _batch(seed=4), _batch(seed=4)
    b2["x_dyn"][:, -14:] = b2["x_dyn"][:, -14:] * 3 + 1
    q1 = m(TR.to_torch(b1, "cpu", (2,)))["qh"]
    q2 = m(TR.to_torch(b2, "cpu", (2,)))["qh"]
    assert not torch.allclose(q1, q2)


def test_a4_keeps_the_clock_channels():                              # review F6
    FC_NWP_CHANNELS = (0, 1, 2, 7)                                    # T_air, SW, P, availability
    m4 = _hx(use_nwp=False).eval()
    b1, b2, b3 = _batch(seed=5), _batch(seed=5), _batch(seed=5)
    clock = [c for c in range(N_FC_CH) if c not in FC_NWP_CHANNELS]
    b2["fc_h"][..., clock] = b2["fc_h"][..., clock] * 3 + 1           # hour of day, elevation, lead, day length
    b3["fc_h"][..., list(FC_NWP_CHANNELS)] = b3["fc_h"][..., list(FC_NWP_CHANNELS)] * 3 + 1
    q1, q2, q3 = (m4(_bt(b))["qh"] for b in (b1, b2, b3))
    assert not torch.allclose(q1, q2)                                 # A4 still sees the clock
    assert torch.allclose(q1, q3)                                     # and never the forecast fields
