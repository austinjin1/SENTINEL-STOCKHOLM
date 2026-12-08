# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Tests of MF-LSTM-NWP: Hy2DL's own MF2LSTM behind the round-3 data interface (CPU; synthetic batches only)."""

import inspect
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from sentinel.models.sonde_r3 import mf2lstm_ref as M
from sentinel.models.sonde_r3 import train_hx as TR
from sentinel.models.sonde_r3.hx_data import HX_VARS, LEADS_H, N_FC_CH
from sentinel.models.sonde_r3.nets_hx import LEAD_STEPS

B, NDYN, NSTAT, F2, NH, NHUC = 4, 9, 6, 10, 16, 24
TARGET = 2                                                    # DO; the class is single-target
EXAMPLES = M.HY2DL_ROOT / "examples" / "configs"
AMENDMENT_SHA = "44681b83b0a2d6405c8da168f67bb40901e97ade9dd82543cb4c15520fba7b22"   # §14.1, mf2lstm.py


def _batch(n=B, seed=0):
    r = np.random.default_rng(seed)
    path = r.normal(size=(n, M.PATH_BEFORE + 72, len(HX_VARS))).astype(np.float32)
    path[r.random(path.shape) < 0.1] = np.nan                                   # missing hours
    return {"x_dyn": r.normal(size=(n, 365, NDYN)).astype(np.float32),
            "x_static": r.normal(size=(n, NSTAT)).astype(np.float32), "huc": r.integers(0, NHUC, n),
            "nwp_x": [r.normal(size=(n, 7, F2)).astype(np.float32)], "nwp_m": [np.ones((n, 7), bool)],
            "x_fdet": r.normal(size=(n, 7, 4)).astype(np.float32),
            "x_hourly": r.normal(size=(n, 336, NH)).astype(np.float16), "has_hourly": np.ones(n, bool),
            "fc_h": r.normal(size=(n, 72, N_FC_CH)).astype(np.float32),
            "yh": path[:, M.PATH_BEFORE + np.asarray(LEADS_H) - 1].copy(), "yh_path": path,
            "ah": r.normal(size=(n, 5, len(HX_VARS))).astype(np.float32),
            "yd": r.normal(size=(n, 7, 9)).astype(np.float32)}


def _bt(b):
    return TR.to_torch(b, "cpu", (TARGET,))


def _model(**kw):
    torch.manual_seed(0)
    return M.MF2LSTMRef(_batch(), NHUC, **kw)


def test_settings_are_hy2dls_own_example_configs():
    mf = yaml.safe_load((EXAMPLES / "mfLSTM_camels_us.yml").read_text())
    per_freq = yaml.safe_load((EXAMPLES / "mfLSTM_camels_us_ForcingsPerFreq.yml").read_text())
    cmal = yaml.safe_load((EXAMPLES / "camels_us_mdn_cmal.yml").read_text())
    assert mf["hidden_size"] == per_freq["hidden_size"] == M.DEFAULT_HIDDEN == 128
    assert M.CONFIGS == {"M1": {"model": {"hidden_size": 128}}, "M2": {"model": {"hidden_size": 256}}}
    c = M.hy2dl_config(NDYN, NH, 22, NSTAT, NHUC, 128)
    assert c["custom_seq_processing"] == mf["custom_seq_processing"] == {
        "1D": {"n_steps": M.N_DAILY, "freq_factor": 24}, "1h": {"n_steps": M.N_HOURLY, "freq_factor": 1}}
    assert c["seq_length_hindcast"] == mf["seq_length"] == 8760
    assert c["custom_seq_processing_flag"] is mf["custom_seq_processing_flag"] is True
    assert (c["dropout_rate"], c["initial_forget_bias"]) == (mf["dropout_rate"], mf["initial_forget_bias"])
    assert c["dynamic_embedding"]["hiddens"] == per_freq["dynamic_embedding"]["hiddens"] == [10]
    keys = ("head", "distribution", "num_mixture_components", "loss")
    assert {k: c[k] for k in keys} == {k: cmal[k] for k in keys} == {
        "head": "mdn", "distribution": "laplacian", "num_mixture_components": 3, "loss": "nll"}
    assert M.PATH_BEFORE == 337 and c["predict_last_n"] == c["seq_length_forecast"] == 72


def test_wraps_the_pinned_hy2dl_class_unchanged():
    assert M.file_sha256(M.MF2LSTM_FILE) == AMENDMENT_SHA == M.MF2LSTM_SHA256
    assert M.clone_head() == M.HY2DL_COMMIT
    lib = M.library()
    from hy2dl.evaluation.registry import registry
    from hy2dl.modelzoo.head import MDN
    from hy2dl.modelzoo.mf2lstm import MF2LSTM
    from hy2dl.training.loss import NLL
    from hy2dl.utils.distributions import AsymmetricLaplaceMixture

    assert lib.MF2LSTM is MF2LSTM
    assert Path(inspect.getsourcefile(MF2LSTM)).resolve() == M.MF2LSTM_FILE.resolve()
    m = _model()
    assert type(m.net) is MF2LSTM                                  # the class itself, not a subclass
    assert isinstance(m.net.head, MDN) and isinstance(m.net.head.distribution, AsymmetricLaplaceMixture)
    assert m.net.head.num_mixture_components == 3 and isinstance(m.hy2dl_loss, NLL)
    assert m.net.lstm.hidden_size == 128 and m.net.ar_teacher_forcing and m.net.predict_last_n == 72
    assert m.net.lstm.input_size == 10 + 1 + NSTAT + NHUC          # embedding + frequency flag + statics
    assert _model(**M.CONFIGS["M2"]["model"]).net.lstm.hidden_size == 256
    # Config's metric check ran against Hy2DL's own registry
    assert {"nse", "nll", "crps"} <= set(registry.get_available(forecast_mode=True, probabilistic=True))
    rec = m.record()
    assert rec["commit"] == rec["clone_head"] == M.HY2DL_COMMIT and rec["mf2lstm_sha256"] == AMENDMENT_SHA


def test_teacher_forcing_noise_is_hy2dls_sigmoid_profile():
    f = M.library().add_noise_ar                                     # BaseDataset._add_noise_ar, from the clone
    x = torch.randn(3, 72, 1)
    torch.manual_seed(5)
    got = f(None, x)
    torch.manual_seed(5)
    eps = torch.randn_like(x)
    k = torch.arange(1, 73, dtype=torch.float32).view(1, -1, 1)
    torch.testing.assert_close(got, x + x * eps * 0.2 / (1 + torch.exp(-(k - 6))))


def test_hy2dl_sample_alignment():
    m = _model().eval()
    bt = _bt(_batch())
    path = bt["yh_path"][..., 0]                                     # hours (ti + 1)·24 − 337 … (ti + 1)·24 + 71
    s = m.hy2dl_sample(bt)
    daily = torch.stack([s["x_d_1D"][k] for k in M.names("d", NDYN)], -1)
    assert daily.shape == (B, 351, NDYN) and torch.equal(daily, bt["x_dyn"][:, :351])    # rows d − 364 … d − 14
    hourly = torch.stack([s["x_d_1h"][k] for k in M.names("h", NH)], -1)
    assert torch.equal(hourly, bt["x_hourly"])
    # hindcast hour j is hour (ti + 1)·24 − 336 + j; its target group holds the previous hour: path index j
    torch.testing.assert_close(s["x_d_1h"][M.AR_VAR], path[:, :336], equal_nan=True)
    fc = torch.stack([s["x_d_fc"][k] for k in M.names("f", N_FC_CH + F2 + 4)], -1)
    for k in (0, 23, 24, 71):                                        # decoder hour k reads lead day k // 24
        assert torch.equal(fc[:, k, :N_FC_CH], bt["fc_h"][:, k])
        assert torch.equal(fc[:, k, N_FC_CH:N_FC_CH + F2], bt["nwp_x"][0][:, k // 24])
        assert torch.equal(fc[:, k, N_FC_CH + F2:], bt["x_fdet"][:, k // 24])
    assert torch.equal(s["x_s"][:, :NSTAT], bt["x_static"])
    assert torch.equal(s["x_s"][:, NSTAT:].argmax(-1), bt["huc"]) and torch.all(s["x_s"][:, NSTAT:].sum(-1) == 1)
    ar = s["x_d_fc"][M.AR_VAR]                                       # evaluation: the last hindcast hour only
    torch.testing.assert_close(ar[:, 0], path[:, 336], equal_nan=True)
    assert torch.isnan(ar[:, 1:]).all()
    m.train()                                                        # training: observed target, Hy2DL's noise
    torch.manual_seed(1)
    ar_tf = m.hy2dl_sample(bt)["x_d_fc"][M.AR_VAR]
    torch.manual_seed(1)
    expected = M.library().add_noise_ar(None, path[:, 336:408, None])[..., 0]
    torch.testing.assert_close(ar_tf, expected, equal_nan=True)
    assert torch.equal(torch.isnan(ar_tf), torch.isnan(path[:, 336:408]))


def test_eval_shapes_and_monotone_quantiles_that_invert_the_mixture_cdf():
    m = _model().eval()
    with torch.no_grad():
        out = m(_bt(_batch()))
    assert out["y_hat"].shape == (B, 72, 1) and out["weights"].shape == (B, 72, 3, 1)
    assert set(out["params"]) == {"loc", "scale", "kappa"}
    q = m.own_quantiles(out)
    assert q.shape == (B, 5, 1, 19) and torch.isfinite(q).all() and torch.all(q.diff(dim=-1) >= 0)
    par = {k: v[:, LEAD_STEPS] for k, v in out["params"].items()}
    for j, tau in enumerate(M.TAUS.tolist()):
        c = m.net.head.distribution.calc_cdf(params=par, weights=out["weights"][:, LEAD_STEPS], x=q[..., j])
        torch.testing.assert_close(c, torch.full_like(c, tau), atol=1e-4, rtol=0)


def test_own_loss_is_hy2dl_nll_over_the_72_hours_and_backpropagates():
    m = _model().train()
    bt = _bt(_batch())
    out = m(bt)
    loss = m.own_loss(out, bt)
    y = bt["yh_path"][:, M.PATH_BEFORE:]                             # forecast hours 1 … 72
    ok = torch.isfinite(y)
    lp = m.net.head.distribution.calc_logpdf(params=out["params"], weights=out["weights"], x=torch.nan_to_num(y))
    torch.testing.assert_close(loss, -lp[ok].mean())
    torch.testing.assert_close(y[:, [h - 1 for h in LEADS_H]], bt["yh"], equal_nan=True)   # the leads are in it
    loss.backward()
    grads = {n: p.grad for n, p in m.named_parameters()}
    assert all(g is not None and torch.isfinite(g).all() for g in grads.values())
    assert grads["net.lstm.weight_ih_l0"].abs().sum() > 0
    b0 = _batch()
    b0["yh_path"][:] = np.nan                                        # no target anywhere: loss 0, finite
    bt0 = _bt(b0)
    l0 = m.own_loss(m(bt0), bt0)
    assert torch.isfinite(l0) and float(l0) == 0.0


def test_inference_never_reads_forecast_hour_targets_but_training_does():
    m = _model()
    b0 = _batch(seed=3)
    b1 = _batch(seed=3)
    b1["yh_path"][:, M.PATH_BEFORE:] = 5.0                           # every forecast-hour target changed
    b1["yh"][:] = 5.0
    b2 = _batch(seed=3)
    b2["yh_path"][:, M.PATH_BEFORE - 1] = 3.0                        # the last hindcast hour (forecast step 0)
    b3 = _batch(seed=3)
    b3["yh_path"][:, :M.PATH_BEFORE - 1] += 1.0                      # the hourly hindcast's target group
    m.eval()
    with torch.no_grad():
        o0, o1, o2, o3 = (m(_bt(b)) for b in (b0, b1, b2, b3))
    assert torch.equal(o0["y_hat"], o1["y_hat"]) and torch.equal(o0["weights"], o1["weights"])
    assert all(torch.equal(o0["params"][k], o1["params"][k]) for k in o0["params"])
    assert not torch.allclose(o0["y_hat"][:, 0], o2["y_hat"][:, 0])  # the latest observation is assimilated
    assert not torch.allclose(o0["y_hat"], o3["y_hat"])
    m.train()
    outs = []
    for b in (b0, b1):
        torch.manual_seed(7)                                         # same dropout masks and noise draws
        outs.append(m(_bt(b))["y_hat"])
    assert not torch.allclose(outs[0], outs[1])                      # teacher forcing reads them


def test_eval_is_causal_in_the_forecast_forcing():
    m = _model().eval()
    b0, b1 = _batch(seed=4), _batch(seed=4)
    b1["fc_h"][:, 6:] = b1["fc_h"][:, 6:] * 5 + 2                    # forcing after lead 6 h only
    with torch.no_grad():
        q0, q1 = (m.own_quantiles(m(_bt(b))) for b in (b0, b1))
    torch.testing.assert_close(q0[:, 0], q1[:, 0], atol=1e-6, rtol=0)   # lead 6 h ignores later hours
    assert not torch.allclose(q0[:, 1], q1[:, 1])


def test_hy2dl_plain_tensor_attributes_follow_the_module():
    m = _model(hidden_size=8).to("meta")
    assert m.net.emb_hc.flag_info["flag"].is_meta and m.net.emb_fc.flag_info["flag"].is_meta
    assert m.hy2dl_loss.target_weights.is_meta and next(m.parameters()).is_meta


def test_interface_errors():
    m = _model(hidden_size=8).eval()
    b = _batch()
    del b["yh_path"]
    with pytest.raises(KeyError, match="path_before"):
        m(_bt(b))
    with pytest.raises(ValueError):
        m(TR.to_torch(_batch(), "cpu", (0, 1)))                      # two targets
    b = _batch()
    b["yh_path"] = b["yh_path"][:, 1:]
    with pytest.raises(ValueError):
        m(_bt(b))                                                    # one hindcast hour short


class _St:
    n_huc = NHUC


class _Ten:
    st = _St()


class FakeHXT:
    ten = _Ten()
    path_before = M.PATH_BEFORE

    def batch(self, si, ti, use="train"):
        return _batch(len(si), seed=int(si[0]) if len(si) else 0)


def test_shared_loop_trains_and_predicts(tmp_path):
    with pytest.raises(ValueError):                                   # single target only
        TR.build_model(TR.HXTrainConfig(arm="mf_lstm_nwp", config="M1", targets=(0, 1)), _batch(), NHUC)
    cfg = TR.HXTrainConfig(arm="mf_lstm_nwp", config="M1", targets=(TARGET,), model_kw=M.CONFIGS["M1"]["model"],
                           batch=4, epoch_rows=8, max_epochs=2, patience=2, es_max_samples=8)
    fit, es = (np.arange(16), np.zeros(16, np.int64)), (np.arange(16, 24), np.zeros(8, np.int64))
    r = TR.train(cfg, FakeHXT(), fit, es, tmp_path / "m1", use="train", device="cpu", log=lambda m: None)
    assert r["status"] == "done" and r["epochs"] == 2 and np.isfinite(r["best"])
    p = TR.predict(cfg, FakeHXT(), tmp_path / "m1", np.arange(3), np.zeros(3, np.int64), use="real", device="cpu")
    assert p["qh"].shape == (3, 5, 1, 19) and np.isfinite(p["qh"]).all() and np.all(np.diff(p["qh"], axis=-1) >= 0)
