# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Tests of the comparator re-implemented after Padrón et al. 2025 (CPU; synthetic batches; no real data)."""

import numpy as np
import pandas as pd
import pytest
import torch

from sentinel.models.sonde_r3 import padron as P
from sentinel.models.sonde_r3 import train_hx as TR
from sentinel.models.sonde_r3.hx_data import HX_VARS, LEADS_H, N_FC_CH
from sentinel.models.sonde_r3.nets_hx import LEAD_STEPS

B, NDYN, NSTAT, F2, NH, NHUC, VD = 4, 12, 6, 10, 16, 24, 3           # x_dyn = 3·VD per-variable + 3 other channels
TARGET = 0                                                          # water temperature, the paper's target


def _batch(n=B, seed=0):
    r = np.random.default_rng(seed)
    b = {"x_dyn": r.normal(size=(n, 365, NDYN)).astype(np.float32),
         "x_static": r.normal(size=(n, NSTAT)).astype(np.float32), "huc": r.integers(0, NHUC, n),
         "nwp_x": [r.normal(size=(n, 7, F2)).astype(np.float32)], "nwp_m": [np.ones((n, 7), bool)],
         "x_fdet": r.normal(size=(n, 7, 4)).astype(np.float32),
         "x_hourly": r.normal(size=(n, 336, NH)).astype(np.float16), "has_hourly": np.ones(n, bool),
         "fc_h": r.normal(size=(n, 72, N_FC_CH)).astype(np.float32),
         "yh": r.normal(size=(n, 5, len(HX_VARS))).astype(np.float32),
         "ah": r.normal(size=(n, 5, len(HX_VARS))).astype(np.float32),
         "yd": r.normal(size=(n, 7, 9)).astype(np.float32), "v_daily": np.asarray(VD)}
    # the target path in the yh standardisation (HXTensors.target_path): 336 hindcast hours, then leads 1 … 72 h
    path = r.normal(size=(n, P.PATH_BEFORE + 72, len(HX_VARS))).astype(np.float32)
    path[r.random(path.shape) < 0.1] = np.nan                                        # missing hours
    b["yh_path"], b["yh"] = path, path[:, P.PATH_BEFORE + np.asarray(LEADS_H) - 1].copy()
    return b


def _bt(b, target=TARGET):
    return TR.to_torch(b, "cpu", (target,))


def _tft():
    torch.manual_seed(0)
    return P.PadronTFT(*P.n_inputs(_batch()), NHUC, **P.CONFIGS["padron_tft"]["P1"]["model"]).eval()


def _rnned(layers=1):
    torch.manual_seed(0)
    kw = dict(P.CONFIGS["padron_rnned"]["P1"]["model"], rnn_layers=layers)
    return P.PadronRNNED(*P.n_inputs(_batch()), NHUC, **kw).eval()


def _ffill_ref(p: np.ndarray) -> np.ndarray:
    """Reference forward fill per row; 0 before the first finite value."""
    out = np.zeros_like(p)
    for i in range(p.shape[0]):
        last = 0.0
        for t in range(p.shape[1]):
            if np.isfinite(p[i, t]):
                last = p[i, t]
            out[i, t] = last
    return out


def test_table_s2_and_schedules_are_the_papers():
    t, r = P.CONFIGS["padron_tft"], P.CONFIGS["padron_rnned"]
    assert t["P1"]["model"] == {"hidden_size": 60, "hidden_continuous_size": 12, "lstm_layers": 2,
                                "attention_head_size": 1, "dropout": 0.222}
    assert t["P1"]["train"]["lr"] == 0.0033 and t["P1"]["train"]["clip"] == 0.204
    assert r["P1"]["model"] == {"hidden_size": 116, "rnn_layers": 1, "dropout": 0.276}
    assert r["P1"]["train"]["clip"] == 0.144
    for arm in (t, r):                                                   # R2: the paper's recipe for both points
        for pk in ("P1", "P2"):
            tr = arm[pk]["train"]
            assert (tr["batch"], tr["epoch_rows"], tr["max_epochs"], tr["patience"]) == (64, 1920, 200, 60)
            assert tr["es_issue_rule"] == "paper15_wy2023" and tr["es_max_samples"] is None   # S4-1
            assert tr["optimizer"] == "adam" and not tr["amp"]
    assert t["P2"]["model"] == {**t["P1"]["model"], "hidden_size": 128, "hidden_continuous_size": 32,
                                "attention_head_size": 4}                # Table S2 top capacity
    assert r["P2"]["model"] == {**r["P1"]["model"], "hidden_size": 128, "rnn_layers": 4}
    assert t["P1"]["train"]["micro_batch"] is None and t["P2"]["train"]["micro_batch"] * 2 == 64   # largest fit
    for pk in ("P1", "P2"):                                              # lead 2026-12-08: TFT loads synchronously
        assert TR.HXTrainConfig(arm="padron_tft", config=pk, **t[pk]["train"]).loader_threads == 0
        assert TR.HXTrainConfig(arm="padron_rnned", config=pk, **r[pk]["train"]).loader_threads == 2
    assert len(P.TAUS) == 19 and P.TAUS[9] == 0.5


def test_interface_alignment():
    b = _batch()
    enc, dec, st, huc = P.interface(_bt(b))
    assert enc.shape == (B, 336, NH + NDYN) and dec.shape == (B, 72, N_FC_CH + F2 + 4)      # no narrowing (R2)
    assert st.shape == (B, NSTAT)
    for j in (0, 23, 24, 335):                                   # hour j of the window is day 365 − 14 + j // 24
        assert torch.allclose(enc[:, j, NH:], torch.as_tensor(b["x_dyn"][:, 365 - 14 + j // 24]))   # every channel
    for k in (0, 23, 24, 71):                                    # decoder hour k (lead k + 1) is lead day k // 24
        assert torch.allclose(dec[:, k, N_FC_CH:N_FC_CH + F2], torch.as_tensor(b["nwp_x"][0][:, k // 24]))


def test_tft_is_the_library_class_with_19_sorted_quantiles():
    _, TFT, _ = P.library()
    m = _tft()
    assert isinstance(m.tft, TFT)
    q = m(_bt(_batch()))["qh"]
    assert q.shape == (B, 5, 1, 19) and torch.all(q.diff(dim=-1) >= 0)


def test_tft_uses_the_hindcast_and_is_causal_in_the_decoder():
    m = _tft()
    b0, b1, b2 = _batch(seed=1), _batch(seed=1), _batch(seed=1)
    b1["x_hourly"] = (b1["x_hourly"].astype(np.float32) * 3 + 1).astype(np.float16)
    b2["fc_h"][:, 6:] = b2["fc_h"][:, 6:] * 5 + 2                   # forcing after lead 6 h only
    q0, q1, q2 = (m(_bt(b))["qh"] for b in (b0, b1, b2))
    assert not torch.allclose(q0, q1)
    assert torch.allclose(q0[:, 0], q2[:, 0], atol=1e-5)            # lead 6 h ignores later hours
    assert not torch.allclose(q0[:, 1], q2[:, 1])


# ----------------------------------------------------------------------------------------------------- RNNED

def test_rnned_is_the_library_recurrent_network_with_table_s2():
    import pytorch_forecasting
    RN, MAE, TorchNormalizer = P.rnn_library()
    assert pytorch_forecasting.__version__ == P.PF_VERSION == "1.8.0"
    assert str(P.NH_SITE) in pytorch_forecasting.__file__
    m = _rnned()
    assert isinstance(m.net, RN) and type(m.net) is RN                # the class itself: no subclass, no override
    lstm, hp = m.net.rnn, m.net.hparams
    assert isinstance(lstm, torch.nn.LSTM) and hp.cell_type == "LSTM"
    assert (lstm.hidden_size, lstm.num_layers, lstm.dropout) == (116, 1, 0.0)    # dropout acts between layers only
    assert hp.dropout == 0.276 and _rnned(2).net.rnn.dropout == 0.276
    assert type(m.net.loss) is MAE and m.net.output_projector.out_features == 1  # the class default loss
    assert isinstance(m.net.output_transformer, TorchNormalizer) and m.net.output_transformer.method == "identity"
    # variable mapping: the same covariates in both periods, the target in the encoder only (the class asserts it)
    n_enc, n_dec, n_stat = P.n_inputs(_batch())
    known = m.enc_names + m.dec_names
    assert (len(m.enc_names), len(m.dec_names), len(m.stat_names)) == (n_enc, n_dec, n_stat)
    assert hp.time_varying_reals_decoder == known and hp.time_varying_reals_encoder == known + [P.TARGET_NAME]
    assert hp.x_reals == m.stat_names + known + [P.TARGET_NAME] and hp.static_categoricals == ["huc"]
    assert m.net.target_positions.tolist() == [n_stat + n_enc + n_dec] and m.net.lagged_target_positions == {}
    assert lstm.input_size == n_stat + n_enc + n_dec + 1 + P.embedding_size(NHUC)


def test_paper_rnned_configuration_has_the_papers_parameter_count():
    RN, _, _ = P.rnn_library()
    r = P.TABLE_S2["rnned"]
    cov = [f"c{i:02d}" for i in range(12)]                             # 13 real inputs: the target and 12 others
    kw = {"cell_type": "LSTM", "hidden_size": r["hidden_size"], "rnn_layers": r["rnn_layers"],
          "dropout": r["dropout"], "target": "y", "time_varying_reals_encoder": cov + ["y"],
          "time_varying_reals_decoder": cov, "x_reals": cov + ["y"]}
    net = RN(**kw)
    n = sum(p.numel() for p in net.parameters())
    assert net.rnn.input_size == 13 and n == 4 * 116 * (13 + 116) + 8 * 116 + (116 + 1) == 60_901
    assert round(n, -2) == 60_900                                      # Sect. 3.1
    _, _, QuantileLoss = P.library()
    with pytest.raises(AssertionError, match="QuantileLoss does not work"):     # "QL is not supported"
        RN(**kw, loss=QuantileLoss(quantiles=P.TAUS), output_size=19)


def test_rnned_optimiser_and_lr_are_the_library_defaults():
    m = _rnned()
    hp = m.net.hparams
    assert (hp.optimizer, hp.learning_rate, hp.weight_decay) == ("adam", 1e-3, 0.0)
    assert {k: hp[k] for k in P.RNN_LIBRARY_DEFAULTS} == P.RNN_LIBRARY_DEFAULTS
    for c in ("P1", "P2"):
        t = P.CONFIGS["padron_rnned"][c]["train"]
        assert (t["optimizer"], t["lr"], t["weight_decay"]) == (hp.optimizer, hp.learning_rate, hp.weight_decay)
        assert t["clip"] == 0.144 and not t["amp"]
    cfg = m.net.configure_optimizers()
    opt, sch = cfg["optimizer"], cfg["lr_scheduler"]["scheduler"]
    assert type(opt) is torch.optim.Adam and (opt.defaults["lr"], opt.defaults["weight_decay"]) == (1e-3, 0.0)
    assert sch.patience == 1000 > P.PAPER_SCHEDULE["max_epochs"]       # the default plateau rule cannot fire


def test_rnned_library_input_alignment_and_missing_targets():
    m = _rnned()
    b = _batch(seed=5)
    b["yh_path"][:, :3, TARGET] = np.nan                               # leading gap: 0
    b["yh_path"][:, 99, TARGET] = 7.0
    b["yh_path"][:, 100:110, TARGET] = np.nan                          # gap: the last finite value, hour 99
    bt = _bt(b)
    enc, dec, st, _ = P.interface(bt)
    path = bt["yh_path"][..., 0]
    ns, ne, nd = m.n_static, m.n_enc, m.n_dec
    for training in (False, True):
        m.train(training)
        x = m.library_input(bt)
        ec, dc = x["encoder_cont"], x["decoder_cont"]
        assert ec.shape == (B, 336, ns + ne + nd + 1) and dc.shape == (B, 72, ns + ne + nd + 1)
        assert torch.equal(ec[..., :ns], st[:, None].expand(-1, 336, -1)) and torch.equal(ec[..., ns:ns + ne], enc)
        assert torch.equal(dc[..., :ns], st[:, None].expand(-1, 72, -1)) and torch.equal(dc[..., ns + ne:-1], dec)
        assert torch.all(ec[..., ns + ne:-1] == 0) and torch.all(dc[..., ns:ns + ne] == 0)     # zero padding
        y = ec[..., -1]                                                  # encoder hour j reads yh_path index j
        torch.testing.assert_close(y, torch.as_tensor(_ffill_ref(path[:, :336].numpy())), rtol=0, atol=0)
        assert torch.all(y[:, :3] == 0) and torch.all(y[:, 100:110] == 7.0)
        assert torch.equal(x["target_scale"], torch.tensor([[0.0, 1.0]]).repeat(B, 1))
        assert torch.all(x["encoder_lengths"] == 336) and torch.all(x["decoder_lengths"] == 72)
        assert torch.equal(x["encoder_cat"][..., 0], bt["huc"][:, None].expand(-1, 336))
        if training:                                                     # teacher forcing: leads 1 … 72 h, filled
            ref = _ffill_ref(path.numpy())[:, 336:]
            torch.testing.assert_close(dc[..., -1], torch.as_tensor(ref), rtol=0, atol=0)
        else:                                                            # evaluation: no forecast-hour target passed
            assert torch.isnan(dc[..., -1]).all()
    # the five scored leads of yh are inside the path (decoder steps LEAD_STEPS)
    torch.testing.assert_close(path[:, 336 + np.asarray(LEAD_STEPS)], bt["yh"][..., 0], equal_nan=True)


def test_rnned_teacher_forcing_in_training_autoregressive_at_eval():
    m = _rnned()
    b0 = _batch(seed=3)
    b1 = _batch(seed=3)
    b1["yh_path"][:, P.PATH_BEFORE:] = 5.0                             # every forecast-hour target changed
    b1["yh"][:] = 5.0
    b2 = _batch(seed=3)
    b2["yh_path"][:, P.PATH_BEFORE + 10, TARGET] = 9.0                 # the lead-11 h target only
    b3 = _batch(seed=3)
    b3["yh_path"][:, P.PATH_BEFORE - 1, TARGET] = 3.0                  # the last hindcast hour
    b4 = _batch(seed=3)
    b4["yh_path"][:, :P.PATH_BEFORE - 1, TARGET] += 1.0                # the earlier hindcast hours
    b5 = _batch(seed=3)
    b5["x_hourly"][:, 0] += 3                                          # the covariates of encoder hour 0 only
    m.eval()
    with torch.no_grad():
        e0, e1, e3, e4, e5 = (m(_bt(b))["prediction"] for b in (b0, b1, b3, b4, b5))
    assert e0.shape == (B, 72, 1) and torch.isfinite(e0).all()
    assert torch.equal(e0, e1)                                         # evaluation never reads forecast-hour targets
    assert not torch.allclose(e0[:, 0], e3[:, 0])                      # the latest observation is the first input
    assert not torch.allclose(e0, e4)                                  # the encoder reads the target's past
    assert torch.equal(e0, e5)                                         # the class's lag shift drops hour 0
    m.train()
    with torch.no_grad():
        t0, t1, t2 = (m(_bt(b))["prediction"] for b in (b0, b1, b2))
    assert torch.equal(t0[:, 0], t1[:, 0]) and not torch.allclose(t0[:, 1:], t1[:, 1:])   # teacher forcing
    assert torch.equal(t0[:, :11], t2[:, :11]) and not torch.allclose(t0[:, 11], t2[:, 11])  # one-hour lag
    # the class itself ignores its decoder target column at evaluation (it overwrites it with its predictions)
    m.eval()
    with torch.no_grad():
        x = m.library_input(_bt(b0))
        x2 = dict(x, decoder_cont=x["decoder_cont"].clone())
        x2["decoder_cont"][..., -1] = 4.0
        assert torch.equal(m.net(x)["prediction"], m.net(x2)["prediction"])


def test_rnned_matches_an_independent_unroll_of_its_own_weights():
    """Training = one LSTM over the shifted encoder, then the teacher-forced decoder; evaluation = the same cell fed
    its own predictions (the source behaviour documented in the module docstring)."""
    m = _rnned()
    net, bt = m.net, _bt(_batch(seed=6))
    lstm = lambda z, h=None: torch.nn.LSTM.forward(net.rnn, z, h)      # the plain cell, without the class's packing
    with torch.no_grad():
        for training in (True, False):
            m.train(training)
            x = m.library_input(bt)
            tp = x["encoder_cont"].shape[-1] - 1                         # the target column (last real)
            emb = lambda c: net.embeddings(c)["huc"]
            ein = torch.cat([x["encoder_cont"], emb(x["encoder_cat"])], -1)
            ein[:, 1:, tp] = x["encoder_cont"][:, :-1, tp]
            _, hc = lstm(ein[:, 1:])
            din = torch.cat([x["decoder_cont"], emb(x["decoder_cat"])], -1)
            if training:
                din[:, 1:, tp] = x["decoder_cont"][:, :-1, tp]
                din[:, 0, tp] = x["encoder_cont"][:, -1, tp]
                ref = net.output_projector(lstm(din, hc)[0])
            else:
                prev, outs = x["encoder_cont"][:, -1, tp], []
                for k in range(72):
                    z = din[:, k:k + 1].clone()
                    z[:, 0, tp] = prev
                    o, hc = lstm(z, hc)
                    outs.append(net.output_projector(o[:, 0]))
                    prev = outs[-1][:, 0]
                ref = torch.stack(outs, 1)
            torch.testing.assert_close(m(bt)["prediction"], ref, rtol=1e-5, atol=1e-6)


def test_rnned_eval_is_causal_in_the_forcing():
    m = _rnned()
    b0, b2 = _batch(seed=2), _batch(seed=2)
    b2["fc_h"][:, 6:] = b2["fc_h"][:, 6:] * 5 + 2                    # forcing after lead 6 h only
    with torch.no_grad():
        q0, q2 = (m.own_point(m(_bt(b))) for b in (b0, b2))
    assert q0.shape == (B, 5, 1)
    torch.testing.assert_close(q0[:, 0], q2[:, 0], atol=1e-6, rtol=0)   # lead 6 h ignores later hours
    assert not torch.allclose(q0[:, 1], q2[:, 1])


def test_rnned_own_loss_is_the_library_mae_and_backpropagates():
    _, MAE, _ = P.rnn_library()
    m = _rnned().train()
    b = _batch(seed=7)
    full = dict(b, yh_path=np.nan_to_num(b["yh_path"]))
    bf = _bt(full)
    out = m(bf)
    torch.testing.assert_close(m.own_loss(out, bf), MAE()(out["prediction"], bf["yh_path"][:, P.PATH_BEFORE:, 0]))
    bt = _bt(b)                                                          # 10 % missing hours
    out = m(bt)
    loss = m.own_loss(out, bt)
    y = bt["yh_path"][:, P.PATH_BEFORE:, 0]
    ok = torch.isfinite(y)
    assert 0 < int(ok.sum()) < ok.numel()
    torch.testing.assert_close(loss, (out["prediction"][..., 0] - y).abs()[ok].mean())
    loss.backward()
    grads = {n: p.grad for n, p in m.named_parameters()}
    assert all(g is not None and torch.isfinite(g).all() for g in grads.values())
    assert grads["net.rnn.weight_ih_l0"].abs().sum() > 0
    b0 = _batch()
    b0["yh_path"][:] = np.nan                                            # no target anywhere: loss 0, finite
    bt0 = _bt(b0)
    l0 = m.own_loss(m(bt0), bt0)
    assert torch.isfinite(l0) and float(l0) == 0.0


def test_rnned_is_point_only():                                      # R3 / rulings 02 S2-2
    m = _rnned()
    assert m.point_only is True and not hasattr(m, "own_quantiles")    # no quantiles to feed a CRPS by mistake
    bt = _bt(_batch(seed=8))
    with torch.no_grad():
        out = m(bt)
    assert torch.equal(m.own_point(out), out["prediction"][:, LEAD_STEPS])


def test_rnned_needs_the_target_path():
    m = _rnned()
    b = _batch()
    del b["yh_path"]
    with pytest.raises(KeyError, match="path_before"):
        m(_bt(b))
    b = _batch()
    b["yh_path"] = b["yh_path"][:, 1:]
    with pytest.raises(ValueError):
        m(_bt(b))                                                        # one encoder hour short
    with pytest.raises(ValueError):
        m(TR.to_torch(_batch(), "cpu", (0, 1)))                          # two targets
    b, bl = _batch(), _batch()
    bl["yh_path"] = np.concatenate([np.full_like(bl["yh_path"][:, :5], 9.0), bl["yh_path"]], 1)
    with torch.no_grad():                                                # a longer path: its last 336 + 72 hours
        assert torch.equal(m(_bt(b))["prediction"], m(_bt(bl))["prediction"])


class _St:
    n_huc = NHUC


class _Ten:
    st = _St()


class FakeHXT:
    ten = _Ten()
    path_before = P.PATH_BEFORE
    dates = pd.date_range("2015-01-04", periods=40, freq="D")       # index 0 is on the paper's calendar

    def batch(self, si, ti, use="train"):
        return _batch(len(si), seed=int(si[0]) if len(si) else 0)


@pytest.mark.parametrize("arm", ["padron_tft", "padron_rnned"])
def test_shared_loop_trains_and_predicts(tmp_path, arm):
    spec = P.CONFIGS[arm]["P1"]
    train = dict(spec["train"], batch=4, epoch_rows=8, max_epochs=2, patience=2, eval_batch=4,
                 micro_batch=2 if arm == "padron_tft" else None)      # micro-batches: the TFT only (L1)
    cfg = TR.HXTrainConfig(arm=arm, config="P1", targets=(2,), model_kw=spec["model"], **train)
    fit, es = (np.arange(16), np.zeros(16, np.int64)), (np.arange(16, 24), np.zeros(8, np.int64))
    r = TR.train(cfg, FakeHXT(), fit, es, tmp_path / arm, use="train", device="cpu", log=lambda m: None)
    assert r["status"] == "done" and r["epochs"] == 2 and np.isfinite(r["best"])
    p = TR.predict(cfg, FakeHXT(), tmp_path / arm, np.arange(3), np.zeros(3, np.int64), use="real", device="cpu")
    if arm == "padron_rnned":                                           # point only (R3)
        assert set(p) == {"point"} and p["point"].shape == (3, 5, 1) and np.isfinite(p["point"]).all()
    else:
        assert p["qh"].shape == (3, 5, 1, 19) and np.isfinite(p["qh"]).all()
        assert np.all(np.diff(p["qh"], axis=-1) >= 0)
    with pytest.raises(ValueError):
        TR.build_model(TR.HXTrainConfig(arm=arm, config="P1", targets=(0, 1)), _batch(), NHUC)


def test_paper_validation_calendar():                                   # R2: 23 issue dates per year
    from sentinel.models.sonde_r3.train_hx import paper15
    for year in (2019, 2020):                                           # a common and a leap year
        d = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
        on = d[paper15(d)]
        assert on.size == 23 and on[0] == pd.Timestamp(f"{year}-01-04") and on[-1] <= pd.Timestamp(f"{year}-11-30")
        assert (np.diff(on.values).astype("timedelta64[D]").astype(int) == 15).all()


def test_stage2_length_is_the_shared_proportion():                      # entry-11 re-check N3
    hx = TR.HXTrainConfig(arm="sonde_hx", config="C1")
    assert P.SHARED_STAGES == {"max_epochs": hx.max_epochs, "patience": hx.patience,
                               "stage2_max_epochs": hx.stage2_max_epochs, "stage2_patience": hx.stage2_patience}
    assert (P.PAPER_SCHEDULE["stage2_max_epochs"], P.PAPER_SCHEDULE["stage2_patience"]) == (67, 45)
    assert abs(67 / 200 - 10 / 30) < 0.01 and 45 / 60 == 3 / 4


def test_s3_2_keeps_the_better_stage(tmp_path, monkeypatch):             # rulings 03 S3-2 / re-check N3
    spec = P.CONFIGS["padron_tft"]["P1"]
    cfg = TR.HXTrainConfig(arm="padron_tft", config="P1", targets=(2,), model_kw=spec["model"],
                           **dict(spec["train"], eval_batch=4, es_issue_rule="paper15"))   # FakeHXT dates: 2015
    m = TR.build_model(cfg, _batch(), NHUC)
    for st in ("stage1", "stage2"):
        (tmp_path / st).mkdir()
        torch.save(m.state_dict(), tmp_path / st / "best.pt")
    es = (np.arange(8), np.arange(8, dtype=np.int64))                  # issue days 0-7: only day 0 is on the calendar
    for losses, want in (([0.9, 0.7], "stage2"), ([0.6, 0.8], "stage1"), ([0.5, 0.5], "stage1")):
        it = iter(losses)
        monkeypatch.setattr(TR, "evaluate_loss", lambda *a, **k: next(it))
        out = TR.select_stage(cfg, FakeHXT(), es, {"stage1": tmp_path / "stage1" / "best.pt",
                                                   "stage2": tmp_path / "stage2" / "best.pt"}, device="cpu",
                              log=lambda s: None)
        assert out["chosen"] == want and out["use"] == "real" and out["n_es_rows"] == 1   # the paper's calendar rows


def test_micro_batches_give_the_full_batch_gradient():                  # entry-11 re-check L1
    spec = P.CONFIGS["padron_tft"]["P1"]
    torch.manual_seed(0)
    cfg_full = TR.HXTrainConfig(arm="padron_tft", config="P1", targets=(2,), model_kw=spec["model"],
                                **dict(spec["train"], micro_batch=None))
    m = TR.build_model(cfg_full, _batch(), NHUC).eval()                 # eval: no dropout, so gradients are exact
    b = _batch(n=4, seed=9)
    b["yh"][0, :, 2] = np.nan                                           # row 0: no target; row 1: one lead only
    b["yh"][1, 1:, 2] = np.nan
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    def grads(nps, cfg):
        m.zero_grad(set_to_none=True)
        TR.accumulate(m, nps, cfg, "cpu", scaler, False)
        return [p.grad.clone() for p in m.parameters() if p.grad is not None]
    full = grads([b], cfg_full)
    halves = [{k: (v[:2] if isinstance(v, np.ndarray) and v.ndim and v.shape[0] == 4 else
                   [x[:2] for x in v] if isinstance(v, list) else v) for k, v in b.items()},
              {k: (v[2:] if isinstance(v, np.ndarray) and v.ndim and v.shape[0] == 4 else
                   [x[2:] for x in v] if isinstance(v, list) else v) for k, v in b.items()}]
    cfg_mb = TR.HXTrainConfig(arm="padron_tft", config="P1", targets=(2,), model_kw=spec["model"],
                              **dict(spec["train"], micro_batch=2))
    acc = grads(halves, cfg_mb)
    assert len(full) == len(acc) and all(torch.allclose(a, f, atol=1e-6, rtol=1e-4) for a, f in zip(acc, full))


def test_micro_batches_are_exact_for_an_own_loss_model():               # entry 15 (generalises L1 to every arm)
    spec = P.CONFIGS["padron_rnned"]["P1"]
    cfg = TR.HXTrainConfig(arm="padron_rnned", config="P1", targets=(2,), model_kw=spec["model"],
                           **dict(spec["train"], micro_batch=2))
    torch.manual_seed(0)
    m = TR.build_model(cfg, _batch(), NHUC).eval()
    b = _batch(n=4, seed=11)
    b["yh_path"][0, P.PATH_BEFORE:] = np.nan                           # row 0: no target hour at all
    b["yh_path"][1, P.PATH_BEFORE + 10:] = np.nan                     # row 1: 10 target hours only
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    def grads(nps):
        m.zero_grad(set_to_none=True)
        TR.accumulate(m, nps, cfg, "cpu", scaler, False)
        return [p.grad.clone() for p in m.parameters() if p.grad is not None]

    def half(sl):
        return {k: (v[sl] if isinstance(v, np.ndarray) and v.ndim and v.shape[0] == 4 else
                    [x[sl] for x in v] if isinstance(v, list) else v) for k, v in b.items()}
    full, acc = grads([b]), grads([half(slice(0, 2)), half(slice(2, 4))])
    assert all(torch.allclose(a, f, atol=1e-6, rtol=1e-4) for a, f in zip(acc, full))


def test_wy2023_validation_calendar():                                  # rulings 04 S4-1
    from sentinel.models.sonde_r3.train_hx import ES_RULES
    d = pd.date_range("2021-10-01", "2024-09-30", freq="D")           # WY2022 … WY2024
    on = d[ES_RULES["paper15_wy2023"](d)]
    assert on.size == 23 and on.min() >= pd.Timestamp("2022-10-01") and on.max() <= pd.Timestamp("2023-09-30")
    assert (on[:5] == pd.to_datetime(["2022-10-01", "2022-10-16", "2022-10-31", "2022-11-15", "2022-11-30"])).all()
    assert on[5] == pd.Timestamp("2023-01-04") and on[-1] == pd.Timestamp("2023-09-16")
