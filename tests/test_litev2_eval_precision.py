# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The evaluation path of the v2 arms runs in fp32, a DenseNet comparator may be re-scored from its saved
checkpoints once, a training-loss spike is recorded, and a target the frozen scorer cannot score still gets a row
(lead ruling of 2026-11-12). Synthetic tensors and stubs only: no real row, checkpoint or registry row is read."""

from __future__ import annotations

import contextlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentinel.models.lite import runner as R
from sentinel.models.litev2 import fit as FT
from sentinel.models.litev2 import harness as H
from sentinel.models.litev2 import labels2b as L
from sentinel.models.litev2 import stamp

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "train" / "litev2_train.py"


def _script():
    spec = importlib.util.spec_from_file_location("litev2_train_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rows(n=24, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"uid": [f"u{i:03d}" for i in range(n)],
                       "water_body": [f"wb{i % 6}" for i in range(n)],
                       "site_class": "lake_reservoir", "naip_year": 2021})
    for t in L.TARGETS:
        df[f"y_{t}"] = rng.normal(size=n)
    return df


# ---------------------------------------------------------------------------------- fp32 evaluation
def test_evaluation_calls_the_forward_pass_without_amp(monkeypatch, tmp_path):
    """Every prediction of an evaluation is made with cfg['amp'] False — the fp16 autocast of the fitted
    configuration turned otherwise finite rows into inf on 17 validation chips (lead ruling 2026-11-12, item 1)."""
    T = _script()
    name, cfg = "P3a_densenet_lr3e-4", {"net": "densenet", "targets": list(L.TARGETS), "amp": True,
                                        "reduced": False, "use_anchor": False, "parity": False}
    ev = _rows()
    seen_amp, logged = [], []

    class Run:
        def metric(self, *a, **k):
            pass

        def note(self, *a, **k):
            pass

    for s in (0, 1, 2):
        (tmp_path / f"model_seed{s}.pt").write_bytes(b"x")
    monkeypatch.setattr("sentinel.core.registry.read_registry", lambda *a, **k: [])
    monkeypatch.setattr(T.R, "training_run", lambda *a, **k: contextlib.nullcontext(Run()))
    monkeypatch.setattr(T.R, "write_json", lambda *a, **k: None)
    monkeypatch.setattr(T, "eval_tensors", lambda cfg_, b, rd: (object(), ev))
    monkeypatch.setattr(T, "_load_model", lambda *a, **k: object())
    monkeypatch.setattr(T.FT, "predict", lambda model, cfg_, tens, device=None: (
        seen_amp.append(cfg_["amp"]),
        {"mu": np.zeros((len(ev), len(cfg["targets"]))), "sd": np.ones((len(ev), len(cfg["targets"])))})[1])
    monkeypatch.setattr(T.H, "score_block", lambda *a, **k: {"secchi": {"value": 1.0, "primary": "mdsa", "n": 5}})
    monkeypatch.setattr(T.H, "save_predictions", lambda *a, **k: None)
    monkeypatch.setattr(T.H, "log_block", lambda *a, **k: logged.append(k) or [])

    class Args:
        seeds, device, no_kd, rescore_fp32 = (0, 1, 2), "cpu", False, False

    T.stage_eval(Args(), cfg, name, tmp_path)
    assert seen_amp and set(seen_amp) == {False}, f"evaluation ran with amp {set(seen_amp)}"
    assert all(k["extra"]["precision"] == "fp32" for k in logged)
    assert cfg["amp"] is True, "the fitted configuration itself is not rewritten"


def test_the_script_has_no_amp_evaluation_call_left():
    src = SCRIPT.read_text()
    assert src.count('FT.predict(model, {**cfg, "amp": False}, tens') == 1
    assert "FT.predict(model, cfg, tens" not in src


# ---------------------------------------------------------------------------------- the re-score rule
def test_rescore_is_only_for_the_four_densenet_arms_and_only_once():
    T = _script()
    fp16 = [{"id": "a1", "extra": {"block": "national_val"}}]
    assert T.rescore_allowed("P3a_densenet_lr1e-4", True, fp16) is True
    assert T.rescore_allowed("P3b_densenet_parity_lr3e-4", True, []) is True
    assert T.rescore_allowed("S6_gbm_parity", False, []) is False
    for name in ("anchor_lite", "S6_gbm_parity", "A1"):
        with pytest.raises(SystemExit, match="DenseNet comparator arms only"):
            T.rescore_allowed(name, True, fp16)
    with pytest.raises(SystemExit, match="re-score is done once"):
        T.rescore_allowed("P3a_densenet_lr1e-4", True, [{"id": "b1", "extra": {"precision": "fp32"}}])
    with pytest.raises(SystemExit, match="evaluated once"):
        T.rescore_allowed("P3a_densenet_lr1e-4", False, fp16)


def test_rescore_refuses_to_refit(monkeypatch):
    T = _script()
    monkeypatch.setattr(stamp, "require_stamp", lambda *a, **k: None)
    with pytest.raises(SystemExit, match="there is no refit"):
        T.main(["--arm", "P3a_densenet", "--backbone-lr", "1e-4", "--stage", "both", "--rescore-fp32"])


def test_the_instability_record_counts_and_changes_nothing():
    T = _script()
    ev = _rows(12)
    preds = {t: np.zeros(12) for t in L.TARGETS}
    preds["secchi"][0] = 1500.0                      # past the range of 10**x
    preds["tss"][1] = 7.0                            # 10**7 units: absurd but it back-transforms
    preds["chla"][2] = np.inf
    before = {t: v.copy() for t, v in preds.items()}
    rep = T.instability_report(ev, preds, {"seed0": dict(preds)})   # per-seed predictions, not a raw mu array
    e = rep["ensemble"]
    assert e["rows"] == 12 and e["rows_non_finite"] == 1
    assert e["rows_above_1e4_units"] == 2 and e["rows_overflowing_the_back_transform"] == 1
    assert e["max_log10_prediction"] == pytest.approx(1500.0)
    assert e["water_bodies_affected"] == 3 and rep["per_seed"]["seed0"]["rows"] == 12
    assert set(rep["median_abs_delta_log10"]) == set(L.TARGETS)
    assert all(np.array_equal(before[t], preds[t], equal_nan=True) for t in preds), "a prediction was changed"


# ---------------------------------------------------------------------------------- training-loss events
def test_a_loss_spike_and_a_non_finite_epoch_loss_are_recorded():
    hist = [{"epoch": i + 1, "loss": 1.0} for i in range(5)]
    assert FT.loss_event({"epoch": 6, "loss": 1.2}, hist) is None
    ev = FT.loss_event({"epoch": 6, "loss": 30.7}, hist)
    assert ev["kind"] == "loss_spike" and ev["epoch"] == 6 and ev["factor"] == pytest.approx(30.7, rel=1e-3)
    assert FT.loss_event({"epoch": 7, "loss": float("nan")}, hist)["kind"] == "non_finite_loss"
    assert FT.loss_event({"epoch": 2, "loss": 50.0}, hist[:2]) is None, "no event before three finished epochs"
    assert FT.loss_event({"epoch": 6, "loss": 0.9}, [{"epoch": i, "loss": 0.01} for i in range(1, 5)]) is None


# ---------------------------------------------------------------------------------- unscorable targets
def test_a_target_the_frozen_scorer_cannot_score_still_gets_a_row(monkeypatch):
    """A non-finite primary metric must leave a record and must not hold the comparator gate open for ever."""
    scores = {"secchi": {"value": 42.0, "primary": "mdsa", "n": 100, "ci_low": 40.0, "ci_high": 44.0,
                         "n_groups": 20},
              "tss": {"value": float("inf"), "primary": "mdsa", "n": 80, "ci_low": float("nan"),
                      "ci_high": float("nan"), "n_groups": 15, "log_rmse": float("inf")}}
    rows = []
    monkeypatch.setattr(stamp, "require_stamp", lambda *a, **k: None)
    monkeypatch.setattr(R, "log_scores", lambda sc, **k: [{"id": "r1", "target": "secchi"}])
    monkeypatch.setattr("sentinel.core.registry.log_result", lambda **k: rows.append(k) or {"id": "r2", **k})
    out = H.log_block("national_val", "P3a_densenet_lr3e-4", scores, cfg={"net": "densenet"}, artifacts=[],
                      is_baseline=True, notes="n")
    assert [r["target"] for r in out] == ["secchi", "tss"]
    assert len(rows) == 1 and rows[0]["metric"] == "mdsa_not_finite" and rows[0]["value"] == 1.0
    assert rows[0]["extra"]["not_finite"] is True
    assert rows[0]["extra"]["not_finite_score"]["value"] is None, "non-finite floats are stored as null"
    assert "unscorable" in rows[0]["notes"]
    assert H._finite_only({"a": float("nan"), "b": [1.0, float("inf")], "c": 2.5}) == {"a": None, "b": [1.0, None],
                                                                                      "c": 2.5}


# ---------------------------------------------------------------- reduced arms (A4) in the instability record
def test_instability_report_takes_per_seed_predictions_for_a_reduced_arm():
    """A4 is the only arm with ``reduced: True``, and its ``prediction_dict`` adds a name — FNU scored through the
    NTU head — so its per-seed ``mu`` has four columns against five prediction keys. Every arm the suite exercised
    before had four names and four columns, which is why no test caught the IndexError that stopped
    ``litev2_A4_eval`` on 2026-11-12 at 10:24 EST: the caller re-derived the names from the prediction dict and
    indexed a four-column array with five of them. The report therefore takes per-seed *predictions*, already
    mapped through the arm's own cfg, and never re-derives them."""
    T = _script()
    ev = _rows(12)
    cfg = {"targets": ("secchi", "turbidity", "tss", "chla"), "reduced": True}
    mu = np.zeros((len(ev), 4))
    preds = T.FT.prediction_dict(cfg, mu)
    assert len(preds) == 5 and mu.shape[1] == 4, "the reduced-arm shape this test exists for"
    rep = T.instability_report(ev, preds, {f"seed{s}": T.FT.prediction_dict(cfg, mu) for s in (0, 1, 2)})
    assert rep["ensemble"]["rows"] == len(ev)
    assert set(rep["per_seed"]) == {"seed0", "seed1", "seed2"}
    assert all(v["rows"] == len(ev) and v["rows_non_finite"] == 0 for v in rep["per_seed"].values())
    with pytest.raises(IndexError):                       # the cause, pinned: five names against four columns
        T.FT.prediction_dict({"targets": list(preds)}, mu)
