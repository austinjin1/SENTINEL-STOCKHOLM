# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Pre-fitted strongest simple baselines of the NEON look (sentinel/models/microbe/prefit_extra.py; round-3
deviations 02). SYNTHETIC designs only; files under tmp_path."""

import numpy as np
import pandas as pd
import pytest

from sentinel.models.microbe import archv2 as AV
from sentinel.models.microbe import prefit as PF
from sentinel.models.microbe import prefit_extra as PX
from sentinel.models.microbe import prefit_look as PLK
from sentinel.models.microbe import wa as WA
from sentinel.models.microbe.design import TARGET_NAMES
from sentinel.models.microbe.splits import Fold
from tests.microbe_synth import lodo_folds, make_design


@pytest.fixture(scope="module")
def synth():
    d, _ = make_design(seed=6, n_domains=4, sites_per_domain=2, per_site=8, n_units=50)
    tr, te = lodo_folds(d.samples)[0]
    return d, tr, te


def test_wapls_state_equals_wa_fit_predict(synth):
    d, tr, te = synth
    ref = WA.fit_predict("wa_pls", d, tr, te, targets=["log_turb", "ph"])
    st = PX.fit_extra("wa_pls", d, tr, targets=["log_turb", "ph"])
    np.testing.assert_allclose(PX.predict_extra(st, d, te).to_numpy(float), ref.to_numpy(float), rtol=0, atol=1e-12)
    assert st.meta["train_ids_sha256"] == PLK.ids_hashes(tr)[0]


@pytest.mark.parametrize("name,t", [("xgb_clr_context", "do"), ("ridge_clr", "log_so4"), ("xgb_v4clr_3000", "log_sc"),
                                    ("xgb_v4clr_context", "log_chla")])
def test_a_unit_on_its_own_target_equals_the_all_target_fit(synth, name, t):
    d, tr, te = synth
    full = PF.predict_state(PF.fit_state(name, d, tr, targets=list(TARGET_NAMES) + ["log_so4"], seed=1, n_jobs=1), d, te)
    own = PX.predict_extra(PX.fit_extra(name, d, tr, targets=[t], seed=1, n_jobs=1), d, te)
    np.testing.assert_array_equal(own[t].to_numpy(float), full[t].to_numpy(float))
    assert np.allclose(own[t], AV.fit_predict(name, d, tr, te, targets=[t], seed=1, n_jobs=1)[t], atol=1e-5)


def _fr(ssb_p, ssb_g=None):
    fr = {"model": {"name": "ens_ridge_v4clr+xgb_v4clr", "track": "lodo", "comparators": ["global_mean", "xgb_clr"],
                    "strongest_simple_baseline": {t: {"model": m} for t, m in ssb_p.items()}}}
    if ssb_g is not None:
        fr["model_geo"] = {"name": "xgb_v4mr", "track": "lodo",
                           "strongest_simple_baseline": {t: {"model": m} for t, m in ssb_g.items()}}
    return fr


def test_units_skip_descriptive_and_main_models_and_group_targets(monkeypatch):
    fr = _fr({"log_tn": "xgb_v4clr_mo", "log_doc": "tabpfn_v4clr", "log_no3": "tabpfn_clr", "log_tp": "ridge_v4clr",
              "log_sc": "xgb_v4clr_3000", "log_turb": "wa_pls", "do": "xgb_clr_context", "log_chla": "xgb_clr"},
             {"log_so4": "ridge_clr", "log_ca": "ridge_clr", "ph": "wa_pls"})
    monkeypatch.setattr(PX, "main_models", lambda fr, fam: ["ridge_v4clr", "xgb_v4clr", "global_mean", "xgb_clr"]
                        if fam == "P" else ["xgb_v4mr"])
    us = PX.extra_units(fr)
    p = {(u["route"], u["model"], u["seed"]) for u in us if u["family"] == "P"}
    assert ("timeout", "wa_pls", 0) in p and ("reserve", "xgb_v4clr_3000", 2) in p and ("timeout", "xgb_clr_context", 1) in p
    assert not any(u["model"] in ("xgb_v4clr_mo", "tabpfn_v4clr", "tabpfn_clr", "ridge_v4clr", "xgb_clr") for u in us)
    g = [u for u in us if u["family"] == "G"]
    assert {u["model"]: u["targets"] for u in g} == {"ridge_clr": ["log_so4", "log_ca"], "wa_pls": ["ph"]}
    assert all(u["params"] == ({"descriptors": False} if u["route"] == "reserve" else {}) for u in us)
    src = PX.baseline_source(fr, "P")
    assert src["log_doc"][0] == "descriptive" and src["log_tp"][0] == "main" and src["log_turb"][0] == "extra"
    with pytest.raises(PX.ExtraError):
        PX.extra_units(_fr({"log_sc": "ens_ridge_clr+xgb_clr"}))


def test_pinned_extra_states_load_only_at_their_pin_and_predict_over_folds(synth, tmp_path, monkeypatch):
    d, _, _ = synth
    from sentinel.core import paths

    monkeypatch.setattr(paths, "RUNS_ROOT", tmp_path)
    folds = [Fold(f"timeout|domain={g}", tr, te) for g, (tr, te) in zip(
        sorted(d.samples["domain_id"].astype(str).unique())[:2], lodo_folds(d.samples)[:2])]
    units = {}
    for f in folds:
        g = f.name.split("domain=")[1]
        for s in (0, 1, 2):
            st = PX.fit_extra("xgb_clr_context", d, f.train, targets=["do"], seed=s, n_jobs=1)
            rel = f"extra/P/timeout/domain={g}/xgb_clr_context__seed{s}.pkl"
            units[f"k{g}{s}"] = {"path": rel, "sha256": PF.save_state(st, tmp_path / "pre" / rel), "family": "P",
                                 "route": "timeout", "domain": g, "model": "xgb_clr_context", "seed": s}
    fr = {"prefit": {"dir": "pre"}}
    mean, frames = PX.predict_pinned_extra(fr, "P", "timeout", "xgb_clr_context", d, folds, {"P:timeout": {"units": units}})
    assert sorted(frames) == [0, 1, 2] and len(mean) == sum(len(f.test) for f in folds)
    e = next(iter(units.values()))
    with pytest.raises(PX.ExtraError):
        PX.load_extra(tmp_path / "pre" / e["path"], e["sha256"], name="xgb_clr_context", seed=e["seed"] + 1)
    with pytest.raises(PX.ExtraError):
        PX.load_extra(tmp_path / "pre" / e["path"], "0" * 64, name="xgb_clr_context", seed=e["seed"])


def test_ssb_compare_needs_both_units_and_a_positive_difference():
    rng = np.random.default_rng(0)
    n, k = 240, 12
    dom = pd.Series(np.repeat([f"D{i:02d}" for i in range(k)], n // k))
    site = pd.Series([f"{x}-{i % 4}" for i, x in enumerate(dom)])
    y = rng.normal(size=n)
    good = pd.Series(y + rng.normal(scale=0.2, size=n))
    bad = pd.Series(rng.normal(size=n))
    out = PX.ssb_compare({("timeout", "do"): (y, good, bad, dom, site), ("timeout", "ph"): (y, bad, good, dom, site)},
                         n_boot=300)
    assert out[("timeout", "do")]["holm_both"] and not out[("timeout", "ph")]["holm_both"]
