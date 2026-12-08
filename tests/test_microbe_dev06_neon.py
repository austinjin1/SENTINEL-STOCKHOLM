# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Deviations 06 on the NEON side (lead rulings D6-2, D6-3).
- The look's descriptive list `("log_tn",)` and its baseline plan live in `seed_rule.py`. `prefit_extra.py` is
  untouched.
- Extra units whose targets change are superseded: re-fitted, checked against the archived state (bitwise or
  within the stamped B-4 bound), and archived.
SYNTHETIC designs and states only; files under tmp_path."""

import importlib.util
import sys
from pathlib import Path

import pytest

from sentinel.models.microbe import prefit_extra as PX
from sentinel.models.microbe import seed_rule as SR
from tests.microbe_synth import lodo_folds, make_design

REPO = Path(__file__).resolve().parents[1]
SSB = {"log_tn": "xgb_v4clr_mo", "log_doc": "xgb_v4clr_context", "log_no3": "xgb_v4clr_context",
       "log_tp": "ridge_v4clr", "log_sc": "xgb_v4clr_3000", "log_turb": "wa_pls", "do": "xgb_clr_context",
       "log_chla": "xgb_v4clr_context"}                       # the regenerated candidate's baselines (row 7288aa7bf8bf)


def _script():
    sys.path.insert(0, str(REPO / "scripts" / "eval"))
    spec = importlib.util.spec_from_file_location("microbe_prefit_extra_t", REPO / "scripts/eval/microbe_prefit_extra.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def synth():
    d, _ = make_design(seed=6, n_domains=4, sites_per_domain=2, per_site=8, n_units=50)
    tr, te = lodo_folds(d.samples)[0]
    return d, tr, te


def test_d6_the_looks_plan_lives_in_seed_rule_with_log_tn_alone_descriptive(monkeypatch):
    """Failing before the change: there was no plan in seed_rule, and log_doc and log_no3 were descriptive."""
    fr = {"model": {"name": "ens_ridge_v4clr+xgb_v4clr", "track": "lodo", "comparators": ["global_mean", "xgb_clr"],
                    "strongest_simple_baseline": {t: {"model": m} for t, m in SSB.items()}}}
    monkeypatch.setattr(PX, "main_models", lambda fr, fam: ["ridge_v4clr", "xgb_v4clr", "global_mean", "xgb_clr"])
    assert SR.DESCRIPTIVE == ("log_tn",)
    ctx = {(u["route"], u["seed"]): u["targets"] for u in SR.extra_units(fr) if u["model"] == "xgb_v4clr_context"}
    assert ctx == {(r, s): ["log_doc", "log_no3", "log_chla"] for r in ("timeout", "reserve") for s in (0, 1, 2)}
    src = SR.baseline_source(fr, "P")
    assert src["log_tn"][0] == "descriptive" and src["log_doc"] == ("extra", "xgb_v4clr_context")
    assert src["log_no3"] == ("extra", "xgb_v4clr_context") and src["log_tp"][0] == "main"
    # prefit_extra.py is untouched: its own plan (no longer the look's) still has log_chla alone
    assert [u["targets"] for u in PX.extra_units(fr) if u["model"] == "xgb_v4clr_context"][0] == ["log_chla"]


def test_d6_a_refit_holding_more_targets_reproduces_the_archived_one(synth):
    """D6-2: the re-fitted unit's log_chla equals the archived unit's, bitwise here (XGB fits each target alone);
    a different state is refused."""
    XP = _script()
    d, tr, te = synth
    old = PX.fit_extra("xgb_v4clr_context", d, tr, targets=["log_chla"], seed=0, n_jobs=1)
    new = PX.fit_extra("xgb_v4clr_context", d, tr, targets=["log_doc", "log_no3", "log_chla"], seed=0, n_jobs=1)
    ok = XP.compare_with_superseded(old, new, d, te, ["log_chla"])
    assert ok["ok"] and ok["bitwise"] and ok["max_abs"] == 0.0
    other = PX.fit_extra("xgb_v4clr_context", d, tr, targets=["log_chla"], seed=1, n_jobs=1)
    assert not XP.compare_with_superseded(old, other, d, te, ["log_chla"])["ok"]


def test_d6_archive_keeps_the_old_state_and_records_the_supersession(tmp_path, monkeypatch):
    XP = _script()
    monkeypatch.setattr(XP.MP, "OUT", tmp_path)
    rel = "extra/P/timeout/domain=D01/xgb_v4clr_context__seed0.pkl"
    (tmp_path / rel).parent.mkdir(parents=True)
    (tmp_path / rel).write_bytes(b"old state")
    man = {"units": {"k": {"path": rel, "sha256": "s" * 64, "targets": ["log_chla"]}}}
    rec = XP.archive(man, "k", "deviations 06 (D6-2)", {"ok": True, "bitwise": True}, "20261208T220000Z")
    assert "k" not in man["units"] and man["superseded"]["k"][0]["reason"] == "deviations 06 (D6-2)"
    assert not (tmp_path / rel).exists() and (tmp_path / rec["archived_path"]).read_bytes() == b"old state"
    (tmp_path / rel).write_bytes(b"second")
    man["units"]["k"] = {"path": rel, "sha256": "t" * 64, "targets": ["log_chla"]}
    with pytest.raises(SystemExit, match="archived once"):
        XP.archive(man, "k", "again", {}, "20261208T220000Z")
