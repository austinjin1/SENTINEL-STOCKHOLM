# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Pre-freeze review F-1 and G-1 (docs/preregistration/reviews/microbe_neon_freeze_review_20261215.md; lead ruling
option a). The H-M3 Holm is keyed by reference ROLE over the 16 stamped hypotheses (microbe_protocol.md:255-259),
with m FIXED (16 for H-M3, 8 for H-GEO); the B4 seed rule likewise. Every test fails on NEON pin 52334f124db3."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentinel.models.microbe import evaluate as E
from sentinel.models.microbe import seed_rule as SR
from sentinel.models.microbe.design import TARGET_NAMES

REPO = Path(__file__).resolve().parents[1]
FAMILY = [f"{r}|{t}" for r in ("timeout", "reserve") for t in TARGET_NAMES]


def _fin():
    spec = importlib.util.spec_from_file_location("microbe_final_f1", REPO / "scripts/eval/microbe_final.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _frozen():
    """pass_refs as the candidate writer builds them: one model per role, the model varying by target."""
    tier0 = {t: {"model": "context_ridge" if i % 2 else "global_mean"} for i, t in enumerate(TARGET_NAMES)}
    refs = {t: [tier0[t]["model"], "rf_clr_tuned" if i % 3 else "rf_clr",
                "xgb_clr_tuned" if t in ("log_doc", "log_sc") else "xgb_clr", "ens_ridge_clr+xgb_clr"]
            for i, t in enumerate(TARGET_NAMES)}
    return {"model": {"name": "cand", "pass_refs": refs}}, tier0


def test_f1_every_target_gets_one_model_per_role():
    FIN = _fin()
    fr, tier0 = _frozen()
    roles = FIN.hm3_roles(fr, tier0)
    assert all(set(r) == {"tier0", "rf_genus", "xgb_genus", "fusion"} for r in roles.values())
    assert roles["log_doc"]["xgb_genus"] == "xgb_clr_tuned" and roles["do"]["xgb_genus"] == "xgb_clr"
    with pytest.raises(ValueError, match="two references in role"):
        FIN.hm3_roles({"model": {"pass_refs": {t: ["xgb_clr", "xgb_clr_tuned"] for t in TARGET_NAMES}}}, tier0)


def test_f1_the_xgb_role_is_one_family_of_16_not_a_family_of_4():
    """The review's case: log_doc and log_sc take ``xgb_clr_tuned``. Grouped by NAME that family held 4 hypotheses
    (threshold 0.05/4 = 0.0125), so p = 0.01 was rejected; over the role's 16 (threshold 0.05/16) it is not."""
    from sentinel.eval.bootstrap import holm_bonferroni

    FIN = _fin()
    p = {k: (0.01 if k.split("|")[1] in ("log_doc", "log_sc") else 0.5) for k in FAMILY}
    by_name = holm_bonferroni({k: v for k, v in p.items() if k.split("|")[1] in ("log_doc", "log_sc")})
    assert all(by_name.values())                                          # the old, anti-conservative family
    rej, filled = FIN.holm_fixed(p, FAMILY)
    assert not any(rej.values()) and filled == []


def test_g1_m_stays_16_and_a_missing_hypothesis_is_not_rejected():
    FIN = _fin()
    p = {"timeout|log_sc": 0.003, "reserve|log_sc": 0.004, "timeout|do": float("nan")}
    rej, filled = FIN.holm_fixed(p, FAMILY)
    assert rej["timeout|log_sc"] is True                                  # 0.003 <= 0.05/16
    assert rej["reserve|log_sc"] is False                                 # 0.004 > 0.05/15
    assert len(rej) == 16 and len(filled) == 14 and "timeout|do" in filled and rej["timeout|do"] is False


def test_g1_b4_holds_its_family_fixed(monkeypatch):
    """B4 with ``family_keys``: one tested hypothesis at p = 0.01 passes in a family of 1 but not in the fixed 16."""
    monkeypatch.setattr(E, "paired_vs", lambda *a, **k: {"diff": 0.1, "p_value": 0.01, "ci_low": 0.0, "ci_high": 0.2})
    idx = pd.Index([f"s{i}" for i in range(12)])
    y = np.arange(12, dtype=float)
    hyps = {("timeout", "log_sc"): (y, pd.Series(["D"] * 12, index=idx), pd.Series(["S"] * 12, index=idx),
                                    {0: pd.Series(y, index=idx)}, {"xgb_genus": {0: pd.Series(y, index=idx)}})}
    assert SR.b4_check(hyps, 10)[("timeout", "log_sc")]["pass"] is True
    keys = [(r, t) for r in ("timeout", "reserve") for t in TARGET_NAMES]
    assert SR.b4_check(hyps, 10, family_keys=keys)[("timeout", "log_sc")]["pass"] is False
