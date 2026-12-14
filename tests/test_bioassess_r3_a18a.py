# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Addendum_18a (M5-F round 3): the review of addendum_18 found that an "@nrsa" member of F-Z's strongest baseline
ensemble was refitted out of fold on the UK pool only, while its stored predictions come from UK + NRSA. The first
test fails on addendum_18. The other two pin the lead's confirmations B13 (row 4d664e2ba7ab) and B13a (row
5643a442022a), which change no code. Synthetic data only; nothing real is fitted or scored."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from test_bioassess_f_fdev_runner import R, _label, _ns, _split  # noqa: E402,F401
from test_bioassess_f_variants import _with_nrsa  # noqa: E402

T1, T2 = "ph__pm30d", "log10_cond25_us_cm__pm30d"
UNITS8 = ("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8")
SUPERSEDED_A20 = ("superseded by the published-comparators-only rulings of 2026-12-09 (rows cd0b3e328877, "
                  "da4d6bb7c3a4; addendum_20): the model or stage this test covers is dropped")



@pytest.mark.skip(reason=SUPERSEDED_A20)
def test_a18a_nrsa_member_is_refitted_out_of_fold_on_uk_plus_nrsa(R, monkeypatch, tmp_path):
    import test_bioassess_f as T

    from sentinel.models.bioassess import ftrack as F

    R.OUT.mkdir(parents=True, exist_ok=True)
    Dl = _label(R, _with_nrsa(T._toy()), _split(tmp_path / "split.json", units=UNITS8))
    S = Dl.samples
    te = R.scored_rows(S)
    mem = ["rf__nocoords@nrsa", "rf__nocoords", "gbm__nocoords"]
    for m in mem:
        pd.DataFrame({T1: 0.1, T2: 0.2}, index=te).to_parquet(R.pred_file("F-Z", m, R.ALL))
    (R.OUT / "strongest_ensemble_F-Z.json").write_text(json.dumps(
        {t: {"name": "bens_top3__nocoords", "members": mem} for t in (T1, T2)}))
    seen = []

    def fake(a, m, D_, TB_, tr, te_, todo, g, te_regions=None):
        seen.append((m, pd.Index(tr)))
        return {t: np.zeros(len(te_)) for t in todo}, {}

    monkeypatch.setattr(R, "predict_unit", fake)
    assert R.stage_region_offset(_ns(track="F-Z")) == 0
    uk = F.training_ids(S, "F-Z", None, "dev")
    nrsa = F.training_ids(S, "F-Z", None, "dev", extra=("nrsa",)).difference(uk)
    assert len(nrsa) == 30 and {m for m, _ in seen} == set(mem)
    for m, pool in seen:
        if m.endswith("@nrsa"):                                       # the pool of its stored predictions
            assert set(nrsa) <= set(pool) and set(pool) <= set(uk) | set(nrsa)
        else:
            assert not pool.isin(nrsa).any()


def test_a18a_b13_g6_uses_configurations_1_to_4_prime(R):
    assert R.SINGLE_MA == ("ma_inv", "ma_full", "ma_full_rc", "ma_full_noattn")     # #9 `ma_full_st` excluded


@pytest.mark.skip(reason=SUPERSEDED_A20)
def test_a18a_b13a_french_fz_g5_has_the_five_tuned_variants_and_the_uk_list_stands(R):
    five = {"lgbm_full_tuned__community", "lgbm_full_tuned__coords", "lgbm_full_tuned__nocoords",
            "lgbm_full_tuned_2a__coords", "lgbm_full_tuned_2a__nocoords"}
    assert five <= set(R.REQUIRED_REFS["F-Z"])
    spec = importlib.util.spec_from_file_location("ukdev_a18a_t", ROOT / "scripts/eval/bioassess_f_ukdev.py")
    U = importlib.util.module_from_spec(spec)
    sys.modules["ukdev_a18a_t"] = U
    spec.loader.exec_module(U)
    assert [m for m in U.UK_REFERENCES_R3 if m.startswith("lgbm_full_tuned")] == ["lgbm_full_tuned__nocoords",
                                                                                   "lgbm_full_tuned_2a__nocoords"]


def test_a18a_r18_1_the_test_pin_is_refused_outside_a_sandbox(monkeypatch, tmp_path):
    """Review R18-1: a test wrote two D-4 rows with the all-f pin into the real registry."""
    import pytest

    from sentinel.core import paths
    from sentinel.models.bioassess import ftrack as F

    with pytest.raises(F.StampError, match="R18-1"):
        F.pre_review_extra("f" * 64)                                  # the repository registry
    assert F.pre_review_extra("a" * 64)["codepin_sha256"] == "a" * 64   # a real pin
    monkeypatch.setattr(paths, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    assert F.pre_review_extra("f" * 64)["pre_review"]                 # a test sandbox
