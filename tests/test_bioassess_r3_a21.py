# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Addendum_21 (M5-F round 3): the review's look-blocking findings C1–C5 (review of addenda 10–15) and the look-stage
per-target strongest published comparator. Each test fails on addendum_20a. Synthetic tables only; the runner
fixture sandboxes the registry."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from test_bioassess_f_fdev_runner import R  # noqa: E402,F401  (the runner fixture: sandboxed registry)

TG = {"F-A": [f"a{i}" for i in range(6)], "F-T": [f"b{i}" for i in range(6)]}
BASE = {"wapls2": 0.30, "knn_mat": 0.31, "bioinfer": 0.29, "memlm_authors": 0.30,
        "ma_inv": 0.33, "ma_full": 0.34, "ma_full_rc": 0.341, "ma_full_noattn": 0.30, "ma_full_st": 0.339}


def _final():
    spec = importlib.util.spec_from_file_location("bioassess_f_final_a21", ROOT / "scripts/eval/bioassess_f_final.py")
    FF = importlib.util.module_from_spec(spec)
    sys.modules["bioassess_f_final_a21"] = FF                   # dataclasses need the module registered
    spec.loader.exec_module(FF)
    return FF


def _uk():
    spec = importlib.util.spec_from_file_location("ukrun_a21", ROOT / "scripts/eval/bioassess_f_ukdev.py")
    U = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(U)
    return U


def _table(scores: dict, targets):
    rows = []
    for m, v in scores.items():
        for t in targets:
            sc = v[t] if isinstance(v, dict) else v
            rows.append({"model": m, "target": t, "candidate": m.startswith(("ma_", "ens_", "fxr_", "fzr_")),
                         "r2": sc, "r2_anomaly": sc, "selection_component": sc})
    return pd.DataFrame(rows)


def _dec(R, fa, ft):
    return R.decisions({"F-A": _table(fa, TG["F-A"]), "F-T": _table(ft, TG["F-T"])}, TG)


# ------------------------------------------------------------------------------------------------ C1
def test_a21_c1_a_switch_that_cannot_be_evaluated_withdraws_its_claim(R):
    d = _dec(R, BASE, BASE)
    assert d["switches"]["F-A"] == {"K-DIA": False, "K-ATT": False, "K-MT": True}     # #9 within 0.002 of #2
    assert d["switches_not_evaluable"] == []
    no_inv = {k: v for k, v in BASE.items() if k != "ma_inv"}
    d = _dec(R, no_inv, BASE)
    assert d["switches"]["F-A"]["K-DIA"] is True and d["switches"]["F-T"]["K-DIA"] is False
    assert d["switches_not_evaluable"] == ["F-A:K-DIA"]
    nan_attn = {**BASE, "ma_full_noattn": float("nan")}
    no_st = {k: v for k, v in BASE.items() if k != "ma_full_st"}
    d = _dec(R, {**no_st, "ma_full_noattn": float("nan")}, nan_attn)
    assert d["switches"]["F-A"]["K-ATT"] and d["switches"]["F-T"]["K-ATT"] and d["switches"]["F-A"]["K-MT"]
    assert d["switches_not_evaluable"] == ["F-A:K-ATT", "F-A:K-MT", "F-T:K-ATT"]
    no_two = {k: v for k, v in BASE.items() if k != "ma_full"}                     # the base missing: not evaluable
    assert R.switch_withdraws(no_two, "ma_inv", "ma_full") is True
    assert R.switch_withdraws({"ma_inv": 0.30, "ma_full": 0.34}, "ma_inv", "ma_full") is False
    assert R.switch_withdraws({"ma_inv": 0.3381, "ma_full": 0.34}, "ma_inv", "ma_full") is True


# ------------------------------------------------------------------------------------------------ C2
def test_a21_c2_the_fz_switch_rule_is_k_dia_on_the_uk_design_score():
    U = _uk()
    tg = ["t1", "t2", "t3"]

    def T(zs, inv):
        rows = [{"model": "ma_zs", "target": t, "selection_component": v} for t, v in zip(tg, zs)]
        rows += [{"model": "ma_zs_inv", "target": t, "selection_component": v} for t, v in zip(tg, inv)]
        rows += [{"model": "wapls2", "target": t, "selection_component": 0.9} for t in tg]
        return pd.DataFrame(rows)

    r = U.fz_switch_rule(T([0.40, 0.40, 0.40], [0.30, 0.30, 0.30]), tg)
    assert r["evaluable"] and not r["withdrawn"] and r["selection_score"]["ma_zs"] == pytest.approx(0.40)
    assert U.fz_switch_rule(T([0.40] * 3, [0.3981] * 3), tg)["withdrawn"]            # within 0.002
    assert not U.fz_switch_rule(T([0.40] * 3, [0.3979] * 3), tg)["withdrawn"]
    r = U.fz_switch_rule(T([0.40] * 3, [0.30, float("nan"), 0.30]), tg)              # C1: not evaluable
    assert r["withdrawn"] and not r["evaluable"]
    r = U.fz_switch_rule(T([0.40] * 3, [0.30] * 3)[lambda x: x["model"] != "ma_zs_inv"], tg)
    assert r["withdrawn"] and not r["evaluable"]


# ------------------------------------------------------------------------------------------------ C3
def test_a21_c3_g6_and_the_kill_rule_name_the_comparator_and_disclose(R):
    fa = {**BASE, "knn_mat": {t: (0.50 if i == 0 else 0.20) for i, t in enumerate(TG["F-A"])},
          "rf__cctx": 0.99}                                                        # descriptive: never named
    d = _dec(R, fa, BASE)
    g6 = d["g6"]
    assert g6["best_comparator_model"]["a0"] == "knn_mat"
    assert g6["best_comparator_model"]["a1"] in ("memlm_authors", "wapls2")         # 0.30 tie: name order
    assert g6["best_comparator_model"]["a1"] == "memlm_authors"
    assert "rf__cctx" not in g6["comparators_run"]["a0"] and "bioinfer" in g6["comparators_run"]["a0"]
    assert "the best of the comparators actually run" in g6["disclosure"]
    assert g6["disclosure"] == R.BEST_RUN_DISCLOSURE
    U = _uk()
    tg = ["t1", "t2"]
    T = pd.DataFrame([{"model": m, "target": t, "selection_component": v}
                      for m, v in (("wapls2", 0.3), ("knn_mat", 0.4), ("ma_zs", 0.2), ("rf__cctx", 0.9)) for t in tg])
    k = U.fz_kill_rule(T, tg)
    assert k["best_single_model"] == {"t1": "knn_mat", "t2": "knn_mat"} and k["comparators_run"] == ["knn_mat", "wapls2"]
    assert "the best of the comparators actually run" in k["disclosure"]


# ------------------------------------------------------------------------------------------------ C4
def test_a21_c4_the_ruled_sentences_reach_every_positive_label_and_descriptive_cells_say_memlm_cost(R):
    FF = _final()
    suffix = FF.claim_suffix()
    assert suffix.startswith("best among the published methods for this task. Comparator set: ")
    for sent in R.CLAIM_TEXTS:
        assert sent in suffix
    assert R.comparator_set_text() in suffix
    for cite in ("Sun, Holden & Birks 2024", "ter Braak & Juggins 1993", "Overpeck, Webb & Prentice 1985", "Yuan 2007"):
        assert cite in suffix
    good = dict(track="F-A", target="t", metric="pooled_r2", candidate="single", confirmatory=True, delta=0.05,
                ci_low=0.01, ci_high=0.09, p_two_sided=0.001, seed_deltas={0: 0.05, 1: 0.04, 2: 0.06},
                n_region_units=8, region_ci_low=0.01, listed={"wapls2": (0.01, 0.1)},
                controls={"fxr_noset": (0.01, 0.1), "fxr_swap": (0.01, 0.1)}, switch_ci_low=0.01,
                switch_name="ma_inv")
    for kw, want in (({}, "First-in-class"), ({"route": "sota"}, "SOTA"),
                     ({"seed_deltas": {0: 0.05, 1: -0.01, 2: 0.06}}, "Above, not robust")):
        lab, why = FF.label_cell(FF.Cell(**{**good, **kw}), 0.001, 20)
        assert lab == want and why.endswith(suffix), (lab, why)
    lab, why = FF.label_cell(FF.Cell(**{**good, "confirmatory": False}), None, 20)
    assert lab == "Descriptive" and FF.MEMLM_DESCRIPTIVE in why and "reason: cost" in why


# ------------------------------------------------------------------------------------------------ C5
def test_a21_c5_the_family_size_is_read_from_the_power_file_and_never_shrinks(R, tmp_path):
    real = R.family_record(False)
    assert real["m"] == 2 * real["n_confirmatory_cells"] and real["g6_effect"] == "none"
    f = tmp_path / "power.json"
    f.write_text(json.dumps({"n_confirmatory_cells": 10, "family_size_m": 20, "family_rule": "m = 2 x"}))
    r = R.family_record(True, f)
    assert r["m"] == 20 and r["g6_fires"] and "p = 1; m unchanged" in r["g6_effect"]
    f.write_text(json.dumps({"n_confirmatory_cells": 10, "family_size_m": 18}))
    with pytest.raises(SystemExit, match="family_size_m"):
        R.family_record(False, f)


# ------------------------------------------------------------------------------------------------ the look comparators
def _dev(rows):
    return pd.DataFrame([{"model": m, "target": t, "r2": r2, "r2_anomaly": an, "selection_component": (r2 + an) / 2}
                         for m, t, r2, an in rows])


def test_a21_the_look_comparators_are_published_variant_chosen_and_metric_specific(R):
    FF = _final()
    assert {v for vs in FF.PUBLISHED_FAMILIES.values() for v in vs} == set(R.PUBLISHED)
    dev = _dev([("wapls2", "t", 0.20, 0.20), ("wapls2_dia", "t", 0.30, 0.10), ("wapls2_2a", "t", 0.10, 0.10),
                ("knn_mat", "t", 0.25, 0.05), ("knn_mat_2a", "t", 0.10, 0.30),
                ("memlm_authors", "t", 0.22, 0.22), ("bioinfer", "t", 0.05, 0.05),
                ("rf__cctx", "t", 0.90, 0.90), ("f_lgbm_member", "t", 0.80, 0.80),           # never comparators
                ("wapls2", "u", 0.10, 0.10), ("knn_mat", "u", 0.12, 0.12)])                  # u: no MEMLM (cost)
    out = FF.look_comparators(dev, ["t", "u"])
    assert out["variant"]["t"] == {"wapls2": "wapls2", "knn_mat": "knn_mat_2a", "memlm": "memlm_authors",
                                   "bioinfer": "bioinfer"}           # wapls2 0.20 vs dia 0.20: tie -> family order
    assert out["per_target"]["t"]["pooled_r2"]["comparator"] == "memlm"          # 0.22 > wapls2 0.20 > knn_2a 0.10
    assert out["per_target"]["t"]["r2_anomaly"] == {"comparator": "knn_mat", "variant": "knn_mat_2a",
                                                    "dev_value": 0.30, "tied_within_0.002": ["knn_mat"]}
    assert out["listed"]["t"] == ["bioinfer", "knn_mat", "memlm", "wapls2"]
    assert out["listed"]["u"] == ["knn_mat", "wapls2"] and out["per_target"]["u"]["pooled_r2"]["comparator"] == "knn_mat"
    # lead rulings §2.3: within 0.002 is a tie, won by the §8 order WA-PLS2, kNN-MAT, MEMLM, bio.infer
    assert list(FF.PUBLISHED_FAMILIES) == ["wapls2", "knn_mat", "memlm", "bioinfer"]

    def pick(rows):
        return FF.look_comparators(_dev(rows), ["t"])["per_target"]["t"]["pooled_r2"]

    assert pick([("wapls2", "t", 0.2, 0.2), ("knn_mat", "t", 0.2, 0.2)])["comparator"] == "wapls2"
    assert pick([("wapls2", "t", 0.300, 0.3), ("bioinfer", "t", 0.301, 0.3)])["comparator"] == "wapls2"   # band
    assert pick([("memlm_authors", "t", 0.3, 0.3), ("bioinfer", "t", 0.3, 0.3)])["comparator"] == "memlm"
    assert pick([("knn_mat", "t", 0.3019, 0.3), ("memlm_authors", "t", 0.3, 0.3)])["comparator"] == "knn_mat"
    out2 = pick([("wapls2", "t", 0.300, 0.3), ("knn_mat", "t", 0.3021, 0.3)])                   # outside the band
    assert out2["comparator"] == "knn_mat" and out2["tied_within_0.002"] == ["knn_mat"]
    assert pick([("wapls2", "t", 0.300, 0.3), ("bioinfer", "t", 0.301, 0.3)])["dev_value"] == 0.300
    none = FF.look_comparators(_dev([("rf__cctx", "t", 0.2, 0.2)]), ["t"])
    assert none["per_target"]["t"]["pooled_r2"] is None and none["listed"]["t"] == []


def test_a21_the_look_comparator_stage_refuses_a_candidate_row(R, monkeypatch):
    from sentinel.models.bioassess import ftrack as F

    monkeypatch.setattr(F, "assert_g4", lambda *a, **k: {"ok": True})
    R.OUT.mkdir(parents=True, exist_ok=True)
    _dev([("wapls2", "t", 0.2, 0.2), ("ma_full", "t", 0.5, 0.5)]).to_csv(R.OUT / "fdev_table_F-A.csv", index=False)
    with pytest.raises(SystemExit, match="candidate row"):
        R.stage_look_comparators(types.SimpleNamespace(track="F-A", codepin_sha="f" * 64))


# ------------------------------------------------------------------------------------------------ C7 (the ruling)
def test_a21_c7_the_d4_disclosure_is_verbatim_and_rides_with_every_label(R):
    ruling = (ROOT / "docs/preregistration/bioassess_round3_lead_ruling_c7_d4_tie_20261215.md").read_text()
    quoted = ruling.split("> \"", 1)[1].rsplit("\"", 1)[0]
    assert R.D4_DISCLOSURE == "2026-12-15 (lead ruling C7, row 03fb2d163abd): " + quoted
    FF = _final()
    assert FF.claim_suffix().endswith(" " + R.D4_DISCLOSURE)
    spec = importlib.util.spec_from_file_location("memlm_a21", ROOT / "scripts/eval/bioassess_f_memlm_fdev.py")
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    assert M.d4_choice({"proportion": 0.28663869979484746, "hellinger": 0.28857966761661186}) == "hellinger"
    assert M.d4_choice({"proportion": 0.3, "hellinger": 0.3}) == "proportion"        # exact equality only
