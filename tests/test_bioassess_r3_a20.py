# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Addendum_20 (M5-F round 3): the confirmatory comparators are the published methods only (lead rulings of
2026-12-09 on the user's decision, rows cd0b3e328877 and da4d6bb7c3a4). Each test fails on addendum_19. Synthetic
data only; the runner fixture sandboxes the registry."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "scripts/eval"
sys.path.insert(0, str(ROOT / "tests"))

from test_bioassess_f_fdev_runner import R, _designs, _label, _ns, _split  # noqa: E402,F401

T1, T2 = "ph__pm30d", "log10_cond25_us_cm__pm30d"
UNITS8 = ("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8")
PUB = ("wapls2", "knn_mat", "wapls2_dia", "wapls2_2a", "knn_mat_dia", "knn_mat_2a", "bioinfer")
SHA = "f" * 64


def _labelled(R, tmp_path):
    _, D = _designs(R)
    return _label(R, D, _split(tmp_path / "split.json", units=UNITS8))


def _store(R, track, model, te, cols, value=0.1):
    pd.DataFrame({c: value for c in cols}, index=te).to_parquet(R.pred_file(track, model, R.ALL))


def _table(R, scores, targets):
    return pd.DataFrame([{"model": m, "target": t, "candidate": m.startswith(R.CANDIDATE_PREFIXES),
                          "selection_component": v, "r2": v} for m, v in scores.items() for t in targets])


# ------------------------------------------------------------------------------------------------ the set
def test_a20_the_confirmatory_set_is_the_published_methods_with_citations(R):
    assert set(R.PUBLISHED) == set(PUB) | set(R.MEMLM_REFS)
    txt = R.comparator_set_text()
    for cite in ("Sun, Holden & Birks 2024", "Zenodo 13138593", "ter Braak & Juggins 1993",
                 "Overpeck, Webb & Prentice 1985", "Yuan 2007"):
        assert cite in txt
    assert R.LABEL == "best among the published methods for this task"
    assert "Non-published baselines were not compared, by project decision." in R.CLAIM_TEXTS
    assert any("TabPFN" in c for c in R.CLAIM_TEXTS)                         # the N-3 sentence stays
    for k in ("F-A", "F-T", "F-Z"):
        assert set(R.REQUIRED_REFS[k]) == set(PUB) | set(R.ENSEMBLE_MEMBERS[k])
    assert R.role_of("rf__community") == "descriptive" and R.role_of("wapls2_dia") == "published"
    assert R.role_of("f_lgbm_member") == "member" and R.role_of("ma_full") == "candidate"


# ------------------------------------------------------------------------------------------------ G5
def test_a20_g5_asks_only_for_the_published_set_the_members_and_memlm(R, monkeypatch, tmp_path):
    from sentinel.models.bioassess import fdev as FV
    from sentinel.models.bioassess import ftrack as F

    Dl = _labelled(R, tmp_path)
    S = Dl.samples
    te = R.scored_rows(S)
    units = R.units_of(S)
    monkeypatch.setattr(R, "confirmatory_targets", lambda track: [T1])
    for m in PUB + FV.MEMBERS_B2:
        _store(R, "F-Z", m, te, [T1, T2])
    assert R.missing_references("F-Z", units, [T1, T2]) == [f"{k}:{m}" for k in F.TRACKS for m in R.MEMLM_REFS]
    for m in R.MEMLM_REFS:
        _store(R, "F-Z", m, te, [T1])
        for k in ("F-A", "F-T"):
            for g in units:
                pd.DataFrame({T1: 0.2}, index=F.test_ids(S, g, "dev")).to_parquet(R.pred_file(k, m, g))
    assert R.missing_references("F-Z", units, [T1, T2]) == []          # no plan, no item-6 model, no region offset
    monkeypatch.setattr(F, "assert_g4", lambda *a, **k: None)
    monkeypatch.setattr(FV, "cost_probes_logged", lambda: True)
    monkeypatch.setattr(FV, "UKDEV_DIR", tmp_path / "ukdev")
    (tmp_path / "ukdev").mkdir()
    (tmp_path / "ukdev" / "fz_kill_rule.json").write_text("{}")
    _store(R, "F-Z", "ma_zs", te, [T1, T2], 0.3)
    _store(R, "F-Z", "rf__nocoords", te, [T1, T2], 0.2)               # a dropped reference's stored rows
    assert R.stage_table(_ns(track="F-Z", candidates=True)) == 0
    T = pd.read_csv(R.OUT / "fdev_table_F-Z_candidates.csv")
    roles = T.groupby("model")["role"].first().to_dict()
    assert roles["rf__nocoords"] == "descriptive" and roles["wapls2"] == "published" and roles["ma_zs"] == "candidate"
    assert roles["b2_rf_zs"] == "member" and roles["ens_zs"] == "candidate"
    assert not (R.OUT / "strongest_ensemble_F-Z.json").exists() and "bens_top3__nocoords" not in roles
    doc = json.loads((R.OUT / "not_compared_F-Z.json").read_text())
    assert doc["label"] == R.LABEL and "Overpeck, Webb & Prentice 1985" in doc["comparator_set"]
    assert "Non-published baselines were not compared, by project decision." in doc["claim_texts"]
    swap = json.loads((R.OUT / "fzr_swap_partners.json").read_text())
    assert set(swap.values()) <= {"wapls2", "knn_mat", "memlm", "bioinfer"}   # never a dropped reference


# ------------------------------------------------------------------------------------------------ G6, G7
def test_a20_g6_counts_only_published_comparators_and_g7_is_3_against_2(R):
    tg = ["t1", "t2", "t3", "t4", "t5", "t6"]
    T = _table(R, {"ma_full": 0.50, "ma_full_rc": 0.51, "wapls2": 0.49, "rf__community": 0.90,
                   "region_offset": 0.95, "f_rf_member": 0.80}, tg)
    dec = R.decisions({"F-A": T, "F-T": T}, {"F-A": tg, "F-T": tg})
    assert not dec["g6"]["fires"]                                    # rf and the members are not comparators
    assert set(dec["g6"]["best_comparator"].values()) == {0.49}
    assert dec["g7"]["F-A"]["pass"] and "region_offset_best" not in dec["g7"]["F-A"]
    T = _table(R, {"ma_full": 0.50, "ma_full_rc": 0.40, "wapls2": 0.60}, tg)
    dec = R.decisions({"F-A": T, "F-T": T}, {"F-A": tg, "F-T": tg})
    assert dec["g6"]["fires"] and not dec["g7"]["F-A"]["pass"]


def test_a20_dropped_stages_refuse(R):
    for stage in (R.stage_variant_plan, R.stage_region_offset):
        with pytest.raises(SystemExit, match="dropped"):
            stage(_ns(track="F-A", phase="combos"))


def test_a20_the_fz_kill_rule_and_the_uk_g5_use_the_published_pair():
    spec = importlib.util.spec_from_file_location("ukdev_a20_t", EV / "bioassess_f_ukdev.py")
    U = importlib.util.module_from_spec(spec)
    sys.modules["ukdev_a20_t"] = U
    spec.loader.exec_module(U)
    assert U.UK_SINGLES == ("wapls2", "knn_mat") and U.UK_REFERENCES_R3 == ("wapls2", "knn_mat", "b2_rf_zs", "b2_lgbm_zs")
    K = pd.DataFrame({"model": ["ma_zs", "rf__nocoords", "wapls2", "knn_mat"], "target": T1,
                      "candidate": [True, False, False, False], "selection_component": [0.30, 0.90, 0.31, 0.29]})
    assert U.fz_kill_rule(K, [T1])["best_single"][T1] == pytest.approx(0.31)


# ------------------------------------------------------------------------------------------------ launchers
def test_a20_the_cpu_part_fits_only_published_comparators_and_untuned_members():
    src = (EV / "bioassess_r3_postg4_cpu_20.sh").read_text()
    assert subprocess.run(["bash", "-n", str(EV / "bioassess_r3_postg4_cpu_20.sh")]).returncode == 0
    calls = [re.match(r'\s*worker "?([^ "]+)"? "?([^ "]+)"? "?([^" ]+)"?\s*$', x).groups()
             for x in src.splitlines() if re.match(r"\s*worker ", x)]
    pub = "wapls2,knn_mat,wapls2_dia,wapls2_2a,knn_mat_dia,knn_mat_2a"
    models = {w: m.replace("$PUB", pub) for w, _, m in calls}
    assert models == {"c1_$T": pub + ",f_rf_member", "cb_$T": "bioinfer", "cz": pub + ",b2_rf_zs,bioinfer"}
    cmds = "\n".join(x for x in src.splitlines() if not x.lstrip().startswith("#"))
    assert "ukdev_loop" not in cmds and "fma_loop" not in cmds and "lgbm" not in cmds


# A stand-in for the runner that records every pass (as in the withdrawn addendum_19a's tests).
STUB = r'''
import fcntl, json, os, sys, time
args = sys.argv[1:]
def opt(k):
    return args[args.index(k) + 1] if k in args else None
key = "/".join(str(opt(k)) for k in ("--track", "--models", "--targets"))
start, rc = time.time(), 0
if key == os.environ.get("STUB_KILL_ONCE"):
    marker = os.environ["STUB_LOG"] + ".once"
    if not os.path.exists(marker):
        open(marker, "w").close()
        rc = 124                                  # as if killed at the limit
time.sleep(float(os.environ.get("STUB_SLEEP", "0.4")))
with open(os.environ["STUB_LOG"], "a") as fh:
    fcntl.flock(fh, fcntl.LOCK_EX)
    fh.write(json.dumps({"key": key, "start": start, "end": time.time(), "rc": rc,
                         "cuda": os.environ.get("CUDA_VISIBLE_DEVICES", "UNSET")}) + "\n")
sys.exit(rc)
'''


def test_a20_the_tuned_members_run_one_target_per_pass_once_each_and_resume(tmp_path):
    (tmp_path / "stub.py").write_text(STUB)
    (tmp_path / "loadavg").write_text("10 10 10 1/1 1\n")
    env = {**os.environ, "S": str(tmp_path / "stub.py"), "RUNS": str(tmp_path / "runs"), "MARK": str(tmp_path / "m"),
           "BASE_MARK": str(tmp_path / "b"), "FL": str(tmp_path / "loop.log"), "LOG": str(tmp_path / "l.log"),
           "LOADAVG_FILE": str(tmp_path / "loadavg"), "POLL": "1", "KILL_S": "60", "TRACK_TARGETS_FA": "a b",
           "TRACK_TARGETS_FT": "c", "TRACK_TARGETS_FZ": "z", "STUB_LOG": str(tmp_path / "stub.jsonl"),
           "STUB_KILL_ONCE": "F-A/f_lgbm_member/b", "CUDA_VISIBLE_DEVICES": "0"}
    sh = EV / "bioassess_r3_member_units_20.sh"
    ps = [subprocess.Popen(["bash", str(sh), SHA, lane, "extra"], env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, text=True) for lane in ("T1", "T2")]
    outs = [p.communicate(timeout=600) for p in ps]
    assert [p.returncode for p in ps] == [0, 0], outs
    recs = [json.loads(x) for x in (tmp_path / "stub.jsonl").read_text().splitlines()]
    log = (tmp_path / "loop.log").read_text()
    assert sorted(r["key"] for r in recs if r["rc"] == 0) == sorted(
        ["F-A/f_lgbm_member/a", "F-A/f_lgbm_member/b", "F-T/f_lgbm_member/c", "F-Z/b2_lgbm_zs/z"]), (recs, log)
    assert [r["rc"] for r in recs if r["key"] == "F-A/f_lgbm_member/b"] == [124, 0], (recs, log)
    assert all(r["cuda"] == "" for r in recs)
    r = subprocess.run(["bash", str(sh), SHA, "T7", "extra"], env=env, capture_output=True, text=True)
    assert r.returncode == 2


def test_a20_a_per_target_member_pass_stores_exactly_what_a_full_pass_stores(R, tmp_path):
    _labelled(R, tmp_path)
    m = "f_lgbm_member"
    assert R.stage_refs(_ns(track="F-A", models=m, units="G1", targets=f"{T1},{T2}")) == 0
    full = pd.read_parquet(R.pred_file("F-A", m, "G1"))
    R.pred_file("F-A", m, "G1").unlink()
    for t in (T1, T2):
        assert R.stage_refs(_ns(track="F-A", models=m, units="G1", targets=t)) == 0
    per = pd.read_parquet(R.pred_file("F-A", m, "G1"))
    for t in (T1, T2):
        assert np.array_equal(full[t].to_numpy(), per[t].reindex(full.index).to_numpy(), equal_nan=True)


# ------------------------------------------------------------------------------------------------ the claim race
MEMLM_STUB = r'''
import fcntl, json, os, sys, time
args = sys.argv[1:]
def opt(k):
    return args[args.index(k) + 1] if k in args else None
key = "choose" if args[0] == "choose-form" else "/".join(str(opt(k)) for k in ("--track", "--variant", "--form",
                                                                                  "--targets", "--units"))
if args[0] == "choose-form":
    open(os.environ["STUB_CHOSEN"], "w").write(json.dumps({"form": "hellinger"}))
time.sleep(float(os.environ.get("STUB_SLEEP", "0.02")))
with open(os.environ["STUB_LOG"], "a") as fh:
    fcntl.flock(fh, fcntl.LOCK_EX)
    fh.write(json.dumps({"key": key}) + "\n")
'''


def _stress(tmp_path, script, lanes, env_extra, stub, rounds=2):
    dups = []
    for k in range(rounds):
        d = tmp_path / f"r{k}"
        d.mkdir()
        (d / "stub.py").write_text(stub)
        (d / "loadavg").write_text("10 10 10 1/1 1\n")
        env = {**os.environ, "RUNS": str(d / "runs"), "MARK": str(d / "m"), "BASE_MARK": str(d / "b"),
               "FL": str(d / "loop.log"), "UL": str(d / "uk.log"), "LOG": str(d / "l.log"), "OUTD": str(d / "out"),
               "CHOSEN": str(d / "chosen.json"), "STUB_CHOSEN": str(d / "chosen.json"),
               "LOADAVG_FILE": str(d / "loadavg"), "POLL": "1", "KILL_S": "60", "STUB_LOG": str(d / "stub.jsonl"),
               "STUB_SLEEP": "0.02", **{kk: (v.replace("STUBPATH", str(d / "stub.py"))) for kk, v in env_extra.items()}}
        ps = [subprocess.Popen(["bash", str(script), SHA, lane, "extra"], env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True) for lane in lanes]
        outs = [p.communicate(timeout=900) for p in ps]
        assert all(p.returncode == 0 for p in ps), outs
        keys = [json.loads(x)["key"] for x in (d / "stub.jsonl").read_text().splitlines()]
        dups += [x for x in set(keys) if keys.count(x) > 1]
    return dups


def test_a20_no_lane_runs_an_item_twice_under_contention(tmp_path):
    """addendum_20: an item finished by one lane between another lane's "not done" check and its claim used to run
    twice (seen once in a full-suite run of addendum_19a's lane test). Many short items, four lanes, twice each."""
    dups = _stress(tmp_path / "memlm", EV / "bioassess_r3_memlm_units_20.sh", ("M1", "M2", "M3", "M4"),
                   {"MEM": "STUBPATH", "CONF_FA": "a b c", "CONF_FT": "d", "CONF_FZ": "z", "UNITS": "G1 G2 G3 G4"},
                   MEMLM_STUB) if (tmp_path / "memlm").mkdir() is None else None
    assert dups == []
    STUBM = re.search(r"STUB = r'''(.*?)'''", Path(__file__).read_text(), re.S).group(1)
    dups = _stress(tmp_path / "members", EV / "bioassess_r3_member_units_20.sh", ("T1", "T2", "T3", "T4"),
                   {"S": "STUBPATH", "TRACK_TARGETS_FA": "a b c d", "TRACK_TARGETS_FT": "e f",
                    "TRACK_TARGETS_FZ": "y z", "TUNED_FAFT": "m1 m2 m3", "TUNED_FZ": "m4 m5", "STUB_SLEEP": "0.02"},
                   STUBM) if (tmp_path / "members").mkdir() is None else None
    assert dups == []
