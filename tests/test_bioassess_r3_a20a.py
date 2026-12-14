# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Addendum_20a (M5-F round 3): the UK design's b2_lgbm_zs (#8's tuned member, formerly the UK worker w1) runs ONE
AREA PER PASS in the member lanes (`bioassess_r3_member_units_20b.sh`); a second kill of the same area stops the
lane; the UK runner is unchanged. The MEMLM lanes' copy names itself in the loop log (`memlm_20b`). Each test fails
on addendum_20 (the 20b launchers do not exist there). Synthetic data only; the registry is sandboxed."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "scripts/eval"
sys.path.insert(0, str(ROOT / "tests"))
SHA = "f" * 64
MEMBERS = EV / "bioassess_r3_member_units_20b.sh"
MEMLM = EV / "bioassess_r3_memlm_units_20b.sh"
AREAS = ("ANGLIAN - CENTRAL", "SOUTHERN - KENT & E. SUSSEX", "NORTH WEST - NORTH", "THAMES - WEST")

# A stand-in for both runners that records every pass. F passes are keyed track/models/targets, UK passes
# UK/models/areas.
STUB = r'''
import fcntl, hashlib, json, os, sys, time
args = sys.argv[1:]
def opt(k):
    return args[args.index(k) + 1] if k in args else None
if "--areas" in args:
    key = "UK/" + str(opt("--models")) + "/" + str(opt("--areas"))
else:
    key = "/".join(str(opt(k)) for k in ("--track", "--models", "--targets"))
start, rc = time.time(), 0
marker = os.environ["STUB_LOG"] + ".once." + hashlib.md5(key.encode()).hexdigest()
if key == os.environ.get("STUB_KILL_ONCE") and not os.path.exists(marker):
    open(marker, "w").close()
    rc = 124                                      # as if killed at the limit
if key == os.environ.get("STUB_KILL_ALWAYS"):
    rc = 124
time.sleep(float(os.environ.get("STUB_SLEEP", "0.3")))
with open(os.environ["STUB_LOG"], "a") as fh:
    fcntl.flock(fh, fcntl.LOCK_EX)
    fh.write(json.dumps({"key": key, "args": args, "start": start, "end": time.time(), "rc": rc,
                         "cuda": os.environ.get("CUDA_VISIBLE_DEVICES", "UNSET")}) + "\n")
sys.exit(rc)
'''


def _env(d, **extra):
    d.mkdir(parents=True, exist_ok=True)
    (d / "stub.py").write_text(STUB)
    (d / "loadavg").write_text("10 10 10 1/1 1\n")
    return {**os.environ, "S": str(d / "stub.py"), "UKS": str(d / "stub.py"), "MEM": str(d / "stub.py"),
            "RUNS": str(d / "runs"), "MARK": str(d / "m"), "BASE_MARK": str(d / "b"), "FL": str(d / "loop.log"),
            "LOG": str(d / "l.log"), "UL": str(d / "uk.log"), "LOADAVG_FILE": str(d / "loadavg"), "POLL": "1",
            "KILL_S": "60", "STUB_LOG": str(d / "stub.jsonl"), "CUDA_VISIBLE_DEVICES": "0",
            "TRACK_TARGETS_FA": "a b", "TRACK_TARGETS_FT": "c", "TRACK_TARGETS_FZ": "z",
            "TRACK_AREAS_UK": ",".join(AREAS), "UK_PRED": str(d / "ukpred"), **extra}


def _run(script, env, lanes, mode="extra", work=None, timeout=600):
    ps = [subprocess.Popen(["bash", str(script), SHA, lane, mode] + ([work] if work else []), env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for lane in lanes]
    try:
        outs = [p.communicate(timeout=timeout) for p in ps]
    finally:                                                      # never leave a lane behind
        for p in ps:
            if p.poll() is None:
                p.kill()
                p.communicate()
    return [p.returncode for p in ps], outs


def _recs(d):
    return [json.loads(x) for x in (d / "stub.jsonl").read_text().splitlines()]


def _stored(d, area, model="b2_lgbm_zs"):
    base = d / "ukpred" / model / "seed0" / area.replace("/", "_").replace(" ", "_")
    base.parent.mkdir(parents=True, exist_ok=True)
    base.with_suffix(".parquet").write_text("x")
    base.with_suffix(".json").write_text("{}")


# ------------------------------------------------------------------------------------------------ the UK track
def test_a20a_uk_areas_run_one_area_per_pass_once_each_and_resume_a_first_kill(tmp_path):
    env = _env(tmp_path, STUB_KILL_ONCE=f"UK/b2_lgbm_zs/{AREAS[1]}")
    _stored(tmp_path, AREAS[2])                                   # stored earlier (w1): no pass
    rcs, outs = _run(MEMBERS, env, ("T1", "T2"), work="UK")
    assert rcs == [0, 0], outs
    recs = _recs(tmp_path)
    log = (tmp_path / "loop.log").read_text()
    ok = sorted(r["key"] for r in recs if r["rc"] == 0)
    assert ok == sorted(f"UK/b2_lgbm_zs/{g}" for g in (AREAS[0], AREAS[1], AREAS[3])), (recs, log)
    assert [r["rc"] for r in recs if r["key"] == f"UK/b2_lgbm_zs/{AREAS[1]}"] == [124, 0], (recs, log)
    for r in recs:                                                # the unchanged UK runner, one area, CPU only
        a = r["args"]
        assert a[:5] == ["refs", "--models", "b2_lgbm_zs", "--areas", a[4]] and "," not in a[4]
        assert a[a.index("--max-minutes") + 1] == "60" and a[a.index("--codepin-sha") + 1] == SHA
        assert r["cuda"] == ""
    assert not any(r["key"].startswith(("F-A", "F-T", "F-Z")) for r in recs)          # work UK only
    assert "stored earlier; no pass" in log and "killed at the limit (124); resumed once" in log


def test_a20a_an_area_killed_twice_stops_the_lane_and_is_reported(tmp_path):
    env = _env(tmp_path, STUB_KILL_ALWAYS=f"UK/b2_lgbm_zs/{AREAS[0]}", TRACK_AREAS_UK=AREAS[0])
    rcs, outs = _run(MEMBERS, env, ("T1",), work="UK")
    assert rcs == [1], outs
    recs = _recs(tmp_path)
    assert [r["rc"] for r in recs] == [124, 124]                  # never a third pass
    log = (tmp_path / "loop.log").read_text()
    assert "killed at the limit twice (124); report to the lead" in log
    assert list((tmp_path / "m").glob("failed_UK_b2_lgbm_zs_*"))


def test_a20a_a_failed_area_stops_every_lane_once_no_lane_is_working(tmp_path):
    """A lane that finished its own work does not count as working: when another lane's item fails, every lane stops
    and the stop is reported (addendum_20's copy kept finished French claims and waited for ever)."""
    env = _env(tmp_path, STUB_KILL_ALWAYS=f"UK/b2_lgbm_zs/{AREAS[0]}", TRACK_AREAS_UK=AREAS[0])
    rcs, outs = _run(MEMBERS, env, ("T1", "T2"), timeout=120)
    assert sorted(rcs) == [1, 1], outs
    log = (tmp_path / "loop.log").read_text()
    assert "killed at the limit twice" in log and "stops: failed items remain and no lane is working" in log


def test_a20a_the_french_tracks_are_unchanged_and_all_work_covers_both(tmp_path):
    env = _env(tmp_path, STUB_KILL_ONCE="F-A/f_lgbm_member/b", TRACK_AREAS_UK=",".join(AREAS[:2]))
    rcs, outs = _run(MEMBERS, env, ("T1", "T2"))
    assert rcs == [0, 0], outs
    recs = _recs(tmp_path)
    ok = sorted(r["key"] for r in recs if r["rc"] == 0)
    assert ok == sorted(["F-A/f_lgbm_member/a", "F-A/f_lgbm_member/b", "F-T/f_lgbm_member/c", "F-Z/b2_lgbm_zs/z"]
                        + [f"UK/b2_lgbm_zs/{g}" for g in AREAS[:2]]), recs
    by = {}
    for r in recs:                                                # one target of a French model at a time
        if not r["key"].startswith("UK"):
            by.setdefault(r["key"].rsplit("/", 1)[0], []).append((r["start"], r["end"]))
    for iv in by.values():
        iv.sort()
        assert all(a[1] <= b[0] for a, b in zip(iv, iv[1:]))
    for bad in (("T1", "extra", "XX"), ("T7", "extra", "UK")):
        r = subprocess.run(["bash", str(MEMBERS), SHA, *bad], env=env, capture_output=True, text=True)
        assert r.returncode == 2


def test_a20a_no_lane_runs_an_area_twice_under_contention(tmp_path):
    areas = [f"AREA {i} & X" for i in range(10)]
    for k in range(2):
        d = tmp_path / f"r{k}"
        env = _env(d, TRACK_AREAS_UK=",".join(areas), STUB_SLEEP="0.02", TUNED_UK="b2_lgbm_zs m9")
        rcs, outs = _run(MEMBERS, env, ("T1", "T2", "T3", "T4"), work="UK")
        assert rcs == [0, 0, 0, 0], outs
        keys = [r["key"] for r in _recs(d)]
        assert sorted(keys) == sorted(f"UK/{m}/{g}" for m in ("b2_lgbm_zs", "m9") for g in areas)


# ------------------------------------------------------------------------------------------------ bitwise
@pytest.fixture
def UK(monkeypatch, tmp_path):
    import test_bioassess_f as T

    from sentinel.core import paths, runlog
    from sentinel.models.bioassess import fledger as LG
    from sentinel.models.bioassess import ftrack as F  # noqa: F401  (import-time registry; then sandbox it)

    monkeypatch.setattr(paths, "REGISTRY_PATH", tmp_path / "registry.jsonl")      # review R18-1
    monkeypatch.setattr(runlog, "TRAINING_LOG_MD", tmp_path / "TRAINING_LOG.md")
    monkeypatch.setattr(runlog, "TRAINING_LOG_JSONL", tmp_path / "training_runs.jsonl")
    spec = importlib.util.spec_from_file_location("ukrun_a20a", ROOT / "scripts/eval/bioassess_f_ukdev.py")
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    monkeypatch.setattr(R, "round3_guard", lambda a: SHA)
    monkeypatch.setattr(R, "PRED_R3", tmp_path / "pred_r3")
    monkeypatch.setattr(R, "OUT", tmp_path)

    class _L:
        def __init__(self, *a, **k):
            pass

        def entry(self, *a, **k):
            pass

    monkeypatch.setattr(LG, "Process", _L)
    D = T._toy()
    S = D.samples
    uk = S.index[(S["source"] == "uk").to_numpy()]

    class Dev:
        areas = sorted(S.loc[uk, "region"].unique())[:2]

        def __init__(self):
            self.D = D

        def test_ids(self, g):
            return uk[(S.loc[uk, "region"] == g).to_numpy()]

        def training_ids(self, g):
            return uk[(S.loc[uk, "region"] != g).to_numpy()]

        def assert_fit_ids(self, tr, g):
            pass

    monkeypatch.setattr(R, "load_dev", lambda: Dev())
    R._areas = Dev.areas
    return R


def test_a20a_a_one_area_pass_stores_exactly_what_an_all_area_pass_stores(UK):
    R = UK
    ns = lambda areas: types.SimpleNamespace(models="b2_lgbm_zs", areas=areas, seed=0, threads=2,  # noqa: E731
                                             max_minutes=60, codepin_sha=SHA)
    assert R.stage_refs(ns(",".join(R._areas))) == 0
    full = {g: pd.read_parquet(R.pred_file("b2_lgbm_zs", g, 0, R.PRED_R3)) for g in R._areas}
    for g in R._areas:
        R.pred_file("b2_lgbm_zs", g, 0, R.PRED_R3).unlink()
    for g in R._areas:
        assert R.stage_refs(ns(g)) == 0
    for g in R._areas:
        per = pd.read_parquet(R.pred_file("b2_lgbm_zs", g, 0, R.PRED_R3))
        assert list(per.columns) == list(full[g].columns) and per.index.equals(full[g].index)
        for c in full[g].columns:
            assert np.array_equal(full[g][c].to_numpy(), per[c].to_numpy(), equal_nan=True), (g, c)


# ------------------------------------------------------------------------------------------------ the log prefix
def test_a20a_the_memlm_lanes_name_their_own_launcher_in_the_loop_log(tmp_path):
    env = _env(tmp_path, CONF_FA="a", CONF_FT="", CONF_FZ="", UNITS="G1", CHOSEN=str(tmp_path / "chosen.json"),
               STUB_CHOSEN=str(tmp_path / "chosen.json"), OUTD=str(tmp_path / "out"))
    (tmp_path / "chosen.json").write_text(json.dumps({"form": "hellinger"}))
    p = subprocess.Popen(["bash", str(MEMLM), SHA, "M1", "extra"], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)
    try:
        p.communicate(timeout=20)
    except subprocess.TimeoutExpired:
        p.kill()
        p.communicate()
    log = (tmp_path / "loop.log").read_text()
    assert " memlm_20b M1 start pid" in log and " memlm_19 " not in log


# ================================================================================================ the reviewer's a20
# interim (2026-12-09): coverage lost when addendum_11's decisions test was superseded (mutations M11-M13), and the
# two surviving mutations V4 (a descriptive model in the matched controls' swap pool) and V9 (the MEMLM lanes'
# done-marker re-check after a claim).
from test_bioassess_f_fdev_runner import R  # noqa: E402,F401  (the runner fixture: sandboxed registry)

TG = {"F-A": [f"a{i}" for i in range(6)], "F-T": [f"b{i}" for i in range(6)]}


def _dtable(scores: dict, targets, r2_set: dict | None = None):
    rows = []
    for m, v in scores.items():
        for t in targets:
            sc = v[t] if isinstance(v, dict) else v
            r2 = (r2_set or {}).get(m, sc)                     # mean pooled R² (G7); the selection score is sc
            rows.append({"model": m, "target": t, "candidate": m.startswith(("ma_", "ens_", "fxr_", "fzr_")),
                         "r2": r2, "r2_anomaly": 2 * sc - r2, "selection_component": sc})
    return pd.DataFrame(rows)


# published comparators, a descriptive (dropped) reference far ahead, and #1-#4', #9
DBASE = {"wapls2": 0.30, "knn_mat": 0.31, "bioinfer": 0.29, "memlm_authors": 0.30, "lgbm_full_tuned__cctx": 0.60,
         "ma_inv": 0.33, "ma_full": 0.34, "ma_full_rc": 0.341, "ma_full_noattn": 0.30, "ma_full_st": 0.339}


def _dec(R, fa: dict, ft: dict, r2_fa=None, r2_ft=None):
    return R.decisions({"F-A": _dtable(fa, TG["F-A"], r2_fa), "F-T": _dtable(ft, TG["F-T"], r2_ft)}, TG)


def test_a20a_decisions_tie_between_2_and_3_goes_to_2(R):
    """M13: #3 within 0.002 of #2 is a tie, and a tie goes to #2 (C-single and the ens_f member)."""
    d = _dec(R, DBASE, DBASE)
    assert d["g7"]["F-A"]["pass"] and d["g7"]["F-T"]["pass"] and not d["g6"]["fires"]   # the descriptive 0.60 is
    assert d["c_single"] == {"F-A": "ma_full", "F-T": "ma_full"}                         # not a G6 comparator
    assert d["ens_f_member"] == "ma_full"
    inside = {**DBASE, "ma_full_rc": 0.34 + 0.0019}
    d = _dec(R, inside, inside)
    assert d["c_single"] == {"F-A": "ma_full", "F-T": "ma_full"} and d["ens_f_member"] == "ma_full"
    outside = {**DBASE, "ma_full_rc": 0.34 + 0.0021}
    d = _dec(R, outside, outside)
    assert d["c_single"] == {"F-A": "ma_full_rc", "F-T": "ma_full_rc"} and d["ens_f_member"] == "ma_full_rc"
    assert d["switches"]["F-A"] == {"K-DIA": False, "K-ATT": False, "K-MT": True}   # #9 within 0.002 of #2


def test_a20a_decisions_c_single_takes_3_only_where_g7_passes(R):
    """M11: #3 is eligible for C-single on a track only where G7 (#3 >= #2 on mean pooled R²) passes there."""
    better = {**DBASE, "ma_full_rc": 0.36}
    d = _dec(R, better, better, r2_ft={"ma_full_rc": 0.31})           # G7 fails on F-T only (0.31 < 0.34)
    assert d["g7"]["F-A"]["pass"] and not d["g7"]["F-T"]["pass"]
    assert d["c_single"] == {"F-A": "ma_full_rc", "F-T": "ma_full"}
    d = _dec(R, better, better, r2_fa={"ma_full_rc": 0.31})           # G7 fails on F-A only
    assert not d["g7"]["F-A"]["pass"] and d["g7"]["F-T"]["pass"]
    assert d["c_single"] == {"F-A": "ma_full", "F-T": "ma_full_rc"}
    d = _dec(R, better, better, r2_fa={"ma_full_rc": 0.34}, r2_ft={"ma_full_rc": 0.34})   # G7: 0.34 >= 0.34
    assert d["g7"]["F-A"]["pass"] and d["g7"]["F-T"]["pass"]
    assert d["c_single"] == {"F-A": "ma_full_rc", "F-T": "ma_full_rc"}


def test_a20a_decisions_ens_f_member_takes_3_only_if_g7_passes_on_both_tracks(R):
    """M12: #3 becomes ens_f's member only if G7 passes on F-A AND F-T, whatever the mean selection score."""
    better = {**DBASE, "ma_full_rc": 0.36}
    assert _dec(R, better, better)["ens_f_member"] == "ma_full_rc"
    for shifts in ({"r2_ft": {"ma_full_rc": 0.31}}, {"r2_fa": {"ma_full_rc": 0.31}},
                   {"r2_fa": {"ma_full_rc": 0.31}, "r2_ft": {"ma_full_rc": 0.31}}):
        d = _dec(R, better, better, **shifts)
        assert d["ens_f_member"] == "ma_full", shifts
    # G6 removes C-single, never membership
    g6 = {**DBASE, "ma_full_rc": 0.36, "knn_mat": {t: (0.50 if i < 4 else 0.30) for i, t in enumerate(TG["F-A"])}}
    d = R.decisions({"F-A": _dtable(g6, TG["F-A"]), "F-T": _dtable({**DBASE, "ma_full_rc": 0.36}, TG["F-T"])}, TG)
    assert d["g6"]["fires"] and d["c_single"] == {"F-A": None, "F-T": None} and d["ens_f_member"] == "ma_full_rc"


# ------------------------------------------------------------------------------------------------ V4: swap pool
DESCRIPTIVE = ("lgbm_full_tuned__cctx", "rf__community", "rf__cctx", "region_offset", "region_offset_cv", "bens_top3",
               "pool_mean", "climatology", "nearest_station", "mo_rf")


def test_a20a_no_descriptive_model_enters_the_french_swap_pool(R):
    from sentinel.models.bioassess import fdev as FV

    idx = pd.Index([f"s{i}" for i in range(5)])
    t1, t2 = "ph__pm30d", "log10_cond25_us_cm__pm30d"
    val = {"wapls2": (0.20, 0.20), "wapls2_dia": (0.25, 0.10), "knn_mat": (0.30, 0.30), "knn_mat_2a": (0.10, 0.35),
           "memlm_authors": (0.22, 0.22), "bioinfer": (0.21, 0.21),
           **{m: (0.90, 0.90) for m in DESCRIPTIVE + FV.MEMBERS_F}}
    preds = {m: pd.DataFrame({t1: np.full(5, k + 0.5), t2: np.full(5, k + 0.25)}, index=idx)
             for k, m in enumerate(val)}
    sc = {m: {t1: {"selection_component": a}, t2: {"selection_component": b}} for m, (a, b) in val.items()}
    single = R.listed_singles(preds, sc, [t1, t2])
    assert set(single) == {"wapls2", "knn_mat", "memlm", "bioinfer"}
    assert single["wapls2"][t1].equals(preds["wapls2_dia"][t1]) and single["wapls2"][t2].equals(preds["wapls2"][t2])
    assert single["knn_mat"][t2].equals(preds["knn_mat_2a"][t2])
    dev = {m: {t: (max(sc[v][t]["selection_component"] for v in R.FAMILIES[m] if v in sc) if m in R.FAMILIES
                   else sc[m][t]["selection_component"]) for t in (t1, t2)} for m in single}
    _, chosen = FV.rule_controls(FV.MEMBERS_F, {**single, **{m: preds[m] for m in FV.MEMBERS_F}}, dev,
                                 eligible=list(single))
    assert chosen == {t1: "knn_mat", t2: "knn_mat"}
    assert set(single) <= {"wapls2", "knn_mat", "memlm", "bioinfer"} and set(chosen.values()) <= set(single)


def test_a20a_no_descriptive_model_enters_the_uk_swap_pool(monkeypatch, tmp_path):
    """The UK #8 matched control's swap partner is WA-PLS2 or kNN-MAT even when a stored descriptive reference
    predicts every row exactly."""
    import test_bioassess_f as T

    from sentinel.core import paths
    from sentinel.models.bioassess import fdev as FV
    from sentinel.models.bioassess import fledger as LG
    from sentinel.models.bioassess import ftrack as F

    spec = importlib.util.spec_from_file_location("ukrun_a20a_v4", ROOT / "scripts/eval/bioassess_f_ukdev.py")
    U = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(U)
    monkeypatch.setattr(U, "round3_guard", lambda a: SHA)
    monkeypatch.setattr(U, "PRED_R3", tmp_path / "pred_r3")
    monkeypatch.setattr(U, "OUT", tmp_path)
    monkeypatch.setattr(LG, "Process", lambda *a, **k: None)
    (tmp_path / "split.json").write_text(json.dumps({
        "pairing": "same SANDRE station", "units": [f"G{i}" for i in range(1, 9)], "n_region_units": 8,
        "final_targets": {"F-A": ["ph"], "F-T": ["ph"], "F-Z": ["ph", "log10_cond"]}}))
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(paths, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(F, "SPLIT_FILE", "split.json")
    monkeypatch.setattr(F, "assert_g4", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(FV, "cost_probes_logged", lambda *a, **k: True)
    D = T._toy()
    S = D.samples
    uk = S.index[(S["source"] == "uk").to_numpy()]

    class Dev:
        areas = ["ukR0", "ukR1"]

        def __init__(self):
            self.D = D

        def test_ids(self, g):
            return uk[(S.loc[uk, "region"] == g).to_numpy()][:6]

        def training_ids(self, g):
            return uk[(S.loc[uk, "region"] != g).to_numpy()]

    monkeypatch.setattr(U, "load_dev", lambda: Dev())
    cols = ["ph__pm30d", "log10_cond25_us_cm__pm30d"]
    for g in Dev.areas:
        te = Dev().test_ids(g)
        y = D.Y.loc[te, cols].astype(float)
        for m in U.UK_REFERENCES_R3:
            (y.fillna(0.0) * 0.0 + 0.1).to_parquet(U.pred_file(m, g, 0, U.PRED_R3))
        for m in ("rf__cctx", "lgbm_full_tuned__cctx"):                 # descriptive, exact
            y.to_parquet(U.pred_file(m, g, 0, U.PRED_R3))
        (y.fillna(0.0) * 0.0 + 3.0).to_parquet(U.pred_file("ma_zs", g, 0, U.PRED_R3))
    ns = types.SimpleNamespace(candidates=True, seed=0, log_registry=False, codepin_sha=SHA, threads=1)
    assert U.stage_table(ns) == 0
    Tb = pd.read_csv(tmp_path / "ukdev_table_r3_candidates.csv")
    partners = set(Tb.loc[Tb["model"] == "fzr_swap", "swap_partner"])
    assert partners and partners <= set(U.UK_SINGLES), partners


# ------------------------------------------------------------------------------------------------ V9: re-check
MEMLM_STUB = r'''
import fcntl, json, os, sys, time
args = sys.argv[1:]
def opt(k):
    return args[args.index(k) + 1] if k in args else None
key = "choose" if args[0] == "choose-form" else "/".join(str(opt(k)) for k in ("--track", "--variant", "--form",
                                                                                  "--targets", "--units"))
if args[0] == "choose-form":
    open(os.environ["STUB_CHOSEN"], "w").write(json.dumps({"form": "hellinger"}))
time.sleep(0.05)
with open(os.environ["STUB_LOG"], "a") as fh:
    fcntl.flock(fh, fcntl.LOCK_EX)
    fh.write(json.dumps({"key": key}) + "\n")
'''

# `mkdir` on PATH that, when a lane creates a claim matching SHIM_RE, first writes that item's done marker: exactly
# "another lane finished the item between this lane's done check and its claim".
SHIM = r'''#!/usr/bin/env bash
for a in "$@"; do
  case "$a" in
    */claim_*) id="${a##*/claim_}"
      if [ -n "${SHIM_RE:-}" ] && [[ "$id" =~ $SHIM_RE ]] && [ ! -e "$(dirname "$a")/done_$id" ]; then
        touch "$(dirname "$a")/done_$id"
      fi ;;
  esac
done
exec REALMKDIR "$@"
'''


def _shim(d):
    import shutil

    b = d / "bin"
    b.mkdir(parents=True, exist_ok=True)
    (b / "mkdir").write_text(SHIM.replace("REALMKDIR", shutil.which("mkdir")))
    (b / "mkdir").chmod(0o755)
    return str(b) + os.pathsep + os.environ["PATH"]


@pytest.mark.parametrize("script", ["bioassess_r3_memlm_units_20.sh", "bioassess_r3_memlm_units_20b.sh"])
def test_a20a_a_memlm_item_finished_between_check_and_claim_is_never_run(tmp_path, script):
    d = tmp_path / "w"
    d.mkdir()
    (d / "stub.py").write_text(MEMLM_STUB)
    (d / "loadavg").write_text("10 10 10 1/1 1\n")
    env = {**os.environ, "PATH": _shim(d), "MEM": str(d / "stub.py"), "RUNS": str(d / "runs"), "MARK": str(d / "m"),
           "FL": str(d / "loop.log"), "UL": str(d / "uk.log"), "LOG": str(d / "l.log"), "OUTD": str(d / "out"),
           "CHOSEN": str(d / "chosen.json"), "STUB_CHOSEN": str(d / "chosen.json"), "LOADAVG_FILE": str(d / "loadavg"),
           "POLL": "1", "KILL_S": "60", "STUB_LOG": str(d / "stub.jsonl"), "CONF_FA": "a", "CONF_FT": "c",
           "CONF_FZ": "z", "UNITS": "G1 G2", "SHIM_RE": r"^(F-A_inv_proportion_a_G1|F-T_dia_hellinger_c_G2)$"}
    rcs, outs = _run(EV / script, env, ("M1",), timeout=300)
    assert rcs == [0], outs
    keys = [json.loads(x)["key"] for x in (d / "stub.jsonl").read_text().splitlines()]
    assert "F-A/inv/proportion/a/G1" not in keys and "F-T/dia/hellinger/c/G2" not in keys, keys
    assert "F-A/inv/hellinger/a/G1" in keys and "F-T/dia/hellinger/c/G1" in keys and "choose" in keys


def test_a20a_a_uk_area_finished_between_check_and_claim_is_never_run(tmp_path):
    env = _env(tmp_path, TRACK_AREAS_UK=",".join(AREAS[:3]))
    slug = AREAS[1].replace(" ", "_").replace("&", "_").replace(".", "_")
    env["PATH"] = _shim(tmp_path)
    env["SHIM_RE"] = f"^UK_b2_lgbm_zs_{slug}$"
    rcs, outs = _run(MEMBERS, env, ("T1",), work="UK")
    assert rcs == [0], outs
    keys = [r["key"] for r in _recs(tmp_path)]
    assert sorted(keys) == sorted(f"UK/b2_lgbm_zs/{g}" for g in (AREAS[0], AREAS[2])), keys
