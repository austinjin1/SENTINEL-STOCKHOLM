# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Addendum_19a (M5-F round 3): the tuned-GBM references run one target per pass, launcher only (lead, 2026-12-09).
Each test fails on addendum_19, where these launchers do not exist. The per-target test fits the real tuned GBM on
the toy design. The lane tests use a stand-in for the runner that records every pass. No registry is written (the
runner fixture sandboxes it)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "scripts/eval"
sys.path.insert(0, str(ROOT / "tests"))

from test_bioassess_f_fdev_runner import R, _designs, _label, _ns, _split  # noqa: E402,F401

TUNED_SH = EV / "bioassess_r3_tuned_units_19a.sh"
CPU_SH = EV / "bioassess_r3_postg4_cpu_19a.sh"
SHA = "f" * 64
T1, T2 = "ph__pm30d", "log10_cond25_us_cm__pm30d"
UNITS8 = ("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8")


# ------------------------------------------------------------------------------------------------ per-target passes
def test_a19a_a_per_target_pass_stores_exactly_what_a_full_pass_stores(R, tmp_path):
    """Bitwise, the real tuned GBM on the toy: one pass over both targets, against one pass per target. A unit counts
    as stored only once its file holds every target."""
    _, D = _designs(R)
    _label(R, D, _split(tmp_path / "split.json", units=UNITS8))
    m = "lgbm_full_tuned__community"
    assert R.stage_refs(_ns(track="F-A", models=m, units="G1", targets=f"{T1},{T2}")) == 0
    full = pd.read_parquet(R.pred_file("F-A", m, "G1"))
    R.pred_file("F-A", m, "G1").unlink()
    assert R.stage_refs(_ns(track="F-A", models=m, units="G1", targets=T1)) == 0
    assert R.stored("F-A", m, ["G1"], [T1, T2]) is None                          # one target: not stored for G5
    assert list(R.stored_targets("F-A", m, ["G1"], [T1, T2]).columns) == [T1]
    assert R.stage_refs(_ns(track="F-A", models=m, units="G1", targets=T2)) == 0
    per = pd.read_parquet(R.pred_file("F-A", m, "G1"))
    assert R.stored("F-A", m, ["G1"], [T1, T2]) is not None                       # both targets: stored
    for t in (T1, T2):
        a, b = full[t].to_numpy(), per[t].reindex(full.index).to_numpy()
        assert a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True)          # bitwise equal
        assert np.isfinite(a).all()


# ------------------------------------------------------------------------------------------------ lanes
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


def _env(tmp_path, **kw):
    (tmp_path / "stub.py").write_text(STUB)
    (tmp_path / "loadavg").write_text("10 10 10 1/1 1\n")
    env = {**os.environ, "S": str(tmp_path / "stub.py"), "RUNS": str(tmp_path / "runs"),
           "MARK": str(tmp_path / "mark"), "BASE_MARK": str(tmp_path / "base"), "FL": str(tmp_path / "loop.log"),
           "LOG": str(tmp_path / "lanes.log"), "LOADAVG_FILE": str(tmp_path / "loadavg"), "POLL": "1", "KILL_S": "60",
           "TRACK_TARGETS_FA": "a b", "TRACK_TARGETS_FT": "c", "TRACK_TARGETS_FZ": "z", "TUNED_FAFT": "m1 m2",
           "TUNED_FZ": "m3", "STUB_LOG": str(tmp_path / "stub.jsonl"), "CUDA_VISIBLE_DEVICES": "0"}
    env.update(kw)
    return env


def _records(tmp_path):
    f = tmp_path / "stub.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


@pytest.mark.skip(reason="addendum_19a is withdrawn (ruling cd0b3e328877); its launcher has a claim race (an item "
                         "finished meanwhile could run twice), fixed and tested in addendum_20's member launcher")
def test_a19a_lanes_run_each_target_once_one_target_of_a_model_at_a_time_and_resume_a_killed_pass(tmp_path):
    env = _env(tmp_path, STUB_KILL_ONCE="F-A/m1/b")
    ps = [subprocess.Popen(["bash", str(TUNED_SH), SHA, lane, "extra"], env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, text=True) for lane in ("T1", "T2", "T3")]
    outs = [p.communicate(timeout=600) for p in ps]
    assert [p.returncode for p in ps] == [0, 0, 0], outs
    R_ = _records(tmp_path)
    want = ["F-A/m1/a", "F-A/m1/b", "F-A/m2/a", "F-A/m2/b", "F-T/m1/c", "F-T/m2/c", "F-Z/m3/z"]
    ok = sorted(r["key"] for r in R_ if r["rc"] == 0)
    assert ok == sorted(want)                                       # every item once: no double claim
    killed = [r for r in R_ if r["key"] == "F-A/m1/b"]
    assert [r["rc"] for r in killed] == [124, 0]                    # killed at the limit, then resumed
    assert all(r["cuda"] == "" for r in R_)                         # CPU only
    for tr, mm in {(r["key"].split("/")[0], r["key"].split("/")[1]) for r in R_}:
        iv = sorted((r["start"], r["end"]) for r in R_ if r["key"].startswith(f"{tr}/{mm}/"))
        assert all(b[0] >= a[1] for a, b in zip(iv, iv[1:]))         # one target of a model at a time
    log = (tmp_path / "loop.log").read_text()
    assert "killed at the limit (124); resumed" in log
    assert len(set(re.findall(r"tuned_19a (T\d) \S+ pass 1", log))) >= 2        # the work is shared


def test_a19a_the_lane_cap_is_6_and_the_modes(tmp_path):
    env = _env(tmp_path)
    for lane, mode in (("T7", "extra"), ("T1", "fast")):
        r = subprocess.run(["bash", str(TUNED_SH), SHA, lane, mode], env=env, capture_output=True, text=True)
        assert r.returncode == 2
    src = TUNED_SH.read_text()
    assert 'export CUDA_VISIBLE_DEVICES=""' in src and '--targets "$4"' in src
    assert '[ "$MODE" = base ] && echo "$pid" > "$BASE_MARK/active_base_$LANE"' in src   # base passes are counted


# ------------------------------------------------------------------------------------------------ the CPU part
def _expand(script: Path, worker: str) -> list[str]:
    """The model list a launcher gives a worker, by running its own list functions."""
    src = script.read_text()
    funcs = "\n".join(re.findall(r"^(?:variants|untuned)\(\) \{.*?^\}", src, re.M | re.S))
    defs = "\n".join(re.findall(r"^(?:TUNED|REFS_FA|RD_FZ)=.*$", src, re.M))
    call = re.search(r'^\s*worker "?' + worker + r'[^ ]*"? "\$T"? ?(.*)$', src, re.M) if worker != "cz" else \
        re.search(r"^worker cz F-Z (.*)$", src, re.M)
    expr = call.group(1).strip()
    out = subprocess.run(["bash", "-c", f"{funcs}\n{defs}\nT=F-A\necho {expr}"], capture_output=True, text=True)
    return out.stdout.strip().split(",")


def test_a19a_the_cpu_part_runs_every_untuned_model_of_postg4_cpu_19():
    tuned = {"f_lgbm_member", "lgbm_full_tuned_2a__cctx", "lgbm_full_tuned__community", "lgbm_full_tuned__cctx",
             "lgbm_full_tuned__coords", "lgbm_full_tuned__nocoords", "lgbm_full_tuned_2a__coords",
             "lgbm_full_tuned_2a__nocoords", "b2_lgbm_zs"}
    old_sh = EV / "bioassess_r3_postg4_cpu_19.sh"
    for w in ("c1", "cz"):
        old, new = _expand(old_sh, w), _expand(CPU_SH, w)
        assert new == [m for m in old if m not in tuned] and len(new) < len(old)
    src = TUNED_SH.read_text()
    faft = re.search(r'TUNED_FAFT:=([^}"]*)', src).group(1).split()
    fz = re.search(r'TUNED_FZ:=([^}"]*)', src).group(1).split()
    assert set(faft) | set(fz) == tuned                              # every tuned model has a tuned lane
    cmds = "\n".join(x for x in CPU_SH.read_text().splitlines() if not x.lstrip().startswith("#"))
    assert "fma_loop" not in cmds and "sentinel.core.gpu" not in cmds
