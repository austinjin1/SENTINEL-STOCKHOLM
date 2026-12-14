# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Addendum_19 (M5-F round 3): the per-unit MEMLM launcher and the CPU part of the post-G4 run, scheduling only (lead,
2026-12-08). Each test fails on addendum_18a, where these launchers do not exist. A stand-in for the MEMLM runner
records every pass; nothing real is fitted, and no registry is written."""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "scripts/eval"
UNITS_SH = EV / "bioassess_r3_memlm_units_19.sh"
RULES_SH = EV / "bioassess_r3_cpu_rules_19.sh"
CPU_SH = EV / "bioassess_r3_postg4_cpu_19.sh"
SHA = "f" * 64

STUB = r'''
import fcntl, json, os, sys, time
args = sys.argv[1:]
def opt(k):
    return args[args.index(k) + 1] if k in args else None
key = "/".join(str(opt(k)) for k in ("--track", "--variant", "--form", "--targets", "--units"))
start, rc = time.time(), 0
if args[0] == "choose-form":
    key = "choose"
    with open(os.environ["STUB_CHOSEN"], "w") as fh:
        fh.write(json.dumps({"form": "hellinger"}))
if args[0] == "run" and key == os.environ.get("STUB_FAIL_ONCE"):
    marker = os.environ["STUB_LOG"] + ".once"
    if not os.path.exists(marker):
        open(marker, "w").close()
        rc = 124                                  # as if killed at the limit
time.sleep(float(os.environ.get("STUB_SLEEP", "0.3")))
with open(os.environ["STUB_LOG"], "a") as fh:
    fcntl.flock(fh, fcntl.LOCK_EX)
    fh.write(json.dumps({"key": key, "start": start, "end": time.time(), "rc": rc,
                         "cuda": os.environ.get("CUDA_VISIBLE_DEVICES", "UNSET")}) + "\n")
sys.exit(rc)
'''


def _env(tmp_path, load="10.0", **kw):
    (tmp_path / "stub.py").write_text(STUB)
    (tmp_path / "loadavg").write_text(f"{load} {load} {load} 1/1 1\n")
    env = {**os.environ, "MEM": str(tmp_path / "stub.py"), "RUNS": str(tmp_path / "runs"),
           "MARK": str(tmp_path / "mark"), "FL": str(tmp_path / "loop.log"), "UL": str(tmp_path / "uk.log"),
           "LOG": str(tmp_path / "lanes.log"), "OUTD": str(tmp_path / "out"), "CHOSEN": str(tmp_path / "chosen.json"),
           "LOADAVG_FILE": str(tmp_path / "loadavg"), "POLL": "1", "KILL_S": "60", "CONF_FA": "a b", "CONF_FT": "c",
           "CONF_FZ": "z", "UNITS": "G1 G2", "STUB_LOG": str(tmp_path / "stub.jsonl"),
           "STUB_CHOSEN": str(tmp_path / "chosen.json"), "CUDA_VISIBLE_DEVICES": "0"}
    env.update(kw)
    return env


def _lane(env, lane, mode="extra"):
    return subprocess.Popen(["bash", str(UNITS_SH), SHA, lane, mode], env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)


def _records(tmp_path):
    f = tmp_path / "stub.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


def _expected(fa=("a", "b"), ft=("c",), fz=("z",), units=("G1", "G2"), form="hellinger"):
    a = [f"F-A/inv/{f}/{t}/{g}" for t in fa for g in units for f in ("proportion", "hellinger")]
    b = [f"F-T/inv/{form}/{t}/{g}" for t in ft for g in units]
    b += [f"{tr}/{v}/{form}/{t}/{g}" for tr, ts in (("F-A", fa), ("F-T", ft)) for t in ts for g in units
          for v in ("dia", "2a")]
    b += [f"F-Z/{v}/{form}/{t}/None" for t in fz for v in ("inv", "dia", "2a")]
    return a, b


# ------------------------------------------------------------------------------------------------ claims, order
def test_a19_each_unit_is_claimed_once_variants_wait_and_lanes_are_cpu_only(tmp_path):
    env = _env(tmp_path)
    ps = [_lane(env, m) for m in ("M1", "M2", "M3")]
    outs = [p.communicate(timeout=600) for p in ps]
    assert [p.returncode for p in ps] == [0, 0, 0], outs
    R = _records(tmp_path)
    a, b = _expected()
    runs = [r for r in R if r["key"] != "choose"]
    assert sorted(r["key"] for r in runs) == sorted(a + b)            # every unit once: no double fit
    assert [r["key"] for r in R].count("choose") == 1
    assert all(r["cuda"] == "" for r in R)                            # CPU only, whatever the caller's setting
    by = {r["key"]: r for r in R}
    choose_end = by["choose"]["end"]
    assert all(by[k]["end"] <= by["choose"]["start"] for k in a)       # D-4 first: every F-A unit in both forms
    for k in b:
        assert by[k]["start"] >= choose_end                          # then only the chosen form
        tr, v, f, t, g = k.split("/")
        if v != "inv":                                               # B7: the invertebrate unit is stored first
            assert by[k]["start"] >= by[f"{tr}/inv/{f}/{t}/{g}"]["end"]
    log = (tmp_path / "loop.log").read_text()
    assert len(set(re.findall(r"memlm_19 (M\d) \S+ pass 1", log))) >= 2          # the work is shared by lanes


def test_a19_a_killed_unit_resumes_and_a_dead_lanes_claim_is_taken_over(tmp_path):
    env = _env(tmp_path, CONF_FA="a", CONF_FT="", CONF_FZ="", UNITS="G1",
               STUB_FAIL_ONCE="F-A/inv/proportion/a/G1")
    mark = tmp_path / "mark"
    mark.mkdir()
    (mark / "claim_F-A_inv_hellinger_a_G1").mkdir()                  # a dead lane's claim, its pass still running
    (mark / "claim_F-A_inv_hellinger_a_G1" / "owner").write_text("M9 999999\n")
    sleeper = subprocess.Popen(["sleep", "6"])
    (mark / "claim_F-A_inv_hellinger_a_G1" / "pass_pid").write_text(f"{sleeper.pid}\n")
    p = _lane(env, "M1")
    out = p.communicate(timeout=300)
    sleeper.wait()
    assert p.returncode == 0, out
    R = _records(tmp_path)
    first = [r for r in R if r["key"] == "F-A/inv/proportion/a/G1"]
    assert [r["rc"] for r in first] == [124, 0]                      # killed at the limit, then resumed
    hell = [r for r in R if r["key"] == "F-A/inv/hellinger/a/G1"]
    assert len(hell) == 1 and sleeper.poll() is not None
    log = (tmp_path / "loop.log").read_text()
    assert "killed at the limit (124); resumed" in log and "takes over F-A_inv_hellinger_a_G1" in log


# ------------------------------------------------------------------------------------------------ load gate
def test_a19_load_gate_and_m5_budget():
    def sh(load, expr):
        return subprocess.run(["bash", "-c", f'LOADAVG_FILE=<(echo "{load} 0 0 1/1 1"); . "{RULES_SH}"; {expr}'],
                              capture_output=True, text=True).returncode == 0
    assert sh("59.9", "below_start") and not sh("60.0", "below_start")       # an extra lane starts only below 60
    assert sh("80.1", "above_stop") and not sh("80.0", "above_stop")         # and stops above 80
    assert sh(0, "slot_ok 59 2") and not sh(0, "slot_ok 59 3")               # M5's budget: 3 workers below 60
    assert sh(0, "slot_ok 60 1") and not sh(0, "slot_ok 60 2")               # 2 from 60 to 80
    assert sh(0, "slot_ok 80 1") and not sh(0, "slot_ok 80.5 0")             # none above 80


def test_a19_an_extra_lane_starts_below_60_and_stops_above_80_at_a_pass_boundary(tmp_path):
    env = _env(tmp_path, load="70", CONF_FA="a", CONF_FT="", CONF_FZ="", UNITS="G1", STUB_SLEEP="2")
    p = _lane(env, "M3")
    time.sleep(4)
    assert _records(tmp_path) == [] and p.poll() is None             # load 70: not started
    (tmp_path / "loadavg").write_text("10 10 10 1/1 1\n")
    t0 = time.time()
    while not (tmp_path / "loop.log").exists() or " pass 1" not in (tmp_path / "loop.log").read_text():
        assert time.time() - t0 < 60
        time.sleep(0.2)
    (tmp_path / "loadavg").write_text("85 85 85 1/1 1\n")             # during the first pass
    time.sleep(6)
    assert len(_records(tmp_path)) == 1                              # the pass ended; no new pass above 80
    assert "stopped above load 80" in (tmp_path / "loop.log").read_text()
    (tmp_path / "loadavg").write_text("70 70 70 1/1 1\n")
    time.sleep(3)
    assert len(_records(tmp_path)) == 1                              # 70 is not below 60: still stopped
    (tmp_path / "loadavg").write_text("50 50 50 1/1 1\n")
    out = p.communicate(timeout=300)
    assert p.returncode == 0, out
    assert "resumes" in (tmp_path / "loop.log").read_text()
    assert len([r for r in _records(tmp_path) if r["key"] != "choose"]) == 4     # 2 D-4 units, then dia and 2a


# ------------------------------------------------------------------------------------------------ lanes
def test_a19_the_lane_cap_is_6_and_a_lane_runs_once(tmp_path):
    env = _env(tmp_path, load="70")
    r = subprocess.run(["bash", str(UNITS_SH), SHA, "M7", "extra"], env=env, capture_output=True, text=True)
    assert r.returncode == 2 and "cap 6" in r.stderr
    r = subprocess.run(["bash", str(UNITS_SH), SHA, "M1", "fast"], env=env, capture_output=True, text=True)
    assert r.returncode == 2
    p = _lane(env, "M1")                                             # waits below its gate, holding lane M1
    time.sleep(2)
    r = subprocess.run(["bash", str(UNITS_SH), SHA, "M1", "extra"], env=env, capture_output=True, text=True)
    assert r.returncode == 2 and "already running" in r.stderr
    p.send_signal(signal.SIGTERM)
    p.wait(timeout=30)


def test_a19_base_lane_passes_are_counted_by_live_marker(tmp_path):
    (tmp_path / "active_base_M1").write_text(f"{os.getpid()}\n")       # a live pass
    (tmp_path / "active_base_M2").write_text("999999\n")               # gone
    r = subprocess.run(["bash", "-c", f'. "{RULES_SH}"; base_markers_live "{tmp_path}"'], capture_output=True,
                       text=True)
    assert r.stdout.strip() == "1"
    src = UNITS_SH.read_text()
    assert '[ "$MODE" != extra ] && echo "$pid" > "$MARK/active_base_$LANE"' in src   # extra lanes write none
    assert 'export CUDA_VISIBLE_DEVICES=""' in src


# ------------------------------------------------------------------------------------------------ CPU part
def test_a19_postg4_cpu_part_runs_the_same_references_and_no_gpu_or_plan_stage():
    assert subprocess.run(["bash", "-n", str(CPU_SH)]).returncode == 0
    new, old = CPU_SH.read_text(), (EV / "bioassess_r3_postg4_18.sh").read_text()
    for pat in (r"^REFS_FA=.*$", r"\$\(variants @fr [^)]*\)", r"^RD_FZ=.*$", r'"pool_mean,month_clim[^"]*idx_ols[^"]*"'):
        assert re.findall(pat, new, re.M) == re.findall(pat, old, re.M) != []      # the same work
    cmds = "\n".join(x for x in new.splitlines() if not x.lstrip().startswith("#"))
    assert "fma_loop" not in cmds and "sentinel.core.gpu" not in cmds and 'CUDA_VISIBLE_DEVICES=""' in cmds
    for stage in ("variant-plan", "region-offset", " table ", "decide", "--candidates"):
        assert stage not in cmds
    assert '. "$HERE/bioassess_r3_cpu_rules_19.sh"' in cmds and "wait_slot \"$MARK\" \"$SHA\"" in cmds
