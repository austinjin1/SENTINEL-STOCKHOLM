#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Pre-flight of the single M2S/test look, run immediately before its claim (O21 extends to M2S, O30 F2; R-24; R-25;
the round-3 runbook). Read-only: it claims nothing, loads no protected row and writes nothing.

It prints, from command output, and refuses (exit 2, ``REFUSED``) unless every check holds:
1. ``git rev-parse HEAD`` equals ``--expect-head`` (the commit that carries FREEZE_orbit_S.json, named in the go);
2. sha256 of ``docs/preregistration/FREEZE_orbit_S.json`` equals ``--expect-freeze``;
3. ``looks.load_freeze()`` accepts it (status, authorisation, candidate, stamps, split, manifest, v1 weights, C-1,
   scoring-code hash);
4. the FREEZE, the candidate, the M2S O19 script, the Test-S lock files, the split report, the scene-flag file and
   every file of the scoring-code closure are tracked and identical to HEAD;
5. every artefact re-hashes as the look checks it (``orbitv2_test_s.check_artifacts``: v1 checkpoints = the v1
   freeze's, the 9 v2 networks, the comparator set, conformal, scene flags), the 9 SSL pretrain networks, the data
   pins and the third-party environment;
6. ``units.py`` and ``orbitv2_units.py`` hashes are printed (lead rule: pasted before any M2S run that uses them) and
   the Test-S lock's code hashes are unchanged;
7. R-24: the M2S look folder is empty or absent and neither ``orbit_TEST_S_<v>`` nor its ``_wbsens`` experiment has a
   registry row; the v1 looks are finished (scored or aborted), never in progress;
8. the M2S O19 script's current sha256 has a pin row (``orbit_round3/m2s_wb_sensitivity_pin``);
9. R-25: at least 60 GB free on the disk of the runs root.

    python -B scripts/adhoc/orbit/orbit_r3_m2s_preflight.py --expect-head <sha> --expect-freeze <sha256>
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from sentinel.core import paths  # noqa: E402
from sentinel.models.orbit import guard as G1  # noqa: E402
from sentinel.models.orbit import testlook as TL1  # noqa: E402
from sentinel.models.orbit_v2 import looks as LK  # noqa: E402

FREEZE = "docs/preregistration/FREEZE_orbit_S.json"
CANDIDATE = "docs/preregistration/orbit_S_freeze_candidate.json"
O19_SCRIPT = "scripts/adhoc/orbit/orbit_m2s_wb_sensitivity.py"
O19_PIN = "orbit_round3/m2s_wb_sensitivity_pin"
LOCK_FILES = ("docs/preregistration/orbit_testS_lock_20261209.json", "docs/preregistration/orbit_testS_ids_20261209.txt",
              "docs/preregistration/orbit_testS_nonlake_ids_20261209.txt", "scripts/data/orbitv2_testS_lock.py")
COUNT_FILES = ("docs/preregistration/orbit_split_report_dev_v5m.json",
               "docs/preregistration/orbit_testS_scene_flags_dev_v5m.csv")
UNITS_FILES = ("sentinel/models/orbit_v2/units.py", "scripts/train/orbitv2_units.py")
MIN_FREE_GB = 60


class Refused(RuntimeError):
    pass


def sh(*cmd) -> str:
    return subprocess.run(cmd, cwd=REPO, check=True, capture_output=True, text=True).stdout.strip()


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_test_s():
    spec = importlib.util.spec_from_file_location("orbitv2_test_s_pf", REPO / "scripts/eval/orbitv2_test_s.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def registry(match: str) -> list[dict]:
    reg = REPO / "results" / "registry.jsonl"
    with reg.open() as fh:
        return [json.loads(line) for line in fh if match in line]


def look_state(version: str) -> dict:
    d = LK.look_dir(LK.LOOKS[0])
    exp = LK.experiment(LK.LOOKS[0], version)
    return {"dir": str(d), "files": LK.folder_entries(LK.LOOKS[0]), "registry_rows": LK.registry_rows(exp),
            "wbsens_rows": LK.registry_rows(exp + "_wbsens")}


def v1_state(look: str, version: str) -> dict:
    d = TL1.look_dir(look)
    files = sorted(p.relative_to(d).as_posix() for p in d.rglob("*")) if d.is_dir() else []
    return {"look": look, "files": len(files), "registry_rows": TL1.registry_rows(TL1.experiment(look, version)),
            "finished": any((d / f).exists() for f in ("SCORED.json", "ABORTED.json"))}


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


def preflight(expect_head: str, expect_freeze: str, *, log=print) -> dict:
    head = sh("git", "rev-parse", "HEAD")
    log(f"$ git rev-parse HEAD\n{head}")
    if len(expect_head) < 7 or not head.startswith(expect_head):
        raise Refused(f"HEAD {head} is not the commit of the go ({expect_head})")
    fz = sha(REPO / FREEZE)
    log(f"$ sha256sum {FREEZE}\n{fz}  {FREEZE}")
    if fz != expect_freeze:
        raise Refused(f"FREEZE sha256 {fz} is not the go's {expect_freeze}")
    freeze = LK.load_freeze()
    log(f"load_freeze: OK status={freeze['status']} candidate={freeze['candidate_sha256'][:12]}… "
        f"code={freeze['scoring_code_sha256'][:12]}… authorised={freeze['authorised']}")
    tracked = [FREEZE, CANDIDATE, O19_SCRIPT, *LOCK_FILES, *COUNT_FILES] + LK.frozen_files()
    sh("git", "ls-files", "--error-unmatch", *tracked)                 # raises if any is untracked
    changed = sh("git", "diff", "--name-only", "HEAD", "--", *tracked)
    if changed:
        raise Refused(f"working tree differs from HEAD in: {changed.splitlines()[:5]}")
    log(f"git: {len(tracked)} files tracked and == HEAD")
    TS = load_test_s()
    info = TS.check_artifacts(freeze)
    log(f"artifacts: OK (v1 networks {info['n_v1']}, fit scheme {info['fit_scheme']}, scene flags "
        f"{len(info['scene_flags'])} rows, weights {sorted(freeze['weights_sha256'])})")
    for name, want in (freeze.get("ssl_pretrain_sha256") or {}).items():
        got = sha(paths.RUNS_ROOT / "orbit/v2/pretrain" / name)
        if got != want:
            raise Refused(f"SSL pretrain network {name}: {got[:12]} != {want[:12]}")
    log(f"ssl pretrain: {len(freeze.get('ssl_pretrain_sha256') or {})} networks OK")
    LK.verify_data_pins(freeze)
    env = G1.verify_environment(freeze)
    log(f"data pins: OK; environment: OK {env}")
    for f in UNITS_FILES:
        log(f"$ sha256sum {f}\n{sha(REPO / f)}  {f}")
    lock = json.loads((REPO / LOCK_FILES[0]).read_text())
    bad = [k for k, v in lock["code_sha256"].items() if sha(REPO / k.replace("REPO:", "")) != v]
    if bad:
        raise Refused(f"Test-S lock code changed since the lock: {bad}")
    log(f"Test-S lock code hashes: {len(lock['code_sha256'])} unchanged")
    me = look_state(freeze["data_version"])
    log(f"R-24 {LK.LOOKS[0]}: {json.dumps(me)}")
    if me["files"] or me["registry_rows"] or me["wbsens_rows"]:
        raise Refused("the M2S look folder is not empty or its experiments hold rows: the look was used")
    for look in TL1.LOOKS:
        st = v1_state(look, "dev_v5")
        log(f"R-24 {look}: {json.dumps(st)}")
        if (st["files"] or st["registry_rows"]) and not st["finished"]:
            raise Refused(f"{look} is in progress: one look at a time")
    o19 = sha(REPO / O19_SCRIPT)
    pins = [r for r in registry(O19_PIN) if r.get("experiment") == O19_PIN and (r.get("extra") or {}).get("sha256") == o19]
    if not pins:
        raise Refused(f"M2S O19 script sha256 {o19[:12]}… has no pin row")
    log(f"O19 pin: {pins[0]['id']} {pins[0]['timestamp']} sha256 {o19}")
    gb = free_gb(paths.RUNS_ROOT)
    log(f"disk free under {paths.RUNS_ROOT}: {gb:.1f} GB")
    if gb < MIN_FREE_GB:
        raise Refused(f"{gb:.1f} GB free < {MIN_FREE_GB} GB (R-25)")
    return {"look": LK.LOOKS[0], "head": head, "freeze_sha256": fz, "o19_pin": pins[0]["id"], "free_gb": round(gb, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--expect-head", required=True)
    ap.add_argument("--expect-freeze", required=True)
    a = ap.parse_args(argv)
    try:
        res = preflight(a.expect_head, a.expect_freeze)
    except (Refused, LK.ProtectedDataError, subprocess.CalledProcessError, SystemExit, FileNotFoundError) as e:
        print(f"REFUSED: {type(e).__name__}: {e}")
        return 2
    print(f"PRE-FLIGHT PASS {json.dumps(res)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
