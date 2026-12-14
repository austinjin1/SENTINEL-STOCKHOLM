#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Write ``docs/preregistration/FREEZE_orbit_S.json`` for the reviewed M2S/test candidate (arch-v2 amendment §5: only
the lead writes the freeze, from a reviewed candidate). Run BY THE LEAD, after the freeze review's PASS and the M2S
O19 pin; the lead then commits and pushes and gives the go. No look runs before it.

1. Preconditions (each refuses): the candidate is exactly ``CANDIDATE_SHA``; the scoring-code hash over the closure
   now equals the candidate's; no FREEZE_orbit_S.json exists; the M2S look has no registry row (look experiment and
   ``_wbsens``), no marker and no folder entry; the M2S O19 script (and its tests) are 0444 and its current sha256
   has a pin row that names this candidate; the review file given exists.
2. The FREEZE = the candidate plus the lead's AUTH keys (status FROZEN, authorised_by, authorised, candidate_sha256),
   checked to differ from the candidate in AUTH keys only, written with O_EXCL and mode 0444.
3. Post-write checks, all as the look makes them before its claim: ``looks.load_freeze()``, ``verify_data_pins``,
   ``guard.verify_environment``, ``orbitv2_test_s.check_artifacts`` and the R-18b completeness check. If any fails,
   the written file is moved aside (``FREEZE_orbit_S.REFUSED_<time>.json`` under sentinel_runs/orbit/round3/) and
   the script exits non-zero: no FREEZE remains.
4. The 0444 list: the FREEZE, the candidate, the M2S code files outside the v1 freeze (``looks.frozen_files`` minus
   v1's), the Test-S lock, count and flag files, and the ad hoc M2S scripts and tests are set to 0444 and listed
   with their sha256 in sentinel_runs/orbit/round3/freeze_S_0444_sha256_<date>.txt.

    python -B scripts/adhoc/orbit/orbit_r3_write_freeze_s.py --review <freeze-review file> --lead-note "<text>" [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from sentinel.core import paths  # noqa: E402
from sentinel.models.orbit import guard as G1  # noqa: E402
from sentinel.models.orbit_v2 import lookextra as LX  # noqa: E402
from sentinel.models.orbit_v2 import looks as LK  # noqa: E402

CANDIDATE_SHA = "55930518c319cd6b479b8973ef74432e609d921774cd46790ed61328268d0116"
O19 = "scripts/adhoc/orbit/orbit_m2s_wb_sensitivity.py"
O19_TESTS = ("tests/test_orbit_m2s_wb_sensitivity.py",)
O19_PIN = "orbit_round3/m2s_wb_sensitivity_pin"
ROUND3 = paths.RUNS_ROOT / "orbit" / "round3"
EXTRA_0444 = ("docs/preregistration/orbit_testS_lock_20261209.json", "docs/preregistration/orbit_testS_ids_20261209.txt",
              "docs/preregistration/orbit_testS_nonlake_ids_20261209.txt", "scripts/data/orbitv2_testS_lock.py",
              "docs/preregistration/orbit_split_report_dev_v5m.json",
              "docs/preregistration/orbit_testS_scene_flags_dev_v5m.csv",
              O19, *O19_TESTS, "scripts/adhoc/orbit/orbit_r3_m2s_wbsens_pin.py",
              "scripts/adhoc/orbit/orbit_r3_m2s_preflight.py", "tests/test_orbit_r3_m2s_preflight.py",
              "scripts/adhoc/orbit/orbit_r3_m2s_candidate.py", "scripts/adhoc/orbit/orbit_r3_write_freeze_s.py",
              "scripts/adhoc/orbit/orbit_r3_power_input.py",
              "tests/test_orbit_v2_testrows.py", "tests/test_orbit_v2_test_s.py", "tests/test_orbit_v2_lookextra.py",
              "tests/test_orbit_v2_split_report.py", "tests/test_orbitv2_conformal.py")


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_test_s():
    spec = importlib.util.spec_from_file_location("orbitv2_test_s_fw", REPO / "scripts/eval/orbitv2_test_s.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def preconditions() -> dict:
    cand_path = LK.CANDIDATE_FILE
    if sha(cand_path) != CANDIDATE_SHA:
        raise SystemExit(f"candidate is {sha(cand_path)[:12]}…, not {CANDIDATE_SHA[:12]}…")
    cand = json.loads(cand_path.read_text())
    code = LK.scoring_code_sha256()
    if code != cand["scoring_code_sha256"]:
        raise SystemExit(f"the scoring code moved: {code[:12]}… != the candidate's {cand['scoring_code_sha256'][:12]}…")
    if LK.FREEZE_FILE.exists():
        raise SystemExit(f"{LK.FREEZE_FILE} exists: the M2S FREEZE is written once")
    exp = LK.experiment(LK.LOOKS[0], cand["data_version"])
    if LK.registry_rows(exp) or LK.registry_rows(exp + "_wbsens") or LK.folder_entries(LK.LOOKS[0]):
        raise SystemExit("the M2S look has registry rows or folder entries: no FREEZE is written after a claim")
    for f in (O19, *O19_TESTS):
        if os.stat(REPO / f).st_mode & 0o222:
            raise SystemExit(f"{f} is writable: it is set to 0444 before its pin")
    o19 = sha(REPO / O19)
    reg = REPO / "results" / "registry.jsonl"
    pins = []
    with reg.open() as fh:
        for line in fh:
            if O19_PIN in line and o19 in line:
                r = json.loads(line)
                ex = r.get("extra") or {}
                if r.get("experiment") == O19_PIN and ex.get("sha256") == o19 and ex.get("candidate_sha256") == CANDIDATE_SHA:
                    pins.append(r["id"])
    if not pins:
        raise SystemExit(f"the M2S O19 script {o19[:12]}… has no pin row naming candidate {CANDIDATE_SHA[:12]}…")
    return {"candidate": cand, "code": code, "o19_sha256": o19, "o19_pin": pins[-1]}


def post_checks(freeze_text: str) -> dict:
    freeze = LK.load_freeze()
    pins = LK.verify_data_pins(freeze)
    env = G1.verify_environment(freeze)
    TS = load_test_s()
    info = TS.check_artifacts(freeze)
    up = LX.under_powered(freeze, TS.expected_endpoints(info["has_track_n"]))
    return {"load_freeze": "OK", "data_pins": len(pins), "environment": env, "v1_networks": info["n_v1"],
            "fit_scheme": info["fit_scheme"], "scene_flags_rows": len(info["scene_flags"]),
            "under_powered_endpoints": sum(len(v) for v in up.values())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review", required=True, help="the freeze review (with its re-check addendum)")
    ap.add_argument("--lead-note", required=True, help="the lead's authorisation text (who, which rows)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    review = Path(a.review)
    if not review.is_file():
        raise SystemExit(f"--review {review} does not exist")
    pre = preconditions()
    body = dict(pre["candidate"])
    body.update({"status": "FROZEN",
                 "authorised_by": (f"{a.lead_note} | M2S/test freeze of candidate {CANDIDATE_SHA[:12]}… after the "
                                   f"independent freeze review ({review.name}, sha256 {sha(review)[:12]}…); M2S O19 "
                                   f"script {pre['o19_sha256'][:12]}… pinned in row {pre['o19_pin']}; the look runs "
                                   "only from the commit carrying this FREEZE and not before the lead's go"),
                 "authorised": time.strftime("%Y-%m-%d"), "candidate_sha256": CANDIDATE_SHA})
    diff = sorted(k for k in set(body) | set(pre["candidate"]) if k not in LK.AUTH_KEYS
                  and body.get(k) != pre["candidate"].get(k))
    if diff:
        raise SystemExit(f"the FREEZE would differ from the candidate in {diff}")
    text = json.dumps(body, indent=1, sort_keys=True) + "\n"
    print(json.dumps({"dry_run": a.dry_run, "candidate_sha256": CANDIDATE_SHA, "scoring_code_sha256": pre["code"],
                      "o19_pin": pre["o19_pin"],
                      "freeze_sha256_if_written": hashlib.sha256(text.encode()).hexdigest()}, indent=1))
    if a.dry_run:
        return 0
    fd = os.open(LK.FREEZE_FILE, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    with os.fdopen(fd, "w") as fh:
        fh.write(text)
    try:
        chk = post_checks(text)
    except BaseException as e:                                 # no FREEZE may remain that the look would refuse
        ROUND3.mkdir(parents=True, exist_ok=True)
        aside = ROUND3 / f"FREEZE_orbit_S.REFUSED_{time.strftime('%Y%m%dT%H%M%S')}.json"
        os.replace(LK.FREEZE_FILE, aside)
        raise SystemExit(f"post-write check failed ({type(e).__name__}: {e}); moved to {aside}") from e
    listed = sorted(set(LK.frozen_files()) - set(G1.frozen_files())
                    | {str(LK.FREEZE_FILE.relative_to(REPO)), str(LK.CANDIDATE_FILE.relative_to(REPO)), *EXTRA_0444})
    lines = []
    for rel in listed:
        p = REPO / rel
        if p.is_file():
            os.chmod(p, 0o444)
            lines.append(f"{sha(p)}  {rel}")
    ROUND3.mkdir(parents=True, exist_ok=True)
    lst = ROUND3 / f"freeze_S_0444_sha256_{time.strftime('%Y%m%d')}.txt"
    fd = os.open(lst, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    with os.fdopen(fd, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(json.dumps({"written": str(LK.FREEZE_FILE), "sha256": sha(LK.FREEZE_FILE), "checks": chk,
                      "list_0444": str(lst), "n_0444": len(lines), "list_sha256": sha(lst)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
