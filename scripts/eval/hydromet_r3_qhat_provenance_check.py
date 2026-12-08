#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Condition C1 of the lead's stamp of code-pin v6 (row ``cd4a2c6b23c2``): the provenance of the six per-fold
clean-stop Q-hat, checked before any C1-B, free-head-B or Pc-Q row counts (deviations entries 05 D29 and 06).

    python -B scripts/eval/hydromet_r3_qhat_provenance_check.py [--register]

Refuses unless both Q-hat builder jobs have finished and all six folds exist. For every fold it checks:
* ``qhat_info.json`` names code-pin entry v3 (sha256 ``cc550107…``, row ``b559eb4b3a44``) and the clean-stop provenance;
* ``qhat_log.npy`` has the sha256 its ``qhat_info.json`` records (and lists it);
* the fold was built once: exactly one "done" line for it across the two builder logs, no other Q-hat launch in the
  launch log, and its DONE marker written once (birth time equal to modification time).

It also states, as the reviewer verified, that LightGBM ``n_jobs = 6`` comes from v3's code (``schema_gbm.qstack_config``;
closure record ``closure_diff_v3_v6.json``, sha256 ``7ab5b11a…``): the artifacts do not record the thread count.
With ``--register``: one registry row (value = folds that pass, 6 required). This script was written after code-pin v6
and is not pinned by it (no pinned file may change); its own sha256 is recorded in the row.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

V3_SHA = "cc5501072307d87a8222415ae790e67d1adbba4b47523d7b594ff19301b69b02"
V3_ROW = "b559eb4b3a44"
CLOSURE_SHA = "7ab5b11aef53cfe1d1e62bdcccfff08dc57d1f9c39c2d726897d3838cb5cb056"
FOLDS = ["R1_northeast", "R2_southeast", "R3_midwest_greatlakes", "R4_plains_texas", "R5_southwest_basin", "R6_pacific"]
JOBS = {641776: "qhat_R1-R3.out", 641788: "qhat_R4-R6.out"}


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _birth_and_mtime(p) -> tuple:
    out = subprocess.run(["stat", "-c", "%W %Y", str(p)], check=True, capture_output=True, text=True).stdout.split()
    return int(out[0]), int(out[1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.core.registry import log_result

    running = [pid for pid in JOBS if os.path.exists(f"/proc/{pid}")]
    if running:
        raise SystemExit(f"Q-hat builder jobs {running} are still running: C1 is checked after both have finished")
    R = paths.RUNS_ROOT / "hydromet" / "round3"
    logs = {f: (R / "logs" / f).read_text(errors="replace") for f in JOBS.values()}
    launches = [ln for ln in (R / "logs" / "round3_launches.log").read_text().splitlines()
                if re.search(r"launch .*Q-hat|hydromet_r3_qhat", ln)]
    rows, ok_all = {}, True
    for fold in FOLDS:
        d = R / "qhat" / fold / "s0"
        chk = {"exists": (d / "DONE").exists() and (d / "qhat_log.npy").exists() and (d / "qhat_info.json").exists()}
        if chk["exists"]:
            info = json.loads((d / "qhat_info.json").read_text())
            chk["entry_is_v3"] = info.get("code_pin_entry_sha256") == V3_SHA and info.get("code_pin_entry_row") == V3_ROW
            chk["clean_stop"] = info.get("qhat_provenance") == "qhat_clean_stop" and info.get("stop_on") == "fit_holdout"
            chk["qhat_log_sha256"] = _sha(d / "qhat_log.npy")
            chk["sha_matches_info"] = chk["qhat_log_sha256"] == info.get("qhat_sha256")
            chk["done_lines_in_builder_logs"] = sum(len(re.findall(rf"\[qhat\] {fold} done in", t)) for t in logs.values())
            b, m = _birth_and_mtime(d / "DONE")
            chk["done_marker_birth_equals_mtime"] = (b == m) if b else None
            chk["best_iteration"] = info.get("best_iteration")
            chk["ok"] = bool(chk["entry_is_v3"] and chk["clean_stop"] and chk["sha_matches_info"]
                             and chk["done_lines_in_builder_logs"] == 1 and chk["done_marker_birth_equals_mtime"] is not False)
        else:
            chk["ok"] = False
        ok_all &= chk["ok"]
        rows[fold] = chk
    res = {"condition": "C1 of the v6 stamp (row cd4a2c6b23c2)", "folds": rows, "all_ok": ok_all,
           "q_hat_launches_in_log": launches, "n_q_hat_launches": len(launches),
           "n_jobs_statement": "LightGBM n_jobs = 6 comes from code-pin v3's sentinel/hydromet_sota/r3/schema_gbm.py "
                               "(qstack_config), as the reviewer verified (closure record closure_diff_v3_v6.json, "
                               f"sha256 {CLOSURE_SHA}); the Q-hat artifacts do not record the thread count",
           "script_sha256": _sha(__file__)}
    res["all_ok"] = bool(ok_all and len(launches) == 1)
    out = R / "qhat" / "provenance_check.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    if a.register:
        row = log_result(workstream="M6-hydromet", experiment="hydromet_round3/qhat_provenance_check",
                         model="per-fold clean-stop Q-hat (six folds)", metric="folds_ok",
                         value=float(sum(r["ok"] for r in rows.values())), split="provenance check (no data value)",
                         artifacts=[str(out)], notes="C1 of the v6 stamp: entry v3, clean stop, sha256, built once; "
                                                     "n_jobs=6 from v3 code (reviewer-verified)",
                         extra={"pre_review": False, "condition": "C1", "v6_stamp_row": "cd4a2c6b23c2",
                                "all_ok": res["all_ok"], "record_sha256": _sha(out), "script_sha256": res["script_sha256"],
                                "qhat_log_sha256": {f: r.get("qhat_log_sha256") for f, r in rows.items()},
                                "n_jobs_statement": res["n_jobs_statement"]})
        print("registered", row["id"])
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
