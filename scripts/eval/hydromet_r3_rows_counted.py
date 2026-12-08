#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Marks LORO-dev rows of C1-B, free-head-B or Pc-Q as counting. The lead, 2026-12-08, after stamping deviations 06
(row ``cce7eb26de8b``): with C1 (row ``01ab280d2773``) and the v4–v6 re-check PASS these rows count; "Mark them
accordingly, as your gate design provides."

    python -B scripts/eval/hydromet_r3_rows_counted.py --arm c1_B --arm free_head_B [--register]
    python -B scripts/eval/hydromet_r3_rows_counted.py --arm pcq [--register]

The design (deviations 06 D31; lead ruling D3-4 on deviations 03): rows written with ``pre_review = true`` count once
the C1 check row exists and the re-check of v4–v6 has passed. The registry is append-only, so no row is rewritten: this
script checks the conditions and every row, and with ``--register`` writes one status row that names the rows that
count. Without ``--register`` it only prints.

Conditions (each must hold, or the script refuses):
* the C1 check row ``01ab280d2773``: not superseded, ``all_ok`` true, value 6, and its record file has the sha256 the
  row records;
* the lead's stamps of code-pin v6 on the re-check PASS (row ``cd4a2c6b23c2``) and of deviations 06 (row
  ``cce7eb26de8b``): every stamped file's sha256 today equals the stamped one;
* the code-pin entry row ``52df55ada722`` records the sha256 of entry v6.
Per arm, all six folds are required, and no runner of that arm may be running. Per arm and fold:
* exactly one non-superseded ``M6R3/loro_dev_v1`` row ``<arm>.<fold>_s0``, with ``pre_review = true``, verified
  under entry v6;
* its artifacts directory holds ``DONE`` and ``pred_scored.npz``; the sha256 of ``pred_scored.npz`` (the file K2 reads)
  is recorded;
* the fold's Q-hat sha256 (the row's ``qhat_sha256``, else ``train_info.json``'s) equals the one in the C1 row.
This script was written after code-pin v6 and is not pinned by it (no pinned file may change); its own sha256 is
recorded in the row, as for the C1 check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

FOLDS = ["R1_northeast", "R2_southeast", "R3_midwest_greatlakes", "R4_plains_texas", "R5_southwest_basin", "R6_pacific"]
ARMS = {"c1_B": "hydromet_r3_loro_b.py", "free_head_B": "hydromet_r3_loro_b.py", "pcq": "hydromet_r3_loro_pcq.py"}
EXPERIMENT = "M6R3/loro_dev_v1"
V6_ROW, V6_SHA = "52df55ada722", "0d3700466a835865a3618493607ab1b6d1f01faf2536e199a753913371d4766f"
C1_ROW = "01ab280d2773"
STAMPS = {"v6_recheck_pass": "cd4a2c6b23c2", "deviations_06": "cce7eb26de8b"}


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _running(script: str) -> list[int]:
    out = []
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                if script in (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace"):
                    out.append(int(p.name))
            except OSError:
                pass
    return out


def check_conditions(rows: list[dict], superseded: set, repo: Path) -> dict:
    by_id = {r["id"]: r for r in rows}
    c1 = by_id.get(C1_ROW)
    if c1 is None or C1_ROW in superseded:
        raise SystemExit(f"C1 check row {C1_ROW} missing or superseded")
    ex = c1.get("extra") or {}
    if ex.get("all_ok") is not True or float(c1.get("value", -1)) != 6.0:
        raise SystemExit(f"C1 check row {C1_ROW} does not pass (all_ok {ex.get('all_ok')}, value {c1.get('value')})")
    rec = Path(c1["artifacts"][0])
    if _sha(rec) != ex.get("record_sha256"):
        raise SystemExit(f"C1 record {rec} differs from the sha256 its row records")
    stamps = {}
    for name, rid in STAMPS.items():
        s = by_id.get(rid)
        if s is None or rid in superseded or (s.get("extra") or {}).get("written_by") != "lead":
            raise SystemExit(f"lead stamp row {rid} ({name}) missing, superseded or not written by the lead")
        files = (s.get("extra") or {}).get("sha256") or {}
        if not files:
            raise SystemExit(f"lead stamp row {rid} records no stamped file")
        for f, want in files.items():
            if _sha(repo / f) != want:
                raise SystemExit(f"{f} differs from its stamp in row {rid}")
        stamps[name] = {"row": rid, "files": files}
    v6 = by_id.get(V6_ROW)
    if v6 is None or (v6.get("extra") or {}).get("entry_sha256") != V6_SHA:
        raise SystemExit(f"code-pin entry row {V6_ROW} missing or not entry v6")
    if V6_SHA not in json.dumps(stamps):
        raise SystemExit("the v6 stamp does not stamp entry v6")
    return {"c1_check_row": C1_ROW, "c1_record_sha256": ex["record_sha256"], "stamps": stamps,
            "code_pin_entry_row": V6_ROW, "code_pin_entry_sha256": V6_SHA, "qhat_sha256": ex["qhat_log_sha256"]}


def check_arm(arm: str, rows: list[dict], superseded: set, runs: Path, qhat: dict) -> dict:
    out = {}
    for fold in FOLDS:
        hits = [r for r in rows if r.get("experiment") == EXPERIMENT and r.get("model") == f"{arm}.{fold}_s0"
                and r["id"] not in superseded]
        if len(hits) != 1:
            raise SystemExit(f"{arm} {fold}: {len(hits)} current rows (exactly 1 required)")
        r = hits[0]
        ex = r.get("extra") or {}
        if ex.get("pre_review") is not True or ex.get("code_pin_entry_sha256") != V6_SHA \
                or ex.get("code_pin_entry_row") != V6_ROW or ex.get("fold") != fold or ex.get("seed") != 0:
            raise SystemExit(f"{arm} {fold}: row {r['id']} is not a seed-0 pre-review row verified under entry v6")
        d = Path(r["artifacts"][0])
        if d != runs / "loro" / arm / fold / "s0":
            raise SystemExit(f"{arm} {fold}: row {r['id']} points at {d}")
        if not (d / "DONE").exists() or not (d / "pred_scored.npz").exists():
            raise SystemExit(f"{arm} {fold}: DONE or pred_scored.npz missing in {d}")
        q = ex.get("qhat_sha256") or json.loads((d / "train_info.json").read_text()).get("qhat_sha256")
        if q != qhat.get(fold):
            raise SystemExit(f"{arm} {fold}: Q-hat sha256 {q} is not the C1-checked {qhat.get(fold)}")
        out[fold] = {"row": r["id"], "es_J_T": r.get("value"), "pred_scored_sha256": _sha(d / "pred_scored.npz"),
                     "qhat_sha256": q}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True, choices=sorted(ARMS))
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.core.registry import log_result, read_registry

    arms = list(dict.fromkeys(a.arm))
    for arm in arms:
        if _running(ARMS[arm]):
            raise SystemExit(f"{ARMS[arm]} is running: {arm} is marked after its runs end")
    rows = read_registry()
    superseded = {r.get("supersedes") for r in rows if r.get("supersedes")}
    runs = paths.RUNS_ROOT / "hydromet" / "round3"
    cond = check_conditions(rows, superseded, paths.REPO_ROOT)
    counted = {arm: check_arm(arm, rows, superseded, runs, cond["qhat_sha256"]) for arm in arms}
    n = sum(len(v) for v in counted.values())
    res = {"arms": arms, "n_rows_counted": n, "conditions": cond, "counted": counted,
           "script": "scripts/eval/hydromet_r3_rows_counted.py", "script_sha256": _sha(Path(__file__).resolve())}
    print(json.dumps({arm: {f: v["row"] for f, v in d.items()} for arm, d in counted.items()}, indent=1))
    print(f"{n} rows count; conditions: C1 row {C1_ROW}, stamps {', '.join(STAMPS.values())}, entry row {V6_ROW}")
    if a.register:
        out = runs / "gates" / f"rows_counted_{'+'.join(arms)}.json"
        if out.exists():
            raise SystemExit(f"{out} exists: these arms are already marked")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1))
        row = log_result(workstream="M6-hydromet", experiment="hydromet_round3/rows_counted",
                         model=" + ".join(arms) + " LORO-dev rows (seed 0, six folds)", metric="rows_counted",
                         value=float(n), split="status of registry rows (no data value)", artifacts=[str(out)],
                         notes="rows written with pre_review = true that count, per deviations 06 D31 and ruling "
                               "D3-4: C1 check row and the v4-v6 re-check PASS (lead stamps)",
                         extra={"pre_review": False, "counted_rows": {arm: {f: v["row"] for f, v in d.items()}
                                                                      for arm, d in counted.items()},
                                "c1_check_row": C1_ROW, "stamp_rows": STAMPS, "code_pin_entry_row": V6_ROW,
                                "record_sha256": _sha(out), "script_sha256": res["script_sha256"]})
        print("registered", row["id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
