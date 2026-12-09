#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Re-marks the Pc-Q LORO-dev rows as counting after the stabilised re-run (lead ruling 2026-12-08, deviations
entry 08). Version 3. Version 2 (pinned in v8 and v9) required the given entry row to be current. It refused the
re-run's rows because v9 superseded v8 after the re-run, although a record made under an earlier entry stays valid
(``pins.row_of_entry``). Version 3 accepts a superseded entry row only when every file that entry pins is still
pinned, with the same sha256, by the latest entry: the code that wrote the rows is unchanged and still pinned. It was
written after v9 and is not pinned by it (no pinned file may change). Its own sha256 is in its row, as for the C1
check, and it is pinned in the next entry.

    python -B scripts/eval/hydromet_r3_rows_counted_v3.py --entry-row <code-pin row> --stability-row <row> [--register]

**The rule** is that of deviations 06 D31 and ruling D3-4, plus the ruling of 2026-12-08: the re-run's rows count
once C1 holds, they were verified under the given entry, and the stability check passed. They remain
``pre_review = true``. K2 counts them only after the reviewer's verification of that entry passes and the lead
stamps it, which ``scripts/eval/hydromet_r3_k2_ready.py`` checks.

**It refuses unless all of these hold:**
- The C1 check row ``01ab280d2773`` is current, with ``all_ok`` true and value 6. Its record has the sha256 the row
  records, and the stamps ``cd4a2c6b23c2`` and ``cce7eb26de8b`` (written by the lead) still match their files.
- The given entry row is an M6 code-pin row whose entry file exists with that sha256. If it is superseded, the
  latest entry verifies and pins every one of its files with the same sha256.
- The given stability-check row is current: experiment ``hydromet_round3/pcq_stability_check``, value 0,
  ``all_ok`` true. It was verified under the rows' entry, or under a later entry that pins every file of the rows'
  entry unchanged. Its record has the recorded sha256.
- The frozen run's status row ``56af72d137a7`` is superseded.
- No Pc-Q runner is running.
- Per fold:
  - exactly one current result row ``pcq.<fold>_s0`` (metric ``es_J_T``; the ``superseded_*`` rows share the
    experiment and model): seed 0, ``pre_review = true``, verified under the given entry;
  - ``DONE``, ``pred_scored.npz``, ``integrator.json`` and ``stability_diag.json`` present;
  - the Q̂ sha256 is a non-empty string equal to the C1-checked one. This fixes the low finding of the v7 review:
    version 1 let two missing values pass.

``--register`` writes one status row, ``hydromet_round3/rows_counted``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

FOLDS = ["R1_northeast", "R2_southeast", "R3_midwest_greatlakes", "R4_plains_texas", "R5_southwest_basin", "R6_pacific"]
C1_ROW = "01ab280d2773"
STAMPS = {"v6_recheck_pass": "cd4a2c6b23c2", "deviations_06": "cce7eb26de8b"}
OLD_STATUS = "56af72d137a7"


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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entry-row", required=True)
    ap.add_argument("--stability-row", required=True)
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.core.registry import log_result, read_registry
    from sentinel.hydromet_sota.r3 import pins as PINS

    for s in ("hydromet_r3_loro_pcq.py", "hydromet_r3_loro_pcq_stable.py"):
        if _running(s):
            raise SystemExit(f"{s} is running: Pc-Q is marked after its runs end")
    rows = read_registry()
    superseded = {r.get("supersedes") for r in rows if r.get("supersedes")}
    by_id = {r["id"]: r for r in rows}
    cur = lambda rid: by_id.get(rid) if rid not in superseded else None  # noqa: E731
    c1 = cur(C1_ROW)
    if c1 is None or (c1.get("extra") or {}).get("all_ok") is not True or float(c1["value"]) != 6.0:
        raise SystemExit(f"C1 row {C1_ROW} missing, superseded or not passing")
    if _sha(c1["artifacts"][0]) != c1["extra"]["record_sha256"]:
        raise SystemExit("the C1 record differs from its recorded sha256")
    qhat = c1["extra"]["qhat_log_sha256"]
    for name, rid in STAMPS.items():
        s = cur(rid)
        if s is None or (s.get("extra") or {}).get("written_by") != "lead" or not (s.get("extra") or {}).get("sha256"):
            raise SystemExit(f"stamp row {rid} ({name}) missing, superseded or not a lead stamp")
        for f, want in s["extra"]["sha256"].items():
            if _sha(paths.REPO_ROOT / f) != want:
                raise SystemExit(f"{f} differs from its stamp {rid}")
    er = by_id.get(a.entry_row)
    if er is None or er.get("experiment") != PINS.EXPERIMENT or not (er.get("extra") or {}).get("entry_sha256"):
        raise SystemExit(f"entry row {a.entry_row} missing or not an M6 code-pin row")
    entry_sha = er["extra"]["entry_sha256"]
    ep = PINS.entry_path_by_sha(entry_sha)
    if ep is None:
        raise SystemExit(f"no entry file has sha256 {entry_sha}")
    carried = None
    if a.entry_row in superseded:
        latest_sha, latest, latest_row = PINS.verify_entry(None)
        old_files = json.loads(ep.read_text())["files"]
        lost = sorted(k for k, v in old_files.items() if latest["files"].get(k) != v)
        if lost:
            raise SystemExit(f"entry row {a.entry_row} is superseded and the latest entry does not pin its files "
                             f"unchanged: {lost[:5]}")
        carried = {"latest_entry_row": latest_row, "latest_entry_sha256": latest_sha, "files_carried": len(old_files)}
    sr = cur(a.stability_row)
    sx = (sr or {}).get("extra") or {}
    if sr is None or sr.get("experiment") != "hydromet_round3/pcq_stability_check" or float(sr["value"]) != 0.0 \
            or sx.get("all_ok") is not True:
        raise SystemExit(f"stability row {a.stability_row} missing, superseded or failing")
    sp = PINS.entry_path_by_sha(sx.get("code_pin_entry_sha256") or "")
    if sp is None:
        raise SystemExit(f"stability row {a.stability_row}: its entry file is missing")
    if sx.get("code_pin_entry_sha256") != entry_sha:            # a later entry: it must pin the rows' entry unchanged
        new_files = json.loads(sp.read_text())["files"]
        lost = sorted(k for k, v in json.loads(ep.read_text())["files"].items() if new_files.get(k) != v)
        if lost:
            raise SystemExit(f"stability row {a.stability_row} is under an entry that does not pin entry row "
                             f"{a.entry_row}'s files unchanged: {lost[:5]}")
    if _sha(sr["artifacts"][0]) != sx.get("record_sha256"):
        raise SystemExit("the stability record differs from its recorded sha256")
    if OLD_STATUS not in superseded:
        raise SystemExit(f"the frozen run's status row {OLD_STATUS} is not superseded yet")
    root = paths.RUNS_ROOT / "hydromet" / "round3" / "loro" / "pcq"
    counted = {}
    for f in FOLDS:
        hits = [r for r in rows if r.get("experiment") == "M6R3/loro_dev_v1" and r.get("model") == f"pcq.{f}_s0"
                and r.get("metric") == "es_J_T" and r["id"] not in superseded]   # not the superseded_* rows
        if len(hits) != 1:
            raise SystemExit(f"pcq {f}: {len(hits)} current rows (exactly 1 required)")
        r = hits[0]
        ex = r.get("extra") or {}
        if ex.get("pre_review") is not True or ex.get("code_pin_entry_sha256") != entry_sha \
                or ex.get("code_pin_entry_row") != a.entry_row or ex.get("fold") != f or ex.get("seed") != 0:
            raise SystemExit(f"pcq {f}: row {r['id']} is not a seed-0 pre-review row under entry row {a.entry_row}")
        d = Path(r["artifacts"][0])
        if d != root / f / "s0" or not all((d / n).exists() for n in ("DONE", "pred_scored.npz", "integrator.json",
                                                                        "stability_diag.json")):
            raise SystemExit(f"pcq {f}: row {r['id']} artifacts incomplete or elsewhere ({d})")
        q = ex.get("qhat_sha256") or json.loads((d / "train_info.json").read_text()).get("qhat_sha256")
        if not isinstance(q, str) or not q or q != qhat.get(f):
            raise SystemExit(f"pcq {f}: Q-hat sha256 {q!r} is not the C1-checked {qhat.get(f)!r}")
        counted[f] = {"row": r["id"], "es_J_T": r.get("value"), "pred_scored_sha256": _sha(d / "pred_scored.npz"),
                      "qhat_sha256": q}
    res = {"arm": "pcq", "n_rows_counted": len(counted), "entry_row": a.entry_row, "code_pin_entry_sha256": entry_sha,
           "entry_superseded_but_carried": carried,
           "stability_row": a.stability_row, "c1_check_row": C1_ROW, "stamp_rows": STAMPS,
           "superseded_status_row": OLD_STATUS, "counted": counted,
           "script": "scripts/eval/hydromet_r3_rows_counted_v3.py", "script_sha256": _sha(Path(__file__).resolve())}
    print(json.dumps({f: v["row"] for f, v in counted.items()}, indent=1))
    print(f"{len(counted)} pcq rows count (entry row {a.entry_row}, stability row {a.stability_row})")
    if a.register:
        out = paths.RUNS_ROOT / "hydromet" / "round3" / "gates" / "rows_counted_pcq_stable.json"
        if out.exists():
            raise SystemExit(f"{out} exists: already marked")
        out.write_text(json.dumps(res, indent=1))
        row = log_result(workstream="M6-hydromet", experiment="hydromet_round3/rows_counted",
                         model="pcq LORO-dev rows (seed 0, six folds; stable integration)", metric="rows_counted",
                         value=float(len(counted)), split="status of registry rows (no data value)",
                         artifacts=[str(out)],
                         notes="Pc-Q re-run rows that count (deviations 06 D31, ruling D3-4, lead ruling 2026-12-08); "
                               "K2 counts them after the lead stamps the entry",
                         extra={"pre_review": False, "counted_rows": {f: v["row"] for f, v in counted.items()},
                                "entry_row": a.entry_row, "code_pin_entry_sha256": entry_sha,
                                "stability_row": a.stability_row, "c1_check_row": C1_ROW,
                                "entry_superseded_but_carried": carried,
                                "record_sha256": _sha(out), "script_sha256": res["script_sha256"]})
        print("registered", row["id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
