#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Supersedes the frozen Pc-Q LORO-dev run (lead ruling 2026-12-08, deviations entry 08).

The lead's ruling: Pc-Q is NOT scored as frozen. Its explicit daily integration runs away at low-flow θ (reviewer,
``reviews/hydromet_r3_v7_ops_verify_20261208.md``), and Pc-Q is re-run with the stable integration
(``scripts/train/hydromet_r3_loro_pcq_stable.py``).

    python -B scripts/eval/hydromet_r3_supersede_pcq.py            # dry run: checks and figures, changes nothing
    python -B scripts/eval/hydromet_r3_supersede_pcq.py --apply    # moves the run aside and registers the rows

**It refuses unless:**
- the status row ``56af72d137a7`` is current, and its record has the sha256 the row records;
- each of the six fold directories ``loro/pcq/<fold>/s0`` holds ``DONE`` and the ``pred_scored.npz`` whose sha256
  that record lists;
- the archive ``loro/_superseded/pcq_frozen_v6`` does not exist yet;
- no Pc-Q runner is running.

**Per fold it computes**, from the frozen predictions themselves, the cells of ``tw`` and ``d7`` above 45 °C or
non-finite, and the maxima.

**With --apply:**
- it moves each fold directory into the archive (same filesystem: a rename) and checks the moved file's sha256;
- it registers seven rows, following the registry's superseding convention: same experiment and model, metric
  ``superseded_<reason>``, value = the retired value, ``supersedes`` = the retired row:
  - six rows ``M6R3/loro_dev_v1 pcq.<fold>_s0``, metric ``superseded_unstable_integration``;
  - one row ``hydromet_round3/rows_counted``, metric ``superseded_pcq_rerun``, for ``56af72d137a7``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

FOLDS = ["R1_northeast", "R2_southeast", "R3_midwest_greatlakes", "R4_plains_texas", "R5_southwest_basin", "R6_pacific"]
STATUS_ROW = "56af72d137a7"
HI = 45.0
REASON = ("SUPERSEDED (lead ruling 2026-12-08, deviations entry 08): the frozen explicit daily integration of "
          "Air2StreamQ runs away at low-flow theta (step factor a3*theta^-a4 > 2), giving physically impossible water "
          "temperatures; Pc-Q is re-run with the stable integration (r3/a2sq_stable.py) under the code-pin entry "
          "recorded here")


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


def _frozen_figures(d: Path) -> dict:
    out = {}
    for name in ("scored", "es"):
        z = np.load(d / f"pred_{name}.npz")
        for k in ("tw", "d7"):
            x = np.asarray(z[k], float)
            fin = np.isfinite(x)
            out[f"{name}_{k}_over_{int(HI)}"] = int((x[fin] > HI).sum())
            out[f"{name}_{k}_nonfinite"] = int((~fin).sum())
            out[f"{name}_{k}_max"] = float(x[fin].max()) if fin.any() else None
            out[f"{name}_sites_{k}_over_{int(HI)}"] = int((np.where(fin, x, -np.inf) > HI).any(axis=1).sum())
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.core.registry import log_result, read_registry
    from sentinel.hydromet_sota.r3 import pins as PINS

    entry_sha, _, entry_row = PINS.verify_entry(None, must_pin=[PINS.rel_of(__file__)])
    for s in ("hydromet_r3_loro_pcq.py", "hydromet_r3_loro_pcq_stable.py"):
        if _running(s):
            raise SystemExit(f"{s} is running")
    rows = read_registry()
    superseded = {r.get("supersedes") for r in rows if r.get("supersedes")}
    by_id = {r["id"]: r for r in rows}
    st = by_id.get(STATUS_ROW)
    if st is None or STATUS_ROW in superseded:
        raise SystemExit(f"status row {STATUS_ROW} missing or already superseded")
    rec_path = Path(st["artifacts"][0])
    rec = json.loads(rec_path.read_text())
    if _sha(rec_path) != (st.get("extra") or {}).get("record_sha256"):
        raise SystemExit(f"{rec_path} differs from the sha256 its row records")
    root = paths.RUNS_ROOT / "hydromet" / "round3" / "loro"
    arch = root / "_superseded" / "pcq_frozen_v6"
    if arch.exists():
        raise SystemExit(f"{arch} exists: the frozen run was already moved")
    plan = {}
    for f in FOLDS:
        c = rec["counted"]["pcq"][f]
        old = by_id.get(c["row"])
        if old is None or c["row"] in superseded:
            raise SystemExit(f"{f}: row {c['row']} missing or already superseded")
        d = root / "pcq" / f / "s0"
        if not (d / "DONE").exists() or _sha(d / "pred_scored.npz") != c["pred_scored_sha256"]:
            raise SystemExit(f"{f}: {d} is not the counted frozen run (DONE or pred_scored sha256)")
        plan[f] = {"row": c["row"], "value": old["value"], "metric": old["metric"], "model": old["model"],
                   "pred_scored_sha256": c["pred_scored_sha256"], "pred_es_sha256": _sha(d / "pred_es.npz"),
                   "frozen_figures": _frozen_figures(d), "archive": str(arch / f / "s0")}
    print(json.dumps({f: {"row": p["row"], **{k: v for k, v in p["frozen_figures"].items() if "over" in k or "max" in k}}
                      for f, p in plan.items()}, indent=1))
    if not a.apply:
        print("dry run: nothing moved or registered")
        return 0
    for f, p in plan.items():
        dst = Path(p["archive"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.rename(root / "pcq" / f / "s0", dst)
        if _sha(dst / "pred_scored.npz") != p["pred_scored_sha256"]:
            raise SystemExit(f"{f}: the moved pred_scored.npz changed")
    ex0 = {"pre_review": False, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
           "ruling": "lead 2026-12-08: Pc-Q is not scored as frozen; re-run with a numerically stable integration",
           "reviewer_finding": "docs/preregistration/reviews/hydromet_r3_v7_ops_verify_20261208.md section 3",
           "script_sha256": _sha(Path(__file__).resolve())}
    done = {}
    for f, p in plan.items():
        row = log_result(workstream="M6-hydromet", experiment="M6R3/loro_dev_v1", model=p["model"],
                         metric="superseded_unstable_integration", value=float(p["value"]),
                         split="LORO-dev early-stopping groups (train-role, train block; development cell)",
                         artifacts=[p["archive"]], supersedes=p["row"], notes=REASON,
                         extra={**ex0, "retires": p["row"], "metric_retired": p["metric"], "old_value": p["value"],
                                "fold": f, "moved_to": p["archive"], "pred_scored_sha256": p["pred_scored_sha256"],
                                "pred_es_sha256": p["pred_es_sha256"], "frozen_figures": p["frozen_figures"]})
        done[f] = row["id"]
        print("superseded", p["row"], "by", row["id"])
    row = log_result(workstream="M6-hydromet", experiment="hydromet_round3/rows_counted", model=st["model"],
                     metric="superseded_pcq_rerun", value=float(st["value"]), split=st.get("split") or "",
                     artifacts=[str(rec_path)], supersedes=STATUS_ROW, notes=REASON,
                     extra={**ex0, "retires": STATUS_ROW, "metric_retired": st["metric"], "old_value": st["value"],
                            "superseding_rows": done})
    print("superseded", STATUS_ROW, "by", row["id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
