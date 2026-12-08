#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Tests (a), (b) and (c) of the lead's ruling of 2026-12-08 (deviations entry 08), on the R1–R6 inputs of the
stabilised Pc-Q re-run (``scripts/train/hydromet_r3_loro_pcq_stable.py``):
- (a) wherever every step so far is stable (k <= 2), the stable integration equals the frozen code;
- (b) no prediction leaves the physical range [0, 45] °C;
- (c) the frozen integrator, on the identical inputs, fails (b).

    python -B scripts/eval/hydromet_r3_pcq_stability_check.py [--register]

Refuses while a stabilised Pc-Q runner is running, and unless all six folds are DONE with their ``integrator.json`` and
``stability_diag.json``. Per fold it reads:
- ``stability_diag.json``. These are the integrator's own records of every numpy call: the donors' calibration NSE,
  the scored and early-stopping predictions, and the DO head's. It requires:
  - (a) the largest |stable − frozen| over the stable-prefix cells is 0;
  - (b) no stable output is out of range or non-finite.
  It also takes (c): the frozen outputs out of range.
- ``pred_scored.npz`` and ``pred_es.npz``. For the final, donor-weighted predictions it requires no finite ``tw`` or
  ``d7`` cell outside [0, 45] °C, and counts the non-finite cells.
- ``integrator.json``. Its module sha256 must be the pinned ``r3/a2sq_stable.py``.

(c) must hold in at least one fold: the check must be able to fail. With ``--register`` it writes one registry row:
value = cells out of range in the final predictions, which must be 0; ``extra.all_ok``; the per-fold figures. The
row's ``extra`` carries the code-pin entry it verified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

FOLDS = ["R1_northeast", "R2_southeast", "R3_midwest_greatlakes", "R4_plains_texas", "R5_southwest_basin", "R6_pacific"]
MODULE = "sentinel/hydromet_sota/r3/a2sq_stable.py"
WRAPPER = "hydromet_r3_loro_pcq_stable.py"


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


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
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.core.registry import log_result
    from sentinel.hydromet_sota.r3 import a2sq_stable as ST
    from sentinel.hydromet_sota.r3 import pins as PINS

    entry_sha, entry, entry_row = PINS.verify_entry(None, must_pin=[PINS.rel_of(__file__), MODULE])
    if _running(WRAPPER):
        raise SystemExit(f"{WRAPPER} is running: the check runs after the re-run ends")
    lo, hi = ST.PHYS_RANGE
    root = paths.RUNS_ROOT / "hydromet" / "round3" / "loro" / "pcq"
    mod_sha = entry["files"][MODULE]
    per, ok, out_total, c_folds = {}, True, 0, 0
    for f in FOLDS:
        d = root / f / "s0"
        need = [n for n in ("DONE", "integrator.json", "stability_diag.json", "pred_scored.npz", "pred_es.npz")
                if not (d / n).exists()]
        if need:
            raise SystemExit(f"{f}: missing {need}")
        integ = json.loads((d / "integrator.json").read_text())
        diag = json.loads((d / "stability_diag.json").read_text())
        rec = {"integrator_module_sha256_ok": integ.get("module_sha256") == mod_sha,
               "k_limit": integ.get("k_limit"), "calls": diag.get("calls"),
               "steps_k_over_limit": diag.get("steps_k_over_limit"), "rows_k_over_limit": diag.get("rows_k_over_limit"),
               "a_max_abs_diff_stable_prefix": diag.get("a_max_abs_diff_stable_prefix"),
               "b_integrator_out_of_range": diag.get("b_stable_out_of_range"),
               "b_integrator_nonfinite": diag.get("b_stable_nonfinite"), "b_integrator_max": diag.get("b_stable_max"),
               "c_frozen_out_of_range": diag.get("c_frozen_out_of_range"), "c_frozen_max": diag.get("c_frozen_max")}
        for name in ("scored", "es"):
            z = np.load(d / f"pred_{name}.npz")
            for k in ("tw", "d7"):
                x = np.asarray(z[k], float)
                fin = np.isfinite(x)
                n_out = int(((x < lo) | (x > hi))[fin].sum())
                rec[f"{name}_{k}_out_of_range"] = n_out
                rec[f"{name}_{k}_nonfinite"] = int((~fin).sum())
                rec[f"{name}_{k}_max"] = float(x[fin].max()) if fin.any() else None
                out_total += n_out
        fold_ok = (rec["integrator_module_sha256_ok"] and (rec["calls"] or 0) > 0
                   and rec["a_max_abs_diff_stable_prefix"] == 0.0 and rec["b_integrator_out_of_range"] == 0
                   and rec["b_integrator_nonfinite"] == 0
                   and all(rec[f"{n}_{k}_out_of_range"] == 0 for n in ("scored", "es") for k in ("tw", "d7")))
        c_folds += int((rec["c_frozen_out_of_range"] or 0) > 0)
        rec["ok"] = bool(fold_ok)
        ok &= fold_ok
        per[f] = rec
    c_ok = c_folds > 0
    res = {"all_ok": bool(ok and c_ok), "a_b_ok_all_folds": bool(ok), "c_frozen_fails_in_folds": c_folds,
           "phys_range": [lo, hi], "final_cells_out_of_range": out_total, "per_fold": per,
           "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
           "script_sha256": _sha(Path(__file__).resolve())}
    print(json.dumps({f: {k: v for k, v in r.items() if k in ("ok", "steps_k_over_limit", "a_max_abs_diff_stable_prefix",
                                                             "b_integrator_out_of_range", "b_integrator_max",
                                                             "c_frozen_out_of_range", "scored_tw_max", "es_tw_max")}
                      for f, r in per.items()}, indent=1))
    print(f"all_ok {res['all_ok']}: (a),(b) in every fold {ok}; (c) frozen fails in {c_folds} folds; "
          f"final cells out of range {out_total}")
    if a.register:
        out = paths.RUNS_ROOT / "hydromet" / "round3" / "gates" / "pcq_stability_check.json"
        if out.exists():
            raise SystemExit(f"{out} exists: the check is registered once")
        out.write_text(json.dumps(res, indent=1))
        row = log_result(workstream="M6-hydromet", experiment="hydromet_round3/pcq_stability_check",
                         model="pcq (stable integration) R1-R6", metric="cells_out_of_range",
                         value=float(out_total), split="LORO-dev scored and early-stopping predictions, all six folds",
                         artifacts=[str(out)],
                         notes="lead ruling 2026-12-08 tests (a) (b) (c) on the R1-R6 inputs; 0 required, all_ok required",
                         extra={"pre_review": True, "all_ok": res["all_ok"], "c_frozen_fails_in_folds": c_folds,
                                "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
                                "record_sha256": _sha(out), "script_sha256": res["script_sha256"]})
        print("registered", row["id"])
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
