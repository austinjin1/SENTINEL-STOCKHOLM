#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Computes and freezes the output bounds D and T of lead ruling E-1a (row ``7cbcf71e0d7d``, 2026-12-08), after the
GBM selections and before any England-derived θ is used.

    python -B scripts/eval/hydromet_r3_e1a_bounds.py              # compute and print, write nothing
    python -B scripts/eval/hydromet_r3_e1a_bounds.py --register   # write gates/e1a_bounds.json (0444) and one row

**T**, the bound on tw, is the float32 maximum of:
- the observed US temp_c_mean;
- every arm's registered US development tw: ``pred_scored.npz`` and ``pred_es.npz`` of all nine K2 models, six folds,
  plus C1-B's fit-cell maximum from the E-1 statistics record (row ``f77c3e99b658``, sha256 checked).

**D**, the bound on dmax and d7, is the float32 maximum of the observed US temp_c_max and temp_c_7dadm, and of every
arm's dmax and d7 from the same sources.

**Float32.** Where the float32 cast of a maximum falls below it (a float64 arm), the next float32 up is taken. So
every US development output is <= its bound, and F3′ and F4′ are bit-identical on them.

**Refuses unless** all 54 ``pred_scored.npz`` exist, all three ``selection.json`` exist, and no GBM selection runs. The
record is written once and made 0444.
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
MODELS = ["c1_B", "free_head_B", "g1c", "g2c", "g1c_ta", "pc", "pcq", "rtd_fixed", "rtd_published"]
E1_ROW = "f77c3e99b658"
MODULE = "sentinel/hydromet_sota/r3/e1a_guard.py"


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _f32_ceil(x: float) -> np.float32:
    v = np.float32(x)
    return np.nextafter(v, np.float32(np.inf)) if float(v) < x else v


def _running(name: str) -> bool:
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                if name in (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace"):
                    return True
            except OSError:
                pass
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.core.registry import log_result, read_registry
    from sentinel.hydromet_sota.r3 import pins as PINS

    entry_sha, _, entry_row = PINS.verify_entry(None, must_pin=[PINS.rel_of(__file__), MODULE])
    if _running("hydromet_r3_gbm_select"):
        raise SystemExit("a GBM selection is running: the bounds are computed after the selections")
    loro = paths.RUNS_ROOT / "hydromet" / "round3" / "loro"
    out = paths.RUNS_ROOT / "hydromet" / "round3" / "gates" / "e1a_bounds.json"
    if a.register and out.exists():
        raise SystemExit(f"{out} exists: the bounds are frozen once")
    missing = [f"{m}/{f}" for m in MODELS for f in FOLDS if not (loro / m / f / "s0" / "pred_scored.npz").exists()]
    nosel = [v for v in ("g1c", "g2c", "g1c_ta") if not (loro / v / "selection.json").exists()]
    if missing or nosel:
        raise SystemExit(f"inputs missing {missing[:6]} or selections missing {nosel}")
    rows = read_registry()
    e1 = [r for r in rows if r["id"] == E1_ROW]
    if not e1 or _sha(e1[0]["artifacts"][0]) != e1[0]["extra"]["record_sha256"]:
        raise SystemExit(f"E-1 statistics row {E1_ROW} missing or its record differs from its recorded sha256")
    e1rec = json.loads(Path(e1[0]["artifacts"][0]).read_text())
    per_arm, srcs = {}, {"tw": [], "dmax": [], "d7": []}
    for m in MODELS:
        mx = {}
        for f in FOLDS:
            for name in ("scored", "es"):
                fp = loro / m / f / "s0" / f"pred_{name}.npz"
                if fp.exists():
                    z = np.load(fp)
                    for k in ("tw", "dmax", "d7"):
                        if k in z.files:
                            x = np.asarray(z[k], float)
                            if np.isfinite(x).any():
                                v = float(np.nanmax(x))
                                if v > mx.get(k, -np.inf):
                                    mx[k] = v
                                    mx[f"{k}_at"] = f"{f}/{name}"
        per_arm[m] = mx
        for k in srcs:
            if k in mx:
                srcs[k].append((mx[k], f"{m} {mx[f'{k}_at']}"))
    fit = {k: max(e1rec["c1_B"][f]["fit"][f"pred_{k}"]["max"] for f in FOLDS) for k in ("tw", "dmax", "d7")}
    for k, v in fit.items():
        srcs[k].append((v, "c1_B fit cells (E-1 record)"))
    obs = e1rec["observed_us_dev"]
    t_cands = srcs["tw"] + [(obs["temp_c_mean"]["max"], "observed temp_c_mean")]
    d_cands = srcs["dmax"] + srcs["d7"] + [(obs["temp_c_max"]["max"], "observed temp_c_max"),
                                           (obs["temp_c_7dadm"]["max"], "observed temp_c_7dadm")]
    t_max, t_src = max(t_cands)
    d_max, d_src = max(d_cands)
    T, D = _f32_ceil(t_max), _f32_ceil(d_max)
    res = {"D": float(D), "T": float(T), "D_from": d_src, "T_from": t_src, "D_max_float64": d_max, "T_max_float64": t_max,
           "per_arm_max": per_arm, "c1_B_fit_max": fit,
           "observed": {k: obs[k]["max"] for k in ("temp_c_mean", "temp_c_max", "temp_c_7dadm")},
           "e1_row": E1_ROW, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
           "script_sha256": _sha(Path(__file__).resolve()), "england_values_read": False}
    print(json.dumps({k: res[k] for k in ("D", "T", "D_from", "T_from", "per_arm_max", "c1_B_fit_max", "observed")}, indent=1))
    if not a.register:
        print("dry run: nothing written")
        return 0
    out.write_text(json.dumps(res, indent=1))
    os.chmod(out, 0o444)
    row = log_result(workstream="M6-hydromet", experiment="hydromet_round3/e1a_bounds", model="E-1a output bounds D, T",
                     metric="D", value=float(D), split="US development predictions of every arm and observed US maxima",
                     artifacts=[str(out)], notes="lead ruling E-1a (7cbcf71e0d7d): frozen before any England-derived theta",
                     extra={"pre_review": True, "D": float(D), "T": float(T), "D_from": d_src, "T_from": t_src,
                            "record_sha256": _sha(out), "code_pin_entry_sha256": entry_sha,
                            "code_pin_entry_row": entry_row, "script_sha256": res["script_sha256"]})
    print("registered", row["id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
