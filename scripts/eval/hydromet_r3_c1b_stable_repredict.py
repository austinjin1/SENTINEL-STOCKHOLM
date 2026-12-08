#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Proof 1 of code-pin v9 for the lead's ruling (row ``d701cd1a5fce``, 2026-12-08): C1-B adopts the stable step, and
on the US LORO-dev inputs that changes nothing.

    SENTINEL_GPUS=9 python -B scripts/eval/hydromet_r3_c1b_stable_repredict.py [--register]

For each of the six folds, the registered C1-B model (``loro/c1_B/<fold>/s0/best.pt``) is loaded as its runner
``scripts/train/hydromet_r3_loro_b.py`` loads it: the pool, the fold's θ from its clean-stop Q̂ (sha256 checked), and
the fold's scales.

**Two re-predictions.** The scored and the early-stopping sites are re-predicted with ``r3.predict.predict_windowed``
twice:
- with the frozen step, as a control that reproduces the registered run;
- with the stable step (``r3.a2s_stable_c1.installed()``).
Each of ``predict.KEYS`` (tw, dmax, d7, amp) is compared byte for byte with the registered ``pred_scored.npz`` and
``pred_es.npz``. The DO columns are fitted on tw, so they are identical whenever tw is.

**k.** k = a3·θ^−a4 is measured on every cell the windowed prediction integrates: every scored and early-stopping
site, on every day. The script records its maximum and the cells above 2.

**Pass:** every comparison is bitwise identical, for the stable re-prediction and for the control. With ``--register``
it writes one row: value = the stable comparisons that are not bitwise identical (0 required).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

FOLDS = ["R1_northeast", "R2_southeast", "R3_midwest_greatlakes", "R4_plains_texas", "R5_southwest_basin", "R6_pacific"]
MODULE = "sentinel/hydromet_sota/r3/a2s_stable_c1.py"


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    from sentinel.core import gpu as GPU
    from sentinel.core import paths
    from sentinel.core.registry import log_result
    from sentinel.hydromet_sota.r3 import pins as PINS

    must = [PINS.rel_of(__file__), MODULE]
    entry_sha, _, entry_row = PINS.verify_entry(None, must_pin=must)
    import torch

    from sentinel.hydromet_sota.r3 import a2s as M
    from sentinel.hydromet_sota.r3 import a2s_stable_c1 as S
    from sentinel.hydromet_sota.r3 import pool as P
    from sentinel.hydromet_sota.r3 import predict as PR
    from sentinel.hydromet_sota.r3 import schema_gbm as SG
    from sentinel.hydromet_sota.r3 import train as TRN
    from sentinel.hydromet_sota.r3.loro import fold_sets

    torch.set_num_threads(4)
    pool = P.load_r3_pool()
    g = GPU.acquire_gpu("hydromet_r3_c1b_stable_repredict", min_free_mb=10000)
    PINS.verify_entry(None, must_pin=must)
    dev = torch.device("cuda")
    loro = paths.RUNS_ROOT / "hydromet" / "round3" / "loro" / "c1_B"
    qroot = paths.RUNS_ROOT / "hydromet" / "round3" / "qhat"
    t0 = time.time()
    per, n_bad_stable, n_bad_control, k_max, k_over = {}, 0, 0, 0.0, 0
    for f in FOLDS:
        rdir, qdir = loro / f / "s0", qroot / f / "s0"
        qinfo = json.loads((qdir / "qhat_info.json").read_text())
        if _sha(qdir / "qhat_log.npy") != qinfo["qhat_sha256"]:
            raise SystemExit(f"{f}: qhat_log.npy differs from its recorded sha256")
        if json.loads((qdir / "sites.json").read_text()) != list(pool.sites):
            raise SystemExit(f"{f}: the Q-hat site order differs from the pool's")
        theta = SG.theta_from_qhat(np.load(qdir / "qhat_log.npy"))
        fit_idx, es_idx, scored = fold_sets(pool, f)
        sc = TRN.fit_scales(pool, fit_idx)
        model = M.build("c1", n_static=len(sc.z_mean), config="B").to(dev)
        model.load_state_dict(torch.load(rdir / "best.pt", map_location=dev))
        model.eval()
        rec = {"best_pt_sha256": _sha(rdir / "best.pt")}
        ks = {"k_max": 0.0, "cells": 0, "cells_k_over_limit": 0}
        for name, idx in (("scored", scored), ("es", es_idx)):
            reg = np.load(rdir / f"pred_{name}.npz")
            if list(reg["sites"]) != [pool.sites[i] for i in idx]:
                raise SystemExit(f"{f}/{name}: the registered site order differs from the fold's")
            ctrl = PR.predict_windowed(model, pool, idx, sc, dev, theta=theta)
            with S.installed():
                stab = PR.predict_windowed(model, pool, idx, sc, dev, theta=theta)
            for key in PR.KEYS:
                same_c = ctrl[key].dtype == reg[key].dtype and ctrl[key].tobytes() == reg[key].tobytes()
                same_s = stab[key].dtype == reg[key].dtype and stab[key].tobytes() == reg[key].tobytes()
                rec[f"{name}_{key}_control_bitwise"] = bool(same_c)
                rec[f"{name}_{key}_stable_bitwise"] = bool(same_s)
                n_bad_control += int(not same_c)
                n_bad_stable += int(not same_s)
            with torch.no_grad():
                for c in range(0, len(idx), 256):
                    sites = np.asarray(idx)[c:c + 256]
                    p = model.params(model.enc(TRN.z_tensor(pool, sites, sc, dev)))
                    th = torch.tensor(np.ascontiguousarray(theta[sites]), dtype=torch.float32, device=dev)
                    s = S.k_stats(p, th)
                    ks["k_max"] = max(ks["k_max"], s["k_max"])
                    ks["cells"] += s["cells"]
                    ks["cells_k_over_limit"] += s["cells_k_over_limit"]
        rec.update(ks)
        k_max, k_over = max(k_max, ks["k_max"]), k_over + ks["cells_k_over_limit"]
        per[f] = rec
        print(f"[c1b_stable] {f}: k_max {ks['k_max']:.6f}, cells k>2 {ks['cells_k_over_limit']}, "
              f"stable bitwise {all(v for k, v in rec.items() if k.endswith('_stable_bitwise'))}, "
              f"control bitwise {all(v for k, v in rec.items() if k.endswith('_control_bitwise'))}", flush=True)
    res = {"pass": n_bad_stable == 0 and n_bad_control == 0, "arrays_not_bitwise_stable": n_bad_stable,
           "arrays_not_bitwise_control": n_bad_control, "k_max": k_max, "cells_k_over_limit": k_over,
           "k_limit": S.K_LIMIT, "keys": list(PR.KEYS), "per_fold": per, "gpu": g, "minutes": round((time.time() - t0) / 60, 1),
           "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
           "script_sha256": _sha(Path(__file__).resolve()), "module_sha256": _sha(paths.REPO_ROOT / MODULE)}
    print(json.dumps({k: v for k, v in res.items() if k != "per_fold"}, indent=1))
    if a.register:
        out = paths.RUNS_ROOT / "hydromet" / "round3" / "gates" / "c1b_stable_bitwise.json"
        if out.exists():
            raise SystemExit(f"{out} exists: registered once")
        out.write_text(json.dumps(res, indent=1))
        row = log_result(workstream="M6-hydromet", experiment="hydromet_round3/c1b_stable_bitwise",
                         model="c1_B LORO-dev re-prediction with the stable step", metric="arrays_not_bitwise",
                         value=float(n_bad_stable), split="LORO-dev scored and early-stopping sites, six folds",
                         artifacts=[str(out)], notes="lead ruling d701cd1a5fce: v9 proof 1 (bitwise; k measured)",
                         extra={"pre_review": True, "pass": res["pass"], "k_max": k_max, "cells_k_over_limit": k_over,
                                "arrays_not_bitwise_control": n_bad_control, "code_pin_entry_sha256": entry_sha,
                                "code_pin_entry_row": entry_row, "record_sha256": _sha(out),
                                "script_sha256": res["script_sha256"]})
        print("registered", row["id"])
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
