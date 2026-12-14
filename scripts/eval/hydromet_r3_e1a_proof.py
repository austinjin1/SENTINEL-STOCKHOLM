#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The v12 proof of lead ruling E-1a (row ``7cbcf71e0d7d``, 2026-12-08), item 4, on US development data only.

    SENTINEL_GPUS=0,1,3,4,5,6,7,8,9 python -B scripts/eval/hydromet_r3_e1a_proof.py [--register]

**(a) Bitwise US re-prediction with the full guard, six folds, on the registered device and precision (GPU,
float32):**
- C1-B and free head B: each fold's registered model is re-predicted (``r3.predict.predict_windowed``) on its scored
  and early-stopping sites under ``r3.e1a_guard.installed()``, which installs the stable step, the F1 cap and the C-2
  fix. The output then passes ``bound_outputs`` (F3′, F4′ at the frozen D and T).
- Every other arm: its registered ``pred_scored.npz`` and ``pred_es.npz`` pass ``bound_outputs``.
- Each tw, dmax, d7 and amp array present is compared byte for byte with the registered file, and every bind count
  must be 0.

**(b) A range test at θ = 1e-3.** C1-B's US scored and early-stopping sites, with their own drange and cloud, and θ
set to 1e-3 on every day. Under the guard and the output bounds, ``r3.e1a_guard.range_check`` requires, for tw and d7:
- no ±inf;
- a NaN mask identical to the ordinary-θ run's for the same sites, so a NaN-producing path fails;
- tw <= T and d7 <= D.
It records the raw maxima with F1 and the stable step only (before the bounds), the cells where each bound binds at
θ = 1e-3, and for contrast the maxima of the unguarded frozen path.

D and T come from the frozen record (``r3.e1a_guard.load_bounds``). ``--register`` writes one row: value = arrays that
are not bitwise identical (0 required); ``extra.pass``.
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
OTHERS = ["pc", "pcq", "rtd_fixed", "rtd_published", "g1c", "g2c", "g1c_ta"]
MODULE = "sentinel/hydromet_sota/r3/e1a_guard.py"
KEYS = ("tw", "dmax", "d7", "amp")


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    from sentinel.core import gpu as GPU
    from sentinel.core import paths
    from sentinel.core.registry import log_result, read_registry
    from sentinel.hydromet_sota.r3 import pins as PINS

    must = [PINS.rel_of(__file__), MODULE]
    entry_sha, _, entry_row = PINS.verify_entry(None, must_pin=must)
    import torch

    from sentinel.hydromet_sota.r3 import a2s as M
    from sentinel.hydromet_sota.r3 import e1a_guard as E
    from sentinel.hydromet_sota.r3 import pool as P
    from sentinel.hydromet_sota.r3 import predict as PR
    from sentinel.hydromet_sota.r3 import schema_gbm as SG
    from sentinel.hydromet_sota.r3 import train as TRN
    from sentinel.hydromet_sota.r3.loro import fold_sets

    D, T, bounds_row = E.load_bounds(read_registry())
    torch.set_num_threads(4)
    t0 = time.time()
    pool = P.load_r3_pool()
    g = GPU.acquire_gpu("hydromet_r3_e1a_proof", min_free_mb=10000)
    PINS.verify_entry(None, must_pin=must)
    dev = torch.device("cuda")
    loro = paths.RUNS_ROOT / "hydromet" / "round3" / "loro"
    qroot = paths.RUNS_ROOT / "hydromet" / "round3" / "qhat"
    bad, binds_total, per, rng = 0, 0, {}, {}
    for f in FOLDS:
        qdir = qroot / f / "s0"
        if _sha(qdir / "qhat_log.npy") != json.loads((qdir / "qhat_info.json").read_text())["qhat_sha256"]:
            raise SystemExit(f"{f}: qhat_log.npy differs from its recorded sha256")
        theta = SG.theta_from_qhat(np.load(qdir / "qhat_log.npy"))
        fit_idx, es_idx, scored = fold_sets(pool, f)
        sc = TRN.fit_scales(pool, fit_idx)
        rec, ordinary = {}, {}
        for arm, sub in (("c1", "c1_B"), ("free_head", "free_head_B")):
            model = M.build(arm, n_static=len(sc.z_mean), config="B").to(dev)
            model.load_state_dict(torch.load(loro / sub / f / "s0" / "best.pt", map_location=dev))
            model.eval()
            for name, idx in (("scored", scored), ("es", es_idx)):
                reg = np.load(loro / sub / f / "s0" / f"pred_{name}.npz")
                with E.installed():
                    pr = PR.predict_windowed(model, pool, idx, sc, dev, theta=theta)
                out, binds = E.bound_outputs(pr, D, T)
                for k in KEYS:
                    ok = _same(out[k], reg[k])
                    rec[f"{sub}_{name}_{k}_bitwise"] = ok
                    bad += int(not ok)
                rec[f"{sub}_{name}_binds"] = binds
                binds_total += sum(binds.values())
                if arm == "c1":
                    ordinary[name] = out
            if arm == "c1":
                both = np.r_[scored, es_idx]
                low = np.full_like(theta, 1e-3)
                with E.installed():
                    raw = PR.predict_windowed(model, pool, both, sc, dev, theta=low)
                capped, b2 = E.bound_outputs(raw, D, T)
                unguarded = PR.predict_windowed(model, pool, both, sc, dev, theta=low)
                mx = lambda d, k: float(np.nanmax(np.where(np.isfinite(d[k]), d[k], np.nan)))  # noqa: E731
                ord_both = {k: np.concatenate([ordinary["scored"][k], ordinary["es"][k]], 0) for k in ("tw", "d7")}
                chk = E.range_check(capped, ord_both, D, T)
                rng[f] = {"raw_F1_stable_max": {k: mx(raw, k) for k in ("tw", "d7", "amp")},
                          "binds_at_theta_1e-3": b2, "range_check": chk, "pass": chk["pass"],
                          "unguarded_frozen_max": {k: mx(unguarded, k) for k in ("tw", "d7")},
                          "unguarded_nonfinite_d7": int((~np.isfinite(unguarded["d7"][:, 6:])).sum())}
        for m in OTHERS:
            for name in ("scored", "es"):
                fp = loro / m / f / "s0" / f"pred_{name}.npz"
                if not fp.exists():
                    continue
                reg = np.load(fp)
                pred = {k: reg[k] for k in KEYS if k in reg.files}
                out, binds = E.bound_outputs(pred, D, T)
                for k in pred:
                    ok = _same(out[k], reg[k])
                    rec[f"{m}_{name}_{k}_bitwise"] = ok
                    bad += int(not ok)
                rec[f"{m}_{name}_binds"] = binds
                binds_total += sum(binds.values())
        per[f] = rec
        print(f"[e1a] {f}: not bitwise so far {bad}; binds so far {binds_total}; range test pass {rng[f]['pass']} "
              f"(raw tw/d7 max {rng[f]['raw_F1_stable_max']['tw']:.4g}/{rng[f]['raw_F1_stable_max']['d7']:.4g}; "
              f"unguarded d7 max {rng[f]['unguarded_frozen_max']['d7']:.4g})", flush=True)
    res = {"pass": bad == 0 and binds_total == 0 and all(v["pass"] for v in rng.values()),
           "arrays_not_bitwise": bad, "binds_on_us_dev": binds_total, "D": float(D), "T": float(T),
           "bounds_row": bounds_row, "F1_cap": float(E.F1_CAP), "range_test": rng, "per_fold": per, "gpu": g,
           "minutes": round((time.time() - t0) / 60, 1), "code_pin_entry_sha256": entry_sha,
           "code_pin_entry_row": entry_row, "script_sha256": _sha(Path(__file__).resolve())}
    print(json.dumps({k: res[k] for k in ("pass", "arrays_not_bitwise", "binds_on_us_dev", "D", "T", "F1_cap")}, indent=1))
    if a.register:
        out = paths.RUNS_ROOT / "hydromet" / "round3" / "gates" / "e1a_proof.json"
        if out.exists():
            raise SystemExit(f"{out} exists: registered once")
        out.write_text(json.dumps(res, indent=1))
        row = log_result(workstream="M6-hydromet", experiment="hydromet_round3/e1a_proof",
                         model="E-1a guard: bitwise US re-prediction and theta = 1e-3 range test",
                         metric="arrays_not_bitwise", value=float(bad),
                         split="US LORO-dev scored and early-stopping cells, six folds, every arm",
                         artifacts=[str(out)], notes="lead ruling E-1a item 4 (v12 proof)",
                         extra={"pre_review": True, "pass": res["pass"], "binds_on_us_dev": binds_total,
                                "D": float(D), "T": float(T), "bounds_row": bounds_row, "record_sha256": _sha(out),
                                "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
                                "script_sha256": res["script_sha256"]})
        print("registered", row["id"])
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
