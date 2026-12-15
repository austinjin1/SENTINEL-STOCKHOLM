#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round 4 (development, P3-1 pre-review): nested-LORO donor air2stream for the PI-GBM screen
(``sentinel.hydromet_sota.r4.donor_phys``; plan ``docs/plans/round4/M6_round4_plan.md`` §5).

    SENTINEL_GPUS=8 python -B scripts/train/hydromet_r4_donor_phys.py calibrate --fold R1_northeast   # GPU, <= 2 h
    nice -n 10 python -B scripts/train/hydromet_r4_donor_phys.py predict --fold R1_northeast [--fold ...]
    python -B scripts/train/hydromet_r4_donor_phys.py check [--register]       # equivalence to r3 Pc (L-4)

``calibrate --fold k`` fits the frozen per-site air2stream calibration (300 Adam iterations, the frozen bounds and
start) over fold k's fit + early-stopping locations with >= 365 observed daily means: the round-3 Pc candidate set,
so no job of fold k reads a region-k label (lead ruling 01, L-1). ``predict`` writes, per fold, the donor series of
every pool location with the nested rule of ``r4.donor_phys`` (large arrays go to
``/shared/data03/bcheng/sentinel_r4/hydromet/donor_phys``). ``check`` compares the scored-region series with the
round-3 Pc predictions (``loro/pc/<fold>/s0/pred_scored.npz``, the same configuration there) on the cells where
both and the observation are finite: PASS iff max |delta| <= 1e-4 degC on both endpoints in every fold (L-4);
otherwise it is a deviation listed before S4. US pool, train block only; England is never read.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

BIG = Path("/shared/data03/bcheng/sentinel_r4/hydromet/donor_phys")


def _savez_atomic(path: Path, **arrays) -> None:
    """Write ``path`` (.npz) through a temporary name and ``os.replace`` (re-check F-5): a killed job never leaves a
    truncated file under the final name."""
    tmp = path.with_name(path.stem + f".tmp{os.getpid()}.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["calibrate", "predict", "check"])
    ap.add_argument("--fold", action="append", default=[])
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.core.registry import log_result
    from sentinel.core.runlog import TrainingRun
    from sentinel.hydromet_sota.r4 import pins as P4

    entry_sha, _, entry_row = P4.verify_entry(must_pin=[P4.rel_of(__file__), "sentinel/hydromet_sota/r4/donor_phys.py"])
    ex = {"pre_review": True, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row}
    cfg = json.loads((paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json").read_text())
    folds = list(cfg["loro_dev"]["regions"])
    small = paths.RUNS_ROOT / "hydromet" / "round4" / "donor_phys"
    small.mkdir(parents=True, exist_ok=True)
    BIG.mkdir(parents=True, exist_ok=True)
    from sentinel.hydromet_sota.r3 import pool as P
    from sentinel.hydromet_sota.r3.loro import fold_sets
    from sentinel.hydromet_sota.r4 import donor_phys as DP

    if a.cmd == "calibrate":
        if len(a.fold) != 1:
            raise SystemExit("calibrate takes exactly one --fold (one GPU job per fold, <= 2 h)")
        f = a.fold[0]
        out = small / f"calib_{f}.npz"
        done = small / f"calib_{f}_info.json"          # written last: a calibration is done only with its info
        if out.exists() and done.exists():
            print(f"{out} exists")
            return 0
        pool = P.load_r3_pool()                          # load first, then take the card (r3 lesson L2)
        fit_idx, es_idx, _ = fold_sets(pool, f)
        from sentinel.core import gpu as GPU

        g = GPU.acquire_gpu(f"hydromet_r4_donor_phys_calibrate_{f}", min_free_mb=10000)
        P4.verify_entry(must_pin=[P4.rel_of(__file__)])  # re-verify after the wait
        import torch

        torch.set_num_threads(4)
        t0 = time.time()
        with TrainingRun("M6-hydromet", f"M6R4/donor_phys calibrate {f}", config={**ex, "gpu": g, "iters": 300,
                         "lr": 0.05, "min_obs": 365, "fold": f}, data=["hydromet_r3_pool"],
                         plan_ref="M6_round4_plan.md §5 S3", iteration="round4-dev", artifacts_dir=str(small)) as run:
            c = DP.calibrate_fold(pool, f, fit_idx, es_idx, device="cuda", threads=2, log=lambda m: print(m, flush=True))
            _savez_atomic(out, fold=f, sites=c["sites"], idx=c["idx"], nse=c["nse"], n_obs=c["n_obs"],
                          **{f"p_{k}": v for k, v in c["params"].items()})
            gm = (time.time() - t0) / 60
            info = {**ex, "fold": f, "gpu": g, "gpu_minutes": gm, "n_candidates": int(len(c["idx"])),
                    "n_nse_ge_0.5": int(np.sum(c["nse"] >= 0.5)), "nse_median": float(np.nanmedian(c["nse"])),
                    "calib_sha256": P4.sha256(out)}
            _write_atomic(done, json.dumps(info, indent=1))
            run.metric("calib_nse_median", info["nse_median"])
        print(json.dumps(info, indent=1))
        return 0

    def load_calib(f):
        z = np.load(small / f"calib_{f}.npz")
        return {"fold": str(z["fold"]), "sites": z["sites"], "idx": z["idx"], "nse": z["nse"], "n_obs": z["n_obs"],
                "params": {k: z[f"p_{k}"] for k in DP.A2S}}

    if a.cmd == "predict":
        pool = P.load_r3_pool()
        for f in a.fold or folds:
            calib = load_calib(f)
            if list(calib["sites"]) != [pool.sites[i] for i in calib["idx"]]:
                raise SystemExit(f"calib_{f}.npz site order differs from the pool")
            out = BIG / f"nested_{f}.npz"
            if out.exists() and (small / f"nested_{f}.json").exists():
                print(f"{out} exists")
                continue
            fit_idx, es_idx, scored = fold_sets(pool, f)
            t0 = time.time()
            r = DP.nested_predict(pool, calib, f, fit_idx, es_idx, log=lambda m: print(m, flush=True))
            _savez_atomic(out, sites=np.array(pool.sites), tw=r["tw"], d7=r["d7"])
            _write_atomic(small / f"nested_{f}.json", json.dumps({**ex, "fold": f, "n_donors": r["n_donors"],
                                                                "median_donor_dist": r["median_donor_dist"],
                                                                "minutes": (time.time() - t0) / 60,
                                                                "calib_sha256": P4.sha256(small / f"calib_{f}.npz"),
                                                                "out": str(out), "out_sha256": P4.sha256(out)},
                                                               indent=1))
            print(f"[donor_phys] {f} done in {(time.time() - t0) / 60:.1f} min", flush=True)
        return 0

    # check: scored-region series against the round-3 Pc predictions, on Pc's finite x observed cells
    from sentinel.hydromet_sota.r3 import rtd as RT

    r = RT.load_r3_v2()
    from sentinel.hydromet_sota.gso_mt import data as VD

    lab = {"tw": r.v2.daily[:, :, VD.DAILY.index("T_mean")], "d7": r.v2.daily[:, :, VD.DAILY.index("T_7dadm")]}
    loro = paths.RUNS_ROOT / "hydromet" / "round3" / "loro" / "pc"
    res = {}
    se = {"r3": {"tw": [], "d7": []}, "r4": {"tw": [], "d7": []}, "o": {"tw": [], "d7": []}}
    for f in folds:
        scored = fold_sets(r, f)[2]
        zz = np.load(loro / f / "s0" / "pred_scored.npz")
        nz = np.load(BIG / f"nested_{f}.npz")
        pos = {s: i for i, s in enumerate(nz["sites"])}
        rows = np.array([pos[s] for s in zz["sites"]])
        res[f] = {}
        for key in ("tw", "d7"):
            o = lab[key][scored]
            p3, p4 = zz[key], nz[key][rows]
            m = np.isfinite(o) & np.isfinite(p3) & np.isfinite(p4)
            res[f][key] = {"n": int(m.sum()), "max_abs_diff": float(np.max(np.abs(p3[m] - p4[m]))),
                           "rmse_r3": float(np.sqrt(np.mean((p3[m] - o[m]) ** 2))),
                           "rmse_r4": float(np.sqrt(np.mean((p4[m] - o[m]) ** 2)))}
            se["r3"][key].append((p3[m] - o[m]) ** 2)
            se["r4"][key].append((p4[m] - o[m]) ** 2)
            se["o"][key].append(o[m].astype("float64"))
    pooled = {}
    for key in ("tw", "d7"):
        var = float(np.var(np.concatenate(se["o"][key])))
        pooled[key] = {w: float(np.mean(np.concatenate(se[w][key])) / var) for w in ("r3", "r4")}
    tol = 1e-4
    worst = max(res[f][k]["max_abs_diff"] for f in folds for k in ("tw", "d7"))
    out = {**ex, "per_fold": res, "pooled_mse_over_var": pooled, "tolerance_degC": tol, "max_abs_diff": worst,
           "pass": bool(worst <= tol)}
    print(json.dumps(out, indent=1))
    print(f"L-4 equivalence: max |delta| {worst:.3g} degC -> {'PASS' if worst <= tol else 'FAIL (deviation before S4)'}")
    if a.register:
        rec = small / "check_vs_r3_pc.json"
        rec.write_text(json.dumps(out, indent=1))
        for w in ("r3", "r4"):
            log_result(workstream="M6-hydromet", experiment="M6R4/donor_phys", model=f"pc_{w}",
                       metric="J_T_pc_cells", value=float(np.mean([pooled["tw"][w], pooled["d7"][w]])),
                       split="LORO-dev scored rows, cells where Pc r3 and r4 are both finite (development cell)",
                       artifacts=[str(rec)], notes="equivalence of the nested donor series on the scored region "
                       "with the round-3 Pc predictions (same donor rule there; calibration re-run)",
                       extra={**ex, "record_sha256": P4.sha256(rec), "max_abs_diff": worst, "pass": worst <= tol})
    return 0


if __name__ == "__main__":
    sys.exit(main())
