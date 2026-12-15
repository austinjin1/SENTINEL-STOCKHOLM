#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round 4, Stage S4 / K: LORO-dev fits of R4-A (PI-GBM) configurations and the X-KNN control
(plan §3–§5; ``sentinel.hydromet_sota.r4.pigbm``). CPU only, ``nice 10``, 4 threads. **Runs only after the lead's
stamp of the round-4 amendment** (it refuses without ``--stamp-row``, whose registry row must name this script's
code-pin entry and be written by the lead).

    nice -n 10 python -B scripts/train/hydromet_r4_pigbm.py --arm a1 --fold R1_northeast --seed 0 --stamp-row <id>

Arms (all with the frozen G1c recipe, features of ``gbm_c.variant_featureset("g1c")`` and G1c's selected temperature
forms, ``pigbm.temp_fixed``; nothing is selected here):
* ``a1``  — + nested donor Tw and donor 7-DADMax (``r4.donor_phys``), each with trailing 7 / 30-day means;
* ``a2``  — a1's features, temperature labels residualised on the donor Tw (``pigbm.residualise``), added back;
* ``x_knn`` — + the nested donor observed monthly climatology (``pigbm.nested_donor_climatology``) instead of a1's
  series;
* ``x_abl_repro`` — no added channel: must reproduce round-3 G1c's candidate predictions on the fold (a check of this
  code path against the frozen runner; reported, never used as a comparator in place of G1c).

Output: ``$RUNS/hydromet/round4/loro/<arm>/<fold>/s<seed>/pred_scored.npz`` (keys as round 3: sites, dates, tw, d7)
and ``info.json``; members cached per run (frozen ``MemberCache``; exit 75 to resume past ``--budget-min``).
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

EXIT_RESUME = 75
THREADS = 4
BIG = Path("/shared/data03/bcheng/sentinel_r4/hydromet/donor_phys")
ARMS = ("a1", "a2", "x_knn", "x_abl_repro")


def cpu_hours() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return (r.ru_utime + r.ru_stime) / 3600


def stamped(stamp_row: str, entry_sha: str) -> dict:
    from sentinel.core.registry import read_registry

    for r in read_registry():
        if r.get("id") == stamp_row:
            ex = r.get("extra") or {}
            if ex.get("written_by") != "lead":
                raise SystemExit(f"row {stamp_row} is not a lead stamp")
            if ex.get("releases") != "M6R4/S4" and "M6R4/S4" not in (ex.get("releases") or []):
                raise SystemExit(f"row {stamp_row} does not release M6R4/S4")
            return r
    raise SystemExit(f"stamp row {stamp_row} not found: S4 waits for the lead's amendment stamp")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stamp-row", required=True)
    ap.add_argument("--budget-min", type=float, default=105.0)
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.core.runlog import TrainingRun
    from sentinel.hydromet_sota.r4 import pins as P4

    entry_sha, _, entry_row = P4.verify_entry(must_pin=[P4.rel_of(__file__), "sentinel/hydromet_sota/r4/pigbm.py"])
    stamp = stamped(a.stamp_row, entry_sha)
    cfg3 = json.loads((paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json").read_text())
    if a.fold not in cfg3["loro_dev"]["regions"]:
        raise SystemExit(f"unknown fold {a.fold}")
    rdir = paths.RUNS_ROOT / "hydromet" / "round4" / "loro" / a.arm / a.fold / f"s{a.seed}"
    rdir.mkdir(parents=True, exist_ok=True)
    if (rdir / "pred_scored.npz").exists():
        print(f"{rdir} done")
        return 0
    import yaml

    from sentinel.hydromet_sota.gso_mt import data as VD
    from sentinel.hydromet_sota.gso_mt import gbm_ref as G
    from sentinel.hydromet_sota.gso_mt import runner as VR
    from sentinel.hydromet_sota.r3 import gbm_c as GC
    from sentinel.hydromet_sota.r3 import rtd as RT
    from sentinel.hydromet_sota.r4 import pigbm as PG

    base = yaml.safe_load((VR.CFG_DIR / "gbm.yaml").read_text())
    lcfg = G.lgbm_config(base["lgbm"], n_jobs=THREADS)
    t0 = time.time()
    r = RT.load_r3_v2()
    pos = {s: i for i, s in enumerate(r.sites)}
    ex = {"pre_review": True, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
          "stamp_row": stamp["id"], "arm": a.arm, "fold": a.fold, "seed": a.seed, "lgbm_threads": THREADS}
    with TrainingRun("M6-hydromet", f"M6R4/loro {a.arm} {a.fold} s{a.seed}", config={**ex, "lgbm": base["lgbm"],
                     "fixed": PG.temp_fixed()}, data=["hydromet_r3_pool", "hydromet_sota_v2 pinned pool"],
                     plan_ref="M6_round4_plan.md §3-§5", iteration="round4-dev", artifacts_dir=str(rdir)) as run:
        v2f, es_idx, scored = RT.fold_v2(r, a.fold, "fixed")
        fs, _ = GC.variant_featureset("g1c", r, v2f, lcfg, a.seed, te_prior=base.get("te_prior"))
        S, T = len(r.sites), len(r.v2.data.dates)
        tw = None
        if a.arm in ("a1", "a2", "x_knn"):
            z = np.load(BIG / f"nested_{a.fold}.npz")
            rows = np.array([pos[s] for s in z["sites"]])
            if a.arm == "x_knn":
                zc = np.load(BIG / f"xknn_{a.fold}.npz")
                if list(zc["sites"]) != list(z["sites"]):
                    raise SystemExit("x_knn site order")
                cl_tw, cl_d7 = np.full((S, T), np.nan, "float32"), np.full((S, T), np.nan, "float32")
                cl_tw[rows], cl_d7[rows] = zc["tw_clim"], zc["d7_clim"]
                fs = PG.add_series(PG.add_series(fs, cl_tw, "f_dknn_tw"), cl_d7, "f_dknn_d7")
            else:
                tw, d7 = np.full((S, T), np.nan, "float32"), np.full((S, T), np.nan, "float32")
                tw[rows], d7[rows] = z["tw"], z["d7"]
                fs = PG.add_series(PG.add_series(fs, tw, "f_dphys_tw"), d7, "f_dphys_d7")
        fit_v2 = PG.residualise(v2f, tw) if a.arm == "a2" else v2f
        scales = VD.fit_scales(fit_v2)
        cache = G.MemberCache(rdir / "cache", deadline=t0 + a.budget_min * 60)
        try:
            ref = G.GBMRef(f"r4.{a.arm}", lcfg, grid=GC.GRID3, seed=a.seed, fixed=PG.temp_fixed())
            ref.fit(fit_v2, fs, scales, log=lambda m: print(m, flush=True), cache=cache)
        except G.ResumeNeeded:
            print(f"[pigbm] budget reached; exit {EXIT_RESUME} to resume", flush=True)
            return EXIT_RESUME
        p = GC.predict_scored(ref, fs, scored, T)
        if a.arm == "a2":
            p = PG.add_back(p, tw[scored])
        dates = np.asarray(r.v2.data.dates.values.astype("datetime64[D]"))
        np.savez_compressed(rdir / "pred_scored.npz", sites=np.array([r.sites[i] for i in scored]), dates=dates,
                            tw=p["tw"], d7=p["d7"])
        info = {**ex, **G.strip_scores(ref.info), "n_columns": len(fs.columns()), "cpu_h": cpu_hours(),
                "wall_h": (time.time() - t0) / 3600}
        (rdir / "info.json").write_text(json.dumps(info, indent=1, default=str))
        run.note(f"{a.arm} {a.fold} s{a.seed} done; cpu_h {info['cpu_h']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
