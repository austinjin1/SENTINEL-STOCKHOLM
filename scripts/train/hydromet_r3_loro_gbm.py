#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""LORO-dev candidates of G1c, G2c or G1c-Ta (round-3 amendment §6; ``sentinel.hydromet_sota.r3.gbm_c``). CPU only:
run it under ``nice -n 10`` (lead CPU policy, 2026-12-08).

    nice -n 10 python -B scripts/train/hydromet_r3_loro_gbm.py --variant g1c --fold R1_northeast [--fold ...]
    python -B scripts/train/hydromet_r3_loro_gbm.py --variant g1c --fold R2_southeast --smoke   # tiny subset, no row

For each fold and each candidate (form x grid point, ``gbm_c.CANDIDATES``) the frozen ``GBMRef`` is fitted with that
member fixed and the fold's scored sites are predicted over the train block:
``$SENTINEL_RUNS/hydromet/round3/loro/<variant>/<fold>/s0/cand/<candidate>.npz``. Members are cached per fold
(frozen ``MemberCache``), so a job that reaches ``--budget-min`` exits 75 and the next one resumes. Selection per
target on pooled LORO-dev happens after all six folds (``scripts/eval/hydromet_r3_gbm_select.py``); nothing is
registered here. K4 (lead rulings 2026-12-08 (b), (c)): the GBM line of §9 (≈ 45 CPU-h) is counted in CPU core-hours
(process user + system time), with wall-hours beside it (``progress_<job>.json``); a comparator is never stopped
automatically: past twice the budget the job writes a report (``k4_report.txt``) for the lead and continues. Threads:
4 (lead CPU rule, 2026-12-08).
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time

import numpy as np

EXIT_RESUME = 75
STAGE_REPORT_CPU_H = 2 * 45.0
THREADS = 4


def cpu_hours() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return (r.ru_utime + r.ru_stime) / 3600


def stage_cpu_hours(root) -> float:
    tot = 0.0
    for f in root.glob("*/*/s0/progress_*.json"):
        try:
            tot += float(json.loads(f.read_text()).get("cpu_h", 0.0))
        except (OSError, ValueError):
            pass
    return tot


def k4_report(root, used: float) -> None:
    msg = (f"{time.strftime('%F %T %Z')} K4 REPORT: the GBM stage has used {used:.1f} CPU core-h, past twice its "
           f"declared 45 (lead ruling (c): comparators report, they are not stopped)\n")
    with open(root / "k4_report.txt", "a") as fh:
        fh.write(msg)
    print(msg.strip(), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", required=True, choices=["g1c", "g2c", "g1c_ta"])
    ap.add_argument("--fold", action="append", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget-min", type=float, default=105.0)
    ap.add_argument("--entry", default=None)
    ap.add_argument("--smoke", action="store_true", help="<= 40 locations, two candidates, nothing kept for selection")
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.core.runlog import TrainingRun
    from sentinel.hydromet_sota.r3 import pins as PINS

    entry_sha = entry_row = None
    if not a.smoke:
        entry_sha, _, entry_row = PINS.verify_entry(
            a.entry, must_pin=[PINS.rel_of(__file__), "$RUNS/hydromet/round3/gates/stop_rule_K2.json"])
    cfg3 = json.loads((paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json").read_text())
    bad = [f for f in a.fold if f not in cfg3["loro_dev"]["regions"]]
    if bad:
        raise SystemExit(f"unknown folds {bad}")
    root = paths.RUNS_ROOT / "hydromet" / "round3" / ("smoke" if a.smoke else "loro")
    groot = root
    if not a.smoke and stage_cpu_hours(groot) >= STAGE_REPORT_CPU_H:
        k4_report(groot, stage_cpu_hours(groot))
    import yaml

    from sentinel.hydromet_sota.gso_mt import data as VD
    from sentinel.hydromet_sota.gso_mt import gbm_ref as G
    from sentinel.hydromet_sota.gso_mt import runner as VR
    from sentinel.hydromet_sota.r3 import gbm_c as GC
    from sentinel.hydromet_sota.r3 import rtd as RT

    base = yaml.safe_load((VR.CFG_DIR / "gbm.yaml").read_text())
    lcfg = G.lgbm_config(base["lgbm"], n_jobs=THREADS)
    t0 = time.time()
    job = f"{int(t0)}"
    r = RT.load_r3_v2()
    cands = GC.CANDIDATES[:1] + GC.CANDIDATES[-1:] if a.smoke else GC.CANDIDATES
    with TrainingRun("M6-hydromet", f"M6R3/loro_dev_v1 {a.variant} {','.join(a.fold)}" + (" SMOKE" if a.smoke else ""),
                     config={"variant": a.variant, "folds": a.fold, "seed": a.seed, "candidates": [GC.cand_name(c)
                             for c in cands], "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
                             "pre_review": True, "lgbm": base["lgbm"], "lgbm_threads": int(lcfg.n_jobs),
                             "te_prior": base.get("te_prior")},
                     data=["hydromet_r3_pool", "hydromet_sota_v2 pinned pool"], plan_ref="hydromet_round3_amendment.md §6",
                     iteration="round3-smoke" if a.smoke else "round3-dev", artifacts_dir=str(root)) as run:
        t_mark, c_mark = t0, 0.0         # K4: the first fold carries the shared data load; each later fold its own
        for fold in a.fold:
            rdir = root / a.variant / fold / f"s{a.seed}"
            (rdir / "cand").mkdir(parents=True, exist_ok=True)
            todo = [c for c in cands if not (rdir / "cand" / f"{GC.cand_name(c)}.npz").exists()]
            if not todo:
                continue
            prog = rdir / f"progress_{job}.json"
            if not a.smoke:
                prog.write_text(json.dumps({"started": t_mark, "cpu_h": cpu_hours() - c_mark}))
            rr = r
            v2f, es_idx, scored = RT.fold_v2(r, fold, "fixed")
            if a.smoke:
                rs = np.random.default_rng(0)
                pick = lambda x, n: np.sort(rs.choice(x, min(n, len(x)), replace=False)) if len(x) else x  # noqa: E731
                keep = np.unique(np.r_[pick(v2f.fit_idx, 18), pick(es_idx, 6), pick(scored, 6),
                                       pick(v2f.grab_fit_idx, 8), pick(v2f.grab_inner_idx, 2)])
                rr = RT.R3V2(r.v2.subset(keep), [r.sites[i] for i in keep], r.kind[keep], r.region[keep],
                             r.basin_group[keep], r.static.iloc[keep], r.info)
                v2f, es_idx, scored = RT.fold_v2(rr, fold, "fixed")
            deadline = None if a.smoke else t0 + a.budget_min * 60
            cache = G.MemberCache(rdir / "cache", deadline=deadline)
            scales = VD.fit_scales(v2f)
            try:
                fs, sinfo = GC.variant_featureset(a.variant, rr, v2f, lcfg, a.seed, te_prior=base.get("te_prior"),
                                                  log=lambda m: print(m, flush=True), cache=cache)
                T = len(rr.v2.data.dates)
                for c in todo:
                    ref = GC.fit_candidate(a.variant, c, v2f, fs, scales, lcfg, a.seed, cache=cache,
                                           log=lambda m: print(m, flush=True))
                    p = GC.predict_scored(ref, fs, scored, T)
                    np.savez_compressed(rdir / "cand" / f"{GC.cand_name(c)}.npz",
                                        sites=np.array([rr.sites[i] for i in scored]), **p)
                    (rdir / "cand" / f"{GC.cand_name(c)}.json").write_text(json.dumps(
                        {**G.strip_scores(ref.info), "stacks": sinfo, "n_columns": len(fs.columns()),
                         "code_pin_entry_sha256": entry_sha, "lgbm_threads": int(lcfg.n_jobs)}, default=str))
                    print(f"[gbm] {a.variant} {fold} {GC.cand_name(c)} done at {(time.time() - t0) / 60:.1f} min",
                          flush=True)
            except G.ResumeNeeded:
                if not a.smoke:
                    prog.write_text(json.dumps({"started": t_mark, "ended": time.time(), "cpu_h": cpu_hours() - c_mark,
                                                "wall_h": (time.time() - t_mark) / 3600}))
                print(f"[gbm] budget reached; exit {EXIT_RESUME} to resume", flush=True)
                return EXIT_RESUME
            if not a.smoke:
                prog.write_text(json.dumps({"started": t_mark, "ended": time.time(), "cpu_h": cpu_hours() - c_mark,
                                            "wall_h": (time.time() - t_mark) / 3600}))
                if stage_cpu_hours(groot) >= STAGE_REPORT_CPU_H:
                    k4_report(groot, stage_cpu_hours(groot))
            t_mark, c_mark = time.time(), cpu_hours()
            run.note(f"{a.variant} {fold}: {len(todo)} candidates fitted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
