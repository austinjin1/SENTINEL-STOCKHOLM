#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""LORO-dev fit of R-TDc (amendment §6): the round-2 R-TD recipe in the round-3 schema (``sentinel.hydromet_sota.r3.rtd``).

    SENTINEL_GPUS=8 python -B scripts/train/hydromet_r3_loro_rtd.py --form fixed --fold R1_northeast --seed 0
    python -B scripts/train/hydromet_r3_loro_rtd.py --form fixed --fold R1_northeast --smoke     # 3 steps, no row

Forms: ``fixed`` (with grab rows, share 0.5) and ``published`` (no grab rows). The frozen trainer early-stops on its
own criterion over the fold's early-stopping groups (identical groups for every arm, ``r3.loro``), keeps the best
state, and the scored sites of region k are predicted over the train block.

The data are loaded before a GPU is taken. Resumable: the frozen trainer writes a resume checkpoint every epoch and
the job exits with code 75 after ``--budget-min`` (default 100) minutes; re-running continues. K4: the R-TDc stage
stops at twice its declared 5.4 GPU-h (``gates/stop_rule_K2.json``). A development cell (P3-1): every row carries
``extra.pre_review = true`` and the code-pin entry's sha256.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import types

import numpy as np

EXIT_RESUME, EXIT_K4 = 75, 3
STAGE_STOP_GPU_MIN = 2 * 5.4 * 60


def stage_minutes(root) -> float:
    tot = 0.0
    for f in root.glob("rtd_*/*/s*/progress.json"):
        try:
            tot += float(json.loads(f.read_text()).get("gpu_min", 0.0))
        except (OSError, ValueError):
            pass
    return tot


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--form", required=True, choices=["fixed", "published"])
    ap.add_argument("--fold", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget-min", type=float, default=100.0)
    ap.add_argument("--entry", default=None, help="code-pin entry (default: the latest registered version)")
    ap.add_argument("--smoke", action="store_true", help="40 locations, 3 steps, 1 epoch, CPU; nothing registered")
    a = ap.parse_args()
    from sentinel.core import gpu as GPU
    from sentinel.core import paths
    from sentinel.core.registry import log_result
    from sentinel.core.runlog import TrainingRun
    from sentinel.hydromet_sota.r3 import pins as PINS

    entry_sha = entry_row = None
    must = [PINS.rel_of(__file__), "$RUNS/hydromet/round3/gates/stop_rule_K2.json"]
    if not a.smoke:
        entry_sha, _, entry_row = PINS.verify_entry(a.entry, must_pin=must)
    cfg3 = json.loads((paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json").read_text())
    if a.fold not in cfg3["loro_dev"]["regions"]:
        raise SystemExit(f"unknown fold {a.fold}")
    root = paths.RUNS_ROOT / "hydromet" / "round3" / ("smoke" if a.smoke else "loro")
    rdir = root / f"rtd_{a.form}" / a.fold / f"s{a.seed}"
    rdir.mkdir(parents=True, exist_ok=True)
    if (rdir / "DONE").exists() and not a.smoke:
        print(f"[rtd] {rdir} already done")
        return 0
    if not a.smoke and stage_minutes(root) >= STAGE_STOP_GPU_MIN:      # lead ruling (c): a comparator reports
        msg = (f"{time.strftime('%F %T %Z')} K4 REPORT: R-TDc has used {stage_minutes(root):.0f} GPU-min, past twice "
               f"its declared 5.4 GPU-h (comparators are not stopped)\n")
        with open(root / "k4_report_rtd.txt", "a") as fh:
            fh.write(msg)
        print(msg.strip(), flush=True)
    import torch

    from sentinel.hydromet_sota.gso_mt import data as VD
    from sentinel.hydromet_sota.gso_mt import runner as VR
    from sentinel.hydromet_sota.gso_mt.trainer import ResumeNeeded
    from sentinel.hydromet_sota.r3 import rtd as RT
    from sentinel.hydromet_sota.r3.loro import j_t

    torch.set_num_threads(4)                   # lead CPU rule, 2026-12-08
    vcfg = VR.load_config(VR.CFG_DIR / "rtd.yaml", a.form)
    tcfg = VR.train_cfg(vcfg, a.seed)
    if a.smoke:
        tcfg.steps_per_epoch, tcfg.max_epochs = 3, 1
    run_cfg = {"arm": f"rtd_{a.form}", "fold": a.fold, "seed": a.seed, "code_pin_entry_sha256": entry_sha,
               "code_pin_entry_row": entry_row, "pre_review": True, "smoke": a.smoke,
               "recipe": {"config_file": vcfg["_config_file"], "net": vcfg["net"], "grab_share": vcfg["grab_share"],
                          "train": vcfg["train"]}}
    with TrainingRun("M6-hydromet", f"M6R3/loro_dev_v1 rtd_{a.form} {a.fold} s{a.seed}" + (" SMOKE" if a.smoke else ""),
                     config=run_cfg, data=["hydromet_r3_pool", "hydromet_sota_v2 pinned pool"],
                     plan_ref="hydromet_round3_amendment.md §6", iteration="round3-smoke" if a.smoke else "round3-dev",
                     artifacts_dir=str(rdir)) as run:
        r = RT.load_r3_v2()
        v2f, es_idx, scored = RT.fold_v2(r, a.fold, a.form)
        if a.smoke:
            rs = np.random.default_rng(0)
            pick = lambda x, n: np.sort(rs.choice(x, min(n, len(x)), replace=False)) if len(x) else x  # noqa: E731
            keep = np.unique(np.r_[pick(v2f.fit_idx, 20), pick(es_idx, 6), pick(scored, 6), pick(v2f.grab_fit_idx, 6),
                                   pick(v2f.grab_inner_idx, 2)])
            r2 = RT.R3V2(r.v2.subset(keep), [r.sites[i] for i in keep], r.kind[keep], r.region[keep],
                         r.basin_group[keep], r.static.iloc[keep], r.info)
            v2f, es_idx, scored = RT.fold_v2(r2, a.fold, a.form)
            r = r2
        dev = "cpu"
        g = None
        if not a.smoke:
            g = GPU.acquire_gpu(f"hydromet_r3_loro_rtd_{a.form}_{a.fold}_s{a.seed}", min_free_mb=10000)
            PINS.verify_entry(a.entry, must_pin=must)            # again, after the wait for the card (review F12)
            dev = "cuda"
        t0 = time.time()
        prog = rdir / "progress.json"
        prior = float(json.loads(prog.read_text()).get("gpu_min", 0.0)) if prog.exists() and not a.smoke else 0.0

        def save_progress(extra=None):
            if not a.smoke:
                prog.write_text(json.dumps({"gpu_min": prior + (time.time() - t0) / 60, **(extra or {})}))

        tr = RT.R3Trainer(tcfg, r.static)
        try:
            info = tr.fit(v2f, device=dev, log=lambda m: print(m, flush=True), checkpoint_path=rdir / "model.pt",
                          resume_path=None if a.smoke else rdir / "resume.pt",
                          job_minutes=None if a.smoke else a.budget_min, assert_finite=a.smoke)
        except ResumeNeeded:
            save_progress()
            print(f"[rtd] budget reached; exit {EXIT_RESUME} to resume", flush=True)
            return EXIT_RESUME
        dyn, st = tr.r3_inputs
        T = len(r.v2.data.dates)
        lab = types.SimpleNamespace(y={"temp_c_mean": r.v2.daily[:, :, VD.DAILY.index("T_mean")],
                                       "temp_c_7dadm": r.v2.daily[:, :, VD.DAILY.index("T_7dadm")]})
        preds = {}
        for name, idx in (("scored", scored), ("es", es_idx)):
            pr = tr.predict(dyn, st, idx, np.ones((len(idx), T), bool), device=dev)
            preds[name] = RT.to_units(pr["daily"], tr.scales)
            np.savez_compressed(rdir / f"pred_{name}.npz", sites=np.array([r.sites[i] for i in idx]),
                                dates=np.asarray(r.v2.data.dates.values.astype("datetime64[D]")), **preds[name])
        es_jt = j_t(preds["es"], lab, es_idx)
        save_progress({"done": True})
        out = {**run_cfg, "gpu": g, "trainer_info": info, "es_J_T": es_jt, "n_fit_dense": int(len(v2f.fit_idx)),
               "n_grab_fit": int(len(v2f.grab_fit_idx)), "n_es": int(len(es_idx)), "n_scored": int(len(scored)),
               "pool_pins": r.info["pool_pins"], "history": tr.history}
        (rdir / "train_info.json").write_text(json.dumps(out, indent=1, default=str))
        print(f"[rtd] {a.form} {a.fold} s{a.seed}: es_J_T {es_jt} best epoch {info.get('best_epoch')}", flush=True)
        if a.smoke:
            run.note("R-TDc smoke: nothing registered")
            return 0
        if es_jt is None:
            raise SystemExit("[rtd] no early-stopping site has >= 60 scored days: nothing to register")
        log_result(workstream="M6-hydromet", experiment="M6R3/loro_dev_v1", model=f"rtd_{a.form}.{a.fold}_s{a.seed}",
                   metric="es_J_T", value=float(es_jt),
                   split="LORO-dev early-stopping groups (train-role, train block; development cell)",
                   n=int(len(es_idx)), artifacts=[str(rdir)],
                   notes="development row before the code review (lead rulings part 3, P3-1); R-TDc stops on its "
                         "own frozen criterion, this J_T is descriptive",
                   extra={"pre_review": True, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
                          "fold": a.fold, "seed": a.seed, "form": a.form, "best_epoch": info.get("best_epoch"),
                          "epochs_run": info.get("epochs")})
        run.metric("es_J_T", float(es_jt))
        (rdir / "DONE").touch()
    return 0


if __name__ == "__main__":
    sys.exit(main())
