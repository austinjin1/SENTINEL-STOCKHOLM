#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""LORO-dev fit of C1 δ-A2S-T or its free head (round-3 amendment §4, §5.1; ``round3_config.json``).

    SENTINEL_GPUS=8 python -B scripts/train/hydromet_r3_loro.py --arm c1 --config A --fold R1_northeast --seed 0

Fold k: fit on round-3 pool locations outside region k (sonde, lever and grab rows), early-stop on 15 % of the
training basin groups (seed 0; never region k), then predict the FINAL train-role sonde sites of region k (the scored
rows) over the train block. This is a **development** cell: no number from it estimates generalisation.

Lead rulings, part 3 P3-1: the run refuses unless its code-pin entry (``--entry``, default the latest) is registered,
pins this script and ``gates/stop_rule_K2.json``, and still matches every listed file; every registry row carries
``extra.pre_review = true`` and the entry's sha256.

Resumable: a checkpoint is written every epoch, and the job exits with code 75 before the 2 h limit
(``--budget-min`` of GPU time, default 100). Re-running continues from the checkpoint; the sampler and the attribute
noise are seeded per epoch, so a resumed fit draws what an uninterrupted one would.

K4: each epoch writes the fit's GPU minutes to ``progress.json``; the runner refuses to start or continue once the
stage total (C1 and its ablation: every ``loro/c1_*`` and ``loro/free_head_*`` run) reaches twice the declared
6 GPU-h (``gates/stop_rule_K2.json``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

EXIT_RESUME = 75
EXIT_K4 = 3
STAGE_STOP_GPU_MIN = 2 * 6.0 * 60        # K4: twice the declared 6 GPU-h of "C1 and its ablation"


def stage_gpu_minutes(loro_root: Path) -> float:
    tot = 0.0
    for pat in ("c1_*/*/s*/progress.json", "free_head_*/*/s*/progress.json"):
        for f in loro_root.glob(pat):
            try:
                tot += float(json.loads(f.read_text()).get("gpu_min", 0.0))
            except (OSError, ValueError):
                pass
    return tot


def predict_full(model, pool, idx, sc, dev, chunk: int = 256):
    import torch

    from sentinel.hydromet_sota.r3 import train as TRN

    model.eval()
    outs = {"tw": [], "dmax": [], "d7": [], "amp": []}
    with torch.no_grad():
        for c in range(0, len(idx), chunk):
            sl = np.asarray(idx[c:c + chunk], int)
            t = lambda a: torch.tensor(a[sl], dtype=torch.float32, device=dev)  # noqa: E731
            o = model(TRN.z_tensor(pool, sl, sc, dev), t(pool.ta), t(pool.drange), t(pool.cloud), pool.doy, None)
            for k in outs:
                outs[k].append(o[k].float().cpu().numpy())
    return {k: np.concatenate(v, 0) for k, v in outs.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=["c1", "free_head"])
    ap.add_argument("--config", required=True, choices=["A", "B"])
    ap.add_argument("--fold", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget-min", type=float, default=100.0)
    ap.add_argument("--entry", default=None, help="code-pin entry (default: the latest registered version)")
    a = ap.parse_args()
    from sentinel.hydromet_sota.r3 import gates as GT

    GT.assert_k1_pass(a.arm, a.config)       # review F3: C1-A (dropped) and the free head A are refused here
    if a.config == "B":
        raise SystemExit("configuration B runs through scripts/train/hydromet_r3_loro_b.py")
    from sentinel.core import gpu as GPU
    from sentinel.core import paths
    from sentinel.core.registry import log_result
    from sentinel.core.runlog import TrainingRun
    from sentinel.hydromet_sota.r3 import pins as PINS

    entry_sha, entry, entry_row = PINS.verify_entry(
        a.entry, must_pin=[PINS.rel_of(__file__), "$RUNS/hydromet/round3/gates/stop_rule_K2.json"])
    cfg = json.loads((paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json").read_text())
    oc = cfg["arms"]["C1"]["optimiser"]
    if a.fold not in cfg["loro_dev"]["regions"]:
        raise SystemExit(f"unknown fold {a.fold}")
    loro_root = paths.RUNS_ROOT / "hydromet" / "round3" / "loro"
    rdir = loro_root / f"{a.arm}_{a.config}" / a.fold / f"s{a.seed}"
    rdir.mkdir(parents=True, exist_ok=True)
    if (rdir / "DONE").exists():
        print(f"[loro] {rdir} already done")
        return 0
    used = stage_gpu_minutes(loro_root)
    if used >= STAGE_STOP_GPU_MIN:
        print(f"[loro] K4: stage GPU time {used:.0f} min >= {STAGE_STOP_GPU_MIN:.0f}: STOP and report", flush=True)
        return EXIT_K4
    g = GPU.acquire_gpu(f"hydromet_r3_loro_{a.arm}_{a.config}_{a.fold}_s{a.seed}", min_free_mb=10000)
    t_start = time.time()
    import torch

    from sentinel.hydromet_sota.r3 import a2s as M
    from sentinel.hydromet_sota.r3 import pool as P
    from sentinel.hydromet_sota.r3 import train as TRN
    from sentinel.hydromet_sota.r3.loro import fold_sets, j_t

    torch.set_num_threads(6)
    dev = torch.device("cuda")
    run_cfg = {"arm": a.arm, "config": a.config, "fold": a.fold, "seed": a.seed, "code_pin_entry_sha256": entry_sha,
               "code_pin_entry_row": entry_row, "pre_review": True, "optimiser": oc, "gpu": g}
    with TrainingRun("M6-hydromet", f"M6R3/loro_dev_v1 {a.arm}_{a.config} {a.fold} s{a.seed}", config=run_cfg,
                     data=["hydromet_r3_pool", "hydromet_sota_v2 pinned pool"], plan_ref="hydromet_round3_amendment.md §4",
                     iteration="round3-dev", artifacts_dir=str(rdir)) as run:
        pool = P.load_r3_pool()
        fit_idx, es_idx, scored = fold_sets(pool, a.fold)
        sc = TRN.fit_scales(pool, fit_idx)
        w = TRN.station_weights(pool)
        torch.manual_seed(a.seed)
        np.random.seed(a.seed)
        model = M.build(a.arm, n_static=len(sc.z_mean), config=a.config).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=float(oc["lr"]))
        samp = TRN.WindowSampler(pool, fit_idx, seed=a.seed, batch=int(oc["batch"]))
        ck = rdir / "checkpoint.pt"
        state = {"epoch": 0, "best": float("inf"), "best_epoch": -1, "bad": 0, "history": [], "gpu_min": 0.0}
        if ck.exists():
            c = torch.load(ck, map_location=dev, weights_only=False)
            model.load_state_dict(c["model"])
            opt.load_state_dict(c["opt"])
            state = c["state"]
        prior_min = float(state.get("gpu_min", 0.0))

        def save_progress():
            state["gpu_min"] = prior_min + (time.time() - t_start) / 60
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "state": state}, ck)
            (rdir / "progress.json").write_text(json.dumps({k: state[k] for k in ("epoch", "best", "best_epoch",
                                                                                     "bad", "gpu_min")}))

        while state["epoch"] < int(oc["max_epochs"]) and state["bad"] < int(oc["patience"]):
            if (time.time() - t_start) / 60 > a.budget_min:
                save_progress()
                print(f"[loro] budget reached at epoch {state['epoch']}; exit {EXIT_RESUME} to resume", flush=True)
                return EXIT_RESUME
            if stage_gpu_minutes(loro_root) >= STAGE_STOP_GPU_MIN:
                save_progress()
                print(f"[loro] K4: stage GPU time reached {STAGE_STOP_GPU_MIN:.0f} min: STOP and report", flush=True)
                return EXIT_K4
            samp.rs = np.random.default_rng([a.seed, state["epoch"]])
            torch.manual_seed(1000 * a.seed + state["epoch"])
            model.train()
            tl, ts = [], []
            for _ in range(int(oc["steps_per_epoch"])):
                sites, end = samp.draw()
                b = TRN.batch_tensors(pool, sites, end, sc, dev)
                t0 = time.time()
                out = model(b["z"], b["ta"], b["drange"], b["cloud"], b["doy"], None)
                loss = TRN.loss_fn(out, b, sc, w, sites)
                if loss is None:
                    continue
                opt.zero_grad()
                loss.backward()
                opt.step()
                tl.append(float(loss.detach()))
                ts.append(time.time() - t0)
            pred = predict_full(model, pool, es_idx, sc, dev)
            jt = j_t(pred, pool, es_idx)
            state["epoch"] += 1
            state["history"].append({"epoch": state["epoch"], "train_loss": float(np.mean(tl)) if tl else None,
                                     "es_J_T": jt, "s_per_step": float(np.median(ts)) if ts else None})
            if jt is not None and jt < state["best"] - float(oc["min_delta"]):
                state["best"], state["best_epoch"], state["bad"] = jt, state["epoch"], 0
                torch.save(model.state_dict(), rdir / "best.pt")
            else:
                state["bad"] += 1
            save_progress()
            print(f"[loro] {a.arm}_{a.config} {a.fold} s{a.seed} epoch {state['epoch']}: train {state['history'][-1]['train_loss']} "
                  f"es_J_T {jt} best {state['best']:.5f}@{state['best_epoch']}", flush=True)
        model.load_state_dict(torch.load(rdir / "best.pt", map_location=dev))
        pred_s = predict_full(model, pool, scored, sc, dev)
        pred_e = predict_full(model, pool, es_idx, sc, dev)
        np.savez_compressed(rdir / "pred_scored.npz", sites=np.array([pool.sites[i] for i in scored]),
                            dates=np.asarray(pool.dates.values.astype("datetime64[D]")), **pred_s)
        np.savez_compressed(rdir / "pred_es.npz", sites=np.array([pool.sites[i] for i in es_idx]),
                            dates=np.asarray(pool.dates.values.astype("datetime64[D]")), **pred_e)
        save_progress()
        info = {**run_cfg, "n_fit": int(len(fit_idx)), "n_es": int(len(es_idx)), "n_scored": int(len(scored)),
                "best_epoch": state["best_epoch"], "epochs_run": state["epoch"], "best_es_J_T": state["best"],
                "history": state["history"], "pool_pins": pool.info["pool_pins"], "gpu_minutes": state["gpu_min"]}
        (rdir / "train_info.json").write_text(json.dumps(info, indent=1, default=str))
        log_result(workstream="M6-hydromet", experiment="M6R3/loro_dev_v1", model=f"{a.arm}_{a.config}.{a.fold}_s{a.seed}",
                   metric="es_J_T", value=float(state["best"]),
                   split="LORO-dev early-stopping groups (train-role, train block; development cell)",
                   n=int(len(es_idx)), artifacts=[str(rdir)],
                   notes="development row before the code review (lead rulings part 3, P3-1)",
                   extra={"pre_review": True, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
                          "fold": a.fold, "seed": a.seed,
                          "best_epoch": state["best_epoch"], "epochs_run": state["epoch"],
                          "n_fit": int(len(fit_idx)), "n_scored": int(len(scored))})
        run.metric("best_es_J_T", float(state["best"]))
        (rdir / "DONE").touch()
    return 0


if __name__ == "__main__":
    sys.exit(main())
