#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""LORO-dev fit of C1-B (δ-A2S-T, configuration B) or the free head B (round-3 amendment §4, §5.1; lead K1 ruling
2026-12-07, row ``17dbf830c768``; independent review of code-pin v2 and the lead's rulings on it).

    SENTINEL_GPUS=8 python -B scripts/train/hydromet_r3_loro_b.py --arm c1 --fold R1_northeast --seed 0

* **K1 enforced** (review F3): ``r3/gates.py`` refuses C1-A (dropped), the free head A and any arm without a K1 pass
  in ``smoke/k1_smoke_attempt3.json``.
* **θ** (review F6): from the fold's clean-stop Q̂ (``scripts/data/hydromet_r3_qhat.py``; sha256 and site order
  checked), built by the frozen ``Air2StreamQ.set_qhat`` logic (``r3.schema_gbm.theta_from_qhat``), exactly as Pc-Q,
  NaN-safe.
* **Training:** C1 through CUDA graphs of the frozen integrators (``r3/fast.py``, ruling R2); the free head eager.
  A step with a non-finite loss or gradient is skipped and counted; more than 10 % in an epoch stops the run
  (review F11).
* **Prediction** (review F5): both arms windowed as trained (``r3/predict.py``: 730-day windows, the last 365 days
  kept), for early stopping and for the saved predictions.
* **DO head** (amendment §5.1, review F10): the frozen ``WeightedDOSatRatio`` over the arm's Tw, its monthly ratio
  fitted on the fold's training DO rows; saved as ``do_mean`` / ``do_min`` (descriptive cells).
* Folds, early-stopping groups and J_T: ``r3/loro.py``. Optimiser: ``round3_config.json`` ``arms.C1.optimiser``.

The data are loaded before a GPU is taken and the pins are verified again after it (review F12). Resumable
(checkpoint every epoch; exit 75 after ``--budget-min`` GPU minutes; the sampler and the noise are seeded per epoch).
K4 (lead ruling (c), 2026-12-08): the stage "C1 and its ablation" (declared 6 GPU-h) STOPS a C1 job at twice that;
the free head, an ablation the claim rules require, is never stopped: it writes a report (``loro/k4_report.txt``) and
continues. Threads: 4 (lead CPU rule). A development cell (P3-1): every row carries ``extra.pre_review = true`` and the
code-pin entry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

EXIT_RESUME, EXIT_K4 = 75, 3
STAGE_STOP_GPU_MIN = 2 * 6.0 * 60
MAX_SKIP_FRACTION = 0.10


def stage_gpu_minutes(loro_root: Path) -> float:
    tot = 0.0
    for pat in ("c1_*/*/s*/progress.json", "free_head_*/*/s*/progress.json"):
        for f in loro_root.glob(pat):
            try:
                tot += float(json.loads(f.read_text()).get("gpu_min", 0.0))
            except (OSError, ValueError):
                pass
    return tot


def k4_stop(arm: str, loro_root: Path) -> bool:
    """True for C1 (a candidate: K4 stops it); the free head (an ablation) only reports (lead ruling (c))."""
    msg = (f"{time.strftime('%F %T %Z')} K4: the stage 'C1 and its ablation' has reached twice its declared 6 GPU-h; "
           + ("C1 STOPS" if arm == "c1" else "the free head continues (ablation: report only)") + "\n")
    with open(loro_root / "k4_report.txt", "a") as fh:
        fh.write(msg)
    print(msg.strip(), flush=True)
    return arm == "c1"


class _SavedTw:
    """The ``temp_model`` surface the frozen DO ratio reads: the arm's saved Tw at given pool locations."""

    def __init__(self, idx, tw):
        self.row = {int(i): k for k, i in enumerate(idx)}
        self.tw = tw

    def predict(self, data, fs, site_idx, t_idx) -> dict:
        r = np.array([self.row[int(i)] for i in site_idx], int)
        return {"temp_c_mean": self.tw[r][:, np.asarray(t_idx, int)]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=["c1", "free_head"])
    ap.add_argument("--fold", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget-min", type=float, default=100.0)
    ap.add_argument("--entry", default=None, help="code-pin entry (default: the latest registered version)")
    a = ap.parse_args()
    from sentinel.core import gpu as GPU
    from sentinel.core import paths
    from sentinel.core.registry import log_result
    from sentinel.core.runlog import TrainingRun
    from sentinel.hydromet_sota.r3 import gates as GT
    from sentinel.hydromet_sota.r3 import pins as PINS

    must = [PINS.rel_of(__file__), "$RUNS/hydromet/round3/gates/stop_rule_K2.json"]
    entry_sha, _, entry_row = PINS.verify_entry(a.entry, must_pin=must)
    k1 = GT.assert_k1_pass(a.arm, "B")
    cfg = json.loads((paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json").read_text())
    oc = cfg["arms"]["C1"]["optimiser"]
    if a.fold not in cfg["loro_dev"]["regions"]:
        raise SystemExit(f"unknown fold {a.fold}")
    qdir = paths.RUNS_ROOT / "hydromet" / "round3" / "qhat" / a.fold / "s0"
    if not (qdir / "DONE").exists():
        raise SystemExit(f"no clean-stop Q-hat for {a.fold} ({qdir}): C1-B fits after it exists (ruling R4)")
    qinfo = json.loads((qdir / "qhat_info.json").read_text())
    if qinfo.get("qhat_provenance") != "qhat_clean_stop":
        raise SystemExit("Q-hat is not a clean stop: refusing")
    if hashlib.sha256((qdir / "qhat_log.npy").read_bytes()).hexdigest() != qinfo["qhat_sha256"]:
        raise SystemExit("qhat_log.npy differs from the sha256 in its qhat_info.json: refusing")
    loro_root = paths.RUNS_ROOT / "hydromet" / "round3" / "loro"
    rdir = loro_root / f"{a.arm}_B" / a.fold / f"s{a.seed}"
    rdir.mkdir(parents=True, exist_ok=True)
    if (rdir / "DONE").exists():
        print(f"[loro-b] {rdir} already done")
        return 0
    if stage_gpu_minutes(loro_root) >= STAGE_STOP_GPU_MIN and k4_stop(a.arm, loro_root):
        return EXIT_K4
    import torch

    from sentinel.hydromet_sota.r3 import a2s as M
    from sentinel.hydromet_sota.r3 import fast as FAST
    from sentinel.hydromet_sota.r3 import pool as P
    from sentinel.hydromet_sota.r3 import predict as PR
    from sentinel.hydromet_sota.r3 import refs as R
    from sentinel.hydromet_sota.r3 import schema_gbm as SG
    from sentinel.hydromet_sota.r3 import train as TRN
    from sentinel.hydromet_sota.r3.loro import fold_sets, j_t

    torch.set_num_threads(4)
    pool = P.load_r3_pool()
    if json.loads((qdir / "sites.json").read_text()) != list(pool.sites):
        raise SystemExit("the Q-hat site order differs from the pool's: refusing")
    theta = SG.theta_from_qhat(np.load(qdir / "qhat_log.npy"))
    fit_idx, es_idx, scored = fold_sets(pool, a.fold)
    sc = TRN.fit_scales(pool, fit_idx)
    w = TRN.station_weights(pool)
    g = GPU.acquire_gpu(f"hydromet_r3_loro_{a.arm}_B_{a.fold}_s{a.seed}", min_free_mb=10000)
    PINS.verify_entry(a.entry, must_pin=must)                    # again, after the wait for the card (review F12)
    t_start = time.time()
    dev = torch.device("cuda")
    run_cfg = {"arm": a.arm, "config": "B", "fold": a.fold, "seed": a.seed, "code_pin_entry_sha256": entry_sha,
               "code_pin_entry_row": entry_row, "pre_review": True, "optimiser": oc, "gpu": g,
               "graphed_frozen_integrators": a.arm == "c1", "prediction": "windowed 730/365 (r3/predict.py)",
               "theta": "frozen Air2StreamQ.set_qhat on the fold's clean-stop Q-hat", "k1": k1,
               "qhat_sha256": qinfo["qhat_sha256"], "qhat_best_iteration": qinfo.get("best_iteration")}
    with TrainingRun("M6-hydromet", f"M6R3/loro_dev_v1 {a.arm}_B {a.fold} s{a.seed}", config=run_cfg,
                     data=["hydromet_r3_pool", "hydromet_sota_v2 pinned pool", f"qhat {a.fold}"],
                     plan_ref="hydromet_round3_amendment.md §4; K1 ruling 2026-12-07; review of v2",
                     iteration="round3-dev", artifacts_dir=str(rdir)) as run:
        torch.manual_seed(a.seed)
        model = M.build(a.arm, n_static=len(sc.z_mean), config="B").to(dev)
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

        save_progress()
        n_steps = int(oc["steps_per_epoch"])
        while state["epoch"] < int(oc["max_epochs"]) and state["bad"] < int(oc["patience"]):
            if (time.time() - t_start) / 60 > a.budget_min:
                save_progress()
                print(f"[loro-b] budget reached at epoch {state['epoch']}; exit {EXIT_RESUME} to resume", flush=True)
                return EXIT_RESUME
            if stage_gpu_minutes(loro_root) >= STAGE_STOP_GPU_MIN and k4_stop(a.arm, loro_root):
                save_progress()
                return EXIT_K4
            samp.rs = np.random.default_rng([a.seed, state["epoch"]])
            torch.manual_seed(1000 * a.seed + state["epoch"])
            model.train()
            tl, ts, n_skip = [], [], 0
            for _ in range(n_steps):
                sites, end = samp.draw()
                b = TRN.batch_tensors(pool, sites, end, sc, dev)
                sl = slice(end - TRN.WINDOW + 1, end + 1)
                th = torch.tensor(np.ascontiguousarray(theta[sites, sl]), dtype=torch.float32, device=dev)
                t0 = time.time()
                with FAST.fast_integrators(a.arm == "c1"):
                    out = model(b["z"], b["ta"], b["drange"], b["cloud"], b["doy"], th)
                    loss = TRN.loss_fn(out, b, sc, w, sites)
                if loss is None or not torch.isfinite(loss):
                    n_skip += 1
                    continue
                opt.zero_grad()
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))   # measures; never clips
                if not torch.isfinite(gn):
                    n_skip += 1
                    opt.zero_grad()
                    continue
                opt.step()
                tl.append(float(loss.detach()))
                ts.append(time.time() - t0)
            if n_skip > MAX_SKIP_FRACTION * n_steps:
                save_progress()
                raise FloatingPointError(f"{n_skip} of {n_steps} steps non-finite in epoch {state['epoch']}")
            pred = PR.predict_windowed(model, pool, es_idx, sc, dev, theta=theta)
            jt = j_t(pred, pool, es_idx)
            state["epoch"] += 1
            state["history"].append({"epoch": state["epoch"], "train_loss": float(np.mean(tl)) if tl else None,
                                     "es_J_T": jt, "s_per_step": float(np.median(ts)) if ts else None,
                                     "skipped_steps": n_skip})
            if jt is not None and jt < state["best"] - float(oc["min_delta"]):
                state["best"], state["best_epoch"], state["bad"] = jt, state["epoch"], 0
                torch.save(model.state_dict(), rdir / "best.pt")
            else:
                state["bad"] += 1
            save_progress()
            print(f"[loro-b] {a.arm}_B {a.fold} s{a.seed} epoch {state['epoch']}: train "
                  f"{state['history'][-1]['train_loss']} es_J_T {jt} best {state['best']:.5f}@{state['best_epoch']} "
                  f"skipped {n_skip}", flush=True)
        if not (rdir / "best.pt").exists() or not np.isfinite(state["best"]):
            raise SystemExit("[loro-b] no finite early-stopping J_T: nothing to register")
        model.load_state_dict(torch.load(rdir / "best.pt", map_location=dev))
        dates = np.asarray(pool.dates.values.astype("datetime64[D]"))
        d = R.PoolData(pool)
        tall = np.arange(len(pool.dates))
        preds = {}
        for name, idx in (("scored", scored), ("es", es_idx)):
            preds[name] = PR.predict_windowed(model, pool, idx, sc, dev, theta=theta)
        both = np.r_[scored, es_idx]
        do = R.do_head(_SavedTw(both, np.concatenate([preds["scored"]["tw"], preds["es"]["tw"]], 0)),
                       f"{a.arm}_B").fit(d, None, fit_idx, es_idx)
        for name, idx in (("scored", scored), ("es", es_idx)):
            od = do.predict(d, None, idx, tall)
            np.savez_compressed(rdir / f"pred_{name}.npz", sites=np.array([pool.sites[i] for i in idx]), dates=dates,
                                do_mean=od["do_mgl_mean"], do_min=od["do_mgl_min"], **preds[name])
        save_progress()
        info = {**run_cfg, "n_fit": int(len(fit_idx)), "n_es": int(len(es_idx)), "n_scored": int(len(scored)),
                "best_epoch": state["best_epoch"], "epochs_run": state["epoch"], "best_es_J_T": state["best"],
                "history": state["history"], "pool_pins": pool.info["pool_pins"], "gpu_minutes": state["gpu_min"],
                "do_head": do.info}
        (rdir / "train_info.json").write_text(json.dumps(info, indent=1, default=str))
        log_result(workstream="M6-hydromet", experiment="M6R3/loro_dev_v1", model=f"{a.arm}_B.{a.fold}_s{a.seed}",
                   metric="es_J_T", value=float(state["best"]),
                   split="LORO-dev early-stopping groups (train-role, train block; development cell)",
                   n=int(len(es_idx)), artifacts=[str(rdir)],
                   notes="development row before the code review (lead rulings part 3, P3-1)",
                   extra={"pre_review": True, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
                          "fold": a.fold, "seed": a.seed, "best_epoch": state["best_epoch"],
                          "epochs_run": state["epoch"], "qhat_sha256": qinfo["qhat_sha256"],
                          "n_fit": int(len(fit_idx)), "n_scored": int(len(scored))})
        run.metric("best_es_J_T", float(state["best"]))
        (rdir / "DONE").touch()
    return 0


if __name__ == "__main__":
    sys.exit(main())
