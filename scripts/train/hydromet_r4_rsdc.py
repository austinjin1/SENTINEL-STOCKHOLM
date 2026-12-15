#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""R-SDc LORO-dev runner (round-4 amendment §4; ``sentinel.hydromet_sota.r4.rsdc``). GPU through the lock helper,
<= 2 h per process (resumable; exit 75 = run again), never GPU 2.

    SENTINEL_GPUS=8 python -B scripts/train/hydromet_r4_rsdc.py --fold R1_northeast --smoke     # timing only
    SENTINEL_GPUS=8 python -B scripts/train/hydromet_r4_rsdc.py --fold R1_northeast --seed 0 --stamp-row <id>

``--smoke``: 2,000 steps on the real fold data, timed; writes ``smoke_timing.json`` and nothing else; uncounted and
never registered (amendment §5 caps). It gives the GPU-h estimate for 6 folds x 3 seeds x 986,400 steps; above 18
GPU-h the lead decides before any full run (stamp ruling).
A full run needs a lead row releasing ``"M6R4/K"`` (Stage K). It writes ``pred_scored.npz`` (sites, dates, tw, d7)
under ``$RUNS/hydromet/round4/loro/rsdc/<fold>/s<seed>/``. U-1 prediction (amendment §5, re-check F-3) is added
with the pinned input-only U-1 loader before Stage K; until then a full run refuses (``U1_READY``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time

import numpy as np

EXIT_RESUME = 75
U1_READY = False
SMOKE_STEPS = 2000
VAL_FRAC, VAL_SEED = 0.20, 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target", choices=["tw", "d7"], default="tw", help="ruling 02: one model per target")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stamp-row", default=None)
    ap.add_argument("--budget-min", type=float, default=105.0)
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.hydromet_sota.r4 import pins as P4

    entry_sha, _, entry_row = P4.verify_entry(must_pin=[P4.rel_of(__file__), "sentinel/hydromet_sota/r4/rsdc.py"])
    if not a.smoke:
        if not a.stamp_row:
            raise SystemExit("a full R-SDc run needs --stamp-row (Stage K release)")
        from sentinel.core.registry import read_registry

        rr = [r for r in read_registry() if r.get("id") == a.stamp_row]
        if not rr or (rr[0].get("extra") or {}).get("written_by") != "lead" or \
                "M6R4/K" not in ((rr[0].get("extra") or {}).get("releases") or []):
            raise SystemExit(f"row {a.stamp_row} is not a lead row releasing M6R4/K")
        if not U1_READY:
            raise SystemExit("U-1 prediction is not wired yet (re-check F-3): a full Stage K run refuses")
    cfg = json.loads((paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json").read_text())
    if a.fold not in cfg["loro_dev"]["regions"]:
        raise SystemExit(f"unknown fold {a.fold}")
    root = paths.RUNS_ROOT / "hydromet" / "round4" / ("smoke" if a.smoke else "loro") / f"rsdc_{a.target}" / a.fold / f"s{a.seed}"
    root.mkdir(parents=True, exist_ok=True)
    qdir = paths.RUNS_ROOT / "hydromet" / "round3" / "qhat" / a.fold / "s0"
    qinfo = json.loads((qdir / "qhat_info.json").read_text())
    if qinfo.get("qhat_provenance") != "qhat_clean_stop" or \
            hashlib.sha256((qdir / "qhat_log.npy").read_bytes()).hexdigest() != qinfo["qhat_sha256"]:
        raise SystemExit("the fold's Q-hat is not the verified clean stop: refusing")

    from sentinel.hydromet_sota.r3 import pool as P
    from sentinel.hydromet_sota.r3 import refs as RF
    from sentinel.hydromet_sota.r3 import train as TRN
    from sentinel.hydromet_sota.r3.loro import fold_sets
    from sentinel.hydromet_sota.r4 import rsdc as R

    pool = P.load_r3_pool()
    if json.loads((qdir / "sites.json").read_text()) != list(pool.sites):
        raise SystemExit("the Q-hat site order differs from the pool's")
    fit_idx, es_idx, scored = fold_sets(pool, a.fold)
    train_locs = np.r_[fit_idx, es_idx]
    groups = np.array(sorted({str(g) for g in pool.basin_group[train_locs]}))
    n_val = max(1, int(round(VAL_FRAC * len(groups))))
    val_groups = set(np.random.default_rng(VAL_SEED).permutation(groups)[:n_val])
    is_val = np.array([str(pool.basin_group[i]) in val_groups for i in train_locs])
    fit_locs, val_locs = train_locs[~is_val], train_locs[is_val]
    y = np.asarray(pool.y[R.TARGETS[a.target]], "float64")
    dyn = R.dynamic_inputs(pool.forc, pool.static["elev_m"].to_numpy(), np.load(qdir / "qhat_log.npy"))
    st = TRN.static_matrix(pool.static, RF.schema_attr_cols(pool))
    norm = R.fit_norm(dyn, st, y, fit_locs)
    xs, ss = R.apply_norm(dyn, st, norm)
    pairs = R.windows(y, fit_locs)
    if not len(pairs):
        raise SystemExit("no training window")
    from sentinel.core import gpu as GPU

    g = GPU.acquire_gpu(f"hydromet_r4_rsdc_{a.target}_{a.fold}_s{a.seed}{'_smoke' if a.smoke else ''}", min_free_mb=6000)
    P4.verify_entry(must_pin=[P4.rel_of(__file__)])
    import torch

    torch.set_num_threads(4)
    dev = "cuda"
    x_all = torch.as_tensor(xs, device=dev)
    s_all = torch.as_tensor(ss, device=dev)
    yz_all = torch.as_tensor(np.nan_to_num((y - norm.y_mean) / norm.y_std).astype("float32"), device=dev)
    stt = R.init_state(1000 + a.seed, dyn.shape[-1], ss.shape[-1], dev)
    ck = root / "checkpoint.pt"
    if ck.exists() and not a.smoke:
        R.load_checkpoint(ck, stt)
    t0 = time.time()
    if a.smoke:
        R.train(stt, x_all, s_all, yz_all, pairs, until_step=100, device=dev)          # warm-up (cuDNN)
        torch.cuda.synchronize()
        t1 = time.time()
        R.train(stt, x_all, s_all, yz_all, pairs, until_step=100 + SMOKE_STEPS, device=dev)
        torch.cuda.synchronize()
        sps = (time.time() - t1) / SMOKE_STEPS
        est = sps * R.STEPS / 3600
        out = {"fold": a.fold, "target": a.target, "gpu": g, "s_per_step": sps, "gpu_h_per_run": est, "gpu_h_6x3": est * 18,
               "n_train_windows": int(len(pairs)), "n_fit_locs": int(len(fit_locs)), "n_val_locs": int(len(val_locs)),
               "steps": R.STEPS, "code_pin_entry_sha256": entry_sha, "note": "smoke: uncounted, never registered"}
        (root / "smoke_timing.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1))
        return 0
    deadline = t0 + a.budget_min * 60
    R.train(stt, x_all, s_all, yz_all, pairs, deadline=deadline, device=dev, log=lambda m: print(m, flush=True))
    R.save_checkpoint(ck, stt)
    if stt["step"] < R.STEPS:
        print(f"[rsdc] step {stt['step']}/{R.STEPS}; exit {EXIT_RESUME} to resume", flush=True)
        return EXIT_RESUME
    raise SystemExit("prediction and U-1 sealing are added with the U-1 loader before Stage K")


if __name__ == "__main__":
    sys.exit(main())
