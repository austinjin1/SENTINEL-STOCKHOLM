#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Gate K1 smoke for C1 δ-A2S-T and its free head (round-3 amendment §5.1; lead ruling H6: K1 smoke runs are
allowed before the code-pin entry). **A smoke: nothing is scored, nothing is registered.**

    SENTINEL_GPUS=7 python -B scripts/train/hydromet_r3_k1_smoke_attempt3.py

* data: ≤ 50 FINAL train-role sonde sites of the round-3 US pool (train block only), the first 50 by key;
* attempt 3 (the final one; lead K1 ruling 2026-12-07, row ``17dbf830c768``): C1-B with CUDA graphs of the frozen
  integrators (``r3/fast.py``, the one allowed fix) and the free head B (its first assessment); C1-A is dropped (R1).
  23 optimiser steps at batch 256 over 730-day windows; the first 3 are warm-up (they include the graph capture);
  s/step is the median of the rest;
* checks (K1): every gradient finite through the 730 integrator steps; s/step ≤ 0.3 on the card;
* configuration B uses a synthetic θ = exp(N(0, 0.5)) here: K1 tests timing and gradient health only. The real
  per-fold clean-stop Q̂ enters with the LORO runner.

GPU: an RTX 2080 Ti through ``sentinel.core.gpu`` (``--min-free-mb`` 10000). Writes
``$SENTINEL_RUNS/hydromet/round3/smoke/k1_smoke_attempt3.json`` (attempt 2 stays in ``k1_smoke.json``).
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np


ATTEMPT = 3      # lead K1 ruling R2: c1_B's one fix and one final re-run; R3: free_head_B's first assessment
RULING = {"file": "docs/preregistration/hydromet_round3_k1_lead_ruling_20261207.md", "row": "17dbf830c768"}
ARMS = (("c1", "B", True), ("free_head", "B", False))      # (arm, configuration, graphed frozen integrators)
HISTORY = ["attempt 1, 2026-12-07 22:43 EST, before any code-pin entry: c1_A step 0 gave a finite loss but NaN "
           "gradients (squared NaN differences selected after the square: 0 x NaN in the backward pass); Adam made "
           "every parameter NaN and step 1 crashed (loss None). Fix: r3/train.py _masked_sq (mask before the square) "
           "and a sampler and station weights that count only grab rows with a time; regression tests "
           "tests/test_hydromet_r3_train.py. No other arm ran.",
           "attempt 2, 2026-12-07 23:0x EST, entry v2 (84f68781cb23), GPU 8: gradients finite in every arm; s/step "
           "c1_A 0.348, c1_B 0.489 (both over 0.30: FAIL), free_head_A 0.026 (pass). Lead ruling R1: c1_A DROPPED; "
           "R2: c1_B gets one fix (launch overhead: CUDA graphs of the frozen integrators, r3/fast.py) and this final re-run; R3: the free head mirrors B."]


def main() -> int:
    from sentinel.core import gpu as GPU
    from sentinel.core import paths
    from sentinel.core.runlog import TrainingRun
    from sentinel.hydromet_sota.r3 import a2s as M
    from sentinel.hydromet_sota.r3 import pool as P
    from sentinel.hydromet_sota.r3 import fast as FAST
    from sentinel.hydromet_sota.r3 import train as TRN

    from sentinel.hydromet_sota.r3 import pins as PINS

    entry_sha, _, entry_row = PINS.verify_entry(
        None, must_pin=[PINS.rel_of(__file__), "$RUNS/hydromet/round3/gates/stop_rule_K1.json"])
    os.environ.setdefault("SENTINEL_GPUS", "8")
    g = GPU.acquire_gpu("hydromet_r3_k1_smoke", min_free_mb=10000)
    import torch

    dev = torch.device("cuda")
    torch.set_num_threads(6)
    loc = P.G.guarded_read_parquet(P.POOL_DIR / "locations.parquet")
    smoke_sites = sorted(loc.loc[loc["keep"] & (loc["kind"] == "final_sonde"), "site"])[:50]
    out_dir = paths.RUNS_ROOT / "hydromet" / "round3" / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"gpu": g, "n_sites": len(smoke_sites), "smoke": True, "registered": False, "attempt": ATTEMPT,
           "history": HISTORY, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row, "arms": {}}
    with TrainingRun("M6-hydromet", "hydromet_round3/k1_smoke (smoke; nothing scored)", config={"n_sites": 50},
                     data=["hydromet_r3_pool (50 train-role sites, train block)"], plan_ref="amendment §5.1 K1",
                     iteration="round3-smoke", artifacts_dir=str(out_dir)) as run:
        pool = P.load_r3_pool(subset=smoke_sites)
        idx = np.arange(len(pool.sites))
        sc = TRN.fit_scales(pool, idx)
        w = TRN.station_weights(pool)
        rs = np.random.default_rng(0)
        theta_all = np.exp(rs.normal(0, 0.5, pool.ta.shape)).astype("float32")
        for arm, config, compiled in ARMS:
            torch.manual_seed(0)
            model = M.build(arm, n_static=len(sc.z_mean), config=config).to(dev).train()
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            samp = TRN.WindowSampler(pool, idx, seed=0, batch=256)
            torch.cuda.reset_peak_memory_stats()
            times, finite = [], True
            for step in range(23):
                sites, end = samp.draw()
                b = TRN.batch_tensors(pool, sites, end, sc, dev)
                th = None
                if config == "B":
                    sl = slice(end - TRN.WINDOW + 1, end + 1)
                    th = torch.tensor(theta_all[sites, sl], device=dev)
                torch.cuda.synchronize()
                t0 = time.time()
                with FAST.fast_integrators(compiled):
                    outp = model(b["z"], b["ta"], b["drange"], b["cloud"], b["doy"], th)
                    loss = TRN.loss_fn(outp, b, sc, w, sites)
                opt.zero_grad()
                loss.backward()
                finite &= all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
                opt.step()
                torch.cuda.synchronize()
                times.append(time.time() - t0)
            sps = float(np.median(times[3:]))
            res["arms"][f"{arm}_{config}"] = {"s_per_step_median": round(sps, 4), "grads_finite": bool(finite),
                                              "graphed_frozen_integrators": bool(compiled),
                                              "warmup_s_incl_capture": round(float(sum(times[:3])), 2),
                                              "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                                              "k1_pass": bool(finite and sps <= 0.3)}
            print(f"[k1] {arm}_{config}: {res['arms'][f'{arm}_{config}']}", flush=True)
            run.metric(f"s_per_step_{arm}_{config}", sps)
        res["k1_pass_all"] = all(a["k1_pass"] for a in res["arms"].values())
        res["ruling"] = RULING
        (out_dir / f"k1_smoke_attempt{ATTEMPT}.json").write_text(json.dumps(res, indent=1, default=str))
        run.note(f"K1 smoke: pass_all={res['k1_pass_all']}; nothing scored or registered")
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
