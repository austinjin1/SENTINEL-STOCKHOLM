#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Proof 3 of code-pin v9 for the lead's ruling (row ``d701cd1a5fce``, 2026-12-08): C1-B's CUDA-graphed stable step
(``r3.a2s_stable_c1.installed(fast=True)``) reproduces the eager stable step on TWO DIFFERENT batches with an Adam step
between them, as re-review R-A required of the frozen step. The speed is recorded.

    SENTINEL_GPUS=9 python -B scripts/eval/hydromet_r3_fast_stable_equivalence.py [--register]

**Procedure.** As ``scripts/eval/hydromet_r3_fast_equivalence.py`` (R-A):
- two identical C1-B models, one eager and one graphed, and two Adam optimisers;
- synthetic fixed batches at the training shape (256 locations x 730 days), with no pool row read;
- batch 1 captures the graph, and both optimisers step;
- the parameters are compared, then batch 2 is compared.

**Not vacuous:**
- batch 2's inputs differ from batch 1's, and the eager outputs on batch 2 differ from those on batch 1;
- batch 2 has low-flow episodes, so the exact step (k > 2) runs in the replay, and its count of k > 2 cells must be
  positive;
- tolerances as R-A: the loss at atol 0 and rtol 1e-5; each tensor at atol 1e-5 x its largest magnitude.

**Speed:** the mean seconds per training step (forward, loss, backward, synchronise) over 5 steps on batch 1, for the
graphed stable step, the graphed frozen step (``r3.fast``) and the eager stable step. K1 required <= 0.3 s per step.

Writes ``$SENTINEL_RUNS/hydromet/round3/smoke/fast_stable_equivalence.json``; ``--register`` adds one row
(value 1 = pass).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

MODULE = "sentinel/hydromet_sota/r3/a2s_stable_c1.py"


def _batch(dev, rs, B, T, NS, doy0, low_flow: bool):
    import torch

    doy = ((np.arange(T) + doy0) % 365) + 1
    ta = 10 + 10 * np.sin(2 * np.pi * doy / 365.25)[None, :] + rs.normal(0, 2, (B, T))
    f = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)  # noqa: E731
    obs = rs.uniform(size=(B, T)) < 0.4
    tw = 0.8 * ta + 2 + rs.normal(0, 0.5, (B, T))
    grab = rs.uniform(size=(B, T)) < 0.02
    b = {"z": f(rs.normal(size=(B, NS))), "ta": f(ta), "drange": f(rs.uniform(4, 12, (B, T))),
         "cloud": f(rs.uniform(0.3, 1.0, (B, T))), "doy": doy, "temp_c_mean": f(np.where(obs, tw, np.nan)),
         "temp_c_max": f(np.where(obs, tw + 1.5, np.nan)), "temp_c_7dadm": f(np.where(obs, tw + 1.2, np.nan)),
         "inst_t": f(np.where(grab, tw + 0.5, np.nan)), "inst_hour": f(np.where(grab, rs.uniform(6, 18, (B, T)), np.nan))}
    theta = np.exp(rs.normal(0, 0.5, (B, T)))
    if low_flow:
        theta[::2, 400:460] *= 1e-2
    return b, f(theta)


def _close(a, b, atol_scale=1e-5, rtol=1e-5) -> tuple:
    import torch

    m = torch.isfinite(b)
    if not torch.equal(torch.isfinite(a), m):
        return False, float("inf")
    if not m.any():
        return True, 0.0
    scale = float(b[m].abs().max())
    ok = bool(torch.allclose(a[m], b[m], rtol=rtol, atol=atol_scale * scale))
    return ok, float((a[m] - b[m]).abs().max()) / max(scale, 1e-30)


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
    os.environ.setdefault("SENTINEL_GPUS", "9")
    g = GPU.acquire_gpu("hydromet_r3_fast_stable_equivalence", min_free_mb=10000)
    PINS.verify_entry(None, must_pin=must)
    import torch

    from sentinel.hydromet_sota.r3 import a2s as M
    from sentinel.hydromet_sota.r3 import a2s_stable_c1 as S
    from sentinel.hydromet_sota.r3 import fast as FAST
    from sentinel.hydromet_sota.r3 import train as TRN

    torch.set_num_threads(4)
    dev = torch.device("cuda")
    B, T, NS = 256, TRN.WINDOW, 40
    rs = np.random.default_rng(0)
    b1, th1 = _batch(dev, rs, B, T, NS, doy0=200, low_flow=False)
    b2, th2 = _batch(dev, rs, B, T, NS, doy0=37, low_flow=True)
    sc = TRN.Scales(np.zeros(NS), np.ones(NS), {}, {"temp_c_mean": 6.0, "temp_c_max": 6.5, "temp_c_7dadm": 6.2,
                                                     "inst_t": 6.0})
    w = {k: np.ones(B) for k in ("temp_c_mean", "temp_c_max", "temp_c_7dadm", "inst_t")}
    sites = np.arange(B)
    torch.manual_seed(0)
    eager = M.build("c1", n_static=NS, config="B").to(dev).train()
    graphed = copy.deepcopy(eager)
    frozen_g = copy.deepcopy(eager)
    opt_e = torch.optim.Adam(eager.parameters(), lr=1e-3)
    opt_g = torch.optim.Adam(graphed.parameters(), lr=1e-3)

    def step(model, b, th, mode):
        model.zero_grad()
        torch.manual_seed(7)
        ctx = FAST.fast_integrators(True) if mode == "frozen_graphed" else S.installed(fast=(mode == "graphed"))
        with ctx:
            out = model(b["z"], b["ta"], b["drange"], b["cloud"], b["doy"], th)
            loss = TRN.loss_fn(out, b, sc, w, sites)
        loss.backward()
        torch.cuda.synchronize()
        return loss.detach(), {k: out[k].detach().clone() for k in ("tw", "dmax", "d7", "amp")}, \
            {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}, out["params"]

    res = {"gpu": g, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
           "script_sha256": PINS.sha256(__file__), "module_sha256": PINS.sha256(paths.REPO_ROOT / MODULE),
           "batch": B, "window": T, "rtol": 1e-5, "atol": "loss 0; tensors 1e-5 x max|tensor|", "batches": {}}
    t0 = time.time()
    eager_out, eager_loss = {}, {}
    for name, (b, th) in (("batch1_capture", (b1, th1)), ("batch2_replay_after_adam_step_low_flow", (b2, th2))):
        le, oe, ge, pe = step(eager, b, th, "eager")
        eager_out[name], eager_loss[name] = oe, float(le)
        lg, og, gg, _ = step(graphed, b, th, "graphed")
        with torch.no_grad():
            ks = S.k_stats({k: v.detach() for k, v in pe.items()}, th)
        out_cmp = {k: _close(og[k], oe[k]) for k in oe}
        grad_cmp = {n: _close(gg[n], ge[n]) for n in ge}
        res["batches"][name] = {
            "loss_eager": float(le), "loss_graphed": float(lg),
            "loss_match": bool(torch.isclose(lg, le, rtol=1e-5, atol=0.0)),
            "outputs_finite": bool(all(torch.isfinite(oe[k]).all() for k in ("tw", "dmax", "amp"))),   # d7: NaN by construction on its first days
            "outputs_match": all(v[0] for v in out_cmp.values()), "outputs_worst_rel": max(v[1] for v in out_cmp.values()),
            "gradient_tensors": len(ge), "gradients_failing": [n for n, v in grad_cmp.items() if not v[0]],
            "gradients_worst_rel": max(v[1] for v in grad_cmp.values()) if grad_cmp else None,
            "set_of_gradients_equal": set(gg) == set(ge), "k_max": ks["k_max"],
            "cells_k_over_limit": ks["cells_k_over_limit"]}
        if name == "batch1_capture":
            opt_e.step()
            opt_g.step()
            pe_ = dict(eager.named_parameters())
            res["params_equal_after_adam_step"] = all(bool(torch.equal(p.detach(), pe_[n].detach()))
                                                      for n, p in graphed.named_parameters())
    res["inputs_differ_between_batches"] = bool(float((b1["ta"] - b2["ta"]).abs().max()) > 0
                                                and float((th1 - th2).abs().max()) > 0
                                                and int((np.asarray(b1["doy"]) != np.asarray(b2["doy"])).sum()) > 0)
    o1, o2 = eager_out["batch1_capture"], eager_out["batch2_replay_after_adam_step_low_flow"]
    diffs = {}
    for k in o1:
        both = torch.isfinite(o1[k]) & torch.isfinite(o2[k])
        diffs[k] = float((o1[k] - o2[k])[both].abs().max()) if both.any() else 0.0
    res["eager_output_differences_b1_b2"] = diffs
    res["eager_outputs_differ_between_batches"] = bool(all(v > 0 for v in diffs.values()))
    res["exact_step_exercised_in_replay"] = res["batches"]["batch2_replay_after_adam_step_low_flow"]["cells_k_over_limit"] > 0
    res["graph_cache_entries"] = len(S._GRAPHED)
    speed = {}
    for mode, model in (("graphed_stable", graphed), ("graphed_frozen", frozen_g), ("eager_stable", eager)):
        step(model, b1, th1, mode if mode != "graphed_stable" else "graphed")       # warm-up (and capture)
        ts = []
        for _ in range(5):
            s0 = time.time()
            step(model, b1, th1, {"graphed_stable": "graphed", "graphed_frozen": "frozen_graphed",
                                  "eager_stable": "eager"}[mode])
            ts.append(time.time() - s0)
        speed[mode] = round(float(np.mean(ts)), 4)
    res["seconds_per_step"] = speed
    res["k1_limit_s_per_step"] = 0.3
    res["pass"] = bool(all(v["loss_match"] and v["outputs_match"] and not v["gradients_failing"]
                           and v["set_of_gradients_equal"] and v["outputs_finite"] for v in res["batches"].values())
                       and res["params_equal_after_adam_step"] and res["inputs_differ_between_batches"]
                       and res["eager_outputs_differ_between_batches"] and res["exact_step_exercised_in_replay"]
                       and res["graph_cache_entries"] == 1)
    res["seconds"] = round(time.time() - t0, 1)
    out = paths.RUNS_ROOT / "hydromet" / "round3" / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    rec = out / "fast_stable_equivalence.json"
    rec.write_text(json.dumps(res, indent=1))
    rec_sha = hashlib.sha256(rec.read_bytes()).hexdigest()
    print(json.dumps(res, indent=1))
    if a.register:
        row = log_result(workstream="M6-hydromet", experiment="hydromet_round3/fast_stable_equivalence",
                         model="c1_B graphed stable step", metric="pass", value=1.0 if res["pass"] else 0.0,
                         split="synthetic fixed batches (no data row); two batches with an Adam step between",
                         artifacts=[str(rec)], notes="lead ruling d701cd1a5fce: v9 proof 3 (CUDA graph = eager on two "
                                                     "batches, the exact step exercised; speed recorded)",
                         extra={"pre_review": True, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
                                "record_sha256": rec_sha, "script_sha256": res["script_sha256"],
                                "seconds_per_step": speed, "batches": res["batches"],
                                "params_equal_after_adam_step": res["params_equal_after_adam_step"]})
        print("registered", row["id"], "record sha256", rec_sha)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
