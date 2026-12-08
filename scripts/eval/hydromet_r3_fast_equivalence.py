#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Lead K1 ruling R2 and the re-review of code-pin v3 (R-A), on the GPU: the optimised C1-B step (CUDA graphs of the
frozen integrators, ``sentinel.hydromet_sota.r3.fast``) reproduces the eager step on TWO DIFFERENT batches with an
optimiser step between them, which proves that the graph's static inputs are refreshed on every replay.

    SENTINEL_GPUS=7 python -B scripts/eval/hydromet_r3_fast_equivalence.py --register

Two identical C1-B models (eager and graphed) and two Adam optimisers. Batch 1 (captures the graph): outputs, loss and
every gradient are compared; both optimisers step. Then the parameters are compared, and batch 2 — new air
temperature, θ, window end and day-of-year — is compared the same way (a replay with refreshed inputs and the updated
parameters). Synthetic fixed batches (no pool row is read) at the training shape: 256 locations x 730 days.

Not vacuous (lead ruling D3-5 (a)): the record shows that batch 2's inputs differ from batch 1's AND that the eager
step's outputs on batch 2 differ from its outputs on batch 1; otherwise agreement on batch 2 would not show that the
graph's static inputs were refreshed. Tolerances (the ruling's rtol 1e-5): the loss at atol 0; each output and gradient
tensor at atol 1e-5 x its largest magnitude. Writes ``$SENTINEL_RUNS/hydromet/round3/smoke/fast_equivalence.json``; with ``--register`` one registry row
(value 1 = pass) carrying the record's sha256, which ``r3/gates.py`` requires before any C1-B fit.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time

import numpy as np


def _batch(dev, rs, B, T, NS, doy0):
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
    return b, f(np.exp(rs.normal(0, 0.5, (B, T))))


def _close(a, b, atol_scale=1e-5, rtol=1e-5) -> tuple:
    """NaN-aware: the finite patterns must be identical (outputs such as 7-DADMax are NaN by construction on their
    first days), and the finite cells must agree within rtol and atol = atol_scale x their largest magnitude."""
    import torch

    m = torch.isfinite(b)
    if not torch.equal(torch.isfinite(a), m):
        return False, float("inf")
    if not m.any():
        return True, 0.0
    scale = float(b[m].abs().max())
    ok = bool(torch.allclose(a[m], b[m], rtol=rtol, atol=atol_scale * scale))
    worst = float((a[m] - b[m]).abs().max()) / max(scale, 1e-30)
    return ok, worst


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    from sentinel.core import gpu as GPU
    from sentinel.core import paths
    from sentinel.core.registry import log_result
    from sentinel.hydromet_sota.r3 import pins as PINS

    entry_sha, _, entry_row = PINS.verify_entry(None, must_pin=[PINS.rel_of(__file__),
                                                                 "sentinel/hydromet_sota/r3/fast.py"])
    script_sha = PINS.sha256(__file__)
    os.environ.setdefault("SENTINEL_GPUS", "8")
    g = GPU.acquire_gpu("hydromet_r3_fast_equivalence", min_free_mb=10000)
    PINS.verify_entry(None, must_pin=[PINS.rel_of(__file__)])
    import torch

    from sentinel.hydromet_sota.r3 import a2s as M
    from sentinel.hydromet_sota.r3 import fast as FAST
    from sentinel.hydromet_sota.r3 import train as TRN

    torch.set_num_threads(4)
    dev = torch.device("cuda")
    B, T, NS = 256, TRN.WINDOW, 40
    rs = np.random.default_rng(0)
    b1, th1 = _batch(dev, rs, B, T, NS, doy0=200)
    b2, th2 = _batch(dev, rs, B, T, NS, doy0=37)
    sc = TRN.Scales(np.zeros(NS), np.ones(NS), {}, {"temp_c_mean": 6.0, "temp_c_max": 6.5, "temp_c_7dadm": 6.2,
                                                     "inst_t": 6.0})
    w = {k: np.ones(B) for k in ("temp_c_mean", "temp_c_max", "temp_c_7dadm", "inst_t")}
    sites = np.arange(B)
    torch.manual_seed(0)
    eager = M.build("c1", n_static=NS, config="B").to(dev).train()
    graphed = copy.deepcopy(eager)
    opt_e = torch.optim.Adam(eager.parameters(), lr=1e-3)
    opt_g = torch.optim.Adam(graphed.parameters(), lr=1e-3)

    def step(model, b, th, fast):
        model.zero_grad()
        torch.manual_seed(7)                                    # the same attribute noise in both runs
        with FAST.fast_integrators(fast):
            out = model(b["z"], b["ta"], b["drange"], b["cloud"], b["doy"], th)
            loss = TRN.loss_fn(out, b, sc, w, sites)
        loss.backward()
        torch.cuda.synchronize()
        outs = {k: out[k].detach().clone() for k in ("tw", "dmax", "d7", "amp")}
        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        return loss.detach(), outs, grads

    res = {"gpu": g, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row, "script_sha256": script_sha,
           "config": "B", "batch": B, "window": T, "rtol": 1e-5, "atol": "loss 0; tensors 1e-5 x max|tensor|",
           "batches": {}}
    t0 = time.time()
    eager_out, eager_loss = {}, {}
    for name, (b, th) in (("batch1_capture", (b1, th1)), ("batch2_replay_after_adam_step", (b2, th2))):
        le, oe, ge = step(eager, b, th, False)
        eager_out[name], eager_loss[name] = oe, float(le)
        lg, og, gg = step(graphed, b, th, True)
        loss_ok = bool(torch.isclose(lg, le, rtol=1e-5, atol=0.0))
        out_cmp = {k: _close(og[k], oe[k]) for k in oe}
        grad_cmp = {n: _close(gg[n], ge[n]) for n in ge}
        res["batches"][name] = {
            "loss_eager": float(le), "loss_graphed": float(lg), "loss_match": loss_ok,
            "outputs_match": all(v[0] for v in out_cmp.values()),
            "outputs_worst_rel": max(v[1] for v in out_cmp.values()),
            "gradient_tensors": len(ge), "gradients_failing": [n for n, v in grad_cmp.items() if not v[0]],
            "gradients_worst_rel": max(v[1] for v in grad_cmp.values()) if grad_cmp else None,
            "set_of_gradients_equal": set(gg) == set(ge)}
        if name == "batch1_capture":
            opt_e.step()
            opt_g.step()
            pe = dict(eager.named_parameters())
            res["params_equal_after_adam_step"] = all(bool(torch.equal(p.detach(), pe[n].detach()))
                                                      for n, p in graphed.named_parameters())
    res["input_differences_b1_b2"] = {
        "ta_max_abs": float((b1["ta"] - b2["ta"]).abs().max()), "theta_max_abs": float((th1 - th2).abs().max()),
        "doy_cells_differing": int((np.asarray(b1["doy"]) != np.asarray(b2["doy"])).sum())}
    res["inputs_differ_between_batches"] = bool(res["input_differences_b1_b2"]["ta_max_abs"] > 0
                                                and res["input_differences_b1_b2"]["theta_max_abs"] > 0
                                                and res["input_differences_b1_b2"]["doy_cells_differing"] > 0)
    o1, o2 = eager_out["batch1_capture"], eager_out["batch2_replay_after_adam_step"]
    diffs = {}
    for k in o1:
        both = torch.isfinite(o1[k]) & torch.isfinite(o2[k])
        diffs[k] = float((o1[k] - o2[k])[both].abs().max()) if both.any() else 0.0
    res["eager_output_differences_b1_b2"] = {**diffs, "loss_b1": eager_loss["batch1_capture"],
                                             "loss_b2": eager_loss["batch2_replay_after_adam_step"]}
    res["eager_outputs_differ_between_batches"] = bool(all(v > 0 for v in diffs.values()))
    res["graph_cache_entries"] = len(FAST._GRAPHED)
    res["pass"] = bool(all(v["loss_match"] and v["outputs_match"] and not v["gradients_failing"]
                           and v["set_of_gradients_equal"] for v in res["batches"].values())
                       and res["params_equal_after_adam_step"] and res["inputs_differ_between_batches"]
                       and res["eager_outputs_differ_between_batches"] and res["graph_cache_entries"] == 1)
    res["seconds"] = round(time.time() - t0, 1)
    out = paths.RUNS_ROOT / "hydromet" / "round3" / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    rec = out / "fast_equivalence.json"
    rec.write_text(json.dumps(res, indent=1))
    rec_sha = hashlib.sha256(rec.read_bytes()).hexdigest()
    print(json.dumps(res, indent=1))
    if a.register:
        row = log_result(workstream="M6-hydromet", experiment="hydromet_round3/fast_equivalence", model="c1_B graphed step",
                         metric="pass", value=1.0 if res["pass"] else 0.0,
                         split="synthetic fixed batches (no data row); two batches with an Adam step between",
                         artifacts=[str(rec)], notes="re-review of v3, R-A: CUDA-graph replay equals the eager step on "
                                                     "two different batches", extra={
                             "pre_review": True, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
                             "record_sha256": rec_sha, "script_sha256": script_sha,
                             "batches": res["batches"], "params_equal_after_adam_step": res["params_equal_after_adam_step"],
                             "inputs_differ_between_batches": res["inputs_differ_between_batches"],
                             "eager_outputs_differ_between_batches": res["eager_outputs_differ_between_batches"],
                             "eager_output_differences_b1_b2": res["eager_output_differences_b1_b2"]})
        print("registered", row["id"], "record sha256", rec_sha)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
