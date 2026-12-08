#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Gate K2 of M6 round 3: pooled six-fold LORO-dev J_T on the cells every compared model predicts, and the stop
rule's decision (``gates/stop_rule_K2.json``; ``sentinel.hydromet_sota.r3.k2``; review of code-pin v2, F4).

    python -B scripts/eval/hydromet_r3_k2.py            # computes and writes the table; registers nothing
    python -B scripts/eval/hydromet_r3_k2.py --register # also writes the registry rows (pre_review = true)

Refuses unless every model below has its seed-0 ``pred_scored.npz`` for all six folds. Labels (pool order, train block)
and their provisional flags come from the pinned pool; 0 provisional cells among the scored cells is asserted. Every
prediction file's site order is checked against the fold's scored sites. A development cell (P3-1): the outcome is
final only after the review passes and the lead stamps the entry.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

C1 = "c1_B"
FREE_HEAD = "free_head_B"
COMPARATORS = ["g1c", "g2c", "g1c_ta", "pc", "pcq"]
RTD_FORMS = ["rtd_fixed", "rtd_published"]
MODELS = [C1, FREE_HEAD] + COMPARATORS + RTD_FORMS


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--entry", default=None)
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.core.registry import log_result
    from sentinel.hydromet_sota.r3 import pins as PINS

    entry_sha, _, entry_row = PINS.verify_entry(
        a.entry, must_pin=[PINS.rel_of(__file__), "$RUNS/hydromet/round3/gates/stop_rule_K2.json"])
    cfg = json.loads((paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json").read_text())
    folds = list(cfg["loro_dev"]["regions"])
    loro = paths.RUNS_ROOT / "hydromet" / "round3" / "loro"
    missing = [f"{m}/{f}" for m in MODELS for f in folds if not (loro / m / f / "s0" / "pred_scored.npz").exists()]
    if missing:
        raise SystemExit(f"K2 needs every model on every fold at seed 0; missing {len(missing)}: {missing[:8]}")
    from sentinel.hydromet_sota.gso_mt import data as VD
    from sentinel.hydromet_sota.r3 import k2 as K
    from sentinel.hydromet_sota.r3 import rtd as RT
    from sentinel.hydromet_sota.r3.loro import fold_sets

    r = RT.load_r3_v2()
    daily, prov, data = r.v2.daily, r.v2.data.prov, r.v2.data
    lab = {"temp_c_mean": daily[:, :, VD.DAILY.index("T_mean")], "temp_c_7dadm": daily[:, :, VD.DAILY.index("T_7dadm")]}
    pv = {"temp_c_mean": prov[:, :, data.vi("temp_c_mean")], "temp_c_7dadm": prov[:, :, data.vi("temp_c_7dadm")]}
    inputs, n_prov = {}, 0
    frame = np.asarray(r.v2.data.dates.values.astype("datetime64[D]"))
    for f in folds:
        scored = fold_sets(r, f)[2]
        want = [r.sites[i] for i in scored]
        obs = {v: lab[v][scored] for v in lab}
        n_prov += int(sum((pv[v][scored] & np.isfinite(obs[v])).sum() for v in lab))
        preds = {}
        for m in MODELS:
            z = np.load(loro / m / f / "s0" / "pred_scored.npz")
            if list(z["sites"]) != want:
                raise SystemExit(f"{m}/{f}: prediction site order differs from the fold's scored sites")
            if "dates" not in z or not np.array_equal(np.asarray(z["dates"]).astype("datetime64[D]"), frame):
                raise SystemExit(f"{m}/{f}: the prediction's dates axis differs from the pool frame (re-review L3)")
            preds[m] = {"tw": z["tw"], "d7": z["d7"]}
        inputs[f] = {"obs": obs, "preds": preds}
    if n_prov:
        raise SystemExit(f"{n_prov} provisional cells among the scored observations: the K2 cells must be approved")
    out = K.pooled_jt(inputs)
    dec = K.decide(out["J_T"], C1, COMPARATORS, RTD_FORMS, FREE_HEAD)
    res = {"code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row, "pre_review": True,
           "provisional_cells": n_prov, **out, "decision": dec}
    odir = paths.RUNS_ROOT / "hydromet" / "round3" / "k2"
    odir.mkdir(parents=True, exist_ok=True)
    (odir / "k2_result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"J_T": out["J_T"], "decision": dec}, indent=1))
    if not a.register:
        return 0
    ex = {"pre_review": True, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row}
    gbm_threads = {m: json.loads((loro / m / "selection.json").read_text()).get("lgbm_threads")
                   for m in ("g1c", "g2c", "g1c_ta")}                      # lead ruling D3-1
    split = "LORO-dev scored rows, six folds pooled, common cells of every compared model (development cell)"
    for m in out["models"]:
        log_result(workstream="M6-hydromet", experiment="M6R3/k2", model=m, metric="J_T_pooled_common",
                   value=float(out["J_T"][m]), split=split, n=int(sum(out["n_cells"].values())),
                   artifacts=[str(odir)], notes="K2 table (stop_rule_K2.json)",
                   extra={**ex, "by_endpoint": out["by_endpoint"][m], "n_cells": out["n_cells"],
                          **({"lgbm_threads": gbm_threads[m]} if m in gbm_threads else {})})
        for f in folds:
            if out["by_fold"][f].get(m) is not None:
                log_result(workstream="M6-hydromet", experiment="M6R3/k2", model=f"{m}.{f}", metric="J_T_fold_common",
                           value=float(out["by_fold"][f][m]), split=split.replace("six folds pooled", f"fold {f}"),
                           artifacts=[str(odir)], notes="per-fold K2 cells (diffs logged per fold)",
                           extra={**ex, **({"lgbm_threads": gbm_threads[m]} if m in gbm_threads else {})})
    log_result(workstream="M6-hydromet", experiment="M6R3/k2", model=C1, metric="k2_pass",
               value=1.0 if dec["pass"] else 0.0, split=split, artifacts=[str(odir)],
               notes=f"K2 {dec['outcome']}; beaten by {dec['beaten_by']}", extra={**ex, "decision": dec})
    return 0


if __name__ == "__main__":
    sys.exit(main())
