#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round 4, screening step S2 (plan §5): the X-STACK control and G1c's selection optimism, from EXISTING round-3
seed-0 LORO-dev predictions only (no model fit; development evidence).

    python -B scripts/eval/hydromet_r4_stack_s2.py --dry
    python -B scripts/eval/hydromet_r4_stack_s2.py --register

* **X-STACK** (plan §4): per endpoint, a non-negative convex stack (weights >= 0, sum 1) of {G1c, G2c, G1c-Ta, Pc,
  Pc-Q}, cross-fitted over the folds: the weights for fold k minimise the pooled squared error on the K2 cells of the
  OTHER five folds and are applied to fold k. Its pooled J_T is the stack-control bar of gate G-S (ii).
* **G1c nested selection:** per target, the G1c candidate (of the 9 in ``loro/g1c/<fold>/s0/cand``) with the lowest
  pooled MSE / Var on the other five folds' cells is used for fold k; J_T of the result on the K2 cells, beside
  the K2 G1c (selected on all six folds), measures the optimism of the in-sample selection.

Cells: the K2 common cells (every K2 model finite, approved observation, the 60-day rule), so every number here is
on the K2 table's cells. The K2 inputs are checked against the manifest sha256; candidate files are hashed into the
record.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys

import numpy as np

K2_MODELS = ["c1_B", "free_head_B", "g1c", "g2c", "g1c_ta", "pc", "pcq", "rtd_fixed", "rtd_published"]
STACK = ["g1c", "g2c", "g1c_ta", "pc", "pcq"]
ENDPOINTS = (("temp_c_mean", "tw"), ("temp_c_7dadm", "d7"))


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry", action="store_true")
    g.add_argument("--register", action="store_true")
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.hydromet_sota.r4 import pins as P4
    from sentinel.hydromet_sota.r4.stack import convex_weights

    entry_sha = entry_row = None
    if a.register:
        entry_sha, _, entry_row = P4.verify_entry(must_pin=[P4.rel_of(__file__)])
    r3 = paths.RUNS_ROOT / "hydromet" / "round3"
    man = json.loads((r3 / "gates" / "k2_input_manifest.json").read_text())
    want_sha = {(f["model"], f["fold"]): f["sha256"] for f in man["files"]}
    cfg = json.loads((paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json").read_text())
    folds = list(cfg["loro_dev"]["regions"])
    from sentinel.hydromet_sota.gso_mt import data as VD
    from sentinel.hydromet_sota.r3 import gbm_c as GC
    from sentinel.hydromet_sota.r3 import k2 as K
    from sentinel.hydromet_sota.r3 import rtd as RT
    from sentinel.hydromet_sota.r3.loro import fold_sets

    r = RT.load_r3_v2()
    lab = {"temp_c_mean": r.v2.daily[:, :, VD.DAILY.index("T_mean")],
           "temp_c_7dadm": r.v2.daily[:, :, VD.DAILY.index("T_7dadm")]}
    loro = r3 / "loro"
    cands = [GC.cand_name(c) for c in GC.CANDIDATES]
    D, cand_sha = {}, {}
    for f in folds:
        scored = fold_sets(r, f)[2]
        want = [r.sites[i] for i in scored]
        preds = {}
        for m in K2_MODELS:
            p = loro / m / f / "s0" / "pred_scored.npz"
            if _sha(p) != want_sha[(m, f)]:
                raise SystemExit(f"{m}/{f}: sha256 differs from the K2 input manifest")
            z = np.load(p)
            if list(z["sites"]) != want:
                raise SystemExit(f"{m}/{f}: site order")
            preds[m] = {"tw": z["tw"], "d7": z["d7"]}
        obs = {v: lab[v][scored] for v in lab}
        cp = {}
        for c in cands:
            p = loro / "g1c" / f / "s0" / "cand" / f"{c}.npz"
            cand_sha[f"{f}/{c}"] = _sha(p)
            z = np.load(p)
            if list(z["sites"]) != want:
                raise SystemExit(f"g1c cand {c}/{f}: site order")
            cp[c] = {"tw": z["tw"], "d7": z["d7"]}
        D[f] = {"obs": obs, "preds": preds, "mask": K.common_masks(obs, preds), "cand": cp}
    ref = K.pooled_jt({f: {"obs": D[f]["obs"], "preds": D[f]["preds"]} for f in folds})
    var = {v: float(np.var(np.concatenate([D[f]["obs"][v][D[f]["mask"][v]].astype("float64") for f in folds])))
           for v, _ in ENDPOINTS}

    # X-STACK, cross-fitted
    gram = {}
    for f in folds:
        for v, key in ENDPOINTS:
            mk = D[f]["mask"][v]
            X = np.stack([D[f]["preds"][m][key][mk].astype("float64") for m in STACK], 1)
            y = D[f]["obs"][v][mk].astype("float64")
            gram[(f, v)] = (X.T @ X, X.T @ y, float(y @ y), len(y))
    stack = {"weights": {}, "sse": {v: 0.0 for v, _ in ENDPOINTS}, "n": {v: 0 for v, _ in ENDPOINTS}, "by_fold": {}}
    for f in folds:
        stack["weights"][f] = {}
        stack["by_fold"][f] = {}
        for v, key in ENDPOINTS:
            G = sum(gram[(o, v)][0] for o in folds if o != f)
            b = sum(gram[(o, v)][1] for o in folds if o != f)
            c = sum(gram[(o, v)][2] for o in folds if o != f)
            nn = sum(gram[(o, v)][3] for o in folds if o != f)
            w = convex_weights(G, b, nn)
            stack["weights"][f][v] = dict(zip(STACK, [float(x) for x in w]))
            mk = D[f]["mask"][v]
            X = np.stack([D[f]["preds"][m][key][mk].astype("float64") for m in STACK], 1)
            e = X @ w - D[f]["obs"][v][mk].astype("float64")
            stack["sse"][v] += float(e @ e)
            stack["n"][v] += len(e)
            stack["by_fold"][f][v] = float(np.mean(e ** 2) / np.var(D[f]["obs"][v][mk]))
    stack["by_endpoint"] = {v: stack["sse"][v] / stack["n"][v] / var[v] for v, _ in ENDPOINTS}
    stack["J_T"] = float(np.mean(list(stack["by_endpoint"].values())))
    stack["by_fold_J_T"] = {f: float(np.mean([stack["by_fold"][f][v] for v, _ in ENDPOINTS])) for f in folds}

    # G1c nested selection
    nest = {"choice": {}, "sse": {v: 0.0 for v, _ in ENDPOINTS}, "n": {v: 0 for v, _ in ENDPOINTS}}
    csse = {(f, v, c): None for f in folds for v, _ in ENDPOINTS for c in cands}
    nonfinite = 0
    for f in folds:
        for v, key in ENDPOINTS:
            mk = D[f]["mask"][v]
            o = D[f]["obs"][v][mk].astype("float64")
            for c in cands:
                p = D[f]["cand"][c][key][mk].astype("float64")
                nonfinite += int((~np.isfinite(p)).sum())
                csse[(f, v, c)] = (float(np.nansum((p - o) ** 2)), int(np.isfinite(p).sum()))
    if nonfinite:
        raise SystemExit(f"{nonfinite} non-finite G1c candidate predictions on the K2 cells")
    for f in folds:
        nest["choice"][f] = {}
        for v, key in ENDPOINTS:
            sc = {c: sum(csse[(o, v, c)][0] for o in folds if o != f) / sum(csse[(o, v, c)][1] for o in folds if o != f)
                  for c in cands}
            best = min(cands, key=lambda c: (sc[c], cands.index(c)))
            nest["choice"][f][v] = best
            nest["sse"][v] += csse[(f, v, best)][0]
            nest["n"][v] += csse[(f, v, best)][1]
    nest["by_endpoint"] = {v: nest["sse"][v] / nest["n"][v] / var[v] for v, _ in ENDPOINTS}
    nest["J_T"] = float(np.mean(list(nest["by_endpoint"].values())))
    # all-six-fold selection on the same cells (as a check against K2's G1c)
    allsel = {}
    for v, _ in ENDPOINTS:
        sc = {c: sum(csse[(o, v, c)][0] for o in folds) / sum(csse[(o, v, c)][1] for o in folds) for c in cands}
        allsel[v] = {"selected": min(cands, key=lambda c: (sc[c], cands.index(c))),
                     "scores_mse_over_var": {c: sc[c] / var[v] for c in cands}}
    out = {"cells": "K2 common cells", "J_T_K2": ref["J_T"], "x_stack": stack, "g1c_nested_selection": nest,
           "g1c_all_fold_selection_on_K2_cells": allsel, "candidate_files_sha256": cand_sha,
           "k2_manifest_sha256": _sha(r3 / "gates" / "k2_input_manifest.json")}
    print(json.dumps({"x_stack_J_T": stack["J_T"], "x_stack_by_endpoint": stack["by_endpoint"],
                      "x_stack_weights": stack["weights"], "x_stack_by_fold_J_T": stack["by_fold_J_T"],
                      "g1c_K2": ref["J_T"]["g1c"], "g1c_nested_J_T": nest["J_T"],
                      "g1c_nested_by_endpoint": nest["by_endpoint"], "g1c_nested_choice": nest["choice"],
                      "all_fold_selected": {v: allsel[v]["selected"] for v in allsel}}, indent=1))
    if not a.register:
        return 0
    from sentinel.core.registry import log_result

    odir = paths.RUNS_ROOT / "hydromet" / "round4" / "s2"
    odir.mkdir(parents=True, exist_ok=True)
    rec = odir / "s2_stack_nested.json"
    if rec.exists():
        raise SystemExit(f"{rec} exists: a record is never rewritten")
    out.update({"pre_review": True, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row})
    rec.write_text(json.dumps(out, indent=1))
    ex = {"pre_review": True, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
          "record_sha256": _sha(rec)}
    split = "LORO-dev scored rows, six folds pooled, K2 common cells (development cell)"
    rows = {}
    for name, obj, note in (("x_stack", stack, "cross-fitted convex stack of G1c, G2c, G1c-Ta, Pc, Pc-Q (plan §4)"),
                            ("g1c_nested_sel", nest, "G1c with its candidate selected on the other five folds")):
        e = log_result(workstream="M6-hydromet", experiment="M6R4/s2", model=name, metric="J_T_pooled_common",
                       value=float(obj["J_T"]), split=split, artifacts=[str(rec)], notes=note,
                       extra={**ex, "by_endpoint": obj["by_endpoint"]})
        rows[name] = e["id"]
    print(json.dumps({"record": str(rec), "sha256": ex["record_sha256"], "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
