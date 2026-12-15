#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round 4: screening gate G-S (round-4 amendment §5), computed once after S4. Development cell (re-used); a
screening gate, never evidence of a generalising gain.

    python -B scripts/eval/hydromet_r4_gate_s.py --stamp-row <lead stamp> --m <margin from the amendment> [--register]

Cells: every K2 model's seed-0 LORO-dev predictions (the 54 K2 manifest files, sha-checked) AND the round-4 S4 arms
(``$RUNS/hydromet/round4/loro/{a1,a2,x_knn}/<fold>/s0/pred_scored.npz``); a cell counts where the approved
observation and EVERY one of these is finite, with the 60-day rule after the intersection (K2's rule). On those cells:
* X-EW, per endpoint: (G1c + Pc-Q) / 2 (re-check F-4: computed here, not quoted);
* X-STACK, per endpoint: convex stack of {G1c, G2c, G1c-Ta, Pc, Pc-Q}, weights cross-fitted over the folds
  (``r4.stack.convex_weights``);
* R4-A nested selection (review A-1): for fold k, the configuration among the ones present (a1, a2[, a3]) with the
  lowest pooled J_T on the other five folds; J_T^nest pools the chosen fold-k predictions;
* G-S: (i) J_T^nest <= (1 - m) * min(J_T(X-STACK), J_T(X-EW)); (ii) per endpoint below G1c and below X-EW;
  (iii) better than G1c on >= 4 of 6 folds (reported; weak); (iv) J_T^nest < J_T(X-KNN).
``--m`` must equal the margin written in the stamped amendment; the script also recomputes it from the S2 rows and
refuses on a mismatch.

Stamp ruling M-2 (row ec89ffbcf235): the bar computed HERE, on the G-S cells, governs; the record reports whether the
G-S cells equal the K2 cells (per fold and endpoint), the cell counts of both, and the amendment's fixed K2-cell bar
0.09894224 beside the governing one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys

import numpy as np

K2_MODELS = ["c1_B", "free_head_B", "g1c", "g2c", "g1c_ta", "pc", "pcq", "rtd_fixed", "rtd_published"]
STACK = ["g1c", "g2c", "g1c_ta", "pc", "pcq"]
CONFIGS = ["a1", "a2", "a3"]
ENDPOINTS = (("temp_c_mean", "tw"), ("temp_c_7dadm", "d7"))
K2_CELL_BAR = 0.09894224          # amendment header (K2 cells); reported beside the governing bar (M-2)
DISCLOSURES = [                   # written into the G-S record beside the result (lead, 2026-12-14)
    "7-DADMax refit noise of the frozen G1c recipe: the round-4 code path re-fitting G1c's selected members on fold "
    "R3 reproduced temp_c_mean bit-for-bit but temp_c_7dadm only to max |d| 0.0949 degC, RMS 0.0046 degC (0.98 % of "
    "cells; row 297f3ed84691, superseding the defective row 595e8b45e3f7). The R4-A arms are fitted by that code path "
    "and compared here with round-3 G1c's stored K2 predictions, as stamped; no rule is changed.",
]


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def margin_from_s2() -> tuple[float, dict]:
    from sentinel.core.registry import read_registry

    rows = read_registry()
    sup = {r.get("supersedes") for r in rows if r.get("supersedes")}
    nest = [r for r in rows if r.get("experiment") == "M6R4/s2" and r.get("model") == "g1c_nested_sel"
            and r["id"] not in sup]
    k2 = [r for r in rows if r.get("experiment") == "M6R3/k2" and r.get("model") == "g1c"
          and r.get("metric") == "J_T_pooled_common" and r["id"] not in sup]
    if len(nest) != 1 or len(k2) != 1:
        raise SystemExit(f"need exactly one S2 nested-G1c row and one K2 G1c row; found {len(nest)}, {len(k2)}")
    delta = nest[0]["value"] - k2[0]["value"]
    return max(0.02, delta / k2[0]["value"]), {"s2_row": nest[0]["id"], "k2_row": k2[0]["id"], "delta": delta}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stamp-row", required=True)
    ap.add_argument("--m", type=float, required=True)
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.hydromet_sota.r4 import pins as P4

    entry_sha, _, entry_row = P4.verify_entry(must_pin=[P4.rel_of(__file__)])
    import importlib.util

    spec = importlib.util.spec_from_file_location("r4_pigbm_script", paths.REPO_ROOT / "scripts/train/hydromet_r4_pigbm.py")
    S4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S4)
    stamp = S4.stamped(a.stamp_row, entry_sha)
    m, mrec = margin_from_s2()
    if abs(m - a.m) > 1e-12:
        raise SystemExit(f"--m {a.m} differs from the margin the S2 rows give ({m}): refusing")
    r3 = paths.RUNS_ROOT / "hydromet" / "round3"
    r4 = paths.RUNS_ROOT / "hydromet" / "round4"
    man = json.loads((r3 / "gates" / "k2_input_manifest.json").read_text())
    want_sha = {(f["model"], f["fold"]): f["sha256"] for f in man["files"]}
    cfg = json.loads((paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json").read_text())
    folds = list(cfg["loro_dev"]["regions"])
    from sentinel.hydromet_sota.gso_mt import data as VD
    from sentinel.hydromet_sota.r3 import k2 as K
    from sentinel.hydromet_sota.r3 import rtd as RT
    from sentinel.hydromet_sota.r3.loro import fold_sets
    from sentinel.hydromet_sota.r4.stack import convex_weights

    configs = [c for c in CONFIGS if all((r4 / "loro" / c / f / "s0" / "pred_scored.npz").exists() for f in folds)]
    if not {"a1", "a2"} <= set(configs) or not all((r4 / "loro" / "x_knn" / f / "s0" / "pred_scored.npz").exists()
                                                   for f in folds):
        raise SystemExit("G-S needs a1, a2 and x_knn on all six folds at seed 0")
    r = RT.load_r3_v2()
    lab = {"temp_c_mean": r.v2.daily[:, :, VD.DAILY.index("T_mean")],
           "temp_c_7dadm": r.v2.daily[:, :, VD.DAILY.index("T_7dadm")]}
    hashes, D = {}, {}
    for f in folds:
        scored = fold_sets(r, f)[2]
        want = [r.sites[i] for i in scored]
        preds = {}
        for mdl in K2_MODELS:
            p = r3 / "loro" / mdl / f / "s0" / "pred_scored.npz"
            if _sha(p) != want_sha[(mdl, f)]:
                raise SystemExit(f"{mdl}/{f}: sha256 differs from the K2 input manifest")
            preds[mdl] = p
        for mdl in configs + ["x_knn"]:
            preds[mdl] = r4 / "loro" / mdl / f / "s0" / "pred_scored.npz"
            hashes[f"{mdl}/{f}"] = _sha(preds[mdl])
        loaded = {}
        for mdl, p in preds.items():
            z = np.load(p)
            if list(z["sites"]) != want:
                raise SystemExit(f"{mdl}/{f}: site order")
            loaded[mdl] = {"tw": z["tw"], "d7": z["d7"]}
        for key in ("tw", "d7"):          # X-EW, computed here (F-4)
            loaded.setdefault("x_ew", {})[key] = 0.5 * (loaded["g1c"][key].astype("float64")
                                                        + loaded["pcq"][key].astype("float64"))
        obs = {v: lab[v][scored] for v in lab}
        k2_mask = K.common_masks(obs, {mm: loaded[mm] for mm in K2_MODELS})
        D[f] = {"obs": obs, "preds": loaded, "mask": K.common_masks(obs, loaded), "k2_mask": k2_mask}
    var = {v: float(np.var(np.concatenate([D[f]["obs"][v][D[f]["mask"][v]].astype("float64") for f in folds])))
           for v, _ in ENDPOINTS}

    def sse(f, v, key, pred):
        mk = D[f]["mask"][v]
        e = np.asarray(pred, "float64")[mk] - D[f]["obs"][v][mk].astype("float64")
        return float(e @ e), int(mk.sum())

    def jt_of(get):                    # get(f, key) -> prediction array of fold f
        by_ep, by_fold = {}, {f: [] for f in folds}
        for v, key in ENDPOINTS:
            s = n = 0
            for f in folds:
                a_, b_ = sse(f, v, key, get(f, key))
                s, n = s + a_, n + b_
                mk = D[f]["mask"][v]
                by_fold[f].append(a_ / b_ / float(np.var(D[f]["obs"][v][mk])))
            by_ep[v] = s / n / var[v]
        return float(np.mean(list(by_ep.values()))), by_ep, {f: float(np.mean(x)) for f, x in by_fold.items()}

    res = {}
    for mdl in ["g1c", "g2c", "g1c_ta", "pc", "pcq", "x_ew", "x_knn"] + configs:
        res[mdl] = jt_of(lambda f, key, mdl=mdl: D[f]["preds"][mdl][key])
    # X-STACK, cross-fitted
    stack_pred = {f: {} for f in folds}
    weights = {f: {} for f in folds}
    for v, key in ENDPOINTS:
        gram = {}
        for f in folds:
            mk = D[f]["mask"][v]
            X = np.stack([D[f]["preds"][s_][key][mk].astype("float64") for s_ in STACK], 1)
            y = D[f]["obs"][v][mk].astype("float64")
            gram[f] = (X.T @ X, X.T @ y, len(y))
        for f in folds:
            w = convex_weights(sum(gram[o][0] for o in folds if o != f), sum(gram[o][1] for o in folds if o != f),
                               sum(gram[o][2] for o in folds if o != f))
            weights[f][v] = dict(zip(STACK, [float(x) for x in w]))
            stack_pred[f][key] = sum(w[i] * D[f]["preds"][s_][key].astype("float64") for i, s_ in enumerate(STACK))
    res["x_stack"] = jt_of(lambda f, key: stack_pred[f][key])
    # nested selection among configurations
    choice = {}
    for f in folds:
        def other(c):
            tot = []
            for v, key in ENDPOINTS:
                s = n = 0
                for o in folds:
                    if o != f:
                        a_, b_ = sse(o, v, key, D[o]["preds"][c][key])
                        s, n = s + a_, n + b_
                tot.append(s / n / var[v])
            return float(np.mean(tot))
        choice[f] = min(configs, key=lambda c: (other(c), configs.index(c)))
    res["r4a_nested"] = jt_of(lambda f, key: D[f]["preds"][choice[f]][key])
    jn, epn, foldn = res["r4a_nested"]
    bar = (1 - m) * min(res["x_stack"][0], res["x_ew"][0])
    crit = {
        "i": jn <= bar,
        "ii": all(epn[v] < res["g1c"][1][v] and epn[v] < res["x_ew"][1][v] for v, _ in ENDPOINTS),
        "iii_reported": sum(foldn[f] < res["g1c"][2][f] for f in folds) >= 4,
        "iv": jn < res["x_knn"][0],
    }
    promoted = crit["i"] and crit["ii"] and crit["iii_reported"]
    cells = {"equal_to_k2_cells": all(np.array_equal(D[f]["mask"][v], D[f]["k2_mask"][v]) for f in folds
                                      for v, _ in ENDPOINTS),
             "n_gs_cells": {v: int(sum(D[f]["mask"][v].sum() for f in folds)) for v, _ in ENDPOINTS},
             "n_k2_cells": {v: int(sum(D[f]["k2_mask"][v].sum() for f in folds)) for v, _ in ENDPOINTS},
             "governing_bar_gs_cells": bar, "amendment_bar_k2_cells": K2_CELL_BAR}
    out = {"m": m, "m_source": mrec, "bar": bar, "J_T": {k: v[0] for k, v in res.items()},
           "by_endpoint": {k: v[1] for k, v in res.items()}, "by_fold": {k: v[2] for k, v in res.items()},
           "nested_choice": choice, "x_stack_weights": weights, "criteria": crit, "promoted": bool(promoted),
           "cells_m2": cells,
           "physics_wording_allowed": bool(promoted and crit["iv"]),
           "note": "screening gate on a re-used development cell; the U-1 veto requires (iv) as a hard condition",
           "disclosures": DISCLOSURES,
           "r4_pred_sha256": hashes, "stamp_row": stamp["id"]}
    print(json.dumps({k: out[k] for k in ("m", "bar", "J_T", "nested_choice", "criteria", "promoted", "cells_m2")},
                     indent=1))
    if not a.register:
        return 0
    from sentinel.core.registry import log_result

    rec = r4 / "gates" / "gate_s.json"
    rec.parent.mkdir(parents=True, exist_ok=True)
    if rec.exists():
        raise SystemExit(f"{rec} exists: G-S is computed once")
    out.update({"pre_review": True, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row})
    rec.write_text(json.dumps(out, indent=1))
    ex = {"pre_review": True, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
          "record_sha256": _sha(rec), "stamp_row": stamp["id"]}
    split = "LORO-dev scored rows, six folds pooled, common cells of K2 models + round-4 arms (screening, re-used cell)"
    for k, v in res.items():
        log_result(workstream="M6-hydromet", experiment="M6R4/gate_s", model=k, metric="J_T_pooled_common",
                   value=float(v[0]), split=split, artifacts=[str(rec)], extra={**ex, "by_endpoint": v[1]})
    log_result(workstream="M6-hydromet", experiment="M6R4/gate_s", model="r4a_nested", metric="gs_pass",
               value=1.0 if promoted else 0.0, split=split, artifacts=[str(rec)],
               notes=f"G-S {'PROMOTED' if promoted else 'STOP'}; criteria {crit}", extra={**ex, "criteria": crit})
    return 0


if __name__ == "__main__":
    sys.exit(main())
