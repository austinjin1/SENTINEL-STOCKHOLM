#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round 5: score the fitted R5-S configurations on the K2 common cells.
(Development screen. **NOT gate G-T**, which is a single look and is not specified or stamped. No claim.)

    python -B scripts/eval/hydromet_r5/score_arms.py --out <dir>

**What this is and is not.** It pools each configuration's six per-fold `pred_scored.npz` files onto the same K2
common cells the round-3/4 table used, so the numbers sit beside the registered ones. It is a development screen on a
re-used cell; it estimates no generalisation, decides nothing, and is not the preregistered gate. G-T remains
unspecified and unstamped, and nothing here may be cited as its outcome.

**The comparison that isolates the attribute effect is `base40` against `expanded_subset`, not against round-3 G1c.**
`base40` is M6's own refit of the frozen recipe on the stamped 40 statics, and it differs from round-3 G1c's stored
predictions by the fixed refit offset of deviations entry 04 (max |Δ| up to 0.110889 °C on some folds). Scoring
`expanded_subset` against round-3 G1c would confound the attribute effect with that offset. Scoring it against
`base40` — same code, same environment, same run conditions, differing only in the 17 added columns — does not.
Both comparisons are reported, with the internal one named as the governing read.

Reference points, quoted from `results/registry.jsonl` and not recomputed here: G1c 0.10319632896706238
(`9bb8a2f8de41`), X-EW 0.10096147151395624 (`5d40cf138fe5`), R4-A nested 0.10273779855490467 (`7fc4f72e10f4`), the
stamped round-4 bar 0.09894224, and H-C's in-sample oracle ceiling over the nine round-4 arms, 0.09935154642545987 —
which under round-5 criterion 5 an arm must beat strictly, since an arm between the oracle and the bar has shown
nothing the old information could not.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np

ENDPOINTS = (("temp_c_mean", "tw"), ("temp_c_7dadm", "d7"))
MODELS = ["c1_B", "free_head_B", "g1c", "g2c", "g1c_ta", "pc", "pcq", "rtd_fixed", "rtd_published"]
CONFIGS = ("base40", "expanded_subset", "expanded")
REF = {"g1c_round3_registered": 0.10319632896706238, "x_ew_registered": 0.10096147151395624,
       "r4a_nested_registered": 0.10273779855490467, "round4_bar": 0.09894224,
       "hc_oracle_ceiling": 0.09935154642545987}


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _write_atomic(path, obj) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=float))
    os.replace(tmp, path)
    return _sha(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    t0 = time.time()
    from pathlib import Path

    from sentinel.core import paths
    from sentinel.hydromet_sota.gso_mt import data as VD
    from sentinel.hydromet_sota.r3 import k2 as K
    from sentinel.hydromet_sota.r3 import rtd as RT
    from sentinel.hydromet_sota.r3.loro import fold_sets
    from sentinel.hydromet_sota.r5 import pins as P5

    entry_sha, _, entry_row = P5.verify_entry(must_pin=[P5.rel_of(__file__)])
    r3 = paths.RUNS_ROOT / "hydromet" / "round3"
    r5 = paths.RUNS_ROOT / "hydromet" / "round5"
    man = json.loads((r3 / "gates" / "k2_input_manifest.json").read_text())
    want = {(f["model"], f["fold"]): f["sha256"] for f in man["files"]}
    cfg = json.loads((paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json").read_text())
    folds = list(cfg["loro_dev"]["regions"])

    print("[score] loading the pinned round-3 pool", flush=True)
    r = RT.load_r3_v2()
    daily = r.v2.daily
    lab = {v: daily[:, :, VD.DAILY.index(k)].astype("float64")
           for v, k in (("temp_c_mean", "T_mean"), ("temp_c_7dadm", "T_7dadm"))}
    print(f"[score] pool loaded, {time.time()-t0:.0f}s", flush=True)

    # K2 common cells, exactly as the registered table used them
    per, obs_all = {}, {v: [] for v, _ in ENDPOINTS}
    for f in folds:
        scored = fold_sets(r, f)[2]
        want_sites = [r.sites[i] for i in scored]
        preds = {}
        for m in MODELS:
            p = r3 / "loro" / m / f / "s0" / "pred_scored.npz"
            if _sha(p) != want[(m, f)]:
                raise SystemExit(f"{m}/{f}: sha256 differs from the K2 input manifest")
            z = np.load(p)
            if list(z["sites"]) != want_sites:
                raise SystemExit(f"{m}/{f}: site order differs")
            preds[m] = {"tw": z["tw"], "d7": z["d7"]}
        obs = {v: lab[v][scored] for v, _ in ENDPOINTS}
        mask = K.common_masks(obs, preds)
        per[f] = {"scored": scored, "mask": mask, "obs": obs, "sites": want_sites}
        for v, _ in ENDPOINTS:
            obs_all[v].append(obs[v][mask[v]])
    var = {v: float(np.var(np.concatenate(obs_all[v]))) for v, _ in ENDPOINTS}
    n_cells = {v: int(sum(int(per[f]["mask"][v].sum()) for f in folds)) for v, _ in ENDPOINTS}
    print(f"[score] cells {n_cells}, var {var}", flush=True)

    out = {"what": "M6 round-5 development screen: R5-S configurations on the K2 common cells "
                   "(NOT gate G-T; no claim; development cells re-used, no generalisation estimated)",
           "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
           "n_cells": n_cells, "obs_var": var, "reference_points": REF,
           "governing_comparison": "expanded_subset against base40 (M6's own refit): same code, same environment, "
                                   "differing only in the 17 added static columns. Comparing against round-3 G1c "
                                   "would confound the attribute effect with the fixed refit offset of deviations "
                                   "entry 04.",
           "configs": {}, "missing": {}}

    for cname in CONFIGS:
        acc = {v: [0.0, 0] for v, _ in ENDPOINTS}
        by_fold, missing, shas = {}, [], {}
        for f in folds:
            pp = r5 / "loro" / cname / f / "s0" / "pred_scored.npz"
            if not pp.is_file():
                missing.append(f)
                continue
            shas[f] = _sha(pp)
            z = np.load(pp)
            if list(z["sites"]) != per[f]["sites"]:
                raise SystemExit(f"{cname}/{f}: site order differs from the fold's scored sites")
            fold_acc = {}
            for v, key in ENDPOINTS:
                mk = per[f]["mask"][v]
                p_ = np.asarray(z[key], "float64")
                use = mk & np.isfinite(p_)
                e = p_[use] - per[f]["obs"][v][use]
                acc[v][0] += float((e ** 2).sum())
                acc[v][1] += int(use.sum())
                fold_acc[v] = float((e ** 2).mean()) / var[v] if use.any() else None
            by_fold[f] = fold_acc
        if missing:
            out["missing"][cname] = missing
            print(f"[score] {cname}: MISSING folds {missing}; not scored", flush=True)
            continue
        d = {}
        for v, _ in ENDPOINTS:
            s, n = acc[v]
            d[v] = {"mse_over_var": (s / n) / var[v], "n": n}
        d["J_T"] = float(np.mean([d[v]["mse_over_var"] for v, _ in ENDPOINTS]))
        d["by_fold"] = by_fold
        d["pred_sha256"] = shas
        out["configs"][cname] = d
        print(f"[score] {cname:>16}: J_T {d['J_T']:.9f}  tw {d['temp_c_mean']['mse_over_var']:.6f}  "
              f"d7 {d['temp_c_7dadm']['mse_over_var']:.6f}", flush=True)

    if "base40" in out["configs"]:
        b = out["configs"]["base40"]["J_T"]
        for cname in CONFIGS:
            if cname == "base40" or cname not in out["configs"]:
                continue
            j = out["configs"][cname]["J_T"]
            out["configs"][cname]["vs_base40_pct"] = 100.0 * (1 - j / b)
            out["configs"][cname]["clears_round4_bar"] = bool(j <= REF["round4_bar"])
            out["configs"][cname]["beats_hc_oracle_strictly"] = bool(j < REF["hc_oracle_ceiling"])
            # per-fold wins against base40, the gate's criterion 3 shape
            wins = sum(1 for f in folds
                       if np.mean([out["configs"][cname]["by_fold"][f][v] for v, _ in ENDPOINTS])
                       < np.mean([out["configs"]["base40"]["by_fold"][f][v] for v, _ in ENDPOINTS]))
            out["configs"][cname]["folds_better_than_base40"] = f"{wins}/6"
            print(f"[score] {cname} vs base40: {out['configs'][cname]['vs_base40_pct']:+.3f} %  "
                  f"folds better {wins}/6  clears round-4 bar {out['configs'][cname]['clears_round4_bar']}  "
                  f"beats H-C oracle {out['configs'][cname]['beats_hc_oracle_strictly']}", flush=True)

    out["runtime_s"] = time.time() - t0
    sha = _write_atomic(Path(a.out) / "r5_arm_scores.json", out)
    print(f"\n[score] record {Path(a.out)/'r5_arm_scores.json'}\n[score] sha256 {sha}", flush=True)
    print("[score] REMINDER: development screen, not gate G-T. No claim. No test read.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
