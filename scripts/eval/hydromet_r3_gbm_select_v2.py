#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Per-target selection of G1c, G2c or G1c-Ta on pooled LORO-dev at seed 0, version 2 (round-3 amendment §6:
"its round-2 grid re-selected per target on pooled LORO-dev"; ``sentinel.hydromet_sota.r3.gbm_c.select``).

    python -B scripts/eval/hydromet_r3_gbm_select_v2.py --variant g1c [--register]

Needs every candidate of the variant on all six folds (``loro/<variant>/<fold>/s0/cand/*.npz``). Writes the selection
(``loro/<variant>/selection.json``) and, per fold, the selected predictions in the K2 scorer's format
(``loro/<variant>/<fold>/s0/pred_scored.npz``: tw, d7 from the temperature targets' selected candidates; do_mean,
do_min from the DO targets'). With ``--register``: one row per target (the selected candidate's pooled score), with
``extra.pre_review = true``.

**Version 2** (a reviewer's note on K2's input manifest, lead 2026-12-08). The pinned version 1 wrote
``pred_scored.npz``, a K2 input, even without ``--register``. A dry run would therefore rewrite a K2 input, and the
zip timestamps change its sha256. This version:
- writes ``selection.json`` and the ``pred_scored.npz`` files only with ``--register``;
- refuses before any work if one of them already exists, so it never overwrites;
- without ``--register``, prints the selection and writes nothing.
The selection itself is version 1's, unchanged.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", required=True, choices=["g1c", "g2c", "g1c_ta"])
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--entry", default=None)
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.core.registry import log_result
    from sentinel.hydromet_sota.r3 import pins as PINS

    entry_sha, _, entry_row = PINS.verify_entry(a.entry, must_pin=[PINS.rel_of(__file__)])
    cfg = json.loads((paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json").read_text())
    folds = list(cfg["loro_dev"]["regions"])
    from sentinel.hydromet_sota.gso_mt import data as VD
    from sentinel.hydromet_sota.r3 import gbm_c as GC
    from sentinel.hydromet_sota.r3 import rtd as RT
    from sentinel.hydromet_sota.r3.loro import fold_sets

    vroot = paths.RUNS_ROOT / "hydromet" / "round3" / "loro" / a.variant
    existing = [str(p) for p in [vroot / "selection.json"] + [vroot / f / "s0" / "pred_scored.npz" for f in folds]
                if p.exists()]
    if existing:
        raise SystemExit(f"{a.variant}: refusing to overwrite K2 inputs or a selection: {existing[:3]}")
    names = [GC.cand_name(c) for c in GC.CANDIDATES]
    missing = [f"{f}/{n}" for f in folds for n in names if not (vroot / f / "s0" / "cand" / f"{n}.npz").exists()]
    if missing:
        raise SystemExit(f"{a.variant}: {len(missing)} candidate predictions missing, e.g. {missing[:6]}")
    r = RT.load_r3_v2()
    lab = {t: r.v2.daily[:, :, VD.DAILY.index(k)] for t, (k, _) in GC.TARGETS.items()}
    data = {}
    for f in folds:
        scored = fold_sets(r, f)[2]
        want = [r.sites[i] for i in scored]
        cands = {}
        for n in names:
            z = np.load(vroot / f / "s0" / "cand" / f"{n}.npz")
            if list(z["sites"]) != want:
                raise SystemExit(f"{f}/{n}: site order differs from the fold's scored sites")
            cands[n] = {k: z[k] for k in ("tw", "d7", "do_mean", "do_min")}
        data[f] = {"obs": {t: lab[t][scored] for t in lab}, "cands": cands, "sites": want}
    threads = sorted({json.loads((vroot / f / "s0" / "cand" / f"{n}.json").read_text()).get("lgbm_threads")
                      for f in folds for n in names})
    if len(threads) != 1 or threads[0] is None:
        raise SystemExit(f"{a.variant}: candidates were fitted with LightGBM thread counts {threads}: one is required")
    sel = GC.select({f: {"obs": d["obs"], "cands": d["cands"]} for f, d in data.items()})
    res = {"variant": a.variant, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
           "pre_review": True, "configs_tried": len(names), "candidates": names, "lgbm_threads": threads[0], "rule": "per target, lowest pooled six-fold LORO-dev MSE/Var on the cells every "
           "candidate predicts (60-day rule after the intersection); ties to the earlier candidate", "selection": sel}
    print(json.dumps({t: {"selected": v["selected"], "score": v["scores"].get(v["selected"])} for t, v in sel.items()},
                     indent=1))
    if not a.register:
        print("dry run: nothing written")
        return 0
    (vroot / "selection.json").write_text(json.dumps(res, indent=1))
    for f, d in data.items():
        out = {}
        for t, (_, key) in GC.TARGETS.items():
            s = sel[t]["selected"]
            out[key] = d["cands"][s][key] if s is not None else np.full_like(d["cands"][names[0]][key], np.nan)
        np.savez_compressed(vroot / f / "s0" / "pred_scored.npz", sites=np.array(d["sites"]),
                            dates=np.asarray(r.v2.data.dates.values.astype("datetime64[D]")), **out)
    if a.register:
        for t, v in sel.items():
            if v["selected"] is None:
                continue
            log_result(workstream="M6-hydromet", experiment="M6R3/loro_dev_v1", model=f"{a.variant}.select.{t}",
                       metric="pooled_mse_over_var_selected", value=float(v["scores"][v["selected"]]),
                       split="LORO-dev scored rows, six folds pooled, common cells of the variant's candidates "
                             "(selection; development cell)", n=int(v["n_cells"]), artifacts=[str(vroot)],
                       notes=f"selected {v['selected']} (amendment §6: round-2 grid re-selected per target)",
                       extra={"pre_review": True, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
                              "scores": v["scores"], "configs_tried": len(names), "candidates": names,
                              "lgbm_threads": threads[0]})
    return 0


if __name__ == "__main__":
    sys.exit(main())
