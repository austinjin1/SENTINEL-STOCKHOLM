#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Fit the Atlas parity comparator families on dev_v6a (orbit_round3_amendment.md §3 item 2; sentinel/models/orbit_v3/
comparators.py). One feature set (GBM) or one input (MDN_B) per process.

A real run checks the same gates as ``orbitv3_atlas.py``: the round-3 stamp, the P3-1 code pin and the built dev_v6a.
Each member is fitted on the Atlas fit rows. Each GBM seed is stopped early on the Atlas inner rows (dev_v5 inner).
Predictions (log10) are written for every row outside the fit cell to
``sentinel_runs/orbit/v3/comparators/<member>/preds.npz``. No validation number is written: the selection is scored
by a separate script.

    python -B scripts/train/orbitv3_comparators.py --family gbm --set pooled
    python -B scripts/train/orbitv3_comparators.py --family mdn --set acolite_pooled
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "4"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402
from sentinel.models.orbit import data as D  # noqa: E402
from sentinel.models.orbit import pipeline as PL  # noqa: E402
from sentinel.models.orbit_v2 import comparators as CMP  # noqa: E402
from sentinel.models.orbit_v2 import devm as DM  # noqa: E402
from sentinel.models.orbit_v3 import atlas_data as AD  # noqa: E402
from sentinel.models.orbit_v3 import codepin as CP  # noqa: E402
from sentinel.models.orbit_v3 import comparators as PC  # noqa: E402
from sentinel.models.orbit_v3 import srf as SRF  # noqa: E402
from sentinel.models.orbit_v3 import stamp as ST3  # noqa: E402

PLAN_REF = "docs/preregistration/orbit_round3_amendment.md §3 item 2 (A4, A5); lead rulings O3, P3-1"


def load_table():
    base, _, _ = D.load_dev(DM.BASE_VERSION)
    dev, pix, _feats, _ctx, _info = DM.load(None, base=base)
    v6 = AD.load_v6a()
    tab = AD.assemble(dev, pix, v6, SRF.centroids())
    return dev, pix, v6, tab


def save(out_dir: Path, tab, rows: np.ndarray, preds: dict, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "preds.npz", kind=tab.df.kind.to_numpy()[rows].astype(str),
                        key=tab.df.key.to_numpy()[rows].astype(str),
                        **{f"pred_{t}": np.asarray(p, float)[rows] for t, p in preds.items()})
    PL.write_json(out_dir / "member.json", meta)
    (out_dir / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True, choices=["gbm", "mdn"])
    ap.add_argument("--set", required=True)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--reverse", action="store_true",
                    help="MDN: take the member configurations last to first, so that a second process on the same set "
                         "(another card) works from the other end; finished members (DONE) are skipped either way")
    a = ap.parse_args(argv)
    ok_sets = PC.GBM_FEATURE_SETS + PC.GBM_DESCRIPTIVE if a.family == "gbm" else PC.MDN_INPUTS
    if a.set not in ok_sets:
        raise SystemExit(f"--set: one of {ok_sets}")
    ST3.require_round3_stamp(f"orbitv3_comparators {a.family}/{a.set}")
    CP.require_code_pin(CP.COMPARATOR_ENTRY, what=f"comparators {a.family}/{a.set}")
    root = paths.run_dir("orbit", "v3/comparators")
    with TrainingRun(PL.WORKSTREAM, f"orbit_round3_comparators/{a.family}_{a.set}", config=vars(a),
                     data=["orbit_dev_v5m", "orbit_dev_v6a"], plan_ref=PLAN_REF, iteration="round3") as run:
        dev, pix, v6, tab = load_table()
        k4 = set(v6["info"].get("k4_dropped_targets", []))
        targets = [t for t in tab.targets if t not in k4]
        cl = AD.cells(tab, s2_only=(a.set == "pooled_s2only"))
        fit, inner = cl["fit"], cl["inner"]
        out_rows = np.flatnonzero(~AD.cells(tab)["fit"])
        y = {t: tab.y_log[:, tab.targets.index(t)] for t in targets}
        hist = PC.history_frame(tab)
        if a.family == "gbm":
            X = PC.gbm_frame(a.set, PC.view_a_frame(tab), PC.view_s_frame(tab, dev, pix),
                             PC.view_s_frame(tab, dev, pix, rw3_only=True), hist).to_numpy(float)
            for j, params in enumerate(CMP.GBM_GRID):
                name = PC.gbm_name(a.set, j)
                if (root / name / "DONE").exists():
                    continue
                preds, rounds = {}, {}
                for t in targets:
                    f = CMP.fit_gbm_bag(X[fit], np.where(fit, y[t], np.nan)[fit], X[inner], y[t][inner], params)
                    preds[t] = f(X)
                    rounds[t] = f.n_rounds
                save(root / name, tab, out_rows, preds, {"family": "gbm", "set": a.set, "grid": j, "params": params,
                                                          "seeds": list(CMP.GBM_MEMBER_SEEDS), "n_rounds": rounds,
                                                          "n_fit": int(fit.sum()), "selectable":
                                                          a.set not in PC.GBM_DESCRIPTIVE})
                run.note(f"{name} done")
        else:
            import torch

            if a.device == "cuda":
                from sentinel.core import gpu as G

                G.acquire_gpu(f"orbit_v3_cmp_{a.set}", prefer=3)
            dev_t = "cuda" if a.device == "cuda" and torch.cuda.is_available() else "cpu"
            Xraw, rows_ok = PC.mdn_matrix(a.set, tab, hist)
            fit_m = fit & rows_ok
            X, fill = PC.fill_inputs(Xraw, fit_m)
            configs = [(n, xl, h) for n in CMP.MDN_ITERS for xl in CMP.MDN_XLOG for h in CMP.MDN_HEADS]
            for n_iter, x_log, head in (configs[::-1] if a.reverse else configs):
                names = {ro: PC.mdn_name(a.set, n_iter, x_log, head, ro) for ro in CMP.MDN_READOUTS}
                if all((root / nm / "DONE").exists() for nm in names.values()):
                    continue
                preds = {ro: {} for ro in CMP.MDN_READOUTS}
                groups = [[t] for t in targets] if head == "single" else [list(targets)]
                for g in groups:
                    Y = np.stack([np.where(fit_m, y[t], np.nan) for t in g], 1)
                    st = np.isfinite(Y).astype(np.int64)
                    m = CMP.JointMDN(len(g), n_iter=n_iter, x_log=x_log, device=dev_t).fit(X[fit_m], Y[fit_m],
                                                                                         st[fit_m])
                    for ro in CMP.MDN_READOUTS:
                        p = np.full((len(X), len(g)), np.nan)
                        p[rows_ok] = m.predict(X[rows_ok], readout=ro)
                        for i, t in enumerate(g):
                            preds[ro][t] = p[:, i]
                for ro, nm in names.items():
                    save(root / nm, tab, out_rows, preds[ro], {"family": "mdn_b", "set": a.set, "n_iter": n_iter,
                                                               "x_log": x_log, "head": head, "readout": ro,
                                                               "fill": fill, "n_fit": int(fit_m.sum())})
                run.note(f"{names} done")
        run.metric("n_fit", int(fit.sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
