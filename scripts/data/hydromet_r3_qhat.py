#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Per-fold clean-stop Q-hat of M6 round 3 (amendment §5.1 ``core_B``; lead K1 ruling R4: C1-B fits after its fold's
clean-stop Q-hat exists). CPU only.

    python -B scripts/data/hydromet_r3_qhat.py --fold R1_northeast [--fold R2_southeast ...]

For each fold, the frozen ``QStack.fit_oof(stop_on="fit_holdout")`` in the common schema
(``sentinel.hydromet_sota.r3.schema_gbm``) writes ``$SENTINEL_RUNS/hydromet/round3/qhat/<fold>/s0/``:
``qhat_log.npy`` (S x T float32, pool order), ``sites.json``, ``qhat_info.json``. Nothing is registered: Q-hat is an
input of C1-B, the free head B and Pc-Q, not a reported number. The data are loaded once for all requested folds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", action="append", required=True)
    ap.add_argument("--entry", default=None, help="code-pin entry (default: the latest registered version)")
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.core.runlog import TrainingRun
    from sentinel.hydromet_sota.r3 import pins as PINS

    entry_sha, _, entry_row = PINS.verify_entry(a.entry, must_pin=[PINS.rel_of(__file__)])
    cfg3 = json.loads((paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json").read_text())
    bad = [f for f in a.fold if f not in cfg3["loro_dev"]["regions"]]
    if bad:
        raise SystemExit(f"unknown folds {bad}")
    root = paths.RUNS_ROOT / "hydromet" / "round3" / "qhat"
    todo = [f for f in a.fold if not (root / f / "s0" / "DONE").exists()]
    if not todo:
        print("[qhat] every requested fold is done")
        return 0
    from sentinel.hydromet_sota.r3 import rtd as RT
    from sentinel.hydromet_sota.r3 import schema_gbm as SG

    with TrainingRun("M6-hydromet", f"M6R3/qhat_clean_stop {','.join(todo)}",
                     config={"folds": todo, "seed": 0, "stop_on": "fit_holdout", "code_pin_entry_sha256": entry_sha,
                             "code_pin_entry_row": entry_row, "pre_review": True},
                     data=["hydromet_r3_pool", "hydromet_sota_v2 pinned pool"],
                     plan_ref="hydromet_round3_amendment.md §5.1 core_B", iteration="round3-dev",
                     artifacts_dir=str(root)) as run:
        t0 = time.time()
        r = RT.load_r3_v2()
        fs = SG.schema_featureset(r.v2.data.forc, r.static, r.v2.solar, r.v2.data.dates)
        print(f"[qhat] data and features ready in {(time.time() - t0) / 60:.1f} min: {len(r.sites)} locations, "
              f"{len(fs.columns())} columns", flush=True)
        for fold in todo:
            rdir = root / fold / "s0"
            rdir.mkdir(parents=True, exist_ok=True)
            t1 = time.time()
            qhat, info = SG.fold_qhat(r, fs, fold, seed=0, log=lambda m: print(m, flush=True))
            np.save(rdir / "qhat_log.npy", qhat.astype("float32"))
            (rdir / "sites.json").write_text(json.dumps(r.sites))
            info.update({"columns": fs.columns(), "minutes": (time.time() - t1) / 60, "pool_pins": r.info["pool_pins"],
                         "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row, "pre_review": True,
                         "qhat_sha256": hashlib.sha256((rdir / "qhat_log.npy").read_bytes()).hexdigest(),
                         "finite_fraction": float(np.isfinite(qhat).mean())})
            (rdir / "qhat_info.json").write_text(json.dumps(info, indent=1, default=str))
            (rdir / "DONE").touch()
            run.metric(f"stop_rmse_logq_{fold}", float(info["stop_rmse_logq"]))
            print(f"[qhat] {fold} done in {info['minutes']:.1f} min (best iteration {info['best_iteration']})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
