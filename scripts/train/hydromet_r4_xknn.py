#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round 4: the X-KNN control's input (plan §4): per fold, the nested donor observed monthly climatology of every
pool location (``sentinel.hydromet_sota.r4.pigbm.nested_donor_climatology``), from that fold's own calibration file
(``$RUNS/hydromet/round4/donor_phys/calib_<fold>.npz``: the same donors, weights and (k, j) exclusion as the donor
series). CPU only; writes ``/shared/data03/bcheng/sentinel_r4/hydromet/donor_phys/xknn_<fold>.npz``.

    nice -n 10 python -B scripts/train/hydromet_r4_xknn.py --fold R1_northeast [--fold ...]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

BIG = Path("/shared/data03/bcheng/sentinel_r4/hydromet/donor_phys")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", action="append", default=[])
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.hydromet_sota.r3 import pool as P
    from sentinel.hydromet_sota.r4 import donor_phys as DP
    from sentinel.hydromet_sota.r4 import pigbm as PG
    from sentinel.hydromet_sota.r4 import pins as P4

    entry_sha, _, entry_row = P4.verify_entry(must_pin=[P4.rel_of(__file__), "sentinel/hydromet_sota/r4/pigbm.py"])
    cfg = json.loads((paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json").read_text())
    small = paths.RUNS_ROOT / "hydromet" / "round4" / "donor_phys"
    pool = P.load_r3_pool()
    for f in a.fold or list(cfg["loro_dev"]["regions"]):
        out = BIG / f"xknn_{f}.npz"
        if out.exists() and (small / f"xknn_{f}.json").exists():
            print(f"{out} exists")
            continue
        z = np.load(small / f"calib_{f}.npz")
        calib = {"fold": str(z["fold"]), "sites": z["sites"], "idx": z["idx"], "nse": z["nse"], "n_obs": z["n_obs"],
                 "params": {k: z[f"p_{k}"] for k in DP.A2S}}
        if list(calib["sites"]) != [pool.sites[i] for i in calib["idx"]]:
            raise SystemExit(f"calib_{f}.npz site order differs from the pool")
        t0 = time.time()
        r = PG.nested_donor_climatology(pool, calib, f, log=lambda m: print(m, flush=True))
        tmp = out.with_name(out.stem + f".tmp{os.getpid()}.npz")
        np.savez(tmp, sites=np.array(pool.sites), tw_clim=r["tw_clim"], d7_clim=r["d7_clim"])
        os.replace(tmp, out)
        tj = small / f"xknn_{f}.json.tmp{os.getpid()}"
        tj.write_text(json.dumps({
            "pre_review": True, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row, "fold": f,
            "minutes": (time.time() - t0) / 60, "calib_sha256": P4.sha256(small / f"calib_{f}.npz"),
            "out": str(out), "out_sha256": P4.sha256(out)}, indent=1))
        os.replace(tj, small / f"xknn_{f}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
