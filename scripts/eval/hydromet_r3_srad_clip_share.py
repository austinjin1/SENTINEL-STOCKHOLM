#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""How often does G1c-Ta's rebuilt srad differ from the frozen ``f_srad_wm2_m1``? This answers a low finding of the
second v7 review (2026-12-08): the share of pool cells where the cloud-ratio clip binds was unreported.

    python -B scripts/eval/hydromet_r3_srad_clip_share.py [--register]

G1c-Ta's third interaction column is ``f_solar_cloud_ratio x f_solar_clearsky_wm2``. In ``gso_mt.solar`` the cloud
ratio is ``clip(srad / rso, 0, 1.2)``, so the product equals srad wherever 0 <= srad <= 1.2·rso. It is 0 where
srad < 0, and 1.2·rso where srad > 1.2·rso.

Over every (location, day) cell of the round-3 pool frame with a finite srad, the script counts:
- the cells above the clip (srad > 1.2·rso);
- the cells below it (srad < 0);
- for reference, the cells whose rebuilt value, computed as the pipeline does, differs from srad by more than 1e-3
  relative.
It reads the pool's forcing and solar channels only: no label. With ``--register`` it writes one registry row:
value = the share of cells where the clip binds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.core.registry import log_result
    from sentinel.hydromet_sota.gso_mt.solar import SOLAR_CHANNELS
    from sentinel.hydromet_sota.r3 import pins as PINS
    from sentinel.hydromet_sota.r3 import rtd as RT
    from sentinel.models.hydromet import data as D

    entry_sha, _, entry_row = PINS.verify_entry(None, must_pin=[PINS.rel_of(__file__)])
    r = RT.load_r3_v2()
    srad = np.asarray(r.v2.data.forc[:, :, D.FORCING_VARS.index("srad_wm2")], float)
    sol = np.asarray(r.v2.solar, float)
    rso = sol[:, :, SOLAR_CHANNELS.index("clearsky_wm2")]
    cloud = sol[:, :, SOLAR_CHANNELS.index("cloud_ratio")]
    fin = np.isfinite(srad) & np.isfinite(rso)
    n = int(fin.sum())
    above = int((srad[fin] > 1.2 * rso[fin]).sum())
    below = int((srad[fin] < 0).sum())
    rebuilt = (cloud.astype("float32") * rso.astype("float32")).astype(float)
    differs = int((np.abs(rebuilt[fin] - srad[fin]) > 1e-3 * np.maximum(np.abs(srad[fin]), 1.0)).sum())
    res = {"cells_finite": n, "cells_clip_above": above, "cells_clip_below": below,
           "share_clip_binds": (above + below) / n if n else None, "cells_rebuilt_differs_1e-3": differs,
           "share_rebuilt_differs": differs / n if n else None, "locations": int(srad.shape[0]),
           "days": int(srad.shape[1]), "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
           "script_sha256": hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()}
    print(json.dumps(res, indent=1))
    if a.register and n:
        out = paths.RUNS_ROOT / "hydromet" / "round3" / "gates" / "g1c_ta_srad_clip_share.json"
        out.write_text(json.dumps(res, indent=1))
        row = log_result(workstream="M6-hydromet", experiment="hydromet_round3/g1c_ta_srad_clip_share",
                         model="g1c_ta rebuilt srad (cloud_ratio x clearsky)", metric="share_clip_binds",
                         value=float(res["share_clip_binds"]), split="round-3 pool frame, all cells with finite srad",
                         n=n, artifacts=[str(out)], notes="low finding of the second v7 review (2026-12-08)",
                         extra={"pre_review": True, **{k: v for k, v in res.items() if k != "script_sha256"},
                                "script_sha256": res["script_sha256"]})
        print("registered", row["id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
