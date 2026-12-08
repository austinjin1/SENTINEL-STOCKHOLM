#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Step 1 (stamped V06): the GBM forecast phase, with ONE recorded deviation.

**Deviation record:** `docs/preregistration/sonde_arch_v2_step1_deviation_20261207.md`.

**The defect.** On 2026-12-07 the stamped `scripts/train/sonde_v2_step1.py --phase gbm` loaded all 114 fitted boosters
and then raised `RuntimeError: rows violate the reference-window issue rule of 'temp_c_mean'`.
- `eval_rows()` returns the UNION over both decision variables of rows usable for at least one of them.
- `SondeGBMNWP.predict_rows_nwp` → `blank_unusable_context` asserts the TARGET variable's rule on every row it is
  given.
- The stamped code cannot run this step. The same process on 2026-11-14 ended at its time budget before reaching it,
  so the defect had never been hit.

**The deviation, and nothing else.**
- For each variable v, the GBM forecasts only the rows of that union for which `prep.clim_usable(v)` is True: exactly
  the condition the stamped assert checks.
- Its forecast for the other rows is NaN.
- Everything else is the stamped `phase_gbm`, run by import and unchanged: guard, data build, booster store, process,
  parity record, `pred_gbm.npz` format.

**Why the step-1 statistic cannot change.**
- `phase_eval` scores v only on rows with `data.issue_ok(v)`, i.e. issue ≥ window end + 42 days. That is a subset of
  `clim_usable(v)` (issue ≥ window end). A NaN row is therefore never a scored row of v.
- `n_rows_without_forecast` counts only rows that pass `issue_ok(v)`, so it is unchanged.
- Both properties are checked at run time below. The run stops if either fails.

Round-3 code: it runs under the P3-1 development gate (`guard.require_development`). The deviation-disclosure registry
row carries `extra.pre_review = true` and the code-pin entry it ran under.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sentinel.core.registry import log_result  # noqa: E402
from sentinel.models.sonde_r3 import guard  # noqa: E402
from sentinel.models.sonde_v2 import gbm_nwp as GN  # noqa: E402
from sentinel.models.sonde_v2.prep import clim_usable  # noqa: E402

DEVIATION = REPO / "docs" / "preregistration" / "sonde_arch_v2_step1_deviation_20261207.md"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    g = guard.require_development("step-1 GBM forecast (deviation D-S1)")
    spec = importlib.util.spec_from_file_location("sonde_v2_step1", REPO / "scripts" / "train" / "sonde_v2_step1.py")
    s1 = importlib.util.module_from_spec(spec)
    sys.modules["sonde_v2_step1"] = s1
    spec.loader.exec_module(s1)
    counts = {}
    orig = GN.SondeGBMNWP.predict_rows_nwp

    def per_variable_rows(self, data, var, rows, nwp_eval):
        si, ti = np.asarray(rows.si), np.asarray(rows.ti)
        usable = clim_usable(data, si, ti, variables=[var])[:, 0]
        scored = data.issue_ok(var, si, ti)
        if np.any(scored & ~usable):                       # the neutrality premise: issue_ok ⊂ clim_usable
            raise RuntimeError(f"{var}: a row passes issue_ok but not clim_usable; the deviation is not neutral")
        out = np.full((si.size, len(self.horizons), 19), np.nan, dtype=np.float32)
        if usable.any():
            out[usable] = orig(self, data, var, s1._Rows(si[usable], ti[usable]), nwp_eval)
        counts[var] = {"rows_union": int(si.size), "rows_forecast": int(usable.sum()),
                       "rows_nan_by_deviation": int((~usable).sum()), "rows_scored_issue_ok": int(scored.sum()),
                       "scored_rows_given_nan": int((scored & ~usable).sum())}
        return out

    GN.SondeGBMNWP.predict_rows_nwp = per_variable_rows
    rc = s1.phase_gbm()
    if rc != 0:
        print(f"phase_gbm exit {rc}")
        return rc
    pred = s1.RUN / "pred_gbm.npz"
    row = log_result(workstream="M1-sonde", experiment="sonde_r3/step1_deviation", model="step1_gbm_rowfix",
                     metric="rows_nan_by_deviation", value=float(sum(c["rows_nan_by_deviation"]
                                                                     for c in counts.values())),
                     split="train", n=int(next(iter(counts.values()))["rows_union"]) if counts else None,
                     notes="Step-1 GBM forecast with deviation D-S1 (per-variable usable rows; NaN elsewhere); "
                           "neutral for the stamped statistic by construction and by the run-time check.",
                     extra={"pre_review": True, "codepin_row": g["codepin_row"],
                            "codepin_file_sha256": g["codepin_file_sha256"], "deviation_file": str(DEVIATION.name),
                            "deviation_sha256": _sha(DEVIATION), "pred_gbm_sha256": _sha(pred), "counts": counts})
    print(json.dumps({"pred_gbm_sha256": _sha(pred), "counts": counts, "registry_row": row["id"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
