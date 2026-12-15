#!/usr/bin/env python
"""Ruling (c): DECLARE the frozen T7x/T8x blocks' realised MDEs; do not redraw.

The blocks stay exactly as stamped. At scoring, the non-exact ``~`` rows that re-issue 02 §2
excludes by its own words are removed, which leaves unequal unit sizes, so **the equal-k claim is
withdrawn** and the realised MDEs are recorded here and written into the FREEZE.

Label-free: only ``endpoint_norm``, ``censor_kind``, ``censored`` and the unit key are read.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(v, "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, pandas as pd
from sentinel.core.runlog import TrainingRun
from sentinel.models.chemtox import arch_v2_power as PW
from sentinel.models.chemtox import ladder_data as LD

D = Path("/home/bcheng/STOCKHOLM/sentinel_data/processed/chemtox_round3")
UNIT = {"T7x": "holdout_unit", "T8x": "latin_name"}
COMMITTED = 0.05
STAMPED_SHA = {"T7x": "39a9e98be650c691c416bf760a962b4078d46eb736b3e8ea550b4c76c72af72c",
               "T8x": "d04183cc9dcca2d95818cfd7a4fb895d83719e1c2febb3373a7af703af446154"}


def sha256(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> int:
    out = {"committed_effect": COMMITTED, "equal_k_claim": "WITHDRAWN",
           "rule": "re-issue 02 §2: exact = qualifier '=' only; '~' rows are not exact"}
    with TrainingRun(workstream="chemtox", experiment="chemtox_round3_blocks_x_declared",
                     config={"action": "declare_realised_mde", "redraw": False},
                     plan_ref="docs/preregistration/chemtox_round3_amendment_reissue_03.md") as run:
        for track in ("T7x", "T8x"):
            p = D / f"chemtox_round3_{track}.parquet"
            got = sha256(p)
            if got != STAMPED_SHA[track]:
                raise SystemExit(f"{track}: sha256 {got[:16]} != stamped {STAMPED_SHA[track][:16]}")
            b = pd.read_parquet(p)
            ex = LD.exact_mask(b)
            u = b[UNIT[track]].astype(str)
            sizes_all = u.value_counts().to_numpy()
            sizes_ex = u[ex].value_counts().to_numpy()
            rec = {
                "sha256": got, "rows": int(len(b)), "units": int(u.nunique()),
                "non_exact_rows_excluded_at_scoring": int((~ex).sum()),
                "exact_rows_scored": int(ex.sum()),
                "units_after_exclusion": int(u[ex].nunique()),
                "units_lost": int(u.nunique() - u[ex].nunique()),
                "unit_sizes_equal": bool(len(sizes_ex) and sizes_ex.min() == sizes_ex.max()),
                "mde_icc1_as_stamped_equal_k": round(
                    float(PW.mde_closed_form(sizes_all, icc=1.0)), 4),
                "mde_icc1_realised": round(float(PW.mde_closed_form(sizes_ex, icc=1.0)), 4),
                "mde_icc05_realised": round(float(PW.mde_closed_form(sizes_ex, icc=0.5)), 4),
            }
            rec["clears_committed_effect_at_icc1"] = bool(
                rec["mde_icc1_realised"] <= COMMITTED)
            out[track] = rec
            run.metric(f"{track}_mde_icc1_realised", rec["mde_icc1_realised"])
            run.note(f"{track}: {rec['exact_rows_scored']} exact rows over "
                     f"{rec['units_after_exclusion']} units, MDE(icc1) "
                     f"{rec['mde_icc1_realised']}, clears {rec['clears_committed_effect_at_icc1']}")
        (D / "BLOCKS_X_DECLARED.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
