#!/usr/bin/env python
"""Build and freeze the **exact-observation** blocks T7x and T8x (re-issue 02, R5 remedy).

Why they exist: T7/T8 were sized on all rows, but ruling **R5** fixes the primary statistic as
micro-RMSE on **exact observations only**. Scoring only exact rows dropped 73 % / 62 % of those
draws and 40 % / 43 % of their units, so their realised icc-1.0 MDEs are 0.0633 and 0.0684 —
descriptive. That is a design error of mine, not an outcome, so the blocks are re-sized on the
population that is actually scored.

**"Exact" means, precisely:** the row's concentration qualifier is ``=`` (``censored`` is false, so
no ``>``/``<``/``~``) **and** its endpoint type is a **point estimate** — ``LC50``, ``EC50``,
``EC10`` or ``MATC``. A ``NOEC``/``NOEL`` is a lower bound and a ``LOEC``/``LOEL`` an upper bound on
the latent threshold, so neither is a point and neither is scored by the R5 statistic.

**The seeded draw, exactly as declared:**

1. units are keyed by the track's own unit — the (ECFP4-Butina cluster, ``parent_key`` family)
   connected component for T7x, ``latin_name`` for T8x;
2. a unit is **eligible** iff it holds **>= 3 exact rows**;
3. eligible unit keys are **sorted**, then permuted at seed **20261207**, and the first **50 %**
   are drawn;
4. within each drawn unit, its exact rows are **sorted by ``result_id``** and the **first 3 after a
   seed-20261207 permutation** are taken. Exactly 3, never fewer: a unit that cannot supply 3 is
   not eligible, so unit sizes are equal and the icc-1.0 MDE is exact rather than a bound.

Label-free: no concentration value is read; the written parquets carry no target column.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

from sentinel.core.runlog import TrainingRun                         # noqa: E402
from sentinel.models.chemtox import arch_v2_power as PW              # noqa: E402
from sentinel.models.chemtox import ladder_data as LD                # noqa: E402
from sentinel.models.chemtox import round3 as R3                     # noqa: E402

OUT = Path("/home/bcheng/STOCKHOLM/sentinel_data/processed/chemtox_round3")
SEED = 20261207
K_EXACT = 3
SHARE = 0.50
POINT_ENDPOINTS = LD.POINT_ENDPOINTS
BOUND_ENDPOINTS = ("NOEC", "NOEL", "LOEC", "LOEL")
UNIT = {"T7x": "holdout_unit", "T8x": "latin_name"}
COMMITTED = 0.05


#: F-exact: ONE shared definition. The builder used to keep its own copy that tested only
#: ``~censored``, so ``censor_kind == "approximate"`` rows passed into the draw - 592 universe
#: rows, 17 in T7x and 19 in T8x - which broke the equal-k basis of the exact MDE. The draw and
#: the R5 statistic now call the same function.
exact_mask = LD.exact_mask


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def draw(universe: pd.DataFrame, track: str) -> tuple[pd.DataFrame, dict]:
    col = UNIT[track]
    ex = exact_mask(universe)
    exu = universe[ex]
    counts = exu.groupby(exu[col].astype(str)).size()
    eligible = np.array(sorted(counts[counts >= K_EXACT].index))          # step 2 + sorted keys
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(eligible))
    n_draw = int(round(SHARE * len(eligible)))
    drawn = set(eligible[perm[:n_draw]])                                   # step 3
    rows = []
    rng_rows = np.random.default_rng(SEED)
    for key in sorted(drawn):                                              # deterministic order
        g = exu[exu[col].astype(str) == key]
        ids = np.sort(g["result_id"].astype(str).to_numpy())               # sorted by result_id
        pick = ids[rng_rows.permutation(len(ids))[:K_EXACT]]               # step 4
        if len(pick) != K_EXACT:
            raise RuntimeError(f"{track}: unit {key} supplied {len(pick)} < {K_EXACT} exact rows")
        rows.extend(pick.tolist())
    block = universe[universe["result_id"].astype(str).isin(set(rows))].copy()
    sizes = block.groupby(block[col].astype(str)).size().to_numpy()
    rep = {
        "track": track, "unit": col, "seed": SEED, "k_exact": K_EXACT, "share": SHARE,
        "exact_definition": "qualifier '=' and endpoint in " + ", ".join(POINT_ENDPOINTS),
        "units_with_any_exact": int(counts.size),
        "eligible_units_ge_k": int(len(eligible)),
        "units_drawn": int(len(drawn)),
        "rows": int(len(block)),
        "unit_sizes_all_equal_k": bool(len(sizes) and sizes.min() == sizes.max() == K_EXACT),
        "chemicals": int(block["test_cas"].nunique()),
        "species": int(block["latin_name"].nunique()),
        "references": int(block["reference_number"].nunique()),
        "mde_icc1_realised": round(float(PW.mde_closed_form(sizes, icc=1.0)), 4),
        "mde_icc05_realised": round(float(PW.mde_closed_form(sizes, icc=0.5)), 4),
        "committed_effect": COMMITTED,
    }
    rep["clears_committed_effect_at_icc1"] = bool(rep["mde_icc1_realised"] <= COMMITTED)
    return block, rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with TrainingRun(workstream="chemtox", experiment="chemtox_round3_blocks_x",
                     config={"seed": SEED, "k_exact": K_EXACT, "share": SHARE,
                             "point_endpoints": list(POINT_ENDPOINTS),
                             "committed_effect": COMMITTED},
                     plan_ref="docs/preregistration/chemtox_round3_amendment_reissue_02.md",
                     artifacts_dir=str(OUT)) as run:
        universe, urep = LD.round3_universe(include_censored=True)
        run.note(f"universe {len(universe)} rows")
        report = {"universe_rows": int(len(universe)), "universe": urep,
                  "exact_rows_in_universe": int(exact_mask(universe).sum())}

        for track in ("T7x", "T8x"):
            block, rep = draw(universe, track)
            # training side: the universe minus EVERY row of the drawn units (S3)
            col = UNIT[track]
            drawn_keys = set(block[col].astype(str))
            tr = universe[~universe[col].astype(str).isin(drawn_keys)]
            rep["training_side"] = {
                "rows": int(len(tr)), "chemicals": int(tr["test_cas"].nunique()),
                "species": int(tr["latin_name"].nunique()),
                "units": int(tr[col].astype(str).nunique()),
                "rows_removed": int(len(universe) - len(tr))}
            report[track] = rep
            run.metric(f"{track}_units", rep["units_drawn"])
            run.metric(f"{track}_mde_icc1", rep["mde_icc1_realised"])
            run.note(f"{track}: U={rep['units_drawn']} rows={rep['rows']} "
                     f"MDE(icc1)={rep['mde_icc1_realised']} clears={rep['clears_committed_effect_at_icc1']}")
            if not args.dry_run:
                keep = [c for c in block.columns if c != LD.TARGET]
                p = OUT / f"chemtox_round3_{track}.parquet"
                block[keep].sort_values("result_id").to_parquet(p, index=False)
                os.chmod(p, 0o444)
                rep["sha256"] = sha256_file(p)
                rep["path"] = str(p)
                if LD.TARGET in pd.read_parquet(p).columns:
                    raise RuntimeError(f"{p} carries a target column; a block must be label-free")

        if not args.dry_run:
            (OUT / "BLOCKS_X.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
        print(json.dumps({k: (v if not isinstance(v, dict) else
                              {kk: v[kk] for kk in v if kk not in ("universe",)})
                          for k, v in report.items()}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
