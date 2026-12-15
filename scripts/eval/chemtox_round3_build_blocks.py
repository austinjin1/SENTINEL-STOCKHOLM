#!/usr/bin/env python
"""Build and freeze the round-3 blocks T7 and T8, label-free, with their sha256 (ruling A2).

Runs **before any fit** on the round-3 universe and after the lead stamps
``docs/preregistration/chemtox_round3_amendment.md``. It reads no target value: the universe
builder drops ``log10_conc_mol_L`` after using it only as a usability mask, and every sealed or
spent ``result_id`` is removed before that mask is applied.

    python -B scripts/eval/chemtox_round3_build_blocks.py --out-dir "$SENTINEL_DATA/processed/chemtox_round3"

Writes, for each of T7 and T8: the balanced primary draw, the natural block, a counts/power report,
and a ``BLOCKS.json`` carrying every sha256. Nothing here is a model fit and nothing is registered
as a result; the counts go to the run log through ``TrainingRun``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402

from sentinel.core.runlog import TrainingRun                  # noqa: E402
from sentinel.models.chemtox import round3 as R3              # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(R3.OUT_DIR))
    ap.add_argument("--dry-run", action="store_true", help="report counts, write nothing")
    args = ap.parse_args()
    out = Path(args.out_dir)

    with TrainingRun(workstream="chemtox", experiment="chemtox_round3_blocks",
                     config={"seed": R3.SEED, "t7_cap": R3.T7_CAP,
                             "t7_unit_share": R3.T7_UNIT_SHARE, "t8_cap": R3.T8_CAP,
                             "t8_min_rows": R3.T8_MIN_ROWS,
                             "t8_species_share": R3.T8_SPECIES_SHARE,
                             "committed_effect": R3.COMMITTED_EFFECT},
                     plan_ref="docs/preregistration/chemtox_round3_amendment.md",
                     artifacts_dir=str(out)) as run:
        universe, urep = R3.build_universe()
        run.note(f"universe {urep['universe_rows']} rows, {urep['chemicals']} chemicals, "
                 f"{urep['species']} species")
        universe, arep = R3.assign_units(universe)
        run.note(f"{arep['n_clusters']} clusters -> {arep['n_units']} hold-out units")

        rng = np.random.default_rng(R3.SEED)
        units = np.array(sorted(universe["holdout_unit"].unique()))
        rng.shuffle(units)
        t7_units = set(units[:int(round(R3.T7_UNIT_SHARE * len(units)))])
        t7_natural = universe[universe["holdout_unit"].isin(t7_units)].copy()
        t7_balanced = R3.balanced_draw(t7_natural, unit_column="holdout_unit", cap=R3.T7_CAP,
                                       seed=R3.SEED)

        sizes = universe.groupby(universe["latin_name"].astype(str)).size()
        eligible = np.array(sorted(sizes[sizes >= R3.T8_MIN_ROWS].index))
        rng8 = np.random.default_rng(R3.SEED)
        rng8.shuffle(eligible)
        t8_species = set(eligible[:int(round(R3.T8_SPECIES_SHARE * len(eligible)))])
        t8_natural = universe[universe["latin_name"].astype(str).isin(t8_species)].copy()
        t8_natural["species_unit"] = t8_natural["latin_name"].astype(str)
        t8_balanced = R3.balanced_draw(t8_natural, unit_column="species_unit", cap=R3.T8_CAP,
                                       seed=R3.SEED, min_rows=R3.T8_MIN_ROWS)

        report = {
            "universe": urep, "units": arep,
            "T7": {"unit_column": "holdout_unit", "cap": R3.T7_CAP, "share": R3.T7_UNIT_SHARE,
                   "balanced": R3.block_power(t7_balanced, unit_column="holdout_unit"),
                   "natural": R3.block_power(t7_natural, unit_column="holdout_unit"),
                   "chemicals": int(t7_natural["test_cas"].nunique()),
                   "species": int(t7_natural["latin_name"].nunique()),
                   "references": int(t7_natural["reference_number"].nunique())},
            "T8": {"unit_column": "species_unit", "cap": R3.T8_CAP,
                   "share": R3.T8_SPECIES_SHARE, "min_rows": R3.T8_MIN_ROWS,
                   "eligible_species": int(len(eligible)),
                   "balanced": R3.block_power(t8_balanced, unit_column="species_unit"),
                   "natural": R3.block_power(t8_natural, unit_column="species_unit"),
                   "chemicals": int(t8_natural["test_cas"].nunique()),
                   "genera": int(t8_natural["genus"].nunique()),
                   "references": int(t8_natural["reference_number"].nunique())},
        }
        for block in ("T7", "T8"):
            b = report[block]["balanced"]
            run.metric(f"{block}_units", b["units"])
            run.metric(f"{block}_mde_icc1", b["mde_icc1.0"])
            run.note(f"{block}: U={b['units']} rows={b['rows']} MDE(icc1)={b['mde_icc1.0']} "
                     f"clears {R3.COMMITTED_EFFECT}: {b['clears_committed_effect_at_icc_1']}")

        if args.dry_run:
            print(json.dumps(report, indent=1, default=str))
            run.note("dry run: nothing written")
            return 0

        shas = {}
        for name, frame in (("T7_balanced", t7_balanced), ("T7_natural", t7_natural),
                            ("T8_balanced", t8_balanced), ("T8_natural", t8_natural)):
            keep = [c for c in frame.columns if c != "log10_conc_mol_L"]
            shas[name] = R3.sha256_frame(frame[keep], out / f"chemtox_round3_{name}.parquet")
        report["sha256"] = shas
        (out / "BLOCKS.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
        for p in out.glob("chemtox_round3_*.parquet"):
            os.chmod(p, 0o444)
        run.note("blocks frozen 0444 with sha256 in BLOCKS.json")
        print(json.dumps({"out": str(out), "sha256": shas}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
