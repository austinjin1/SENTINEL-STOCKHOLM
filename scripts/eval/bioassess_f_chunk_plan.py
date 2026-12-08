#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M5-F: the chunk length of each French development BioSet-MA configuration (protocol §9.1; addendum_12).

§9.1: "a long fit runs as chunks of at most 100 minutes ... A chunk is a fixed number of epochs, set once per
configuration from a timing run on UK rows before any validation number. The seeds and the chunk schedule are the
same for every fold and seed."

Rule: chunk = floor(5400 s / (epoch_seconds × n_max / n_timing)), capped at the recipe's max_epochs.
- `epoch_seconds` and `n_timing` come from the configuration's timing run on UK rows (registry row
  `bioassess_f/fdev_r3/<recipe>_timing`, metric `epoch_seconds`, its `n` = fit rows).
- `n_max` is the largest fit of that configuration over the French development units of the labelled design (pool ×
  (1 − inner-validation share)).
One chunk then stays under 90 minutes on every unit. It reads no label value and fits nothing. Output:
`fdev_r3/chunk_plan.json`.

    python -B scripts/eval/bioassess_f_chunk_plan.py --codepin-sha <sha256>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from sentinel.models.bioassess import bioset_ma as MA
from sentinel.models.bioassess import ftrack as F

CHUNK_TARGET_SECONDS = 5400.0


def _runner():
    spec = importlib.util.spec_from_file_location("bioassess_f_fdev_for_chunks",
                                                  Path(__file__).with_name("bioassess_f_fdev.py"))
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    return R


def chunk_plan(R, D, recipes, rows_of=None) -> dict:
    """{recipe: plan}; ``rows_of`` (tests) maps a recipe to its timing rows, else the registry is read."""
    S = D.samples
    plan = {}
    for name in recipes:
        rows = rows_of(name) if rows_of else [r for r in F.gate_rows(f"{R.EXPERIMENT}/{name}_timing")
                                             if r.get("metric") == "epoch_seconds"]
        if not rows:
            raise SystemExit(f"no timing run on UK rows for {name} (§9.1); run 'ma --time-only 2' first")
        r = rows[-1]
        cfg = MA.recipe(name)
        n_max = 0
        for g in R.units_of(S):
            pool = MA.usable_ids(S, F.training_ids(S, "F-A", g, "dev"), cfg["modalities"])
            n_max = max(n_max, int(round(len(pool) * (1.0 - float(cfg["inner_val_frac"])))))
        ep = float(r["value"]) * n_max / max(int(r["n"]), 1)
        plan[name] = {"chunk_epochs": int(min(int(cfg["max_epochs"]), max(1, CHUNK_TARGET_SECONDS // ep))),
                      "timing_epoch_seconds": float(r["value"]), "timing_fit_rows": int(r["n"]),
                      "largest_fit_rows": n_max, "projected_epoch_seconds": ep, "timing_row": r.get("id")}
    return plan


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--codepin-sha", default="")
    a = ap.parse_args()
    R = _runner()
    sha = R.guard(a)
    D, form = R.load_design("F-A")
    if form != "labelled":
        raise SystemExit("the chunk plan needs the labelled design (after G4)")
    plan = chunk_plan(R, D, R.FA_RECIPES)
    (R.OUT / "chunk_plan.json").write_text(json.dumps({"plan": plan, **F.pre_review_extra(sha)}, indent=1))
    print(json.dumps({k: v["chunk_epochs"] for k, v in plan.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
