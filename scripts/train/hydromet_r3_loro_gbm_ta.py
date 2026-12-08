#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""G1c-Ta's LORO-dev candidates with the hour interaction of ``sentinel.hydromet_sota.r3.gbm_c_ta`` (option (A) for
the G1c-Ta defect, deviations entry 07). CPU only: run it under ``nice -n 10`` (lead CPU policy, 2026-12-08).

    nice -n 10 python -B scripts/train/hydromet_r3_loro_gbm_ta.py --fold R1_northeast [--fold ...]
    python -B scripts/train/hydromet_r3_loro_gbm_ta.py --fold R2_southeast --smoke   # tiny subset, no row

A thin wrapper:
* it verifies the code-pin entry, which must pin this script, ``r3/gbm_c_ta.py`` and the pinned runner;
* it writes ``inst_interaction.json`` into each fold's directory;
* it installs :class:`r3.gbm_c_ta.InstGBMTa` in place of the frozen ``InstGBM`` for this process only;
* it then runs the pinned runner ``scripts/train/hydromet_r3_loro_gbm.py`` unchanged with ``--variant g1c_ta``.
The runner's own pin check, budget exit (75), member cache, K4 ledger, candidate files and thread count all apply.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

RUNNER = "scripts/train/hydromet_r3_loro_gbm.py"
MODULE = "sentinel/hydromet_sota/r3/gbm_c_ta.py"


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", action="append", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget-min", type=float, default=105.0)
    ap.add_argument("--entry", default=None)
    ap.add_argument("--smoke", action="store_true", help="<= 40 locations, two candidates, nothing kept for selection")
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.hydromet_sota.r3 import pins as PINS

    entry_sha = entry_row = None
    if not a.smoke:
        entry_sha, _, entry_row = PINS.verify_entry(a.entry, must_pin=[PINS.rel_of(__file__), MODULE, RUNNER])
    cfg3 = json.loads((paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json").read_text())
    bad = [f for f in a.fold if f not in cfg3["loro_dev"]["regions"]]
    if bad:
        raise SystemExit(f"unknown folds {bad}")
    from sentinel.hydromet_sota.gso_mt import gbm_ref as G
    from sentinel.hydromet_sota.r3 import gbm_c_ta as TA

    spec = importlib.util.spec_from_file_location("hydromet_r3_loro_gbm", paths.REPO_ROOT / RUNNER)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    note = {"class": f"{TA.__name__}.InstGBMTa", "interaction": list(TA.InstGBMTa.interaction),
            "frozen_interaction": list(G.INTERACT), "module": MODULE, "module_sha256": _sha(paths.REPO_ROOT / MODULE),
            "wrapper_sha256": _sha(Path(__file__).resolve()), "runner": RUNNER,
            "runner_sha256": _sha(paths.REPO_ROOT / RUNNER), "code_pin_entry_sha256": entry_sha,
            "code_pin_entry_row": entry_row}
    root = paths.RUNS_ROOT / "hydromet" / "round3" / ("smoke" if a.smoke else "loro")
    for fold in a.fold:
        d = root / "g1c_ta" / fold / f"s{a.seed}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "inst_interaction.json").write_text(json.dumps(note, indent=1))
    sys.argv = [str(paths.REPO_ROOT / RUNNER), "--variant", "g1c_ta", "--seed", str(a.seed),
                "--budget-min", str(a.budget_min)] + [x for f in a.fold for x in ("--fold", f)] + \
               (["--entry", a.entry] if a.entry else []) + (["--smoke"] if a.smoke else [])
    print(f"[gbm_ta] InstGBM -> InstGBMTa (interaction {note['interaction']}); running {RUNNER} {sys.argv[1:]}",
          flush=True)
    with TA.installed():
        return runner.main()


if __name__ == "__main__":
    sys.exit(main())
