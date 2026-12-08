#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Pc-Q's LORO-dev re-run with the numerically stable integration of the frozen Air2StreamQ equations
(``sentinel.hydromet_sota.r3.a2sq_stable``; lead ruling 2026-12-08; deviations entry 08).

    SENTINEL_GPUS=8 python -B scripts/train/hydromet_r3_loro_pcq_stable.py --fold R1_northeast [--fold ...]

A thin wrapper. In order, it:
- verifies the code-pin entry, which must pin this script, ``r3/a2sq_stable.py`` and the pinned runner;
- refuses a fold whose directory still holds the superseded frozen run (it must be moved aside first);
- installs ``air2stream_q_simulate_stable`` in ``sentinel.hydromet_sota.physics`` for this process only, with its
  diagnostics on, so the calibration and the prediction both use it;
- wraps the pinned runner's per-fold function, so that each fold also writes:
  - ``integrator.json``: the scheme, its limit, the module and wrapper sha256, and the entry;
  - ``stability_diag.json``: the (a), (b) and (c) checks of every numpy integration call of the fold — the donors'
    calibration NSE, the scored and early-stopping predictions, and the DO head's;
- runs the pinned ``scripts/train/hydromet_r3_loro_pcq.py`` unchanged. Its pin check, GPU lock, K4 report, outputs and
  rows all apply.

The rows carry ``pre_review = true``. They count only after the reviewer's verification of the entry passes.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

RUNNER = "scripts/train/hydromet_r3_loro_pcq.py"
MODULE = "sentinel/hydromet_sota/r3/a2sq_stable.py"


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", action="append", required=True)
    ap.add_argument("--entry", default=None)
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.hydromet_sota.r3 import pins as PINS

    entry_sha, _, entry_row = PINS.verify_entry(a.entry, must_pin=[PINS.rel_of(__file__), MODULE, RUNNER])
    root = paths.RUNS_ROOT / "hydromet" / "round3" / "loro" / "pcq"
    stale = [f for f in a.fold if any((root / f / "s0" / n).exists() for n in ("DONE", "pred_scored.npz", "pred_es.npz"))]
    if stale:
        raise SystemExit(f"{stale}: the superseded frozen Pc-Q run is still in place; move it aside first (entry 08)")
    from sentinel.hydromet_sota.r3 import a2sq_stable as ST

    spec = importlib.util.spec_from_file_location("hydromet_r3_loro_pcq", paths.REPO_ROOT / RUNNER)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    note = {"integrator": f"{ST.__name__}.air2stream_q_simulate_stable", "k_limit": ST.K_LIMIT,
            "rule": "frozen explicit step where k = a3*theta^-a4 <= k_limit; exact step E + (Tw - E)*exp(-k) above",
            "phys_range": list(ST.PHYS_RANGE), "module": MODULE, "module_sha256": _sha(paths.REPO_ROOT / MODULE),
            "wrapper_sha256": _sha(Path(__file__).resolve()), "runner": RUNNER,
            "runner_sha256": _sha(paths.REPO_ROOT / RUNNER), "code_pin_entry_sha256": entry_sha,
            "code_pin_entry_row": entry_row}
    orig = runner._fit_fold

    def fit_fold_with_diag(args, fold, rdir, *rest):
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "integrator.json").write_text(json.dumps({**note, "fold": fold}, indent=1))
        ST.DIAG.clear()
        try:
            return orig(args, fold, rdir, *rest)
        finally:
            summ = {"fold": fold, **ST.summarise(list(ST.DIAG)), "code_pin_entry_sha256": entry_sha}
            (rdir / "stability_diag.json").write_text(json.dumps(summ, indent=1))
            ST.DIAG.clear()

    runner._fit_fold = fit_fold_with_diag
    sys.argv = [str(paths.REPO_ROOT / RUNNER)] + [x for f in a.fold for x in ("--fold", f)] + \
               (["--entry", a.entry] if a.entry else [])
    print(f"[pcq_stable] air2stream_q_simulate -> stable (k_limit {ST.K_LIMIT}); running {RUNNER} {sys.argv[1:]}",
          flush=True)
    with ST.installed(diag=True):
        return runner.main()


if __name__ == "__main__":
    sys.exit(main())
