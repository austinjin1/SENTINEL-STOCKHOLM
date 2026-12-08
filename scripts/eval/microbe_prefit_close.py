#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Close the NEON pre-fit before the FREEZE (independent NEON-path review of 2026-12-07, fix R6, with the checks R1–R4
recorded once; ``sentinel/models/microbe/prefit_look.py``).

**Steps, all before the FREEZE:**
1. Refuse if ``FREEZE_microbe.json`` or the closed record already exists. Take every part's pre-fit lock, so that no
   pre-fit process can still be writing.
2. Build the lists from the regenerated freeze candidate, and pin each manifest by its current sha256.
3. Check coverage (R1), the code-pin and data ties (R2) and the training rows (R4).
4. Rehearse (R3): load every state and predict its own domain's development rows. Compare with the development OOF
   on the ``timeout`` route. Write the predictions to ``prefit_rehearsal.parquet`` (once), and record the library
   versions.
5. Set every listed state and every manifest to 0444, then write ``PREFIT_CLOSED.json`` once (O_EXCL, 0444). The
   FREEZE pins it, and the claim refuses without it.

It ends with one registry row: experiment ``microbe_round3/prefit_closed``, metric ``n_states``.

    nice -n 10 python -B scripts/eval/microbe_prefit_close.py            # checks only; writes nothing
    nice -n 10 python -B scripts/eval/microbe_prefit_close.py --close
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"          # host CPU rule of 2026-12-08: every python process at 4 threads

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "eval"))

import microbe_prefit as MP  # noqa: E402
from sentinel.core import paths  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402

CANDIDATE = REPO / "docs" / "preregistration" / "FREEZE_microbe_candidate.json"


def probe_freeze() -> dict:
    """The candidate's lists, with a prefit block over the current manifests (each pinned by its sha256 now)."""
    import microbe_code_pin as CP

    cand = json.loads(CANDIDATE.read_text())
    mans = {}
    for part in MP.PARTS:
        mp = MP.manifest_path(part)
        if mp.is_file():
            mans[part] = {"path": str(mp.relative_to(paths.RUNS_ROOT)), "sha256": hashlib.sha256(
                mp.read_bytes()).hexdigest()}
    xmans = {}
    for part in MP.PARTS:                                  # deviations 02 manifests
        fam, route = part.split(":")
        mp = MP.OUT / f"prefit_manifest_extra_{fam}_{route}.json"
        if mp.is_file():
            xmans[part] = {"path": str(mp.relative_to(paths.RUNS_ROOT)), "sha256": hashlib.sha256(
                mp.read_bytes()).hexdigest()}
    pin = CP.latest_row()
    return {"model": cand["model"], "model_geo": cand.get("model_geo"), "data_snapshots": cand["data_snapshots"],
            "prefit": {"dir": str(MP.OUT.relative_to(paths.RUNS_ROOT)), "manifests": mans, "extra_manifests": xmans,
                       "code_pin_row": pin["id"] if pin else None},
            "_candidate_sha256": hashlib.sha256(CANDIDATE.read_bytes()).hexdigest()}


def main(argv=None) -> int:
    from sentinel.models.microbe import prefit_look as PLK

    ap = argparse.ArgumentParser()
    ap.add_argument("--close", action="store_true", help="write the rehearsal and the closed record (once)")
    a = ap.parse_args(argv)
    closed = MP.OUT / PLK.CLOSED_NAME
    if MP.FREEZE.exists():
        raise SystemExit(f"{MP.FREEZE} exists: the pre-fit must be closed before the FREEZE, never after")
    if closed.exists():
        raise SystemExit(f"{closed} exists: the pre-fit is closed once")
    import microbe_prefit_extra as MX

    locks = [MP.part_lock(p) for p in MP.PARTS] + [MX.part_lock(p) for p in MP.PARTS]  # noqa: F841 — no writer
    fr = probe_freeze()
    with TrainingRun("M3-microbe", "microbe_round3:prefit_close", config={"close": a.close,
                     "candidate_sha256": fr["_candidate_sha256"], "code_pin_row": fr["prefit"]["code_pin_row"]},
                     data=["microbe_wq", "microbe_wq_geo"], iteration="round3", artifacts_dir=str(MP.OUT),
                     plan_ref="review 2026-12-07 R1-R6; microbe_round3_deviations_01.md") as run:
        mans = PLK.all_parts(fr)
        cov = PLK.check_coverage(fr, mans)
        pins = PLK.check_pins(fr, mans)
        designs = PLK.development_designs(fr)
        rows = PLK.check_training_rows(fr, mans, designs)
        table, rep = PLK.rehearse(fr, mans, designs, compare_oof=True)
        run.metric("units", rep["units"])
        run.metric("max_abs_diff_vs_oof", rep["max_abs_diff_vs_oof"])
        summary = {"coverage": cov, "pins": pins["rows"], "rehearsal": rep}
        print(json.dumps(summary, indent=1, default=str))
        if not a.close:
            run.note("checks only; nothing written")
            return 0
        rf = MP.OUT / PLK.REHEARSAL_NAME
        if rf.exists():
            raise SystemExit(f"{rf} exists without a closed record: inspect before closing")
        table.to_parquet(rf, index=False)
        os.chmod(rf, 0o444)
        base = PLK.prefit_dir(fr)
        n = 0
        for man in mans.values():
            for e in man["units"].values():
                os.chmod(base / e["path"], 0o444)
                n += 1
        for part, pin in list(fr["prefit"]["manifests"].items()) + list(fr["prefit"]["extra_manifests"].items()):
            mp = paths.RUNS_ROOT / pin["path"]
            if hashlib.sha256(mp.read_bytes()).hexdigest() != pin["sha256"]:
                raise SystemExit(f"{mp} changed during the closure")
            os.chmod(mp, 0o444)
        rec = {"created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
               "manifests": {p: v["sha256"] for p, v in fr["prefit"]["manifests"].items()},
               "extra_manifests": {p: v["sha256"] for p, v in fr["prefit"]["extra_manifests"].items()},
               "rehearsal_sha256": PLK.sha_file(rf), "libraries": rep["libraries"], "coverage": cov,
               "code_pin_rows": pins["rows"], "fit_modules": pins["fit_modules"], "training_rows": rows,
               "rehearsal": {k: v for k, v in rep.items() if k != "libraries"}, "n_states": n,
               "candidate_sha256": fr["_candidate_sha256"], "review": "microbe_neon_look_path_review_20261207 R1-R6"}
        fd = os.open(closed, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        with os.fdopen(fd, "w") as fh:
            fh.write(json.dumps(rec, indent=1, default=str))
        os.chmod(closed, 0o444)
        from sentinel.core.registry import log_result

        row = log_result(workstream="M3-microbe", experiment="microbe_round3/prefit_closed", model="prefit_close",
                         metric="n_states", value=float(n), split="neon_dev/prefit",
                         extra={"closed_sha256": PLK.sha_file(closed), "manifests": rec["manifests"],
                                "max_abs_diff_vs_oof": rep["max_abs_diff_vs_oof"], "oof_gaps": rep["oof_gaps"],
                                "libraries": rep["libraries"], "code_pin_rows": pins["rows"]},
                         notes="NEON pre-fit closed before the FREEZE (review R6); states and manifests now 0444.")
        run.note(f"closed {closed} ({n} states); registry row {row['id']}")
        print("closed", closed, PLK.sha_file(closed), "row", row["id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
