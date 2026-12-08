#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Regenerate the SENTINEL-Orbit v1 freeze candidate ONCE after the independent re-review FAILED candidate
``23d9d5c4…`` (``docs/preregistration/reviews/orbit_v1_rereview_20261207.md``; coordinator message of 2026-12-07).

The fixes, in one regeneration:
- **B-1:** undefined event pairs become declared skips; every value is validated before anything is shown; atomic
  registration; signal window; fixed B (F-18).
- **F-2:** label-floor skips are declared.
- **F-4 / F-5 / F-6:** pre-claim checks and pins.
- **F-7 to F-10, F-14, F-15.**

Steps:
1. Archive the current candidate (byte-identical copy named by its sha256) under ``$SENTINEL_RUNS/orbit/round3/``.
2. Run the frozen ``scripts/eval/orbit_prepare_freeze.py`` with exactly the inputs of the current candidate, inside
   ``TrainingRun``.
3. Compare old and new key by key. Only these may differ:
   - ``created``, ``scoring_code_sha256`` and ``frozen_files``: the code changed;
   - ``environment``: new, F-6;
   - ``data_pins``: two new pins, ``lake_cache`` and ``hydrolakes_manifest`` (F-5). Every old pin must be identical.

   The script exits 1 on any other difference: that is a finding for the lead, never a silent change.

No registry row is written here; the binding row comes from ``orbit_r3_governance_rows_v2.py``.

    python -B scripts/adhoc/orbit/orbit_r3_regenerate_candidate_v2.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sentinel.core import paths  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402
from sentinel.models.orbit import guard  # noqa: E402

R = paths.RUNS_ROOT / "orbit"
ALLOWED_DIFF = {"created", "scoring_code_sha256", "frozen_files", "environment", "data_pins"}
NEW_PINS = {"lake_cache", "hydrolakes_manifest"}
EXPECTED_OLD = "23d9d5c4199b9bd171f81c4d79575e34cad1793724001bf39f2af54acd82b373"


def main() -> int:
    cand = guard.CANDIDATE_FILE
    old_bytes = cand.read_bytes()
    old_sha = hashlib.sha256(old_bytes).hexdigest()
    if old_sha != EXPECTED_OLD:
        raise SystemExit(f"candidate on disk is {old_sha}, not the re-reviewed {EXPECTED_OLD}: refusing")
    old = json.loads(old_bytes)
    arch = paths.ensure(R / "round3") / f"orbit_freeze_candidate_{old_sha[:12]}.json"
    if not arch.exists():
        shutil.copyfile(cand, arch)
    tu = old["track_u"]
    argv = ["orbit_prepare_freeze.py", "--version", old["data_version"],
            "--satwq", *[Path(p).parent.name for p in old["satwq_checkpoints"]],
            "--baselines", Path(old["fitted_baselines"]).parent.name,
            "--comparators-json", str(R / "compare_satwq_v5_noaug_ssl3" / "comparators_val_selected.json"),
            "--track-u-satwq", *[Path(p).parent.name for p in tu["satwq_checkpoints"]],
            "--track-u-baselines", Path(tu["fitted_baselines"]).parent.name,
            "--events-artifact", old["events_artifact"], "--track-u-events-artifact", tu["events_artifact"],
            "--conformal-artifact", old["conformal_artifact"],
            "--track-u-conformal-artifact", tu["conformal_artifact"],
            "--event-selection-note", old["event_track"]["note"], "--dryrun-dir", old["dryrun_dir"],
            "--selection-note", old["selection"]["note"], "--configs-tried", str(old["selection"]["configs_tried"])]
    comp = json.loads((R / "compare_satwq_v5_noaug_ssl3" / "comparators_val_selected.json").read_text())
    if comp != old["comparators"]:
        raise SystemExit("comparators file differs from the candidate's comparators block: refusing")
    spec = importlib.util.spec_from_file_location("orbit_prepare_freeze_r3v2",
                                                  paths.REPO_ROOT / "scripts" / "eval" / "orbit_prepare_freeze.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with TrainingRun("M2-orbit", "orbit_arch_v2/candidate_regeneration_r3_v2",
                     config={"old_candidate_sha256": old_sha, "argv": argv[1:]},
                     plan_ref="orbit_v1_rereview_20261207.md §4 (one regeneration); E1 correction 0363bf27") as run:
        sys.argv = argv
        rc = mod.main()
        new_bytes = cand.read_bytes()
        new_sha = hashlib.sha256(new_bytes).hexdigest()
        new = json.loads(new_bytes)
        diff = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        bad = [k for k in diff if k not in ALLOWED_DIFF]
        op, np_ = old.get("data_pins", {}), new.get("data_pins", {})
        pin_changed = sorted(k for k in op if op[k] != np_.get(k))
        pin_added = sorted(set(np_) - set(op))
        if pin_changed or set(pin_added) != NEW_PINS:
            bad.append(f"data_pins: changed {pin_changed}, added {pin_added} (expected exactly {sorted(NEW_PINS)})")
        added = sorted(set(new["frozen_files"]) - set(old["frozen_files"]))
        removed = sorted(set(old["frozen_files"]) - set(new["frozen_files"]))
        run.metric("n_frozen_files", len(new["frozen_files"]))
        run.note(f"old {old_sha} -> new {new_sha}; differing keys {diff}")
    out = {"rc": rc, "old_candidate_sha256": old_sha, "archived_copy": str(arch), "new_candidate_sha256": new_sha,
           "differing_keys": diff, "unexpected_differences": bad, "old_scoring_code_sha256": old["scoring_code_sha256"],
           "new_scoring_code_sha256": new["scoring_code_sha256"], "frozen_files_added": added,
           "frozen_files_removed": removed, "n_frozen_files": len(new["frozen_files"]),
           "new_pins": {k: np_[k] for k in pin_added},
           "environment": {d: v["version"] for d, v in new.get("environment", {}).get("distributions", {}).items()}}
    print(json.dumps(out, indent=1))
    return 1 if bad or rc else 0


if __name__ == "__main__":
    raise SystemExit(main())
