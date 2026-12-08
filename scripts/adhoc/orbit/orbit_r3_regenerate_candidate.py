#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Regenerate the SENTINEL-Orbit v1 freeze candidate ONCE under lead ruling round 3 part 2, E1 and E2 (2026-12-07).

Steps:
1. Archive the current candidate file (byte-identical copy, named by its sha256) under
   ``$SENTINEL_RUNS/orbit/round3/``.
2. Run the frozen ``scripts/eval/orbit_prepare_freeze.py`` with **exactly** the inputs of the current candidate, inside
   ``TrainingRun``:
   - the selection `satwq_v5_noaug_ssl3`, five seeds and five track-U seeds;
   - `baselines_dev_v5` / `baselines_dev_v5_trackU`;
   - the events and conformal artifacts;
   - the comparators file, whose content equals the candidate's `comparators` block;
   - the dry-run directory, the selection note and `configs_tried` 97.
3. Compare old and new key by key. Only ``created``, ``scoring_code_sha256`` and ``frozen_files`` may differ: E1
   changed ``scripts/eval/orbit_test.py`` and E2 changed ``sentinel/models/orbit/guard.py``. The script exits 1 if any
   other key differs, for example a data pin or a weight hash; that is a finding for the lead, never a silent change.

No registry row is written here; the binding row is written by ``orbit_r3_governance_rows.py``.

    python -B scripts/adhoc/orbit/orbit_r3_regenerate_candidate.py
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sentinel.core import paths  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402
from sentinel.models.orbit import guard  # noqa: E402

R = paths.RUNS_ROOT / "orbit"
ALLOWED_DIFF = {"created", "scoring_code_sha256", "frozen_files"}


def main() -> int:
    cand = guard.CANDIDATE_FILE
    old_bytes = cand.read_bytes()
    old_sha = hashlib.sha256(old_bytes).hexdigest()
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
    import importlib.util

    spec = importlib.util.spec_from_file_location("orbit_prepare_freeze_r3",
                                                  paths.REPO_ROOT / "scripts" / "eval" / "orbit_prepare_freeze.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with TrainingRun("M2-orbit", "orbit_arch_v2/candidate_regeneration_r3",
                     config={"old_candidate_sha256": old_sha, "argv": argv[1:]},
                     plan_ref="LEAD_RULINGS_ROUND3_20261207_part2.md E1/E2 (one regeneration)") as run:
        sys.argv = argv
        rc = mod.main()
        new_bytes = cand.read_bytes()
        new_sha = hashlib.sha256(new_bytes).hexdigest()
        new = json.loads(new_bytes)
        diff = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        bad = [k for k in diff if k not in ALLOWED_DIFF]
        added = sorted(set(new["frozen_files"]) - set(old["frozen_files"]))
        removed = sorted(set(old["frozen_files"]) - set(new["frozen_files"]))
        run.metric("n_frozen_files", len(new["frozen_files"]))
        run.note(f"old {old_sha} -> new {new_sha}; differing keys {diff}")
    out = {"rc": rc, "old_candidate_sha256": old_sha, "archived_copy": str(arch), "new_candidate_sha256": new_sha,
           "differing_keys": diff, "unexpected_differences": bad, "old_scoring_code_sha256": old["scoring_code_sha256"],
           "new_scoring_code_sha256": new["scoring_code_sha256"], "frozen_files_added": added,
           "frozen_files_removed": removed, "n_frozen_files": len(new["frozen_files"])}
    print(json.dumps(out, indent=1))
    return 1 if bad or rc else 0


if __name__ == "__main__":
    raise SystemExit(main())
