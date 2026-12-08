#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register an M5-F round-3 **code-pin entry**, pre-review (rulings part 3, P3-1 step 1).

The entry is a markdown file under `docs/preregistration/` whose "Pinned files" table lists every round-3 code, test,
governance and data file the development runs use, with its sha256. This script:

    table                    print that table for the current files (to paste into a new entry)
    register --entry FILE    check the entry's table against the current files and write ONE registry row

`register` refuses if:
* a file is missing;
* a hash in the table differs from the file;
* the table lists a different set of files than this script computes;
* the same entry is already registered.

The row (`bioassess` / `bioassess_f/round3_codepin`, metric `codepin_entry`) carries:
* `extra.pre_review = true`;
* `extra.codepin_sha256` = the sha256 of the entry file;
* `extra.files` = path -> sha256.

`ftrack.assert_codepin` checks this row before every round-3 development run. It fits nothing and reads no label.

The pinned set:
* the static import closure (``ftestlook.code_closure``) of the development and scoring entry points;
* the explicit lists below.
"""
from __future__ import annotations

import argparse
import re
import sys

from sentinel.core.registry import file_sha256, log_result
from sentinel.core.runlog import TrainingRun
from sentinel.models.bioassess import ftestlook as FL
from sentinel.models.bioassess import ftrack as F

ENTRIES = ("scripts/eval/bioassess_f_ukdev.py", "scripts/eval/bioassess_f_final.py",
           "scripts/eval/bioassess_r3_register_codepin.py", "sentinel/models/bioassess/bioset_ma.py",
           "sentinel/models/bioassess/ftestlook.py", "sentinel/models/bioassess/fevents.py",
           "sentinel/models/bioassess/pfn_hybrid.py")
EXTRA_CODE = ("scripts/eval/bioassess_r3_ukdev_loop.sh", "scripts/eval/bioassess_r3_parity_kgbm.py",
              "configs/bioassess/baselines.yaml", "configs/bioassess/bioset.yaml",
              "scripts/data/bioassess_f_pull_chem.py", "scripts/data/bioassess_f_pull_chem_loop.sh",
              "scripts/eval/bioassess_f_g3.py")
TESTS = ("tests/test_bioassess_f.py", "tests/test_bioassess_f_testlook.py", "tests/test_bioassess_f_ukdev.py",
         "tests/test_bioassess_f_final.py")
GOVERNANCE = ("docs/preregistration/bioassess_f_protocol.md", "docs/preregistration/bioassess_f_lead_rulings.md",
              "docs/preregistration/bioassess_f_comparators.md",
              "docs/preregistration/bioassess_round3_amendment.md", "docs/preregistration/bioassess_round3_route.md",
              "docs/novelty_checks/bioassess_round3_20261207.md",
              "docs/preregistration/bioassess_round3_lead_rulings.md",
              "docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part3.md")
DATA = ("$RUNS/bioassess/f_track/ukdev/design.pkl", "$RUNS/bioassess/f_track/ukdev/folds.json")
ROW_RE = re.compile(r"^\|\s*`([^`]+)`\s*\|\s*`([0-9a-f]{64})`\s*\|")
# The registry row's note. A later registrar may replace it (addendum_10: lead ruling of 2026-12-08 on TabPFN).
NOTES = ("Rulings part 3, P3-1 step 1: M5-F round-3 code-pin entry, registered PRE-REVIEW. Non-TabPFN comparator "
         "development runs under it at once. Nothing is final until the independent review passes and the lead stamps "
         "it: no final selection, no seeds-for-the-look, no FREEZE, no test look. Stamp ruling B2 stands: no candidate "
         "validation number before the TabPFN-2.5 / 3.5 comparators can run. Round-3 stamp row d4b69570d340.")


def pinned_keys() -> list[str]:
    closure = FL.code_closure(ENTRIES)
    keys = list(dict.fromkeys([*closure, *ENTRIES, *EXTRA_CODE, *TESTS, *GOVERNANCE, *DATA]))
    missing = [k for k in keys if not F.codepin_path(k).is_file()]
    if missing:
        raise SystemExit(f"refusing: missing files {missing}")
    return keys


def current() -> dict:
    return {k: file_sha256(F.codepin_path(k)) for k in pinned_keys()}


def cmd_table(a) -> int:
    print("| File | sha256 |\n|---|---|")
    for k, h in current().items():
        print(f"| `{k}` | `{h}` |")
    return 0


def cmd_register(a) -> int:
    F.assert_stamped()
    F.assert_round3_stamped()
    entry = F.codepin_path(a.entry)
    text = entry.read_text()
    table = {m.group(1): m.group(2) for line in text.splitlines() if (m := ROW_RE.match(line.strip()))}
    cur = current()
    if set(table) != set(cur):
        raise SystemExit(f"refusing: the entry lists {sorted(set(table) - set(cur))} extra and "
                         f"{sorted(set(cur) - set(table))} missing files")
    bad = [k for k in cur if table[k] != cur[k]]
    if bad:
        raise SystemExit(f"refusing: hashes in the entry differ from the files: {bad}")
    sha = file_sha256(entry)
    if any((r.get("extra") or {}).get("codepin_sha256") == sha for r in F.gate_rows(F.CODEPIN_EXPERIMENT)):
        raise SystemExit(f"already registered: {sha}")
    if a.dry_run:
        print(f"entry {a.entry} sha256 {sha}; {len(cur)} files; dry run, nothing written")
        return 0
    with TrainingRun("bioassess", F.CODEPIN_EXPERIMENT, config={"entry": a.entry, "n_files": len(cur)},
                     plan_ref="docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part3.md#P3-1", iteration="prereg") as run:
        row = log_result(
            workstream="bioassess", experiment=F.CODEPIN_EXPERIMENT, model=a.model, metric="codepin_entry",
            value=float(len(cur)), split="prereg", n=len(cur),
            notes=NOTES,
            extra={"pre_review": True, "written_by": "M5 workstream (bioassess)", "codepin_sha256": sha,
                   "addendum": a.entry, "files": cur, "stamp_row": "d4b69570d340",
                   "awaiting": ["independent review (P3-1 step 4)", "lead stamp (P3-1 step 5)"],
                   "not_pinned_yet": a.not_pinned.split(";") if a.not_pinned else []})
        run.metric("n_files", len(cur))
        run.note(f"code-pin row {row['id']}, entry sha256 {sha}")
    F.assert_codepin(sha)
    print(f"registered {row['id']}: {a.entry} sha256 {sha} ({len(cur)} files)")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_01.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_01")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": cmd_table, "register": cmd_register}[args.cmd](args))
