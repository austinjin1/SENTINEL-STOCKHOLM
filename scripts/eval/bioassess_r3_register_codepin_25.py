#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_25**, pre-review (rulings part 3, P3-1): the four defects the
lead ruled on at the GPU boundary — D-ARITY, D-TABLE-SEED, D-PLANREF and D-CKSTUB (row `932b1be59c03` and its
erratum `4b04d6abeb86`) — together with the disk-floor correction to the two launchers (row `16249d84ccf0`).
Stamped at row `ad83486dbc62`, PASS WITH CONCERNS, subject to that stamp's scope limitation.

It builds on addendum_24 and RE-PINS `scripts/eval/bioassess_f_fdev.py` and `tests/test_bioassess_r3_a22.py`.

**Scope limitation carried from the stamp (row `ad83486dbc62`):** this entry does **not** cover F-1's test updates
nor the registrar R-1/R-2 fixes. The amended ruling assigned both to "the a25 window" while neither was ever in it;
they are staged in `a26_stage` and are not reviewed here.

    python -B scripts/eval/bioassess_r3_register_codepin_25.py table
    python -B scripts/eval/bioassess_r3_register_codepin_25.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_24",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_24.py"))
_P = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_24"] = _P
_spec.loader.exec_module(_P)
R = _P.R

# The entry itself is NOT a row in its own Pinned-files table, and the reason is not merely that a24 did it this
# way: **a file cannot contain its own hash.** A row stating the sha256 of
# `bioassess_round3_addendum_25.md`, living inside `bioassess_round3_addendum_25.md`, changes the very bytes whose
# hash it states the moment it is appended. `extra.codepin_sha256` exists to pin the entry from OUTSIDE itself.
R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_25.py",)
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_24.py",)
R.TESTS = R.TESTS + ("tests/test_bioassess_r3_a25.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_24.md",
                               # The authorities for the fixes this entry installs, in the order a reader needs them:
                               # the thing corrected before the correction. All were stamped after a24 was
                               # registered, so none can be inherited (re-check 2 item 3(b)).
                               "docs/preregistration/bioassess_round3_lead_ruling_fdev_defects_20261215.md",
                               "docs/preregistration/bioassess_round3_lead_ruling_fdev_defects_20261215_erratum.md",
                               "docs/preregistration/bioassess_round3_lead_determination_disk_floor_20261215.md",
                               # Row 0c64c818515e. REQUIRED, and the omission of it was caught by the lead reading
                               # this list: it is the document that INVERTED the central finding of the
                               # fdev-defects ruling above. D-TABLE-SEED's mechanism was stated backwards there --
                               # `table` has no seed-aware read path, so `--seed` was inert and the ruling's
                               # prescribed swap would have manufactured the mislabelling -- and corrected here,
                               # along with the withdrawal of the replicate-manifests gate and of determination
                               # item 7 on the floor being re-read. Registering a25 under the original ruling
                               # alone would record the entry as governed by text its own fix contradicts.
                               "docs/preregistration/bioassess_round3_lead_ruling_f1_and_defects_errata_20261215.md",
                               # The stamp determination and the review it rests on: the authority for installing at
                               # all, and the evidence of the reviewer's independent probe of D-TABLE-SEED.
                               "docs/preregistration/bioassess_round3_lead_determination_a25_stamp_20261215.md",
                               "docs/preregistration/reviews/bioassess_addendum25_review_20261215.md")

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_25.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_25")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
