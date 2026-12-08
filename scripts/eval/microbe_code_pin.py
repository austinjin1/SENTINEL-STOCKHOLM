#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M3 round-3 code-pin entry (lead rulings part 3, P3-1, step 1).

The entry lists the sha256 of every round-3 code file and data input that the NEON pre-fit
(``scripts/eval/microbe_prefit.py``) and the NEON look use, with ``extra.pre_review = true``. It is registered
**before** the first pre-fit. Development fits started before the independent review passes carry its row id.

One row per call, from this script file (rule A7), with workstream ``M3-microbe``, experiment
``microbe_round3/code_pin`` and metric ``n_files``.

    PYTHONPATH=. python -B scripts/eval/microbe_code_pin.py              # print the file list, write nothing
    PYTHONPATH=. python -B scripts/eval/microbe_code_pin.py --register   # write the row
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sentinel.core import paths  # noqa: E402

EXPERIMENT = "microbe_round3/code_pin"
CODE = (
    "sentinel/models/microbe/prefit.py", "sentinel/models/microbe/geo_look.py", "sentinel/models/microbe/baselines.py",
    "sentinel/models/microbe/features.py", "sentinel/models/microbe/v4mr.py", "sentinel/models/microbe/archv2.py",
    "sentinel/models/microbe/niche.py", "sentinel/models/microbe/dna.py", "sentinel/models/microbe/design.py",
    "sentinel/models/microbe/splits.py", "sentinel/models/microbe/testlook.py", "sentinel/models/microbe/stamp.py",
    "sentinel/models/microbe/evaluate.py", "sentinel/models/microbe/wa.py", "sentinel/data/microbe_geo.py",
    "sentinel/data/microbe_wq.py", "scripts/eval/microbe_prefit.py", "scripts/eval/microbe_final.py",
    "scripts/eval/microbe_freeze_candidate_v2.py", "scripts/eval/microbe_code_pin.py",
    "configs/microbe/common.yaml", "docs/preregistration/microbe_split.json",
    "docs/preregistration/microbe_round3_deviations_01.md",
    "sentinel/models/microbe/prefit_look.py", "scripts/eval/microbe_prefit_close.py",
    "sentinel/models/microbe/prefit_extra.py", "scripts/eval/microbe_prefit_extra.py",
    "docs/preregistration/microbe_round3_deviations_02.md", "sentinel/models/microbe/seed_rule.py",
    # NEON delta review: the England stream script moved to the England pin (D8); the NEON tests are pinned
    "tests/test_microbe_prefit_look.py", "tests/test_microbe_ssb_scoring.py", "tests/test_microbe_prefit_extra.py",
    "tests/microbe_synth.py",
    # no TabPFN (ruling rev1) and the non-TabPFN baselines (deviations 06, rulings D6-1..D6-4)
    "docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208_rev1.md", "docs/preregistration/microbe_round3_deviations_06.md",
    "docs/preregistration/microbe_round3_deviations_06_lead_rulings.md", "tests/test_microbe_dev06_neon.py",
)
DATA = {"microbe_wq": ("processed/microbe_wq", ["*.parquet"]),
        "microbe_wq_geo_dev": ("processed/microbe_wq_geo", ["dev_targets.parquet", "ids.json"])}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def entry() -> dict:
    from sentinel.models.microbe import testlook as TL

    files = {f: sha(REPO / f) for f in CODE if (REPO / f).is_file()}
    missing = [f for f in CODE if not (REPO / f).is_file()]
    data = {k: TL.content_pin(d, pats) for k, (d, pats) in DATA.items()}
    return {"files": files, "missing": missing, "data_content_sha256": data}


def current_matches(row: dict) -> bool:
    """True when every file and data pin of a registered entry still hashes to its recorded value."""
    e = entry()
    ex = row.get("extra") or {}
    return ex.get("files") == e["files"] and ex.get("data_content_sha256") == e["data_content_sha256"]


def latest_row(registry_path: Path | None = None) -> dict | None:
    reg = Path(registry_path) if registry_path else paths.REGISTRY_PATH
    last = None
    if reg.is_file():
        with reg.open() as fh:
            for line in fh:
                if EXPERIMENT in line:
                    r = json.loads(line)
                    if r.get("experiment") == EXPERIMENT and r.get("workstream") == "M3-microbe":
                        last = r
    return last


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args(argv)
    e = entry()
    print(json.dumps(e, indent=1))
    if e["missing"]:
        print(f"missing files: {e['missing']}", file=sys.stderr)
        return 2
    if a.register:
        from sentinel.core.registry import log_result

        row = log_result(workstream="M3-microbe", experiment=EXPERIMENT, model="code_pin", metric="n_files",
                         value=float(len(e["files"])), split="neon_dev/prefit",
                         extra={**e, "pre_review": True, "ruling": "LEAD_RULINGS_ROUND3_20261207_part3 P3-1",
                                "fixes": "deviations 06 (D6-2/D6-3): the look's descriptive list ('log_tn',) and "
                                         "baseline plan in seed_rule.py, the candidate without TabPFN, supersession "
                                         "of extra units with the B-4 check; Y-1 verify N-1 (GEO writers test) and "
                                         "N-6 (bound near zero); earlier B-1..B-5, Y-1",
                                "supersedes": "fdc37cc47896 (Y-1); cdd7cd0b6970; 42b79eca904d"},
                         notes="M3 NEON code-pin entry: deviations 06 and Y-1 verify N-1/N-6 (pre-review).")
        print("registered", row["id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
