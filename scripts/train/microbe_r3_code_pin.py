#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the R3-A code-pin entry (lead rulings part 3, P3-1; budget ruling of 2026-12-08).

The entry lists the sha256 of every R3-A code file, the modules it calls and the governing texts, with
`extra.pre_review = true`. Every R3-A script refuses unless the latest row of experiment
`microbe_round3/code_pin_r3a` matches the current files.

    PYTHONPATH=. python -B scripts/train/microbe_r3_code_pin.py              # print the list, write nothing
    PYTHONPATH=. python -B scripts/train/microbe_r3_code_pin.py --register   # write the row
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

EXPERIMENT = "microbe_round3/code_pin_r3a"
R3 = ("__init__", "guard", "budget", "hamming", "embed", "gates", "residual", "nn_tables", "seqbin", "dga")
CODE = (
    *(f"sentinel/models/microbe_r3/{m}.py" for m in R3),
    "scripts/train/microbe_r3_gates.py", "scripts/train/microbe_r3_prep.py", "scripts/train/microbe_r3_dga.py",
    "scripts/train/microbe_r3_code_pin.py", "scripts/train/microbe_r3_cost.py",
    "sentinel/models/microbe/prefit.py", "sentinel/models/microbe/baselines.py", "sentinel/models/microbe/features.py",
    "sentinel/models/microbe/design.py", "sentinel/models/microbe/dna.py", "sentinel/models/microbe/niche.py",
    "sentinel/models/microbe/splits.py", "sentinel/models/microbe/v4mr.py", "sentinel/models/microbe/archv2.py",
    "sentinel/models/microbe_ea/design.py", "sentinel/models/microbe_ea/rdp.py",
    "docs/preregistration/microbe_round3_amendment.md", "docs/preregistration/microbe_round3_route.md",
    "docs/preregistration/microbe_round3_deviations_03.md",
    "docs/preregistration/microbe_round3_deviations_03_lead_rulings.md",
    "docs/preregistration/microbe_round3_budget_lead_ruling_20261208.md",
    "docs/preregistration/microbe_emp_exclusion.json", "docs/preregistration/microbe_round3_deviations_04.md",
    # review F10: the tests and the synthetic simulator. R3-A reads the LODO domains from the split file itself
    # (dga.lodo_domains), so prefit_look.py is not an R3-A module and the NEON fixes leave this pin alone.
    "docs/preregistration/microbe_split.json", "tests/microbe_synth.py",
    "tests/test_microbe_r3_guard.py", "tests/test_microbe_r3_budget.py", "tests/test_microbe_r3_hamming.py",
    "tests/test_microbe_r3_gates.py", "tests/test_microbe_r3_residual.py", "tests/test_microbe_r3_dga.py",
    "tests/test_microbe_r3_scripts.py", "tests/test_microbe_ea_design.py",
)
DATA = {"microbe_wq": ("processed/microbe_wq", ["*.parquet"]),
        "emp_freshwater": ("processed/emp_freshwater", ["samples.parquet", "tokens.parquet", "sequences.parquet"])}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def entry() -> dict:
    from sentinel.models.microbe import testlook as TL

    files = {f: sha(REPO / f) for f in CODE if (REPO / f).is_file()}
    missing = [f for f in CODE if not (REPO / f).is_file()]
    data = {k: TL.content_pin(d, pats) for k, (d, pats) in DATA.items()}
    return {"files": files, "missing": missing, "data_content_sha256": data}


def current_matches(row: dict) -> bool:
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

        row = log_result(workstream="M3-microbe", experiment=EXPERIMENT, model="code_pin_r3a", metric="n_files",
                         value=float(len(e["files"])), split="neon_dev/r3a",
                         extra={**e, "pre_review": True, "ruling": "P3-1; budget ruling 2026-12-08 (MB-1..MB-3)",
                                "supersedes": "742af654ad9f (reviewed); 0aa0cc1c74a8 (intermediate, not sent)",
                                "fixes": "R3-A code review FAIL of 2026-12-08 (F1-F16; N1-N3 in deviations 04); "
                                         "England E9 in microbe_ea/design.py"},
                         notes="M3 R3-A code-pin entry after the review fixes; before DG-A and before its re-check.")
        print("registered", row["id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
