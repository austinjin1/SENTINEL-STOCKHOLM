#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M3 England code-pin entry (lead rulings part 3, P3-1; the England analogue of
``scripts/eval/microbe_code_pin.py``).

The entry lists the sha256 of every code file and data input that the England pre-fit, the RDP classification, the
ids freeze and the England look use, with ``extra.pre_review = true``. It is registered **before** the first England
fit. Its own experiment, ``microbe_round3/code_pin_ea``, keeps it apart from the NEON pin, whose running lanes must not
be disturbed.

One row per call, from this script file (rule A7), with workstream ``M3-microbe`` and metric ``n_files``.

    PYTHONPATH=. python -B scripts/eval/microbe_ea_code_pin.py              # print the file list, write nothing
    PYTHONPATH=. python -B scripts/eval/microbe_ea_code_pin.py --register   # write the row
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

EXPERIMENT = "microbe_round3/code_pin_ea"
EA_MODULES = ("__init__", "design", "models", "plan", "store", "look", "warren", "rdp", "scoring", "labels", "power",
              "tabpfn_pin", "counts")
CODE = (
    *(f"sentinel/models/microbe_ea/{m}.py" for m in EA_MODULES),
    "scripts/eval/microbe_ea_prefit.py", "scripts/eval/microbe_ea_rdp.py", "scripts/eval/microbe_ea_ids.py",
    "scripts/eval/microbe_ea_final.py", "scripts/eval/microbe_ea_code_pin.py", "scripts/eval/microbe_ea_predict.py",
    "scripts/data/microbe_ea_label_download.py", "scripts/data/microbe_ea_counts_only.py",
    "scripts/data/microbe_ea_150_loss.py", "docs/preregistration/microbe_ea_lead_rulings_20261208.md",
    "sentinel/models/microbe/prefit.py", "sentinel/models/microbe/baselines.py", "sentinel/models/microbe/features.py",
    "sentinel/models/microbe/v4mr.py", "sentinel/models/microbe/archv2.py", "sentinel/models/microbe/niche.py",
    "sentinel/models/microbe/wa.py", "sentinel/models/microbe/dna.py", "sentinel/models/microbe/design.py",
    "sentinel/models/microbe/testlook.py", "sentinel/models/microbe/testlook_ea.py", "sentinel/data/microbe_geo.py",
    "sentinel/data/microbe_wq.py", "configs/microbe/common.yaml", "scripts/data/download_ea_biofilm.py",
    "docs/preregistration/microbe_ea_protocol.md", "docs/preregistration/microbe_arch_v2_deviations_02.md",
    "docs/preregistration/microbe_arch_v2_deviations_03.md", "docs/preregistration/microbe_round3_amendment.md",
    "docs/preregistration/microbe_round3_route.md",
    # the England tests and the synthetic simulator (as the NEON and R3-A pins do); the stream's own test (N-5)
    "tests/test_ea_biofilm.py", "docs/preregistration/microbe_round3_deviations_05.md",
    "docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208.md", "docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208_rev1.md",
    "docs/preregistration/microbe_round3_deviations_06.md",
    "docs/preregistration/microbe_round3_deviations_06_lead_rulings.md",     # England re-check Z-6 (provenance)
    "tests/test_microbe_ea_150_loss.py",
    "tests/test_microbe_ea_design.py",
    "tests/test_microbe_ea_final.py",
    "tests/test_microbe_ea_labels.py",
    "tests/test_microbe_ea_models.py",
    "tests/test_microbe_ea_plan.py",
    "tests/test_microbe_ea_power.py",
    "tests/test_microbe_ea_rdp.py",
    "tests/test_microbe_ea_scoring.py",
    "tests/test_microbe_ea_testlook.py",
    "tests/test_microbe_ea_warren.py",
    "tests/microbe_synth.py",
)
DATA = {"microbe_wq": ("processed/microbe_wq", ["*.parquet"]),
        "microbe_wq_geo_dev": ("processed/microbe_wq_geo", ["dev_targets.parquet", "ids.json"])}
OPTIONAL_DATA = {"ea_biofilm": ("processed/ea_biofilm", ["samples.parquet", "tokens.parquet", "sequences.parquet"])}
FILES = {"silva_138_2": "raw/silva_138_2/SILVA_138.2_SSURef_NR99_tax_silva.fasta.gz"}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def entry() -> dict:
    from sentinel.models.microbe import testlook as TL

    files = {f: sha(REPO / f) for f in CODE if (REPO / f).is_file()}
    missing = [f for f in CODE if not (REPO / f).is_file()]
    data = {k: TL.content_pin(d, pats) for k, (d, pats) in DATA.items()}
    for k, (d, pats) in OPTIONAL_DATA.items():
        data[k] = TL.content_pin(d, pats) if all((paths.DATA_ROOT / d / p).is_file() for p in pats) else None
    for k, rel in FILES.items():
        f = paths.DATA_ROOT / rel
        data[k] = sha(f) if f.is_file() else None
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

        row = log_result(workstream="M3-microbe", experiment=EXPERIMENT, model="code_pin_ea", metric="n_files",
                         value=float(len(e["files"])), split="neon_dev/ea_prefit",
                         extra={**e, "pre_review": True, "ruling": "LEAD_RULINGS_ROUND3_20261207_part3 P3-1",
                                "fixes": "re-pins the shared testlook.py (the NEON refusal audit row; England keeps its "
                                         "own SETUP_METRICS, so its guard is unchanged); earlier: "
                                         "E-1 re-verify: the pre-scoring re-check never raises (a hash that cannot be "
                                         "computed is a recorded mismatch with its error) and sits inside the try "
                                         "that routes to score_failed / mark_scored_always; earlier: "
                                         "lead E-1 (every England scoring module imported before the hash check and "
                                         "the claim; the scoring-code hash re-checked just before scoring and a "
                                         "mismatch RECORDED, not refused), E-2 (every row checked before the first "
                                         "is written; no non-finite row; statuses on the decision row), E-3 "
                                         "(mark_scored_always); all in scripts/eval/microbe_ea_final.py, outside the "
                                         "NEON scoring hash; earlier: the shared testlook.py, N-6, Z-1..Z-6 "
                                         "(82c9d633ba4f, stamped ba0cc0fcbb15)",
                                "supersedes": "3f283c380f95; 59cf14484b09; 82c9d633ba4f; 889ac6dba6e1; 962f5f4cc605; 7fd106a8af3b"},
                         notes="M3 England code-pin entry: the shared testlook.py re-pinned (pre-review).")
        print("registered", row["id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
