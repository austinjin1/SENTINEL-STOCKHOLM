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
EA_MODULES = ("__init__", "design", "models", "plan", "store", "look", "warren", "rdp", "scoring", "labels", "power")
CODE = (
    *(f"sentinel/models/microbe_ea/{m}.py" for m in EA_MODULES),
    "scripts/eval/microbe_ea_prefit.py", "scripts/eval/microbe_ea_rdp.py", "scripts/eval/microbe_ea_ids.py",
    "scripts/eval/microbe_ea_final.py", "scripts/eval/microbe_ea_code_pin.py",
    "sentinel/models/microbe/prefit.py", "sentinel/models/microbe/baselines.py", "sentinel/models/microbe/features.py",
    "sentinel/models/microbe/v4mr.py", "sentinel/models/microbe/archv2.py", "sentinel/models/microbe/niche.py",
    "sentinel/models/microbe/wa.py", "sentinel/models/microbe/dna.py", "sentinel/models/microbe/design.py",
    "sentinel/models/microbe/testlook.py", "sentinel/models/microbe/testlook_ea.py", "sentinel/data/microbe_geo.py",
    "sentinel/data/microbe_wq.py", "configs/microbe/common.yaml", "scripts/data/download_ea_biofilm.py",
    "docs/preregistration/microbe_ea_protocol.md", "docs/preregistration/microbe_arch_v2_deviations_02.md",
    "docs/preregistration/microbe_arch_v2_deviations_03.md", "docs/preregistration/microbe_round3_amendment.md",
    "docs/preregistration/microbe_round3_route.md",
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
                         extra={**e, "pre_review": True, "ruling": "LEAD_RULINGS_ROUND3_20261207_part3 P3-1"},
                         notes="M3 England code-pin entry, registered before the first England fit (P3-1).")
        print("registered", row["id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
