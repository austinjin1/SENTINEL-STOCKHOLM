#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round-4 code-pin entry (P3-1 pre-review; ``LEAD_RULINGS_ROUND3_20261207_part3.md``).

    python -B scripts/data/hydromet_r4_code_pins.py --version 1                 # dry run: prints, writes nothing
    python -B scripts/data/hydromet_r4_code_pins.py --version 1 --register      # writes the entry (0444) + one row

Writes ``docs/preregistration/hydromet_round4_code_pins_v<N>.json`` (0444, never overwritten): the sha256 of every
round-4 code file, every ``sentinel`` module on its import closure (runtime and AST, with the frozen round-3 helpers),
the round-3 records and pool data it reads, and the round-3 K2 inputs it diagnoses. With ``--register`` it logs one
registry row (experiment ``hydromet_round4/code_pins``, ``extra.pre_review = true``) BEFORE the first development run.
A later fix or addition is a new entry (``--version N+1``, ``--supersedes <row>``); an entry is never edited.

**Development only.** No England (T-E) file is listed or read: round 4 runs on US LORO-dev rows of the round-3 pool.
This script pins itself by sha256 in the entry body and the row (as round-3 v10/v11).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path

CODE = [
    "sentinel/hydromet_sota/r4/__init__.py", "sentinel/hydromet_sota/r4/pins.py", "sentinel/hydromet_sota/r4/diag.py",
    "scripts/eval/hydromet_r4_diag_k2.py", "tests/test_hydromet_r4_diag.py",
    # read-only round-3 code used by round 4 (never edited)
    "sentinel/hydromet_sota/r3/k2.py", "sentinel/hydromet_sota/r3/rtd.py", "sentinel/hydromet_sota/r3/loro.py",
    "sentinel/hydromet_sota/r3/pins.py", "configs/hydromet_sota/r3/round3_config.json",
]
FIT_PATH_MODULES = ["sentinel.hydromet_sota.r4.pins", "sentinel.hydromet_sota.r4.diag",
                    "sentinel.hydromet_sota.r3.k2", "sentinel.hydromet_sota.r3.rtd", "sentinel.hydromet_sota.r3.loro",
                    "sentinel.hydromet_sota.gso_mt.data"]
RECORDS = ["docs/preregistration/hydromet_track_r_folds.json", "docs/preregistration/sonde_split.json",
           "configs/hydromet_sota/v2/pins.json", "docs/preregistration/hydromet_round3_amendment.md",
           "docs/preregistration/hydromet_round3_deviations_10.md",
           "docs/preregistration/hydromet_round3_lead_ruling_k2_stop_20261214.md",
           "docs/preregistration/hydromet_round3_code_pins_v11.json"]
DATA = ["$DATA/processed/hydromet_r3_pool/locations.parquet", "$DATA/processed/hydromet_r3_pool/statics_riveratlas.parquet",
        "$DATA/processed/hydromet_r3_pool/grab_duplicates.parquet", "$DATA/processed/hydromet_r3_pool/CONTENT_PINS.json"]
RUNS = ["$RUNS/hydromet/round3/gates/k2_input_manifest.json", "$RUNS/hydromet/round3/k2/k2_result.json",
        "$RUNS/hydromet/round3/gates/stop_rule_K2.json"]
R3_HELPERS = "scripts/data/hydromet_r3_code_pins.py"   # frozen; loaded for import_closure / ast_closure only


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", type=int, required=True)
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--supersedes", default=None)
    ap.add_argument("--reason", default="")
    ap.add_argument("--extra-code", nargs="*", default=[], help="further round-4 code files (later entries)")
    ap.add_argument("--extra-modules", nargs="*", default=[], help="further fit-path modules (later entries)")
    ap.add_argument("--extra-runs", nargs="*", default=[], help="further $RUNS files (later entries)")
    a = ap.parse_args()
    if a.supersedes and not a.reason:
        raise SystemExit("--supersedes needs --reason")
    from sentinel.core import paths
    from sentinel.core.registry import log_result

    repo = paths.REPO_ROOT
    out = repo / "docs" / "preregistration" / f"hydromet_round4_code_pins_v{a.version}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: an entry is never rewritten; use --version {a.version + 1}")
    spec = importlib.util.spec_from_file_location("hydromet_r3_code_pins_frozen", repo / R3_HELPERS)
    F = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(F)
    code = list(dict.fromkeys(CODE + list(a.extra_code)))
    F.FIT_PATH_MODULES = list(dict.fromkeys(FIT_PATH_MODULES + list(a.extra_modules)))
    runtime = F.import_closure(repo)
    static = F.ast_closure(repo, [c for c in code if c.endswith(".py")])
    closure = sorted(set(runtime) | set(static))
    bad = [c for c in closure if "ea_wq_sonde" in c]
    if bad:
        raise SystemExit(f"an England data path is on the closure: {bad}")
    files = {}
    for rel in sorted(set(code) | set(closure)) + RECORDS + [R3_HELPERS]:
        files[rel] = _sha(repo / rel)
    for rel in DATA:
        files[rel] = _sha(paths.DATA_ROOT / rel[len("$DATA/"):])
    for rel in RUNS + list(a.extra_runs):
        files[rel] = _sha(paths.RUNS_ROOT / rel[len("$RUNS/"):])
    me = Path(__file__).resolve()
    body = {"entry": f"M6 round-4 code-pin entry v{a.version}", "workstream": "M6-hydromet",
            "written": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "authority": "LEAD_RULINGS_ROUND3_20261207_part3.md P3-1 (pre-review development); "
                         "round-3 K2 STOP ruling (hydromet_round3_lead_ruling_k2_stop_20261214.md)",
            "pre_review": True, "development_only": True, "england_read": False,
            "supersedes_row": a.supersedes, "supersede_reason": a.reason or None,
            "files": files, "fit_path_import_closure": closure, "closure_runtime": runtime, "closure_ast": static,
            "not_in_closure_but_listed": sorted(set(code) - set(closure)),
            "registration_script": str(me.relative_to(repo.resolve())), "registration_script_sha256": _sha(me)}
    if not a.register:
        print(json.dumps({"would_write": str(out), "n_files": len(files), "closure": len(closure)}, indent=1))
        return 0
    out.write_text(json.dumps(body, indent=1))
    os.chmod(out, 0o444)
    entry_sha = _sha(out)
    row = log_result(workstream="M6-hydromet", experiment="hydromet_round4/code_pins",
                     model=f"code_pin_entry_v{a.version}", metric="n_files", value=float(len(files)),
                     split="code-pin record (no data read)", artifacts=[str(out)], supersedes=a.supersedes,
                     notes="P3-1 step 1 (round 4): registered before the first development run"
                           + (f"; supersedes {a.supersedes}: {a.reason}" if a.supersedes else ""),
                     extra={"pre_review": True, "entry_sha256": entry_sha,
                            "registration_script_sha256": body["registration_script_sha256"]})
    print(json.dumps({"entry": str(out), "sha256": entry_sha, "n_files": len(files), "row": row["id"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
