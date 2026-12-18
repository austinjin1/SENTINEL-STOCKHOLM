#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round-5 code-pin entry (P3-1 pre-review; ``LEAD_RULINGS_ROUND3_20261207_part3.md``).

    python -B scripts/data/hydromet_r5_code_pins.py --version 1                 # dry run: prints, writes nothing
    python -B scripts/data/hydromet_r5_code_pins.py --version 1 --register      # writes the entry (0444) + one row

Writes ``docs/preregistration/hydromet_round5_code_pins_v<N>.json`` (0444, never overwritten): the sha256 of every
round-5 code file, every ``sentinel`` module on its import closure (runtime and AST, with the frozen round-3 helpers),
the round-3 records and pool data it reads, and the round-3 K2 inputs it diagnoses. With ``--register`` it logs one
registry row (experiment ``hydromet_round5/code_pins``, ``extra.pre_review = true``) BEFORE the first development run.
A later fix or addition is a new entry (``--version N+1``, ``--supersedes <row>``); an entry is never edited.

**Development only.** No England (T-E) file is listed or read: round 5 runs on US LORO-dev rows of the round-3 pool.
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
    "sentinel/hydromet_sota/r5/__init__.py", "sentinel/hydromet_sota/r5/pins.py",
    "sentinel/hydromet_sota/r5/freeze_globs.py",  # freeze-glob non-membership checker (determination 7fddec3997e3)
    # D1-D4 scripts live under scripts/eval/hydromet_r5/ and NOT scripts/eval/hydromet_r5_*.py, which would match
    # sentinel.models.hydromet.guard.FROZEN_GLOBS' own "scripts/eval/hydromet_*.py" (deviations entry 01, D-1).
    "scripts/eval/hydromet_r5/headroom.py",       # D1 headroom (run pre-pin; pinned here for the record)
    "scripts/eval/hydromet_r5/confounds.py",      # D2 confound controls (run pre-pin)
    "scripts/eval/hydromet_r5/attr_screen.py",    # D3 US attribute screen (run pre-pin)
    "tests/test_hydromet_r5_freeze_isolation.py",
    "scripts/data/hydromet_r5_ea_schema_lock.py", # the England keys-and-nulls schema read (ruling 01)
    # read-only round-3 code used by round 5 (never edited)
    "sentinel/hydromet_sota/r3/k2.py", "sentinel/hydromet_sota/r3/rtd.py", "sentinel/hydromet_sota/r3/loro.py",
    "sentinel/hydromet_sota/r3/pins.py", "configs/hydromet_sota/r3/round3_config.json",
]
FIT_PATH_MODULES = ["sentinel.hydromet_sota.r5.pins",
                    "sentinel.hydromet_sota.r3.k2", "sentinel.hydromet_sota.r3.rtd", "sentinel.hydromet_sota.r3.loro",
                    "sentinel.hydromet_sota.gso_mt.data"]
RECORDS = ["docs/preregistration/hydromet_track_r_folds.json", "docs/preregistration/sonde_split.json",
           "configs/hydromet_sota/v2/pins.json",
           "docs/preregistration/hydromet_round3_amendment.md",
           "docs/preregistration/hydromet_round4_amendment.md",
           "docs/preregistration/hydromet_round4_closing_record_20261215.md",
           "docs/preregistration/hydromet_round5_lead_ruling_01_20261215.md",
           "docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208_rev1.md",
           "docs/preregistration/hydromet_round5_ea_schema_lock.json",
           "docs/preregistration/hydromet_round5_deviations_01.md",
           "docs/preregistration/hydromet_round5_deviations_02.md",
           "docs/preregistration/hydromet_round5_deviations_03.md",
           "docs/preregistration/hydromet_round5_deviations_04.md",
           "docs/preregistration/hydromet_round4_code_pins_v10.json"]
DATA = ["$DATA/processed/hydromet_r3_pool/locations.parquet", "$DATA/processed/hydromet_r3_pool/statics_riveratlas.parquet",
        "$DATA/processed/hydromet_r3_pool/grab_duplicates.parquet", "$DATA/processed/hydromet_r3_pool/CONTENT_PINS.json",
        "$DATA/processed/hydromet_sota/riveratlas_us_sites.parquet"]   # the 298-column US extract R5-S widens from
RUNS = ["$RUNS/hydromet/round3/gates/k2_input_manifest.json", "$RUNS/hydromet/round3/k2/k2_result.json",
        "$RUNS/hydromet/round5/diag/r5_headroom.json", "$RUNS/hydromet/round5/diag/r5_confounds.json",
        "$RUNS/hydromet/round5/diag/r5_attr_screen.json"]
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
    ap.add_argument("--extra-code", nargs="*", default=[], help="further round-5 code files (later entries)")
    ap.add_argument("--extra-modules", nargs="*", default=[], help="further fit-path modules (later entries)")
    ap.add_argument("--extra-runs", nargs="*", default=[], help="further $RUNS files (later entries)")
    a = ap.parse_args()
    if a.supersedes and not a.reason:
        raise SystemExit("--supersedes needs --reason")
    from sentinel.core import paths
    from sentinel.core.registry import log_result

    repo = paths.REPO_ROOT
    out = repo / "docs" / "preregistration" / f"hydromet_round5_code_pins_v{a.version}.json"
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
    # Round 5 is permitted ONE England touch: the keys-and-nulls schema read of lead ruling 01 (row
    # 3c3be2d39ad5), which reads the parquet footer only. No England path may be on the IMPORT CLOSURE, and no
    # England file is pinned as data here -- the schema lock records that file's sha256 in its own record.
    bad = [c for c in closure if "ea_wq_sonde" in c or "uk_ea" in c]
    if bad:
        raise SystemExit(f"an England data path is on the import closure: {bad}")
    bad_pins = [rel for rel in list(DATA) + list(RUNS) + list(a.extra_runs) if "ea_wq_sonde" in rel or "uk_ea" in rel]
    if bad_pins:
        raise SystemExit(f"an England data file is listed for pinning: {bad_pins}; the schema lock records its "
                         "sha256 in its own record instead")
    files = {}
    for rel in sorted(set(code) | set(closure)) + RECORDS + [R3_HELPERS]:
        files[rel] = _sha(repo / rel)
    for rel in DATA:
        files[rel] = _sha(paths.DATA_ROOT / rel[len("$DATA/"):])
    for rel in RUNS + list(a.extra_runs):
        files[rel] = _sha(paths.RUNS_ROOT / rel[len("$RUNS/"):])
    # A pin records sha256, which proves identity, not runnability. Code-pin entry v8 recorded an r5 script whose
    # module-level constants had been deleted by an edit: the sha matched, the file did not run, and only launching
    # it found out (deviations entry 04). Every round-5 module and script is therefore imported here, in isolation,
    # before an entry is written. This catches a NameError at module level, which py_compile cannot.
    import importlib.util as _u
    me_rel = str(Path(__file__).resolve().relative_to(repo.resolve()))
    smoke, broken = {}, []
    for rel in sorted(c for c in code if c.endswith(".py")
                      and (c.startswith("sentinel/hydromet_sota/r5/") or c.startswith("scripts/eval/hydromet_r5/")
                           or c.startswith("scripts/data/hydromet_r5_"))
                      and c != me_rel):
        try:
            if rel.startswith("sentinel/"):
                # a package module must be imported by DOTTED NAME: exec'ing it from a file path breaks its
                # relative imports and would report a false failure
                importlib.import_module(rel[:-3].replace("/", "."))
            else:
                sp = _u.spec_from_file_location(f"_pin_smoke_{abs(hash(rel))}", repo / rel)
                mod = _u.module_from_spec(sp)
                sp.loader.exec_module(mod)
            smoke[rel] = "imports"
        except Exception as e:                       # noqa: BLE001 - reported, never swallowed
            smoke[rel] = f"FAILS: {type(e).__name__}: {e}"
            broken.append(rel)
    if broken:
        raise SystemExit("refusing to write an entry pinning file(s) that do not import:\n"
                         + "\n".join(f"  {b}: {smoke[b]}" for b in broken))
    print(f"[pins] import smoke check: {len(smoke)} round-5 file(s) import cleanly")

    me = Path(__file__).resolve()
    body = {"entry": f"M6 round-5 code-pin entry v{a.version}", "workstream": "M6-hydromet",
            "written": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "authority": "LEAD_RULINGS_ROUND3_20261207_part3.md P3-1 (pre-review development); "
                         "round-4 closing record (G-S STOP, 2026-12-15); "
                         "hydromet_round5_lead_ruling_01_20261215.md (row 3c3be2d39ad5)",
            "pre_review": True, "development_only": True,
            "england_read": "SCHEMA ONLY: column names, types and whole-file per-column non-null counts of "
                            "processed/ea_wq_sonde/riveratlas_gb.parquet, authorised by lead ruling 01 of "
                            "2026-12-15 (row 3c3be2d39ad5) and performed by "
                            "scripts/data/hydromet_r5_ea_schema_lock.py from the parquet footer only. No value of "
                            "any column, no per-site or per-group null breakdown, no join to site identifiers, no "
                            "region row count, no materialisation of a value column.",
            "single_arm_round": True, "lead_ruling_row": "3c3be2d39ad5",
            "supersedes_row": a.supersedes, "supersede_reason": a.reason or None,
            "files": files, "fit_path_import_closure": closure, "closure_runtime": runtime, "closure_ast": static,
            "not_in_closure_but_listed": sorted(set(code) - set(closure)),
            "registration_script": str(me.relative_to(repo.resolve())), "registration_script_sha256": _sha(me),
            "import_smoke": smoke}

    if not a.register:
        print(json.dumps({"would_write": str(out), "n_files": len(files), "closure": len(closure),
                          "import_smoke": smoke}, indent=1))
        return 0
    out.write_text(json.dumps(body, indent=1))
    os.chmod(out, 0o444)
    entry_sha = _sha(out)
    row = log_result(workstream="M6-hydromet", experiment="hydromet_round5/code_pins",
                     model=f"code_pin_entry_v{a.version}", metric="n_files", value=float(len(files)),
                     split="code-pin record (no data read)", artifacts=[str(out)], supersedes=a.supersedes,
                     notes="P3-1 step 1 (round 5): registered before the England schema read and the D4 screen; "
                           "D1-D3 ran pre-pin and are pinned here for the record"
                           + (f"; supersedes {a.supersedes}: {a.reason}" if a.supersedes else ""),
                     extra={"pre_review": True, "entry_sha256": entry_sha,
                            "registration_script_sha256": body["registration_script_sha256"]})
    print(json.dumps({"entry": str(out), "sha256": entry_sha, "n_files": len(files), "row": row["id"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
