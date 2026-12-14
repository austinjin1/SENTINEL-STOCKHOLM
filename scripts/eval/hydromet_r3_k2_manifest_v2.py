#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Version 2: builds K2's input manifest (lead ruling M3, row ``4e18950ca118``, 2026-12-08; ``sentinel.hydromet_sota.r3.k2_manifest``).

    python -B scripts/eval/hydromet_r3_k2_manifest_v2.py              # build and print, write nothing
    python -B scripts/eval/hydromet_r3_k2_manifest_v2.py --register   # write gates/k2_input_manifest.json and one row

**Refuses unless** all 54 inputs exist and no GBM selection is running. It records each file's sha256, the rows it
traces to, their code-pin entries, and its mtime against the rows' time.

**It flags**, in ``extra.all_ok`` and the row's value, which counts them:
- late writes;
- mismatches with the counted-rows records' hashes, or a hash those records must hold but do not;
- untraced files.
A flagged file goes to the lead before K2. It is re-derived bitwise from its checkpoint under its pinned code, or
explained (ruling M3).

**The manifest is written once.** A new one needs the old row superseded, with the lead's agreement.
``scripts/eval/hydromet_r3_k2_ready_v2.py`` and ``scripts/eval/hydromet_r3_k2_guarded.py`` refuse K2 unless the
current manifest row has value 0, ``all_ok``, and every input still equals it.
The selection guard matches the stem ``hydromet_r3_gbm_select``, so it sees ``gbm_select.py`` and ``gbm_select_v2.py``
(name-match fix, lead's stamp of v11 and v12). 
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

MODULE = "sentinel/hydromet_sota/r3/k2_manifest.py"


def _running(script: str) -> bool:
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                if script in (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace"):
                    return True
            except OSError:
                pass
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.core.registry import log_result, read_registry
    from sentinel.hydromet_sota.r3 import k2_manifest as KM
    from sentinel.hydromet_sota.r3 import pins as PINS

    entry_sha, _, entry_row = PINS.verify_entry(None, must_pin=[PINS.rel_of(__file__), MODULE])
    if _running("hydromet_r3_gbm_select"):                      # .py and _v2.py (name-match fix)
        raise SystemExit("a GBM selection is running: the manifest is built after the selections")
    loro = paths.RUNS_ROOT / "hydromet" / "round3" / "loro"
    man = KM.build(loro, read_registry())
    if man["missing"]:
        raise SystemExit(f"{len(man['missing'])} K2 inputs missing, e.g. {man['missing'][:6]}: built when all 54 exist")
    n_problems = len(man["late"]) + len(man["recorded_mismatch"]) + len(man["recorded_absent"]) + len(man["untraced"]) \
        + len(man["recorded_problems"])
    man.update({"code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
                "script_sha256": KM.sha256(Path(__file__).resolve()),
                "module_sha256": KM.sha256(paths.REPO_ROOT / MODULE), "n_problems": n_problems})
    print(json.dumps({k: man[k] for k in ("n_files", "late", "recorded_mismatch", "recorded_absent", "untraced",
                                          "recorded_problems", "all_ok", "n_problems")}, indent=1))
    for r in man["files"]:
        print(f"  {r['model']:<14} {r['fold']:<22} {r['sha256'][:12]} rows {','.join(r['trace_rows'][:2])}"
              f"{'...' if len(r['trace_rows']) > 2 else ''} entries {','.join(r['trace_code_pin_entry_rows'])} "
              f"mtime-row {r.get('mtime_minus_row_s')} s" + (f" recorded {'OK' if r['recorded_match'] else 'MISMATCH'}"
                                                              if 'recorded_match' in r else ""))
    if not a.register:
        print("dry run: nothing written")
        return 0 if man["all_ok"] else 1
    out = paths.RUNS_ROOT / "hydromet" / "round3" / "gates" / "k2_input_manifest.json"
    if out.exists():
        raise SystemExit(f"{out} exists: the manifest is written once")
    out.write_text(json.dumps(man, indent=1))
    row = log_result(workstream="M6-hydromet", experiment="hydromet_round3/k2_input_manifest",
                     model="K2 inputs (9 models x 6 folds pred_scored.npz)", metric="problems", value=float(n_problems),
                     split="LORO-dev K2 inputs (sha256, trace rows, entries, mtime against row time)",
                     artifacts=[str(out)], notes="lead ruling M3 (4e18950ca118): K2 refuses unless every input matches",
                     extra={"pre_review": True, "all_ok": man["all_ok"], "n_files": man["n_files"],
                            "late": man["late"], "recorded_mismatch": man["recorded_mismatch"],
                            "recorded_absent": man["recorded_absent"],
                            "untraced": man["untraced"], "record_sha256": KM.sha256(out),
                            "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
                            "script_sha256": man["script_sha256"]})
    print("registered", row["id"])
    return 0 if man["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
