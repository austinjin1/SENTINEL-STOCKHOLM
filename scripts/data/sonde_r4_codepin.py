#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Write and register an M1 round-4 code-pin entry (P3-1, development only; lead 2026-12-15).

The entry is ``docs/preregistration/sonde_round4_code_pins_v<N>.json``, set 0444. It pins by sha256:
- every round-4 code file: sentinel/models/sonde_r4/*.py, scripts/{eval,data}/sonde_r4_*.py, tests/test_sonde_r4*.py;
- every repo module on their runtime import closure, which a fresh interpreter computes. That includes the round-3
  driver and the modules its build and scorer import lazily (listed in LAZY);
- the data the round-4 development runs read (DATA). Directories are aggregated.
Registry row: experiment ``sonde_r4/code_pins``, ``extra.pre_review = true``, ``extra.entry_sha256``. The new row
supersedes the previous one.

Usage: python -B scripts/data/sonde_r4_codepin.py --note "..." [--dry-run]"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sentinel.models.sonde_r4 import pins as P  # noqa: E402

CODE_GLOBS = ("sentinel/models/sonde_r4/*.py", "scripts/eval/sonde_r4_*.py", "scripts/data/sonde_r4_*.py",
              "tests/test_sonde_r4*.py")
LAZY = ("sentinel.models.sonde.evaluate", "sentinel.models.sonde_r3.score_h3", "sentinel.models.sonde_r3.gbm_hourly",
        "sentinel.models.sonde_r3.hx_data", "sentinel.models.sonde_r3.sensor_mask", "sentinel.models.sonde_r3.folds_r3",
        "sentinel.models.sonde_r3.guard", "sentinel.models.sonde_v2.gbm_resume", "sentinel.models.sonde_v2.products",
        "sentinel.models.sonde_v2.prep", "sentinel.models.sonde_v2.gpu_entry", "sentinel.models.hydromet.physics",
        "sentinel.core.registry", "sentinel.core.runlog")
SPEC = ("docs/preregistration/sonde_round4_amendment.md",          # the frozen G-0/G-1 specification (ruling 01)
        "docs/preregistration/sonde_round4_lead_ruling_01_20261215.md",
        "docs/preregistration/reviews/sonde_round4_plan_review_20261215.md",
        "docs/preregistration/sonde_round3_amendment.md", "docs/plans/sota_campaign.md",
        "docs/plans/round4/M1_round4_plan.md",
        # M5 (counts-guard review, 2026-12-15): tiers_v2 defines the 644 primary and 598 S1b populations whose HUC4
        # units ARE G, and it was in no pin while the driver claimed it was "checked at pin time".
        "docs/preregistration/sonde_newsites_tiers_v2.json",
        # The sha-pinned new-site list itself: pinned_sites() binds it at run time, and now the entry records it too.
        "docs/preregistration/sonde_newsites_list.json")
DATA = {   # key -> kind
    "$RUNS/sonde/round3/fold1/sonde_hx_C1_s0/oof_sonde_hx_C1_s0.npz": "file",
    "$RUNS/sonde/round3/fold1/gbm_hourly_Q19/oof_gbm_hourly_Q19.npz": "file",
    "$RUNS/sonde/round3/fold1/gbm_boosters": "dir",
    "$RUNS/sonde/round3/chronos_sites": "dir_npz",
    "$RUNS/sonde/round3/folds.json": "file",
    "$DATA/processed/sites/sites.parquet": "file",
}


def closure(code: list[str]) -> list[str]:
    """Repo files a fresh interpreter loads when it imports the round-4 code, the round-3 driver and LAZY."""
    src = ["import importlib, importlib.util, sys", "from pathlib import Path", f"REPO = Path({str(REPO)!r})",
           "sys.path.insert(0, str(REPO))"]
    for i, rel in enumerate(c for c in code + ["scripts/train/sonde_r3_cv.py"] if c.endswith(".py")):
        mod = rel[:-3].replace("/", ".") if rel.startswith("sentinel/") else None
        if mod:
            src.append(f"importlib.import_module({mod!r})")
        else:
            src += [f"s{i} = importlib.util.spec_from_file_location('m{i}', REPO / {rel!r})",
                    f"m{i} = importlib.util.module_from_spec(s{i}); sys.modules['m{i}'] = m{i}",
                    f"s{i}.loader.exec_module(m{i})"]
    src += [f"importlib.import_module({m!r})" for m in LAZY]
    src += ["for m in list(sys.modules.values()):", "    f = getattr(m, '__file__', None)",
            "    if f and str(Path(f).resolve()).startswith(str(REPO) + '/'):",
            "        print(Path(f).resolve().relative_to(REPO))"]
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "closure.py"
        f.write_text("\n".join(src) + "\n")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4"}
        out = subprocess.run([sys.executable, "-B", str(f)], capture_output=True, text=True, env=env, cwd=td,
                             check=True).stdout.split()
    return sorted(set(out))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--note", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    code = sorted({str(p.relative_to(REPO)) for g in CODE_GLOBS for p in REPO.glob(g)})
    clo = closure(code)
    keys = {k: "file" for k in sorted(set(code) | set(clo))}
    keys.update(DATA)
    keys.update({k: "file" for k in SPEC if (REPO / k).exists()})
    pins = {k: {"kind": kind, "sha256": P.pin_of(k, kind)} for k, kind in keys.items()}
    found = sorted((int(m.group(1)), p) for p in P.ENTRY_DIR.glob("sonde_round4_code_pins_v*.json")
                   if (m := P.ENTRY_RE.search(p.name)))
    n = found[-1][0] + 1 if found else 1
    out = P.ENTRY_DIR / f"sonde_round4_code_pins_v{n}.json"
    prev_row = None
    if found:
        prev = P.registered(P.sha256(found[-1][1]))
        prev_row = prev["id"] if prev else None
    body = {"entry": out.name, "workstream": "M1-sonde", "status": "pre_review (P3-1, development only)",
            "note": a.note, "code": code, "import_closure": clo, "pins": pins, "supersedes_row": prev_row}
    if a.dry_run:
        print(json.dumps({"would_write": str(out), "n_pins": len(pins), "n_code": len(code), "n_closure": len(clo)}))
        return 0
    out.write_text(json.dumps(body, indent=1))
    os.chmod(out, 0o444)
    sha = P.sha256(out)
    from sentinel.core.registry import log_result
    row = log_result(workstream="M1-sonde", experiment=P.EXPERIMENT, model=f"code_pins_v{n}", metric="n_pins",
                     value=float(len(pins)), split="round-4 development (P3-1 pre-review)", supersedes=prev_row,
                     notes=a.note, artifacts=[str(out)],
                     extra={"pre_review": True, "entry_sha256": sha, "entry": out.name, "n_code": len(code),
                            "n_closure": len(clo)})
    print(json.dumps({"entry": str(out), "sha256": sha, "n_pins": len(pins), "row": row["id"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
