#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round-3 code-pin entry (lead ruling H6 as changed by part 3, P3-1).

    python -B scripts/data/hydromet_r3_code_pins.py --version 1 [--register]

Writes ``docs/preregistration/hydromet_round3_code_pins_v<N>.json`` (0444, never overwritten): the sha256 of every
round-3 code and data file a fit uses, plus the read-only imports on the fit path. With ``--register`` it logs one
registry row with ``extra.pre_review = true`` (P3-1 step 1). Every LORO-dev run refuses unless every listed file is
unchanged. A later fix or addition is a new entry (``--version N+1``); an entry is never edited.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import importlib
import os
import sys
from pathlib import Path

CODE = [
    # round-3 code (new)
    "sentinel/hydromet_sota/r3/__init__.py", "sentinel/hydromet_sota/r3/guards.py", "sentinel/hydromet_sota/r3/a2s.py",
    "sentinel/hydromet_sota/r3/pool.py", "sentinel/hydromet_sota/r3/train.py", "sentinel/hydromet_sota/r3/pins.py",
    "sentinel/hydromet_sota/r3/loro.py", "sentinel/hydromet_sota/r3/refs.py", "scripts/train/hydromet_r3_loro_pc.py",
    "sentinel/hydromet_sota/r3/fast.py", "sentinel/hydromet_sota/r3/rtd.py", "scripts/train/hydromet_r3_loro_rtd.py",
    "scripts/train/hydromet_r3_k1_smoke_attempt3.py", "scripts/eval/hydromet_r3_fast_equivalence.py",
    "sentinel/hydromet_sota/r3/schema_gbm.py", "scripts/data/hydromet_r3_qhat.py", "scripts/train/hydromet_r3_loro_b.py",
    "scripts/train/hydromet_r3_loro_pc_multi.py",
    "sentinel/hydromet_sota/r3/gates.py", "sentinel/hydromet_sota/r3/predict.py", "sentinel/hydromet_sota/r3/k2.py",
    "scripts/eval/hydromet_r3_k2.py", "scripts/eval/hydromet_r3_uk_ea_io_audit.py",
    "sentinel/hydromet_sota/r3/gbm_c.py", "scripts/train/hydromet_r3_loro_gbm.py", "scripts/eval/hydromet_r3_gbm_select.py",
    "scripts/train/hydromet_r3_loro_pcq.py",
    "sentinel/hydromet_sota/r3/iohook/__init__.py", "sentinel/hydromet_sota/r3/iohook/sitecustomize.py",
    "scripts/eval/hydromet_r3_uk_ea_hook_audit.py",
    "scripts/train/hydromet_r3_loro.py", "scripts/train/hydromet_r3_k1_smoke.py",
    "scripts/data/hydromet_r3_us_pool.py", "scripts/data/hydromet_r3_ea_daily.py", "scripts/data/hydromet_r3_code_pins.py",
    "scripts/eval/hydromet_r3_uk_ea_audit.py", "scripts/eval/hydromet_r3_b2_identity.py",
    "scripts/eval/hydromet_r3_trackr_cv.py",
    "tests/test_hydromet_r3_a2s.py", "tests/test_hydromet_r3_guards.py", "tests/test_hydromet_r3_ea_boundary.py",
    "tests/test_hydromet_r3_train.py", "tests/test_hydromet_r3_refs.py", "tests/test_hydromet_r3_fast.py",
    "tests/test_hydromet_r3_rtd.py", "tests/test_hydromet_r3_schema_gbm.py", "tests/test_hydromet_r3_gates.py",
    "tests/test_hydromet_r3_predict.py", "tests/test_hydromet_r3_k2.py", "tests/test_hydromet_r3_gbm_c.py",
    "tests/test_hydromet_r3_iohook.py",
    "configs/hydromet_sota/r3/round3_config.json",
    # changed in round 3 (amendment §2.1 iii)
    "sentinel/hydromet_sota/ea_split.py",
    # imported read-only on the fit path
    "sentinel/models/hydromet/physics.py", "sentinel/models/hydromet/data.py", "sentinel/models/hydromet/tracks.py",
    "sentinel/hydromet_sota/physics.py", "sentinel/hydromet_sota/data.py", "sentinel/hydromet_sota/gbm.py",
    "sentinel/hydromet_sota/runner.py", "sentinel/hydromet_sota/__init__.py", "sentinel/hydromet_sota/sites.py",
    "sentinel/hydromet_sota/reserved.py", "sentinel/hydromet_sota/ea.py", "sentinel/hydromet_sota/ea_data.py",
    "sentinel/hydromet_sota/gso_mt/data.py", "sentinel/hydromet_sota/gso_mt/solar.py",
    "sentinel/hydromet_sota/gso_mt/constants.py", "sentinel/hydromet_sota/gso_mt/grab.py",
]
RECORDS = ["configs/hydromet_sota/v2/pins.json", "docs/preregistration/hydromet_track_r_folds.json",
           "docs/preregistration/sonde_split.json", "docs/preregistration/hydromet_ea_split.json",
           "docs/preregistration/hydromet_round3_amendment.md", "docs/preregistration/hydromet_round3_route.md",
           "docs/preregistration/hydromet_round3_lead_rulings.md",
           "docs/preregistration/hydromet_round3_k1_lead_ruling_20261207.md",
           "docs/preregistration/hydromet_round3_deviations_01.md",
           "configs/hydromet_sota/v2/rtd.yaml", "configs/hydromet_sota/v2/common.yaml",
           "configs/hydromet/baselines_ws_gbmbag.yaml",
           "docs/preregistration/reviews/hydromet_r3_codepin_v2_review_20261207.md",
           "docs/preregistration/hydromet_round3_deviations_02.md", "configs/hydromet_sota/v2/gbm.yaml",
           "docs/preregistration/reviews/hydromet_r3_codepin_v3_rereview_20261208.md",
           "docs/preregistration/hydromet_round3_deviations_03.md",
           "docs/preregistration/hydromet_round3_deviations_03_lead_rulings.md"]
DATA = ["$DATA/processed/hydromet_r3_pool/locations.parquet", "$DATA/processed/hydromet_r3_pool/statics_riveratlas.parquet",
        "$DATA/processed/hydromet_r3_pool/grab_duplicates.parquet", "$DATA/processed/hydromet_r3_pool/CONTENT_PINS.json",
        "$DATA/processed/hydromet_sota/riveratlas_us_sites.parquet",
        "$DATA/processed/ea_wq_sonde/forcings_era5land.parquet", "$DATA/processed/ea_wq_sonde/forcing_requests.parquet"]
RUNS = ["$RUNS/hydromet/round3/gates/stop_rule_K1.json", "$RUNS/hydromet/round3/gates/stop_rule_K2.json",
        "$RUNS/hydromet/round3/launch/loro_worker.sh", "$RUNS/hydromet/round3/launch/start_loro_workers.sh",
        "$RUNS/hydromet/round3/launch/loro_worker_v3.sh", "$RUNS/hydromet/round3/launch/loro_worker_v4.sh",
        "$RUNS/hydromet/round3/launch/cpu_chain_v4.sh", "$RUNS/hydromet/round3/launch/c1b_feeder.sh",
        "$RUNS/hydromet/round3/launch/c1b_worker_loop.sh", "$RUNS/hydromet/round3/launch/post_waiters.sh"]
# modules a LORO-dev fit imports; their full sentinel.* import closure is pinned (computed, not hand-listed)
FIT_PATH_MODULES = ["sentinel.hydromet_sota.r3.a2s", "sentinel.hydromet_sota.r3.pool", "sentinel.hydromet_sota.r3.train",
                    "sentinel.hydromet_sota.r3.guards", "sentinel.hydromet_sota.r3.pins", "sentinel.hydromet_sota.r3.loro", "sentinel.hydromet_sota.r3.refs",
                    "sentinel.hydromet_sota.r3.fast", "sentinel.hydromet_sota.r3.rtd", "sentinel.hydromet_sota.r3.schema_gbm",
                    "sentinel.hydromet_sota.r3.gbm_c", "sentinel.hydromet_sota.thermox.physics",
                    "sentinel.hydromet_sota.r3.iohook",
                    "sentinel.hydromet_sota.gso_mt.trainer", "sentinel.hydromet_sota.gso_mt.runner", "sentinel.core.gpu", "sentinel.core.paths",
                    "sentinel.core.registry", "sentinel.core.runlog",
                    # imported inside functions on the fit path (the pool loader, the frozen references)
                    "sentinel.hydromet_sota.gso_mt.data", "sentinel.hydromet_sota.gso_mt.solar",
                    "sentinel.models.hydromet.data", "sentinel.models.hydromet.baselines",
                    "sentinel.hydromet_sota.physics", "sentinel.models.hydromet.physics"]
ERRATA = ["gates/stop_rule_K2.json (0444, not edited) cites 'amendment §8 budgets'; the Budgets table is in §9. "
          "The budget values in the file are those of the §9 table."]
PENDING = {
    "K2": "the scorer is in this entry; it runs when every model has all six folds at seed 0",
    "C2 stack and its X8 control": "next entry",
    "R-DOT": "no public code exists (docs/records/hydromet_rdot_repo_check_2026-12-07.md): DO cells descriptive",
    "England daily tables": "built (counts only; deviations entry 02, D13); not used by any LORO-dev fit",
}


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _module_file(repo: Path, name: str):
    p = repo.joinpath(*name.split("."))
    if p.with_suffix(".py").is_file():
        return p.with_suffix(".py")
    if (p / "__init__.py").is_file():
        return p / "__init__.py"
    return None


def ast_closure(repo: Path, roots) -> list[str]:
    """Every sentinel.* module file reachable from ``roots`` through import statements at ANY level (function-level
    imports included), with the ``__init__.py`` of every package on the way (independent review of v2, F2: a closure
    of module-level imports missed the modules ``load_v2_train`` imports when it runs)."""
    import ast

    seen, todo = set(), [str(r) for r in roots]
    while todo:
        rel = todo.pop()
        if rel in seen:
            continue
        seen.add(rel)
        mod = rel[:-3].replace("/", ".")
        pkg = mod[:-len(".__init__")] if mod.endswith(".__init__") else mod.rsplit(".", 1)[0]
        try:
            tree = ast.parse((repo / rel).read_text())
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = pkg.split(".")
                    base = base[:len(base) - (node.level - 1)]
                    b = ".".join(base + ([node.module] if node.module else []))
                else:
                    b = node.module or ""
                names += [b] + [f"{b}.{a.name}" for a in node.names]
        for name in names:
            if name.split(".")[0] != "sentinel":
                continue
            parts = name.split(".")
            for i in range(1, len(parts) + 1):
                f = _module_file(repo, ".".join(parts[:i]))
                if f is not None:
                    todo.append(str(f.relative_to(repo)))
    return sorted(x for x in seen if x.startswith("sentinel/"))


def import_closure(repo: Path) -> list[str]:
    for m in FIT_PATH_MODULES:
        importlib.import_module(m)
    out = set()
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if name.split(".")[0] == "sentinel" and f:
            try:
                out.add(str(Path(f).resolve().relative_to(repo.resolve())))
            except ValueError:
                pass
    return sorted(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", type=int, required=True)
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--supersedes", default=None, help="registry id of the entry row this entry replaces")
    ap.add_argument("--reason", default="", help="why the earlier entry is replaced (required with --supersedes)")
    a = ap.parse_args()
    if a.supersedes and not a.reason:
        raise SystemExit("--supersedes needs --reason")
    from sentinel.core import paths
    from sentinel.core.registry import log_result

    out = paths.REPO_ROOT / "docs" / "preregistration" / f"hydromet_round3_code_pins_v{a.version}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: an entry is never rewritten; use --version {a.version + 1}")
    runtime = import_closure(paths.REPO_ROOT)
    static = ast_closure(paths.REPO_ROOT, [c for c in CODE if c.endswith(".py")])
    closure = sorted(set(runtime) | set(static))
    files = {}
    for rel in sorted(set(CODE) | set(closure)) + RECORDS:
        files[rel] = _sha(paths.REPO_ROOT / rel)
    for rel in DATA:
        files[rel] = _sha(paths.DATA_ROOT / rel[len("$DATA/"):])
    for rel in RUNS:
        files[rel] = _sha(paths.RUNS_ROOT / rel[len("$RUNS/"):])
    body = {"entry": f"M6 round-3 code-pin entry v{a.version}", "workstream": "M6-hydromet",
            "written": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "authority": "hydromet_round3_lead_rulings.md H6; LEAD_RULINGS_ROUND3_20261207_part3.md P3-1",
            "pre_review": True, "supersedes_row": a.supersedes, "supersede_reason": a.reason or None,
            "files": files, "fit_path_import_closure": closure, "closure_runtime": runtime, "closure_ast": static,
            "not_in_closure_but_listed": sorted(set(CODE) - set(closure)), "errata": ERRATA,
            "pending_not_in_this_entry": PENDING,
            "for_the_reviewer": ["sentinel/hydromet_sota/r3/a2s.py (C1 model and free head)",
                                 "sentinel/hydromet_sota/r3/train.py (sampler, loss, scales; the K1 fix _masked_sq)",
                                 "sentinel/hydromet_sota/r3/pool.py (US common pool loader and hygiene)",
                                 "sentinel/hydromet_sota/r3/loro.py (folds, early-stopping groups, J_T)",
                                 "sentinel/hydromet_sota/r3/refs.py (frozen-code adapters; Pc donors over schema statics)",
                                 "sentinel/hydromet_sota/r3/pins.py (entry verification before every fit)",
                                 "scripts/train/hydromet_r3_loro.py and hydromet_r3_loro_pc.py (LORO-dev runners)",
                                 "scripts/data/hydromet_r3_us_pool.py (pool build; mixed-sensor rule via loc_web_ds)",
                                 "$RUNS gates/stop_rule_K1.json and stop_rule_K2.json (written 22:42 EST, 0444)",
                                 "v3: sentinel/hydromet_sota/r3/fast.py (the K1 fix, ruling R2) with "
                                 "tests/test_hydromet_r3_fast.py and scripts/eval/hydromet_r3_fast_equivalence.py",
                                 "v3: sentinel/hydromet_sota/r3/rtd.py and scripts/train/hydromet_r3_loro_rtd.py (R-TDc)",
                                 "v3: scripts/train/hydromet_r3_k1_smoke_attempt3.py (K1 attempt 3)",
                                 "v3: sentinel/hydromet_sota/r3/schema_gbm.py and scripts/data/hydromet_r3_qhat.py "
                                 "(per-fold clean-stop Q-hat, frozen QStack)",
                                 "v3: scripts/train/hydromet_r3_loro_b.py (C1-B and free head B LORO-dev; refuses "
                                 "without a K1 pass and the fold's Q-hat)",
                                 "v3: scripts/train/hydromet_r3_loro_pc_multi.py (Pc, one load for several folds)"]}
    out.write_text(json.dumps(body, indent=1))
    os.chmod(out, 0o444)
    entry_sha = _sha(out)
    print(json.dumps({"entry": str(out), "sha256": entry_sha, "n_files": len(files)}, indent=1))
    if a.register:
        row = log_result(workstream="M6-hydromet", experiment="hydromet_round3/code_pins", model=f"code_pin_entry_v{a.version}",
                         metric="n_files", value=float(len(files)), split="code-pin record (no data read)",
                         artifacts=[str(out)], supersedes=a.supersedes,
                         notes="P3-1 step 1: registered before the first development fit"
                               + (f"; supersedes {a.supersedes}: {a.reason}" if a.supersedes else ""),
                         extra={"pre_review": True, "entry_sha256": entry_sha, "pending": PENDING})
        print("registered", row["id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
