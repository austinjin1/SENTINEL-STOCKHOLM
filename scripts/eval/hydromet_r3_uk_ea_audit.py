#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Lead ruling H3 (``docs/preregistration/hydromet_round3_lead_rulings.md``): audit that no M6 artefact, cache or
log has read M5's raw EA Water Quality Archive (``raw/uk_ea``, which holds EA spot temperature and DO through 2026).

    python -B scripts/eval/hydromet_r3_uk_ea_audit.py [--register]

Run now and again immediately before the T-E freeze. It searches for any reference to ``uk_ea`` in:

1. **M6 code:** ``sentinel/hydromet_sota/**``, ``sentinel/models/hydromet/**``, ``scripts/*/*hydromet*.py``,
   ``configs/hydromet*/**``. The round-3 guard module and its test, which name the path in order to refuse it, are
   listed as expected hits, not violations.
2. **M6 run artefacts, caches and logs:** every text-like file (json, txt, log, out, yaml, sh, md, csv; ≤ 50 MB)
   under ``$SENTINEL_RUNS/hydromet``.
3. **Data manifests of the datasets M6 reads:** ``hydromet_*``, ``ea_wq_sonde*``, ``sonde_daily*``, ``forcings_daily``
   and ``wqp_discrete``.
4. **Registry rows** with ``workstream == "M6-hydromet"``.
5. **Run logs:** ``logs/training_runs.jsonl`` lines of workstream ``M6-hydromet``.

File access times are not used: the filesystem is mounted relatime, so they are not evidence either way. Writes a
JSON report and, with ``--register``, one registry row whose value is the number of violations (0 = clean).
Exits 1 on any violation.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

NEEDLE = b"uk_ea"
TEXT_SUFFIXES = {".json", ".txt", ".log", ".out", ".yaml", ".yml", ".sh", ".md", ".csv", ".jsonl", ".start", ".py"}
EXPECTED = {"sentinel/hydromet_sota/r3/guards.py", "tests/test_hydromet_r3_guards.py",
            "scripts/eval/hydromet_r3_uk_ea_audit.py",
            "configs/hydromet_sota/r3/round3_config.json"}   # names the path under "never" in order to forbid it
MAX_BYTES = 50 * 1024 * 1024


def _scan_file(p: Path):
    try:
        if p.stat().st_size > MAX_BYTES:
            return None
        b = p.read_bytes()
    except OSError:
        return None
    if NEEDLE not in b:
        return []
    out = []
    for i, line in enumerate(b.splitlines(), 1):
        if NEEDLE in line:
            out.append((i, line[:200].decode("utf-8", "replace")))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--supersedes", default=None, help="registry id of an earlier audit row this one corrects")
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.core.registry import log_result
    from sentinel.core.runlog import TrainingRun

    repo, runs = paths.REPO_ROOT, paths.RUNS_ROOT / "hydromet"
    t0 = time.time()
    rep = {"written": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "violations": [],
           "expected_hits": [], "scanned": {}, "skipped_large_or_unreadable": 0}
    with TrainingRun("M6-hydromet", "hydromet_round3/uk_ea_audit", config={"needle": "uk_ea"},
                     data=["M6 code, run tree, manifests, registry rows, run log"],
                     plan_ref="hydromet_round3_lead_rulings.md H3", iteration="round3",
                     artifacts_dir=str(runs / "round3" / "uk_ea_audit")) as run:
        code = []
        for pat in ("sentinel/hydromet_sota/**/*.py", "sentinel/models/hydromet/**/*.py", "scripts/*/*hydromet*.py",
                    "configs/hydromet*/**/*", "tests/test_hydromet*.py"):
            code += [p for p in repo.glob(pat) if p.is_file()]
        n_files = 0
        for p in sorted(set(code)):
            hits = _scan_file(p)
            n_files += 1
            rel = str(p.relative_to(repo))
            if hits:
                (rep["expected_hits"] if rel in EXPECTED else rep["violations"]).append(
                    {"scope": "code", "file": rel, "lines": hits[:5]})
        rep["scanned"]["code_files"] = n_files
        n_files = 0
        own = runs / "round3" / "uk_ea_audit"          # this audit's own reports name the path; not evidence
        for p in runs.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in TEXT_SUFFIXES or own in p.parents:
                continue
            hits = _scan_file(p)
            if hits is None:
                rep["skipped_large_or_unreadable"] += 1
                continue
            n_files += 1
            if hits:
                rep["violations"].append({"scope": "run_tree", "file": str(p), "lines": hits[:5]})
        rep["scanned"]["run_tree_text_files"] = n_files
        man = paths.DATA_ROOT / "manifests"
        mfiles = [p for pat in ("hydromet_*.json", "ea_wq_sonde*.json", "sonde_daily*.json", "forcings_daily.json",
                                "wqp_discrete.json") for p in man.glob(pat)]
        for p in sorted(set(mfiles)):
            hits = _scan_file(p)
            if hits:
                rep["violations"].append({"scope": "manifest", "file": str(p), "lines": hits[:5]})
        rep["scanned"]["manifests"] = len(set(mfiles))
        n_rows = 0
        with open(repo / "results" / "registry.jsonl", "rb") as fh:
            for line in fh:
                if b'"M6-hydromet"' not in line:
                    continue
                r = json.loads(line)
                if r.get("workstream") != "M6-hydromet" or r.get("experiment") == "hydromet_round3/uk_ea_audit":
                    continue
                n_rows += 1
                if NEEDLE in line:
                    rep["violations"].append({"scope": "registry", "id": r.get("id"),
                                              "experiment": r.get("experiment")})
        rep["scanned"]["registry_rows_m6"] = n_rows
        n_log = 0
        tl = repo / "logs" / "training_runs.jsonl"
        if tl.exists():
            with open(tl, "rb") as fh:
                for line in fh:
                    if b'"M6-hydromet"' not in line:
                        continue
                    n_log += 1
                    if NEEDLE in line and b"uk_ea_audit" not in line:
                        rep["violations"].append({"scope": "training_runs.jsonl", "line": line[:200].decode("utf-8", "replace")})
        rep["scanned"]["training_run_records_m6"] = n_log
        rep["n_violations"] = len(rep["violations"])
        rep["minutes"] = round((time.time() - t0) / 60, 2)
        out = runs / "round3" / "uk_ea_audit"
        out.mkdir(parents=True, exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%dT%H%M%S")
        (out / f"audit_{stamp}.json").write_text(json.dumps(rep, indent=1))
        run.metric("n_violations", rep["n_violations"])
        print(json.dumps({k: rep[k] for k in ("n_violations", "scanned", "skipped_large_or_unreadable", "minutes")},
                         indent=1))
        for v in rep["violations"][:20]:
            print("VIOLATION", json.dumps(v)[:300])
        if a.register:
            row = log_result(workstream="M6-hydromet", experiment="hydromet_round3/uk_ea_audit", model="M6 artefacts",
                             metric="n_violations", value=float(rep["n_violations"]),
                             split="audit of code, run tree, manifests, registry rows and run log (no data read)",
                             artifacts=[str(out / f"audit_{stamp}.json")],
                             notes="lead ruling H3: no M6 artefact, cache or log may have read raw/uk_ea"
                                   + (f"; supersedes {a.supersedes}" if a.supersedes else ""),
                             supersedes=a.supersedes,
                             extra={"scanned": rep["scanned"], "expected_hits": [h["file"] for h in rep["expected_hits"]],
                                    "skipped_large_or_unreadable": rep["skipped_large_or_unreadable"]})
            print("registered", row["id"])
    return 0 if rep["n_violations"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
