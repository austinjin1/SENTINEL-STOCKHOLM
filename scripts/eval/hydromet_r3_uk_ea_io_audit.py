#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Lead ruling H3, at the I/O level (independent review of code-pin v2, F9): run the M6 round-3 fit path's data loads
and imports in a child process under ``strace -f`` and check every file the process tree opens — Python and C++
readers alike (pyarrow raises no Python ``open`` audit event) — against the forbidden prefixes of
``sentinel.hydromet_sota.r3.guards`` (``raw/uk_ea`` and ``processed/uk_ea_ecology``), and every imported module
against the modules that read M5's EA archive.

    python -B scripts/eval/hydromet_r3_uk_ea_io_audit.py [--register]

The probe (``--probe``, run by the audit itself under strace) imports every round-3 module and runner, loads the
round-3 pool (``r3.pool.load_r3_pool``) and the hygienic arch-v2 subset that R-TDc and the Q-hat builder read
(``r3.rtd.load_r3_v2``), the frozen R-TD recipe (``gso_mt.runner.load_config``) and the Q-hat LightGBM settings. It
reads no label value it reports and fits nothing. The text search (``hydromet_r3_uk_ea_audit.py``, row
``40b1b43258da``) stands beside this check as "no textual reference". With ``--register``: one registry row whose value
is the number of violations (0 = clean). Exits 1 on any violation.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

READER_MODULES = {"sentinel.data.sources.uk_ea", "sentinel.data.bio_uk_ea", "sentinel.data.bio_taxonomy",
                  "sentinel.analysis.thresholds"}
R3_MODULES = ["a2s", "fast", "gates", "guards", "k2", "loro", "pins", "pool", "predict", "refs", "rtd", "schema_gbm",
              "train"]
OPEN_RE = re.compile(r'\b(?:open|openat|openat2|creat)\((?:AT_FDCWD|-?\d+)?,?\s*"((?:[^"\\]|\\.)*)"')


def probe(out: Path) -> int:
    from sentinel.core import paths

    for m in R3_MODULES:
        importlib.import_module(f"sentinel.hydromet_sota.r3.{m}")
    for f in sorted((paths.REPO_ROOT / "scripts").glob("*/hydromet_r3_*.py")):
        spec = importlib.util.spec_from_file_location(f"_probe_{f.stem}", f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)                      # top-level code only: every runner guards main()
    from sentinel.hydromet_sota.gso_mt import runner as VR
    from sentinel.hydromet_sota.r3 import pool as P
    from sentinel.hydromet_sota.r3 import rtd as RT
    from sentinel.hydromet_sota.r3 import schema_gbm as SG

    loc = P.G.guarded_read_parquet(P.POOL_DIR / "locations.parquet")
    sub = sorted(loc.loc[loc["keep"] & (loc["kind"] == "final_sonde"), "site"])[:20]
    P.load_r3_pool(subset=sub, log=lambda *_: None)
    RT.load_r3_v2(log=lambda *_: None)
    VR.load_config(VR.CFG_DIR / "rtd.yaml", "fixed")
    VR.load_config(VR.CFG_DIR / "rtd.yaml", "published")
    SG.qstack_config()
    mods = sorted(k for k in sys.modules if k.split(".")[0] == "sentinel")
    files = {k: getattr(sys.modules[k], "__file__", None) for k in mods}
    out.write_text(json.dumps({"modules": mods, "files": files}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--probe", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.probe:
        return probe(Path(a.probe))
    from sentinel.core import paths
    from sentinel.core.registry import log_result
    from sentinel.core.runlog import TrainingRun
    from sentinel.hydromet_sota.r3 import guards as G
    from sentinel.hydromet_sota.r3 import pins as PINS

    entry_sha, _, entry_row = PINS.verify_entry(None, must_pin=[PINS.rel_of(__file__)])
    out = paths.RUNS_ROOT / "hydromet" / "round3" / "uk_ea_io_audit"
    out.mkdir(parents=True, exist_ok=True)
    trace, probe_out = out / "strace_open.txt", out / "probe_modules.json"
    t0 = time.time()
    rep = {"written": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "code_pin_entry_sha256": entry_sha,
           "code_pin_entry_row": entry_row, "forbidden_prefixes": [str(p) for p in G.FORBIDDEN_PREFIXES]}
    with TrainingRun("M6-hydromet", "hydromet_round3/uk_ea_io_audit", config={"entry": entry_sha},
                     data=["round-3 fit path (probe)"], plan_ref="lead ruling H3; review of v2 F9",
                     iteration="round3", artifacts_dir=str(out)) as run:
        cmd = ["strace", "-f", "-qq", "-e", "trace=open,openat,openat2,creat", "-o", str(trace),
               sys.executable, "-B", str(Path(__file__).resolve()), "--probe", str(probe_out)]
        env = {**os.environ, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
               "NUMEXPR_NUM_THREADS": "4"}
        subprocess.run(cmd, check=True, env=env, cwd=str(paths.REPO_ROOT))
        opened = set()
        for line in trace.read_text(errors="replace").splitlines():
            m = OPEN_RE.search(line)
            if m:
                p = m.group(1)
                opened.add(p if os.path.isabs(p) else str(paths.REPO_ROOT / p))
        bad_paths = sorted(p for p in opened if G.is_forbidden(p))
        mods = json.loads(probe_out.read_text())
        bad_mods = sorted(set(mods["modules"]) & READER_MODULES)
        text_hits = []
        for k, f in mods["files"].items():
            if f and f.endswith(".py") and Path(f).exists() and b"uk_ea" in Path(f).read_bytes():
                if not f.endswith(("r3/guards.py",)):
                    text_hits.append(k)
        rep.update({"n_paths_opened": len(opened), "forbidden_paths_opened": bad_paths,
                    "n_sentinel_modules": len(mods["modules"]), "reader_modules_imported": bad_mods,
                    "imported_modules_naming_uk_ea": text_hits, "minutes": (time.time() - t0) / 60})
        n_bad = len(bad_paths) + len(bad_mods)
        rep["violations"] = n_bad
        (out / "io_audit.json").write_text(json.dumps(rep, indent=1))
        run.metric("violations", float(n_bad))
        print(json.dumps({k: v for k, v in rep.items() if k != "forbidden_prefixes"}, indent=1))
        if a.register:
            row = log_result(workstream="M6-hydromet", experiment="hydromet_round3/uk_ea_io_audit",
                             model="M6 round-3 fit path (strace probe)", metric="violations", value=float(n_bad),
                             split="I/O audit (no data value reported)", artifacts=[str(out)],
                             notes="lead ruling H3 at the I/O level (review of v2, F9): files opened by the fit "
                                   "path's loads and imports under strace -f; complements the text search "
                                   "40b1b43258da",
                             extra={"pre_review": True, "code_pin_entry_sha256": entry_sha, **{k: rep[k] for k in (
                                 "n_paths_opened", "forbidden_paths_opened", "reader_modules_imported",
                                 "imported_modules_naming_uk_ea")}})
            print("registered", row["id"])
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
