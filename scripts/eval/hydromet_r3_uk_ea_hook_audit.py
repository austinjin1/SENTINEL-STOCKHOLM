#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Lead ruling H3 at the I/O level, before the freeze (re-review of code-pin v3, R-B).

    nice -n 10 python -B scripts/eval/hydromet_r3_uk_ea_hook_audit.py [--register]

A probe child process imports every M6 round-3 module and runner and runs the fit path's data loads (the round-3 pool,
the hygienic arch-v2 subset that R-TDc, the Q-hat builder and the GBM references read, the frozen R-TD recipe, the
Q-hat and GBM LightGBM settings). Two layers watch it:

1. **The Python audit hook** (``sentinel/hydromet_sota/r3/iohook/sitecustomize.py``), installed at interpreter start
   through ``PYTHONPATH``: every ``open``, ``os.listdir`` and ``os.scandir`` event path is logged.
2. **A syscall trace** (``strace -f``, ``open``/``openat``/``creat``; strace 5.5 cannot trace ``openat2``): catches C
   and C++ readers that raise no Python event (pyarrow).

The audit asserts that no logged path lies under ``raw/uk_ea`` (``raw/uk_ea/wq`` included) or
``processed/uk_ea_ecology`` (``r3.guards.is_forbidden``, symlinks resolved), and that no module that reads M5's EA
archive was imported. It first proves the watch was live (lead ruling D3-5 (b)) and refuses otherwise: the probe's
``sitecustomize`` must be the pinned hook file with its audit hook registered (a run under ``-I`` or ``-E`` skips
``PYTHONPATH`` and refuses); a canary file opened through Python must appear in the hook log; and a canary parquet read
through pyarrow's C++ reader must appear in the syscall trace. Residual gap, recorded: strace 5.5 cannot trace
``openat2``; the C++ canary shows that the readers the fit path uses are traced. With ``--register``: one registry row whose value is the number of violations (0 = clean). Exits
1 on any violation. Threads: 4 (lead CPU rule).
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
R3_MODULES = ["a2s", "fast", "gates", "gbm_c", "guards", "k2", "loro", "pins", "pool", "predict", "refs", "rtd",
              "schema_gbm", "train"]
OPEN_RE = re.compile(r'\b(?:open|openat|creat)\((?:AT_FDCWD|-?\d+)?,?\s*"((?:[^"\\]|\\.)*)"')


def probe(out: Path, py_canary: Path, cpp_canary: Path) -> int:
    import sitecustomize as SC

    ident = {"sitecustomize_file": os.path.realpath(SC.__file__),
             "hook_installed": bool(getattr(SC, "_HOOK_INSTALLED", False))}
    open(py_canary, "rb").read()                          # the Python-level canary (the hook must log it)
    import pyarrow.parquet as pq

    pq.read_table(str(cpp_canary))                        # the C++-level canary (the syscall trace must show it)
    from sentinel.core import paths

    for m in R3_MODULES:
        importlib.import_module(f"sentinel.hydromet_sota.r3.{m}")
    for f in sorted((paths.REPO_ROOT / "scripts").glob("*/hydromet_r3_*.py")):
        spec = importlib.util.spec_from_file_location(f"_probe_{f.stem}", f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)                      # top-level code only: every runner guards main()
    import yaml

    from sentinel.hydromet_sota.gso_mt import gbm_ref as GR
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
    GR.lgbm_config(yaml.safe_load((VR.CFG_DIR / "gbm.yaml").read_text())["lgbm"], n_jobs=4)
    mods = sorted(k for k in sys.modules if k.split(".")[0] == "sentinel")
    out.write_text(json.dumps({"modules": mods, **ident}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--probe", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--canaries", nargs=2, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.probe:
        return probe(Path(a.probe), Path(a.canaries[0]), Path(a.canaries[1]))
    from sentinel.core import paths
    from sentinel.core.registry import log_result
    from sentinel.core.runlog import TrainingRun
    from sentinel.hydromet_sota.r3 import guards as G
    from sentinel.hydromet_sota.r3 import iohook as H
    from sentinel.hydromet_sota.r3 import pins as PINS

    entry_sha, _, entry_row = PINS.verify_entry(None, must_pin=[PINS.rel_of(__file__),
                                                                 "sentinel/hydromet_sota/r3/iohook/sitecustomize.py"])
    out = paths.RUNS_ROOT / "hydromet" / "round3" / "uk_ea_hook_audit"
    out.mkdir(parents=True, exist_ok=True)
    hook_log, trace, probe_out = out / "hook_paths.log", out / "strace_open.txt", out / "probe_modules.json"
    py_canary, cpp_canary = out / "canary_python.txt", out / "canary_cpp.parquet"
    for f in (hook_log, trace, probe_out, py_canary, cpp_canary):
        f.unlink(missing_ok=True)
    import pyarrow as pa
    import pyarrow.parquet as pq

    py_canary.write_text("M6 round-3 I/O audit canary\n")
    pq.write_table(pa.table({"canary": [1, 2, 3]}), str(cpp_canary))
    t0 = time.time()
    env = H.hook_env(hook_log)
    env.update({"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "NUMEXPR_NUM_THREADS": "4"})
    with TrainingRun("M6-hydromet", "hydromet_round3/uk_ea_hook_audit", config={"entry": entry_sha},
                     data=["round-3 fit path (probe)"], plan_ref="lead ruling H3; re-review of v3 R-B",
                     iteration="round3", artifacts_dir=str(out)) as run:
        cmd = ["strace", "-f", "-qq", "-e", "trace=open,openat,creat", "-o", str(trace),
               sys.executable, "-B", str(Path(__file__).resolve()), "--probe", str(probe_out),
               "--canaries", str(py_canary), str(cpp_canary)]
        subprocess.run(cmd, check=True, env=env, cwd=str(paths.REPO_ROOT))
        hook = H.read_log(hook_log) if hook_log.exists() else []
        info = json.loads(probe_out.read_text())
        H.check_identity(info, H.HOOK_DIR / "sitecustomize.py")     # D3-5 (b): the pinned hook loaded, registered
        traced = set()
        for line in trace.read_text(errors="replace").splitlines():
            m = OPEN_RE.search(line)
            if m:
                p = m.group(1)
                traced.add(p if os.path.isabs(p) else str(paths.REPO_ROOT / p))
        H.check_canaries(hook, traced, py_canary, cpp_canary)       # D3-5 (b): both canaries seen
        bad_hook = H.violations(hook, G.is_forbidden)
        bad_trace = sorted(p for p in traced if G.is_forbidden(p))
        mods = info["modules"]
        bad_mods = sorted(set(mods) & READER_MODULES)
        n_bad = len(bad_hook) + len(bad_trace) + len(bad_mods)
        rep = {"written": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
               "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
               "forbidden_prefixes": [str(p) for p in G.FORBIDDEN_PREFIXES],
               "hook_events": len(hook), "hook_paths": len({p for _, p in hook}), "traced_paths": len(traced),
               "hook_identity": {k: info[k] for k in ("sitecustomize_file", "hook_installed")},
               "canaries": {"python": str(py_canary), "cpp_parquet": str(cpp_canary), "both_seen": True},
               "violations_hook": bad_hook, "violations_trace": bad_trace, "reader_modules_imported": bad_mods,
               "n_sentinel_modules": len(mods), "violations": n_bad, "minutes": (time.time() - t0) / 60}
        (out / "hook_audit.json").write_text(json.dumps(rep, indent=1))
        run.metric("violations", float(n_bad))
        print(json.dumps({k: v for k, v in rep.items() if k != "forbidden_prefixes"}, indent=1))
        if a.register:
            row = log_result(workstream="M6-hydromet", experiment="hydromet_round3/uk_ea_hook_audit",
                             model="M6 round-3 fit path (probe: Python audit hook + strace)", metric="violations",
                             value=float(n_bad), split="I/O audit (no data value reported)", artifacts=[str(out)],
                             notes="lead ruling H3 at the I/O level (re-review of v3, R-B): interpreter-start audit "
                                   "hook on open/os.listdir/os.scandir plus a syscall trace; complements the text "
                                   "search 40b1b43258da",
                             extra={"pre_review": True, "code_pin_entry_sha256": entry_sha,
                                    **{k: rep[k] for k in ("hook_events", "hook_paths", "traced_paths",
                                                           "violations_hook", "violations_trace",
                                                           "reader_modules_imported")}})
            print("registered", row["id"])
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
