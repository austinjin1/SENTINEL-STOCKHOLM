#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Round-3 TabPFN-2.5 / 3.5 comparators on the M5-F UK development design (amendment §6.1; stamp rulings B1 / B2).

**Comparators only** (`sentinel.models.bioassess.fnext`). This script runs in `sentinel2` and never imports
`tabpfn`. The model runs in the separate environment `tabpfn_r3` through
`scripts/eval/bioassess_r3_tabpfn_next_worker.py` (`python -I`, offline, local weights, GPU lock helper, home GPUs 6–7).

**Stages.** Every stage runs only under a registered code-pin entry (``--codepin-sha``; rulings part 3, P3-1):

    weights                         sha256 of the two weight files -> weights.json and one registry row
    vram-export --release R         VRAM-test inputs: the largest UK unit, one file per grid context
    vram        --release R         worker VRAM test on GPU 6 / 7 -> context_<R>.json by fnext.choose_context;
                                    one registry row. No score is computed
    export      --release R         unit inputs for every variant × area × F-Z primary target, at the chosen context
    run         --release R         worker predictions (GPU 6 / 7, through the lock helper; <= 100 min per process)
    import      --release R         predictions -> ukdev/pred_r3/<tabpfn25|tabpfn35>__<variant>/seed0/<area>.parquet

Scores come from the `table` stage of `bioassess_f_ukdev.py`, once a code-pin entry lets it read these models.
Every unit file carries ``pre_review`` and the code-pin sha256. Exit codes: 0 done; 3 time limit reached (run again).
"""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.core.registry import file_sha256, log_result
from sentinel.models.bioassess import fdata as FD
from sentinel.models.bioassess import fdev as FV
from sentinel.models.bioassess import fnext as NX
from sentinel.models.bioassess import ftrack as F

REPO = Path(__file__).resolve().parents[2]
WORKER = REPO / "scripts" / "eval" / "bioassess_r3_tabpfn_next_worker.py"
SENTINEL_PY = "/home/bcheng/miniconda3/envs/sentinel2/bin/python"
PRIMARY = list(FD.PRIMARY["F-Z"])
PRED_R3 = FV.UKDEV_DIR / "pred_r3"
EXPERIMENT = "bioassess_f/ukdev_r3_tabpfn_next"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def guard(a) -> str:
    from sentinel.models.bioassess import fledger as LG

    F.assert_stamped()
    F.assert_round3_stamped()
    if not a.codepin_sha:
        raise SystemExit("--codepin-sha is required (rulings part 3, P3-1)")
    F.assert_codepin(a.codepin_sha)
    # G10 ledger: this process, start-up and the tabpfn_r3 worker (a waited child) included; closed at exit
    LG.Process(f"tabpfn_next {a.cmd} {a.release}", threads=4, codepin_sha256=a.codepin_sha)
    return a.codepin_sha


def load_dev() -> FV.UKDev:
    with open(FV.UKDEV_DIR / "design.pkl", "rb") as fh:     # our own file, pinned in the code-pin entry
        D, role = pickle.load(fh)
    return FV.UKDev(D, role)


def area_tag(area: str) -> str:
    """The file stem `bioassess_f_ukdev.pred_file` uses for an area."""
    return area.replace("/", "_").replace(" ", "_")


def worker_cmd(stage: str, release: str, *extra, gpu: bool = True) -> list[str]:
    cmd = [NX.TABPFN_ENV_PY, "-I", "-B", str(WORKER), stage, "--release", release, "--weights-dir",
           str(NX.WEIGHTS_DIR), *extra]
    if not gpu:
        return cmd
    return [SENTINEL_PY, "-B", "-m", "sentinel.core.gpu", "--name", f"m5_tabpfn{release.replace('.', '')}",
            "--prefer", "6", "--min-free-mb", "10500", "--", *cmd]


def gpu_env() -> dict:
    import os
    env = {k: v for k, v in os.environ.items() if not k.startswith("TABPFN_TOKEN")}
    env["SENTINEL_GPUS"] = "6,7"                              # home GPUs (A8)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[v] = "4"                                          # lead CPU rule of 2026-12-08
    env["PYTHONPATH"] = str(REPO)                             # the lock helper is sentinel code; the worker runs -I
    return env


def cmd_weights(a) -> int:
    sha = guard(a)
    r = subprocess.run(worker_cmd("hash", "2.5", gpu=False), capture_output=True, text=True, cwd="/tmp")
    if r.returncode != 0:
        raise SystemExit(r.stderr[-800:])
    rec = json.loads(r.stdout.strip().splitlines()[-1])
    missing = [k for k, v in rec.items() if not v["exists"]]
    if missing:
        raise SystemExit(f"weight files not provided yet for releases {missing} (the lead provides them)")
    NX.WORK_DIR.mkdir(parents=True, exist_ok=True)
    (NX.WORK_DIR / "weights.json").write_text(json.dumps(rec, indent=1))
    log_result(workstream="bioassess", experiment=f"{EXPERIMENT}/weights", model="tabpfn_2_5+3_5",
               metric="n_weight_files", value=float(len(rec)), split="infra", n=len(rec),
               notes="TabPFN-2.5 / 3.5 weight files provided by the lead (non-commercial; comparators only, B1/B2). "
                     "sha256 recorded before any use.",
               extra={**F.pre_review_extra(sha), "files": rec,
                      "releases": {k: {kk: v for kk, v in NX.RELEASES[k].items()} for k in NX.RELEASES}})
    log("weights", json.dumps({k: v["sha256"][:16] for k, v in rec.items()}))
    return 0


def _largest_unit(dev):
    """The VRAM-test unit: the area × target with the most labelled invertebrate training rows; variant `coords`
    (the widest input set)."""
    S, best = dev.D.samples, None
    for g in dev.areas:
        tr = dev.training_ids(g)
        tr = tr[S.loc[tr, "has_inv"].to_numpy(bool)]
        for t in PRIMARY:
            n = int(np.isfinite(dev.D.Y.loc[tr, t].to_numpy(float)).sum())
            if best is None or n > best[0]:
                best = (n, g, t)
    return best


def cmd_vram_export(a) -> int:
    guard(a)
    dev = load_dev()
    TB = FV.TaxonBlocks(dev.D)
    n, g, t = _largest_unit(dev)
    tr, te = dev.training_ids(g), dev.test_ids(g)
    dev.assert_fit_ids(tr, g)
    d = NX.WORK_DIR / "vram" / a.release
    d.mkdir(parents=True, exist_ok=True)
    files = []
    for c in NX.CONTEXT_GRID:
        u = NX.unit_inputs("coords", t, dev.D, TB, tr, te, cap=c, seed=0, release=a.release)
        f = d / f"u{c}.npz"
        np.savez(f, Xtr=u["Xtr"], ytr=u["ytr"], Xte=u["Xte"], context=c)
        files.append(str(f))
        if u["parity"]["n_fit_rows"] < c:                     # every row already in: larger grid points add nothing
            break
    (d / "units.json").write_text(json.dumps({"area": g, "target": t, "variant": "coords", "n_labelled": n,
                                              "files": files}, indent=1))
    log(f"VRAM-test units: {g} / {t} / coords, {n} labelled rows, {len(files)} grid points")
    return 0


def cmd_vram(a) -> int:
    sha = guard(a)
    d = NX.WORK_DIR / "vram" / a.release
    spec = json.loads((d / "units.json").read_text())
    out = d / "vram_records.json"
    r = subprocess.run(worker_cmd("vram", a.release, "--units", ",".join(spec["files"]), "--out", str(out)),
                       env=gpu_env(), cwd="/tmp")
    if r.returncode != 0:
        raise SystemExit(f"worker exit {r.returncode}")
    rec = json.loads(out.read_text())
    ch = NX.choose_context(rec["records"], n_available=spec["n_labelled"])
    (NX.WORK_DIR / f"context_{a.release}.json").write_text(json.dumps({**ch, "unit": spec, "records": rec},
                                                                      indent=1))
    log_result(workstream="bioassess", experiment=f"{EXPERIMENT}/vram_test", model=NX.RELEASES[a.release]["prefix"],
               metric="context_rows", value=float(ch["context"] or 0), split="infra (UK design, no score)",
               notes="VRAM test on the largest UK unit (amendment §6.1); context by the pre-declared rule of "
                     "fnext.choose_context. No score was computed.",
               extra={**F.pre_review_extra(sha), "rule": ch["reason"], "passed": ch["passed"],
                      "records": rec["records"], "weights_sha256": rec["weights_sha256"]})
    log("context", a.release, json.dumps(ch))
    return 0 if ch["context"] else 4


def _context(release: str) -> int:
    f = NX.WORK_DIR / f"context_{release}.json"
    if not f.exists():
        raise SystemExit(f"no VRAM-test context for {release}: run vram-export and vram first")
    c = json.loads(f.read_text())["context"]
    if not c:
        raise SystemExit(f"no context passed the VRAM test for {release}; the lead rules")
    return int(c)


def cmd_export(a) -> int:
    sha = guard(a)
    cap = _context(a.release)
    dev = load_dev()
    TB = FV.TaxonBlocks(dev.D)
    areas = a.areas.split(",") if a.areas else dev.areas
    variants = a.variants.split(",") if a.variants else list(NX.VARIANTS)
    n = 0
    for v in variants:
        for g in areas:
            tr, te = dev.training_ids(g), dev.test_ids(g)
            dev.assert_fit_ids(tr, g)                          # -> ftrack.assert_fit_ids and the fold pool
            d = NX.WORK_DIR / "units" / a.release / v / area_tag(g)
            d.mkdir(parents=True, exist_ok=True)
            for t in PRIMARY:
                f = d / f"{t}.npz"
                if f.exists():
                    continue
                u = NX.unit_inputs(v, t, dev.D, TB, tr, te, cap=cap, seed=0, release=a.release)
                inv = tr[dev.D.samples.loc[tr, "has_inv"].to_numpy(bool)]     # independent rule count (§3.2)
                want = min(int(np.isfinite(dev.D.Y.loc[inv, t].to_numpy(float)).sum()), cap)
                if u["parity"]["n_fit_rows"] != want:          # parity log, amendment §3.2
                    raise AssertionError(f"parity: {v}/{g}/{t}: {u['parity']['n_fit_rows']} rows, rule {want}")
                np.savez(f, Xtr=u["Xtr"], ytr=u["ytr"], Xte=u["Xte"], context=cap)
                f.with_suffix(".json").write_text(json.dumps({"variant": v, "area": g, "target": t,
                                                              "test_ids": [str(i) for i in te], "parity": u["parity"],
                                                              **F.pre_review_extra(sha)}))
                n += 1
    log(f"exported {n} units at context {cap}")
    return 0


def cmd_run(a) -> int:
    guard(a)
    _context(a.release)
    r = subprocess.run(worker_cmd("run", a.release, "--units-dir", str(NX.WORK_DIR / "units" / a.release),
                                  "--max-minutes", str(a.max_minutes)), env=gpu_env(), cwd="/tmp")
    return r.returncode


def cmd_import(a) -> int:
    sha = guard(a)
    dev = load_dev()
    done = 0
    for v in NX.VARIANTS:
        name = NX.model_name(a.release, v)
        for g in dev.areas:
            d = NX.WORK_DIR / "units" / a.release / v / area_tag(g)
            out = PRED_R3 / name / "seed0" / (area_tag(g) + ".parquet")
            if out.exists() or not all((d / f"{t}.pred.npy").exists() for t in PRIMARY):
                continue
            te = dev.test_ids(g)
            P, info = pd.DataFrame(index=te), {}
            for t in PRIMARY:
                unit = json.loads((d / f"{t}.json").read_text())
                if unit["test_ids"] != [str(i) for i in te]:
                    raise AssertionError(f"{name}/{g}/{t}: test rows differ from the export")
                P[t] = np.load(d / f"{t}.pred.npy")
                info[t] = {"parity": unit["parity"], "run": json.loads((d / f"{t}.meta.json").read_text())}
            out.parent.mkdir(parents=True, exist_ok=True)
            P.to_parquet(out)
            out.with_suffix(".json").write_text(json.dumps({"model": name, "area": g, "seed": 0, "info": info,
                                                            "licence": NX.RELEASES[a.release]["licence"],
                                                            "role": "comparator only (B1/B2)",
                                                            **F.pre_review_extra(sha)}, default=str))
            done += 1
    log(f"imported {done} model × area files")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["weights", "vram-export", "vram", "export", "run", "import"])
    ap.add_argument("--release", choices=sorted(NX.RELEASES), default="2.5")
    ap.add_argument("--areas", default="")
    ap.add_argument("--variants", default="")
    ap.add_argument("--max-minutes", type=float, default=100.0)
    ap.add_argument("--codepin-sha", default="")
    a = ap.parse_args()
    return {"weights": cmd_weights, "vram-export": cmd_vram_export, "vram": cmd_vram, "export": cmd_export,
            "run": cmd_run, "import": cmd_import}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
