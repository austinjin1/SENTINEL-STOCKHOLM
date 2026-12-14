#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register an M1 round-3 code-pin entry (P3-1 of `docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part3.md`;
§13 of `docs/preregistration/sonde_round3_amendment.md`; S5 of `sonde_round3_lead_rulings.md`).

**The entry pins (sha256 per file):**
1. Every round-3 code file: the globs of `sentinel/models/sonde_r3/guard.CODE_GLOBS`, plus the round-3 scripts listed
   in `EXTRA_CODE`.
2. The data files the entry's runs read (`DATA`, with aggregate hashes for directories).
3. The dependency table: the 22 stamped round-v2 code files, the 15 executed-but-unguarded files of that stamp, and
   the shared modules the round-3 code imports.

**Outputs:**
- `docs/preregistration/sonde_round3_codepin_<NN>.md`, set 0444;
- one registry row: experiment `sonde_r3/codepin`, metric `round3_codepin`, `extra.pre_review = true`,
  `extra.code_sha256`, `extra.data_sha256`, `extra.deps_sha256`, `extra.file_sha256`.

Under P3-1 this entry is what development runs check (`guard.require_development`). The lead's review runs in
parallel, and its stamp is still needed before anything final.

    python -B scripts/data/sonde_r3_codepin.py --entry 01 --note "step-1 deviation wrapper, launcher, guard"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sentinel.core import paths  # noqa: E402
from sentinel.core.registry import log_result  # noqa: E402
from sentinel.models.sonde_r3 import guard as G  # noqa: E402

EXTRA_CODE = ["scripts/eval/sonde_step1_bootstrap_20261114.py", "scripts/data/pull_sonde_iv_round3.py",
              "scripts/data/draw_sonde_ea_split.py", "scripts/eval/sonde_d5_retro_runlog_20261208.py"]
V2_UNGUARDED = ["sentinel/models/sonde/gbm.py", "sentinel/models/sonde/features.py", "sentinel/models/sonde/common.py",
                "sentinel/models/sonde/data.py", "sentinel/models/sonde/lstm.py", "sentinel/models/sonde/runner.py",
                "sentinel/models/sonde/gpu_budget.py", "sentinel/models/sonde/chronos.py",
                "sentinel/models/baselines/sonde_baselines.py", "sentinel/data/sonde_splits.py",
                "sentinel/data/reserved.py", "sentinel/core/gpu.py", "sentinel/core/registry.py",
                "sentinel/core/paths.py", "docs/preregistration/sonde_split.json"]
SHARED = ["sentinel/core/runlog.py", "sentinel/core/manifest.py", "sentinel/data/sonde_hourly.py",
          "sentinel/data/sonde_daily.py", "sentinel/data/sources/usgs_legacy.py",
          "sentinel/models/sonde/chronos_ft.py"]
CHRONOS2_HF = paths.RUNS_ROOT / "hf_cache" / "hub" / "models--amazon--chronos-2"   # sonde.chronos.HF_CACHE
CHRONOS2_REV = "29ec3766d36d6f73f0696f85560a422f50e8498c"
DATA = {
    "sentinel_runs/sonde/v2_step1/pred_hf.npz": paths.RUNS_ROOT / "sonde" / "v2_step1" / "pred_hf.npz",
    "sentinel_runs/sonde/v2_step1/gbm_boosters/ (content aggregate)":
        paths.RUNS_ROOT / "sonde" / "v2_step1" / "gbm_boosters",
    "processed/forcings_daily/forcings_daily.parquet (gridMET; sha256)":
        paths.PROCESSED / "forcings_daily" / "forcings_daily.parquet",
    "sentinel_runs/sonde/round3/env/pip_freeze_after_pyfc.txt (sentinel_nh freeze record, R1)":
        paths.RUNS_ROOT / "sonde" / "round3" / "env" / "pip_freeze_after_pyfc.txt",
    "processed/sites/sites.parquet (site registry)": paths.PROCESSED / "sites" / "sites.parquet",
    "raw/usgs_dv/dv_series_catalog.parquet (F7 sensor identity; sha256)":
        paths.RAW / "usgs_dv" / "dv_series_catalog.parquet",
    "processed/catchment/streamcat_sites.parquet (catchment statics)":
        paths.PROCESSED / "catchment" / "streamcat_sites.parquet",
    "manifests/sonde_hourly_round3.json (round-3 snapshot, after finalize)": paths.MANIFESTS / "sonde_hourly_round3.json",
    "processed/gefs_points/MANIFEST_extract.json": paths.processed("gefs_points") / "MANIFEST_extract.json",
    # Entry 21 (entry-20 re-check, low note 1): the Chronos-2 weights that load_pipeline reads, i.e. the project HF
    # cache's only snapshot of amazon/chronos-2. These are data pins only, not Chronos-relevant pins
    # (CHRONOS_VERIFY_PINS), so the per-site files written under 1856406ea41a stay accepted.
    "hf_cache amazon/chronos-2 refs/main": CHRONOS2_HF / "refs" / "main",
    "hf_cache amazon/chronos-2 snapshot config.json": CHRONOS2_HF / "snapshots" / CHRONOS2_REV / "config.json",
    "hf_cache amazon/chronos-2 snapshot model.safetensors":
        CHRONOS2_HF / "snapshots" / CHRONOS2_REV / "model.safetensors",
    "processed/sonde_hourly_round3/site_list.json": paths.processed("sonde_hourly_round3") / "site_list.json",
    "docs/preregistration/sonde_ea_split.json": REPO / "docs" / "preregistration" / "sonde_ea_split.json",
    "sentinel_runs/sonde/round3/tier_manifests/ (D-10, train/val-role non-reserved files; aggregate)":
        paths.RUNS_ROOT / "sonde" / "round3" / "tier_manifests",
    "sentinel_runs/sonde/round3/folds.json": paths.RUNS_ROOT / "sonde" / "round3" / "folds.json",
    "docs/plans/round3/M1_comparator_table.md (declared before any result; 0444)":
        REPO / "docs" / "plans" / "round3" / "M1_comparator_table.md",
}


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


NH_SITE = Path("/home/bcheng/miniconda3/envs/sentinel_nh/lib/python3.11/site-packages")
VENDOR = Path("/home/bcheng/STOCKHOLM/vendor")
EXTERNAL = {   # third-party code that round-3 runs import from outside sentinel2 (read-only use, never edited)
    "sentinel_nh: neuralhydrology (installed package, *.py)": NH_SITE / "neuralhydrology",
    "sentinel_nh: pytorch_forecasting (installed package, *.py)": NH_SITE / "pytorch_forecasting",
    "vendor: eduardoAcunaEspinoza/Hy2DL src (*.py)": VENDOR / "eduardoAcunaEspinoza_Hy2DL" / "src",
}


def _sha_pkg(d: Path) -> str:
    """Aggregate hash of a package's *.py files (bytecode caches excluded): sha256 over 'path NUL sha256' lines."""
    lines = [f"{p.relative_to(d)}\0{_sha(p)}" for p in sorted(d.rglob("*.py")) if "__pycache__" not in p.parts]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest() + f" ({len(lines)} files)"


ENVS = {   # re-check R1: the environments a run imports from, pinned by the sha256 of their `pip freeze`
    "conda env sentinel2 (the interpreter of every M1 run)": Path("/home/bcheng/miniconda3/envs/sentinel2/bin/python"),
    "conda env sentinel_nh (neuralhydrology, pytorch_forecasting)":
        Path("/home/bcheng/miniconda3/envs/sentinel_nh/bin/python"),
}
IMPORTED = ["sentinel.models.sonde_r3.hx_data", "sentinel.models.sonde_r3.nets_hx", "sentinel.models.sonde_r3.train_hx",
            "sentinel.models.sonde_r3.sensor_mask",
            "sentinel.models.sonde_r3.gbm_hourly", "sentinel.models.sonde_r3.padron", "sentinel.models.sonde_r3.chronos_h3",
            "sentinel.models.sonde_r3.mf2lstm_ref", "sentinel.models.sonde_r3.ensemble_h3",
            "sentinel.models.sonde_r3.score_h3", "sentinel.models.sonde_r3.folds_r3", "sentinel.models.sonde_r3.templates",
            "sentinel.models.sonde_v2.prep", "sentinel.models.sonde_v2.products", "sentinel.models.sonde_v2.data_v2",
            "sentinel.models.sonde_v2.gpu_entry", "sentinel.models.sonde_v2.nets", "sentinel.models.sonde_v2.train_v2",
            "sentinel.models.sonde_v2.declared", "sentinel.models.sonde_v2.hourly", "sentinel.models.sonde_v2.nwp",
            "sentinel.models.sonde_v2.gbm_resume", "sentinel.models.sonde_v2.gbm_nwp", "sentinel.models.sonde_v2.parity",
            "sentinel.models.sonde.evaluate", "sentinel.models.sonde.chronos", "sentinel.models.sonde.chronos_ft",
            "sentinel.models.sonde.common", "sentinel.models.sonde.data", "sentinel.models.sonde.gbm",
            "sentinel.models.sonde.lstm", "sentinel.models.sonde.guard", "sentinel.models.sonde.runner",
            "sentinel.models.sonde.gpu_budget", "sentinel.core.registry", "sentinel.core.runlog", "sentinel.core.gpu",
            "sentinel.core.manifest", "sentinel.data.reserved",
            "sentinel.models.hydromet.physics"]       # imported at function level by add_derived_targets (R4b)
DRIVERS = ["scripts/train/sonde_r3_cv.py", "scripts/train/sonde_r3_rnh_equiv.py", "scripts/train/sonde_v2_step1.py"]


def executed_files() -> list[str]:
    """Repo files of every module the round-3 drivers load (review F8): import the modules they import, including the
    ones imported inside functions, and the drivers themselves, then list `sys.modules` under the repo."""
    import importlib
    import importlib.util
    for m in IMPORTED:
        importlib.import_module(m)
    for d in DRIVERS:
        spec = importlib.util.spec_from_file_location(f"_pin_{Path(d).stem}", REPO / d)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    out = set()
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if f and Path(f).resolve().is_relative_to(REPO / "sentinel"):
            out.add(str(Path(f).resolve().relative_to(REPO)))
    return sorted(out)


def _external() -> dict:
    import subprocess
    out = {k: _sha_pkg(p) for k, p in EXTERNAL.items() if p.is_dir()}
    for pkg in ("neuralhydrology", "pytorch_forecasting"):
        dist = sorted(NH_SITE.glob(f"{pkg}-*.dist-info"))
        if dist:
            out[f"sentinel_nh: {pkg} version"] = dist[-1].name.removeprefix(f"{pkg}-").removesuffix(".dist-info")
    repo = VENDOR / "eduardoAcunaEspinoza_Hy2DL"
    if (repo / ".git").exists():
        out["vendor: eduardoAcunaEspinoza/Hy2DL commit"] = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return out


def _sha_dir(d: Path) -> str:
    """Aggregate hash of a directory: sha256 over sorted 'relative path NUL sha256' lines (lock files excluded)."""
    lines = [f"{p.relative_to(d)}\0{_sha(p)}" for p in sorted(d.rglob("*")) if p.is_file() and p.name != ".lock"]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest() + f" ({len(lines)} files)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry", required=True, help="two-digit entry number, e.g. 01")
    ap.add_argument("--note", default="")
    ap.add_argument("--supersedes", default=None, help="registry row id of the entry this one supersedes")
    a = ap.parse_args()
    out = REPO / "docs" / "preregistration" / f"sonde_round3_codepin_{a.entry}.md"
    if out.exists():
        raise SystemExit(f"{out} exists; a code-pin entry is never rewritten (register a new entry number)")
    G.require_round3("code-pin entry", require_codefreeze=False)      # the protocol stamp must hold
    code_files = sorted(set(G.round3_code_files()) | set(EXTRA_CODE))
    code = {f: _sha(REPO / f) for f in code_files}
    from sentinel.models.sonde_v2 import parity
    v2 = {str(p.relative_to(REPO)): _sha(p) for p in (REPO / f for f in parity.code_files())} \
        if isinstance(parity.code_files(), (list, tuple)) else {k: v for k, v in parity.code_files().items()}
    executed = [f for f in executed_files() if f not in code]
    deps = {"v2_code_snapshot_sha256 (22 files, stamp 00643e95cffb)": parity.code_snapshot_sha256(), **v2,
            **{f: _sha(REPO / f) for f in sorted(set(V2_UNGUARDED + SHARED + executed) - set(v2))}}
    data, verify = {}, {}
    for k, p in DATA.items():
        if not p.exists():
            continue
        kind = "dir" if p.is_dir() else "file"
        rec = G.pin_record(p, kind)
        verify[str(p)] = rec
        data[k] = rec.get("sha256") or rec.get("fingerprint") or f"size {rec['size']} mtime_ns {rec['mtime_ns']}"
    for f in deps:
        if (REPO / f).is_file():
            verify[str(REPO / f)] = G.pin_record(REPO / f, "file")
    for k, d in EXTERNAL.items():
        if d.is_dir():
            verify[str(d)] = G.pin_record(d, "pkg")
    for k, py in ENVS.items():                        # R1: the exact environments, verified by the guard
        rec = G.pin_record(py, "env")
        verify[str(py)] = rec
        data[f"{k}: pip freeze sha256"] = rec["sha256"]
    lines = [f"# SENTINEL-Sonde (M1): round-3 code-pin entry {a.entry} (pre-review, P3-1)", "",
             f"Written {time.strftime('%Y-%m-%d %H:%M:%S %Z')} by `scripts/data/sonde_r3_codepin.py` (M1 workstream, "
             "AI-assisted). Registered with `extra.pre_review = true`; development runs check it through "
             "`guard.require_development`. The lead's review runs in parallel; nothing final runs before the lead "
             "stamps a code freeze (S5, P3-1 step 5).", "", f"Note: {a.note}", "",
             "## 1. Round-3 code (every file of the guard's globs, plus the listed round-3 scripts)", "",
             "| File | sha256 |", "|---|---|"]
    lines += [f"| `{f}` | `{s}` |" for f, s in code.items()]
    lines += ["", "## 2. Data read by this entry's runs", "", "| Data | sha256 |", "|---|---|"]
    lines += [f"| `{k}` | `{s}` |" for k, s in data.items()]
    lines += ["", "## 3. Dependency table (executed, not edited by round 3)", "", "| File | sha256 |", "|---|---|"]
    lines += [f"| `{k}` | `{s}` |" for k, s in deps.items()]
    ext = _external()
    lines += ["", "## 4. Third-party code run from outside `sentinel2` (imported read-only, never edited)", "",
              "| Package | sha256 / version |", "|---|---|"]
    lines += [f"| `{k}` | `{s}` |" for k, s in ext.items()]
    out.write_text("\n".join(lines) + "\n")
    out.chmod(0o444)
    fsha = _sha(out)
    row = log_result(workstream="M1-sonde", experiment=G.CODEPIN_EXPERIMENT, model=f"codepin_{a.entry}",
                     metric=G.METRIC_CODEPIN, value=float(len(code)), split="prereg",
                     notes=f"M1 round-3 code-pin entry {a.entry} (pre-review, P3-1). {a.note}",
                     artifacts=[str(out)], supersedes=a.supersedes,
                     extra={"pre_review": True, "written_by": "M1", "entry": a.entry, "file_sha256": fsha,
                            "code_sha256": code, "data_sha256": data, "deps_sha256": deps, "external_sha256": ext,
                            "verify": verify})
    print(json.dumps({"entry": a.entry, "file": str(out), "file_sha256": fsha, "registry_row": row["id"],
                      "n_code": len(code), "n_data": len(data), "n_deps": len(deps), "n_verify": len(verify),
                      "supersedes": a.supersedes}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
