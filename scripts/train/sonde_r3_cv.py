#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M1 round-3 cross-validation driver for track M1-H3.

Authority: `docs/preregistration/sonde_round3_amendment.md` §3, §4, §6, §7; `sonde_round3_lead_rulings.md`; round-3
rulings part 3, P3-1.

**Every phase:**
- calls `guard.require_development` (P3-1: the pre-review code-pin entry must cover every round-3 code file);
- runs the full CPU build before taking a card;
- takes the card through the stamped `gpu_entry.acquire_card` (home GPUs 0 and 1 via `SENTINEL_GPUS`);
- stays under 95 minutes, then exits 75 so the same command resumes;
- writes registry rows only with `extra.pre_review = true` and the code-pin entry id.

**The build:**
- `prepare_v2` over the train and val blocks (WY2008–2023, ruling RQ-1) for train+val-role sites;
- the GEFS c00 products of use "cv": perfect prog → tensor use "train"; bias-corrected (re)forecasts → "real";
- the stamped `V2Tensors` (L = 7) with the round-3 hourly inputs;
- the hourly-IV targets (`hx_data`).

**Phases:**
- `folds`: write `$SENTINEL_RUNS/sonde/round3/folds.json` once (3-fold basin-group split, seed 20261207) and a counts
  row.
- `fit --arm A --config C --fold F`: stage 1 (use "train"), then stage 2 (use "real"), resumable.
- `predict --arm A --config C --fold F`: out-of-fold forecasts with use "real". Writes `oof_<arm>_<config>.npz`:
  rows, standardised quantiles, and the target-hour climatology for the back-transform.
- `s1 --fold 1`: the stop rule S-1 (§7). SONDE-HX C1 against GBM-hourly Q19, out-of-fold, fold 1. CRPS is in
  original units after the stamped plausible-range clip.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sentinel.core import paths  # noqa: E402

RUN = paths.RUNS_ROOT / "sonde" / "round3"
EXIT_RESUME = 75
SELECT_LATEST_MIN = 60.0     # A3: the Padrón stage choice starts only within the first 60 min of a ≤ 95-min segment
T_LO_DATE, T_HI_DATE = "2007-10-01", "2023-09-30"

from sentinel.models.sonde_r3.mf2lstm_ref import CONFIGS as MF_CONFIGS, PATH_BEFORE as MF_PATH_BEFORE  # noqa: E402
from sentinel.models.sonde_r3.padron import CONFIGS as PADRON_CONFIGS  # noqa: E402
from sentinel.models.sonde_r3.padron import PATH_BEFORE as RNNED_PATH_BEFORE  # noqa: E402

# Declared configurations (amendment §3.4, §4.2, §4.3; route file for the Padrón comparator): {"model": network
# keywords, "train": HXTrainConfig overrides, "single_target": SONDE-HX's A3}.
CONFIGS = {
    "sonde_hx": {"C1": {"model": {}}, "C2": {"model": {"hidden_d": 384, "hidden_h": 192, "hidden_f": 192}},
                 "A1": {"model": {"hourly_hindcast": False}}, "A2": {"model": {"hourly_decoder": False}},
                 "A3": {"model": {}, "single_target": True}, "A4": {"model": {"use_nwp": False}}},
    "rnh_hourly": {"R1": {"model": {"head": "cmal", "hidden": 128}},
                   "R2": {"model": {"head": "quantile", "hidden": 256}}},
    "lstm_hourly": {"L1": {"model": {"hidden": 128}}, "L2": {"model": {"hidden": 256}}},
    **PADRON_CONFIGS,
    "mf_lstm_nwp": MF_CONFIGS,
}


def task_weights(hxt, fit_rows, n_max: int = 200_000, seed: int = 20261207) -> tuple:
    """§3.1(6): w_t = 1 / the pooled SD (over leads and fit rows) of each standardised hourly target, from a seeded
    sample of ≤ ``n_max`` fit rows; fixed per fold before training. A variable without values gets 1."""
    si, ti = fit_rows
    if si.size > n_max:
        sel = np.sort(np.random.default_rng(seed).choice(si.size, n_max, replace=False))
        si, ti = si[sel], ti[sel]
    yh = hxt.hourly_targets(si, ti)["yh"]                                       # (n, 5, V)
    out = []
    for j in range(yh.shape[-1]):
        v = yh[..., j][np.isfinite(yh[..., j])]
        out.append(float(1.0 / max(np.std(v), 1e-3)) if v.size > 1 else 1.0)
    return tuple(out)


def _path_for(hxt, arm: str) -> None:
    """The target's hourly path (`HXTensors.target_path`): MF-LSTM-NWP assimilates it; the Padrón RNNED (PyTorch
    Forecasting's RecurrentNetwork, review F2) reads it as its lagged-target input; every other arm draws none."""
    hxt.path_before = {"mf_lstm_nwp": MF_PATH_BEFORE, "padron_rnned": RNNED_PATH_BEFORE}.get(arm, 0)


def log(m):
    print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)


def _smoke_sets(data, hx) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smoke phase only: 60 fit, 10 early-stopping and 10 scoring sites among the train-role sites with an hourly
    table, ordered by sha256 of the site id (no value is read; nothing is scored)."""
    import hashlib
    tr = [i for i in data.site_idx(["train"]) if hx.has[i]]
    order = sorted(tr, key=lambda i: hashlib.sha256(str(data.sites[i]).encode()).hexdigest())
    return np.array(order[:60]), np.array(order[60:70]), np.array(order[70:80])


SNAPSHOT_MANIFEST = paths.MANIFESTS / "sonde_hourly_round3.json"


def snapshot_gate(g: dict, manifest: Path = SNAPSHOT_MANIFEST) -> str:
    """Review F10: folds and CV fits only after the round-3 IV snapshot is finalised. Its finalize manifest must exist
    and match the sha256 pinned by the governing code-pin entry (`g` = `guard.require_development`'s result).
    Returns that sha256."""
    if not Path(manifest).is_file():
        raise SystemExit(f"F10: the round-3 IV snapshot is not finalised ({manifest} is missing); folds and CV fits "
                         f"are refused until the pull's --phase finalize has run and a code-pin entry pins it")
    rec = (g.get("verify") or {}).get(str(manifest))
    if rec is None:
        raise SystemExit("F10: the governing code-pin entry does not pin the snapshot manifest; register a new entry")
    from sentinel.models.sonde_r3 import guard as G
    if G.pin_record(Path(manifest), "file") != rec:
        raise SystemExit("F10: the snapshot manifest differs from the pinned one")
    return rec.get("sha256", "")


def check_folds_row(fr: dict, registry_path: Path | None = None) -> str:
    """Review F10: `folds.json` must match the sha256 of the newest `sonde_r3/folds` registry row."""
    reg = registry_path or (paths.REPO_ROOT / "results" / "registry.jsonl")
    rows = [json.loads(x) for x in open(reg) if '"experiment": "sonde_r3/folds"' in x]
    if not rows:
        raise SystemExit("F10: no sonde_r3/folds registry row")
    want = (rows[-1].get("extra") or {}).get("folds_sha256")
    if want != fr.get("sha256"):
        raise SystemExit(f"F10: folds.json sha {fr.get('sha256', '')[:12]} != its registry row's {str(want)[:12]}")
    return rows[-1]["id"]


def build(fold: int | None, smoke: bool = False, g: dict | None = None):
    """CPU build; returns a dict of everything a phase needs. ``fold`` fixes the standardisation sites (its fit
    sites); None (folds phase) builds without tensors; ``smoke`` uses `_smoke_sets` instead of the folds file."""
    from sentinel.models.sonde_r3 import folds_r3, hx_data as HD
    from sentinel.models.sonde_v2 import products as P
    from sentinel.models.sonde_v2.prep import prepare_v2

    data = prepare_v2(blocks=("train", "val"), roles=("train", "val"), log=log)
    # F7 (plan D-1 / review W6): same-sensor mask on the daily min / max before any tensor or feature is built, then
    # the stamped derived quantities recomputed on the masked cube (sensor_mask.py; sensor identity: loc_web_ds)
    from sentinel.models.sonde_r3 import sensor_mask as SM
    same = SM.apply_same_sensor_mask(data, log=log)
    same["recompute"] = SM.recompute_after_mask(data, log=log)
    hdir, hrec = HD.merged_hourly_dir()
    utc = HD.utc_offsets(data.sites)
    hx = HD.load_hx_hourly(data, utc, hdir)
    out = {"data": data, "hx": hx, "hourly_dir_record": hrec, "utc": utc, "same_sensor": same}
    if fold is None and not smoke:
        return out
    if smoke:
        fr = {"sha256": "smoke"}
        fit, es, oof = _smoke_sets(data, hx)
    else:
        if g is None:
            raise SystemExit("build(fold) needs the guard result (F10)")
        snapshot_gate(g)
        fr = json.loads((RUN / "folds.json").read_text())
        check_folds_row(fr)
        f = fr["folds"][str(fold)]
        fit, es, oof = (folds_r3.indices(data, f[k]) for k in ("fit", "es", "oof"))
    prod = P.build(data, use="cv", log=log)
    ten = HD.build_v2_tensors(data, fit_sites=fit, utc=utc, hourly_dir=hdir, L=7)
    ten.set_products("train", prod.pp, stat_sites=fit)
    ten.set_products("real", prod.gefs)
    meta = HD.site_meta(data.sites)
    lat = np.where(np.isfinite(meta["lat"].to_numpy(float)), meta["lat"].to_numpy(float), 40.0)
    lon = np.where(np.isfinite(meta["lon"].to_numpy(float)), meta["lon"].to_numpy(float), -95.0)
    hxt = HD.HXTensors(ten, hx, lat, lon, utc)
    hxt.set_raw_product("train", prod.pp)
    hxt.set_raw_product("real", prod.gefs)
    d = data.cube.dates
    t_lo = int(np.searchsorted(d, pd.Timestamp(T_LO_DATE)))
    t_hi = int(np.searchsorted(d, pd.Timestamp(T_HI_DATE), side="right")) - 1
    out.update({"prod": prod, "ten": ten, "hxt": hxt, "fit": fit, "es": es, "oof": oof, "folds_sha256": fr["sha256"],
                "rows": {k: hxt.train_rows(v, t_lo, t_hi) for k, v in (("fit", fit), ("es", es), ("oof", oof))}})
    out["floor_info"] = hxt.set_scale_floor(out["rows"]["fit"])            # F1: in-fold, from the fit rows only
    log("[build] hourly scale floors (F1): " + json.dumps({v: {k: d[k] for k in ("floor", "n_sites_floored",
        "max_abs_z_before", "max_abs_z_after")} for v, d in out["floor_info"]["per_variable"].items()}, default=str))
    log(f"[build] fold {fold}: rows fit {out['rows']['fit'][0].size}, es {out['rows']['es'][0].size}, "
        f"oof {out['rows']['oof'][0].size}; hourly sites {hx.info['n_sites_hourly']}")
    return out


SMOKE_ARMS = [("sonde_hx", "C1", None), ("sonde_hx", "C2", None), ("sonde_hx", "A1", None), ("sonde_hx", "A2", None),
              ("sonde_hx", "A3", 0), ("sonde_hx", "A4", None), ("rnh_hourly", "R1", 0), ("rnh_hourly", "R2", 0),
              ("lstm_hourly", "L1", 0), ("lstm_hourly", "L2", 0), ("padron_tft", "P1", 0), ("padron_tft", "P2", 0),
              ("padron_rnned", "P1", 0), ("padron_rnned", "P2", 0), ("mf_lstm_nwp", "M1", 0),
              ("mf_lstm_nwp", "M2", 0)]


def phase_smoke(steps: int = 20, only: list[str] | None = None) -> int:
    """GPU smoke of every network arm on real batches of `_smoke_sets`: ``steps`` training steps at the arm's own
    batch size, then a 512-row prediction. Records parameters, seconds per step and peak VRAM (§8: "VRAM is
    measured in the smoke run"). Produces no score and no registry row."""
    import shutil

    import torch

    from sentinel.models.sonde_r3 import guard, train_hx as TR
    from sentinel.models.sonde_v2 import gpu_entry as GE
    g = guard.require_development("GPU smoke")
    b = build(None, smoke=True)
    GE.acquire_card("sonde_r3_smoke", prefer=0, log=log)
    rows = {}
    for arm, config, target in SMOKE_ARMS:
        if only and f"{arm}/{config}" not in only:
            continue
        cfg = _cfg(arm, config, 0, target)
        _path_for(b["hxt"], arm)
        if len(cfg.targets) > 1:
            cfg.task_weights = task_weights(b["hxt"], b["rows"]["fit"])
        cfg.epoch_rows, cfg.max_epochs, cfg.es_max_samples = cfg.batch * steps, 1, 512
        ck = RUN / "smoke" / f"{arm}_{config}"
        shutil.rmtree(ck, ignore_errors=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        try:
            r = TR.train(cfg, b["hxt"], b["rows"]["fit"], b["rows"]["es"], ck, use="train", device="cuda",
                         max_minutes=30, stage=1, log=log)
        except torch.OutOfMemoryError as e:
            rows[f"{arm}/{config}"] = {"status": "out_of_memory", "batch": cfg.batch,
                                       "peak_vram_mib": int(torch.cuda.max_memory_allocated() / 2 ** 20),
                                       "error": str(e)[:240]}
            log(f"[smoke] {arm}/{config}: {json.dumps(rows[f'{arm}/{config}'])}")
            continue
        t_fit = time.time() - t
        si, ti = (x[:512] for x in b["rows"]["oof"])
        t = time.time()
        p = TR.predict(cfg, b["hxt"], ck, si, ti, use="real", device="cuda")
        model = TR.build_model(cfg, b["hxt"].batch(si[:2], ti[:2], "train"), b["ten"].st.n_huc)
        rows[f"{arm}/{config}"] = {
            "params": int(sum(x.numel() for x in model.parameters())), "batch": cfg.batch, "steps": steps,
            "s_per_step_incl_es": round(t_fit / steps, 3), "predict_s_per_1000_rows": round((time.time() - t) / max(si.size, 1) * 1000, 2),
            "peak_vram_mib": int(torch.cuda.max_memory_allocated() / 2 ** 20), "status": r["status"],
            "finite_output": bool(np.isfinite(p["qh"] if "qh" in p else p["point"]).all()),
            "output": "quantiles" if "qh" in p else "point (S2-2)"}
        log(f"[smoke] {arm}/{config}: {json.dumps(rows[f'{arm}/{config}'])}")
    out = {"rows": rows, "codepin_row": g["codepin_row"], "n_sites": {k: int(len(b[k])) for k in ("fit", "es", "oof")},
           "n_rows": {k: int(v[0].size) for k, v in b["rows"].items()}}
    name = "SMOKE.json" if not only else f"SMOKE_{time.strftime('%Y%m%dT%H%M%S')}.json"
    (RUN / "smoke" / name).write_text(json.dumps(out, indent=1))
    return 0


def parity(b: dict, fold: int, arm: str, config: str, **extra) -> dict:
    """Append one record to ``fold<F>/parity.jsonl`` (amendment §2.8: each model's row hashes, input hashes,
    configuration and GPU time; differences between arms are listed from this file)."""
    import datetime as dt

    from sentinel.models.sonde_v2.products import sha256_array
    rec = {"utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "fold": int(fold), "arm": arm,
           "config": config,
           "rows_sha256": {k: sha256_array(np.stack([np.asarray(v[0], np.int64), np.asarray(v[1], np.int64)]))
                           for k, v in b["rows"].items()},
           "n_rows": {k: int(v[0].size) for k, v in b["rows"].items()},
           "inputs_sha256": {"pp": b["prod"].info.get("pp_sha256"), "gefs_bc": b["prod"].info.get("gefs_bc_sha256"),
                             "folds": b["folds_sha256"], "hourly_listing": b["hourly_dir_record"].get("listing_sha256"),
                             "same_sensor_mask": hashlib.sha256(json.dumps(b.get("same_sensor"), sort_keys=True,
                                                                           default=str).encode()).hexdigest()},
           "hourly_scale_floor": b.get("floor_info"),
           **extra}
    d = RUN / f"fold{fold}"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "parity.jsonl", "a") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")
    return rec


def build_sites() -> dict:
    """Entry 18: the fold-free build for Chronos-2 zero-shot. It includes the stamped daily data with the F7 mask, the
    hourly tables of every completed site, the archived GEFS c00 product (raw, for the §5.3 forcing), the observed
    weather and the site coordinates. There are NO folds, NO tensors and NO fitted statistic, so nothing fold-derived
    can enter an input."""
    from types import SimpleNamespace

    from sentinel.models.sonde_r3 import hx_data as HD
    from sentinel.models.sonde_r3 import sensor_mask as SM
    from sentinel.models.sonde_v2 import products as P
    from sentinel.models.sonde_v2.prep import prepare_v2
    data = prepare_v2(blocks=("train", "val"), roles=("train", "val"), log=log)
    same = SM.apply_same_sensor_mask(data, log=log)
    same["recompute"] = SM.recompute_after_mask(data, log=log)
    hdir, hrec = HD.merged_hourly_dir()
    utc = HD.utc_offsets(data.sites)
    hx = HD.load_hx_hourly(data, utc, hdir)
    prod = P.build(data, use="cv", log=log)
    meta = HD.site_meta(data.sites)
    lat = np.where(np.isfinite(meta["lat"].to_numpy(float)), meta["lat"].to_numpy(float), 40.0)
    lon = np.where(np.isfinite(meta["lon"].to_numpy(float)), meta["lon"].to_numpy(float), -95.0)
    hxt = HD.HXTensors(SimpleNamespace(data=data), hx, lat, lon, utc)
    hxt.set_raw_product("real", prod.gefs)
    d = data.cube.dates
    t_lo = int(np.searchsorted(d, pd.Timestamp(T_LO_DATE)))
    t_hi = int(np.searchsorted(d, pd.Timestamp(T_HI_DATE), side="right")) - 1
    return {"data": data, "hx": hx, "hxt": hxt, "prod": prod, "utc": utc, "hourly_dir_record": hrec,
            "same_sensor": same, "t_lo": t_lo, "t_hi": t_hi, "hourly_dir": hdir}


def pool_sites(data, hx) -> np.ndarray:
    """The CV pool by the folds' own rule (`folds_r3`): train- and val-role sites that have an hourly table."""
    from sentinel.models.sonde_r3 import folds_r3
    pool = data.site_idx(list(folds_r3.ROLES))
    return pool[np.asarray(hx.has)[pool]]


def phase_chronos_sites(mode: str, target: int, max_minutes: float = 95.0) -> int:
    """Entry 18: Chronos-2 zero-shot on every scorable row of each completed pool site (all its rows, WY2008-2023),
    one file per site under ``chronos_sites/<mode>_t<target>/``. There is no fold, no fit and no fitted statistic.
    A site file is the checkpoint: the phase stops starting sites after ``max_minutes`` - 10 and exits 75, and the
    same command resumes."""
    from sentinel.models.sonde.chronos import load_pipeline
    from sentinel.models.sonde_r3 import chronos_h3 as CH, guard
    from sentinel.models.sonde_v2 import gpu_entry as GE
    g = guard.require_development(f"chronos_sites {mode}/target {target}")
    t0 = time.time()
    b = build_sites()
    out = RUN / "chronos_sites" / f"{mode}_t{target}"
    out.mkdir(parents=True, exist_ok=True)
    sites = np.asarray(b["data"].sites)
    todo = [s for s in pool_sites(b["data"], b["hx"]) if not (out / f"{sites[s]}.npz").exists()]
    log(f"[chronos_sites] {mode} t{target}: {len(todo)} sites to do")
    if not todo:
        return 0
    GE.acquire_card(f"sonde_r3_chronos_sites_{mode}_t{target}", prefer=6, log=log)
    t_gpu = time.time()
    pipe = load_pipeline(device="cuda")
    n_rows, n_sites = 0, 0
    for s in todo:
        if (time.time() - t0) / 60 > max_minutes - 10:
            log(f"[chronos_sites] budget: {n_sites} sites, {n_rows} rows this segment; resume with the same command")
            _chronos_cost(out, mode, target, n_sites, n_rows, time.time() - t_gpu, g)
            return EXIT_RESUME
        si, ti = b["hxt"].train_rows(np.array([s]), b["t_lo"], b["t_hi"])
        q = CH.predict(pipe, b["hxt"], si, ti, target, mode, use="real") if si.size else np.zeros((0, 5, 19))
        ym = b["hxt"].hourly_targets_raw(si, ti)
        hp = (Path(b["hourly_dir"]) / f"{sites[s]}.parquet").resolve()      # A2: the site's hourly input
        tmp = out / f"{sites[s]}.tmp.npz"
        np.savez_compressed(tmp, si=si, ti=ti, site=str(sites[s]), dates=np.asarray(b["data"].cube.dates[ti]),
                            qm=q[:, :, None, :].astype(np.float32), ym=ym, targets=np.asarray([target]), mode=mode,
                            codepin_row=g["codepin_row"], hourly_sha256=guard.pin_record(hp, "file")["sha256"],
                            hourly_file=str(hp))
        tmp.rename(out / f"{sites[s]}.npz")
        n_rows, n_sites = n_rows + si.size, n_sites + 1
    _chronos_cost(out, mode, target, n_sites, n_rows, time.time() - t_gpu, g)
    log(f"[chronos_sites] {mode} t{target}: done ({n_sites} sites, {n_rows} rows this segment)")
    return 0


def _chronos_cost(out: Path, mode: str, target: int, n_sites: int, n_rows: int, gpu_s: float, g: dict) -> None:
    """Append this segment's GPU time and throughput (S-4 accounting; the first segment measures the cost)."""
    import datetime as dt
    rec = {"utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "mode": mode, "target": int(target),
           "n_sites": n_sites, "n_rows": n_rows, "gpu_minutes": round(gpu_s / 60, 2),
           "rows_per_gpu_second": round(n_rows / max(gpu_s, 1e-9), 2), "codepin_row": g["codepin_row"]}
    with open(out / "segments.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")


# A2 (entry-19 verify). Which per-site Chronos files an assembly accepts.
# - Rows: the governing code-pin row, or a row whose Chronos-relevant pins equal it.
# - The pins are every repo module on the per-site path:
#   - the round-3 modules, from code_sha256;
#   - the shared and stamped round-v2 modules, from deps_sha256. Module-level imports are computed by the test;
#     hydromet.physics is imported inside prepare_v2.
#   - the inputs other than the hourly files, and the interpreter's packages, from verify.
# - The driver is not among them. Its per-site loop changes in this entry only by recording the hourly sha.
CHRONOS_LEGACY_ROWS = ("1856406ea41a",)    # entries 18+19 (stamped c94ca0ae6bad): files without the hourly sha
CHRONOS_CODE_PINS = ("sentinel/models/sonde_r3/__init__.py", "sentinel/models/sonde_r3/chronos_h3.py",
                     "sentinel/models/sonde_r3/hx_data.py", "sentinel/models/sonde_r3/sensor_mask.py",
                     "sentinel/models/sonde_r3/templates.py")
CHRONOS_DEP_PINS = ("sentinel/__init__.py", "sentinel/core/__init__.py", "sentinel/core/paths.py",
                    "sentinel/data/__init__.py", "sentinel/data/reserved.py", "sentinel/data/sonde_splits.py",
                    "sentinel/data/sources/__init__.py", "sentinel/data/sources/usgs_legacy.py",
                    "sentinel/eval/__init__.py", "sentinel/eval/splits.py", "sentinel/models/__init__.py",
                    "sentinel/models/baselines/__init__.py", "sentinel/models/baselines/sonde_baselines.py",
                    "sentinel/models/hydromet/__init__.py", "sentinel/models/hydromet/physics.py",
                    "sentinel/models/sonde/__init__.py", "sentinel/models/sonde/chronos.py",
                    "sentinel/models/sonde/common.py", "sentinel/models/sonde/data.py",
                    "sentinel/models/sonde/guard.py", "sentinel/models/sonde/lstm.py",
                    "sentinel/models/sonde_v2/__init__.py",
                    "sentinel/models/sonde_v2/data_v2.py", "sentinel/models/sonde_v2/hourly.py",
                    "sentinel/models/sonde_v2/nwp.py", "sentinel/models/sonde_v2/prep.py",
                    "sentinel/models/sonde_v2/products.py")
CHRONOS_VERIFY_PINS = (str(paths.PROCESSED / "gefs_points" / "MANIFEST_extract.json"),
                       str(paths.PROCESSED / "sites" / "sites.parquet"),
                       str(paths.RAW / "usgs_dv" / "dv_series_catalog.parquet"),
                       str(paths.PROCESSED / "forcings_daily" / "forcings_daily.parquet"),
                       str(paths.RUNS_ROOT / "sonde" / "round3" / "tier_manifests"),
                       "/home/bcheng/miniconda3/envs/sentinel2/bin/python")
TIER_MANIFESTS = paths.RUNS_ROOT / "sonde" / "round3" / "tier_manifests"


def chronos_rows_ok(g: dict, registry_path: Path | None = None):
    """A2: returns ok(row) -> (bool, reason). A row passes if it is the governing code-pin row, or if it is a
    registered code-pin row whose Chronos-relevant pins all equal the governing row's. A pin missing in either row
    fails."""
    from sentinel.models.sonde_r3 import guard as G
    rows = {r["id"]: r for r in G._codepin_rows(registry_path)}

    def pins(r):
        ex = r.get("extra") or {}
        code, deps, ver = ex.get("code_sha256") or {}, ex.get("deps_sha256") or {}, ex.get("verify") or {}
        return {**{k: code.get(k) for k in CHRONOS_CODE_PINS}, **{k: deps.get(k) for k in CHRONOS_DEP_PINS},
                **{k: ver.get(k) for k in CHRONOS_VERIFY_PINS}}

    gov = rows.get(g["codepin_row"])

    def ok(row: str):
        if row == g["codepin_row"]:
            return True, ""
        if row not in rows or gov is None:
            return False, "not a registered code-pin row"
        a, b = pins(rows[row]), pins(gov)
        diff = [k for k in a if a[k] is None or a[k] != b[k]]
        return (not diff), ("Chronos-relevant pins differ: " + ", ".join(diff[:3]) if diff else "")
    return ok


def hourly_expected(snapshot: Path | None = None, tier_dir: Path | None = None) -> dict:
    """A2: site id -> (sha256, path) of its hourly parquet, from the finalised round-3 snapshot manifest and the
    D-10 manifest of the older hourly tier. A site in both keeps the older tier's file: `merged_hourly_dir` takes
    the first tier that holds it."""
    snapshot = Path(snapshot or SNAPSHOT_MANIFEST)
    tier_dir = Path(tier_dir or TIER_MANIFESTS)
    exp = {}
    for r in json.loads(snapshot.read_text())["files"]:
        f = Path(r["path"])
        if f.parent.name == "sites" and f.suffix == ".parquet":
            exp[f.stem] = (r["sha256"], str(f))
    tm = sorted(tier_dir.glob("manifest_sonde_hourly__*.json"))
    if len(tm) != 1:
        raise SystemExit(f"A2: expected one D-10 manifest of the older hourly tier in {tier_dir}, found {len(tm)}")
    t = json.loads(tm[0].read_text())
    for rel, sha in t["files"].items():
        f = Path(t["resolved"]) / rel
        if f.parent.name == "sites" and f.suffix == ".parquet":
            exp[f.stem] = (sha, str(f))
    return exp


def check_site_file(z, path: Path, sid: str, s_idx: int, mode: str, target: int, rows_ok, expected: dict,
                    hourly_dir: Path) -> list:
    """A2: every reason to reject one per-site Chronos file (an empty list accepts it).
    - A file that records its hourly sha256 must match the finalised manifest.
    - A file written before that (no sha, a legacy row) follows the mtime-and-manifest rule. The site's hourly
      parquet must be the manifest's file and have the manifest's sha256, and it must be no newer than the site file.
      The IV pull writes a built site once, atomically."""
    from sentinel.models.sonde_r3 import guard as G
    bad = []
    if str(z["site"]) != sid or Path(path).stem != sid:
        bad.append(f"site {z['site']!s} in {Path(path).name}")
    if str(z["mode"]) != mode:
        bad.append(f"mode {z['mode']!s}")
    if [int(x) for x in np.atleast_1d(z["targets"])] != [int(target)]:
        bad.append(f"targets {[int(x) for x in np.atleast_1d(z['targets'])]}")
    row = str(z["codepin_row"])
    good, why = rows_ok(row)
    if not good:
        bad.append(f"code-pin row {row}: {why}")
    si, ti = np.asarray(z["si"], np.int64), np.asarray(z["ti"], np.int64)
    if (si != s_idx).any():
        bad.append(f"{int((si != s_idx).sum())} rows carry another site's index")
    if np.unique(np.stack([si, ti]), axis=1).shape[1] != si.size:
        bad.append("duplicate (si, ti) rows")
    want = expected.get(sid)
    if want is None:
        bad.append("site not in the finalised hourly manifests")
    elif "hourly_sha256" in z.files:
        if str(z["hourly_sha256"]) != want[0]:
            bad.append("its hourly sha256 differs from the finalised manifest")
    elif row not in CHRONOS_LEGACY_ROWS:
        bad.append("no hourly sha256 and not a legacy row")
    else:
        f = (Path(hourly_dir) / f"{sid}.parquet").resolve()
        if str(f) != want[1] or G.pin_record(f, "file")["sha256"] != want[0]:
            bad.append("legacy file: the site's hourly parquet is not the finalised one")
        elif f.stat().st_mtime > Path(path).stat().st_mtime:
            bad.append("legacy file: the site's hourly parquet is newer than the site file")
    return bad


def assemble_oof(files: dict, sites: np.ndarray, oof_si: np.ndarray, oof_ti: np.ndarray, *, mode: str, target: int,
                 rows_ok, expected: dict, hourly_dir: Path) -> dict:
    """Entry 18 (c), hardened by A2. The fold's out-of-fold Chronos file is EXACTLY the per-site files filtered to the
    fold. ``files`` maps a site id to its per-site file.
    - Every file must pass `check_site_file`; every rejection is listed in one error.
    - Every out-of-fold row must be in its site's file.
    - Every row of those files must be an out-of-fold row, in the fold's row order, and filled once.
    Otherwise this raises."""
    pos = {(int(s), int(t)): i for i, (s, t) in enumerate(zip(oof_si, oof_ti))}
    qm = ym = None
    filled = np.zeros(oof_si.size, bool)
    rejected, rows, legacy, hsha = {}, set(), 0, {}
    for sid in np.unique(sites[oof_si]):
        f = Path(files[str(sid)])
        z = np.load(f)
        bad = check_site_file(z, f, str(sid), int(np.flatnonzero(sites == sid)[0]), mode, target, rows_ok, expected,
                              hourly_dir)
        if bad:
            rejected[str(sid)] = bad
            continue
        rows.add(str(z["codepin_row"]))
        legacy += "hourly_sha256" not in z.files
        hsha[str(sid)] = expected[str(sid)][0]
        if qm is None:
            qm = np.full((oof_si.size,) + z["qm"].shape[1:], np.nan, np.float32)
            ym = np.full((oof_si.size,) + z["ym"].shape[1:], np.nan, np.float32)
        idx = np.array([pos.get((int(s), int(t)), -1) for s, t in zip(z["si"], z["ti"])], dtype=np.int64)
        if (idx < 0).any():
            raise RuntimeError(f"{sid}: per-site rows that are not out-of-fold rows")
        if filled[idx].any():
            raise RuntimeError(f"{sid}: out-of-fold rows filled twice")
        qm[idx], ym[idx] = z["qm"], z["ym"]
        filled[idx] = True
    if rejected:
        raise RuntimeError(f"A2: {len(rejected)} per-site Chronos files rejected: "
                           + "; ".join(f"{k}: {', '.join(v)}" for k, v in list(rejected.items())[:6]))
    if not filled.all():
        raise RuntimeError(f"per-site files cover {int(filled.sum())} of {oof_si.size} out-of-fold rows")
    return {"si": oof_si, "ti": oof_ti, "qm": qm, "ym": ym, "sites": sites[oof_si].astype(str),
            "codepin_rows": sorted(rows), "n_legacy_files": int(legacy), "hourly_sha256": hsha}


def chronos_gpu_minutes(src: Path) -> dict:
    """A1: a combo's GPU minutes.
    - segments.jsonl: the driver's own segment records.
    - segments_capped.jsonl: the chain's records of the segments it stopped at the 1-h cap.
    The per-site files serve all three folds, so this is the combo's total. It is shared by the folds; count it once
    for S-4."""
    out = {}
    for name in ("segments.jsonl", "segments_capped.jsonl"):
        f = Path(src) / name
        recs = [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []
        out[name] = {"n_segments": len(recs), "gpu_minutes": round(sum(float(r["gpu_minutes"]) for r in recs), 2)}
    out["total_gpu_minutes"] = round(out["segments.jsonl"]["gpu_minutes"]
                                     + out["segments_capped.jsonl"]["gpu_minutes"], 2)
    out["shared_across_folds"] = True
    return out


def phase_folds() -> int:
    from sentinel.core.registry import log_result
    from sentinel.models.sonde_r3 import folds_r3, guard
    g = guard.require_development("round-3 folds")
    p = RUN / "folds.json"
    if p.exists():
        raise SystemExit(f"{p} exists; the folds are written once")
    snap_sha = snapshot_gate(g)                                  # F10: the IV pull is finalised and pinned
    b = build(None)
    rec = folds_r3.make_folds(b["data"], b["hx"].has)
    tm = RUN / "tier_manifests"
    d10 = {q.name: json.loads(q.read_text())["aggregate_sha256"] for q in sorted(tm.glob("manifest_*.json"))}
    rec.update({"hourly_dir_record": b["hourly_dir_record"], "codepin_row": g["codepin_row"],
                "snapshot_manifest_sha256": snap_sha, "d10_tier_manifest_aggregates": d10,
                "same_sensor_mask": b["same_sensor"]})
    RUN.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1))
    p.chmod(0o444)
    log_result(workstream="M1-sonde", experiment="sonde_r3/folds", model="folds_r3", metric="n_pool_sites",
               value=float(rec["n_pool_sites"]), split="train+val roles (counts only)", n=rec["n_pool_groups"],
               notes="M1-H3 3-fold basin-group split (amendment §6), seed 20261207; counts only",
               extra={"pre_review": True, "codepin_row": g["codepin_row"], "folds_sha256": rec["sha256"],
                      "codepin_file_sha256": g["codepin_file_sha256"], "snapshot_manifest_sha256": snap_sha,
                      "same_sensor_mask": b["same_sensor"],
                      "per_fold": {f: {k: len(v[k]) for k in ("fit", "es", "oof")} | {"groups": v["n_groups"]}
                                   for f, v in rec["folds"].items()}})
    log(f"[folds] written {p} sha {rec['sha256'][:12]}")
    return 0


def _cfg(arm, config, seed=0, target=None):
    """The declared configuration: SONDE-HX is multi-task except A3; every other arm (and A3) is single-target and
    needs ``--target`` (an index into HX_VARS)."""
    from sentinel.models.sonde_r3 import train_hx as TR
    from sentinel.models.sonde_r3.hx_data import HX_VARS
    spec = CONFIGS[arm][config]
    multi = arm == "sonde_hx" and not spec.get("single_target", False)
    if not multi and target is None:
        raise SystemExit(f"{arm}/{config} is single-target: pass --target (index into HX_VARS)")
    if multi and target is not None:
        raise SystemExit(f"{arm}/{config} is multi-task: no --target")
    targets = tuple(range(len(HX_VARS))) if multi else (int(target),)
    if arm == "padron_tft" and HX_VARS[targets[0]] != "temp_c_mean":         # rulings 04 S4-2
        raise SystemExit(f"padron_tft on {HX_VARS[targets[0]]}: not compared, reason: cost; the published TFT is a "
                         f"stream-temperature method (rulings 04 S4-2)")
    return TR.HXTrainConfig(arm=arm, config=config, seed=seed, model_kw=dict(spec.get("model", {})),
                            targets=targets, **spec.get("train", {}))


def exit_resume(b: dict, fold: int, arm: str, config: str, seed: int, targets: list, t_gpu: float, g: dict,
                status: str) -> int:
    """Every exit 75 of a fit writes its GPU-minutes parity record (S-4 is counted from the parity log), then
    returns EXIT_RESUME."""
    parity(b, fold, arm, config, phase="fit", status=status, seed=seed, targets=list(targets),
           gpu_minutes=round((time.time() - t_gpu) / 60, 2), codepin_row=g["codepin_row"])
    return EXIT_RESUME


def phase_fit(arm: str, config: str, fold: int, target: int | None, seed: int) -> int:
    from sentinel.core.registry import log_result
    from sentinel.models.sonde_r3 import guard, train_hx as TR
    from sentinel.models.sonde_v2 import gpu_entry as GE
    g = guard.require_development(f"fit {arm}/{config}/fold {fold}")
    t0 = time.time()
    b = build(fold, g=g)
    cfg = _cfg(arm, config, seed, target)
    _path_for(b["hxt"], arm)
    marker = RUN / f"fold{fold}" / f"{arm}_{config}_s{seed}.scale_floor_row.json"
    if len(cfg.targets) > 1:                                    # SONDE-HX multi-task loss weights (§3.1(6))
        cfg.task_weights = task_weights(b["hxt"], b["rows"]["fit"])
        log(f"[fit] task weights {dict(zip(cfg.targets, (round(w, 4) for w in cfg.task_weights)))}")
    if len(cfg.targets) > 1 and not marker.exists():            # R5d: once per fold, configuration and seed
        row = log_result(workstream="M1-sonde", experiment="sonde_r3/scale_floor", model=f"fold{fold}", metric="n_variables",
                   value=float(len(b["floor_info"]["per_variable"])), split=f"cv fold {fold} fit rows (counts only)",
                   notes="F1 hourly scale floor per variable (lead default rule) and the resulting §3.1(6) task "
                         "weights; counts, floors and |z| maxima only",
                   extra={"pre_review": True, "codepin_row": g["codepin_row"], "floor_info": b["floor_info"],
                          "task_weights": dict(zip([str(t) for t in cfg.targets], cfg.task_weights)),
                          "config": config, "seed": seed})
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({"row": row["id"]}))
    tag = f"{arm}_{config}" + (f"_t{target}" if target is not None else "") + f"_s{seed}"
    ck = RUN / f"fold{fold}" / tag
    GE.acquire_card(f"sonde_r3_{tag}_f{fold}", prefer=0 if fold % 2 else 1, log=log)
    t_gpu = time.time()
    left = 95.0 - (time.time() - t0) / 60
    r1 = TR.train(cfg, b["hxt"], b["rows"]["fit"], b["rows"]["es"], ck / "stage1", use="train", device="cuda",
                  max_minutes=left, stage=1, log=log)
    if r1["status"] != "done":
        return exit_resume(b, fold, arm, config, seed, cfg.targets, t_gpu, g, "budget")
    left = 95.0 - (time.time() - t0) / 60
    r2 = TR.train(cfg, b["hxt"], b["rows"]["fit"], b["rows"]["es"], ck / "stage2", use="real", device="cuda",
                  max_minutes=left, stage=2, init_from=ck / "stage1" / "best.pt", log=log)
    if r2["status"] != "done":
        return exit_resume(b, fold, arm, config, seed, cfg.targets, t_gpu, g, "budget")
    choice = None
    if arm.startswith("padron") and (time.time() - t0) / 60 > SELECT_LATEST_MIN:
        # entry-12 re-check A3: the stage choice must fit the job's budget. It runs at the start of the next segment
        # (both stages are DONE, so that segment goes straight to it), keeping every job under 2 h.
        log(f"[S3-2] {(time.time() - t0) / 60:.0f} min used; the stage choice runs in the next segment (exit 75)")
        return exit_resume(b, fold, arm, config, seed, cfg.targets, t_gpu, g, "budget_before_stage_choice")
    if arm.startswith("padron"):          # rulings 03 S3-2: the better of stage 1 (the paper's recipe) and stage 2
        import shutil
        choice = TR.select_stage(cfg, b["hxt"], b["rows"]["es"], {"stage1": ck / "stage1" / "best.pt",
                                                                   "stage2": ck / "stage2" / "best.pt"},
                                 use="real", device="cuda", log=log)
        (ck / "final").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(choice["path"], ck / "final" / "best.pt")
    parity(b, fold, arm, config, phase="fit", status="done", seed=seed, targets=list(cfg.targets),
           config_full=asdict(cfg), gpu_minutes=round((time.time() - t_gpu) / 60, 2), codepin_row=g["codepin_row"],
           stage1_epochs=r1.get("epochs"), stage2_epochs=r2.get("epochs"), stage_choice=choice)
    (ck / "FIT_DONE.json").write_text(json.dumps({"codepin_row": g["codepin_row"], "pre_review": True,
                                                  "folds_sha256": b["folds_sha256"],
                                                  "pp_sha256": b["prod"].info["pp_sha256"],
                                                  "stage1_best": r1["best"], "stage2_best": r2["best"],
                                                  "stage_choice": choice}, indent=1))
    return 0


def phase_predict(arm: str, config: str, fold: int, target: int | None, seed: int) -> int:
    from sentinel.models.sonde_r3 import guard, train_hx as TR
    from sentinel.models.sonde_v2 import gpu_entry as GE
    g = guard.require_development(f"predict {arm}/{config}/fold {fold}")
    b = build(fold, g=g)
    cfg = _cfg(arm, config, seed, target)
    _path_for(b["hxt"], arm)
    tag = f"{arm}_{config}" + (f"_t{target}" if target is not None else "") + f"_s{seed}"
    ck = RUN / f"fold{fold}" / tag
    if not (ck / "FIT_DONE.json").exists():
        raise SystemExit(f"{tag}: not fitted")
    GE.acquire_card(f"sonde_r3_pred_{tag}_f{fold}", prefer=0 if fold % 2 else 1, log=log)
    si, ti = b["rows"]["oof"]
    tg0 = b["hxt"].hourly_targets(si, ti)
    if arm.startswith("padron"):                     # rulings 02 S2-3: predict only the scored rows
        keep = np.isfinite(tg0["yh"][..., list(cfg.targets)]).any(axis=(1, 2))
        si, ti = si[keep], ti[keep]
    final = ck / "final" if arm.startswith("padron") else ck / "stage2"      # S3-2: the chosen stage (Padrón)
    if not (final / "best.pt").exists():
        raise SystemExit(f"{tag}: no {final.name}/best.pt")
    p = TR.predict(cfg, b["hxt"], final, si, ti, use="real", device="cuda")
    tg = b["hxt"].hourly_targets(si, ti)
    ym = np.where(np.isfinite(tg["yh"]), tg["yh_cm"] + tg["yh_cs"] * tg["yh"], np.nan).astype(np.float32)
    common = dict(si=si, ti=ti, ym=ym, cm=tg["yh_cm"], cs=tg["yh_cs"],
                  sites=np.asarray(b["data"].sites)[si].astype(str), targets=np.asarray(cfg.targets),
                  folds_sha256=b["folds_sha256"], codepin_row=g["codepin_row"])
    if "point" in p:                                 # point-only arm (Padrón RNNED; rulings 02 S2-2)
        pm = tg["yh_cm"][..., list(cfg.targets)] + tg["yh_cs"][..., list(cfg.targets)] * p["point"]
        np.savez_compressed(ck / f"oof_{tag}.npz", point=p["point"], pm=pm.astype(np.float32), point_only=True,
                            **common)
        n_ok = int(np.isfinite(p["point"]).all(axis=(1, 2)).sum())
    else:
        qm = tg["yh_cm"][..., list(cfg.targets), None] + tg["yh_cs"][..., list(cfg.targets), None] * p["qh"]
        np.savez_compressed(ck / f"oof_{tag}.npz", qh=p["qh"], qm=qm.astype(np.float32), point_only=False, **common)
        n_ok = int(np.isfinite(p["qh"]).all(axis=(1, 2, 3)).sum())
    parity(b, fold, arm, config, phase="predict", seed=seed, targets=list(cfg.targets), codepin_row=g["codepin_row"],
           n_oof_with_forecast=n_ok, point_only="point" in p)
    log(f"[predict] {tag}: {si.size} out-of-fold rows")
    return 0


def _oof_var(spec, v: str) -> dict:
    """One variable's out-of-fold forecasts from a multi-target file (Path) or per-variable files ({var: Path}).
    A point-only file (Padrón RNNED) carries ``pm`` (n, 5) instead of quantiles."""
    from sentinel.models.sonde_r3 import hx_data as HD
    z = np.load(spec[v] if isinstance(spec, dict) else spec)
    j = list(z["targets"]).index(HD.HX_VARS.index(v))
    point_only = bool(z["point_only"]) if "point_only" in z.files else False
    out = {"si": z["si"], "ti": z["ti"], "sites": z["sites"], "ym": z["ym"][:, :, HD.HX_VARS.index(v)],
           "point_only": point_only}
    if point_only:
        out["pm"] = z["pm"][:, :, j]
    else:
        out["qm"] = z["qm"][:, :, j]
    return out


def align_reference(c: dict, r: dict, v: str) -> dict:
    """Entry-11 re-check N1: put the reference's rows on the candidate's (si, ti) rows. A Padrón file holds only the
    rows scored for its target (rulings 02 S2-3), so a candidate row may be absent from it. That is allowed only if
    the row has no target for ``v`` at any lead (it is not scored); otherwise, and for a reference row absent from the
    candidate, it is a parity error. Absent rows get NaN forecasts (dropped by the scorer, never counted)."""
    if np.array_equal(c["si"], r["si"]) and np.array_equal(c["ti"], r["ti"]):
        return r
    key_c = c["si"].astype(np.int64) * 1_000_000 + c["ti"].astype(np.int64)
    key_r = r["si"].astype(np.int64) * 1_000_000 + r["ti"].astype(np.int64)
    pos = {k: i for i, k in enumerate(key_r)}
    idx = np.array([pos.get(k, -1) for k in key_c])
    scored = np.isfinite(c["ym"]).any(axis=1)
    if (scored & (idx < 0)).any():
        raise RuntimeError(f"{v}: {int((scored & (idx < 0)).sum())} scored candidate rows are missing from the "
                           f"reference (parity)")
    if np.setdiff1d(key_r, key_c).size:
        raise RuntimeError(f"{v}: the reference has rows the candidate lacks (parity)")
    out = {k: val for k, val in r.items() if k not in ("si", "ti", "sites", "ym", "qm", "pm")}
    out.update({"si": c["si"], "ti": c["ti"], "sites": c["sites"], "ym": c["ym"]})
    for k in ("qm", "pm"):
        if k in r:
            arr = np.full((idx.size,) + r[k].shape[1:], np.nan, np.float32)
            arr[idx >= 0] = r[k][idx[idx >= 0]]
            out[k] = arr
    return out


class NotApplicable(Exception):
    """CRPS, the interval metrics and the worst-case CRPS reference set do not apply to a point-only arm."""


def score_point_oof(spec_c, spec_r) -> dict:
    """Rulings 02 S2-2: a point-only reference (the Padrón RNNED) is compared on MAE and RMSE, in original units
    (stamped plausible-range clip and back-transform), against the candidate's MEDIAN (level 0.50). Per variable and
    lead: the per-site MAE and RMSE of both, the median per-site skills 1 − MAE_c / MAE_r and 1 − RMSE_c / RMSE_r
    (sites with ≥ ``score_h3.MIN_ROWS`` common rows), and the pooled ones. CRPS is "not applicable"."""
    from sentinel.models.sonde.data import from_model_space
    from sentinel.models.sonde.evaluate import clip_plausible
    from sentinel.models.sonde_r3 import hx_data as HD
    from sentinel.models.sonde_r3.score_h3 import MIN_ROWS
    out = {}
    for v in HD.PRIMARY:
        c, r = _oof_var(spec_c, v), _oof_var(spec_r, v)
        if c["point_only"] or not r["point_only"]:
            raise ValueError("score_point_oof compares a quantile candidate with a point-only reference")
        r = align_reference(c, r, v)
        per_lead = {}
        for li, lead in enumerate(HD.LEADS_H):
            y, med, pt = c["ym"][:, li], c["qm"][:, li, 9], r["pm"][:, li]
            ok = np.isfinite(y) & np.isfinite(med) & np.isfinite(pt)
            yo = from_model_space(v, y[ok].astype("float64"))
            ec = from_model_space(v, clip_plausible(v, med[ok])) - yo
            er = from_model_space(v, clip_plausible(v, pt[ok])) - yo
            sites = c["sites"][ok]
            sk_mae, sk_rmse = [], []
            for s_ in np.unique(sites):
                m = sites == s_
                if m.sum() < MIN_ROWS:
                    continue
                mae_r, rmse_r = np.abs(er[m]).mean(), np.sqrt((er[m] ** 2).mean())
                if mae_r > 0 and rmse_r > 0:
                    sk_mae.append(1 - np.abs(ec[m]).mean() / mae_r)
                    sk_rmse.append(1 - np.sqrt((ec[m] ** 2).mean()) / rmse_r)
            per_lead[lead] = {"n_rows": int(ok.sum()), "n_sites": len(sk_mae),
                              "median_site_skill_mae": float(np.median(sk_mae)) if sk_mae else None,
                              "median_site_skill_rmse": float(np.median(sk_rmse)) if sk_rmse else None,
                              "pooled_mae_c": float(np.abs(ec).mean()) if ok.any() else None,
                              "pooled_mae_r": float(np.abs(er).mean()) if ok.any() else None,
                              "pooled_rmse_c": float(np.sqrt((ec ** 2).mean())) if ok.any() else None,
                              "pooled_rmse_r": float(np.sqrt((er ** 2).mean())) if ok.any() else None}
        out[v] = {"per_lead": per_lead, "crps": "not applicable", "intervals": "not applicable"}
    return out


def score_oof(spec_c, spec_r, fold: int) -> dict:
    """Per (variable, lead): CRPS in original units on the COMMON rows of candidate and reference (stamped
    ``evaluate.score_rows``: plausible clip, back-transform, pinball CRPS), then per-site tables and the median
    per-site skill (``score_h3``). Each spec is a file or {variable: file}; files hold model-space quantiles ``qm``
    (n, 5, V_model, 19), ``ym`` (n, 5, V_all) and the HX_VARS indices ``targets``. A row lacking either model's
    forecast is dropped for both and counted (§2.8)."""
    from sentinel.models.sonde.evaluate import score_rows
    from sentinel.models.sonde_r3 import hx_data as HD
    from sentinel.models.sonde_r3 import score_h3 as S
    out = {}
    for v in HD.PRIMARY:
        c, r = _oof_var(spec_c, v), _oof_var(spec_r, v)
        if c["point_only"] or r["point_only"]:
            raise NotApplicable("CRPS is not applicable to a point-only arm (the Padrón RNNED; rulings 02 S2-2); "
                                "use score_point_oof")
        r = align_reference(c, r, v)
        sites = c["sites"]
        unit = HD.site_meta(np.unique(sites))["huc4"].astype(str).to_dict()
        tabs, per_lead = [], {}
        for li, lead in enumerate(HD.LEADS_H):
            y = c["ym"][:, li]
            fc, fr = np.isfinite(c["qm"][:, li]).all(1), np.isfinite(r["qm"][:, li]).all(1)
            ok = np.isfinite(y) & fc & fr
            dropped = int((np.isfinite(y) & (fc != fr)).sum())
            dc = score_rows(v, c["qm"][ok, li], y[ok], sites[ok], np.zeros(ok.sum(), "datetime64[D]"), lead, "c")
            dr = score_rows(v, r["qm"][ok, li], y[ok], sites[ok], np.zeros(ok.sum(), "datetime64[D]"), lead, "r")
            t = S.site_table(sites[ok], unit, dc["crps"].to_numpy(float), dr["crps"].to_numpy(float))
            tabs.append(t)
            per_lead[lead] = {"median_site_skill": S.median_site_skill(t), "pooled_skill": S.pooled_skill(t),
                              "n_sites": int(t.site.size), "n_rows": int(ok.sum()), "n_rows_dropped": dropped}
        out[v] = {"s1": S.s1_statistic(tabs), "per_lead": per_lead}
    return out


GBM_UNIT_WAIT_S = 60
GBM_CACHE_FORMAT = 1
GBM_CACHE_MIN_FREE_GB = 150
GBM_BUILD_CODE = ("scripts/train/sonde_r3_cv.py", "sentinel/models/sonde_r3/hx_data.py",
                  "sentinel/models/sonde_r3/sensor_mask.py", "sentinel/models/sonde_r3/gbm_hourly.py",
                  "sentinel/models/sonde_r3/templates.py", "sentinel/models/sonde_r3/folds_r3.py")


def _gbm_cache_dir() -> Path:
    """Entry 23: the per-fold CPU build cache, RUN/gbm_build_cache (operationally a link to /shared/data03)."""
    return RUN / "gbm_build_cache"


def gbm_cache_key(fold: int, g: dict, folds_sha256: str, snapshot_sha256: str, listing_sha256: str) -> tuple:
    """Entry 23: (key, parts) of one fold's GBM CPU build. Any change of data, pins or build-path code changes it."""
    def fsha(rel):
        return hashlib.sha256((REPO / rel).read_bytes()).hexdigest()
    parts = {"format": GBM_CACHE_FORMAT, "fold": int(fold), "folds_sha256": str(folds_sha256),
             "snapshot_sha256": str(snapshot_sha256), "hourly_listing_sha256": str(listing_sha256),
             "codepin_row": str(g["codepin_row"]),
             "pins_sha256": hashlib.sha256(json.dumps(g.get("verify") or {}, sort_keys=True,
                                                      default=str).encode()).hexdigest(),
             "build_code_sha256": {f: fsha(f) for f in GBM_BUILD_CODE}}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest(), parts


def _gbm_cache_paths(key: str, fold: int) -> tuple:
    d = _gbm_cache_dir()
    return d, d / f"fold{int(fold)}_{key[:24]}.pkl", d / f"fold{int(fold)}_{key[:24]}.json"


def _gbm_cache_lock(d: Path, exclusive: bool):
    import fcntl
    d.mkdir(parents=True, exist_ok=True)
    fh = open(d / ".lock", "a+")
    fcntl.flock(fh, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
    return fh


def gbm_cache_load(key: str, parts: dict):
    """Entry 23: the cached payload, or None if this key has no entry. Refused (SystemExit) on any mismatch: the
    record's key or key parts, or the payload's size or sha256."""
    import pickle
    d, pk, side = _gbm_cache_paths(key, parts["fold"])
    if not side.exists():
        return None
    fh = _gbm_cache_lock(d, exclusive=False)
    try:
        meta = json.loads(side.read_text())
        if meta.get("key") != key or meta.get("key_parts") != json.loads(json.dumps(parts, sort_keys=True)):
            raise SystemExit(f"GBM build cache {side}: its key differs from this build's; refused")
        raw = pk.read_bytes() if pk.exists() else b""
        if len(raw) != meta.get("bytes") or hashlib.sha256(raw).hexdigest() != meta.get("payload_sha256"):
            raise SystemExit(f"GBM build cache {pk}: the payload is not the recorded one; refused")
        return pickle.loads(raw)
    finally:
        fh.close()


def gbm_cache_save(key: str, parts: dict, payload: dict, log=print) -> bool:
    """Entry 23: write the payload atomically (tmp + os.replace, payload first, record last) under an exclusive lock.
    Skipped if another process has written this key, or if its filesystem has < GBM_CACHE_MIN_FREE_GB free."""
    import os
    import pickle
    import shutil
    d, pk, side = _gbm_cache_paths(key, parts["fold"])
    d.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(d).free / 1e9
    if free_gb < GBM_CACHE_MIN_FREE_GB:
        log(f"[gbm] build cache not written: {free_gb:.0f} GB free at {d} (< {GBM_CACHE_MIN_FREE_GB})")
        return False
    fh = _gbm_cache_lock(d, exclusive=True)
    try:
        if side.exists():
            return False
        raw = pickle.dumps(payload, protocol=5)
        tmp = pk.with_name(pk.name + f".tmp{os.getpid()}")
        tmp.write_bytes(raw)
        os.replace(tmp, pk)
        meta = {"key": key, "key_parts": json.loads(json.dumps(parts, sort_keys=True)), "bytes": len(raw),
                "payload_sha256": hashlib.sha256(raw).hexdigest(), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                       time.gmtime())}
        tmp = side.with_name(side.name + f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(meta, indent=1))
        os.replace(tmp, side)
        log(f"[gbm] build cache written: {pk.name} ({len(raw) / 1e9:.1f} GB)")
        return True
    finally:
        fh.close()


GBM_PREDICT_CHUNK_ROWS = 100_000
GBM_PREDICT_FIRST_S = 30 * 60.0


def gbm_store_sha(store: Path) -> str:
    """Entry 24: sha256 over every booster record of a fold's store: (path, model sha256) of each saved booster."""
    recs = []
    for jf in sorted(Path(store).rglob("*.json")):
        if jf.name.startswith("unit__") or jf.name.endswith(".abandoned.json") or ".tmp" in jf.name:
            continue
        meta = json.loads(jf.read_text())
        if "model_sha256" in meta:
            recs.append([str(jf.relative_to(store)), meta["model_sha256"]])
    return hashlib.sha256(json.dumps(recs).encode()).hexdigest()


def gbm_predict_chunked(predict, si, ti, chunk_dir: Path, proc, boosters_sha: str, *, log=print,
                        chunk_rows: int | None = None) -> np.ndarray:
    """Entry 24: ``predict(si, ti)`` over the rows in chunks, resumable. It returns the rows' forecasts in order,
    byte-identical to ``predict(si, ti)`` in one pass. It raises gbm_resume.ProcessBudgetReached when the next chunk
    may not start (exit 75), and SystemExit when a saved chunk belongs to other rows or boosters."""
    import os

    from sentinel.models.sonde_v2 import gbm_resume as GR
    n = int(np.asarray(si).size)
    size = int(chunk_rows or GBM_PREDICT_CHUNK_ROWS)
    chunk_dir = Path(chunk_dir)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    longest = None
    parts = []
    for i, a in enumerate(range(0, max(n, 1), size)):
        z = min(a + size, n)
        rows_sha = GR.array_sha(np.asarray(si[a:z], np.int64), np.asarray(ti[a:z], np.int64))
        f, rec = chunk_dir / f"c{i:05d}.npy", chunk_dir / f"c{i:05d}.json"
        if rec.exists():
            meta = json.loads(rec.read_text())
            if meta.get("rows_sha256") != rows_sha or meta.get("boosters_sha256") != boosters_sha \
                    or meta.get("start") != a or meta.get("stop") != z:
                raise SystemExit(f"GBM forecast chunk {rec}: other rows or boosters; refused")
            raw = f.read_bytes()
            if hashlib.sha256(raw).hexdigest() != meta.get("array_sha256"):
                raise SystemExit(f"GBM forecast chunk {f}: not the recorded array; refused")
            parts.append(np.load(f, allow_pickle=False))
            continue
        proc.require_room(f"GBM forecast chunk {i} (rows {a}-{z})")      # the 105-min forecast start
        need = GBM_PREDICT_FIRST_S if longest is None else GR.FACTOR * longest
        if proc.clock.elapsed() + need > GR.PROCESS_LIMIT_S:
            raise GR.ProcessBudgetReached(f"GBM forecast chunk {i}: process is {proc.clock.elapsed() / 60:.1f} min "
                                          f"old, a chunk needs {need / 60:.1f} min of room, limit "
                                          f"{GR.PROCESS_LIMIT_S / 60:.0f} min")
        t = time.time()
        q = np.asarray(predict(si[a:z], ti[a:z]))
        wall = time.time() - t
        longest = wall if longest is None else max(longest, wall)
        tmp = f.with_name(f.name + f".tmp{os.getpid()}.npy")
        np.save(tmp, q, allow_pickle=False)
        os.replace(tmp, f)
        meta = {"start": a, "stop": z, "rows_sha256": rows_sha, "boosters_sha256": boosters_sha,
                "array_sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "wall_s": round(wall, 1)}
        tmp = rec.with_name(rec.name + f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(meta))
        os.replace(tmp, rec)
        log(f"[gbm] forecast chunk {i} (rows {a}-{z}) in {wall / 60:.1f} min")
        parts.append(q)
    return np.concatenate(parts, axis=0) if n else parts[0][:0]


def r3_start_clock(proc):
    """Entry 23: the G-3 start rule with room = 1.5 x the longest booster THIS process fitted. With none fitted, the
    first-booster allowance applies (40 min). Booster times loaded from the store no longer count. The process limit,
    the 119-min abort and the 105-min forecast start come from gbm_resume and are unchanged."""
    from sentinel.models.sonde_v2 import gbm_resume as GR

    class R3StartClock(GR.ProcessClock):
        def need(self) -> float:
            walls = [float(w) for *_, w in proc.fitted]
            return GR.FIRST_ALLOWANCE_S if not walls else GR.FACTOR * max(walls)
    c = R3StartClock(proc.clock.t0)
    c.longest = proc.clock.longest
    return c


def gbm_units(selected: str | None) -> list:
    """Entry 22: the GBM-hourly units in the stamped order (every variable of HD.PRIMARY, every lead of
    HD.LEADS_H), or the selected ones, given as "variable:lead,..." in the order given. An unknown unit is refused."""
    from sentinel.models.sonde_r3 import hx_data as HD
    full = [(v, int(ld)) for v in HD.PRIMARY for ld in HD.LEADS_H]
    if not selected:
        return full
    out = []
    for tok in selected.split(","):
        v, _, ld = tok.strip().partition(":")
        u = (v, int(ld)) if ld.strip().isdigit() else (v, -1)
        if u not in full:
            raise SystemExit(f"--units: {tok!r} is not a unit; units are {full}")
        if u not in out:
            out.append(u)
    return out


def fit_gbm_unit(m, v: str, ld: int, b: dict, store: Path, proc, config: str, *, wait_busy: bool, log=print):
    """Entry 22: ONE GBM-hourly unit. The sequential run and the selected-unit path both call exactly this. It is the
    entry-21 call, unchanged: GBMHourly.fit_var_lead with the fold's fit/ES rows, use "real", the fold's store, the
    driver's GPU process and the configuration. The per-unit seed derivation, store directory and lock are inside it.
    If another process holds the unit (gbm_resume.UnitBusy):
    - the selected path returns None (it skips the unit);
    - the sequential path waits. Before each wait, proc.require_room raises ProcessBudgetReached once this process
      may not start a booster (exit 75)."""
    from sentinel.models.sonde_v2 import gbm_resume as GR
    while True:
        try:
            return m.fit_var_lead(v, ld, fit_rows=b["rows"]["fit"], es_rows=b["rows"]["es"], use="real",
                                  store_root=store, process=proc, config=config, log=log)
        except GR.UnitBusy:
            if not wait_busy:
                log(f"[gbm] {v}|{ld}: another process holds it; skipped")
                return None
            proc.require_room(f"wait for {v}|{ld}, held by another process")
            log(f"[gbm] {v}|{ld}: another process holds it; waiting {GBM_UNIT_WAIT_S} s")
            time.sleep(GBM_UNIT_WAIT_S)


def phase_gbm(config: str, fold: int, units: str | None = None) -> int:
    """GBM-hourly (`gbm_hourly`, configuration Q19 | Q | LS; §4.1): every (variable, lead) unit on the fold's fit and
    early-stopping rows with the archived GEFS c00 product, then out-of-fold forecasts. One booster store per fold, so
    Q reads Q19's boosters. Resumable through the stamped `gbm_resume` store; exits 75 at the process budget.
    Entry 22: with ``units`` ("variable:lead,..."), only those units are fitted, through `fit_gbm_unit`, and nothing
    is predicted. A parity record of the units and the GPU process is written instead; the sequential run loads
    finished units from the store."""
    from sentinel.models.sonde_r3 import gbm_hourly as GH, guard, hx_data as HD
    from sentinel.models.sonde_v2 import gbm_resume as GR
    g = guard.require_development(f"GBM-hourly {config}/fold {fold}")
    t0 = time.time()
    ck = RUN / f"fold{fold}" / f"gbm_hourly_{config}"
    out = ck / f"oof_gbm_hourly_{config}.npz"
    if out.exists():
        log(f"[gbm] {out} exists")
        return 0
    snap = snapshot_gate(g)                                                 # the gates, cached or not
    fr = json.loads((RUN / "folds.json").read_text())
    check_folds_row(fr)
    hdir, hrec = HD.merged_hourly_dir()
    key, parts = gbm_cache_key(fold, g, fr["sha256"], snap, hrec["listing_sha256"])
    cached = gbm_cache_load(key, parts)                                     # entry 23: the per-fold CPU build cache
    if cached is None:
        b = build(fold, g=g)
        extra = GH.load_hourly_extra(b["data"], b["utc"], hdir)
        gbm_cache_save(key, parts, {"b": b, "extra": extra}, log=log)
    else:
        b, extra = cached["b"], cached["extra"]
        log(f"[gbm] CPU build of fold {fold} from the cache (key {key[:12]})")
    cfg = GH.hourly_config(config)
    m = GH.GBMHourly(GH.HourlyFeatures(b["hxt"], extra, cfg=cfg), cfg)
    proc = GR.GBMProcess.start("round3_cv", f"r3_f{fold}_{config}", cfg, t0=t0, prefer=0 if fold % 2 else 1, log=log)
    proc.clock = r3_start_clock(proc)                                       # entry 23: the start-room rule
    store = RUN / f"fold{fold}" / "gbm_boosters"
    try:
        if units:
            sel = gbm_units(units)
            done = {f"{v}|{ld}": fit_gbm_unit(m, v, ld, b, store, proc, config, wait_busy=False, log=log)
                    for v, ld in sel}
            proc.end = "units"
            parity(b, fold, "gbm_hourly", config, phase="units", codepin_row=g["codepin_row"],
                   units_selected=[f"{v}|{ld}" for v, ld in sel], gbm_process=proc.summary(),
                   units={k: (None if d is None else {kk: d.get(kk) for kk in ("n_fit", "n_es", "skipped",
                                                                               "fit_rows_sha256", "es_rows_sha256")})
                          for k, d in done.items()})
            log(f"[gbm] {config} fold {fold}: units {list(done)} (None = held by another process, skipped)")
            return 0
        diag = {f"{v}|{ld}": fit_gbm_unit(m, v, ld, b, store, proc, config, wait_busy=True, log=log)
                for v, ld in gbm_units(None)}
        si, ti = b["rows"]["oof"]
        q = gbm_predict_chunked(lambda s_, t_: m.predict_all(s_, t_, use="real"), si, ti,   # (n, 5, 3, 19)
                                ck / "forecast_chunks", proc, gbm_store_sha(store), log=log)  # entry 24: chunked
        tg = b["hxt"].hourly_targets(si, ti)
        ym = np.where(np.isfinite(tg["yh"]), tg["yh_cm"] + tg["yh_cs"] * tg["yh"], np.nan).astype(np.float32)
        ck.mkdir(parents=True, exist_ok=True)
        (ck / "diag.json").write_text(json.dumps({"diag": diag, "codepin_row": g["codepin_row"],
                                                  "folds_sha256": b["folds_sha256"]}, indent=1, default=str))
        np.savez_compressed(out, si=si, ti=ti, qm=q, ym=ym, sites=np.asarray(b["data"].sites)[si].astype(str),
                            targets=np.asarray([HD.HX_VARS.index(v) for v in HD.PRIMARY]),
                            folds_sha256=b["folds_sha256"], codepin_row=g["codepin_row"], config=config)
        import shutil
        shutil.rmtree(ck / "forecast_chunks", ignore_errors=True)            # entry 24: the chunks are in `out` now
        proc.end = "complete"
        parity(b, fold, "gbm_hourly", config, phase="fit+predict", codepin_row=g["codepin_row"],
               gbm_config=dataclasses.asdict(cfg), gbm_process=proc.summary(),
               units={k: {kk: d.get(kk) for kk in ("n_fit", "n_es", "skipped", "fit_rows_sha256", "es_rows_sha256")}
                      for k, d in diag.items()})
    except GR.ProcessBudgetReached as e:
        log(f"[gbm] {e}; finished boosters are saved, run the same command again (exit {GR.EXIT_RESUME})")
        proc.end = "budget"
        return GR.EXIT_RESUME
    finally:
        proc.finish()
    log(f"[gbm] {config} fold {fold}: {si.size} out-of-fold rows written")
    return 0


def phase_chronos(mode: str, fold: int, target: int) -> int:
    """Entry 18: the fold's out-of-fold Chronos-2 zero-shot file, assembled from the per-site files of
    `phase_chronos_sites` (CPU; no GPU). The fold's out-of-fold rows are `train_rows` of its out-of-fold sites, the
    same per-site rule. F10's gate and the folds-row check apply."""
    from sentinel.models.sonde_r3 import folds_r3, guard
    g = guard.require_development(f"chronos assemble {mode}/fold {fold}/target {target}")
    snap = snapshot_gate(g)
    fr = json.loads((RUN / "folds.json").read_text())
    check_folds_row(fr)
    b = build_sites()
    oof = folds_r3.indices(b["data"], fr["folds"][str(fold)]["oof"])
    si, ti = b["hxt"].train_rows(oof, b["t_lo"], b["t_hi"])
    src = RUN / "chronos_sites" / f"{mode}_t{target}"
    sites = np.asarray(b["data"].sites)
    files = {str(sites[s]): src / f"{sites[s]}.npz" for s in np.unique(si)}
    missing = [k for k, v in files.items() if not v.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} per-site Chronos files missing (run --phase chronos_sites): {missing[:3]}")
    a = assemble_oof(files, sites, si, ti, mode=mode, target=int(target), rows_ok=chronos_rows_ok(g),
                     expected=hourly_expected(), hourly_dir=b["hourly_dir"])
    tag = f"chronos_{mode}_t{target}"
    ck = RUN / f"fold{fold}" / tag
    ck.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ck / f"oof_{tag}.npz", si=a["si"], ti=a["ti"], qm=a["qm"], ym=a["ym"], sites=a["sites"],
                        targets=np.asarray([target]), folds_sha256=fr["sha256"], codepin_row=g["codepin_row"],
                        mode=mode, point_only=False)
    pb = {"rows": {"oof": (si, ti)}, "prod": b["prod"], "folds_sha256": fr["sha256"],      # A1: amendment §2.8
          "hourly_dir_record": b["hourly_dir_record"], "same_sensor": b["same_sensor"]}
    parity(pb, fold, "chronos2_zs", mode, phase="assemble", target=int(target), codepin_row=g["codepin_row"],
           snapshot_sha256=snap, site_file_codepin_rows=a["codepin_rows"], n_site_files=len(files),
           n_legacy_site_files=a["n_legacy_files"],
           site_hourly_sha256=hashlib.sha256(json.dumps(a["hourly_sha256"], sort_keys=True).encode()).hexdigest(),
           gpu_minutes=chronos_gpu_minutes(src),
           n_oof_with_forecast=int(np.isfinite(a["qm"]).all(axis=tuple(range(1, a["qm"].ndim))).sum()))
    log(f"[chronos] {tag}: fold {fold} assembled from {len(files)} per-site files ({si.size} rows)")
    return 0


def phase_s1(fold: int) -> int:
    """Stop rule S-1 (amendment §7): SONDE-HX C1 vs GBM-hourly Q19, fold-1 out-of-fold rows."""
    from sentinel.core.registry import log_result
    from sentinel.models.sonde_r3 import guard
    g = guard.require_development("S-1 stop rule")
    fdir = RUN / f"fold{fold}"
    res = score_oof(fdir / "sonde_hx_C1_s0" / "oof_sonde_hx_C1_s0.npz",
                    fdir / "gbm_hourly_Q19" / "oof_gbm_hourly_Q19.npz", fold)
    stop = all(res[v]["s1"] < 0.005 for v in res)
    rec = {"fold": fold, "result": res, "threshold": 0.005, "stop": stop, "codepin_row": g["codepin_row"],
           "pre_review": True}
    (fdir / "S1_RESULT.json").write_text(json.dumps(rec, indent=1))
    for v, rr in res.items():
        log_result(workstream="M1-sonde", experiment="sonde_r3/s1", model="sonde_hx_C1_vs_gbm_hourly_Q19",
                   metric="mean_over_leads_median_site_crps_skill", value=float(rr["s1"]), target=v,
                   split=f"cv fold {fold} out-of-fold (train+val roles, WY2008-2023)",
                   notes="Stop rule S-1 (amendment §7): stop if < 0.005 for all three variables",
                   extra={"pre_review": True, "codepin_row": g["codepin_row"],
                          "codepin_file_sha256": g["codepin_file_sha256"], "per_lead": rr["per_lead"],
                          "stop_rule_fires": stop})
    log(f"[s1] {json.dumps({v: round(rr['s1'], 5) for v, rr in res.items()})} -> {'STOP' if stop else 'continue'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("folds", "fit", "predict", "s1", "chronos", "chronos_sites", "smoke", "gbm"),
                    required=True)
    ap.add_argument("--mode", choices=("uni", "multi", "cov"))
    ap.add_argument("--arm", choices=tuple(CONFIGS))
    ap.add_argument("--config")
    ap.add_argument("--fold", type=int)
    ap.add_argument("--target", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", help="smoke: comma-separated arm/config list")
    ap.add_argument("--units", help="gbm: fit only these units, variable:lead,... (entry 22)")
    a = ap.parse_args()
    if a.phase == "folds":
        return phase_folds()
    if a.phase == "smoke":
        return phase_smoke(only=a.only.split(",") if a.only else None)
    if a.phase == "s1":
        return phase_s1(a.fold or 1)
    if a.phase == "gbm":
        if a.config not in ("Q19", "Q", "LS") or a.fold is None:
            raise SystemExit("--phase gbm needs --config Q19|Q|LS and --fold")
        return phase_gbm(a.config, a.fold, a.units)
    if a.phase == "chronos_sites":
        if a.mode is None or a.target is None:
            raise SystemExit("--phase chronos_sites needs --mode and --target")
        return phase_chronos_sites(a.mode, a.target)
    if a.phase == "chronos":
        if a.mode is None or a.fold is None or a.target is None:
            raise SystemExit("--phase chronos needs --mode, --fold and --target")
        return phase_chronos(a.mode, a.fold, a.target)
    if a.config not in CONFIGS.get(a.arm, {}):
        raise SystemExit(f"configuration {a.config!r} is not declared for arm {a.arm!r}")
    if a.phase == "fit":
        if a.fold is None:
            raise SystemExit("--phase fit needs --fold")
        return phase_fit(a.arm, a.config, a.fold, a.target, a.seed)
    return phase_predict(a.arm, a.config, a.fold, a.target, a.seed)


if __name__ == "__main__":
    raise SystemExit(main())
