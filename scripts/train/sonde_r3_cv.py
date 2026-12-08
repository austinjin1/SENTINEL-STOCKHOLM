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
            "finite_quantiles": bool(np.isfinite(p["qh"]).all())}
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
    return TR.HXTrainConfig(arm=arm, config=config, seed=seed, model_kw=dict(spec.get("model", {})),
                            targets=targets, **spec.get("train", {}))


def phase_fit(arm: str, config: str, fold: int, target: int | None, seed: int) -> int:
    from sentinel.core.registry import log_result
    from sentinel.models.sonde_r3 import guard, train_hx as TR
    from sentinel.models.sonde_v2 import gpu_entry as GE
    g = guard.require_development(f"fit {arm}/{config}/fold {fold}")
    t0 = time.time()
    b = build(fold, g=g)
    cfg = _cfg(arm, config, seed, target)
    _path_for(b["hxt"], arm)
    if len(cfg.targets) > 1:                                    # SONDE-HX multi-task loss weights (§3.1(6))
        cfg.task_weights = task_weights(b["hxt"], b["rows"]["fit"])
        log(f"[fit] task weights {dict(zip(cfg.targets, (round(w, 4) for w in cfg.task_weights)))}")
        log_result(workstream="M1-sonde", experiment="sonde_r3/scale_floor", model=f"fold{fold}", metric="n_variables",
                   value=float(len(b["floor_info"]["per_variable"])), split=f"cv fold {fold} fit rows (counts only)",
                   notes="F1 hourly scale floor per variable (lead default rule) and the resulting §3.1(6) task "
                         "weights; counts, floors and |z| maxima only",
                   extra={"pre_review": True, "codepin_row": g["codepin_row"], "floor_info": b["floor_info"],
                          "task_weights": dict(zip([str(t) for t in cfg.targets], cfg.task_weights))})
    tag = f"{arm}_{config}" + (f"_t{target}" if target is not None else "") + f"_s{seed}"
    ck = RUN / f"fold{fold}" / tag
    GE.acquire_card(f"sonde_r3_{tag}_f{fold}", prefer=0 if fold % 2 else 1, log=log)
    t_gpu = time.time()
    left = 95.0 - (time.time() - t0) / 60
    r1 = TR.train(cfg, b["hxt"], b["rows"]["fit"], b["rows"]["es"], ck / "stage1", use="train", device="cuda",
                  max_minutes=left, stage=1, log=log)
    if r1["status"] != "done":
        parity(b, fold, arm, config, phase="fit", status="budget", seed=seed, targets=list(cfg.targets),
               gpu_minutes=round((time.time() - t_gpu) / 60, 2), codepin_row=g["codepin_row"])
        return EXIT_RESUME
    left = 95.0 - (time.time() - t0) / 60
    r2 = TR.train(cfg, b["hxt"], b["rows"]["fit"], b["rows"]["es"], ck / "stage2", use="real", device="cuda",
                  max_minutes=left, stage=2, init_from=ck / "stage1" / "best.pt", log=log)
    if r2["status"] != "done":
        parity(b, fold, arm, config, phase="fit", status="budget", seed=seed, targets=list(cfg.targets),
               gpu_minutes=round((time.time() - t_gpu) / 60, 2), codepin_row=g["codepin_row"])
        return EXIT_RESUME
    parity(b, fold, arm, config, phase="fit", status="done", seed=seed, targets=list(cfg.targets),
           config_full=asdict(cfg), gpu_minutes=round((time.time() - t_gpu) / 60, 2), codepin_row=g["codepin_row"],
           stage1_epochs=r1.get("epochs"), stage2_epochs=r2.get("epochs"))
    (ck / "FIT_DONE.json").write_text(json.dumps({"codepin_row": g["codepin_row"], "pre_review": True,
                                                  "folds_sha256": b["folds_sha256"],
                                                  "pp_sha256": b["prod"].info["pp_sha256"],
                                                  "stage1_best": r1["best"], "stage2_best": r2["best"]}, indent=1))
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
    p = TR.predict(cfg, b["hxt"], ck / "stage2", si, ti, use="real", device="cuda")
    tg = b["hxt"].hourly_targets(si, ti)
    ym = np.where(np.isfinite(tg["yh"]), tg["yh_cm"] + tg["yh_cs"] * tg["yh"], np.nan).astype(np.float32)
    qm = tg["yh_cm"][..., list(cfg.targets), None] + tg["yh_cs"][..., list(cfg.targets), None] * p["qh"]
    np.savez_compressed(ck / f"oof_{tag}.npz", si=si, ti=ti, qh=p["qh"], qm=qm.astype(np.float32), ym=ym,
                        cm=tg["yh_cm"], cs=tg["yh_cs"],
                        sites=np.asarray(b["data"].sites)[si].astype(str), targets=np.asarray(cfg.targets),
                        folds_sha256=b["folds_sha256"], codepin_row=g["codepin_row"])
    parity(b, fold, arm, config, phase="predict", seed=seed, targets=list(cfg.targets), codepin_row=g["codepin_row"],
           n_oof_with_forecast=int(np.isfinite(p["qh"]).all(axis=(1, 2, 3)).sum()))
    log(f"[predict] {tag}: {si.size} out-of-fold rows")
    return 0


def _oof_var(spec, v: str) -> dict:
    """One variable's out-of-fold forecasts from a multi-target file (Path) or per-variable files ({var: Path})."""
    from sentinel.models.sonde_r3 import hx_data as HD
    z = np.load(spec[v] if isinstance(spec, dict) else spec)
    j = list(z["targets"]).index(HD.HX_VARS.index(v))
    return {"si": z["si"], "ti": z["ti"], "sites": z["sites"], "qm": z["qm"][:, :, j],
            "ym": z["ym"][:, :, HD.HX_VARS.index(v)]}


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
        if not (np.array_equal(c["si"], r["si"]) and np.array_equal(c["ti"], r["ti"])):
            raise RuntimeError(f"{v}: candidate and reference out-of-fold rows differ (parity)")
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


def phase_gbm(config: str, fold: int) -> int:
    """GBM-hourly (`gbm_hourly`, configuration Q19 | Q | LS; §4.1): every (variable, lead) unit on the fold's fit and
    early-stopping rows with the archived GEFS c00 product, then out-of-fold forecasts. One booster store per fold, so
    Q reads Q19's boosters. Resumable through the stamped `gbm_resume` store; exits 75 at the process budget."""
    from sentinel.models.sonde_r3 import gbm_hourly as GH, guard, hx_data as HD
    from sentinel.models.sonde_v2 import gbm_resume as GR
    g = guard.require_development(f"GBM-hourly {config}/fold {fold}")
    t0 = time.time()
    ck = RUN / f"fold{fold}" / f"gbm_hourly_{config}"
    out = ck / f"oof_gbm_hourly_{config}.npz"
    if out.exists():
        log(f"[gbm] {out} exists")
        return 0
    b = build(fold, g=g)
    cfg = GH.hourly_config(config)
    extra = GH.load_hourly_extra(b["data"], b["utc"], HD.merged_hourly_dir()[0])
    m = GH.GBMHourly(GH.HourlyFeatures(b["hxt"], extra, cfg=cfg), cfg)
    proc = GR.GBMProcess.start("round3_cv", f"r3_f{fold}_{config}", cfg, t0=t0, prefer=0 if fold % 2 else 1, log=log)
    store = RUN / f"fold{fold}" / "gbm_boosters"
    try:
        diag = {f"{v}|{ld}": m.fit_var_lead(v, ld, fit_rows=b["rows"]["fit"], es_rows=b["rows"]["es"], use="real",
                                            store_root=store, process=proc, config=config, log=log)
                for v in HD.PRIMARY for ld in HD.LEADS_H}
        proc.require_room("round-3 GBM-hourly forecast")
        si, ti = b["rows"]["oof"]
        q = m.predict_all(si, ti, use="real")                                     # (n, 5, 3, 19) model space
        tg = b["hxt"].hourly_targets(si, ti)
        ym = np.where(np.isfinite(tg["yh"]), tg["yh_cm"] + tg["yh_cs"] * tg["yh"], np.nan).astype(np.float32)
        ck.mkdir(parents=True, exist_ok=True)
        (ck / "diag.json").write_text(json.dumps({"diag": diag, "codepin_row": g["codepin_row"],
                                                  "folds_sha256": b["folds_sha256"]}, indent=1, default=str))
        np.savez_compressed(out, si=si, ti=ti, qm=q, ym=ym, sites=np.asarray(b["data"].sites)[si].astype(str),
                            targets=np.asarray([HD.HX_VARS.index(v) for v in HD.PRIMARY]),
                            folds_sha256=b["folds_sha256"], codepin_row=g["codepin_row"], config=config)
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


def phase_chronos(mode: str, fold: int, target: int, max_minutes: float = 95.0) -> int:
    """Chronos-2 zero-shot (`chronos_h3`, mode uni | multi | cov) on the fold's out-of-fold rows; resumable in
    chunks (``partial.npz``). Writes ``oof_chronos_<mode>_t<target>.npz`` in the format of the predict phase."""
    from sentinel.models.sonde.chronos import load_pipeline
    from sentinel.models.sonde_r3 import chronos_h3 as CH, guard
    from sentinel.models.sonde_v2 import gpu_entry as GE
    g = guard.require_development(f"chronos {mode}/fold {fold}/target {target}")
    t0 = time.time()
    b = build(fold, g=g)
    si, ti = b["rows"]["oof"]
    tag = f"chronos_{mode}_t{target}"
    ck = RUN / f"fold{fold}" / tag
    ck.mkdir(parents=True, exist_ok=True)
    q = np.full((si.size, 5, 19), np.nan, np.float32)
    done = 0
    if (ck / "partial.npz").exists():
        z = np.load(ck / "partial.npz")
        if not (np.array_equal(z["si"], si) and np.array_equal(z["ti"], ti)):
            raise RuntimeError("out-of-fold rows changed since the partial file was written")
        q, done = z["q"], int(z["done"])
    GE.acquire_card(f"sonde_r3_{tag}_f{fold}", prefer=0 if fold % 2 else 1, log=log)
    pipe = load_pipeline(device="cuda")
    chunk = 20_000
    while done < si.size:
        if (time.time() - t0) / 60 > max_minutes - 10:
            np.savez(ck / "partial.npz", si=si, ti=ti, q=q, done=done)
            log(f"[chronos] {tag}: {done}/{si.size} rows; resume with the same command")
            return EXIT_RESUME
        e = min(done + chunk, si.size)
        q[done:e] = CH.predict(pipe, b["hxt"], si[done:e], ti[done:e], target, mode, use="real")
        done = e
        np.savez(ck / "partial.npz", si=si, ti=ti, q=q, done=done)
        log(f"[chronos] {tag}: {done}/{si.size}")
    tg = b["hxt"].hourly_targets(si, ti)
    ym = np.where(np.isfinite(tg["yh"]), tg["yh_cm"] + tg["yh_cs"] * tg["yh"], np.nan).astype(np.float32)
    np.savez_compressed(ck / f"oof_{tag}.npz", si=si, ti=ti, qm=q[:, :, None, :], ym=ym,
                        sites=np.asarray(b["data"].sites)[si].astype(str), targets=np.asarray([target]),
                        folds_sha256=b["folds_sha256"], codepin_row=g["codepin_row"], mode=mode)
    parity(b, fold, "chronos2_zs", mode, phase="predict", target=int(target), codepin_row=g["codepin_row"],
           n_oof_with_forecast=int(np.isfinite(q).all(axis=(1, 2)).sum()))
    log(f"[chronos] {tag}: {si.size} out-of-fold rows written")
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
    ap.add_argument("--phase", choices=("folds", "fit", "predict", "s1", "chronos", "smoke", "gbm"), required=True)
    ap.add_argument("--mode", choices=("uni", "multi", "cov"))
    ap.add_argument("--arm", choices=tuple(CONFIGS))
    ap.add_argument("--config")
    ap.add_argument("--fold", type=int)
    ap.add_argument("--target", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", help="smoke: comma-separated arm/config list")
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
        return phase_gbm(a.config, a.fold)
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
