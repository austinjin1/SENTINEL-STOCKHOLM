#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Round-4 DEVELOPMENT (R4-A screen): GBM-hourly Q19 forecasts on a fold's EARLY-STOPPING rows, from the fold's
stored boosters. It runs under the M1 round-4 code pin (sonde_r4.pins.require).

It LOADS boosters only, through the round-3 per-unit path (fit_gbm_unit). That path checks each saved booster's key:
the same rows, features, settings and seed. If any booster is missing, the run refuses before fitting anything: it
checks the store first, and every booster start raises.

The forecast is the entry-24 chunked one, resumable with exit 75, each chunk within the 2-h segment. The CPU build
comes from the entry-23 cache when present. It writes $RUNS/sonde/round4_dev/fold<F>/gbm_Q19_es.npz (si, ti, qm,
ym, sites, targets), the same layout as the out-of-fold file.

Usage: python -B scripts/eval/sonde_r4_gbm_es_forecast.py --fold 1   (GPU via the lock helper; SENTINEL_GPUS)"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from sentinel.core import paths  # noqa: E402
from sentinel.models.sonde_r4 import pins  # noqa: E402

N_BOOSTERS = 19


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    a = ap.parse_args()
    pin = pins.require(__file__)
    spec = importlib.util.spec_from_file_location("sonde_r3_cv", REPO / "scripts" / "train" / "sonde_r3_cv.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["sonde_r3_cv"] = m
    spec.loader.exec_module(m)
    from sentinel.models.sonde_r3 import gbm_hourly as GH, guard, hx_data as HD
    from sentinel.models.sonde_v2 import gbm_resume as GR
    t0 = time.time()
    out_dir = paths.RUNS_ROOT / "sonde" / "round4_dev" / f"fold{a.fold}"
    out = out_dir / "gbm_Q19_es.npz"
    if out.exists():
        m.log(f"[r4] {out} exists")
        return 0
    store = m.RUN / f"fold{a.fold}" / "gbm_boosters"
    short = [f"{v}|{ld}" for v, ld in m.gbm_units(None)
             if len(list((store / v / f"l{ld:02d}").glob("q*.txt"))) < N_BOOSTERS]
    if short:
        raise SystemExit(f"[r4] the fold-{a.fold} store lacks boosters for {short}: this run only loads; refused")
    g = guard.require_development(f"round-4 dev: GBM ES-row forecast, fold {a.fold}")
    snap = m.snapshot_gate(g)
    fr = json.loads((m.RUN / "folds.json").read_text())
    m.check_folds_row(fr)
    hdir, hrec = HD.merged_hourly_dir()
    key, parts = m.gbm_cache_key(a.fold, g, fr["sha256"], snap, hrec["listing_sha256"])
    cached = m.gbm_cache_load(key, parts)
    if cached is None:
        b = m.build(a.fold, g=g)
        extra = GH.load_hourly_extra(b["data"], b["utc"], hdir)
        m.gbm_cache_save(key, parts, {"b": b, "extra": extra}, log=m.log)
    else:
        b, extra = cached["b"], cached["extra"]
    from sentinel.data import reserved
    reserved.assert_no_reserved(np.unique(np.asarray(b["data"].sites)[b["rows"]["es"][0]]),
                                "round-4 GBM ES-row loader")                                    # ruling 01
    cfg = GH.hourly_config("Q19")
    mm = GH.GBMHourly(GH.HourlyFeatures(b["hxt"], extra, cfg=cfg), cfg)
    proc = GR.GBMProcess.start("round4_dev", f"r4_f{a.fold}_Q19_es", cfg, t0=t0, prefer=0, log=m.log)
    proc.clock = m.r3_start_clock(proc)

    def no_fit(what):
        raise SystemExit(f"[r4] {what}: this run only loads boosters; a fit was about to start: refused")
    proc.before_booster = no_fit
    try:
        for v, ld in m.gbm_units(None):
            m.fit_gbm_unit(mm, v, ld, b, store, proc, "Q19", wait_busy=False, log=m.log)
        si, ti = b["rows"]["es"]
        q = m.gbm_predict_chunked(lambda s_, t_: mm.predict_all(s_, t_, use="real"), si, ti, out_dir / "es_chunks",
                                  proc, m.gbm_store_sha(store), log=m.log)
        tg = b["hxt"].hourly_targets(si, ti)
        ym = np.where(np.isfinite(tg["yh"]), tg["yh_cm"] + tg["yh_cs"] * tg["yh"], np.nan).astype(np.float32)
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp.npz")
        np.savez_compressed(tmp, si=si, ti=ti, qm=q, ym=ym, sites=np.asarray(b["data"].sites)[si].astype(str),
                            targets=np.asarray([HD.HX_VARS.index(v) for v in HD.PRIMARY]),
                            folds_sha256=b["folds_sha256"], r4_codepin_row=pin["codepin_row"], rows="es")
        tmp.rename(out)
        proc.end = "complete"
        import shutil
        shutil.rmtree(out_dir / "es_chunks", ignore_errors=True)
    except GR.ProcessBudgetReached as e:
        m.log(f"[r4] {e}; run the same command again (exit {GR.EXIT_RESUME})")
        proc.end = "budget"
        return GR.EXIT_RESUME
    finally:
        proc.finish()
    m.log(f"[r4] fold {a.fold}: {si.size} ES rows forecast -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
