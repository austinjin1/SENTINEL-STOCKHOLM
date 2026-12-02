#!/usr/bin/env python
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M4 arch-v2 fit-only timing probe: one configuration x one fold per CPU entry, fit WITHOUT
predicting or scoring, so a wall-clock basis exists before any validation number does
(amendment §5.7: no budget is renegotiated after a validation number exists).

What it does, and what it cannot do
-----------------------------------
* rows: ``arch_v2_guard.load_training_pool()`` (pins verified), the cached embedding, and for R2/R3
  the guarded H2/H3 readers — the sanctioned readers and nothing else;
* folds: ``arch_v2_folds`` — the first fold of the track (T1 G0; T6 S1);
* fits: ``arch_v2_harness.fit_entry`` at configuration index 0 (the family default);
* **never** imports or calls ``predict_entry``; no residual, no RMSE, no registry row;
* bound: ``--max-minutes`` (default 30) checked before every fit; on reaching it the probe stops
  and reports what it measured;
* output: a 0444 JSON report with per-entry fit seconds and the extrapolation arithmetic, plus a
  progress log, under ``$RUNS/chemtox/arch_v2/pool/timing_probe_<stamp>/``.

Threads: ``--threads`` (default 6; campaign rule 5), applied to every estimator and to the BLAS /
OpenMP environment before any import.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path


def _env_threads(n: int) -> None:
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(k, str(n))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", nargs="+", default=["T1", "T6"], choices=["T1", "T6"])
    ap.add_argument("--entries", nargs="*", default=None, help="subset of CPU entries (default all)")
    ap.add_argument("--fold", type=int, default=0, help="fold index within the track (default 0)")
    ap.add_argument("--config-index", type=int, default=0,
                    help="configuration index to time (0 = the family default; a higher index "
                         "measures the upper end of the declared grid)")
    ap.add_argument("--max-minutes", type=float, default=30.0)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default=None, help="output directory (default under $RUNS/chemtox/arch_v2/pool)")
    args = ap.parse_args()
    _env_threads(args.threads)

    import numpy as np
    import pandas as pd

    from sentinel.core import paths
    from sentinel.models.chemtox import arch_v2 as A
    from sentinel.models.chemtox import arch_v2_arms as ARMS
    from sentinel.models.chemtox import arch_v2_folds as F
    from sentinel.models.chemtox import arch_v2_grid as GRID
    from sentinel.models.chemtox import arch_v2_guard as G
    from sentinel.models.chemtox import arch_v2_harness as H
    # ``predict_entry`` is deliberately not imported: this run cannot score anything.

    t_start = time.perf_counter()
    stamp = time.strftime("%Y%m%dT%H%M%S")
    out = Path(args.out) if args.out else paths.RUNS_ROOT / "chemtox" / "arch_v2" / "pool" / f"timing_probe_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    log = open(out / "progress.log", "a", buffering=1)

    def say(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log.write(line + "\n")

    def over_budget() -> bool:
        return (time.perf_counter() - t_start) / 60.0 >= args.max_minutes

    free_gb = shutil.disk_usage("/").free / 1e9
    if free_gb < 60:
        say(f"STOP: {free_gb:.1f} GB free on / is below the 60 GB floor (kill rule 6)")
        return 2
    say(f"pid {os.getpid()} threads {args.threads} bound {args.max_minutes} min; disk free {free_gb:.0f} GB")

    pinned = G.verify_freeze()
    say(f"pins {pinned['pins_sha256'][:16]} verified")
    report: dict = {"kind": "fit_only_timing_probe", "pid": os.getpid(), "started": stamp,
                    "pins_sha256": pinned["pins_sha256"], "threads": args.threads,
                    "max_minutes": args.max_minutes, "fold_index": args.fold,
                    "config_index": int(args.config_index),
                    "no_prediction_no_score": True, "entries": [], "stopped_early": False,
                    "load": {}, "folds": {}, "aux": {}}

    t0 = time.perf_counter()
    pool, emb_rep = H.load_pool_with_embedding()
    report["load"]["pool_and_embedding_seconds"] = round(time.perf_counter() - t0, 2)
    report["load"]["pool_rows"] = emb_rep["pool_rows"]
    report["load"]["pool_units"] = emb_rep["pool_units"]
    report["load"]["embedding_cache_key"] = emb_rep["cache_key"]
    report["load"]["embedding_dim"] = emb_rep["embedding_dim"]
    emb_cols = [c for c in pool.columns if c.startswith("emb_")]
    table = H.embedding_table(emb_rep["cache_key"])
    say(f"pool {len(pool)} rows, {emb_rep['pool_units']} units, embedding {len(emb_cols)}-d "
        f"({report['load']['pool_and_embedding_seconds']} s)")

    cfg = ARMS.load_config()
    for track in args.tracks:
        if over_budget():
            report["stopped_early"] = True
            say("bound reached before the track started; stopping")
            break
        folds = F.folds_for(track, pool)
        fold = folds[args.fold]
        counts = fold.counts(pool)
        report["folds"][track] = {"used": counts, "all": [f.counts(pool) for f in folds]}
        train = pool[fold.train]
        say(f"{track} fold {fold.name}: {counts['train_rows']} train rows / "
            f"{counts['val_rows']} validation rows (validation rows are NOT used by this probe)")

        t0 = time.perf_counter()
        block = H.ParityBlock().fit(train)
        X_probe = block.transform(train)                      # feature build cost, measured once
        t_block = time.perf_counter() - t0
        report["folds"][track]["block_fit_transform_seconds"] = round(t_block, 2)
        report["folds"][track]["block_n_features"] = block.n_features
        report["folds"][track]["block_sha256"] = H.block_sha256(block)
        say(f"{track} parity block: {block.n_features} columns in {t_block:.1f} s "
            f"(+{len(emb_cols)} embedding)")
        del X_probe

        aux_cache: dict = {}

        def aux_rows(target: str):
            if target in aux_cache:
                return aux_cache[target]
            if over_budget():
                return None
            t1 = time.perf_counter()
            rows, rep = G.load_auxiliary_rows(target, track)
            rows, unmatched = H.attach_embedding(rows, table)
            # the auxiliary rows must come from the pool's chemistry only; the guard has already
            # re-checked that, here only the count of rows without a cached structure is kept
            report["aux"][f"{target}/{track}"] = {
                "rows": int(len(rows)), "seconds": round(time.perf_counter() - t1, 2),
                "embedding_unmatched_rows": unmatched,
                "removed": {k: v for k, v in rep.items() if str(k).startswith("removed_")},
                "max_duration_h": rep.get("max_duration_h"), "report_path": rep.get("report_path"),
                "columns_returned": rep.get("columns_returned")}
            say(f"{track} {target}: {len(rows)} admissible rows through the guard "
                f"({report['aux'][f'{target}/{track}']['seconds']} s), {unmatched} without a "
                f"cached structure")
            aux_cache[target] = rows
            return rows

        entries = list(H.CPU_ENTRIES[track])
        if args.entries:
            entries = [e for e in entries if e in set(args.entries)]
        for name in entries:
            if over_budget():
                report["stopped_early"] = True
                say(f"bound reached; {name} and later entries not timed")
                break
            spec = ARMS.entries(cfg, track)[name]
            rec = {"track": track, "entry": name, "kind": spec["kind"], "role": spec["role"],
                   "configs_on_track": int(spec["configs"]), "fold": fold.name,
                   "config_index": int(args.config_index), "status": "pending"}
            aux = None
            need = H.needs_aux(name)
            if need == "H3":
                aux = aux_rows("H3")
            elif need == "H2":
                # the guarded H2 reader returns no censoring direction, so R2 is timed on the
                # uncensored pool only; see arch_v2_harness: it REFUSES H2 rows without one
                rec["r2_note"] = ("H2 rows not used: the guarded reader returns no censor_kind, "
                                  "so interval bounds cannot be set; timed on pool rows only")
            try:
                params = GRID.grid(name, track)[args.config_index] if name in GRID._FAMILY else {}
                fitted = H.fit_entry(name, track, train, block, emb_columns=emb_cols, aux=aux,
                                     seed=0, threads=args.threads, params=params)
                rec.update({"status": "fitted", "fit_seconds": round(fitted.fit_seconds, 2),
                            "n_rows": fitted.n_rows, "aux_rows": fitted.aux_rows,
                            "n_features": len(fitted.columns), "note": fitted.note,
                            "parity": {k: v for k, v in H.parity_record(fitted).items()
                                       if k != "features"}})
                say(f"{track} {name}: fit {fitted.fit_seconds:.1f} s on {fitted.n_rows} rows x "
                    f"{len(fitted.columns)} features")
                del fitted
            except Exception as exc:  # noqa: BLE001 — a fit failure is reported, never hidden
                rec.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"[:500]})
                say(f"{track} {name}: FAILED {type(exc).__name__}: {str(exc)[:200]}")
            rec["elapsed_minutes"] = round((time.perf_counter() - t_start) / 60.0, 2)
            report["entries"].append(rec)
            _write(out / "timing_probe_report.partial.json", report)

    # ------------------------------------------------------------------ the extrapolation
    report["elapsed_minutes"] = round((time.perf_counter() - t_start) / 60.0, 2)
    report["extrapolation"] = _extrapolate(report, cfg, ARMS, H)
    _write(out / "timing_probe_report.json", report, readonly=True)
    (out / "timing_probe_report.partial.json").unlink(missing_ok=True)
    say(f"done in {report['elapsed_minutes']} min; report {out / 'timing_probe_report.json'}")
    log.close()
    return 0


def _write(p: Path, rec: dict, *, readonly: bool = False) -> None:
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True, default=str) + "\n")
    tmp.replace(p)
    if readonly:
        os.chmod(p, 0o444)


def _extrapolate(report: dict, cfg: dict, ARMS, H) -> dict:
    """Measured x assumed arithmetic, every assumption named."""
    folds_per_track = {"T1": 4, "T6": 3}            # §5.7 counts; the T6b combined fold is extra
    t6b_extra_fold = 1
    out: dict = {"assumptions": [
        "per-configuration fit time == the measured default-configuration fit time of the same "
        "entry (the grid varies n_estimators by up to 3x either way, so this is a central, not an "
        "upper, estimate)",
        "prediction and scoring time per fit is NOT measured here (fit-only probe); assumed <= 10 % "
        "of fit time for tree models",
        "the parity block is rebuilt once per fold and shared by every entry of that fold "
        "(measured once per track here)",
        "R2 time is for the uncensored pool only; adding H2 rows scales it by roughly "
        "(pool + H2) / pool rows, assumed linear",
        "one heavy CPU job at a time at 6 threads (§5.7), so CPU-hours == wall-clock hours",
        "T6 folds counted as 3 per §5.7; the T6b combined fold adds one more fit per "
        "configuration if the lead rules it enters selection (listed separately)",
        "3-seed refits of each entry's winner: 3 x (default fit time) per entry per track",
        "GPU entries (ted, timehead, mmoe, rx_chemprop), published-form arms, readacross, "
        "ensembles and R5 are NOT in this total"],
        "per_entry": [], "totals": {}}
    total_fit_s = 0.0
    total_t6b_s = 0.0
    total_refit_s = 0.0
    block_s = 0.0
    aux_s = sum(v["seconds"] for v in report.get("aux", {}).values())
    for track, info in report.get("folds", {}).items():
        block_s += info.get("block_fit_transform_seconds", 0.0) * (
            folds_per_track[track] + (t6b_extra_fold if track == "T6" else 0))
    for rec in report["entries"]:
        if rec.get("status") != "fitted":
            out["per_entry"].append({**{k: rec[k] for k in ("track", "entry", "status")},
                                     "search_fit_seconds": None})
            continue
        track, n_cfg, t = rec["track"], rec["configs_on_track"], rec["fit_seconds"]
        n_folds = folds_per_track[track]
        search = n_cfg * n_folds * t
        extra = n_cfg * t6b_extra_fold * t if track == "T6" else 0.0
        refit = 3 * t
        total_fit_s += search
        total_t6b_s += extra
        total_refit_s += refit
        out["per_entry"].append({"track": track, "entry": rec["entry"], "status": "fitted",
                                 "configs": n_cfg, "folds": n_folds, "fit_seconds_measured": t,
                                 "search_fit_seconds": round(search, 1),
                                 "search_fit_hours": round(search / 3600, 3),
                                 "t6b_combined_fold_extra_seconds": round(extra, 1),
                                 "seed_refit_seconds": refit})
    pred_s = 0.10 * (total_fit_s + total_t6b_s)
    grand = total_fit_s + total_t6b_s + total_refit_s + block_s + aux_s + pred_s
    out["totals"] = {
        "search_fits_hours_measured_basis": round(total_fit_s / 3600, 2),
        "t6b_combined_fold_hours_if_in_selection": round(total_t6b_s / 3600, 2),
        "seed_refits_hours": round(total_refit_s / 3600, 2),
        "parity_block_builds_hours": round(block_s / 3600, 2),
        "auxiliary_loads_hours_measured": round(aux_s / 3600, 2),
        "prediction_and_scoring_hours_ASSUMED_10pct": round(pred_s / 3600, 2),
        "cpu_entries_grand_total_hours": round(grand / 3600, 2),
        "cpu_entries_grand_total_days_at_one_job": round(grand / 86400, 2),
        "configurations_covered": sum(r["configs"] for r in out["per_entry"] if r.get("configs")),
        "of_declared_total": int(cfg["caps"]["grand_total"]),
    }
    return out


if __name__ == "__main__":
    sys.exit(main())
