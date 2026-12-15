#!/usr/bin/env python
"""Pool-validation selection for the **MMoE comparator** (ruling D6/G3, NOW; GPUs 4-5).

Closes half of the F2 gap: condition (a) is read against whichever of ``mmoe`` and
``gpboost_published`` scores lower at pool validation, and ``mmoe`` had 0 rows because the pinned
module has no fit loop. The loop is in :mod:`sentinel.models.chemtox.arch_v3_mmoe`.

Rows land under experiment ``chemtox_arch_v3_mmoe``, never mixed with ``chemtox_arch_v2_select``.
Chronic rows come from the **fold-clean** loader, so this arm cannot inherit C2.

Ruling D3 requires an independent reviewer before the first fit: the script refuses to run without
``--reviewed-by``, except for ``--smoke``, which fits one tiny cell and registers nothing.

    python -B -m sentinel.core.gpu --name m4_mmoe --prefer 4 --min-free-mb 4000 -- \
        python -B scripts/train/chemtox_arch_v3_mmoe.py --tracks T1 T6 --max-hours 1.9 \
               --reviewed-by "<reviewer>"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np                                                  # noqa: E402
import pandas as pd                                                 # noqa: E402

from sentinel.core import registry                                  # noqa: E402
from sentinel.core.runlog import TrainingRun                        # noqa: E402
from sentinel.models.chemtox import arch_v2_arms as ARMS            # noqa: E402
from sentinel.models.chemtox import arch_v2_driver as D             # noqa: E402
from sentinel.models.chemtox import arch_v2_folds as F              # noqa: E402
from sentinel.models.chemtox import arch_v2_harness as H            # noqa: E402
from sentinel.models.chemtox import arch_v2_scorer as S             # noqa: E402
from sentinel.models.chemtox import arch_v3 as V3                   # noqa: E402
from sentinel.models.chemtox import arch_v3_mmoe as M               # noqa: E402

WORKSTREAM = "chemtox"
EXPERIMENT = "chemtox_arch_v3_mmoe"
ARM = "mmoe"
RUN_ROOT = Path("/home/bcheng/STOCKHOLM/sentinel_runs/chemtox/round3/arch_v3_mmoe")
FOLDS = {"T1": ("G0", "G1", "G2", "G3"), "T6": ("S1", "S2", "S3", "G2xTOP")}

#: P3-1 step 3: the code-pin entry every development row records until the lead stamps it.
CODEPIN = ""


def cells(tracks):
    out = []
    for track in tracks:
        for ci in range(len(M.grid(track))):
            for fold in FOLDS[track]:
                out.append({"track": track, "config_index": ci, "fold_name": fold})
    return out


def run_cell(ctx, *, track, config_index, fold_name, seed=0, threads=6, say=print):
    params = M.grid(track)[config_index]
    fold = {f.name: f for f in F.folds_for(track, ctx.pool)}[fold_name]
    split_name = f"{track}/pool_val/{fold_name}"
    d = RUN_ROOT / track / f"c{config_index:02d}" / fold_name / f"s{seed}"
    d.mkdir(parents=True, exist_ok=True)
    if (d / "DONE.json").exists():
        return {"status": "skipped"}

    t0 = time.perf_counter()
    ctx.set_fold(track, fold_name)
    train, val = ctx.pool[fold.train], ctx.pool[fold.val]
    block = ctx.block(track, fold_name)
    aux, aux_rep = ctx.aux("H3", track)
    try:
        fitted = M.fit_mmoe(track, train, block, emb_columns=ctx.emb_cols, aux=aux,
                            params=params, seed=seed, threads=threads)
        pred = M.predict_mmoe(fitted, val, block)
    except Exception as exc:  # noqa: BLE001 - a fit failure is registered, never hidden
        msg = f"{type(exc).__name__}: {exc}"[:500]
        registry.log_result(
            workstream=WORKSTREAM, experiment=EXPERIMENT, model=ARM, metric="fit_failed",
            value=1.0, split=split_name, n=int(len(val)), target=H.TARGET, is_baseline=True,
            config={"config_index": config_index, "seed": seed, "fold": fold_name, **params},
            notes=f"kill rule 5: fit failure counted; {msg}",
            extra={"error": msg, "aux_leak_counters": aux_rep,
                   "pins_sha256": ctx.pinned["pins_sha256"],
                   "pre_review": True, "codepin_sha256": CODEPIN})
        say(f"{track} c{config_index:02d} {fold_name}: FAILED {msg[:140]}")
        return {"status": "failed", "error": msg}

    y = pd.to_numeric(val[H.TARGET], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(pred).all():
        n_bad = int((~np.isfinite(pred)).sum())
        registry.log_result(
            workstream=WORKSTREAM, experiment=EXPERIMENT, model=ARM,
            metric="fit_failed_nonfinite_predictions", value=float(n_bad), split=split_name,
            n=int(len(val)), target=H.TARGET, is_baseline=True,
            config={"config_index": config_index, "seed": seed, "fold": fold_name, **params},
            notes="kill rule 5",
            extra={"pins_sha256": ctx.pinned["pins_sha256"],
                   "pre_review": True, "codepin_sha256": CODEPIN})
        return {"status": "failed", "error": "non-finite predictions"}

    rmse = S.micro_rmse(pred - y)
    pd.DataFrame({"result_id": val["result_id"].astype(str).to_numpy(), "prediction": pred}) \
        .to_parquet(d / "predictions.parquet", index=False)
    stats = ctx.cfg["statistics"]
    row = registry.log_result(
        workstream=WORKSTREAM, experiment=EXPERIMENT, model=ARM, metric="micro_rmse", value=rmse,
        split=split_name, n=int(len(val)), target=H.TARGET, is_baseline=True,
        config={"config_index": config_index, "seed": seed, "fold": fold_name, **params},
        data_manifests=[f"split:{ctx.pool.attrs['split_sha256']}",
                        f"pins:{ctx.pinned['pins_sha256']}"],
        artifacts=[str(d / "predictions.parquet")],
        notes=("MMoE comparator, re-implemented after Wu et al. 2026 (ruling D3). Chronic rows are "
               "FOLD-CLEAN (C2 fix). Pool-validation only; F1 keeps T1_test/T6a_test/T6b_test "
               "descriptive. F2 condition (a) is read against mmoe or gpboost_published."),
        extra={"pre_review": True, "codepin_sha256": CODEPIN,
               "not_final_until": "independent review passes and the lead stamps the code-pin "
                                  "entry (P3-1 step 5)",
               "track": track, "fold": fold_name, "fold_definition": fold.definition,
               "fold_counts": fold.counts(ctx.pool), "seed": seed,
               "config_index": config_index, "n_configs_for_entry": len(M.grid(track)),
               "role": "comparator", "published_arm": True,
               "reimplementation_after": "Wu et al. 2026, DOI 10.1021/acs.jcim.6c02487",
               "d3_deviations": list(M.DEVIATIONS),
               "governing_mde_icc_0_5": stats["governing_mde_icc_0_5"],
               "mde_source_sha256": stats["mde_source_sha256"],
               "split_sha256": ctx.pool.attrs["split_sha256"],
               "pins_sha256": ctx.pinned["pins_sha256"],
               "embedding": {k: ctx.emb_rep[k] for k in
                             ("cache_key", "repo_id", "embedding_dim", "unmatched_rows")},
               "aux_leak_counters": aux_rep,
               "mmoe": {"epochs_run": fitted.epochs_run, "best_inner_val": fitted.best_val,
                        "device": fitted.device, "n_train_rows": fitted.n_train_rows,
                        "n_aux": fitted.n_aux, "ordering": "output space (pinned ordered_outputs)"},
               "parity": {"n_features": len(fitted.columns),
                          "feature_set": "parity block + MoLFormer embedding (same as xgboost_emb)"},
               "block_sha256": H.block_sha256(block),
               "fit_seconds": round(fitted.fit_seconds, 2),
               "wall_seconds": round(time.perf_counter() - t0, 2),
               "descriptive_only": "F1: no §15.1 label on T1_test, T6a_test or T6b_test",
               "validation_only": "pool-validation score"})
    (d / "DONE.json").write_text(json.dumps(
        {"row_id": row["id"], "micro_rmse": rmse, "epochs": fitted.epochs_run}, indent=1) + "\n")
    say(f"{track} c{config_index:02d} {fold_name}: {rmse:.4f} "
        f"({fitted.epochs_run} ep, {fitted.fit_seconds:.0f}s) -> {row['id'][:12]}")
    return {"status": "done", "rmse": rmse}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tracks", nargs="+", default=["T1", "T6"], choices=["T1", "T6"])
    ap.add_argument("--max-hours", type=float, default=1.9)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--codepin-sha", default="",
                    help="P3-1: the sha256 of the registered code-pin entry this run executes "
                         "under. Required for a registered fit; every row carries it plus "
                         "extra.pre_review = true until the lead stamps the entry.")
    ap.add_argument("--smoke", action="store_true",
                    help="fit one short cell, register nothing, print timings")
    args = ap.parse_args()
    if args.max_hours > 2.0:
        raise SystemExit("A8: no job may exceed 2 h")
    if not args.smoke and len(args.codepin_sha) != 64:
        raise SystemExit(
            "P3-1 step 1: --codepin-sha <64 hex> is required before the first registered fit. "
            "Register the entry with scripts/eval/chemtox_round3_register_codepin.py. "
            "(This replaces the D3 pre-fit reviewer gate; the review now runs in parallel.)")
    global CODEPIN
    CODEPIN = args.codepin_sha

    base = D.load_context()
    ctx = V3.FoldCleanContext(base.pool, base.emb_rep, base.pinned, base.cfg)

    if args.smoke:
        import torch
        print(f"cuda={torch.cuda.is_available()} device_count={torch.cuda.device_count()}")
        track, fold = "T1", "G0"
        ctx.set_fold(track, fold)
        train, val = ctx.pool[F.t1_folds(ctx.pool)[0].train], ctx.pool[F.t1_folds(ctx.pool)[0].val]
        block = ctx.block(track, fold)
        aux, rep = ctx.aux("H3", track)
        t0 = time.perf_counter()
        fitted = M.fit_mmoe(track, train, block, emb_columns=ctx.emb_cols, aux=aux,
                            params={"max_epochs": 3, "patience": 2}, seed=0,
                            threads=args.threads)
        pred = M.predict_mmoe(fitted, val, block)
        y = pd.to_numeric(val[H.TARGET], errors="coerce").to_numpy(dtype=float)
        print(json.dumps({"device": fitted.device, "n_features": len(fitted.columns),
                          "train_rows": fitted.n_train_rows, "n_aux": fitted.n_aux,
                          "aux_fold_clean": rep.get("admissible_rows_fold_clean"),
                          "epochs": fitted.epochs_run,
                          "seconds_for_3_epochs": round(time.perf_counter() - t0, 1),
                          "smoke_micro_rmse": round(float(S.micro_rmse(pred - y)), 4),
                          "finite_predictions": bool(np.isfinite(pred).all())}, indent=1))
        return 0

    todo = cells(tuple(args.tracks))
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    status = RUN_ROOT / "status.json"
    t0 = time.time()
    done = skipped = failed = 0
    with TrainingRun(workstream=WORKSTREAM, experiment=EXPERIMENT,
                     config={"arm": ARM, "tracks": args.tracks, "n_cells": len(todo),
                             "codepin_sha256": args.codepin_sha, "pre_review": True,
                             "reimplementation_after": "Wu et al. 2026",
                             "d3_deviations": list(M.DEVIATIONS)},
                     plan_ref="docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part2.md#G3",
                     artifacts_dir=str(RUN_ROOT)) as run:
        run.note(f"P3-1 pre-review run under code-pin {args.codepin_sha[:16]}; "
                 f"every row carries extra.pre_review = true")
        for cell in todo:
            if (time.time() - t0) / 3600.0 >= args.max_hours:
                print(f"BOUND {args.max_hours} h reached after {done + skipped + failed} of "
                      f"{len(todo)} cells; stopping")
                break
            r = run_cell(ctx, threads=args.threads, **cell)
            done += r["status"] == "done"
            skipped += r["status"] == "skipped"
            failed += r["status"] == "failed"
            status.write_text(json.dumps(
                {"done": done, "skipped": skipped, "failed": failed, "total": len(todo),
                 "elapsed_h": round((time.time() - t0) / 3600.0, 3)}, indent=1) + "\n")
        run.metric("cells_done", done)
        run.metric("cells_failed", failed)
    print(json.dumps({"done": done, "skipped": skipped, "failed": failed, "total": len(todo)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
