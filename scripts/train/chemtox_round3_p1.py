#!/usr/bin/env python
"""Round-3 **pool-validation** selection for P1 LADDER (A0-A4) and the TRIDENT-2 comparator.

Development work under **P3-1**: the code-pin entry is registered first, every row carries
``extra.pre_review = true`` and the entry's sha256, and nothing is final until the independent
review passes and the lead stamps the entry.

**Strict S3 isolation.** Each track is a separate experiment. The training side is the round-3
universe minus **every** row of that track's block, excluded by the structural key (hold-out unit
for T7, species for T8), and :func:`ladder_data.assert_track_isolation` is called **per fold on the
exact frame that is fitted**. No fitted object and no selection outcome crosses tracks: this script
runs one track per invocation and shares nothing between them.

**No block label is read.** The blocks are label-free parquets; the training side carries targets,
which is what development is allowed to use. Pool-validation folds are drawn inside the training
side only.

    python -B -m sentinel.core.gpu --name m4_p1 --prefer 4 --min-free-mb 4000 -- \
        python -B scripts/train/chemtox_round3_p1.py --track T7 --max-hours 1.9 \
               --codepin-sha <64 hex>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

from sentinel.core import registry                                   # noqa: E402
from sentinel.core.runlog import TrainingRun                         # noqa: E402
from sentinel.models.chemtox import arch_v2_harness as H             # noqa: E402
from sentinel.models.chemtox import arch_v2_scorer as S              # noqa: E402
from sentinel.models.chemtox import ladder as L                      # noqa: E402
from sentinel.models.chemtox import ladder_data as LD                # noqa: E402
from sentinel.models.chemtox import round3 as R3                     # noqa: E402
from sentinel.models.chemtox import trident2_reimpl as T2            # noqa: E402

WORKSTREAM = "chemtox"
RUN_ROOT = Path("/home/bcheng/STOCKHOLM/sentinel_runs/chemtox/round3/p1")
BLOCK_DIR = Path("/home/bcheng/STOCKHOLM/sentinel_data/processed/chemtox_round3")
N_FOLDS = 3
ARMS = ("p1_ladder_A3", "p1_ladder_A0", "p1_ladder_A1", "p1_ladder_A2", "p1_ladder_A4",
        "trident2_reimpl")


def experiment(track: str) -> str:
    return f"chemtox_round3_{track.lower()}_select"


def blocks_for(track: str) -> tuple[Path, Path]:
    return (BLOCK_DIR / f"chemtox_round3_{track}_natural.parquet",
            BLOCK_DIR / f"chemtox_round3_{track}_balanced.parquet")


def pool_folds(train: pd.DataFrame, track: str, n_folds: int = N_FOLDS) -> list[dict]:
    """Label-free pool-validation folds **inside the training side**, by the track's own unit.

    T7 holds out hold-out units, T8 holds out species, so the development folds mirror the block's
    own generalisation question instead of an easier one.
    """
    col = "holdout_unit" if track == "T7" else "latin_name"
    keys = np.array(sorted(train[col].astype(str).unique()))
    rng = np.random.default_rng(R3.SEED)
    rng.shuffle(keys)
    groups = np.array_split(keys, n_folds)
    out = []
    for i, g in enumerate(groups):
        val = train[col].astype(str).isin(set(g)).to_numpy()
        out.append({"name": f"F{i}", "val": val, "train": ~val,
                    "definition": f"leave-one-{col}-group-out, group {i} of {n_folds}, "
                                  f"seed {R3.SEED}"})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--track", required=True, choices=["T7", "T8"])
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--max-hours", type=float, default=1.9)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--n-configs", type=int, default=16)
    ap.add_argument("--codepin-sha", default="")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.max_hours > 2.0:
        raise SystemExit("A8: no job may exceed 2 h")
    if not args.smoke and len(args.codepin_sha) != 64:
        raise SystemExit("P3-1: --codepin-sha <64 hex> is required before the first registered fit")

    track = args.track
    nat, bal = blocks_for(track)
    for p in (nat, bal):
        if not p.is_file():
            raise SystemExit(f"missing frozen block {p}")

    # the block's own unit space, with targets; see ladder_data.round3_universe for why the
    # censored rows must be mapped into it rather than re-clustered with it
    universe, urep = LD.round3_universe(include_censored=True)
    arep = urep["units"]

    train_all, trep = LD.training_side(universe, track, natural_block=nat, balanced_block=bal)
    folds = pool_folds(train_all, track)
    # ---------------------------------------------------------------- no pretrained embedding
    # DECLARED DEVIATION (addendum 02 S2): round-3 arms use the parity block only, with NO
    # frozen MoLFormer block. Two reasons, both measured, not preferred:
    #   1. the cache covers the 2,010 structures of the arch-v2 pool; on the round-3 universe
    #      50,952 of 165,748 rows (31 %) had NO embedding and were silently zeroed, which is a
    #      worse input than none at all;
    #   2. the embedding lever is already measured NEGATIVE on our hardest clean track -
    #      rx_lightgbm 1.2650 against lightgbm_noemb 1.2080 on T1.
    # Parity (A4) is preserved because NO arm receives it, candidate or comparator.
    emb_cols: list[str] = []
    emb_rep = {"cache_key": "none", "repo_id": "none (declared deviation, addendum 02)",
               "embedding_dim": 0}
    unmatched = 0

    if args.smoke:
        f = folds[0]
        tr, va = train_all[f["train"]], train_all[f["val"]]
        LD.assert_track_isolation(tr, track, natural_block=nat, balanced_block=bal)
        block = H.ParityBlock().fit(tr)
        t0 = time.perf_counter()
        fitted = L.fit_ladder(tr, block, emb_columns=emb_cols, mode="A3",
                              params={"max_epochs": 3, "patience": 2}, seed=0,
                              threads=args.threads)
        pred = L.predict_ladder(fitted, va, block)
        y = pd.to_numeric(va[LD.TARGET], errors="coerce").to_numpy(dtype=float)
        print(json.dumps({"track": track, "training_rows": trep["training_rows"],
                          "fold_train": int(f["train"].sum()), "fold_val": int(f["val"].sum()),
                          "device": fitted.device, "n_features": len(fitted.columns),
                          "observations": fitted.n_obs,
                          "censored_fraction": round(fitted.censored_fraction, 4),
                          "two_sided_cells": fitted.interval_report.get("two_sided_cells"),
                          "seconds_for_3_epochs": round(time.perf_counter() - t0, 1),
                          "smoke_micro_rmse": round(float(S.micro_rmse(pred - y)), 4),
                          "finite": bool(np.isfinite(pred).all()),
                          "unmatched_embedding_rows": unmatched}, indent=1))
        return 0

    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    status = RUN_ROOT / f"status_{track}.json"
    cells = [{"arm": a, "ci": ci, "fold": f["name"]}
             for a in args.arms
             for ci in range(1 if a == "p1_ladder_A1" and False else
                             (len(T2.grid(8)) if a == "trident2_reimpl" else args.n_configs))
             for f in folds]
    t0 = time.time()
    done = skipped = failed = 0
    with TrainingRun(workstream=WORKSTREAM, experiment=experiment(track),
                     config={"track": track, "arms": args.arms, "n_cells": len(cells),
                             "codepin_sha256": args.codepin_sha, "pre_review": True,
                             "n_folds": N_FOLDS, "seed": R3.SEED},
                     plan_ref="docs/preregistration/chemtox_round3_addendum_02.md",
                     artifacts_dir=str(RUN_ROOT)) as run:
        run.note(f"S3: training side {trep['training_rows']} rows, excluded by "
                 f"{trep['excluded_by']} ({trep.get('n_units_excluded', trep.get('n_species_excluded'))})")
        fold_by_name = {f["name"]: f for f in folds}
        for cell in cells:
            if (time.time() - t0) / 3600.0 >= args.max_hours:
                print(f"BOUND {args.max_hours} h after {done + skipped + failed} of {len(cells)}")
                break
            arm, ci, fname = cell["arm"], cell["ci"], cell["fold"]
            d = RUN_ROOT / track / arm / f"c{ci:02d}" / fname
            d.mkdir(parents=True, exist_ok=True)
            if (d / "DONE.json").exists():
                skipped += 1
                continue
            f = fold_by_name[fname]
            tr, va = train_all[f["train"]], train_all[f["val"]]
            # S3, per fold, on the exact frame that is fitted
            LD.assert_track_isolation(tr, track, natural_block=nat, balanced_block=bal)
            block = H.ParityBlock().fit(tr)
            split_name = f"{track}/pool_val/{fname}"
            try:
                if arm == "trident2_reimpl":
                    params = T2.grid(8)[ci]
                    fitted = T2.fit_trident2(tr, block, emb_columns=emb_cols, params=params,
                                             seed=0, threads=args.threads)
                    pred = T2.predict_trident2(fitted, va, block)
                    detail = {"epochs_run": fitted.epochs_run, "rows": fitted.n_rows,
                              "rows_by_task": fitted.rows_by_task,
                              "deviations": list(T2.DEVIATIONS)}
                else:
                    mode = arm.split("_")[-1]
                    params = L.grid(args.n_configs)[ci]
                    fitted = L.fit_ladder(tr, block, emb_columns=emb_cols, mode=mode,
                                          params=params, seed=0, threads=args.threads)
                    pred = L.predict_ladder(fitted, va, block)
                    detail = {"epochs_run": fitted.epochs_run, "observations": fitted.n_obs,
                              "censored_fraction": round(fitted.censored_fraction, 4),
                              "interval_report": fitted.interval_report}
            except Exception as exc:                                # noqa: BLE001
                msg = f"{type(exc).__name__}: {exc}"[:500]
                registry.log_result(
                    workstream=WORKSTREAM, experiment=experiment(track), model=arm,
                    metric="fit_failed", value=1.0, split=split_name, n=int(f["val"].sum()),
                    target=LD.TARGET, config={"config_index": ci, "fold": fname, "seed": 0},
                    notes=f"kill rule 5: fit failure counted; {msg}",
                    extra={"pre_review": True, "codepin_sha256": args.codepin_sha,
                           "track": track, "error": msg})
                failed += 1
                print(f"{track} {arm} c{ci:02d} {fname}: FAILED {msg[:120]}")
                continue
            y = pd.to_numeric(va[LD.TARGET], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(pred) & np.isfinite(y)
            if not ok.all():
                registry.log_result(
                    workstream=WORKSTREAM, experiment=experiment(track), model=arm,
                    metric="fit_failed_nonfinite_predictions", value=float((~ok).sum()),
                    split=split_name, n=int(f["val"].sum()), target=LD.TARGET,
                    config={"config_index": ci, "fold": fname, "seed": 0},
                    notes="kill rule 5",
                    extra={"pre_review": True, "codepin_sha256": args.codepin_sha,
                           "track": track})
                failed += 1
                continue
            rmse = S.micro_rmse(pred - y)
            pd.DataFrame({"result_id": va["result_id"].astype(str).to_numpy(),
                          "prediction": pred}).to_parquet(d / "predictions.parquet", index=False)
            row = registry.log_result(
                workstream=WORKSTREAM, experiment=experiment(track), model=arm,
                metric="micro_rmse", value=rmse, split=split_name, n=int(ok.sum()),
                target=LD.TARGET, is_baseline=(arm != "p1_ladder_A3"),
                config={"config_index": ci, "fold": fname, "seed": 0, **params},
                artifacts=[str(d / "predictions.parquet")],
                notes=("round-3 pool-validation development under P3-1 (pre-review). Strict S3 "
                       "isolation: the training side excludes every row of this track's block by "
                       "its structural key, asserted per fold. No block label is read. Nothing is "
                       "final until the review passes and the lead stamps the code-pin entry."),
                extra={"pre_review": True, "codepin_sha256": args.codepin_sha,
                       "track": track, "arm": arm, "fold": fname,
                       "fold_definition": f["definition"],
                       "fold_rows": {"train": int(f["train"].sum()),
                                     "val": int(f["val"].sum())},
                       "s3_isolation": "asserted per fold on the fitted frame",
                       "training_side": trep, "universe": urep, "units": arep,
                       "committed_effect": R3.COMMITTED_EFFECT,
                       "block_mde_icc1": (0.0444 if track == "T7" else 0.0463),
                       "embedding": {k: emb_rep[k] for k in
                                     ("cache_key", "repo_id", "embedding_dim")},
                       "detail": detail,
                       "fit_seconds": round(fitted.fit_seconds, 2),
                       "not_final_until": "independent review passes and the lead stamps the "
                                          "code-pin entry (P3-1 step 5)"})
            (d / "DONE.json").write_text(json.dumps({"row_id": row["id"], "rmse": rmse}) + "\n")
            done += 1
            print(f"{track} {arm} c{ci:02d} {fname}: {rmse:.4f} "
                  f"({fitted.fit_seconds:.0f}s) -> {row['id'][:12]}")
            status.write_text(json.dumps(
                {"track": track, "done": done, "skipped": skipped, "failed": failed,
                 "total": len(cells),
                 "elapsed_h": round((time.time() - t0) / 3600.0, 3)}, indent=1) + "\n")
        run.metric("cells_done", done)
        run.metric("cells_failed", failed)
    print(json.dumps({"track": track, "done": done, "skipped": skipped, "failed": failed,
                      "total": len(cells)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
