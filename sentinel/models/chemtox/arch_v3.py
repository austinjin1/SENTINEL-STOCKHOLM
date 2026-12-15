"""The C2 re-run: ``r3_multitask_stack_gbm`` refitted on **fold-clean** auxiliary rows.

New module, nothing pinned edited. It reuses the v2 context, folds, grid, harness and parity block
unchanged — the only difference from the superseded round is where the auxiliary rows come from
(:mod:`arch_v3_aux`), which is exactly the single variable the re-run is meant to isolate.

Registry
--------
Rows land under experiment :data:`EXPERIMENT` = ``chemtox_arch_v3_select``, never mixed with the
1,384 ``chemtox_arch_v2_select`` rows. Each row carries ``supersedes`` pointing at the v2 cell it
replaces when that cell can be identified, plus the fold-clean counters.

Garden-of-forking-paths controls (round-3 amendment GF-1…GF-8)
--------------------------------------------------------------
The leaky selection has been seen, so the re-run is a **test, not a search**: the arm, the grid, the
folds, the seed and the ranking rule are all the pinned v2 ones, and nothing here chooses anything.
``PREDICTION`` records the directional prediction registered before the first cell ran.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.core import registry
from sentinel.core.runlog import TrainingRun
from sentinel.models.chemtox import arch_v2_arms as ARMS
from sentinel.models.chemtox import arch_v2_driver as D
from sentinel.models.chemtox import arch_v2_grid as GRID
from sentinel.models.chemtox import arch_v2_harness as H
from sentinel.models.chemtox import arch_v2_scorer as S
from sentinel.models.chemtox import arch_v3_aux as AUX

__all__ = ["EXPERIMENT", "WORKSTREAM", "ARM", "PREDICTION", "RUN_ROOT", "FoldCleanContext",
           "run_cell", "cell_list"]

WORKSTREAM = "chemtox"
EXPERIMENT = "chemtox_arch_v3_select"
ARM = "r3_multitask_stack_gbm"
RUN_ROOT = Path("/home/bcheng/STOCKHOLM/sentinel_runs/chemtox/round3/arch_v3_select")

#: Registered before the first cell, per GF-4. A miss is informative in either direction.
PREDICTION = ("after the per-fold auxiliary rebuild, R3's T1 best-config fold-mean rises from "
              "1.0057 into 1.15-1.30, and its paired difference against lightgbm_noemb (1.2080) "
              "on T1 falls inside +/-0.05")


class FoldCleanContext(D.Context):
    """``D.Context`` with a **fold-scoped** auxiliary cache. This is the whole of the C2 fix."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._fold_aux: dict = {}
        self._fold: tuple[str, str] | None = None

    def set_fold(self, track: str, fold_name: str) -> None:
        self._fold = (track, fold_name)

    def aux(self, target: str, track: str):
        if self._fold is None:
            raise AUX.FoldLeakError(
                "arch_v3 refuses a track-level auxiliary load: call set_fold() first (C2)")
        ftrack, fold_name = self._fold
        if ftrack != track:
            raise AUX.FoldLeakError(f"fold is set for {ftrack}, asked for {track}")
        if target != "H3":
            # unchanged from v2: the guarded H2 reader returns no censor_kind, so R2 gets nothing
            return super().aux(target, track)
        key = (target, track, fold_name)
        if key not in self._fold_aux:
            rows, rep = AUX.load_fold_clean_auxiliary(target, track, fold_name, self.pool)
            rows, unmatched = H.attach_embedding(
                rows, H.embedding_table(self.emb_rep["cache_key"]))
            keep = {k: v for k, v in rep.items()
                    if str(k).startswith("removed_") or k in (
                        "admissible_rows", "admissible_rows_fold_clean", "rows_before_fold_filter",
                        "admissible_chemicals_fold_clean", "max_duration_h", "report_path",
                        "fold_report_path", "fold_exclusion", "fold_clean_by", "c2_fix")}
            keep["embedding_unmatched_rows"] = unmatched
            self._fold_aux[key] = (rows, keep)
        return self._fold_aux[key]


def cell_list(tracks=("T1", "T6")) -> list[dict]:
    """Every (track, config_index, fold) cell of the single re-run arm, in the declared order."""
    cfg = ARMS.load_config()
    cells: list[dict] = []
    for track in tracks:
        es = ARMS.entries(cfg, track)
        if ARM not in es:
            continue
        grid = GRID.grid(ARM, track)
        pool_folds = ("G0", "G1", "G2", "G3") if track == "T1" else ("S1", "S2", "S3", "G2xTOP")
        for ci in range(len(grid)):
            for fold in pool_folds:
                cells.append({"track": track, "entry": ARM, "config_index": ci,
                              "fold_name": fold, "seed": 0})
    return cells


def _v2_row_id(track: str, fold_name: str, config_index: int, seed: int,
               registry_path=None) -> str | None:
    """The ``chemtox_arch_v2_select`` cell this one supersedes, if it can be identified."""
    from sentinel.core import paths
    path = Path(registry_path or paths.REGISTRY_PATH)
    split = f"{track}/pool_val/{fold_name}"
    found = None
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line or "chemtox_arch_v2_select" not in line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (r.get("experiment") == "chemtox_arch_v2_select" and r.get("model") == ARM
                    and r.get("split") == split and r.get("metric") == "micro_rmse"):
                c = r.get("config") or {}
                if int(c.get("config_index", -1)) == config_index and int(c.get("seed", -1)) == seed:
                    found = r["id"]
    return found


def run_cell(ctx: FoldCleanContext, *, track: str, config_index: int, fold_name: str,
             seed: int = 0, threads: int = 6, say=print) -> dict:
    """Fit one configuration of R3 on one fold with fold-clean auxiliary rows, score, register."""
    es = ARMS.entries(ctx.cfg, track)
    spec = es[ARM]
    grid = GRID.grid(ARM, track)
    params = grid[config_index]
    from sentinel.models.chemtox import arch_v2_folds as F
    fold = {f.name: f for f in F.folds_for(track, ctx.pool)}[fold_name]
    cell_track = "T6b" if fold_name.endswith("xTOP") else track
    split_name = f"{track}/pool_val/{fold_name}"
    d = RUN_ROOT / track / ARM / f"c{config_index:02d}" / fold_name / f"s{seed}"
    d.mkdir(parents=True, exist_ok=True)
    if (d / "DONE.json").exists():
        return {"status": "skipped", "reason": "DONE marker"}

    t0 = time.perf_counter()
    ctx.set_fold(track, fold_name)
    train, val = ctx.pool[fold.train], ctx.pool[fold.val]
    block = ctx.block(track, fold_name)
    aux, aux_rep = ctx.aux("H3", track)

    try:
        fitted = H.fit_entry(ARM, track, train, block, emb_columns=ctx.emb_cols, aux=aux,
                             seed=seed, threads=threads, params=params)
        pred = H.predict_entry(fitted, val, block)
    except Exception as exc:  # noqa: BLE001 - a fit failure is registered, never hidden
        msg = f"{type(exc).__name__}: {exc}"[:500]
        registry.log_result(
            workstream=WORKSTREAM, experiment=EXPERIMENT, model=ARM, metric="fit_failed",
            value=1.0, split=split_name, n=int(len(val)), target=H.TARGET,
            config={"config_index": config_index, "seed": seed, "fold": fold_name, **params},
            notes=f"C2 re-run; kill rule 5: fit failure counted; {msg}",
            extra={"error": msg, "aux_leak_counters": aux_rep,
                   "pins_sha256": ctx.pinned["pins_sha256"]})
        say(f"{track} c{config_index:02d} {fold_name}: FAILED {msg[:140]}")
        return {"status": "failed", "error": msg}

    y = pd.to_numeric(val[H.TARGET], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(pred).all():
        n_bad = int((~np.isfinite(pred)).sum())
        registry.log_result(
            workstream=WORKSTREAM, experiment=EXPERIMENT, model=ARM,
            metric="fit_failed_nonfinite_predictions", value=float(n_bad), split=split_name,
            n=int(len(val)), target=H.TARGET,
            config={"config_index": config_index, "seed": seed, "fold": fold_name, **params},
            notes="C2 re-run; kill rule 5",
            extra={"aux_leak_counters": aux_rep, "pins_sha256": ctx.pinned["pins_sha256"]})
        return {"status": "failed", "error": "non-finite predictions"}

    rmse = S.micro_rmse(pred - y)
    pd.DataFrame({"result_id": val["result_id"].astype(str).to_numpy(), "prediction": pred}) \
        .to_parquet(d / "predictions.parquet", index=False)
    superseded = _v2_row_id(track, fold_name, config_index, seed)
    stats = ctx.cfg["statistics"]
    row = registry.log_result(
        workstream=WORKSTREAM, experiment=EXPERIMENT, model=ARM, metric="micro_rmse", value=rmse,
        split=split_name, n=int(len(val)), target=H.TARGET, is_baseline=spec["role"] != "candidate",
        config={"config_index": config_index, "seed": seed, "fold": fold_name, **params},
        data_manifests=[f"split:{ctx.pool.attrs['split_sha256']}",
                        f"pins:{ctx.pinned['pins_sha256']}"],
        artifacts=[str(d / "predictions.parquet")],
        supersedes=superseded,
        notes=("C2 fix re-run on FOLD-CLEAN auxiliary rows (review REVIEW_REPORT_CODEBASE_"
               "2026-11-24 C2). The superseded chemtox_arch_v2_select cell is inadmissible for "
               "selection. Pool-validation only; F1 keeps T1_test/T6a_test/T6b_test descriptive."),
        extra={"five_figures": ctx.five, "track": track, "cell_track": cell_track,
               "fold": fold_name, "fold_definition": fold.definition,
               "fold_counts": fold.counts(ctx.pool),
               "governing_mde_icc_0_5": stats["governing_mde_icc_0_5"],
               "mde_source_sha256": stats["mde_source_sha256"],
               "seed": seed, "config_index": config_index, "n_configs_for_entry": len(grid),
               "role": spec["role"], "kind": spec["kind"],
               "split_sha256": ctx.pool.attrs["split_sha256"],
               "pins_sha256": ctx.pinned["pins_sha256"],
               "embedding": {k: ctx.emb_rep[k] for k in
                             ("cache_key", "repo_id", "embedding_dim", "unmatched_rows")},
               "aux_leak_counters": aux_rep,
               "c2_fix": "per-fold auxiliary rebuild; arch_v3_aux.load_fold_clean_auxiliary",
               "registered_prediction": PREDICTION,
               "superseded_v2_row": superseded,
               "parity": {k: v for k, v in H.parity_record(fitted).items() if k != "features"},
               "block_sha256": H.block_sha256(block),
               "fit_seconds": round(fitted.fit_seconds, 2),
               "wall_seconds": round(time.perf_counter() - t0, 2),
               "descriptive_only": "F1: no §15.1 label on T1_test, T6a_test or T6b_test",
               "validation_only": "pool-validation score; never compared with ADORE-CV or T2"})
    (d / "DONE.json").write_text(json.dumps(
        {"row_id": row["id"], "micro_rmse": rmse, "supersedes": superseded,
         "aux_rows": aux_rep.get("admissible_rows_fold_clean")}, indent=1) + "\n")
    say(f"{track} c{config_index:02d} {fold_name}: {rmse:.4f} "
        f"(aux {aux_rep.get('admissible_rows_fold_clean')}) -> {row['id'][:12]}")
    return {"status": "done", "rmse": rmse, "row_id": row["id"],
            "wall_seconds": time.perf_counter() - t0}
