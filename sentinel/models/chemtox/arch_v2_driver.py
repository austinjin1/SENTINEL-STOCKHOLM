"""One pool-validation fit, scored and registered: the shared body of the single-configuration
script and the sequential CPU queue (lead ruling 2026-11-14: option (c), run in full).

Rules enforced here, never by the operator: rows only through the guard; folds from
``arch_v2_folds``; configurations from ``arch_v2_grid``; no re-fit of a (track, entry, config,
fold, seed) that has a registry row or a ``DONE.json``; a non-finite prediction is a registered
FAILURE (kill rule 5); every registry row carries the §5.5 figures, the governing MDEs, the seed,
the AUX-LEAK counters, the split and pins sha256 and the §4.1 parity record. The T6b combined fold
``G2xTOP`` is scored as its own cell and is never averaged into the T6 mean (lead ruling).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.core import paths, registry
from sentinel.models.chemtox import arch_v2_arms as ARMS
from sentinel.models.chemtox import arch_v2_folds as F
from sentinel.models.chemtox import arch_v2_grid as GRID
from sentinel.models.chemtox import arch_v2_harness as H
from sentinel.models.chemtox import arch_v2_scorer as S

__all__ = ["EXPERIMENT", "WORKSTREAM", "SELECT_ROOT", "Context", "load_context", "job_list",
           "registry_has", "run_fold"]

EXPERIMENT = "chemtox_arch_v2_select"
WORKSTREAM = "chemtox"
SELECT_ROOT = paths.RUNS_ROOT / "chemtox" / "arch_v2" / "pool" / "select"

#: Declared run order within a track: the mandatory references first (§4.2), then the fixed
#: baselines, the other comparators, and the candidates last.
ORDER = {
    "T1": ("trivial_global_mean", "trivial_per_species_mean", "trivial_per_chemical_mean",
           "r1_monotone_gbm", "r2_aft_gbm", "r3_multitask_stack_gbm",
           "lightgbm_noemb", "xgboost_emb", "rf_emb", "rx_lightgbm", "rx_catboost"),
    "T6": ("trivial_global_mean", "trivial_per_species_mean", "trivial_per_chemical_mean",
           "trivial_per_species_x_band_mean", "haber_rule", "nearest_duration_carry_forward",
           "r1_monotone_gbm", "r2_aft_gbm", "r3_multitask_stack_gbm",
           "xgboost_emb_dur", "rf_emb_dur", "rx_lightgbm_dur"),
}


class Context:
    """Everything loaded once per process: pool, embedding, folds, config, aux rows per track."""

    def __init__(self, pool, emb_rep, pinned, cfg):
        self.pool, self.emb_rep, self.pinned, self.cfg = pool, emb_rep, pinned, cfg
        self.caps = ARMS.validate_caps(cfg)
        self.emb_cols = [c for c in pool.columns if c.startswith("emb_")]
        self.folds = {t: {f.name: f for f in F.folds_for(t, pool)} for t in ("T1", "T6")}
        self._aux: dict = {}
        self._blocks: dict = {}
        self.five = {"searched_T1": self.caps["T1"]["searched_total"],
                     "searched_T6": self.caps["T6"]["searched_total"],
                     "fixed": self.caps["T1"]["fixed_configurations"] + self.caps["T6"]["fixed_configurations"],
                     "ablations": self.caps["ablations_fixed"], "grand_total": self.caps["grand_total"]}

    def aux(self, target: str, track: str):
        """Guarded H3 rows per track, loaded once; H2 is not used (no censor_kind through the guard)."""
        key = (target, track)
        if key not in self._aux:
            from sentinel.models.chemtox import arch_v2_guard as G
            if target != "H3":
                self._aux[key] = (None, {target: "not used: the guarded reader returns no censor_kind "
                                                  "(reported to the lead; R2 is the uncensored-pool AFT)"})
            else:
                rows, rep = G.load_auxiliary_rows("H3", track)
                rows, unmatched = H.attach_embedding(rows, H.embedding_table(self.emb_rep["cache_key"]))
                keep = {k: v for k, v in rep.items() if str(k).startswith("removed_")
                        or k in ("admissible_rows", "max_duration_h", "report_path")}
                keep["embedding_unmatched_rows"] = unmatched
                self._aux[key] = (rows, keep)
        return self._aux[key]

    def block(self, track: str, fold_name: str) -> H.ParityBlock:
        """The parity block fitted on a fold's training rows, cached per fold."""
        key = (track, fold_name)
        if key not in self._blocks:
            fold = self.folds[track][fold_name]
            self._blocks[key] = H.ParityBlock().fit(self.pool[fold.train])
        return self._blocks[key]


def load_context() -> Context:
    from sentinel.models.chemtox import arch_v2_guard as G
    pinned = G.verify_freeze()
    pool, emb_rep = H.load_pool_with_embedding()
    return Context(pool, emb_rep, pinned, ARMS.load_config())


def job_list(tracks=("T1", "T6"), *, entries=None) -> list[dict]:
    """Every (track, entry, config_index, fold) of the CPU entries, in the declared order."""
    cfg = ARMS.load_config()
    jobs = []
    for track in tracks:
        es = ARMS.entries(cfg, track)
        for entry in ORDER[track]:
            if entries and entry not in entries:
                continue
            if entry not in H.CPU_ENTRIES[track]:
                raise ValueError(f"{entry} is not a CPU entry of {track}")
            n = int(es[entry]["configs"]) if entry in GRID._FAMILY else 1
            fold_names = ["G0", "G1", "G2", "G3"] if track == "T1" else ["S1", "S2", "S3", "G2xTOP"]
            for i in range(n):
                for fname in fold_names:
                    jobs.append({"track": track, "entry": entry, "config_index": i, "fold": fname})
    return jobs


def registry_has(reg: Path, *, entry: str, split: str, config_index: int, seed: int) -> bool:
    if not reg.is_file():
        return False
    with open(reg) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("experiment") != EXPERIMENT or r.get("model") != entry or r.get("split") != split:
                continue
            c = r.get("config") or {}
            if int(c.get("config_index", -1)) == config_index and int(c.get("seed", -1)) == seed:
                return True
    return False


def _reported_only(frame, pred, y):
    r = pred - y
    ss_res = float(np.sum(r * r))
    ss_tot = float(np.sum((y - y.mean()) ** 2))

    def macro(by):
        g = pd.Series(r * r, index=frame.index).groupby(frame[by].astype(str)).mean()
        return float(np.sqrt(g).mean())
    return {"mae": float(np.mean(np.abs(r))), "bias": float(np.mean(r)),
            "r2": (1.0 - ss_res / ss_tot) if ss_tot > 0 else None,
            "within_1_log": float(np.mean(np.abs(r) <= 1.0)),
            "macro_rmse_by_chemical": macro("test_cas"), "macro_rmse_by_species": macro("latin_name")}


def run_fold(ctx: Context, *, track: str, entry: str, config_index: int, fold_name: str,
             seed: int = 0, threads: int = 6, say=print) -> dict:
    """Fit one configuration on one fold, predict its validation rows, score, register.

    Returns ``{"status": "done"|"skipped"|"failed", ...}`` with timings. Never raises on a fit
    failure: it registers it (kill rule 5) and returns.
    """
    es = ARMS.entries(ctx.cfg, track)
    spec = es[entry]
    grid = GRID.grid(entry, track) if entry in GRID._FAMILY else [{}]
    params = grid[config_index]
    fold = ctx.folds[track][fold_name]
    cell_track = "T6b" if fold_name == "G2xTOP" else track
    split_name = f"{track}/pool_val/{fold_name}"
    d = SELECT_ROOT / track / entry / f"c{config_index:02d}" / fold_name / f"s{seed}"
    d.mkdir(parents=True, exist_ok=True)
    done = d / "DONE.json"
    if done.exists() or registry_has(paths.REGISTRY_PATH, entry=entry, split=split_name,
                                      config_index=config_index, seed=seed):
        return {"status": "skipped", "reason": "already registered"}

    t0 = time.perf_counter()
    train, val = ctx.pool[fold.train], ctx.pool[fold.val]
    block = ctx.block(track, fold_name)
    aux, aux_rep = (None, {})
    need = H.needs_aux(entry)
    if need:
        aux, aux_rep = ctx.aux(need, track)
    try:
        fitted = H.fit_entry(entry, track, train, block, emb_columns=ctx.emb_cols, aux=aux,
                             seed=seed, threads=threads, params=params)
        pred = H.predict_entry(fitted, val, block)
    except Exception as exc:  # noqa: BLE001 — a fit failure is registered, never hidden
        msg = f"{type(exc).__name__}: {exc}"[:500]
        registry.log_result(workstream=WORKSTREAM, experiment=EXPERIMENT, model=entry,
                            metric="fit_failed", value=1.0, split=split_name, n=int(len(val)),
                            target=H.TARGET,
                            config={"config_index": config_index, "seed": seed, "fold": fold_name, **params},
                            notes=f"kill rule 5: fit failure counted; {msg}",
                            extra={"five_figures": ctx.five, "pins_sha256": ctx.pinned["pins_sha256"],
                                   "error": msg})
        say(f"{track} {entry} c{config_index:02d} {fold_name}: FAILED {msg[:160]}")
        return {"status": "failed", "error": msg, "wall_seconds": time.perf_counter() - t0}
    y = pd.to_numeric(val[H.TARGET], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(pred).all():
        n_bad = int((~np.isfinite(pred)).sum())
        registry.log_result(workstream=WORKSTREAM, experiment=EXPERIMENT, model=entry,
                            metric="fit_failed_nonfinite_predictions", value=float(n_bad),
                            split=split_name, n=int(len(val)), target=H.TARGET,
                            config={"config_index": config_index, "seed": seed, "fold": fold_name, **params},
                            notes="kill rule 5: a fit failure is reported, its configuration counted",
                            extra={"five_figures": ctx.five, "pins_sha256": ctx.pinned["pins_sha256"]})
        say(f"{track} {entry} c{config_index:02d} {fold_name}: {n_bad} non-finite predictions -> FAILURE")
        return {"status": "failed", "error": "non-finite predictions", "wall_seconds": time.perf_counter() - t0}
    rmse = S.micro_rmse(pred - y)
    parity = H.parity_record(fitted)
    pred_path = d / "predictions.parquet"
    pd.DataFrame({"result_id": val["result_id"].astype(str).to_numpy(), "prediction": pred}) \
        .to_parquet(pred_path, index=False)
    stats = ctx.cfg["statistics"]
    extra = {"five_figures": ctx.five, "track": track, "cell_track": cell_track, "fold": fold_name,
             "fold_definition": fold.definition, "fold_counts": fold.counts(ctx.pool),
             "t6b_fold_in_t6_mean": False,
             "governing_mde_icc_0_5": stats["governing_mde_icc_0_5"],
             "mde_source_sha256": stats["mde_source_sha256"],
             "seed": seed, "config_index": config_index, "n_configs_for_entry": len(grid),
             "role": spec["role"], "kind": spec["kind"],
             "split_sha256": ctx.pool.attrs["split_sha256"], "pins_sha256": ctx.pinned["pins_sha256"],
             "embedding": {k: ctx.emb_rep[k] for k in ("cache_key", "repo_id", "embedding_dim", "unmatched_rows")},
             "aux_leak_counters": aux_rep,
             "parity": {k: v for k, v in parity.items() if k != "features"},
             "block_sha256": H.block_sha256(block), "reported_only": _reported_only(val, pred, y),
             "fit_seconds": round(fitted.fit_seconds, 2),
             "wall_seconds": round(time.perf_counter() - t0, 2),
             "descriptive_only": "F1: no §15.1 label is available on T1_test, T6a_test or T6b_test",
             "validation_only": "pool-validation score (C-3); never compared with ADORE-CV or T2 numbers"}
    row = registry.log_result(
        workstream=WORKSTREAM, experiment=EXPERIMENT, model=entry, metric="micro_rmse", value=rmse,
        split=split_name, n=int(len(val)), target=H.TARGET, is_baseline=spec["role"] != "candidate",
        config={"config_index": config_index, "seed": seed, "fold": fold_name, **params},
        data_manifests=[f"split:{ctx.pool.attrs['split_sha256']}", f"pins:{ctx.pinned['pins_sha256']}"],
        artifacts=[str(pred_path)], notes=f"arch-v2 pool validation {track} {fold_name}", extra=extra)
    fd = os.open(done, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    with os.fdopen(fd, "w") as fh:
        json.dump({"registry_id": row["id"], "micro_rmse": rmse, "n_val": int(len(val)),
                   "fit_seconds": extra["fit_seconds"], "wall_seconds": extra["wall_seconds"]}, fh, indent=1)
    say(f"{track} {entry} c{config_index:02d} {fold_name}: micro_rmse {rmse:.4f} on {len(val)} rows "
        f"(fit {fitted.fit_seconds:.1f} s, wall {extra['wall_seconds']:.1f} s) registry {row['id']}")
    return {"status": "done", "micro_rmse": rmse, "fit_seconds": fitted.fit_seconds,
            "wall_seconds": extra["wall_seconds"], "registry_id": row["id"]}
