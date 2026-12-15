#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M5-F UK development design (protocol ``bioassess_f_protocol.md`` §9.4; gates G5 and G10).

Allowed UK rows only; no French file is read. Leave-one-area-out: training = UK rows up to 2015 outside the area
(1-km buffer), pseudo-test = ``pool_fit`` invertebrate rows of the area dated 2016-2020. References first (G5),
then #7 ``ma_zs`` and #8 ``ens_zs`` (seed 0). Every fit passes ``UKDev.assert_fit_ids`` -> ``ftrack.assert_fit_ids(``.

Stages (each resumable; a unit that has its prediction file is skipped):

    design                         build and store the design and the fold report (counts only)
    refs    --models a,b [--areas x,y]      comparators / B2 members, one file per (model, area)
    ma      [--areas x,y] [--chunk-epochs N] [--time-only E]   #7 fits (GPU through the lock helper)
    table                          scores of every stored model on the pseudo-test rows; #8 = mean of its members

GPU stages are started through the lock helper:

    SENTINEL_GPUS=$(python -c "from sentinel.models.bioassess import ftrack as F; \
        print(','.join(map(str, F.unoccupied_gpus())))") \
    python -m sentinel.core.gpu --name m5f_ukdev --min-free-mb 9000 -- \
        python -B scripts/eval/bioassess_f_ukdev.py ma --areas ... --chunk-epochs N

Exit codes: 0 done; 3 time limit reached (run again).

**Round 3** (amendment §3, stamp row d4b69570d340; rulings part 3, P3-1):
* `refs` and `table` run only under a registered code-pin entry, named by ``--codepin-sha``
  (``ftrack.assert_codepin``).
* They write and read ``pred_r3/``. The November predictions in ``pred/`` stay as the pinned record.
* `refs` fits non-TabPFN comparators only. Before each fit it asserts the parity row count of amendment §3.2 and
  stops on any mismatch. The count, the column blocks and the label id go into each unit file.
* Every registry row carries ``extra.pre_review = true`` and the code-pin sha256.
* `ma` fits #7 `ma_zs` and #10 `ma_zs_inv` only (lead ruling of 2026-12-08; addendum_06). It prints no inner-
  validation number, writes to ``pred_r3/`` and is never scored.
* ``--candidates`` (addendum_10; lead ruling T-2 lifted B2's wait for the TabPFN-2.5 / 3.5 comparators, which are
  cancelled) scores #7, #10 and #8 only:
  - after the lead's G4 row;
  - with every UK reference (G5, ``UK_REFERENCES_R3``; no TabPFN model, by the lead's ruling e84863dd805e) stored
    for every area and every final F-Z target;
  - with the MEMLM / MEMLMc cost rows logged (amendment §3.3).
  It scores over the final F-Z targets of the split file (amendment §5).
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.core.registry import log_result
from sentinel.core.runlog import TrainingRun
from sentinel.models.bioassess import bioset_ma as MA
from sentinel.models.bioassess import fdata as FD
from sentinel.models.bioassess import fdev as FV
from sentinel.models.bioassess import ftrack as F

PLAN = "bioassess_f_protocol.md v1 §9.4 UK development design (seed 0)"
DATA = ["uk_ea_ecology", "taxonomy_harmonised"]
SPLIT = "ukdev: leave-one-area-out, UK <= 2015 train, UK 2016-20 pool_fit pseudo-test"
OUT = FV.UKDEV_DIR
PRIMARY = list(FD.PRIMARY["F-Z"])


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_dev() -> FV.UKDev:
    f = OUT / "design.pkl"
    if not f.exists():
        raise SystemExit("run the 'design' stage first")
    with open(f, "rb") as fh:                       # our own file, written by the 'design' stage below
        D, role = pickle.load(fh)
    return FV.UKDev(D, role)


PRED_R3 = OUT / "pred_r3"
CLOSED_R3 = ("ma_", "ens_", "tabpfn", "b2_tabpfn", "memlm")    # B2 / P3-1: not fitted here in round 3; MEMLM: French
NOT_TABLED_R3 = ("ma_", "ens_", "tabpfn", "b2_tabpfn")         # candidates only with --candidates; no TabPFN model is
# ever tabled (lead ruling of 2026-12-08, row e84863dd805e: no TabPFN anywhere, not even as a comparator).
EXPERIMENT_R3 = "bioassess_f/ukdev_r3"
UK_MA_RECIPES = ("ma_zs", "ma_zs_inv")                         # #7 and its signature switch #10 (F-Z)
# The optional ablation of #7 (amendment §5; dated entry of addendum_14): lineage off. Not a configuration and not in
# the cap of 9. Its predictions are stored like #7's and never scored or tabled before the B2 gates ("ma_" is in
# NOT_TABLED_R3 and it is not a UK candidate model).
UK_MA_ABLATIONS = ("ma_zs_flat",)
# Lead rulings of 2026-12-09 (published comparators only; rows cd0b3e328877, da4d6bb7c3a4; addendum_20): the UK design's
# single comparators are its published ones, WA-PLS2 (ter Braak & Juggins 1993) and kNN-MAT (Overpeck, Webb &
# Prentice 1985). They are the F-Z kill rule's "single UK-design comparators" (ruling da4d6bb7c3a4, 5). The UK
# design's G5 asks for them and for #8's B1 members, which #8 needs (ruling 1). Every other UK reference is dropped;
# its stored rows are descriptive only.
UK_SINGLES = ("wapls2", "knn_mat")
UK_REFERENCES_R3 = UK_SINGLES + FV.MEMBERS_B2
UK_CANDIDATE_MODELS = ("ma_zs", "ma_zs_noregion", "ma_zs_inv", "ma_zs_inv_noregion")


def pred_file(model: str, area: str, seed: int = 0, root: Path | None = None) -> Path:
    d = (root or OUT / "pred") / model / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    return d / (area.replace("/", "_").replace(" ", "_") + ".parquet")


def stage_design(a) -> int:
    F.assert_stamped()
    t0 = time.time()
    dev = FV.UKDev.build()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "design.pkl", "wb") as fh:
        pickle.dump((dev.D, dev.role), fh, protocol=4)
    rep = dev.report()
    doc = {"design": "UK development design (protocol §9.4)", "info": dev.D.info, "areas": rep,
           "train_to": FV.UKDEV_TRAIN_TO.isoformat(),
           "test_period": [FV.UKDEV_TEST_FROM.isoformat(), FV.UKDEV_TEST_TO.isoformat()]}
    (OUT / "folds.json").write_text(json.dumps(doc, indent=1, default=str))
    log(f"design: {dev.D.info['n_rows']} rows ({dev.D.info['n_invertebrate_rows']} invertebrate, "
        f"{dev.D.info['n_diatom_rows']} diatom-only); {len(rep)} areas; "
        f"pseudo-test rows {sum(v['n_test'] for v in rep.values())}; {time.time() - t0:.0f}s")
    for g, v in rep.items():
        log(f"  {g}: test {v['n_test']} ({v['n_test_clusters']} clusters), context {v['n_context']}, "
            f"train {v['n_train']} ({v['n_train_inv']} invertebrate)")
    return 0


def round3_guard(a) -> str:
    F.assert_stamped()
    F.assert_round3_stamped()
    if not a.codepin_sha:
        raise SystemExit("round 3: --codepin-sha is required (rulings part 3, P3-1)")
    F.assert_codepin(a.codepin_sha)
    return a.codepin_sha


def stage_refs(a) -> int:
    import os

    sha = round3_guard(a)
    from sentinel.models.bioassess import fledger as LG

    led = LG.Process(f"ukdev refs {a.models}", threads=a.threads, codepin_sha256=sha)   # G10 ledger; start-up included
    dev = load_dev()
    TB = FV.TaxonBlocks(dev.D)
    areas = a.areas.split(",") if a.areas else dev.areas
    models = a.models.split(",")
    closed = [m for m in models if m.startswith(CLOSED_R3)]
    if closed:
        raise SystemExit(f"round 3: {closed} are not fitted by this stage (B2 / P3-1; MEMLM is French-only)")
    deadline = time.monotonic() + 60.0 * a.max_minutes
    device = "cpu"
    for model in models:
        done_units, t_model = 0, time.time()
        cfg = {"model": model, "seed": a.seed, "spec": repr(FV.ML_SPECS.get(model)), "targets": PRIMARY,
               "rf_max_samples": FV.RF_MAX_SAMPLES, "threads": a.threads,
               **F.pre_review_extra(sha)}
        with TrainingRun("bioassess", f"{EXPERIMENT_R3}/{model}", config=cfg, data=DATA, plan_ref=PLAN,
                         iteration="dev", artifacts_dir=str(PRED_R3 / model)) as run:
            for g in areas:
                f = pred_file(model, g, a.seed, PRED_R3)
                if f.exists():
                    continue
                if time.monotonic() > deadline:
                    log(f"time limit reached before {model}/{g}; run again to resume")
                    run.note("time limit reached; resumable")
                    return 3
                tr, te = dev.training_ids(g), dev.test_ids(g)
                dev.assert_fit_ids(tr, g)                      # -> ftrack.assert_fit_ids( ... ) and the fold pool
                import resource

                ru0 = resource.getrusage(resource.RUSAGE_SELF)
                t0, out, info = time.time(), pd.DataFrame(index=te), {}
                for t in PRIMARY:
                    inf = {}
                    out[t] = FV.fit_predict(model, t, dev, TB, tr, te, seed=a.seed, n_jobs=a.threads, device=device,
                                            info=inf, inner_groups="region")
                    par = inf.get("parity") or {}
                    want = FV.expected_fit_rows(model, dev.D, tr, t)       # parity log, amendment §3.2
                    par["n_rows_of_7"] = int(np.isfinite(dev.D.Y.loc[tr, t].to_numpy(float)).sum())
                    inv = tr[dev.D.samples.loc[tr, "has_inv"].to_numpy(bool)]
                    par["n_inv_rows_of_7"] = int(np.isfinite(dev.D.Y.loc[inv, t].to_numpy(float)).sum())
                    par["n_pool_of_7"] = int(len(MA.usable_ids(dev.D.samples, tr, FD.MODALITIES)))
                    par["label_id"] = f"{t} | UK design labels of design.pkl (fdata Y_COLUMNS)"
                    if par.get("label") != t:
                        raise AssertionError(f"parity: {model} / {g}: label {par.get('label')} is not {t}")
                    if par.get("n_fit_rows", 0) != want:             # 0: no labelled row, nothing fitted
                        raise AssertionError(f"parity: {model} / {g} / {t} trained on {par.get('n_fit_rows')} rows, "
                                             f"the rule allows {want}; stopping (amendment §3.2)")
                    if want:                                         # against the candidate's pool (review F6, R1)
                        FV.parity_against_pool(model, par, par["n_rows_of_7"], par["n_inv_rows_of_7"],
                                               n_pool_of_7=par["n_pool_of_7"])
                    inf["parity"] = par
                    info[t] = inf
                out.to_parquet(f)
                ru1 = resource.getrusage(resource.RUSAGE_SELF)
                cpu = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
                f.with_suffix(".json").write_text(json.dumps({"model": model, "area": g, "seed": a.seed,
                                                              "n_train_pool": int(len(tr)), "n_test": int(len(te)),
                                                              "seconds": time.time() - t0, "cpu_seconds": cpu,
                                                              "threads": a.threads,
                                                              "six_thread_job_hours": cpu / 6.0 / 3600.0,
                                                              "info": info,
                                                              "device": "cpu", **F.pre_review_extra(sha),
                                                              "gpu": os.environ.get("CUDA_VISIBLE_DEVICES")},
                                                             default=str))
                done_units += 1
                log(f"{model} / {g}: {len(te)} rows, {time.time() - t0:.0f}s")
                led.entry(f"{model} / {g}")                     # G10 ledger: stops the run at the limit
            run.metric("units_fitted", done_units)
            run.metric("seconds", time.time() - t_model)
            run.note("predictions stored; scores come from the 'table' stage")
    return 0


def stage_ma(a) -> int:
    import os

    import torch

    from sentinel.models.bioassess import bioset_ma as MA

    # Round 3 (lead ruling of 2026-12-08, addendum_06): BioSet-MA development FITS may run, pre-review. Stamp ruling B2
    # still forbids any candidate validation number before the TabPFN-2.5 / 3.5 comparators can run, so:
    # * inner-validation losses are never printed or logged (the fit's own history stays inside the checkpoint);
    # * predictions go to pred_r3/ and are never scored ('table' keeps ma_* and ens_* out);
    # * the UK design serves the F-Z configurations only: #7 ma_zs and its signature switch #10 ma_zs_inv, plus the
    #   optional ablation ma_zs_flat of #7 (addendum_14), which is not a configuration.
    sha = round3_guard(a)
    if a.recipe not in UK_MA_RECIPES + UK_MA_ABLATIONS:
        raise SystemExit(f"round 3, UK design: --recipe is one of {UK_MA_RECIPES + UK_MA_ABLATIONS}")
    torch.set_num_threads(a.threads)
    device = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    dev = load_dev()
    D, S = dev.D, dev.D.samples
    areas = a.areas.split(",") if a.areas else dev.areas
    k_of = {g: k for k, g in enumerate(dev.areas)}
    cols = list(FD.Y_COLUMNS)
    deadline = time.monotonic() + 60.0 * a.max_minutes
    name = a.recipe
    for g in areas:
        f = pred_file(name, g, a.seed, PRED_R3)
        if f.exists() and not a.time_only:
            continue
        if time.monotonic() > deadline:
            log(f"time limit reached before {g}; run again to resume")
            return 3
        over = {"max_epochs": a.time_only, "patience": a.time_only} if a.time_only else {}
        cfg = MA.recipe(name, **over)
        tag = FV.fold_tag(g)
        rc = {"recipe": name, "cfg": cfg, "area": g, "seed": a.seed, "device": device,
              "chunk_epochs": a.chunk_epochs, "time_only": a.time_only}
        rc.update(F.pre_review_extra(sha))
        exp = f"{EXPERIMENT_R3}/{name}" + ("_timing" if a.time_only else "")
        with TrainingRun("bioassess", exp, config=rc, data=DATA, plan_ref=PLAN, iteration="dev",
                         artifacts_dir=str(OUT / "ckpt_r3" / name)) as run:
            t0 = time.time()
            pool = MA.usable_ids(S, dev.training_ids(g), cfg["modalities"])
            dev.assert_fit_ids(pool, g)                       # -> ftrack.assert_fit_ids( ... ) and the fold pool
            fit_ids, val_ids = MA.inner_split(S, pool, float(cfg["inner_val_frac"]), float(cfg["inner_block_km"]),
                                              seed=a.seed)
            dev.assert_fit_ids(fit_ids.union(val_ids), g)
            feat = MA.MAFeaturizer(cfg).fit(D, pool)
            tr, va = feat.transform(D, fit_ids), feat.transform(D, val_ids)
            t_feat = time.time() - t0
            log(f"{g}: pool {len(pool)}, fit {len(fit_ids)}, inner-val {len(val_ids)}; featurized in {t_feat:.0f}s")
            fit_args = (cfg, feat, tr, D.Y.loc[fit_ids, cols].to_numpy(float), va,
                        D.Y.loc[val_ids, cols].to_numpy(float))
            # timing run: no inner-validation number is printed (§9.1: chunk length before any validation number)
            fit_kw = {"columns": cols, "primary": FD.PRIMARY["F-Z"], "seed": a.seed, "device": device,
                      "log": None}                            # B2: no inner-validation number is printed
            ck_dir = OUT / "ckpt_r3" / name / f"seed{a.seed}"
            ck_dir.mkdir(parents=True, exist_ok=True)
            stem = g.replace("/", "_").replace(" ", "_")
            resume = ck_dir / f"{stem}.resume.pt"
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            if a.time_only:
                fitted = MA.fit_ma(*fit_args, **fit_kw)
            else:
                state = MA.load_fit_state(resume, S, FV.TRACK, tag, FV.GUARD_DESIGN) if resume.exists() else None
                if state is not None:
                    log(f"{g}: resumed at epoch {state['epoch']} (resume point {len(state['chunks'])})")
                    log_result(workstream="bioassess", experiment=f"{EXPERIMENT_R3}/{name}/resume", model=name,
                               metric="resume_epoch", value=float(state["epoch"]), split=SPLIT, target=g,
                               notes="resume point of a chunked fit (lead ruling (o)); round 3, pre-review",
                               extra={"area": g, "seed": a.seed, "chunks": state["chunks"],
                                      **F.pre_review_extra(sha)})
                fitted = None
                while fitted is None:
                    fitted, state = MA.fit_ma_chunk(*fit_args, state=state, chunk_epochs=a.chunk_epochs, **fit_kw)
                    if fitted is None:
                        MA.save_fit_state(resume, state, pool, track=FV.TRACK, g=tag, design=FV.GUARD_DESIGN)
                        if time.monotonic() > deadline:
                            log(f"time limit reached inside {g} at epoch {state['epoch']}; run again to resume")
                            run.note(f"stopped at a resume point (epoch {state['epoch']}); resumable")
                            return 3
            t_fit = time.time() - t0
            n_ep = len(fitted.history)
            vram = torch.cuda.max_memory_allocated() / 2 ** 20 if device == "cuda" else 0.0
            ep_s = t_fit / max(n_ep, 1)
            # The epoch count, the per-epoch time and the chunk record reveal the early-stopping epoch (lead, re-check
            # info item), so a fit logs only its rounded GPU time. The timing run (no early stopping) still logs its
            # per-epoch time, which sets the chunk length.
            if a.time_only:
                log(f"{g}: {n_ep} epochs, {ep_s:.1f} s/epoch, peak VRAM {vram:.0f} MB")
            else:
                log(f"{g}: fit done, about {round(t_fit / 900.0) * 0.25:.2f} GPU-h, peak VRAM {vram:.0f} MB")
            for k, v in (("fit_rows", len(fit_ids)), ("inner_val_rows", len(val_ids)),
                         ("featurize_seconds", t_feat), ("peak_vram_train_mb", vram), ("n_params", fitted.n_params)):
                run.metric(k, v)
            if a.time_only:
                run.metric("epoch_seconds", ep_s)
            if a.time_only:
                run.note("timing run on UK rows: sets the chunk length; no pseudo-test prediction is made")
                log_result(workstream="bioassess", experiment=exp, model=name, metric="epoch_seconds", value=ep_s,
                           split="ukdev training rows (timing only)", n=len(fit_ids), target=g, config=rc,
                           notes="timing run that fixes the chunk schedule (protocol §9.1); no validation number",
                           extra={"peak_vram_train_mb": vram, "featurize_seconds": t_feat, "device": device,
                                  "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
                                  "chunk_epochs_rule": "floor(5400 s / epoch_seconds), capped at max_epochs",
                                  "chunk_epochs": int(min(int(cfg["max_epochs"]), max(1, 5400 // max(ep_s, 1e-9)))),
                                  **F.pre_review_extra(sha)})
                continue
            MA.save_checkpoint(ck_dir / f"{stem}.pt", fitted, feat, pool, track=FV.TRACK, g=tag,
                               design=FV.GUARD_DESIGN)
            te, ctx = dev.test_ids(g), dev.context_ids(g)
            q = feat.transform(D, ctx)                        # the candidate rows of the mirror rule (inputs only)
            p = fitted.predict(q, region=np.array([g] * len(q), object), device=device, seed=a.seed,
                               region_index={g: k_of[g]})
            pos = pd.Index(ctx).get_indexer(te)
            p0 = fitted.predict(feat.transform(D, te), region=None, device=device, seed=a.seed)
            for nm, loc, sc in ((name, p["loc"][pos], p["scale"][pos]), (name + "_noregion", p0["loc"], p0["scale"])):
                out = pd.DataFrame(loc, index=te, columns=cols)
                for j, c in enumerate(cols):
                    out["scale__" + c] = sc[:, j]
                out.to_parquet(pred_file(nm, g, a.seed, PRED_R3))
            f.with_suffix(".json").write_text(json.dumps({
                "model": name, "area": g, "seed": a.seed, "n_pool": int(len(pool)), "n_fit": int(len(fit_ids)),
                "n_inner_val": int(len(val_ids)), "n_test": int(len(te)), "n_context": int(len(ctx)),
                "gpu_hours_rounded_quarter": round(t_fit / 900.0) * 0.25, "peak_vram_train_mb": vram,
                "device": device, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "scored": False,
                **F.pre_review_extra(sha)}))
            if resume.exists():
                resume.unlink()
                Path(str(resume) + F.SIDECAR_SUFFIX).unlink(missing_ok=True)
            run.note("predictions stored for the pseudo-test rows (with region context and with the slot masked); "
                     "scores come from the 'table' stage")
    return 0


def _stored(model: str, areas, seed: int = 0):
    fs = [pred_file(model, g, seed) for g in areas]
    if not all(f.exists() for f in fs):
        return None
    return pd.concat([pd.read_parquet(f) for f in fs])


def fz_kill_rule(T: pd.DataFrame, targets) -> dict:
    """Amendment §5: no C-single on F-Z if #7 is more than 0.02 below the best single UK-design comparator, on the
    stamped selection component, on at least 2/3 of the final F-Z targets (⌈2n/3⌉). Singles only: no candidate, no
    baseline ensemble, no matched control."""
    single = T[T["model"].isin(UK_SINGLES)]               # review B10: an explicit list, no #8 member
    best = single.groupby("target")["selection_component"].max()
    best_n = (single.sort_values(["target", "selection_component", "model"], ascending=[True, False, True])
              .groupby("target")["model"].first())          # review C3 (addendum_21): named per target
    m7 = T[T["model"] == "ma_zs"].set_index("target")["selection_component"]
    below = [t for t in targets if m7.get(t, -np.inf) < best.get(t, -np.inf) - 0.02]
    need = int(np.ceil(2 * len(targets) / 3))
    return {"fires": len(below) >= need, "targets_below": below, "threshold": need,
            "best_single": best.reindex(targets).to_dict(), "ma_zs": m7.reindex(targets).to_dict(),
            "best_single_model": best_n.reindex(targets).to_dict(),
            "comparators_run": sorted(set(single["model"])), "disclosure": UK_BEST_RUN_DISCLOSURE}


UK_BEST_RUN_DISCLOSURE = ("\"The best single comparator\" means the best of the comparators actually run (comparator "
                          "table 2026-12-08T05:48Z (3)); on the UK design those are WA-PLS2 and kNN-MAT.")
SWITCH_TIE = 0.002                                          # protocol §9.5 / amendment §2: K-DIA's band


def fz_switch_rule(T: pd.DataFrame, targets) -> dict:
    """Review C2 (addendum_21): #10's switch rule, amendment §2: "as K-DIA on the UK-design score". The two-assemblage
    claim of #7 is withdrawn on development when #10 `ma_zs_inv` >= #7 `ma_zs` - 0.002 on the UK-design selection
    score (mean over the final F-Z targets of (pooled R² + r2_anomaly) / 2, seed 0). As review C1 rules, a score that
    is missing or not finite on any target withdraws the claim (not evaluable); it never lets it stand."""
    sc = {}
    for m in ("ma_zs", "ma_zs_inv"):
        v = T[T["model"] == m].set_index("target")["selection_component"].reindex(list(targets))
        sc[m] = float(v.mean()) if len(v) and np.isfinite(v.to_numpy(float)).all() else float("nan")
    ok = all(np.isfinite(x) for x in sc.values())
    withdrawn = (not ok) or bool(sc["ma_zs_inv"] >= sc["ma_zs"] - SWITCH_TIE)
    return {"rule": "K-DIA on the UK-design score: #10 ma_zs_inv >= #7 ma_zs - 0.002 withdraws the two-assemblage "
                    "claim (amendment §2)", "selection_score": sc, "evaluable": ok, "withdrawn": withdrawn}


def stage_table(a) -> int:
    from sentinel.models.bioassess import evaluate as EV

    sha = round3_guard(a)
    targets = PRIMARY
    if a.candidates:                                          # addendum_10: lead ruling T-2 lifted B2's TabPFN wait
        F.assert_g4()                                         # §9.5: candidates are scored only after G4
        from sentinel.models.bioassess import fdesign as FS

        targets = FS.split_units()["final_targets"]["F-Z"]    # amendment §5: over the final F-Z targets (G4)
    from sentinel.models.bioassess import fledger as LG

    LG.Process("ukdev table", threads=a.threads, codepin_sha256=sha)       # G10 ledger (closed at exit)
    dev = load_dev()
    S, Y = dev.D.samples, dev.D.Y
    areas = dev.areas
    te = pd.Index(np.concatenate([dev.test_ids(g).to_numpy(object) for g in areas]))
    region = S.loc[te, "region"].astype(str).to_numpy()
    fill = {g: {t: float(np.nanmean(Y.loc[dev.training_ids(g), t].to_numpy(float))) for t in targets} for g in areas}
    names = sorted(p.name for p in PRED_R3.iterdir() if p.is_dir()) if PRED_R3.is_dir() else []

    def complete(m):                                          # every area stored, with every target column
        fs = [pred_file(m, g, a.seed, PRED_R3) for g in areas]
        return all(f.exists() for f in fs) and all(set(targets) <= set(pd.read_parquet(f).columns) for f in fs)

    if a.candidates:                                          # G5: every reference stored first
        missing = [m for m in UK_REFERENCES_R3 if not complete(m)]
        if missing:
            raise SystemExit(f"G5: candidates not scored; references without stored predictions: {missing}")
        if not FV.cost_probes_logged():
            raise SystemExit("amendment §3.3: the MEMLM / MEMLMc cost goes to the lead before any candidate number")
    preds = {}
    for m in names:
        if m.startswith(NOT_TABLED_R3) and not (a.candidates and m in UK_CANDIDATE_MODELS):
            continue
        fs = [pred_file(m, g, a.seed, PRED_R3) for g in areas]
        if all(f.exists() for f in fs):
            P = pd.concat([pd.read_parquet(f) for f in fs]).reindex(te)
            if set(targets) <= set(P.columns):
                preds[m] = P[targets]

    def score(P, t):
        y = Y.loc[te, t].to_numpy(float)
        p = P[t].to_numpy(float)
        miss = ~np.isfinite(p) & np.isfinite(y)
        p = np.where(np.isfinite(p), p, np.array([fill[g][t] for g in region]))
        sm = EV.summary(y, p, region)
        sm.pop("r2_by_region", None)
        return {"n_missing_filled": int(miss.sum()), **sm}

    for ens, mem in FV.ENSEMBLES.items():                    # UK reference set (2026-11-11T00:00Z): the baseline
        if all(mm in preds for mm in mem):                    # ensembles on nocoords, means of stored predictions
            preds[ens] = sum(preds[mm] for mm in mem) / len(mem)
    candidates = set(UK_CANDIDATE_MODELS) | {"ens_zs", "ens_zs_noregion"}
    if a.candidates:                                          # #8 = mean of #7 and the B1 members (B1, §9.4 (6))
        for ens, head in (("ens_zs", "ma_zs"), ("ens_zs_noregion", "ma_zs_noregion")):
            if head in preds and all(mm in preds for mm in FV.MEMBERS_B2):
                preds[ens] = sum(preds[mm] for mm in (head,) + FV.MEMBERS_B2) / 3.0
    rows, dev_scores = [], {}
    for m, P in sorted(preds.items()):
        for t in targets:
            r = {"model": m, "target": t, "candidate": m in candidates, **score(P, t)}
            rows.append(r)
            if not r["candidate"]:
                dev_scores.setdefault(m, {})[t] = (r["r2"] + r["r2_anomaly"]) / 2
    chosen = {}
    if all(m in preds for m in FV.MEMBERS_B2):                # matched controls of #8 (amendment §3.4, B1)
        ctrl, chosen = FV.rule_controls(FV.MEMBERS_B2, preds, dev_scores,          # the best listed SINGLE
                                        eligible=[m for m in preds if m in UK_SINGLES])   # published (addendum_20)
        for k, P in (("fzr_noset", ctrl["noset"]), ("fzr_swap", ctrl["swap"])):
            for t in targets:
                rows.append({"model": k, "target": t, "candidate": False, **score(P, t),
                             **({"swap_partner": chosen[t]} if k == "fzr_swap" else {})})
        log("fzr_swap partners (UK design selection score, development aid): " + json.dumps(chosen))
    T = pd.DataFrame(rows)
    if T.empty:
        log("no complete model stored yet")
        return 0
    T["selection_component"] = (T["r2"] + T["r2_anomaly"]) / 2
    T.to_csv(OUT / ("ukdev_table_r3_candidates.csv" if a.candidates else "ukdev_table_r3.csv"), index=False)
    if a.candidates and "ma_zs" in preds:                    # amendment §5: the F-Z kill rule, on the UK design
        kill = fz_kill_rule(T, targets)
        (OUT / "fz_kill_rule.json").write_text(json.dumps(kill, indent=1, default=float))
        (OUT / "fz_switch_rule.json").write_text(json.dumps(fz_switch_rule(T, targets), indent=1, default=float))
        log("F-Z kill rule (amendment §5): " + json.dumps(kill, default=float))
    piv = T.pivot(index="model", columns="target", values="selection_component")[targets]
    piv["mean"] = piv.mean(axis=1)
    log("mean over targets of (pooled R2 + r2_anomaly) / 2, seed 0:\n" + piv.round(4).to_string())
    if a.log_registry:
        for r in rows:
            for metric in ("r2", "r2_anomaly"):
                if np.isfinite(r[metric]):
                    log_result(workstream="bioassess", experiment=f"{EXPERIMENT_R3}/{r['model']}", model=r["model"],
                               metric=metric, value=float(r[metric]), split=SPLIT, n=int(r["n"]), target=r["target"],
                               is_baseline=not r["candidate"], config={"model": r["model"], "seed": a.seed},
                               data_manifests=DATA,
                               notes="Round 3, UK development design, seed 0; point estimate on the pooled "
                                     "pseudo-test rows; " + ("candidates scored after G4 and G5 (addendum_10). "
                                                             if a.candidates else "comparators only. ")
                                     + "PRE-REVIEW (P3-1).",
                               extra={"n_missing_filled": r["n_missing_filled"], "rmse": r["rmse"],
                                      "spearman": r["spearman"], "r2_region_median": r["r2_region_median"],
                                      **({"swap_partner": r["swap_partner"]} if r.get("swap_partner") else {}),
                                      **F.pre_review_extra(sha)})
        log(f"registry: {2 * len(rows)} rows")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["design", "refs", "ma", "table"])
    ap.add_argument("--models", default="")
    ap.add_argument("--areas", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=100.0)
    ap.add_argument("--chunk-epochs", type=int, default=None)
    ap.add_argument("--time-only", type=int, default=0, help="timing run of E epochs on the first area given")
    ap.add_argument("--log-registry", action="store_true")
    ap.add_argument("--codepin-sha", default="", help="sha256 of the registered code-pin entry (round 3, P3-1)")
    ap.add_argument("--recipe", default="ma_zs",
                    help="ma stage: ma_zs (#7), ma_zs_inv (#10) or the ablation ma_zs_flat (addendum_14)")
    ap.add_argument("--candidates", action="store_true",
                    help="also score #7, #10 and #8: after G4, with every UK reference stored and the cost rows logged")
    args = ap.parse_args()
    STAGES = {"design": stage_design, "refs": stage_refs, "ma": stage_ma, "table": stage_table}
    raise SystemExit(STAGES[args.stage](args))
