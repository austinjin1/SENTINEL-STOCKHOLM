#!/usr/bin/env python
"""Round-3 pool-validation development for P1 LADDER (A0-A4) and TRIDENT-2, on **T7x / T8x**.

Replaces `chemtox_round3_p1.py`, whose rows the review found did not implement the stamped design.
Changes, all required by the review and the stamps:

* **T7x / T8x** (re-issue 02, stamped row `cdc329f62051`), not the superseded T7 / T8;
* **R5 statistic**: the primary development metric is **micro-RMSE on EXACT observations only** —
  qualifier `=` and an endpoint in {LC50, EC50, EC10, MATC} — with **censored coverage reported
  beside it** and never mixed in (review F9). The registry row's `value` is the exact-only RMSE;
  `extra.censored_coverage` carries the rest;
* **F4 mechanical parity** (RE-SPECIFIED, lead determination 2026-12-16, stamp `aa9f4ebced91`):
  `parity.parity_gate` runs per fold **before any arm of that fold is fitted**, derives each arm's
  **realised** row usage from the arm's own construction code, groups on that realised usage so
  that A2/A3/A4 form one bound group, calls the pinned `arch_v2_arms.assert_parity` over it, and
  refuses the fold on a mismatch. The previous version grouped on the declared construction
  *string*, which put those three arms in three singleton groups, so the pinned authority ran on
  none of the 286 live folds. **This production loop is the thing under test**: the gate's position
  in it is checked by an AST walk and by an instrumented run of `main()`, not by a text search;
* **erratum 02 §4**: the block MDEs are **read** from `BLOCKS_X_DECLARED.json`, never hard-coded.
  The pair this script used to inline under `block_mde_icc1_realised` was the *withdrawn* equal-k
  pair;
* **block_safe**: the universe is loaded with the R1 guard on, so block rows are unreachable;
* **S3**: the training side is the universe minus **every** row of that track's drawn units, by the
  structural key, and `assert_track_isolation` runs per fold on the exact fitted frame;
* **F8**: `--codepin-sha` is validated against a registered code-pin row, with every file re-hashed.

One track per invocation; nothing is shared between tracks.

    python -B -m sentinel.core.gpu --name m4_p1x_T7x --prefer 5 --min-free-mb 4000 -- \
        python -B scripts/train/chemtox_round3_p1x.py --track T7x --max-hours 1.9 \
               --codepin-sha <64 hex>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

from sentinel.core import registry                                   # noqa: E402
from sentinel.core.runlog import TrainingRun                         # noqa: E402
from sentinel.models.chemtox import arch_v2_arms as ARMS             # noqa: E402
from sentinel.models.chemtox import arch_v2_harness as H             # noqa: E402
from sentinel.models.chemtox import arch_v2_scorer as S              # noqa: E402
from sentinel.models.chemtox import ladder as L                      # noqa: E402
from sentinel.models.chemtox import ladder_data as LD                # noqa: E402
from sentinel.models.chemtox import parity as PAR                    # noqa: E402
from sentinel.models.chemtox import round3 as R3                     # noqa: E402
from sentinel.models.chemtox import trident2_reimpl as T2            # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from chemtox_round3_build_blocks_x import exact_mask                 # noqa: E402

WORKSTREAM = "chemtox"
BLOCK_DIR = Path("/home/bcheng/STOCKHOLM/sentinel_data/processed/chemtox_round3")
RUN_ROOT = Path("/home/bcheng/STOCKHOLM/sentinel_runs/chemtox/round3/p1x")
UNIT = {"T7x": "holdout_unit", "T8x": "latin_name"}
N_FOLDS = 3
ARM_LIST = ("p1_ladder_A3", "p1_ladder_A0", "p1_ladder_A1", "p1_ladder_A2", "p1_ladder_A4",
            "trident2_reimpl")
PUBLISHED_FORM = {"trident2_reimpl"}

DISCLOSURE = (
    "When the bracket cell key was chosen, per-cell max/min aggregates of log10_conc_mol_L were "
    "computed over a frame that still contained the then-current T7/T8 block rows (83,942 "
    "bound-side result_ids). No per-row value was inspected, no model was fitted on them, and the "
    "key choice was re-confirmed on each track's training rows alone, where it is the same "
    "choice. The block_safe guard now makes block rows unreachable in development.")
LABEL_SCOPE = {
    "T7x": "unseen chemistry among chemical families with >= 3 exact observations",
    "T8x": "unseen species with >= 3 exact observations"}


def validate_codepin(sha: str) -> dict:
    import hashlib
    from sentinel.core import paths
    if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha.lower()):
        raise SystemExit("--codepin-sha must be 64 lowercase hex characters")
    found = None
    for line in Path(paths.REGISTRY_PATH).read_text().splitlines():
        if line.strip() and "codepin_entry" in line:
            r = json.loads(line)
            if (r.get("extra") or {}).get("codepin_sha256") == sha:
                found = r
    if found is None:
        raise SystemExit(f"no registered code-pin row carries sha256 {sha[:16]}... (F8)")
    repo = Path("/home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM")
    data = Path("/home/bcheng/STOCKHOLM/sentinel_data")
    bad = []
    for rel, want in ((found["extra"] or {}).get("files") or {}).items():
        p = (data / rel[len("$DATA/"):]) if rel.startswith("$DATA/") else (repo / rel)
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != want:
            bad.append(rel)
    if bad:
        raise SystemExit(f"code-pin {sha[:16]} no longer matches: {bad}")
    return {"row_id": found["id"], "addendum": (found["extra"] or {}).get("addendum")}


def declared_block_mdes(track: str) -> dict:
    """The block's MDEs, **read from the declaration file** — never a constant in this script.

    Erratum 02 §4 (row ``0f1da0221289``). This script used to write

        ``"block_mde_icc1_realised": (0.0479 if track == "T7x" else 0.0489)``

    and **those are the equal-k figures that re-issue 03 withdrew**. The realised figures are
    0.0480 and 0.0491. The defect is not the 0.0001: it is that a key named ``realised`` carried
    the figure that was withdrawn, so a reader querying the rows for the realised MDE was served
    the superseded one. ``BLOCKS_X_DECLARED.json`` records both pairs under honest names, so the
    constant is replaced by a read of it and the withdrawn pair is written beside the realised one
    under the name that says what it is. The 304 existing rows are **annotated, not rewritten**:
    they are pre-review development rows and no value in them depends on this field.

    A missing file, a missing track or a missing key is a :class:`SystemExit`. There is no default:
    a guessed MDE is how the withdrawn figure survived in a field named ``realised``.
    """
    import hashlib
    p = BLOCK_DIR / "BLOCKS_X_DECLARED.json"
    if not p.is_file():
        raise SystemExit(f"missing {p}: the block MDEs are read from the declaration and are "
                         f"never hard-coded here (erratum 02 §4, row 0f1da0221289)")
    doc = json.loads(p.read_text())
    decl = doc.get(track)
    if not isinstance(decl, dict):
        raise SystemExit(f"{p} declares no block for {track}")
    out: dict = {}
    for key in ("mde_icc1_realised", "mde_icc1_as_stamped_equal_k", "mde_icc05_realised"):
        if key not in decl:
            raise SystemExit(f"{p}: {track} carries no {key!r}; refusing to substitute a constant")
        out[key] = float(decl[key])
    out["equal_k_claim"] = doc.get("equal_k_claim")
    out["source_file"] = str(p)
    out["source_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    out["erratum"] = ("chemtox_round3_lead_ruling_reissue03_20261215_erratum02.md §4, row "
                      "0f1da0221289: the equal-k pair is WITHDRAWN and is recorded here under "
                      "its own name, not under 'realised'")
    return out


#: Where each arm's realised observation count lands in its registry row, so the artefact below
#: can be diffed against the live rows without the reader having to know the schema. The LADDER
#: arms record ``detail.observations``; the comparator records ``detail.rows``.
def registry_detail_key(arm: str) -> str:
    return "detail.rows" if arm == "trident2_reimpl" else "detail.observations"


def realised_usage_artefact(track: str, reports: dict, *, codepin_sha: str,
                            provenance: str) -> dict:
    """The gate's **derived** realised row usage, per fold and arm — the F4 artefact.

    Review finding **N2** (``chemtox_addendum07_f4_respec_review_20261221.md``): the implementer
    reported that the gate's derived counts agree with every row's ``extra.detail``, and the
    reviewer could not check it, because its own fits were stubbed — it verified the mechanism that
    would make them agree, not the agreement. The gate now writes what it derived, **before any arm
    of that fold is fitted**, so the agreement is a diff anybody can run
    (``scripts/eval/chemtox_round3_check_realised_usage.py``) instead of the implementer's word.

    ``provenance`` must say how the file was produced, because a gate-only derivation and a
    production run write the same shape and must never be mistaken for each other.
    """
    import datetime
    out: dict = {
        "track": track,
        "codepin_sha256": codepin_sha,
        "provenance": provenance,
        "written_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "what": ("the F4 parity gate's DERIVED realised row usage per arm and fold, written before "
                 "any arm of that fold is fitted. Diff `realised_rows` against each live row's "
                 "`registry_detail_key` (review finding N2, 2026-12-21)."),
        "folds": {}}
    for fname, rep in sorted(reports.items()):
        arms = {}
        for a in rep.get("arms", []):
            arms[a["arm"]] = {"realised_rows": a["realised_rows"],
                              "realised_row_sha256": a["realised_row_sha256"],
                              "usage_key": a["usage_key"],
                              "offered_rows": a["n_rows"],
                              "registry_detail_key": registry_detail_key(a["arm"])}
        out["folds"][fname] = {
            "offered_rows": rep.get("n_rows"),
            "row_id_sha256": rep.get("row_id_sha256"),
            "realised_usage_groups": rep.get("realised_usage_groups"),
            "assert_parity_checked": rep.get("assert_parity_checked"),
            "arms": arms}
    return out


def load_track(track: str):
    """The universe (block_safe), the drawn-unit keys, and the S3 training side."""
    bp = BLOCK_DIR / f"chemtox_round3_{track}.parquet"
    if not bp.is_file():
        raise SystemExit(f"missing frozen block {bp}")
    block = pd.read_parquet(bp)
    if LD.TARGET in block.columns:
        raise SystemExit(f"{bp} carries a target column")
    col = UNIT[track]
    drawn = set(block[col].astype(str))
    # block_safe on, scoped to THIS track's own block: S3 permits the other track's block rows to
    # remain in this training side, and the stamped counts assume they do.
    own = [str(bp)]
    universe, urep = LD.round3_universe(include_censored=True, blocks=own)
    train = universe[~universe[col].astype(str).isin(drawn)].copy()
    overlap = set(train["result_id"].astype(str)) & set(block["result_id"].astype(str))
    if overlap:
        raise SystemExit(f"S3: {len(overlap)} block ids in the training side")
    rep = {"track": track, "block_rows": int(len(block)), "units_drawn": len(drawn),
           "excluded_by": col, "training_rows": int(len(train)),
           "training_chemicals": int(train["test_cas"].nunique()),
           "training_species": int(train["latin_name"].nunique()),
           "block_sha256_file": str(bp), "universe": urep}
    return train, block, drawn, rep


def folds_for(train: pd.DataFrame, track: str) -> list[dict]:
    col = UNIT[track]
    keys = np.array(sorted(train[col].astype(str).unique()))
    rng = np.random.default_rng(R3.SEED)
    rng.shuffle(keys)
    out = []
    for i, g in enumerate(np.array_split(keys, N_FOLDS)):
        val = train[col].astype(str).isin(set(g)).to_numpy()
        out.append({"name": f"F{i}", "val": val, "train": ~val,
                    "definition": f"leave-one-{col}-group-out, group {i}/{N_FOLDS}, "
                                  f"seed {R3.SEED}"})
    return out


def score_exact_only(frame: pd.DataFrame, pred: np.ndarray) -> dict:
    """**R5 / F9**: the primary is micro-RMSE on exact observations; the rest is coverage."""
    y = pd.to_numeric(frame[LD.TARGET], errors="coerce").to_numpy(dtype=float)
    ex = exact_mask(frame)
    ok = np.isfinite(pred) & np.isfinite(y)
    prim = ex & ok
    if int(prim.sum()) < 2:
        raise ValueError("fewer than two exact observations to score")
    out = {"micro_rmse_exact": float(S.micro_rmse(pred[prim] - y[prim])),
           "n_exact_scored": int(prim.sum()),
           "n_rows_in_fold": int(len(frame)),
           "exact_share": round(float(ex.mean()), 4)}
    cen = (~ex) & ok
    cov = {}
    if cen.any():
        iv = LD.build_intervals(frame[cen], collapse_cells=False)
        inside = np.zeros(len(iv), dtype=bool)
        p = pred[cen][:len(iv)] if len(iv) <= int(cen.sum()) else pred[cen]
        for i in range(len(iv)):
            lo, hi = iv.lo[i], iv.hi[i]
            inside[i] = (p[i] > lo) and (p[i] <= hi)
        cov = {"n_censored": int(cen.sum()),
               "interval_coverage": round(float(inside.mean()), 4) if len(inside) else None}
    out["censored_coverage"] = cov
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--track", required=True, choices=["T7x", "T8x"])
    ap.add_argument("--arms", nargs="+", default=list(ARM_LIST), choices=list(ARM_LIST))
    ap.add_argument("--max-hours", type=float, default=1.9)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n-configs", type=int, default=8)
    ap.add_argument("--codepin-sha", default="")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.max_hours > 2.0:
        raise SystemExit("A8: no job may exceed 2 h")
    pin = {"row_id": None} if args.smoke else validate_codepin(args.codepin_sha)

    track = args.track
    # erratum 02 §4 (row 0f1da0221289): read before any cell runs, so a missing declaration stops
    # the job instead of letting a constant stand in for it.
    mdes = declared_block_mdes(track)
    train_all, block, drawn, trep = load_track(track)
    folds = folds_for(train_all, track)
    emb_cols: list[str] = []            # addendum 02 S2: no pretrained embedding, for every arm
    experiment = f"chemtox_round3_{track.lower()}_select"

    if args.smoke:
        f = folds[0]
        tr, va = train_all[f["train"]], train_all[f["val"]]
        LD.assert_track_isolation(tr, "T7" if track == "T7x" else "T8",
                                  natural_block=BLOCK_DIR / f"chemtox_round3_{track}.parquet",
                                  balanced_block=BLOCK_DIR / f"chemtox_round3_{track}.parquet")
        blk = H.ParityBlock().fit(tr)
        # the gate runs in the smoke path too, so "the gate precedes every fit" holds everywhere
        PAR.parity_gate("smoke", [PAR.plan_arm(a, tr, blk, emb_columns=emb_cols,
                                               published_form=(a in PUBLISHED_FORM))
                                  for a in ARM_LIST], candidate="p1_ladder_A3", say=print)
        t0 = time.perf_counter()
        fitted = L.fit_ladder(tr, blk, emb_columns=emb_cols, mode="A3",
                              params={"max_epochs": 3, "patience": 2}, seed=0,
                              threads=args.threads)
        sc = score_exact_only(va, L.predict_ladder(fitted, va, blk))
        print(json.dumps({"track": track, **trep | {"universe": "..."},
                          "fold_train": int(f["train"].sum()), "fold_val": int(f["val"].sum()),
                          "device": fitted.device, "observations": fitted.n_obs,
                          "censored_fraction": round(fitted.censored_fraction, 4),
                          "two_sided_cells": fitted.interval_report.get("two_sided_cells"),
                          "seconds_3_epochs": round(time.perf_counter() - t0, 1), **sc},
                         indent=1, default=str))
        return 0

    cells = [{"arm": a, "ci": ci, "fold": f["name"]}
             for a in args.arms
             for ci in range(len(T2.grid(8)) if a == "trident2_reimpl" else args.n_configs)
             for f in folds]
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    status = RUN_ROOT / f"status_{track}.json"
    t0 = time.time()
    done = skipped = failed = 0
    parity_done: set[str] = set()
    parity_report: dict = {}
    # SPEED ONLY (CPU policy, 2026-12-07). The parity block depends only on the fold, and the
    # LADDER preparation (interval construction, design matrix, standardisation) only on
    # (fold, mode) — never on the hyper-parameters. They cost far more than a fit's epochs, so they
    # are built once and reused across that entry's configurations. No stamped quantity changes:
    # fit_ladder(prepared=...) is asserted identical to the unprepared path for all five modes.
    block_cache: dict = {}
    prep_cache: dict = {}

    with TrainingRun(workstream=WORKSTREAM, experiment=experiment,
                     config={"track": track, "arms": args.arms, "n_cells": len(cells),
                             "codepin_sha256": args.codepin_sha, "pre_review": True,
                             "n_folds": N_FOLDS, "seed": R3.SEED,
                             "primary_statistic": "micro_rmse on EXACT observations only (R5)"},
                     plan_ref="docs/preregistration/chemtox_round3_amendment_reissue_02.md",
                     artifacts_dir=str(RUN_ROOT)) as run:
        run.note(f"S3: training side {trep['training_rows']} rows, {trep['units_drawn']} units "
                 f"held out by {trep['excluded_by']}")
        fold_by = {f["name"]: f for f in folds}
        for cell in cells:
            if (time.time() - t0) / 3600.0 >= args.max_hours:
                print(f"BOUND after {done + skipped + failed} of {len(cells)}")
                break
            arm, ci, fname = cell["arm"], cell["ci"], cell["fold"]
            d = RUN_ROOT / track / arm / f"c{ci:02d}" / fname
            d.mkdir(parents=True, exist_ok=True)
            if (d / "DONE.json").exists():
                skipped += 1
                continue
            f = fold_by[fname]
            tr, va = train_all[f["train"]], train_all[f["val"]]
            LD.assert_track_isolation(tr, "T7" if track == "T7x" else "T8",
                                      natural_block=BLOCK_DIR / f"chemtox_round3_{track}.parquet",
                                      balanced_block=BLOCK_DIR / f"chemtox_round3_{track}.parquet")
            if fname not in block_cache:
                block_cache[fname] = H.ParityBlock().fit(tr)
            blk = block_cache[fname]
            split_name = f"{track}/pool_val/{fname}"

            # ---- F4: THE MECHANICAL PARITY GATE, before ANY arm of this fold is fitted.
            # It derives what every arm will receive AND what each arm's own construction will
            # actually consume, without fitting anything; refuses the fold if any arm is offered a
            # different row-id set, column set or row cap, or if two arms declared to share a
            # realised construction do not; then groups the arms by REALISED row usage and calls
            # the PINNED ARMS.assert_parity over every group with two or more parity-bound arms.
            #
            # Two earlier versions of this block were defective. The first ran AFTER the fit, so
            # the first arm of every fold was scored unchecked. The second ran here but grouped on
            # the declared construction STRING, which put A2, A3 and A4 in three singleton groups
            # although all three provably consume the same observations, so the pinned authority
            # was called on none of the 286 live folds (determination 2026-12-16 §1 and §4).
            #
            # This call site must stay above every fit in this loop. That is checked by an AST walk
            # of this function and by an instrumented run of main(), because the test that used to
            # check it compared string offsets and was satisfied inside the --smoke block
            # (determination §5). If --arms names fewer than two members of a declared group, the
            # gate has nothing to compare and says so in the report rather than implying it checked.
            if fname not in parity_done:
                try:
                    # plan_arm now RUNS each arm's own construction, so it can refuse here (an arm
                    # with no declared derivation, a duplicated result_id, a frame the construction
                    # rejects). Planning is inside the try so such a fold is REFUSED and recorded
                    # like any other parity failure, instead of taking the whole job down.
                    plans = [PAR.plan_arm(a, tr, blk, emb_columns=emb_cols, row_cap=None,
                                          published_form=(a in PUBLISHED_FORM))
                             for a in args.arms]
                    parity_report[fname] = PAR.parity_gate(
                        fname, plans, candidate="p1_ladder_A3", say=run.note)
                except (PAR.ParityError, LD.LadderDataError) as pexc:
                    msg = str(pexc)[:900]
                    registry.log_result(
                        workstream=WORKSTREAM, experiment=experiment, model="parity_gate",
                        metric="parity_failed", value=1.0, split=split_name,
                        n=int(f["val"].sum()), target=LD.TARGET,
                        config={"fold": fname, "arms": list(args.arms)},
                        notes="A4 / amendment §3: fold refused before any fit. " + msg,
                        extra={"pre_review": True, "codepin_sha256": args.codepin_sha,
                               "track": track, "error": msg})
                    print(f"{track} {fname}: PARITY REFUSED — {msg[:200]}")
                    failed += 1
                    continue
                parity_done.add(fname)
                # N2: write what the gate DERIVED, here, before this fold is fitted, so the claim
                # that it agrees with every row's extra.detail is a diff and not an assertion.
                (RUN_ROOT / f"parity_realised_usage_{track}.json").write_text(json.dumps(
                    realised_usage_artefact(
                        track, parity_report, codepin_sha=args.codepin_sha,
                        provenance="production run of scripts/train/chemtox_round3_p1x.py"),
                    indent=1, default=str) + "\n")
            try:
                if arm == "trident2_reimpl":
                    params = T2.grid(8)[ci]
                    fitted = T2.fit_trident2(tr, blk, emb_columns=emb_cols, params=params,
                                             seed=0, threads=args.threads)
                    pred = T2.predict_trident2(fitted, va, blk)
                    detail = {"epochs_run": fitted.epochs_run, "rows": fitted.n_rows,
                              "rows_by_task": fitted.rows_by_task,
                              "deviations": list(T2.DEVIATIONS)}
                    feats = fitted.columns
                else:
                    mode = arm.split("_")[-1]
                    params = L.grid(args.n_configs)[ci]
                    pk = (fname, mode)
                    if pk not in prep_cache:
                        prep_cache[pk] = L.prepare_ladder(tr, blk, emb_columns=emb_cols,
                                                          mode=mode)
                    fitted = L.fit_ladder(tr, blk, emb_columns=emb_cols, mode=mode,
                                          params=params, seed=0, threads=args.threads,
                                          prepared=prep_cache[pk])
                    pred = L.predict_ladder(fitted, va, blk)
                    detail = {"epochs_run": fitted.epochs_run, "observations": fitted.n_obs,
                              "censored_fraction": round(fitted.censored_fraction, 4),
                              "interval_report": fitted.interval_report}
                    feats = fitted.columns
                sc = score_exact_only(va, pred)
            except Exception as exc:                                 # noqa: BLE001
                msg = f"{type(exc).__name__}: {exc}"[:500]
                registry.log_result(
                    workstream=WORKSTREAM, experiment=experiment, model=arm,
                    metric="fit_failed", value=1.0, split=split_name, n=int(f["val"].sum()),
                    target=LD.TARGET, config={"config_index": ci, "fold": fname, "seed": 0},
                    notes=f"kill rule 5: fit failure counted; {msg}",
                    extra={"pre_review": True, "codepin_sha256": args.codepin_sha,
                           "track": track, "error": msg})
                failed += 1
                print(f"{track} {arm} c{ci:02d} {fname}: FAILED {msg[:120]}")
                continue

            pd.DataFrame({"result_id": va["result_id"].astype(str).to_numpy(),
                          "prediction": pred}).to_parquet(d / "predictions.parquet", index=False)
            row = registry.log_result(
                workstream=WORKSTREAM, experiment=experiment, model=arm,
                metric="micro_rmse_exact", value=sc["micro_rmse_exact"], split=split_name,
                n=sc["n_exact_scored"], target=LD.TARGET,
                is_baseline=(arm != "p1_ladder_A3"),
                config={"config_index": ci, "fold": fname, "seed": 0, **params},
                artifacts=[str(d / "predictions.parquet")],
                notes=("round-3 pool-validation development under P3-1 (pre-review), on the "
                       "stamped T7x/T8x design (re-issue 02, row cdc329f62051). PRIMARY = "
                       "micro-RMSE on EXACT observations only (R5); censored rows are reported as "
                       "interval coverage and never scored as points. Strict S3. Nothing is final "
                       "until the review passes and the lead stamps the code-pin entry."),
                extra={"pre_review": True, "codepin_sha256": args.codepin_sha,
                       "codepin_row": pin["row_id"], "track": track, "arm": arm, "fold": fname,
                       "fold_definition": f["definition"],
                       "fold_rows": {"train": int(f["train"].sum()),
                                     "val": int(f["val"].sum())},
                       "primary_statistic": "micro_rmse on exact observations only (R5)",
                       **{k: v for k, v in sc.items() if k != "micro_rmse_exact"},
                       "s3_isolation": "asserted per fold on the fitted frame",
                       "parity_gate": parity_report.get(fname),
                       "training_side": {k: v for k, v in trep.items() if k != "universe"},
                       "committed_effect": R3.COMMITTED_EFFECT,
                       # erratum 02 §4: READ from BLOCKS_X_DECLARED.json, never a constant. The
                       # withdrawn equal-k pair is written beside it under its own honest name.
                       "block_mde_icc1_realised": mdes["mde_icc1_realised"],
                       "block_mde_icc1_as_stamped_equal_k":
                           mdes["mde_icc1_as_stamped_equal_k"],
                       "block_mde_icc05_realised": mdes["mde_icc05_realised"],
                       "block_mde_source": {k: mdes[k] for k in
                                            ("equal_k_claim", "source_file", "source_sha256",
                                             "erratum")},
                       "label_scope": LABEL_SCOPE[track],
                       "r1_disclosure": DISCLOSURE,
                       "thin_margin_condition": ("any drawn row unusable at the look makes this "
                                                 "block descriptive"),
                       "detail": detail,
                       "fit_seconds": round(fitted.fit_seconds, 2),
                       "not_final_until": "review passes and the lead stamps the code-pin entry"})
            (d / "DONE.json").write_text(json.dumps(
                {"row_id": row["id"], "micro_rmse_exact": sc["micro_rmse_exact"]}) + "\n")
            done += 1
            print(f"{track} {arm} c{ci:02d} {fname}: {sc['micro_rmse_exact']:.4f} "
                  f"(n_exact={sc['n_exact_scored']}, {fitted.fit_seconds:.0f}s) -> {row['id'][:12]}")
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
