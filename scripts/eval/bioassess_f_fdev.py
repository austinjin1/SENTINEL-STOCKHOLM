#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M5-F French development design runner (protocol §8–§9.5; round-3 amendment §3, §5, §8; gates G4, G5, G10).

Every stage names a registered code-pin entry (``--codepin-sha``, `ftrack.assert_codepin`; rulings part 3, P3-1),
and every registry row carries ``extra.pre_review = true`` and that sha256.

**Stages**

    design --form inputs|labelled          the design (`fdesign`). `labelled` needs the lead's G4 row
    refs   --track T --models a,b          comparator predictions, one file per (track, model, unit), seed 0
    ma     --track F-Z|F-A --recipe r      BioSet-MA fits (GPU, chunked, resumable); predictions are never scored
    table  --track T [--candidates]        the comparator development table of the track (G5)

**Pools** (`ftrack`, protocol §3–§4).
- **F-Z** trains on the UK allowed rows only. So one fit per (model, target) predicts every French development row: the
  unit name is `all`. Its fits need no French label and run on the inputs design before G4. Its predictions are
  computed for every French invertebrate row of 2019–2021. The region-context configurations (#7, #10) predict per
  region unit, so after G4.
- **F-A / F-T** score unit u on its French invertebrate rows of 2019–2021 (`ftrack.test_ids`). They train on French
  rows ≤ 2017 outside u, farther than 1 km from u's scored stations, plus the UK allowed rows. That needs the units and
  the labels, so the labelled design (after G4). One BioSet-MA fit serves both F-A and F-T (§9.3): its predictions are
  written under both tracks, except #9 `ma_full_st` (F-A only).
- Every fit passes `ftrack.assert_fit_ids`. Checkpoints carry the training-id record and load only through
  `ftrack.load_checkpoint`.

**No candidate number before its gates.** `table` tables references only. `table --candidates` refuses unless:
- the lead's G4 row exists (`ftrack.assert_g4`);
- every required reference of the track (`REQUIRED_REFS`, G5) has stored predictions for every unit and every final
  target. A required family that is not implemented yet has no predictions, so the gate stays closed;
- MEMLM is stored on the targets of the cells confirmatory at G4 (ruling 1; final MEMLM / MEMLMc ruling M-2, row
  `16cb265461d0`). MEMLMc is "not compared, reason: cost" on every cell (M-1; `NOT_COMPARED`);
- the MEMLM and MEMLMc cost rows exist (amendment §3.3).

BioSet-MA fits print no inner-validation number and no epoch count. `--time-only E` is the timing run on UK rows that
sets a configuration's chunk length (§9.1): it trains E epochs on the UK allowed rows, makes no prediction, and logs
only its seconds per epoch.

**Derived references (addendum_11).** `table` forms the item-7 baseline ensembles from stored predictions and names the
strongest baseline ensemble per target. `region-offset` then fits the region-offset model on it (out-of-fold
residuals, 5 folds grouped by pseudo-region). Neither is a candidate.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.core import paths
from sentinel.core.registry import file_sha256, log_result
from sentinel.core.runlog import TrainingRun
from sentinel.models.bioassess import bioset_ma as MA
from sentinel.models.bioassess import fdata as FD
from sentinel.models.bioassess import fdesign as FS
from sentinel.models.bioassess import fdev as FV
from sentinel.models.bioassess import ftrack as F

OUT = FS.FDEV_DIR
EXPERIMENT = "bioassess_f/fdev_r3"
# D-PLANREF (lead ruling row 932b1be59c03 item 3 and its erratum 4b04d6abeb86): `plan_ref` points at the governing
# plan and is NOT a claim about a row's seed. The literal "seed 0" is removed here so that rows written from now on
# do not restate a seed the row already carries in `config.seed`, which governs. Rows written BEFORE this change keep
# the old string and are disclosed, never rewritten.
PLAN = "bioassess_f_protocol.md §8-§9.5; round-3 amendment §3, §5, §8 (French development design)"
DATA = ["naiades_f (unlocked)", "uk_ea_ecology", "taxonomy_harmonised"]
SPLIT = "fdev: French 2019-21 invertebrate operations by region unit; F-A/F-T train <= 2017 outside the unit + UK"
ALL = "all"                                               # F-Z: one fit on the UK allowed rows predicts every unit
FZ_RECIPES = ("ma_zs", "ma_zs_inv")                       # #7 and its signature switch #10
FA_RECIPES = ("ma_inv", "ma_full", "ma_full_rc", "ma_full_noattn", "ma_full_st")   # #1, #2, #3, #4', #9
FA_ONLY = ("ma_full_st",)                                 # #9 is scored on F-A only (amendment §2)
# G5 reference families per track: protocol §8 items 1-3, 5-7, 9 and the F-Z input sets of ruling (a); amendment §3.3
# (`lgbm_full_tuned`, `_2a`); B1 (the fixed members). Names that are not implemented yet are listed on purpose: the
# candidate gate stays closed until each has stored predictions. No TabPFN model is in any list (lead ruling
# e84863dd805e and its revision 646092e919b2). MEMLM (authors' code) is required on the targets of the cells
# confirmatory at G4 (ruling 1; final ruling M-2, row 16cb265461d0; elsewhere "not compared, reason: cost").
MEMLM_REFS = ("memlm_authors", "memlm_authors_dia", "memlm_authors_2a")
# Lead rulings B7 and B7a (2026-12-08; review item B7; addendum_18): MEMLM's invertebrate, diatom-trained (i) and
# two-assemblage (ii) variants, chosen per target by the selection score like WA-PLS2's and kNN-MAT's (rulings §2.3).
# A D-4 per-form name is a record of the form measurement, never a comparator (review B1).
FORM_NAME_RE = re.compile(r"^memlmc?_authors(_dia|_2a)?__(proportion|hellinger)$")
# On the F-MA stratum (F-A scored rows with an attached diatom operation), the diatom-trained variants are also
# reported as named comparators (rulings §2.3).
DIATOM_TRAINED = ("wapls2_dia", "knn_mat_dia", "memlm_authors_dia")
# Final lead ruling on MEMLM / MEMLMc cost (2026-12-08, row 16cb265461d0), M-1: MEMLMc is not compared on any cell.
# The table writes this list with the required references, and every claim's text names it (`CLAIM_TEXTS`).
NOT_COMPARED = {"memlmc_authors": "cost (lead ruling M-1, row 16cb265461d0): measured 5.75 six-thread job-hours per "
                                  "fit at 40,216 rows; projected 900-2,450 job-hours per track"}
# Sentences every M5-F claim text carries (the look's label step reads them from here):
# * N-3 of the TabPFN ruling, revision 1 (row 646092e919b2), verbatim;
# * M-1 of the final MEMLM / MEMLMc ruling (row 16cb265461d0), verbatim.
CLAIM_TEXTS = (
    "Comparisons are against the published methods for this task and the stamped baselines; TabPFN, a general-purpose "
    "tabular model not used for this task, was excluded by project decision.",
    "MEMLMc (the authors' learned-taxon variant) was not compared, for cost: measured 5.75 job-hours per fit, "
    "projected 900–2,450 job-hours per track.",
    "Non-published baselines were not compared, by project decision.",      # lead ruling cd0b3e328877 (addendum_20)
)
# Lead rulings of 2026-12-09 on the user's decision ("don't do that comparison then, focus on our models and pushing
# them to SOTA, just compare with published models"; rows cd0b3e328877 and da4d6bb7c3a4; addendum_20): the
# confirmatory comparators are the published methods only, as the lead confirmed them (citations verbatim). Every
# other reference model is dropped with no further fitting; its stored rows are descriptive only and reach no gate,
# label or Holm family.
PUBLISHED = {
    "memlm_authors": "MEMLM, authors' code (Sun, Holden & Birks 2024; Zenodo 13138593)",
    "memlm_authors_dia": "MEMLM, authors' code, diatom-trained variant (B7/B7a)",
    "memlm_authors_2a": "MEMLM, authors' code, two-assemblage variant (B7/B7a)",
    "wapls2": "WA-PLS2 (ter Braak & Juggins 1993)",
    "wapls2_dia": "WA-PLS2, diatom-trained variant",
    "wapls2_2a": "WA-PLS2, two-assemblage variant",
    "knn_mat": "kNN-MAT (Overpeck, Webb & Prentice 1985, Quaternary Research 23:87-108)",
    "knn_mat_dia": "kNN-MAT, diatom-trained variant",
    "knn_mat_2a": "kNN-MAT, two-assemblage variant",
    "bioinfer": "bio.infer 1.3.6 (Yuan 2007, J. Stat. Softw. 22(3))",
}
PUBLISHED_REFS = ("wapls2", "knn_mat", "wapls2_dia", "wapls2_2a", "knn_mat_dia", "knn_mat_2a", "bioinfer")
# The B1 members stay as fixed components of our ensembles #6 `ens_f` / #8 `ens_zs` and of the matched controls
# (ruling da4d6bb7c3a4, 1): fitted only as those need, never comparators.
ENSEMBLE_MEMBERS = {"F-A": FV.MEMBERS_F, "F-T": FV.MEMBERS_F, "F-Z": FV.MEMBERS_B2}
REQUIRED_REFS = {k: PUBLISHED_REFS + ENSEMBLE_MEMBERS[k] for k in ("F-A", "F-T", "F-Z")}
LABEL = "best among the published methods for this task"
# Lead ruling C7 (2026-12-15, row 03fb2d163abd, `bioassess_round3_lead_ruling_c7_d4_tie_20261215.md`): the D-4 tie is
# exact equality, per the stamped code; hellinger stands. Its dated disclosure, verbatim, goes beside every result that
# depends on D-4 (every MEMLM comparator row, label and look comparator; addendum_21).
D4_DISCLOSURE = ("2026-12-15 (lead ruling C7, row 03fb2d163abd): D-4 (assemblage-transform choice) used exact "
                 "equality as the tie rule, per the stamped code. The measured gap, 0.00194, lies inside protocol "
                 "§9.5's 0.002 configuration band. Under that band, D-4 would have been a tie that keeps proportion. "
                 "Hellinger was kept.")
CANDIDATE_PREFIXES = ("ma_", "ens_", "fxr_", "fzr_")       # BioSet-MA, its ensembles and their matched controls
# Seed replicates (addendum_22; protocol §9.3 "Ablations run seed 0. The confirmatory candidate of each track and its
# members run seeds 0, 1, 2 before the freeze candidate is written", and §7 "An ensemble's seed s is the mean of its
# members at seed s"). Development is seed 0; seeds 1 and 2 are the replicates, and nothing else runs at seed > 0.
REPLICATE_SEEDS = (1, 2)
REPLICATE_MA = {"F-A": ("ma_full",), "F-Z": ("ma_zs",)}            # F-A serves F-T (§9.3)
REPLICATE_REFS = {"F-A": FV.MEMBERS_F, "F-T": FV.MEMBERS_F, "F-Z": FV.MEMBERS_B2}


def check_seed(seed: int, track: str, models, kind: str) -> None:
    """Addendum_22: only the confirmatory candidates and their B1 members run seeds 1 and 2, and only those seeds.
    Seed 0 is development and is never re-run here: its stored files are the stamped ones."""
    if seed == 0:
        return
    if seed not in REPLICATE_SEEDS:
        raise SystemExit(f"--seed {seed}: the replicate seeds are {REPLICATE_SEEDS} (protocol §9.3); development is 0")
    allowed = (REPLICATE_MA.get(track, ()) if kind == "ma" else REPLICATE_REFS.get(track, ()))
    bad = [m for m in models if m not in allowed]
    if bad:
        raise SystemExit(f"--seed {seed} on {track}: {bad} are not the confirmatory candidate or its members "
                         f"({list(allowed)}); ablations and comparators run seed 0 (protocol §9.3)")
# Item-6 single ML baselines per track (protocol §8 item 6, the F-Z input sets of ruling (a); amendment §3.6:
# `lgbm_full_tuned` is eligible for "the three strongest singles"). Variants, once ruled, are chosen per target.
ITEM6 = {"F-A": ("rf__community", "rf__cctx", "gbm__community", "gbm__cctx", "mo_rf__community", "mo_rf__cctx",
                 "lgbm_full_tuned__community", "lgbm_full_tuned__cctx"),
         "F-Z": ("rf__community", "rf__coords", "rf__nocoords", "gbm__community", "gbm__coords", "gbm__nocoords",
                 "mo_rf__community", "mo_rf__coords", "mo_rf__nocoords", "lgbm_full_tuned__community",
                 "lgbm_full_tuned__coords", "lgbm_full_tuned__nocoords")}
ITEM6["F-T"] = ITEM6["F-A"]
# Item-7 baseline ensembles (comparator table §6): unweighted means of stored predictions, no new fit. RF + TabPFN and
# RF + LightGBM + TabPFN were cancelled with every TabPFN role (lead ruling of 2026-12-08, row e84863dd805e), so the
# item is "bens_top3*": per target, the three item-6 singles in their chosen variants with the highest development
# pooled R² (the stamped text of §6), ties by name; in F-Z within each input set, [community] counting as
# coordinate-free.
BENS: dict = {"F-A": {}, "F-Z": {}, "F-T": {}}
TOP3 = {"F-A": {"bens_top3": ITEM6["F-A"]},
        "F-Z": {"bens_top3__coords": tuple(m for m in ITEM6["F-Z"] if m.endswith("__coords")),
                "bens_top3__nocoords": tuple(m for m in ITEM6["F-Z"] if m.endswith(("__nocoords", "__community")))}}
TOP3["F-T"] = TOP3["F-A"]
REGION_OFFSET = ("region_offset", "region_offset_cv")       # α = 10 and the α-by-CV variant (2026-11-10T23:51Z)
# The variant protocol (lead ruling of 2026-12-08; comparator-table line of addendum_13). For each item-6 learner and
# input set: the base, and the six single changes "+dia", "+dionly", "+prev", "+rd", "+aux" (RF and yaml LightGBM only)
# and the pool change ("@fr" on F-A / F-T, "@nrsa" on F-Z). Per target, if the best single change beats the base by
# more than COMBINE_GAIN on the selection score, the best two single changes are run together as well. The tuned GBM
# takes no variant run of its own: its variant is the one the yaml LightGBM of the same input set chose (no "+aux"),
# and it is tuned on that variant and on the base; the better of the two is the comparator.
SINGLE_FLAGS = ("+dia", "+dionly", "+prev", "+rd", "+aux")
POOL_CHANGE = {"F-A": "@fr", "F-T": "@fr", "F-Z": "@nrsa"}
COMBINE_GAIN = 0.01
# Named comparators whose variant is chosen per target on French development, seed 0 (§8 "Comparator variants").
FAMILIES = {"wapls2": ("wapls2", "wapls2_dia", "wapls2_2a"), "knn_mat": ("knn_mat", "knn_mat_dia", "knn_mat_2a"),
            "region_offset": REGION_OFFSET, "memlm": MEMLM_REFS}
R_ENV = Path("/home/bcheng/miniconda3/envs/rbioinfer")      # bio.infer 1.3.6, as in M5-X
BIOINFER_R = paths.REPO_ROOT / "scripts" / "eval" / "bioassess_x_bioinfer.R"   # its generic `taxonomy` / `fold` modes


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def variant_bases(track: str) -> list[str]:
    """Item-6 bases that get variant runs: RF, yaml LightGBM and multi-output RF on each input set of the track."""
    return [b for b in ITEM6[track] if not b.startswith("lgbm_full_tuned")]


def tuned_bases(track: str) -> list[str]:
    return [b for b in ITEM6[track] if b.startswith("lgbm_full_tuned")]


def single_changes(base: str, track: str) -> list[str]:
    """The single-change variants of one base on one track (invalid combinations, e.g. "+aux" on a multi-output RF,
    are left out by the grammar)."""
    out = []
    for f in SINGLE_FLAGS + (POOL_CHANGE[track],):
        if FV.is_variant(base + f):
            out.append(base + f)
    return out


def single_variants(track: str) -> list[str]:
    return [v for b in variant_bases(track) for v in single_changes(b, track)]


def family_of(name: str) -> str | None:
    """The item-6 base a stored model belongs to (itself or one of its variants), else None."""
    if name in FV.ML_SPECS or name in FV.MO_RF_SPECS:
        return name
    return FV.parse_variant(name)[0] if FV.is_variant(name) else None


def combine(base: str, changes) -> str | None:
    """The variant name of ``base`` with the given single changes, in grammar order; None if undefined."""
    flags = [c for c in SINGLE_FLAGS if c in changes]
    pools = [c for c in changes if c.startswith("@")]
    name = base + "".join(flags) + "".join(pools)
    return name if FV.is_variant(name) else None


def distinct_pair(pair: str, first: str, second: str) -> bool:
    """A combination counts only if it is a model distinct from each of its two single changes (review A5;
    addendum_17): "+dionly" implies "+dia", so "+dia" with "+dionly" is the "+dionly" model itself and is skipped,
    and the search goes on to the next pair."""
    flags = FV.parse_variant(pair)[1:]
    return flags != FV.parse_variant(first)[1:] and flags != FV.parse_variant(second)[1:]


def stem(unit: str) -> str:
    return unit.replace("/", "_").replace(" ", "_").replace("+", "p")


def pred_file(track: str, model: str, unit: str, seed: int = 0, root: Path | None = None) -> Path:
    d = (root or OUT / "pred") / track / model / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    return d / (stem(unit) + ".parquet")


def guard(a) -> str:
    F.assert_stamped()
    F.assert_round3_stamped()
    if not a.codepin_sha:
        raise SystemExit("--codepin-sha is required (rulings part 3, P3-1)")
    F.assert_codepin(a.codepin_sha)
    return a.codepin_sha


# ------------------------------------------------------------------------------------------------ design
def design_path(form: str) -> Path:
    return OUT / f"design_{form}.pkl"


def load_design(track: str) -> tuple[FD.MADesign, str]:
    """The labelled design if it exists; otherwise, for F-Z only, the inputs design (no French label is needed).
    Every fit refuses a design not built from the codes file in force and stamped at G4 (addendum_17)."""
    for form in ("labelled", "inputs"):
        f = design_path(form)
        if f.exists() and (form == "labelled" or track == "F-Z"):
            with open(f, "rb") as fh:                    # our own file, written by the 'design' stage
                D = pickle.load(fh)
            F.assert_design_codes(D.info)
            return D, form
    raise SystemExit(f"{track}: no usable design; run 'design --form inputs' (F-Z) or, after G4, '--form labelled'")


def stage_design(a) -> int:
    sha = guard(a)
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.form == "inputs":
        D, rep = FS.build_inputs(), {}
        if design_path("labelled").exists():             # built from the old inputs: stale (addendum_17)
            design_path("labelled").unlink()
            (OUT / "design_labelled.json").unlink(missing_ok=True)
            rep["removed_stale_labelled_design"] = True
    else:
        F.assert_g4()
        if design_path("inputs").exists():
            with open(design_path("inputs"), "rb") as fh:  # our own file, written by 'design --form inputs'
                D0 = pickle.load(fh)
        else:
            D0 = FS.build_inputs()
        D, rep = FS.build_dev(D0)
    with open(design_path(a.form), "wb") as fh:
        pickle.dump(D, fh, protocol=4)
    rep = {"form": a.form, "info": D.info, **rep, "seconds": time.time() - t0, **F.pre_review_extra(sha)}
    (OUT / f"design_{a.form}.json").write_text(json.dumps(rep, indent=1, default=str))
    S = D.samples
    fr = (S["source"] == "fr").to_numpy()
    log(f"design {a.form}: {len(S)} rows ({int(fr.sum())} French, {int((~fr).sum())} UK); "
        f"French dev-scored rows {len(scored_rows(S))}; {time.time() - t0:.0f}s")
    return 0


def units_of(S: pd.DataFrame) -> list[str]:
    fr = (S["source"] == "fr").to_numpy()
    return sorted(set(S.loc[fr, "fold"].dropna().astype(str)))


def scored_rows(S: pd.DataFrame) -> pd.Index:
    """Every French development-scored row (2019-21 invertebrate operations), over all units."""
    parts = [F.test_ids(S, g, "dev") for g in units_of(S)]
    return pd.Index(np.concatenate([p.to_numpy(object) for p in parts])) if parts else pd.Index([])


def track_targets(track: str, form: str) -> list[str]:
    """The final targets of the split file after G4; before G4 (F-Z only) the stamped F-Z primary list."""
    f = paths_split()
    if form == "labelled" or f.exists():
        return FS.split_units(f)["final_targets"][track]
    return list(FD.PRIMARY["F-Z"])


def paths_split() -> Path:
    return paths.REPO_ROOT / F.SPLIT_FILE


def pool_and_test(S: pd.DataFrame, track: str, unit: str, model: str = "") -> tuple[pd.Index, pd.Index]:
    """The fold's training pool and scored rows. An "@nrsa" variant (F-Z only) trains on the UK + NRSA pool."""
    if track == "F-Z":
        extra = ("nrsa",) if model and FV.variant_pool(model) == "nrsa" else ()
        tr, te = F.training_ids(S, "F-Z", None, "dev", extra=extra), scored_rows(S)
        F.assert_fit_ids(tr, S, "F-Z", None, "dev", extra=extra)
        return tr, te
    tr, te = F.training_ids(S, track, unit, "dev"), F.test_ids(S, unit, "dev")
    F.assert_fit_ids(tr, S, track, unit, "dev")
    return tr, te


# ------------------------------------------------------------------------------------------------ references
def stage_refs(a) -> int:
    from sentinel.models.bioassess import fledger as LG

    sha = guard(a)
    seed = int(getattr(a, "seed", 0))
    check_seed(seed, a.track, a.models.split(","), "refs")                      # addendum_22
    led = LG.Process(f"fdev refs {a.track} {a.models} seed{seed}", threads=a.threads, codepin_sha256=sha)
    D, form = load_design(a.track)
    S = D.samples
    TB = FV.TaxonBlocks(D)
    units = [ALL] if a.track == "F-Z" else (a.units.split(",") if a.units else units_of(S))
    targets = [t for t in (a.targets.split(",") if a.targets else track_targets(a.track, form))]
    implemented = set(FV.ML_SPECS) | set(FV.SIMPLE) | set(FV.TRANSFER) | set(FV.INDEX_MODELS) \
        | set(FV.MO_RF_SPECS) | set(FV.TRANSFER_VARIANTS) | {"bioinfer"} \
        | (set(FV.FRANCE_ONLY) if a.track != "F-Z" else set())
    models = a.models.split(",")

    def ok_variant(m):                                    # "@fr" is an F-A / F-T pool, "@nrsa" an F-Z pool; "+rd"
        if not FV.is_variant(m):                          # needs the region units (after G4)
            return False
        _, flags, pool = FV.parse_variant(m)
        if pool and pool != POOL_CHANGE[a.track][1:]:
            return False
        return not ("+rd" in flags and form != "labelled")

    bad = [m for m in models if (m not in implemented and not ok_variant(m)) or m.startswith(CANDIDATE_PREFIXES)
           or m.startswith(("tabpfn", "b2_tabpfn"))]
    if bad:
        raise SystemExit(f"{bad}: not implemented for {a.track}, a candidate, or TabPFN (deferred by the lead, "
                         f"2026-12-08)")
    deadline = time.monotonic() + 60.0 * a.max_minutes
    for model in models:
        cfg = {"track": a.track, "model": model, "seed": seed, "targets": targets, "threads": a.threads,
               "design_form": form, "spec": repr(FV.ML_SPECS.get(model)), "rf_max_samples": FV.RF_MAX_SAMPLES,
               **F.pre_review_extra(sha)}
        with TrainingRun("bioassess", f"{EXPERIMENT}/{a.track}/{model}", config=cfg, data=DATA, plan_ref=PLAN,
                         iteration="dev", artifacts_dir=str(OUT / "pred" / a.track / model)) as run:
            for g in units:
                f = pred_file(a.track, model, g, seed)
                old = pd.read_parquet(f) if f.exists() else None
                todo = [t for t in targets if old is None or t not in old.columns]
                if not todo:
                    continue
                if time.monotonic() > deadline:
                    log(f"time limit reached before {a.track}/{model}/{g}; run again to resume")
                    run.note("time limit reached; resumable")
                    return 3
                tr, te = pool_and_test(S, a.track, g, model)
                base_pool = tr[(S.loc[tr, "source"] != "nrsa").to_numpy()]   # the candidate's pool never holds NRSA
                n_pool = int(len(MA.usable_ids(S, base_pool, FD.MODALITIES)))
                inv = tr[S.loc[tr, "has_inv"].to_numpy(bool)]
                fr_inv = inv[(S.loc[inv, "source"] == "fr").to_numpy()]
                inv_dia = inv[S.loc[inv, "diatom_key"].notna().to_numpy()]
                any_dia = tr[S.loc[tr, "diatom_key"].notna().to_numpy()]                # diatom-only rows too
                ru0, rc0, t0 = (resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN),
                                time.time())
                out = old.reindex(te) if old is not None else pd.DataFrame(index=te)
                preds, info = predict_unit(a, model, D, TB, tr, te, todo, g, seed=seed)
                for t in todo:
                    out[t] = preds[t]
                    inf = info[t]
                    par = inf.get("parity") or {}
                    want = FV.expected_fit_rows(model, D, tr, t)                       # amendment §3.2
                    n7 = int(np.isfinite(D.Y.loc[tr, t].to_numpy(float)).sum())
                    n7i = int(np.isfinite(D.Y.loc[inv, t].to_numpy(float)).sum())
                    n7f = int(np.isfinite(D.Y.loc[fr_inv, t].to_numpy(float)).sum())
                    n7d = int(np.isfinite(D.Y.loc[inv_dia, t].to_numpy(float)).sum())
                    n7a = int(np.isfinite(D.Y.loc[any_dia, t].to_numpy(float)).sum())
                    if par.get("label", t) != t:
                        raise AssertionError(f"parity: {a.track}/{model}/{g}: label {par.get('label')} is not {t}")
                    if par.get("n_fit_rows", 0) != want:
                        raise AssertionError(f"parity: {a.track}/{model}/{g}/{t} trained on {par.get('n_fit_rows')} "
                                             f"rows, the rule allows {want}; stopping (amendment §3.2)")
                    if want:
                        FV.parity_against_pool(model, par, n7, n7i, n_pool_of_7=n_pool, n_fr_inv_rows_of_7=n7f,
                                               n_inv_dia_rows_of_7=n7d, n_dia_rows_of_7=n7a)
                    par.update(n_rows_of_7=n7, n_inv_rows_of_7=n7i, n_pool_of_7=n_pool, n_fr_inv_rows_of_7=n7f,
                               n_inv_dia_rows_of_7=n7d, n_dia_rows_of_7=n7a,
                               label_id=f"{t} | {form} design (fdesign; flabels rules 1-11 for French rows)")
                    inf["parity"] = par
                out.to_parquet(f)
                ru1, rc1 = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
                cpu = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime) \
                    + (rc1.ru_utime - rc0.ru_utime) + (rc1.ru_stime - rc0.ru_stime)       # bio.infer runs in R
                side = f.with_suffix(".json")
                prev = json.loads(side.read_text()) if side.exists() else {"parts": []}
                prev["parts"].append({"targets": todo, "n_train_pool": int(len(tr)), "n_test": int(len(te)),
                                      "seconds": time.time() - t0, "cpu_seconds": cpu, "threads": a.threads,
                                      "six_thread_job_hours": cpu / 6.0 / 3600.0, "design_form": form, "info": info,
                                      **F.pre_review_extra(sha)})
                prev.update(track=a.track, model=model, unit=g, seed=seed)
                side.write_text(json.dumps(prev, default=str))
                log(f"{a.track}/{model}/{g}: {len(te)} rows, {len(todo)} targets, {time.time() - t0:.0f}s")
                led.entry(f"{a.track}/{model}/{g}")                 # G10 ledger: stops the run at the limit
            run.note("predictions stored; scores come from the 'table' stage")
    return 0


def predict_unit(a, model: str, D, TB, tr, te, todo, g, te_regions=None, seed: int = 0) -> tuple[dict, dict]:
    """Predictions of one reference for the targets ``todo`` on the rows ``te``, fitted on the pool ``tr``. Returns
    ({target: predictions}, {target: info with `parity`}). Per-target learners go through `fdev.fit_predict`; the
    multi-output RF fits once on every target column with >= 50 labelled rows; bio.infer runs in R."""
    # addendum_22: these routes cannot carry a seed. None is reachable from the replicate allow-list today
    # (`check_seed`), so this changes nothing now; it turns a future allow-list change from three identical
    # "replicates" reported as three seeds (the S10 class) into a loud refusal.
    seedless = ([f"{model}: the multi-output RF route takes no seed"]
                if model in FV.MO_RF_SPECS or (FV.is_variant(model) and FV.parse_variant(model)[0] in FV.MO_RF_SPECS)
                else [])
    if model == "bioinfer":
        seedless.append("bioinfer: bio.infer runs in R and takes no seed")
    flags = FV.parse_variant(model)[1] if FV.is_variant(model) else frozenset()
    seedless += [f"{model}: the {f} block is built at seed 0" for f in ("+rd", "+aux") if f in flags]
    if seed and seedless:
        raise SystemExit(f"--seed {seed}: {'; '.join(seedless)}; a replicate of this model would silently repeat "
                         f"seed 0 (protocol §9.3: only the confirmatory candidate and its members run seeds 1 and 2)")
    if model in FV.MO_RF_SPECS or (FV.is_variant(model) and FV.parse_variant(model)[0] in FV.MO_RF_SPECS):
        return _mo_rf_unit(a, model, D, TB, tr, te, todo, g)
    if model == "bioinfer":
        return _bioinfer_unit(a, D, tr, te, todo, g)
    rd = region_descriptors(D, TB, tr, te, g, te_regions) if "+rd" in flags else None
    aux = aux_features(a, D, TB, model, tr, te, g) if "+aux" in flags else None
    preds, info = {}, {}
    for t in todo:
        info[t] = {}
        preds[t] = FV.fit_predict(model, t, D, TB, tr, te, seed=seed, n_jobs=a.threads, device="cpu", info=info[t],
                                  inner_groups="region", region_desc=rd, aux_feats=aux)
    return preds, info


def aux_pool(model: str, S: pd.DataFrame, tr) -> tuple[pd.Index, str]:
    """The training pool the "+aux" block of ``model`` is fitted on: the variant's own pool (review A3; addendum_17).
    "@fr": the French rows of the fold's pool; "@nrsa": the UK + NRSA pool the caller passes; otherwise the pool."""
    tr = pd.Index(tr)
    pool = FV.variant_pool(model) if FV.is_variant(model) else None
    if pool == "fr":
        return tr[(S.loc[tr, "source"] == "fr").to_numpy()], "fr"
    return tr, (pool or "base")


def aux_features(a, D, TB, model: str, tr, te, g) -> pd.DataFrame:
    """The "+aux" block of ``model`` (`fdev.aux_oof_features`) on the model's own training pool, cached per learner,
    pool kind, track and unit, and reused only for exactly the same rows (review A3; addendum_17). A France-only
    variant therefore never sees out-of-fold predictions fitted on UK labels."""
    base = FV.parse_variant(model)[0]
    pool, kind = aux_pool(model, D.samples, tr)
    rows = pool.append(pd.Index(te))
    f = OUT / "aux" / f"{base}@{kind}" / a.track / f"{stem(g)}.parquet"
    if f.exists():
        A = pd.read_parquet(f)
        if len(A.index) == len(rows) and set(A.index) == set(rows):
            return A
    f.parent.mkdir(parents=True, exist_ok=True)
    A = FV.aux_oof_features(base, D, TB, pool, te, seed=0, n_jobs=a.threads)
    A.to_parquet(f)
    return A


def region_descriptors(D, TB, tr, te, g, te_regions=None) -> pd.DataFrame:
    """The 20 region descriptors (§8 item 9; `fregion`) of the pool rows (their training pseudo-region's other rows)
    and of the scored rows (their region unit's other scored rows, the candidates' mirror rule). ``te_regions``: the
    rows to predict are held-out pool rows (the region-offset model's out-of-fold refits, review B3), so they take
    their own pseudo-region's other rows, not a region unit."""
    from sentinel.models.bioassess import fregion as RG

    split = FS.split_units(paths_split())
    S = D.samples
    regions = RG.training_pseudo_regions(S, tr, seed=0)
    RD = RG.RegionDescriptors().fit(TB, tr, regions)
    d_tr = RD.row_descriptors(TB, tr, regions.reindex(tr).to_numpy(object), seed=0)
    if te_regions is not None:
        d_te = RD.row_descriptors(TB, te, pd.Series(te_regions).astype(str).to_numpy(object), seed=0)
    else:
        d_te = RD.row_descriptors(TB, te, S.loc[te, "fold"].astype(str).to_numpy(object), seed=0,
                                  region_index=split["k_of"])
    return pd.DataFrame(np.vstack([d_tr, d_te]), index=pd.Index(tr).append(pd.Index(te)))


def _mo_rf_unit(a, model, D, TB, tr, te, todo, g) -> tuple[dict, dict]:
    """Comparator table §4: one forest on the target matrix (every `fdata.Y_COLUMNS` column with >= 50 labelled
    training rows); the rows of the fit are the pool's rows with at least one of those labels: invertebrate rows, or
    every row for "+dionly", French rows only for "@fr". Variants as for the other item-6 learners (no "+aux")."""
    S = D.samples
    _, kw = FV.spec_of(model)
    flags = FV.parse_variant(model)[1] if FV.is_variant(model) else frozenset()
    inv = tr if FV.all_rows(model) else tr[S.loc[tr, "has_inv"].to_numpy(bool)]
    if FV.france_only(model):
        inv = inv[(S.loc[inv, "source"] == "fr").to_numpy()]
    Yi = D.Y.loc[inv, list(FD.Y_COLUMNS)]
    cols = [c for c in FD.Y_COLUMNS if int(Yi[c].notna().sum()) >= FV.MO_RF_MIN_ROWS]
    rows = inv[Yi[cols].notna().any(axis=1).to_numpy()]
    prev_ids = None
    if kw.get("prevalence"):                              # the candidate's pool (R1), never NRSA rows
        prev_ids = MA.usable_ids(S, tr[(S.loc[tr, "source"] != "nrsa").to_numpy()], FD.MODALITIES)
    fz = FV.FFeaturizer(**kw).fit(TB, rows, prevalence_ids=prev_ids)
    Xtr, Xte = fz.transform(TB, rows), fz.transform(TB, te)
    if "+rd" in flags:
        rd = region_descriptors(D, TB, tr, te, g)
        Xtr, Xte = np.hstack([Xtr, rd.loc[rows].to_numpy(float)]), np.hstack([Xte, rd.loc[te].to_numpy(float)])
    inf0 = {}
    P = FV.mo_rf_fit_predict(Xtr, D.Y.loc[rows, cols].to_numpy(float), Xte, seed=0, n_jobs=a.threads, info=inf0)
    preds, info = {}, {}
    for t in todo:
        j = cols.index(t) if t in cols else None
        preds[t] = P[:, j] if j is not None else np.full(len(te), np.nan)
        n_t = int(D.Y.loc[rows, t].notna().sum())
        info[t] = {**inf0, **fz.info_, "target_matrix": cols, "parity": {
            "label": t, "n_fit_rows": n_t, "n_matrix_rows": int(len(rows)), "row_cap": "none (amendment §3.1)",
            "rows": "pool rows with >= 1 label of the target matrix; this target's leaf values use its "
                    "labelled rows", "blocks": {**{k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()},
                                                **({"region_descriptors": 20} if "+rd" in flags else {})},
            "rf_max_samples": FV.RF_MAX_SAMPLES, "prevalence_pool_rows": (int(len(prev_ids)) if prev_ids is not None
                                                                          else None)}}
    return preds, info


def bioinfer_taxonomy() -> Path:
    """bio.infer's own ITIS taxonomy of every invertebrate name of the inputs design (once; `get.taxonomic` with the
    M5-X headless defaults). Writes the ITIS coverage of French and UK names (comparator table §3)."""
    import subprocess

    d = OUT / "bioinfer"
    rds = d / "taxonomy.rds"
    if rds.exists():
        return rds
    d.mkdir(parents=True, exist_ok=True)
    D, _ = load_design("F-Z")
    tok = D.tokens["invertebrate"]
    pd.DataFrame({"name": sorted(tok["name"].dropna().astype(str).unique())}).to_csv(d / "names.csv", index=False)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    r = subprocess.run([str(R_ENV / "bin" / "Rscript"), str(BIOINFER_R), "taxonomy", str(d / "names.csv"), str(rds)],
                       capture_output=True, text=True, env=env)
    (d / "taxonomy.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0 or not rds.exists():
        raise RuntimeError(f"bio.infer taxonomy failed (exit {r.returncode}); see {d / 'taxonomy.log'}")
    conv = ("x <- readRDS(commandArgs(TRUE)[1]); write.csv(data.frame(Taxon = x$Taxon, itis = !is.na(x$PHYLUM)), "
            "commandArgs(TRUE)[2], row.names = FALSE)")
    subprocess.run([str(R_ENV / "bin" / "Rscript"), "-e", conv, str(rds), str(d / "taxonomy_match.csv")], check=True,
                   capture_output=True, text=True, env=env)
    m = pd.read_csv(d / "taxonomy_match.csv").drop_duplicates("Taxon").set_index("Taxon")["itis"]
    src = D.samples["source"].reindex(tok["key"].to_numpy()).to_numpy()
    cov = {}
    for label, sel in (("french", src == "fr"), ("uk", src != "fr")):
        names = set(tok.loc[sel, "name"].dropna().astype(str))
        cov[label] = {"names": len(names), "matched_to_itis": int(m.reindex(sorted(names)).fillna(False).sum())}
    (d / "itis_coverage.json").write_text(json.dumps(cov, indent=1))      # comparator table §3: reported
    return rds


def _bioinfer_unit(a, D, tr, te, todo, g) -> tuple[dict, dict]:
    """bio.infer 1.3.6 through its own OTU pipeline (comparator table §3; amendment §3.1: every labelled training
    row): the M5-X R `fold` mode on this unit's invertebrate pool rows and its scored rows."""
    import subprocess

    S = D.samples
    rds = bioinfer_taxonomy()
    inv = tr[S.loc[tr, "has_inv"].to_numpy(bool)]
    Y = D.Y.loc[inv, list(todo)]
    Y = Y[Y.notna().any(axis=1)]
    d = OUT / "bioinfer" / a.track / stem(g)
    d.mkdir(parents=True, exist_ok=True)
    tok = D.tokens["invertebrate"]

    def tokens_of(ids):                                  # one row per (row id, taxon name), as in M5-X export-r
        k = S.loc[ids, "inv_key"].astype(str)
        m = pd.DataFrame({"key": k.to_numpy(), "visit_id": np.asarray(ids, object)})
        return tok[tok["key"].isin(set(k))].merge(m, on="key")[["visit_id", "name", "count"]]

    tokens_of(Y.index).to_csv(d / "train_tokens.csv", index=False)
    tokens_of(te).to_csv(d / "test_tokens.csv", index=False)
    pd.DataFrame({"visit_id": te}).to_csv(d / "test_ids.csv", index=False)
    Y.rename_axis("visit_id").reset_index().to_csv(d / "train_y.csv", index=False)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    r = subprocess.run([str(R_ENV / "bin" / "Rscript"), str(BIOINFER_R), "fold", str(d), str(rds), str(d / "pred.csv")],
                       capture_output=True, text=True, env=env)
    (d / "fold.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"bio.infer failed on {a.track}/{g} (exit {r.returncode}); see {d / 'fold.log'}")
    P = pd.read_csv(d / "pred.csv").set_index("visit_id").reindex(te)
    R_info = pd.read_csv(d / "pred_info.csv").set_index("target")
    preds, info = {}, {}
    for t in todo:
        preds[t] = P[t].to_numpy(float) if t in P else np.full(len(te), np.nan)
        ri = R_info.loc[t].to_dict() if t in R_info.index else {}
        info[t] = {"bioinfer": ri, "parity": {"label": t, "n_fit_rows": int(Y[t].notna().sum()),
                                              "row_cap": "none (amendment §3.1)",
                                              "rows": "labelled rows with an invertebrate list",
                                              "blocks": {"modalities": ["invertebrate"], "pipeline": "bio.infer OTU"}}}
    return preds, info


# ------------------------------------------------------------------------------------------------ BioSet-MA
def ma_primary(recipe: str, track: str) -> list[str]:
    """Early-stopping columns (§9.1): the F-Z primary columns for #7 / #10; the F-A and F-T primary columns together
    for #1-#4'; the F-A primary columns for #9 (its heads are restricted to them, amendment §2)."""
    if track == "F-Z":
        return list(FD.PRIMARY["F-Z"])
    if recipe in FA_ONLY:
        return list(FD.PRIMARY["F-A"])
    return list(dict.fromkeys(FD.PRIMARY["F-A"] + FD.PRIMARY["F-T"]))


def stage_ma(a) -> int:
    import torch

    sha = guard(a)
    seed = int(getattr(a, "seed", 0))
    check_seed(seed, a.track, [a.recipe], "ma")                                # addendum_22
    if seed and a.time_only:
        raise SystemExit("--time-only is a seed-0 timing run (§9.1)")
    allowed = FZ_RECIPES if a.track == "F-Z" else FA_RECIPES
    if a.track not in ("F-Z", "F-A") or a.recipe not in allowed:
        raise SystemExit(f"'ma': --track F-Z with {FZ_RECIPES}, or --track F-A (serves F-T) with {FA_RECIPES}")
    torch.set_num_threads(a.threads)
    device = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    D, form = load_design("F-Z" if a.time_only else a.track)
    S = D.samples
    cols = list(FD.Y_COLUMNS)
    name = a.recipe
    primary = ma_primary(name, a.track)
    if a.time_only:                                       # §9.1: the chunk length, from a timing run on UK rows
        units = ["uk_timing"]
    elif a.track == "F-Z":
        units = [ALL]
    else:
        units = a.units.split(",") if a.units else units_of(S)
    split = FS.split_units(paths_split()) if paths_split().exists() else None
    deadline = time.monotonic() + 60.0 * a.max_minutes
    ck_dir = OUT / "ckpt" / a.track / name / f"seed{seed}"                     # addendum_22: one tree per seed
    ck_dir.mkdir(parents=True, exist_ok=True)
    for g in units:
        guard_track, guard_g = ("F-Z", None) if a.track == "F-Z" or a.time_only else ("F-A", g)
        ck = ck_dir / f"{stem(g)}.pt"
        if not a.time_only and not ck.exists():
            if time.monotonic() > deadline:
                log(f"time limit reached before {g}; run again to resume")
                return 3
            over = {"max_epochs": a.time_only, "patience": a.time_only} if a.time_only else {}
            cfg = MA.recipe(name, **over)
            rc = {"recipe": name, "cfg": cfg, "track": a.track, "unit": g, "seed": seed, "device": device,
                  "chunk_epochs": a.chunk_epochs, "time_only": a.time_only, "design_form": form,
                  **F.pre_review_extra(sha)}
            rc_exp = f"{EXPERIMENT}/{a.track}/{name}"
            with TrainingRun("bioassess", rc_exp, config=rc, data=DATA, plan_ref=PLAN, iteration="dev",
                             artifacts_dir=str(ck_dir)) as run:
                rcode = _fit_unit(a, run, D, cfg, name, g, guard_track, guard_g, primary, cols, ck, device, sha,
                                  seed,
                                  deadline)
                if rcode:
                    return rcode
        elif a.time_only:
            if any(r.get("metric") == "epoch_seconds" for r in F.gate_rows(f"{EXPERIMENT}/{name}_timing")):
                log(f"timing {name}: already logged")         # one timing run per configuration (§9.1)
                continue
            cfg = MA.recipe(name, max_epochs=a.time_only, patience=a.time_only)
            rc = {"recipe": name, "cfg": cfg, "time_only": a.time_only, "device": device, **F.pre_review_extra(sha)}
            with TrainingRun("bioassess", f"{EXPERIMENT}/{name}_timing", config=rc, data=DATA, plan_ref=PLAN,
                             iteration="dev", artifacts_dir=str(ck_dir)) as run:
                # D-ARITY (row 932b1be59c03 item 1): a22 added `seed` to _fit_unit and updated the fit call site
                # above but not this one, so this passed 14 arguments to a 15-parameter function and `deadline`
                # landed in the `seed` slot. `--time-only` is a seed-0 timing run (refused above for seed != 0), so
                # `seed` is 0 here; it is passed by name together with `deadline` so neither can shift again.
                _fit_unit(a, run, D, cfg, name, g, "F-Z", None, primary, cols, None, device, sha,
                          seed=seed, deadline=deadline)
            continue
        if a.time_only:
            continue
        _predict_unit(a, D, form, split, name, g, guard_track, guard_g, ck, device, sha, seed)
    return 0


def _fit_unit(a, run, D, cfg, name, g, guard_track, guard_g, primary, cols, ck, device, sha, seed, deadline) -> int:
    import torch

    S = D.samples
    cols = MA.select_columns(cfg, cols, primary)          # R6: #9 trains on the F-A primary ±30-day columns only
    t0 = time.time()
    tr_ids = F.training_ids(S, guard_track, guard_g, "dev")
    pool = MA.usable_ids(S, tr_ids, cfg["modalities"])
    F.assert_fit_ids(pool, S, guard_track, guard_g, "dev")
    # Lead ruling of 2026-12-15, row 8d14a3f87acc: a replicate seed DRIVES the inner split, matching the installed
    # stamped `bioassess_f_ukdev.py` (`seed=a.seed`). Holding the partition fixed would remove a real source of
    # run-to-run variance, narrowing the per-seed deltas and flattering the seed mean on the robustness conditions a
    # positive label needs. The stamped OUTER split is untouched: only the inner partition drawn inside training is
    # reseeded (addendum_22; raised by the reviewer before any replicate fit ran).
    fit_ids, val_ids = MA.inner_split(S, pool, float(cfg["inner_val_frac"]), float(cfg["inner_block_km"]), seed=seed)
    F.assert_fit_ids(fit_ids.union(val_ids), S, guard_track, guard_g, "dev")
    feat = MA.MAFeaturizer(cfg).fit(D, pool)
    tr, va = feat.transform(D, fit_ids), feat.transform(D, val_ids)
    t_feat = time.time() - t0
    log(f"{a.track}/{name}/{g}: pool {len(pool)}, fit {len(fit_ids)}, inner-val {len(val_ids)}; "
        f"featurized in {t_feat:.0f}s")
    fit_args = (cfg, feat, tr, D.Y.loc[fit_ids, cols].to_numpy(float), va, D.Y.loc[val_ids, cols].to_numpy(float))
    fit_kw = {"columns": cols, "primary": primary, "seed": seed, "device": device, "log": None}  # no inner-val number
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    if a.time_only:
        fitted = MA.fit_ma(*fit_args, **fit_kw)
    else:
        resume = Path(str(ck).replace(".pt", ".resume.pt"))
        state = MA.load_fit_state(resume, S, guard_track, guard_g, "dev") if resume.exists() else None
        if state is not None:
            log(f"{g}: resumed at a saved resume point ({len(state['chunks'])} so far)")
            log_result(workstream="bioassess", experiment=f"{EXPERIMENT}/{a.track}/{name}/resume", model=name,
                       metric="resume_epoch", value=float(state["epoch"]), split=SPLIT, target=g,
                       notes="resume point of a chunked fit (lead ruling (o)); round 3, pre-review",
                       extra={"unit": g, "seed": seed, "chunks": state["chunks"], **F.pre_review_extra(sha)})
        fitted = None
        while fitted is None:
            fitted, state = MA.fit_ma_chunk(*fit_args, state=state, chunk_epochs=a.chunk_epochs, **fit_kw)
            if fitted is None:
                MA.save_fit_state(resume, state, pool, track=guard_track, g=guard_g, design="dev")
                if time.monotonic() > deadline:
                    log(f"time limit reached inside {g}; run again to resume")
                    run.note("stopped at a resume point; resumable")
                    return 3
    t_fit = time.time() - t0
    vram = torch.cuda.max_memory_allocated() / 2 ** 20 if device == "cuda" else 0.0
    if a.time_only:
        ep_s = t_fit / max(len(fitted.history), 1)
        log(f"timing {name}: {ep_s:.1f} s/epoch, peak VRAM {vram:.0f} MB")
        run.metric("epoch_seconds", ep_s)
        log_result(workstream="bioassess", experiment=f"{EXPERIMENT}/{name}_timing", model=name,
                   metric="epoch_seconds", value=ep_s, split="UK allowed rows (timing only)", n=len(fit_ids),
                   target="uk_timing", config={"recipe": name},
                   notes="timing run that fixes the chunk schedule (protocol §9.1); no validation number",
                   extra={"peak_vram_train_mb": vram, "featurize_seconds": t_feat, "device": device,
                          "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
                          "chunk_epochs_rule": "floor(5400 s / epoch_seconds), capped at max_epochs (100)",
                          "chunk_epochs": int(min(100, max(1, 5400 // max(ep_s, 1e-9)))),
                          **F.pre_review_extra(sha)})
        return 0
    MA.save_checkpoint(ck, fitted, feat, pool, track=guard_track, g=guard_g, design="dev")
    log(f"{a.track}/{name}/{g}: fit done, about {round(t_fit / 900.0) * 0.25:.2f} GPU-h, peak VRAM {vram:.0f} MB")
    for k, v in (("fit_rows", len(fit_ids)), ("inner_val_rows", len(val_ids)), ("featurize_seconds", t_feat),
                 ("peak_vram_train_mb", vram), ("n_params", fitted.n_params)):
        run.metric(k, v)
    resume = Path(str(ck).replace(".pt", ".resume.pt"))
    if resume.exists():
        resume.unlink()
        Path(str(resume) + F.SIDECAR_SUFFIX).unlink(missing_ok=True)
    ck.with_suffix(".json").write_text(json.dumps({
        "recipe": name, "track": a.track, "unit": g, "seed": seed,     # addendum_22: the replicate's own seed, so a
        "n_pool": int(len(pool)), "n_fit": int(len(fit_ids)),          # checkpoint's provenance matches its tree
        "n_inner_val": int(len(val_ids)), "gpu_hours_rounded_quarter": round(t_fit / 900.0) * 0.25,
        "peak_vram_train_mb": vram, "device": device, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        **F.pre_review_extra(sha)}))
    run.note("checkpoint stored; predictions are never scored here")
    return 0


def _predict_unit(a, D, form, split, name, g, guard_track, guard_g, ck, device, sha, seed: int = 0) -> None:
    """Predictions of a stored fit. The region token needs the region units of the split file (G4) and the unit
    index k of the mirror rule (§9.1); before G4 an F-Z fit is stored and its predictions wait."""
    S = D.samples
    if form != "labelled" or split is None:
        log(f"{a.track}/{name}/{g}: fit stored; predictions after G4 (region units)")
        return
    fitted, feat = MA.load_fitted(ck, S, guard_track, guard_g, "dev", device=device)
    cfg = fitted.cfg
    targets_units = units_of(S) if a.track == "F-Z" else [g]
    tracks = ("F-Z",) if a.track == "F-Z" else (("F-A",) if name in FA_ONLY else ("F-A", "F-T"))
    for u in targets_units:
        files = [pred_file(t, name, u, seed) for t in tracks]
        if all(f.exists() for f in files):
            continue
        te = F.test_ids(S, u, "dev")
        if not len(te):
            continue
        outs = {}
        if cfg["region_context"]:
            ctx = te                                     # the mirror rule's candidates (§9.1): the unit's scored rows
            p = fitted.predict(feat.transform(D, ctx), region=np.array([u] * len(ctx), object), device=device,
                               seed=seed, region_index={u: split["k_of"][u]})
            pos = pd.Index(ctx).get_indexer(te)
            outs[name] = (p["loc"][pos], p["scale"][pos])
            if a.track == "F-Z":                         # §9.1: the F-Z no-region ablation (region slot masked)
                p0 = fitted.predict(feat.transform(D, te), region=None, device=device, seed=seed)
                outs[name + "_noregion"] = (p0["loc"], p0["scale"])
        else:
            p = fitted.predict(feat.transform(D, te), region=None, device=device, seed=seed)
            outs[name] = (p["loc"], p["scale"])
        for nm, (loc, sc) in outs.items():
            out = pd.DataFrame(loc, index=te, columns=fitted.columns)
            for j, c in enumerate(fitted.columns):
                out["scale__" + c] = sc[:, j]
            for t in tracks:
                f = pred_file(t, nm, u, seed)
                out.to_parquet(f)
                f.with_suffix(".json").write_text(json.dumps({"model": nm, "track": t, "unit": u, "seed": seed,
                                                              "n_test": int(len(te)), "fit": str(ck), "scored": False,
                                                              **F.pre_review_extra(sha)}))
        log(f"{a.track}/{name}/{u}: predictions stored for {len(te)} rows (unscored)")


# ------------------------------------------------------------------------------------------------ table
def _unit_frames(track: str, model: str, units, seed: int = 0) -> list | None:
    """The stored unit files of a model (F-Z: the one file of unit `all`), or None if any is missing."""
    if track == "F-Z" and pred_file(track, model, ALL, seed).exists():
        return [pd.read_parquet(pred_file(track, model, ALL, seed))]
    fs = [pred_file(track, model, g, seed) for g in units]
    if not all(f.exists() for f in fs):
        return None
    return [pd.read_parquet(f) for f in fs]


def stored(track: str, model: str, units, targets, seed: int = 0) -> pd.DataFrame | None:
    """Stored predictions of a model over ``units`` with every target column in EVERY unit's file (review B4), or
    None. F-Z references are stored once (unit `all`)."""
    parts = _unit_frames(track, model, units, seed)
    if parts is None or not all(t in P.columns for P in parts for t in targets):
        return None
    return pd.concat(parts)


def stored_targets(track: str, model: str, units, targets) -> pd.DataFrame | None:
    """Per-target loading (review B1, B2): the model's stored predictions on the targets that every unit's file
    holds, which may be a subset of ``targets`` (MEMLM on its confirmatory targets; a planned variant on its planned
    targets). None if it holds none."""
    parts = _unit_frames(track, model, units)
    if parts is None:
        return None
    have = [t for t in targets if all(t in P.columns for P in parts)]
    return pd.concat([P[have] for P in parts]) if have else None


def fz_kill_file() -> Path:
    """The UK design's F-Z kill rule (amendment §5), written by `bioassess_f_ukdev.py table --candidates`."""
    return FV.UKDEV_DIR / "fz_kill_rule.json"


def bioinfer_flags(track: str, units, targets) -> dict:
    """Review B8: per target, from the units' sidecars (`pred_info.csv` of bio.infer's R `fold` mode; per unit and
    target the last stored part counts, as it wrote the stored column): `n_mean_filled`, the scored rows bio.infer
    itself set to the training mean because nothing was inferable (summed over the units on which it modelled a
    taxon), and `units_no_taxon`, the units on which it modelled no taxon (`n_taxa_modelled` == 0), where every row is
    the training mean. bio.infer is refused there (`load_references`)."""
    last = {}
    if track == "F-Z" and pred_file(track, "bioinfer", ALL).exists():
        fs = [(ALL, pred_file(track, "bioinfer", ALL))]
    else:
        fs = [(g, pred_file(track, "bioinfer", g)) for g in units]
    for g, f in fs:
        side = f.with_suffix(".json")
        if not side.exists():
            continue
        for part in json.loads(side.read_text()).get("parts", []):
            for t, inf in (part.get("info") or {}).items():
                b = (inf or {}).get("bioinfer") or {}
                if t in targets and b:
                    last[(g, t)] = b
    out = {}
    for (g, t), b in sorted(last.items()):
        o = out.setdefault(t, {"n_mean_filled": 0, "units_no_taxon": []})
        if float(b.get("n_taxa_modelled", 0) or 0) == 0:
            o["units_no_taxon"].append(g)
        else:
            o["n_mean_filled"] += int(float(b.get("n_mean_filled", 0) or 0))
    return out


def bioinfer_claim_texts(flags: dict) -> list[str]:
    """Review B8: the claim-text sentences on bio.infer's own training-mean fills and refusals, per target."""
    out = []
    for t, fl in sorted(flags.items()):
        s = (f"bio.infer, {t}: {fl['n_mean_filled']} scored rows took bio.infer's own training-mean fill (no "
             f"inferable taxon)")
        if fl["units_no_taxon"]:
            s += (f"; on unit(s) {', '.join(fl['units_no_taxon'])} it modelled no taxon and was refused there (those "
                  f"rows are counted as missing and filled with the unit's training mean, as for any missing "
                  f"prediction)")
        out.append(s + ".")
    return out


def load_references(track: str, units, targets, te, S, keep_candidate) -> tuple[dict, dict]:
    """The stored predictions of the track's models on the rows ``te``, per target (review B1, B2, B4): each model on
    the targets that every unit's file holds; never a D-4 form record (B1); a candidate only if
    ``keep_candidate(name)``. bio.infer (review B8): on a unit where it modelled no taxon its rows are set missing;
    a target on which it is refused on every unit is dropped. Returns (predictions, bio.infer flags)."""
    root = OUT / "pred" / track
    names = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    preds = {}
    for m in names:
        if m.startswith(CANDIDATE_PREFIXES) and not keep_candidate(m):
            continue                                      # no candidate is read unless asked for
        if FORM_NAME_RE.match(m):
            continue                                      # a D-4 form record, never a comparator (review B1)
        P = stored_targets(track, m, units, targets)
        if P is not None:
            preds[m] = P.reindex(te)
    flags = bioinfer_flags(track, units, targets)
    if "bioinfer" in preds:
        P = preds["bioinfer"]
        unit_of = (np.full(len(te), ALL, object) if track == "F-Z" and pred_file(track, "bioinfer", ALL).exists()
                   else S.loc[te, "fold"].astype(str).to_numpy(object))
        for t, fl in flags.items():
            if t in P.columns and fl["units_no_taxon"]:
                P.loc[np.isin(unit_of, fl["units_no_taxon"]), t] = np.nan
                if not np.isfinite(P[t].to_numpy(float)).any():
                    P.drop(columns=t, inplace=True)        # refused on every unit: not a comparator for t
        if P.shape[1] == 0:
            del preds["bioinfer"]
    return preds, flags


def check_plan(track: str, units, targets, te, S, Y, region, fill) -> None:
    """Review B5 (G5): the stored variant plan must be the plan of the current references table, recomputed here from
    the stored reference predictions (no candidate is read)."""
    preds, _ = load_references(track, units, targets, te, S, lambda m: False)
    rows, _ = score_models(preds, Y, te, region, fill, targets)
    T = pd.DataFrame(rows, columns=["model", "target", "selection_component"] if not rows else None)
    now = variant_plan(T, track, targets, "tuned", variant_plan(T, track, targets, "combos"))
    old = json.loads((OUT / f"variant_plan_{track}.json").read_text())
    if {k: sorted(v) for k, v in now["runs"].items()} != {k: sorted(v) for k, v in old["runs"].items()}:
        raise SystemExit(f"G5: the stored variant plan of {track} is not the plan of the current references table; "
                         f"run 'variant-plan' again (both phases) and its runs")


def memlm_missing_all(units) -> list[str]:
    """Lead ruling B7 (row 3e6181336374), order: no French candidate number is read until MEMLM's chosen variant
    exists on every confirmatory cell. The variant is chosen per target among the three, so all three must be stored
    on every confirmatory target of every track."""
    out = []
    for k in F.TRACKS:
        conf = confirmatory_targets(k)
        out += [f"{k}:{m}" for m in MEMLM_REFS if conf and stored(k, m, units, conf) is None]
    return out


def spec_sha256(track: str) -> str | None:
    f = OUT / f"strongest_ensemble_{track}.json"
    return file_sha256(f) if f.exists() else None


def region_offset_stale(track: str, units) -> list[str]:
    """Review B3: region-offset unit files whose sidecar does not record the current strongest-ensemble spec."""
    cur, bad = spec_sha256(track), []
    for n in REGION_OFFSET:
        for g in units:
            side = pred_file(track, n, g).with_suffix(".json")
            if side.exists() and json.loads(side.read_text()).get("spec_sha256") != cur:
                bad.append(f"{n}/{g}")
    return bad


def confirmatory_targets(track: str) -> list[str]:
    """Targets of the track with a confirmatory cell in the G4 power file (amendment §4.3); the file must exist."""
    f = paths.REPO_ROOT / "docs" / "preregistration" / "power_f_v1.json"
    if not f.exists():
        raise SystemExit(f"G4 incomplete: {f.name} is missing")
    cells = json.loads(f.read_text())["cells"]
    return sorted({FS.target_column(track, c["target"]) for c in cells if c["track"] == track and c["confirmatory"]})


def missing_references(track: str, units, targets) -> list[str]:
    """G5 (addendum_20, published comparators only): the track's published comparators and the B1 members of its
    ensembles without stored predictions for every unit and target; then MEMLM's three variants on the confirmatory
    targets of EVERY track (lead ruling B7's order; this reads the G4 power file and refuses without it). MEMLMc is
    not compared (M-1). The item-6 variant plan and the region-offset model are dropped, so G5 asks for neither."""
    miss = [m for m in REQUIRED_REFS[track] if stored(track, m, units, targets) is None]
    if miss:
        return miss
    return memlm_missing_all(units)


def comparator_set_text() -> str:
    """The comparator set, named in full in every claim (ruling cd0b3e328877, 4)."""
    return "Comparator set: " + "; ".join(PUBLISHED.values()) + ". MEMLMc was not compared (cost)."


def role_of(model: str) -> str:
    """addendum_20: "candidate" (BioSet-MA, its ensembles and matched controls), "published" (a confirmatory
    comparator), "member" (a B1 member of #6 / #8) or "descriptive" (a dropped reference's stored rows)."""
    if model.startswith(CANDIDATE_PREFIXES):
        return "candidate"
    if model in PUBLISHED:
        return "published"
    if model in FV.MEMBERS_F + FV.MEMBERS_B2:
        return "member"
    return "descriptive"


def listed_singles(preds: dict, sc: dict, targets) -> dict:
    """The published single comparators in their chosen variants (addendum_20): WA-PLS2, kNN-MAT and MEMLM, each
    chosen per target among its variants that hold the target, and bio.infer. They are the swap pool of the matched
    controls; a dropped reference never is (ruling da4d6bb7c3a4, 7)."""
    out = {}
    for f in ("wapls2", "knn_mat", "memlm"):              # per target, the variant chosen among those holding it
        P = {}
        for t in targets:
            have = sorted(v for v in FAMILIES[f] if v in sc and t in sc[v])
            if have:
                P[t] = preds[max(have, key=lambda v: (float(sc[v][t]["selection_component"]), -have.index(v)))][t]
        if P:
            out[f] = pd.DataFrame(P)
    if "bioinfer" in preds:
        out["bioinfer"] = preds["bioinfer"][[t for t in targets if t in preds["bioinfer"].columns]]
    return out


def score_models(preds: dict, Y: pd.DataFrame, te, region, fill, targets) -> tuple[list, dict]:
    """Pooled R², `r2_anomaly` and the rest per model and target, on the same rows for every model (a missing
    prediction takes the unit's training mean; the count is reported). Returns (rows, {model: {target: summary}})."""
    from sentinel.models.bioassess import evaluate as EV

    rows, sc = [], {}
    for m, P in sorted(preds.items()):
        for t in [t for t in targets if t in P.columns]:    # per target: a model is scored on the targets it holds
            y, p = Y.loc[te, t].to_numpy(float), P[t].to_numpy(float)
            miss = ~np.isfinite(p) & np.isfinite(y)
            p = np.where(np.isfinite(p), p, np.array([fill[g][t] for g in region]))
            sm = EV.summary(y, p, region)
            sm.pop("r2_by_region", None)
            sm["selection_component"] = (sm["r2"] + sm["r2_anomaly"]) / 2
            rows.append({"model": m, "target": t, "candidate": m.startswith(CANDIDATE_PREFIXES),
                         "n_missing_filled": int(miss.sum()), **sm})
            sc.setdefault(m, {})[t] = sm
    return rows, sc


def chosen_families(preds: dict, sc: dict, targets) -> tuple[dict, dict]:
    """§8 "Comparator variants": per item-6 family (a learner on one input set, with its stored variants) and target,
    the variant with the highest development selection score (seed 0; ties by name). Returns ({family: predictions of
    the chosen variants}, {family: {target: chosen name}})."""
    fams: dict = {}
    for m in preds:
        f = family_of(m)
        if f is not None and m in sc:
            fams.setdefault(f, []).append(m)
    out, chosen = {}, {}
    for f, mem in fams.items():
        mem = sorted(mem)
        pick = {}
        for t in targets:                                 # review B2: among the variants that hold the target
            have = [v for v in mem if t in sc[v]]
            if have:
                pick[t] = max(have, key=lambda v: (float(sc[v][t]["selection_component"]), -mem.index(v)))
        if pick:
            out[f] = pd.DataFrame({t: preds[v][t] for t, v in pick.items()})
            chosen[f] = pick
    return out, chosen


def baseline_ensembles(track: str, preds: dict, sc: dict, targets) -> tuple[dict, dict]:
    """Item-7 baseline ensembles from stored predictions (no new fit). ``preds`` / ``sc`` hold the item-6 families in
    their chosen variants. Returns ({name: predictions}, {name: {target: members}}). An ensemble whose members are not
    all stored is not formed."""
    out, members = {}, {}
    for name, mem in BENS[track].items():
        if all(m in preds for m in mem):
            out[name] = sum(preds[m][targets] for m in mem) / len(mem)
            members[name] = {t: list(mem) for t in targets}
    for name, pool in TOP3[track].items():
        avail = [m for m in pool if m in preds and m in sc]
        if len(avail) < 3:
            continue
        P, mem = pd.DataFrame(index=preds[avail[0]].index), {}
        for t in targets:
            have = [m for m in avail if t in sc[m]]
            if len(have) < 3:
                continue
            # lead ruling B6 (row ecbe4739dc25): ranked on the selection score, the mean of pooled R² and r2_anomaly
            best = sorted(have, key=lambda m: (-float(sc[m][t]["selection_component"]), m))[:3]   # ties: name order
            P[t] = sum(preds[m][t] for m in best) / 3.0
            mem[t] = best
        if mem:
            out[name], members[name] = P, mem
    return out, members


def stage_table(a) -> int:
    from sentinel.models.bioassess import fledger as LG

    sha = guard(a)
    # D-TABLE-SEED (row 932b1be59c03 item 2). `--seed` is a GLOBAL argument but `table` has no seed-aware read path:
    # `load_references` -> `stored_targets` -> `_unit_frames` take the default `seed=0`, so this stage scores
    # `pred/<track>/<model>/seed0` whatever `--seed` says. The row's seed was hardcoded to 0, which was TRUE of the
    # data but made `--seed` silently inert. Refusing a non-zero seed turns a silently ignored argument into a loud
    # one and makes the row's seed provably the seed that was read. Per-seed inputs are inventoried by `replicates`,
    # which reads every seed itself (`replicate_inventory`) and writes no registry row.
    seed = int(getattr(a, "seed", 0))
    if seed:
        raise SystemExit(f"--seed {seed}: 'table' scores the stored seed-0 predictions only (stored_targets and "
                         f"_unit_frames read pred/<track>/<model>/seed0), so a seed-{seed} label would be attached "
                         f"to seed-0 scores. Use 'replicates --track {a.track}' for the per-seed inventory.")
    if a.candidates:
        F.assert_g4()                                     # §9.5 / amendment §8: candidates after G4
    LG.Process(f"fdev table {a.track}", threads=a.threads, codepin_sha256=sha)     # G10 ledger (closed at exit)
    D, form = load_design(a.track)
    if form != "labelled":
        raise SystemExit("the table needs the labelled design (after G4)")
    S, Y = D.samples, D.Y
    units = units_of(S)
    targets = track_targets(a.track, form)
    if a.candidates:
        missing = missing_references(a.track, units, targets)
        if missing:
            raise SystemExit(f"G5: candidates not scored; references without stored predictions: {missing}")
        if not FV.cost_probes_logged():
            raise SystemExit("amendment §3.3: the MEMLM / MEMLMc cost goes to the lead before any candidate number")
        if a.track == "F-Z" and not fz_kill_file().exists():              # review B11: C-FZ is fixed first (§9.4)
            raise SystemExit(f"G5: the F-Z kill rule of the UK design is not computed yet ({fz_kill_file()})")
    te = scored_rows(S)
    region = S.loc[te, "fold"].astype(str).to_numpy()
    fill = {}
    for g in units:
        tr = F.training_ids(S, a.track, None if a.track == "F-Z" else g, "dev")
        fill[g] = {t: float(np.nanmean(Y.loc[tr, t].to_numpy(float))) for t in targets}
    # per target (review B1, B2, B4); no D-4 form record; bio.infer refused where it modelled no taxon (B8)
    preds, bio_flags = load_references(a.track, units, targets, te, S, lambda m: a.candidates)
    rows, sc = score_models(preds, Y, te, region, fill, targets)
    for r in rows:                                        # review B8: bio.infer's own fills and refusals, tabled
        if r["model"] == "bioinfer" and r["target"] in bio_flags:
            r["bioinfer_n_mean_filled"] = int(bio_flags[r["target"]]["n_mean_filled"])
            r["bioinfer_units_no_taxon"] = ";".join(bio_flags[r["target"]]["units_no_taxon"])
    chosen = {}
    for f in ("wapls2", "knn_mat", "memlm"):              # per target among the variants that hold it (review B2)
        mem = FAMILIES[f]
        pick = {}
        for t in targets:
            have = sorted(v for v in mem if v in sc and t in sc[v])
            if have:
                pick[t] = max(have, key=lambda v: (float(sc[v][t]["selection_component"]), -have.index(v)))
        if pick:
            chosen[f] = pick
    if not a.candidates:                                  # the references table's products (a candidates run never
        (OUT / f"chosen_variants_{a.track}.json").write_text(json.dumps(chosen, indent=1))   # rewrites them)
    if a.track == "F-A" and not a.candidates:            # rulings §2.3: the F-MA stratum, diatom variants named
        fma = te[S.loc[te, "diatom_key"].notna().to_numpy()]
        if len(fma):
            sub = {m: P.reindex(fma) for m, P in preds.items() if not m.startswith(CANDIDATE_PREFIXES)}
            rows_fma, _ = score_models(sub, Y, fma, S.loc[fma, "fold"].astype(str).to_numpy(), fill, targets)
            pd.DataFrame([{"stratum": "F-MA", "named_diatom_trained": r["model"] in DIATOM_TRAINED, **r}
                          for r in rows_fma]).to_csv(OUT / "fdev_table_F-MA.csv", index=False)
    if a.candidates and a.track == "F-Z":                 # #8 and its matched controls (P2: no selection)
        if "ma_zs" in preds and all(m in preds for m in FV.MEMBERS_B2):
            extra = {"ens_zs": sum(preds[m] for m in ("ma_zs",) + FV.MEMBERS_B2) / 3.0}
            single = listed_singles(preds, sc, targets)
            _, ssc = score_models(single, Y, te, region, fill, targets)
            pool_preds = {**single, **{m: preds[m] for m in FV.MEMBERS_B2}}
            ctrl, chosen = FV.rule_controls(FV.MEMBERS_B2, pool_preds, {m: {t: ssc[m][t]["selection_component"]
                                                                            for t in targets if t in ssc[m]}
                                                                        for m in single},
                                            eligible=list(single))
            extra.update(fzr_noset=ctrl["noset"], fzr_swap=ctrl["swap"])
            r3, s3 = score_models(extra, Y, te, region, fill, targets)
            rows += r3
            sc.update(s3)
            (OUT / "fzr_swap_partners.json").write_text(json.dumps(chosen, indent=1))
    T = pd.DataFrame(rows)
    if T.empty:
        log("nothing to table yet")
        return 0
    T["role"] = [role_of(m) for m in T["model"]]        # addendum_20: only "published" rows compare
    T.insert(0, "track", a.track)
    T.to_csv(OUT / f"fdev_table_{a.track}{'_candidates' if a.candidates else ''}.csv", index=False)
    (OUT / f"not_compared_{a.track}.json").write_text(json.dumps(                     # M-1, N-3 (addendum_14);
        {"not_compared": NOT_COMPARED, "label": LABEL, "comparator_set": comparator_set_text(),   # addendum_20
         "d4_disclosure": D4_DISCLOSURE,                                                         # C7 (addendum_21)
         "claim_texts": list(CLAIM_TEXTS) + [comparator_set_text()] + bioinfer_claim_texts(bio_flags),
         "bioinfer": bio_flags}, indent=1))                                           # bio.infer's fills (B8)
    log("\n" + T.pivot(index="model", columns="target", values="selection_component").round(4).to_string())
    if a.log_registry:
        for r in rows:
            for metric in ("r2", "r2_anomaly"):
                if np.isfinite(r[metric]):
                    log_result(workstream="bioassess", experiment=f"{EXPERIMENT}/{a.track}/{r['model']}",
                               model=r["model"], metric=metric, value=float(r[metric]), split=SPLIT, n=int(r["n"]),
                               target=r["target"], is_baseline=not r["candidate"],
                               config={"track": a.track, "seed": seed}, data_manifests=DATA,
                               notes="Round 3, French development. PRE-REVIEW (P3-1).",   # seed: config.seed governs
                               extra={"n_missing_filled": r["n_missing_filled"], "rmse": r["rmse"],
                                      "spearman": r["spearman"],
                                      **({"bioinfer_n_mean_filled": r["bioinfer_n_mean_filled"],
                                          "bioinfer_units_no_taxon": r["bioinfer_units_no_taxon"]}
                                         if "bioinfer_n_mean_filled" in r else {}),
                                      **F.pre_review_extra(sha)})
    return 0


def variant_plan(T: pd.DataFrame, track: str, targets, phase: str, plan: dict | None = None) -> dict:
    """The runs the variant protocol adds after scoring (lead ruling of 2026-12-08), from the development table ``T``:

    * phase "combos": per variant base and target, if the best single change beats the base by more than
      COMBINE_GAIN on the selection score, the best two single changes together (the best compatible pair);
    * phase "tuned": per tuned GBM and target, the variant its yaml-LightGBM proxy chose (the best of the proxy's base,
      single changes and combinations, none with "+aux"); the tuned GBM is fitted on that variant and on its base.

    Returns the plan {"runs": {name: [targets]}, "phases": [...]}."""
    plan = plan or {"runs": {}, "phases": []}
    sc = {(r.model, r.target): float(r.selection_component) for r in T.itertuples()
          if np.isfinite(r.selection_component)}
    if phase == "combos":
        for b in variant_bases(track):
            singles = single_changes(b, track)
            for t in targets:
                if (b, t) not in sc:
                    continue
                ranked = sorted(((sc[(v, t)], v) for v in singles if (v, t) in sc), key=lambda x: (-x[0], x[1]))
                if not ranked or ranked[0][0] - sc[(b, t)] <= COMBINE_GAIN:
                    continue
                ch = [v[len(b):] for _, v in ranked]
                pair = next((c for i in range(len(ch)) for j in range(i + 1, len(ch))
                             if (c := combine(b, [ch[i], ch[j]])) is not None
                             and distinct_pair(c, b + ch[i], b + ch[j])), None)
                if pair:
                    plan["runs"][pair] = sorted(set(plan["runs"].get(pair, [])) | {t})
    elif phase == "tuned":
        for tb in tuned_bases(track):
            proxy = "gbm__" + tb.split("__", 1)[1]
            for t in targets:
                cand = [(sc[(m, t)], m) for (m, tt) in sc if tt == t and family_of(m) == proxy and "+aux" not in m]
                if not cand:
                    continue
                best = sorted(cand, key=lambda x: (-x[0], x[1]))[0][1]
                if best != proxy:
                    name = tb + best[len(proxy):]
                    plan["runs"][name] = sorted(set(plan["runs"].get(name, [])) | {t})
    else:
        raise ValueError(phase)
    plan["phases"] = sorted(set(plan["phases"]) | {phase})
    return plan


def stage_variant_plan(a) -> int:
    """`variant-plan --track T --phase combos|tuned`, after `table` has scored the runs so far (seed 0)."""
    raise SystemExit("dropped (lead rulings cd0b3e328877 / da4d6bb7c3a4, addendum_20): the item-6 variant protocol and "
                     "the region-offset model belonged to the non-published references")
    sha = guard(a)
    D, form = load_design(a.track)
    if form != "labelled":
        raise SystemExit("the variant plan needs the labelled design (after G4)")
    f = OUT / f"fdev_table_{a.track}.csv"
    if not f.exists():
        raise SystemExit("run 'table' first")
    plan_f = OUT / f"variant_plan_{a.track}.json"
    plan = json.loads(plan_f.read_text()) if plan_f.exists() else None
    if a.phase == "tuned" and (plan is None or "combos" not in plan["phases"]):
        raise SystemExit("phase 'combos' comes first")
    plan = variant_plan(pd.read_csv(f), a.track, track_targets(a.track, form), a.phase, plan)
    plan.update(F.pre_review_extra(sha))
    plan_f.write_text(json.dumps(plan, indent=1))
    log(f"variant plan {a.track} ({a.phase}): " + json.dumps(plan["runs"]))
    return 0


def oof_pool(model: str, trf, nrsa) -> pd.Index:
    """The out-of-fold refit pool of a region-offset member: the fold's training rows, plus the NRSA rows for an "@nrsa"
    member (F-Z), so that every member is refitted on the pool that made its stored predictions (`pool_and_test`: UK +
    NRSA for "@nrsa"). Review of addendum_18 (addendum_18a): the UK-only refit weakened such a member."""
    if FV.is_variant(model) and FV.variant_pool(model) == "nrsa":
        return pd.Index(trf).append(pd.Index(nrsa))
    return pd.Index(trf)


def stage_region_offset(a) -> int:
    """`region-offset --track T`: the region-offset baseline ensemble (protocol §8 item 9; comparator table §6 and its
    2026-11-10T23:51Z line), after `table` has named the strongest baseline ensemble per target. Per pool and target:
    out-of-fold residuals of that ensemble on the training rows (its members refitted on 4 of 5 folds grouped by
    pseudo-region, seed 0), their pseudo-region means, the ridge on the region descriptors (α = 10 and α by CV), and,
    for each scored row, the ensemble's stored prediction plus the offset of its own descriptor."""
    raise SystemExit("dropped (lead rulings cd0b3e328877 / da4d6bb7c3a4, addendum_20): the item-6 variant protocol and "
                     "the region-offset model belonged to the non-published references")
    from sentinel.models.bioassess import fledger as LG
    from sentinel.models.bioassess import fregion as RG

    sha = guard(a)
    led = LG.Process(f"fdev region-offset {a.track}", threads=a.threads, codepin_sha256=sha)
    D, form = load_design(a.track)
    if form != "labelled":
        raise SystemExit("region-offset needs the labelled design (after G4)")
    spec_f = OUT / f"strongest_ensemble_{a.track}.json"
    if not spec_f.exists():
        raise SystemExit("run 'table' first: it names the strongest baseline ensemble per target")
    spec = json.loads(spec_f.read_text())
    split = FS.split_units(paths_split())
    S, Y = D.samples, D.Y
    TB = FV.TaxonBlocks(D)
    targets = track_targets(a.track, form)
    units = units_of(S)
    pools = [None] if a.track == "F-Z" else (a.units.split(",") if a.units else units)
    deadline = time.monotonic() + 60.0 * a.max_minutes
    for pu in pools:
        scored = units if pu is None else [pu]
        cur = spec_sha256(a.track)
        if all(pred_file(a.track, n, u).exists() and json.loads(pred_file(a.track, n, u).with_suffix(".json")
               .read_text()).get("spec_sha256") == cur for n in REGION_OFFSET for u in scored):
            continue                                      # done for the current spec (review B3)
        if time.monotonic() > deadline:
            log("time limit reached; run again to resume")
            return 3
        t0, ru0 = time.time(), resource.getrusage(resource.RUSAGE_SELF)
        tr = F.training_ids(S, a.track, pu, "dev")
        F.assert_fit_ids(tr, S, a.track, pu, "dev")
        nrsa = pd.Index([])                               # the NRSA rows of an "@nrsa" member's pool (F-Z only)
        if a.track == "F-Z" and any(FV.is_variant(m) and FV.variant_pool(m) == "nrsa"
                                    for v in spec.values() for m in v["members"]):
            ext = F.training_ids(S, a.track, pu, "dev", extra=("nrsa",))
            F.assert_fit_ids(ext, S, a.track, pu, "dev", extra=("nrsa",))
            nrsa = ext.difference(tr)
        regions = RG.training_pseudo_regions(S, tr, seed=0)
        folds = RG.oof_folds(regions)
        RD = RG.RegionDescriptors().fit(TB, tr, regions)
        inv = tr[S.loc[tr, "has_inv"].to_numpy(bool)]
        outs = {(n, u): pd.DataFrame(index=F.test_ids(S, u, "dev")) for n in REGION_OFFSET for u in scored}
        info = {}
        for t in targets:
            mem = spec[t]["members"]
            lab = inv[np.isfinite(Y.loc[inv, t].to_numpy(float))]
            oof = pd.Series(np.nan, index=lab)
            for f in range(RG.N_OOF):
                trf = tr[(folds.reindex(tr) != f).to_numpy()]
                tef = lab[(folds.reindex(lab) == f).to_numpy()]
                if len(tef) == 0:
                    continue
                # review B3: every held-out pool row of the fold is predicted, so that a "+rd" member's region context
                # is its own pseudo-region's other rows (not a region unit; UK rows have none); scored on ``tef``
                ctx = tr[(folds.reindex(tr) == f).to_numpy()]
                P = [pd.Series(np.asarray(predict_unit(a, m, D, TB, oof_pool(m, trf, nrsa), ctx, [t], f"oof{f}",
                                                       te_regions=regions.reindex(ctx))[0][t], float), index=ctx)
                     .reindex(tef).to_numpy(float) for m in mem]
                oof.loc[tef] = np.mean(P, axis=0)
            resid = Y.loc[lab, t] - oof
            rmean = resid.groupby(regions.reindex(lab).to_numpy()).mean().dropna()
            par = {"label": t, "n_fit_rows": int(len(lab)), "blocks": {"region_descriptors": RG.N_DESC},
                   "rows": "labelled rows with an invertebrate list (out-of-fold residuals)"}
            info[t] = {"members": mem, "n_oof_rows": int(len(lab)),
                       "n_training_pseudo_regions": int(regions.nunique()), "parity": par}
            for u in scored:
                te = F.test_ids(S, u, "dev")
                ens = np.mean([pd.read_parquet(pred_file(a.track, m, ALL if a.track == "F-Z" else u)).reindex(te)[t]
                               .to_numpy(float) for m in mem], axis=0)
                desc = RD.row_descriptors(TB, te, [u] * len(te), seed=0, region_index=split["k_of"])
                for n, alpha in (("region_offset", RG.ALPHA_FIXED), ("region_offset_cv", "cv")):
                    off, inf = RG.offset_fit_predict(RD.region_desc_, rmean, desc, alpha=alpha)
                    outs[(n, u)][t] = ens + off
                    info[t][f"{n}_{u}"] = inf
        ru1 = resource.getrusage(resource.RUSAGE_SELF)
        cpu = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
        for (n, u), P in outs.items():
            f = pred_file(a.track, n, u)
            P.to_parquet(f)
            f.with_suffix(".json").write_text(json.dumps({
                "track": a.track, "model": n, "unit": u, "pool": pu, "seed": 0, "info": info, "cpu_seconds": cpu,
                "spec_sha256": spec_sha256(a.track),     # review B3: G5 checks it against the current spec
                "six_thread_job_hours": cpu / 6.0 / 3600.0, "seconds": time.time() - t0, **F.pre_review_extra(sha)},
                default=str))
        led.entry(f"{a.track}/region_offset/{pu or ALL}")
        log(f"{a.track}/region_offset/{pu or ALL}: {len(targets)} targets, {time.time() - t0:.0f}s")
    return 0


TIE = 0.002                                                   # protocol §9.5: scores within 0.002 are a tie
# Review C3 (addendum_21): the ruled disclosure (comparator table 2026-12-08T05:48Z (3)), written with every G6 and F-Z
# report, which also name the comparator per target.
BEST_RUN_DISCLOSURE = ("\"The best single comparator\" means the best of the comparators actually run: MEMLM and "
                       "MEMLMc are not run on descriptive targets (not compared, reason: cost).")


def evaluable(sel: dict, switch: str, base: str) -> bool:
    """Both selection scores of a switch rule exist and are finite (review C1, addendum_21)."""
    return all(n in sel and np.isfinite(sel[n]) for n in (switch, base))


def switch_withdraws(sel: dict, switch: str, base: str) -> bool:
    """A K rule (amendment §2): the claim is withdrawn when the switch scores >= the base - 0.002. Review C1
    (addendum_21): a rule that cannot be evaluated (a score missing or not finite) withdraws the claim too; it never
    lets the claim stand by default."""
    if not evaluable(sel, switch, base):
        return True
    return bool(sel[switch] >= sel[base] - TIE)


def g6_comparators(models) -> list[str]:
    """G6's "best single comparator" (ruling da4d6bb7c3a4, 4): the published comparators only."""
    return sorted(m for m in set(models) if m in PUBLISHED)


G6_GAP = 0.02
SINGLE_MA = ("ma_inv", "ma_full", "ma_full_rc", "ma_full_noattn")   # #1-#4' (G6: "best BioSet-MA single model")
TWO_ASSEMBLAGE = ("ma_full", "ma_full_rc")                    # C-single and the ens_f member: #2 or #3 (amendment §1.1)


def selection_scores(T: pd.DataFrame, targets) -> dict:
    """Protocol §9.5: mean over the track's final primary targets of (pooled R² + r2_anomaly) / 2."""
    S = T[T["target"].isin(targets)].pivot(index="model", columns="target", values="selection_component")
    return S[list(targets)].mean(axis=1).to_dict()


def mean_r2(T: pd.DataFrame, targets) -> dict:
    S = T[T["target"].isin(targets)].pivot(index="model", columns="target", values="r2")
    return S[list(targets)].mean(axis=1).to_dict()


def pick(scores: dict, names) -> str | None:
    """The highest score among ``names`` (in configuration order); within TIE of it, the lower-numbered one."""
    have = [n for n in names if n in scores and np.isfinite(scores[n])]
    if not have:
        return None
    top = max(scores[n] for n in have)
    return next(n for n in have if scores[n] >= top - TIE)


def decisions(tables: dict, targets: dict) -> dict:
    """The development decisions of F-A / F-T from the two candidate tables (protocol §9.3, §9.5, gates G6 and G7;
    amendment §1.1-§2, rulings part 2 / R12). ``tables``: track -> table rows; ``targets``: track -> final targets.

    * G7, per track: #3 >= #2 on mean development pooled R² (ruling da4d6bb7c3a4, 3: the region-offset ensemble is
      gone). #3 is eligible on a track only if G7 passes there, and as the ens_f member only if it passes on both
      tracks.
    * G6, on F-A: the best of #1-#4' per target is more than 0.02 below the best published comparator (ruling
      da4d6bb7c3a4, 4) on the selection component for >= 4 of 6 targets, scaled as ceil(4 n / 6) for n final
      targets. If it fires, C-single has no candidate on F-A or F-T.
    * C-single per track: #2 or #3 (if eligible), the higher selection score; a tie (0.002) goes to #2.
    * ens_f member: #2 or #3 (if eligible on both tracks), the higher mean of the F-A and F-T selection scores; ties as
      above. G6 does not remove membership.
    * Switch rules (descriptive): K-DIA #1 >= #2 - 0.002; K-ATT #4' >= #2 - 0.002; K-MT #9 >= #2 - 0.002 (F-A).
      Review C1 (addendum_21): a rule that cannot be evaluated withdraws its claim and is listed in
      ``switches_not_evaluable``; it never defaults to "claim stands"."""
    out = {"g7": {}, "c_single": {}, "switches": {}}
    sel = {k: selection_scores(T, targets[k]) for k, T in tables.items()}
    for k, T in tables.items():
        r2 = mean_r2(T, targets[k])
        rc, full = r2.get("ma_full_rc", np.nan), r2.get("ma_full", np.nan)     # ruling da4d6bb7c3a4, 3: "#3 >= #2"
        out["g7"][k] = {"pass": bool(np.isfinite(rc) and rc >= full), "ma_full_rc": rc, "ma_full": full}
    T = tables["F-A"]
    comp = T[T["model"].isin(g6_comparators(T["model"].unique())) & T["target"].isin(targets["F-A"])]
    best_c = comp.groupby("target")["selection_component"].max()
    ma = T[T["model"].isin(SINGLE_MA) & T["target"].isin(targets["F-A"])]
    best_m = ma.groupby("target")["selection_component"].max()
    below = [t for t in targets["F-A"] if best_m.get(t, -np.inf) < best_c.get(t, -np.inf) - G6_GAP]
    need = int(np.ceil(4 * len(targets["F-A"]) / 6))
    best_n = (comp.sort_values(["target", "selection_component", "model"], ascending=[True, False, True])
              .groupby("target")["model"].first())
    run = comp.groupby("target")["model"].apply(lambda s: sorted(set(s)))
    out["g6"] = {"fires": len(below) >= need, "targets_below": below, "threshold": need,
                 "best_comparator": best_c.to_dict(), "best_bioset_ma": best_m.to_dict(),
                 "best_comparator_model": best_n.to_dict(), "comparators_run": run.to_dict(),
                 "disclosure": BEST_RUN_DISCLOSURE}
    for k in tables:
        elig = ["ma_full"] + (["ma_full_rc"] if out["g7"][k]["pass"] else [])
        out["c_single"][k] = None if out["g6"]["fires"] else pick(sel[k], elig)
        out["switches"][k] = {"K-DIA": switch_withdraws(sel[k], "ma_inv", "ma_full"),
                              "K-ATT": switch_withdraws(sel[k], "ma_full_noattn", "ma_full")}
    out["switches"]["F-A"]["K-MT"] = switch_withdraws(sel["F-A"], "ma_full_st", "ma_full")
    out["switches_not_evaluable"] = sorted(f"{k}:{r}" for k in tables for r, (sw, base) in
                                           (("K-DIA", ("ma_inv", "ma_full")), ("K-ATT", ("ma_full_noattn", "ma_full")),
                                            ("K-MT", ("ma_full_st", "ma_full")))
                                           if (k == "F-A" or r != "K-MT") and not evaluable(sel[k], sw, base))
    both = {n: float(np.mean([sel[k].get(n, np.nan) for k in tables])) for n in TWO_ASSEMBLAGE}
    elig = ["ma_full"] + (["ma_full_rc"] if all(out["g7"][k]["pass"] for k in tables) else [])
    out["ens_f_member"] = pick(both, elig)
    out["selection_scores"] = sel
    return out


POWER_FILE = paths.REPO_ROOT / "docs" / "preregistration" / "power_f_v1.json"     # stamped with the G4 row


def family_record(g6_fires: bool, power_file: Path | None = None) -> dict:
    """Review C5 (addendum_21): the Holm family size m, read from the power file the G4 row stamps, and what G6 does to
    it. m is fixed at G4 and never changed (amendment §1.2, rulings §2.2). If G6 fires, the C-single cells have no
    candidate; they stay in the family with p = 1 (`bioassess_f_final.family_pvalues`), which can only make Holm
    more conservative, so the reading of amendment §1.1 ("leave the family") never shrinks m."""
    doc = json.loads(Path(power_file or POWER_FILE).read_text())
    m = int(doc["family_size_m"])
    if m != 2 * int(doc["n_confirmatory_cells"]):
        raise SystemExit(f"power file: family_size_m {m} is not 2 x n_confirmatory_cells")
    return {"m": m, "n_confirmatory_cells": int(doc["n_confirmatory_cells"]), "rule": doc.get("family_rule", ""),
            "g6_fires": bool(g6_fires),
            "g6_effect": ("C-single cells stay in the family with p = 1; m unchanged" if g6_fires else "none")}


def replicate_inventory(track: str, units, targets, seeds=(0,) + REPLICATE_SEEDS) -> dict:
    """Addendum_22: which replicate predictions are stored, per model and seed, for the look's per-seed deltas.
    A model is complete at a seed when every unit's file holds every target (the `stored` rule, review B4)."""
    out = {}
    for m in tuple(REPLICATE_MA.get(track, ())) + tuple(REPLICATE_REFS.get(track, ())):
        out[m] = {str(s): (stored(track, m, units, targets, s) is not None) for s in seeds}
    return out


def stage_replicates(a) -> int:
    """`replicates --track T` (addendum_22): the look's per-seed input manifest. It reads only stored predictions and
    writes `replicates_<track>.json`: which seeds are complete per model, the ensemble-at-seed-s rule (protocol §7)
    and the seeds the protocol fixes. It fits nothing and scores nothing."""
    sha = guard(a)
    F.assert_g4()
    D, form = load_design(a.track)
    units = units_of(D.samples)
    targets = track_targets(a.track, form)
    inv = replicate_inventory(a.track, units, targets)
    members = list(REPLICATE_REFS.get(a.track, ()))
    head = {"F-A": "ma_full", "F-T": "ma_full", "F-Z": "ma_zs"}[a.track]
    ens = "ens_zs" if a.track == "F-Z" else "ens_f"
    doc = {"track": a.track, "seeds": list((0,) + REPLICATE_SEEDS), "targets": list(targets), "units": list(units),
           "complete": inv, "candidate_ma": head, "members": members,
           "ensemble_rule": "an ensemble's seed s is the mean of its members at seed s (protocol §7): "
                            f"{ens} = mean({head}, {', '.join(members)})",
           "seed_rule": "development is seed 0; the confirmatory candidate of each track and its members run seeds "
                        "0, 1 and 2 before the freeze candidate is written (protocol §9.3); ablations run seed 0",
           "missing": sorted(f"{m}:seed{s}" for m, v in inv.items() for s, ok in v.items() if not ok),
           "d4_disclosure": D4_DISCLOSURE, **F.pre_review_extra(sha)}
    (OUT / f"replicates_{a.track}.json").write_text(json.dumps(doc, indent=1, default=str))
    log(f"replicates {a.track}: missing {doc['missing']}")
    return 0


def stage_look_comparators(a) -> int:
    """`look-comparators --track T` (addendum_21): from the track's references table (`table`, no candidate), the
    look-stage comparators per target (`bioassess_f_final.look_comparators`): each published comparator's variant,
    the per-target comparator per co-primary metric (it enters the Holm family; protocol §8), and the listed
    comparators. Nothing is chosen at test. Reads no candidate."""
    import importlib.util

    sha = guard(a)
    F.assert_g4()
    f = OUT / f"fdev_table_{a.track}.csv"
    if not f.exists():
        raise SystemExit(f"run 'table --track {a.track}' first")
    T = pd.read_csv(f)
    if T["model"].astype(str).str.startswith(CANDIDATE_PREFIXES).any():
        raise SystemExit("the references table holds a candidate row; refusing")
    spec = importlib.util.spec_from_file_location("bioassess_f_final", Path(__file__).with_name("bioassess_f_final.py"))
    FN = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = FN          # addendum_21a: dataclasses resolve their annotations through sys.modules
    spec.loader.exec_module(FN)
    _, form = load_design(a.track)
    targets = track_targets(a.track, form)
    out = FN.look_comparators(T, targets)
    out.update(track=a.track, confirmatory_targets=list(confirmatory_targets(a.track)), d4_disclosure=D4_DISCLOSURE,
               **F.pre_review_extra(sha))
    (OUT / f"look_comparators_{a.track}.json").write_text(json.dumps(out, indent=1, default=float))
    log(f"look comparators {a.track}:", json.dumps(out["per_target"], default=float))
    return 0


def stage_decide(a) -> int:
    """`decide`: the F-A / F-T development decisions and the scores of #6 `ens_f` and its matched controls, after both
    candidate tables exist (`table --candidates` on F-A and on F-T; G4, G5 and the cost rows were checked there)."""
    from sentinel.models.bioassess import fledger as LG

    sha = guard(a)
    F.assert_g4()
    LG.Process("fdev decide", threads=a.threads, codepin_sha256=sha)
    D, form = load_design("F-A")
    if form != "labelled":
        raise SystemExit("decide needs the labelled design (after G4)")
    tabs, targets = {}, {}
    for k in ("F-A", "F-T"):
        f = OUT / f"fdev_table_{k}_candidates.csv"
        if not f.exists():
            raise SystemExit(f"run 'table --candidates --track {k}' first")
        tabs[k] = pd.read_csv(f)
        targets[k] = track_targets(k, form)
    dec = decisions(tabs, targets)
    S, Y = D.samples, D.Y
    units, te = units_of(S), scored_rows(S)
    region = S.loc[te, "fold"].astype(str).to_numpy()
    rows = []
    for k in ("F-A", "F-T"):
        fill = {g: {t: float(np.nanmean(Y.loc[F.training_ids(S, k, g, "dev"), t].to_numpy(float)))
                    for t in targets[k]} for g in units}
        preds, _ = load_references(k, units, targets[k], te, S, lambda m: m == dec["ens_f_member"])   # B1, B2, B8
        sc_rows, sc = score_models(preds, Y, te, region, fill, targets[k])
        single = listed_singles(preds, sc, targets[k])
        _, ssc = score_models(single, Y, te, region, fill, targets[k])
        dev = {m: {t: ssc[m][t]["selection_component"] for t in targets[k] if t in ssc[m]} for m in single}
        ctrl, chosen = FV.rule_controls(FV.MEMBERS_F, {**single, **{m: preds[m] for m in FV.MEMBERS_F}}, dev,
                                        eligible=list(single))
        extra = {"fxr_noset": ctrl["noset"], "fxr_swap": ctrl["swap"]}
        if dec["ens_f_member"] in preds:
            extra["ens_f"] = sum(preds[m] for m in (dec["ens_f_member"],) + FV.MEMBERS_F) / 3.0
        r, _ = score_models(extra, Y, te, region, fill, targets[k])
        rows += [{"track": k, **x} for x in r]
        dec.setdefault("fxr_swap_partners", {})[k] = chosen
    pd.DataFrame(rows).to_csv(OUT / "fdev_decide_ensembles.csv", index=False)
    dec["family"] = family_record(dec["g6"]["fires"])                      # review C5 (addendum_21)
    (OUT / "dev_decisions.json").write_text(json.dumps({**dec, **F.pre_review_extra(sha)}, indent=1, default=float))
    log("decisions:", json.dumps({k: dec[k] for k in ("c_single", "ens_f_member", "g6", "g7", "switches")},
                                 default=float))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["design", "refs", "ma", "table", "region-offset", "decide", "variant-plan",
                                      "look-comparators", "replicates"])
    ap.add_argument("--phase", choices=["combos", "tuned"], default="combos")
    ap.add_argument("--form", choices=["inputs", "labelled"], default="inputs")
    ap.add_argument("--track", choices=["F-A", "F-T", "F-Z"], default="F-Z")
    ap.add_argument("--models", default="")
    ap.add_argument("--recipe", default="")
    ap.add_argument("--units", default="")
    ap.add_argument("--targets", default="")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0, help="0 = development (stamped); 1 or 2 = replicate (addendum_22)")
    ap.add_argument("--max-minutes", type=float, default=60.0)
    ap.add_argument("--chunk-epochs", type=int, default=100)
    ap.add_argument("--time-only", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--log-registry", action="store_true")
    ap.add_argument("--candidates", action="store_true")
    ap.add_argument("--codepin-sha", default="")
    a = ap.parse_args()
    return {"design": stage_design, "refs": stage_refs, "ma": stage_ma, "table": stage_table,
            "region-offset": stage_region_offset, "decide": stage_decide,
            "variant-plan": stage_variant_plan, "look-comparators": stage_look_comparators,
            "replicates": stage_replicates}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())
