#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""MEMLM and MEMLMc from the authors' code on the M5-F French development design.

Authority: comparator table lines 2026-12-08T04:50Z item 2 (the authors' code is the comparator of record) and
05:04Z item 1 (scope: the cells confirmatory at G4 only; the lead is told before any run if the cost exceeds the
remaining budget); the D-4 two-form rule of 2026-11-12T06:25Z as corrected at 04:50Z item 3; amendment §3.3.

**Code.** The two standalone runners built from the archive by the cost probes (`memlm_authors/run_memlm_authors.py`,
`memlmc_authors/run_memlmc_authors.py`; Zenodo 13138593 v1.0.0) are untrusted third-party code. Each runs with
`python -I -B`, one unit per process, CPU only, 4 threads (lead CPU rule). They are never imported. Settings are the
published ones the probes recorded (three_models with 1,000 trees each and the linear stacker on 5-fold out-of-fold
predictions; MEMLMc adds GloVe, 256 dimensions, 10,000 epochs, on the training rows only).

**Rows.** Every labelled training row with an invertebrate list (A4; invertebrate methods). The pools are `ftrack`'s;
every fit id passes `ftrack.assert_fit_ids`. Predictions are for the unit's scored rows (F-Z: every French development
row; unit `all`).

**Input forms (D-4).** `proportion` (the archive's SWAP form) and `hellinger` (its NIMBIOS / SMPDS form), each with the
two count descriptors appended. Both forms run on the measurement track (the first confirmatory track, seed 0). The
stronger form by MEMLM's own selection score there is the comparator of record (`choose-form`). It is the only form
run elsewhere, and it is stored under the required names `memlm_authors` / `memlmc_authors`. The choice never looks at
a candidate.

**Stages.**

    run --track T --method memlm --form proportion|hellinger [--variant inv|dia|2a] --targets a,b [--units u,v]
    choose-form --method M --track T --targets a,b      the D-4 choice on the measurement track (after G4); it is
                                                        registered (review B9): both forms' scores and CPU hours

No candidate is read. Scores come from the French runner's `table` stage.

**Diatom variants (review item B7; lead ruling B7, row `3e6181336374`, and its clarification B7a, row `0ac9b177fc94`;
rulings §2.3 "Diatom-trained transfer functions"; addendum_18).** MEMLM is implemented, so it takes the two further
variants of §2.3:
- `--variant dia` (i): the diatom features of every labelled training row of the pool that has a diatom sample,
  diatom-only rows included;
- `--variant 2a` (ii): both assemblages together, on the training rows that have both.
Each block takes the D-4 form chosen for the invertebrate block (B7a), so a variant runs only in the chosen form, after
`choose-form`. A variant predicts the scored rows that have its assemblage(s); every other scored row takes the
prediction of MEMLM's invertebrate variant (stored as `memlm_authors`), which must therefore be stored first. Names:
`memlm_authors_dia`, `memlm_authors_2a` (no per-form name: the form is fixed by B7a). The invertebrate variant is
unchanged: it fits on the rows with an invertebrate list and predicts every scored row, as before. The French runner
chooses MEMLM's variant per target by the selection score.

**MEMLMc is not compared** (final lead ruling on MEMLM / MEMLMc cost, 2026-12-08, row `16cb265461d0`, M-1: measured
5.75 six-thread job-hours per fit, projected 900-2,450 job-hours per track). `run` and `choose-form` refuse it; its
runner stays for the record of the cost probe. MEMLM runs on every confirmatory cell with the D-4 forms (M-2), and
the ledger stops it at 1,100 job-hours.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.core import paths
from sentinel.core.runlog import TrainingRun
from sentinel.models.bioassess import fdesign as FS
from sentinel.models.bioassess import fdev as FV
from sentinel.models.bioassess import ftrack as F

ROUND3 = paths.RUNS_ROOT / "bioassess" / "round3"
OUT = FS.FDEV_DIR / "memlm"
RUNNERS = {"memlm": ROUND3 / "memlm_authors" / "run_memlm_authors.py",
           "memlmc": ROUND3 / "memlmc_authors" / "run_memlmc_authors.py"}
UNITS = {"memlm": ("final", "k0", "k1", "k2", "k3", "k4"),
         "memlmc": ("glove", "final", "k0", "k1", "k2", "k3", "k4")}
FORMS = ("proportion", "hellinger")
GLOVE = {"dim": 256, "epochs": 10000}
PY = "/home/bcheng/miniconda3/envs/sentinel2/bin/python"
THREADS, SEED, K = 4, 0, 5
T_START = time.monotonic()                               # the pass deadline counts from process start (review A6)
DEFAULT_UNIT_S = 2400.0                                  # a unit's time before any unit of the cell is measured
EXPERIMENT = "bioassess_f/fdev_r3/memlm"
PLAN = "comparator table 2026-12-08T04:50Z (2), 05:04Z (1); D-4 (2026-11-12T06:25Z, corrected 04:50Z (3))"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _runner_module():
    spec = importlib.util.spec_from_file_location("bioassess_f_fdev_for_memlm",
                                                  Path(__file__).with_name("bioassess_f_fdev.py"))
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    return R


VARIANTS = ("inv", "dia", "2a")
MODS = {"inv": ("invertebrate",), "dia": ("diatom",), "2a": ("invertebrate", "diatom")}


def required_name(method: str, variant: str = "inv") -> str:
    return f"{method}_authors" + ("" if variant == "inv" else f"_{variant}")


def form_name(method: str, form: str, variant: str = "inv") -> str:
    return f"{required_name(method, variant)}__{form}"


def content_digest(npz: Path) -> str:
    """sha256 of an .npz file's arrays (names, dtypes, shapes, bytes), as in the probes (re-check R7)."""
    h = hashlib.sha256()
    with np.load(npz, allow_pickle=False) as z:
        for k in sorted(z.files):
            v = np.ascontiguousarray(z[k])
            h.update(f"{k}|{v.dtype.str}|{v.shape}".encode())
            h.update(v.tobytes())
    return h.hexdigest()


def cell_dir(track: str, unit: str, target: str, method: str, form: str, variant: str = "inv") -> Path:
    root = OUT / method if variant == "inv" else OUT / method / variant
    return root / form / track / unit.replace("/", "_").replace(" ", "_").replace("+", "p") / target


def taxon_block(TB, ids, taxa, form: str, modality: str = "invertebrate") -> np.ndarray:
    """The archive's input forms, on the share of the sample's total count (every taxon of the sample, as the §1
    Hellinger rule): proportions (relative abundance, SWAP) or Hellinger (their square root, NIMBIOS / SMPDS). The
    diatom block takes the same form (B7a)."""
    H, _ = TB.hellinger(modality, ids, taxa, 0.0)
    return H ** 2 if form == "proportion" else H


def variant_rows(S, ids, variant: str):
    """The rows a variant fits on or predicts: an invertebrate list (inv), a diatom sample (dia, diatom-only rows
    included), or both (2a)."""
    ids = pd.Index(ids)
    has_inv = S.loc[ids, "has_inv"].to_numpy(bool)
    has_dia = S.loc[ids, "diatom_key"].notna().to_numpy()
    return ids[{"inv": has_inv, "dia": has_dia, "2a": has_inv & has_dia}[variant]]


def prepare(R, D, TB, track: str, g: str, target: str, method: str, form: str, variant: str = "inv") -> Path:
    S = D.samples
    tr, te_all = R.pool_and_test(S, track, g)             # passes ftrack.assert_fit_ids
    rows = variant_rows(S, tr, variant)
    y_all = D.Y.loc[rows, target].to_numpy(float)
    lab, y = rows[np.isfinite(y_all)], y_all[np.isfinite(y_all)]
    F.assert_fit_ids(lab, S, track, None if track == "F-Z" else g, "dev")
    te = te_all if variant == "inv" else variant_rows(S, te_all, variant)    # the rows the variant predicts
    d = cell_dir(track, g, target, method, form, variant)
    d.mkdir(parents=True, exist_ok=True)
    n_taxa = {}
    if method == "memlm":
        Xtr, Xte = [], []
        for m in MODS[variant]:                           # taxa in >= 10 training rows (§1), per modality
            fz = FV.FFeaturizer(modalities=(m,), descriptors=False, taxon_form="raw").fit(TB, lab)
            taxa = list(fz.taxa_[m])
            n_taxa[m] = len(taxa)
            Xtr += [taxon_block(TB, lab, taxa, form, m), TB.descriptors(m, lab, 0.0)]
            Xte += [taxon_block(TB, te, taxa, form, m), TB.descriptors(m, te, 0.0)]
        np.savez(d / "in.npz", Xtr=np.hstack(Xtr), ytr=y, Xte=np.hstack(Xte))
    else:
        fz = FV.FFeaturizer(descriptors=False, taxon_form="raw").fit(TB, lab)
        taxa = list(fz.taxa_["invertebrate"])
        n_taxa["invertebrate"] = len(taxa)
        Atr, Ate = taxon_block(TB, lab, taxa, form), taxon_block(TB, te, taxa, form)
        Dtr, Dte = TB.descriptors("invertebrate", lab, 0.0), TB.descriptors("invertebrate", te, 0.0)
        np.savez(d / "in.npz", Atr=Atr, Ate=Ate, Dtr=Dtr, Dte=Dte, ytr=y, taxa=np.array(taxa, dtype=str))
    meta = {"track": track, "unit": g, "target": target, "method": method, "form": form, "variant": variant,
            "n_train_labelled": int(len(lab)), "n_test": int(len(te)), "n_taxa": n_taxa, "row_cap": "none (A4)",
            "in_content_sha256": content_digest(d / "in.npz"), "test_ids": [str(i) for i in te],
            "all_test_ids": [str(i) for i in te_all]}
    (d / "meta.json").write_text(json.dumps(meta))
    return d


def run_unit(d: Path, method: str, unit: str, codepin_sha: str) -> dict:
    """One unit of the authors' runner in its own process. Skips itself when its output exists for the same inputs;
    refuses outputs made from other inputs (R7). Outputs appear atomically (review A6; addendum_17): the runner writes
    a partial file, the cost record is written and renamed first, the output is renamed last, so an output never
    exists without its cost record. A leftover output without one (a unit killed under an earlier version) is
    removed and the unit is redone."""
    f = d / f"authors__{unit}.npz"
    cost_f = f.with_suffix(".cost.json")
    part = d / f"authors__{unit}.partial.npz"
    dig = content_digest(d / "in.npz")
    if f.exists() and not cost_f.exists():
        log(f"{d.name}/{unit}: output without its cost record (a killed unit); redone")
        f.unlink()
    if f.exists():
        rec = json.loads(cost_f.read_text())
        if rec.get("in_content_sha256") == dig:
            return rec
        raise SystemExit(f"{f} exists for other inputs (R7); remove the cell's unit files")
    part.unlink(missing_ok=True)
    args = ["--in", str(d / "in.npz"), "--out", str(part), "--seed", str(SEED), "--unit", unit, "--threads",
            str(THREADS)]
    if method == "memlmc":
        if unit == "glove":
            args += ["--dim", str(GLOVE["dim"]), "--epochs", str(GLOVE["epochs"])]
        else:
            g = json.loads((d / "authors__glove.cost.json").read_text())
            if g.get("in_content_sha256") != dig:
                raise SystemExit("the glove features were not built from the current inputs (R7)")
            args += ["--features", str(d / "authors__glove.npz")]
    runner = RUNNERS[method]
    t0, ru0 = time.time(), resource.getrusage(resource.RUSAGE_CHILDREN)
    r = subprocess.run([PY, "-I", "-B", str(runner), *args], cwd=runner.parent, capture_output=True, text=True,
                       env={"OMP_NUM_THREADS": str(THREADS), "MKL_NUM_THREADS": str(THREADS),
                            "OPENBLAS_NUM_THREADS": str(THREADS), "NUMEXPR_NUM_THREADS": str(THREADS),
                            "CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin"})
    if r.returncode != 0:
        raise RuntimeError(f"authors' runner failed on {d.name}/{unit}: {r.stderr[-1500:]}")
    ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
    rec = {"unit": unit, "wall_seconds": time.time() - t0, "cpu_seconds": cpu, "threads": THREADS,
           "six_thread_job_hours": cpu / 6.0 / 3600.0, "in_content_sha256": dig,
           "runner_sha256": hashlib.sha256(runner.read_bytes()).hexdigest(), **F.pre_review_extra(codepin_sha)}
    if not part.exists():
        raise RuntimeError(f"authors' runner wrote no output for {d.name}/{unit}")
    tmp = cost_f.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec))
    os.replace(tmp, cost_f)
    os.replace(part, f)
    return rec


def longest_unit_seconds(d: Path, method: str) -> float:
    """The longest measured unit of the cell (its cost records), else DEFAULT_UNIT_S: a unit starts only if it can end
    before the pass deadline (review A6)."""
    w = [json.loads(c.read_text()).get("wall_seconds", 0.0) for c in
         (d / f"authors__{u}.cost.json" for u in UNITS[method]) if c.exists()]
    return max(w) if w else DEFAULT_UNIT_S


def combine(d: Path, method: str) -> np.ndarray:
    """The archive's linear stacker on the 5-fold out-of-fold predictions, applied to the final unit."""
    from sklearn.linear_model import LinearRegression

    units = {u: dict(np.load(d / f"authors__{u}.npz")) for u in UNITS[method] if u != "glove"}
    meta = LinearRegression().fit(np.vstack([units[f"k{k}"]["p3"].T for k in range(K)]),
                                  np.vstack([units[f"k{k}"]["y_te"].reshape(-1, 1) for k in range(K)]))
    return np.asarray(meta.predict(units["final"]["p3"].T)).reshape(-1)


def store(R, track: str, g: str, target: str, names, pred: np.ndarray, te) -> None:
    """Add one target's column to the unit's prediction files, under an exclusive lock and by atomic replacement:
    two MEMLM lanes may write different targets of the same file (review B4; addendum_17)."""
    import fcntl

    for nm in names:
        f = R.pred_file(track, nm, g)
        with open(f.with_suffix(".lock"), "a+") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            P = pd.read_parquet(f) if f.exists() else pd.DataFrame(index=pd.Index(te))
            P = P.reindex(pd.Index(te))
            P[target] = pred
            tmp = f.with_suffix(".tmp.parquet")
            P.to_parquet(tmp)
            os.replace(tmp, f)


def refuse_not_compared(method: str) -> None:
    """M-1 (row 16cb265461d0): MEMLMc is "not compared, reason: cost" on every cell."""
    if method == "memlmc":
        raise SystemExit("MEMLMc is not compared, reason: cost (final lead ruling M-1, row 16cb265461d0)")


def cmd_run(a) -> int:
    from sentinel.models.bioassess import fledger as LG

    refuse_not_compared(a.method)
    R = _runner_module()
    sha = R.guard(a)
    v = getattr(a, "variant", "inv")
    led = LG.Process(f"fdev memlm {a.track} {a.method} {a.form} {v}", threads=THREADS, codepin_sha256=sha)
    chosen = OUT / f"chosen_form_{a.method}.json"
    chosen_form = json.loads(chosen.read_text())["form"] if chosen.exists() else None
    if v != "inv" and chosen_form != a.form:              # B7a: the diatom blocks take the chosen D-4 form
        raise SystemExit(f"MEMLM's {v} variant runs only in the D-4 form chosen on the measurement track "
                         f"(chosen: {chosen_form}); run 'choose-form' first")
    D, form_d = R.load_design(a.track)
    if a.track != "F-Z" and form_d != "labelled":
        raise SystemExit("F-A / F-T need the labelled design (after G4)")
    TB = FV.TaxonBlocks(D)
    units = [R.ALL] if a.track == "F-Z" else (a.units.split(",") if a.units else R.units_of(D.samples))
    targets = a.targets.split(",")
    if v != "inv":
        names = [required_name(a.method, v)]              # the form is fixed by B7a: no per-form record
    else:
        names = [form_name(a.method, a.form)]
        if chosen_form == a.form:
            names.append(required_name(a.method))         # the comparator of record after the D-4 choice
    deadline = T_START + 60.0 * a.max_minutes
    cfg = {"track": a.track, "method": a.method, "form": a.form, "variant": v, "targets": targets, "threads": THREADS,
           "seed": SEED, **F.pre_review_extra(sha)}
    with TrainingRun("bioassess", f"{EXPERIMENT}/{a.method}", config=cfg, data=["naiades_f (unlocked)",
                     "uk_ea_ecology"], plan_ref=PLAN, iteration="dev", artifacts_dir=str(OUT)) as run:
        for g in units:
            for t in targets:
                done = all(R.pred_file(a.track, nm, g).exists() and t in pd.read_parquet(R.pred_file(a.track, nm, g))
                           .columns for nm in names)
                if done:
                    continue
                d = cell_dir(a.track, g, t, a.method, a.form, v)
                if v != "inv":                            # the fallback rows need the invertebrate variant first
                    base_f = R.pred_file(a.track, required_name(a.method), g)
                    if not (base_f.exists() and t in pd.read_parquet(base_f).columns):
                        raise SystemExit(f"MEMLM {v} on {a.track}/{g}/{t}: the invertebrate variant "
                                         f"({required_name(a.method)}) is not stored yet; it is the fallback (§2.3)")
                if not (d / "meta.json").exists():
                    prepare(R, D, TB, a.track, g, t, a.method, a.form, v)
                for u in UNITS[a.method]:
                    if time.monotonic() + longest_unit_seconds(d, a.method) > deadline:
                        log("time limit reached (the next unit would not end in time); run again to resume")
                        run.note("time limit reached; resumable")
                        return 3
                    rec = run_unit(d, a.method, u, sha)
                    led.entry(f"{a.method}/{v}/{a.form}/{a.track}/{g}/{t}/{u}")
                    log(f"{a.method}/{v}/{a.form}/{a.track}/{g}/{t}/{u}: {rec['six_thread_job_hours']:.3f} job-h")
                meta = json.loads((d / "meta.json").read_text())
                pred, te_ids = combine(d, a.method), meta["test_ids"]
                if v != "inv":                            # §2.3: every other scored row takes the invertebrate variant
                    base = pd.read_parquet(R.pred_file(a.track, required_name(a.method), g))[t]
                    full = base.reindex(pd.Index(meta["all_test_ids"])).copy()
                    full.loc[pd.Index(te_ids)] = pred
                    pred, te_ids = full.to_numpy(float), meta["all_test_ids"]
                store(R, a.track, g, t, names, pred, te_ids)
                cost = sum(json.loads((d / f"authors__{u}.cost.json").read_text())["cpu_seconds"]
                           for u in UNITS[a.method])
                (d / "cell.json").write_text(json.dumps({**meta, "test_ids": len(meta["test_ids"]),
                                                         "all_test_ids": len(meta.get("all_test_ids", [])),
                                                         "cpu_seconds": cost, "six_thread_job_hours": cost / 21600.0,
                                                         "names": names}))
        run.note("predictions stored; scores come from the runner's 'table' stage")
    return 0


def d4_choice(score: dict) -> str:
    """D-4: the form with the higher mean selection score; a tie keeps the SWAP form (`proportion`)."""
    return max(FORMS, key=lambda f: (score[f], f == "proportion"))


def cmd_choose_form(a) -> int:
    """D-4: on the measurement track (seed 0), the form with the higher mean selection score of the method's own
    predictions over the given targets is the comparator of record. The candidate is never read."""
    from sentinel.core.registry import log_result
    from sentinel.models.bioassess import fledger as LG

    refuse_not_compared(a.method)
    R = _runner_module()
    sha = R.guard(a)
    F.assert_g4()
    LG.Process(f"fdev memlm choose-form {a.track}", threads=THREADS, codepin_sha256=sha)     # review B9
    D, form_d = R.load_design(a.track)
    if form_d != "labelled":
        raise SystemExit("choose-form needs the labelled design (after G4)")
    S, Y = D.samples, D.Y
    units, te = R.units_of(S), R.scored_rows(S)
    region = S.loc[te, "fold"].astype(str).to_numpy()
    targets = a.targets.split(",")
    fill = {g: {t: float(np.nanmean(Y.loc[F.training_ids(S, a.track, None if a.track == "F-Z" else g, "dev"), t]
                                     .to_numpy(float))) for t in targets} for g in units}
    preds = {}
    for form in FORMS:
        P = R.stored(a.track, form_name(a.method, form), units, targets)
        if P is None:
            raise SystemExit(f"both forms must be stored on {a.track} first ({form} is missing)")
        preds[form] = P.reindex(te)[targets]
    _, sc = R.score_models(preds, Y, te, region, fill, targets)
    score = {f: float(np.mean([sc[f][t]["selection_component"] for t in targets])) for f in FORMS}
    best = d4_choice(score)                               # a tie keeps the SWAP form
    cpu_h = {}                                            # D-4: both CPU-hour measurements are registered (B9)
    for form in FORMS:
        cells = [json.loads(c.read_text()) for c in (OUT / a.method / form / a.track).glob("*/*/cell.json")]
        cpu_h[form] = float(sum(c.get("six_thread_job_hours", 0.0) for c in cells if c.get("target") in targets))
    rec = {"method": a.method, "track": a.track, "targets": targets, "selection_score": score, "form": best,
           "six_thread_job_hours": cpu_h,
           "rule": "D-4 (2026-11-12T06:25Z; corrected 2026-12-08T04:50Z (3)): the stronger form by the method's own "
                   "score on the measurement track; the candidate is never read", **F.pre_review_extra(sha)}
    for form in FORMS:                                    # review B9: the D-4 results, registered
        log_result(workstream="bioassess", experiment=f"{EXPERIMENT}/{a.method}/d4", model=form_name(a.method, form),
                   metric="mean_selection_score", value=score[form], split=R.SPLIT, n=len(targets),
                   notes="D-4 input-form measurement on the measurement track (both results and CPU hours are "
                         "registered before any paired comparison; the candidate is never read). PRE-REVIEW.",
                   extra={"track": a.track, "targets": targets, "six_thread_job_hours": cpu_h[form],
                          "chosen": form == best, **F.pre_review_extra(sha)})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"chosen_form_{a.method}.json").write_text(json.dumps(rec, indent=1))
    for g in units:                                       # the chosen form becomes the comparator of record
        src = R.pred_file(a.track, form_name(a.method, best), g if a.track != "F-Z" else R.ALL)
        if src.exists():
            pd.read_parquet(src).to_parquet(R.pred_file(a.track, required_name(a.method),
                                                        g if a.track != "F-Z" else R.ALL))
    log("D-4:", json.dumps(rec))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "choose-form"])
    ap.add_argument("--track", choices=["F-A", "F-T", "F-Z"], default="F-A")
    ap.add_argument("--method", choices=sorted(RUNNERS), default="memlm")
    ap.add_argument("--form", choices=FORMS, default="proportion")
    ap.add_argument("--variant", choices=VARIANTS, default="inv")
    ap.add_argument("--targets", default="")
    ap.add_argument("--units", default="")
    ap.add_argument("--max-minutes", type=float, default=90.0)
    ap.add_argument("--codepin-sha", default="")
    a = ap.parse_args()
    a.threads = THREADS
    return {"run": cmd_run, "choose-form": cmd_choose_form}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
