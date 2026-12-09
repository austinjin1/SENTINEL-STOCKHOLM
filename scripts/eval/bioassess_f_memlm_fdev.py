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

    run --track T --method memlm|memlmc --form proportion|hellinger --targets a,b [--units u,v]   resumable
    choose-form --method M --track T --targets a,b      the D-4 choice on the measurement track (after G4)

No candidate is read. Scores come from the French runner's `table` stage.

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


def required_name(method: str) -> str:
    return f"{method}_authors"


def form_name(method: str, form: str) -> str:
    return f"{method}_authors__{form}"


def content_digest(npz: Path) -> str:
    """sha256 of an .npz file's arrays (names, dtypes, shapes, bytes), as in the probes (re-check R7)."""
    h = hashlib.sha256()
    with np.load(npz, allow_pickle=False) as z:
        for k in sorted(z.files):
            v = np.ascontiguousarray(z[k])
            h.update(f"{k}|{v.dtype.str}|{v.shape}".encode())
            h.update(v.tobytes())
    return h.hexdigest()


def cell_dir(track: str, unit: str, target: str, method: str, form: str) -> Path:
    return OUT / method / form / track / unit.replace("/", "_").replace(" ", "_").replace("+", "p") / target


def taxon_block(TB, ids, taxa, form: str) -> np.ndarray:
    """The archive's input forms, on the share of the sample's total count (every taxon of the sample, as the §1
    Hellinger rule): proportions (relative abundance, SWAP) or Hellinger (their square root, NIMBIOS / SMPDS)."""
    H, _ = TB.hellinger("invertebrate", ids, taxa, 0.0)
    return H ** 2 if form == "proportion" else H


def prepare(R, D, TB, track: str, g: str, target: str, method: str, form: str) -> Path:
    S = D.samples
    tr, te = R.pool_and_test(S, track, g)                 # passes ftrack.assert_fit_ids
    inv = tr[S.loc[tr, "has_inv"].to_numpy(bool)]
    y_all = D.Y.loc[inv, target].to_numpy(float)
    lab, y = inv[np.isfinite(y_all)], y_all[np.isfinite(y_all)]
    F.assert_fit_ids(lab, S, track, None if track == "F-Z" else g, "dev")
    fz = FV.FFeaturizer(descriptors=False, taxon_form="raw").fit(TB, lab)       # taxa in >= 10 training rows (§1)
    taxa = list(fz.taxa_["invertebrate"])
    Atr, Ate = taxon_block(TB, lab, taxa, form), taxon_block(TB, te, taxa, form)
    Dtr, Dte = TB.descriptors("invertebrate", lab, 0.0), TB.descriptors("invertebrate", te, 0.0)
    d = cell_dir(track, g, target, method, form)
    d.mkdir(parents=True, exist_ok=True)
    if method == "memlm":
        np.savez(d / "in.npz", Xtr=np.hstack([Atr, Dtr]), ytr=y, Xte=np.hstack([Ate, Dte]))
    else:
        np.savez(d / "in.npz", Atr=Atr, Ate=Ate, Dtr=Dtr, Dte=Dte, ytr=y, taxa=np.array(taxa, dtype=str))
    meta = {"track": track, "unit": g, "target": target, "method": method, "form": form,
            "n_train_labelled": int(len(lab)), "n_test": int(len(te)), "n_taxa": len(taxa), "row_cap": "none (A4)",
            "in_content_sha256": content_digest(d / "in.npz"), "test_ids": [str(i) for i in te]}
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
    led = LG.Process(f"fdev memlm {a.track} {a.method} {a.form}", threads=THREADS, codepin_sha256=sha)
    D, form_d = R.load_design(a.track)
    if a.track != "F-Z" and form_d != "labelled":
        raise SystemExit("F-A / F-T need the labelled design (after G4)")
    TB = FV.TaxonBlocks(D)
    units = [R.ALL] if a.track == "F-Z" else (a.units.split(",") if a.units else R.units_of(D.samples))
    targets = a.targets.split(",")
    chosen = OUT / f"chosen_form_{a.method}.json"
    names = [form_name(a.method, a.form)]
    if chosen.exists() and json.loads(chosen.read_text())["form"] == a.form:
        names.append(required_name(a.method))             # the comparator of record after the D-4 choice
    deadline = T_START + 60.0 * a.max_minutes
    cfg = {"track": a.track, "method": a.method, "form": a.form, "targets": targets, "threads": THREADS,
           "seed": SEED, **F.pre_review_extra(sha)}
    with TrainingRun("bioassess", f"{EXPERIMENT}/{a.method}", config=cfg, data=["naiades_f (unlocked)",
                     "uk_ea_ecology"], plan_ref=PLAN, iteration="dev", artifacts_dir=str(OUT)) as run:
        for g in units:
            for t in targets:
                done = all(R.pred_file(a.track, nm, g).exists() and t in pd.read_parquet(R.pred_file(a.track, nm, g))
                           .columns for nm in names)
                if done:
                    continue
                d = cell_dir(a.track, g, t, a.method, a.form)
                if not (d / "meta.json").exists():
                    prepare(R, D, TB, a.track, g, t, a.method, a.form)
                for u in UNITS[a.method]:
                    if time.monotonic() + longest_unit_seconds(d, a.method) > deadline:
                        log("time limit reached (the next unit would not end in time); run again to resume")
                        run.note("time limit reached; resumable")
                        return 3
                    rec = run_unit(d, a.method, u, sha)
                    led.entry(f"{a.method}/{a.form}/{a.track}/{g}/{t}/{u}")
                    log(f"{a.method}/{a.form}/{a.track}/{g}/{t}/{u}: {rec['six_thread_job_hours']:.3f} job-h")
                meta = json.loads((d / "meta.json").read_text())
                store(R, a.track, g, t, names, combine(d, a.method), meta["test_ids"])
                cost = sum(json.loads((d / f"authors__{u}.cost.json").read_text())["cpu_seconds"]
                           for u in UNITS[a.method])
                (d / "cell.json").write_text(json.dumps({**meta, "test_ids": len(meta["test_ids"]),
                                                         "cpu_seconds": cost, "six_thread_job_hours": cost / 21600.0,
                                                         "names": names}))
        run.note("predictions stored; scores come from the runner's 'table' stage")
    return 0


def cmd_choose_form(a) -> int:
    """D-4: on the measurement track (seed 0), the form with the higher mean selection score of the method's own
    predictions over the given targets is the comparator of record. The candidate is never read."""
    refuse_not_compared(a.method)
    R = _runner_module()
    sha = R.guard(a)
    F.assert_g4()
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
    best = max(FORMS, key=lambda f: (score[f], f == "proportion"))     # a tie keeps the SWAP form
    rec = {"method": a.method, "track": a.track, "targets": targets, "selection_score": score, "form": best,
           "rule": "D-4 (2026-11-12T06:25Z; corrected 2026-12-08T04:50Z (3)): the stronger form by the method's own "
                   "score on the measurement track; the candidate is never read", **F.pre_review_extra(sha)}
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
    ap.add_argument("--targets", default="")
    ap.add_argument("--units", default="")
    ap.add_argument("--max-minutes", type=float, default=90.0)
    ap.add_argument("--codepin-sha", default="")
    a = ap.parse_args()
    a.threads = THREADS
    return {"run": cmd_run, "choose-form": cmd_choose_form}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
