#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Cost probe for MEMLM's two diatom variants (review item B7; the lead asked for a MEASURED cost before ruling, as for
MEMLMc). Cost only: it builds the variant's inputs for one real cell of the French development design, runs ONE
unit of the authors' runner, and records its time. Nothing is stored as a prediction, scored or tabled.

**The variants** (lead rulings §2.3, "Diatom-trained transfer functions"):
- `dia`, variant (i): the diatom features of every labelled training row of the pool that has a diatom sample,
  diatom-only rows included;
- `2a`, variant (ii): both assemblages together, on the training rows that have both.

**Inputs** follow `bioassess_f_memlm_fdev.prepare`, per modality. These are the D-4 form of the shares of the sample's
whole count, over the modality's taxa in >= 10 labelled training rows, with the two count descriptors of each
modality. The rows to predict are the cell's scored rows that have the assemblage(s).

    python -B scripts/eval/bioassess_r3_memlm_dia_probe.py --track F-A --unit G1 \\
        --target log10_nh4n_mg_l__pm30d --form proportion --variant dia --memlm-unit final --codepin-sha <sha>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

from sentinel.core.registry import log_result
from sentinel.core.runlog import TrainingRun
from sentinel.models.bioassess import fdev as FV
from sentinel.models.bioassess import ftrack as F

EXPERIMENT = "bioassess_f/memlm_dia_probe"


def _memlm():
    spec = importlib.util.spec_from_file_location("bioassess_f_memlm_fdev_probe",
                                                  Path(__file__).with_name("bioassess_f_memlm_fdev.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def block(M, TB, m: str, ids, taxa, form: str) -> np.ndarray:
    H, _ = TB.hellinger(m, ids, taxa, 0.0)
    return H ** 2 if form == "proportion" else H


def prepare(M, R, D, TB, a) -> tuple[Path, dict]:
    S = D.samples
    tr, te = R.pool_and_test(S, a.track, a.unit)          # passes ftrack.assert_fit_ids
    if a.variant == "dia":
        rows = tr[S.loc[tr, "diatom_key"].notna().to_numpy()]
        mods = ("diatom",)
    else:
        rows = tr[S.loc[tr, "has_inv"].to_numpy(bool) & S.loc[tr, "diatom_key"].notna().to_numpy()]
        mods = ("invertebrate", "diatom")
    y_all = D.Y.loc[rows, a.target].to_numpy(float)
    lab, y = rows[np.isfinite(y_all)], y_all[np.isfinite(y_all)]
    F.assert_fit_ids(lab, S, a.track, None if a.track == "F-Z" else a.unit, "dev")
    ted = te[S.loc[te, "diatom_key"].notna().to_numpy()]
    if a.variant == "2a":
        ted = ted[S.loc[ted, "has_inv"].to_numpy(bool)]
    Xtr, Xte, n_taxa = [], [], {}
    for m in mods:
        fz = FV.FFeaturizer(modalities=(m,), descriptors=False, taxon_form="raw").fit(TB, lab)
        taxa = list(fz.taxa_[m])
        n_taxa[m] = len(taxa)
        Xtr += [block(M, TB, m, lab, taxa, a.form), TB.descriptors(m, lab, 0.0)]
        Xte += [block(M, TB, m, ted, taxa, a.form), TB.descriptors(m, ted, 0.0)]
    d = M.OUT.parent / "memlm_dia_probe" / a.variant / a.form / a.track / a.unit / a.target
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "in.npz", Xtr=np.hstack(Xtr), ytr=y, Xte=np.hstack(Xte))
    meta = {"track": a.track, "unit": a.unit, "target": a.target, "form": a.form, "variant": a.variant,
            "modalities": list(mods), "n_train_labelled": int(len(lab)), "n_test": int(len(ted)), "n_taxa": n_taxa,
            "n_features": int(np.hstack(Xtr).shape[1]), "in_content_sha256": M.content_digest(d / "in.npz")}
    (d / "meta.json").write_text(json.dumps(meta))
    return d, meta


def main() -> int:
    from sentinel.models.bioassess import fledger as LG

    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["F-A", "F-T", "F-Z"], default="F-A")
    ap.add_argument("--unit", default="G1")
    ap.add_argument("--target", required=True)
    ap.add_argument("--form", choices=["proportion", "hellinger"], default="proportion")
    ap.add_argument("--variant", choices=["dia", "2a"], required=True)
    ap.add_argument("--memlm-unit", default="final")
    ap.add_argument("--codepin-sha", default="")
    a = ap.parse_args()
    M = _memlm()
    R = M._runner_module()
    a.threads = M.THREADS
    sha = R.guard(a)
    led = LG.Process(f"memlm dia probe {a.variant} {a.track} {a.unit}", threads=M.THREADS, codepin_sha256=sha)
    D, form = R.load_design(a.track)                      # provenance and G4 (addendum_17)
    if a.track != "F-Z" and form != "labelled":
        raise SystemExit("F-A / F-T need the labelled design (after G4)")
    TB = FV.TaxonBlocks(D)
    cfg = {**vars(a), **F.pre_review_extra(sha)}
    with TrainingRun("bioassess", EXPERIMENT, config=cfg, data=["naiades_f (unlocked)", "uk_ea_ecology"],
                     plan_ref="review B7 (bioassess_addenda10_15_review_20261208.md); lead request of 2026-12-08",
                     iteration="dev") as run:
        t0 = time.time()
        d, meta = prepare(M, R, D, TB, a)
        t_prep = time.time() - t0
        rec = M.run_unit(d, "memlm", a.memlm_unit, sha)
        led.entry(f"memlm dia probe {a.variant}/{a.form}/{a.track}/{a.unit}/{a.target}/{a.memlm_unit}")
        out = {**meta, "memlm_unit": a.memlm_unit, "prepare_seconds": t_prep, **rec}
        (d / "probe.json").write_text(json.dumps(out, indent=1))
        log_result(workstream="bioassess", experiment=EXPERIMENT, model=f"memlm_authors__{a.variant} (cost probe)",
                   metric="six_thread_job_hours_one_unit", value=float(rec["six_thread_job_hours"]),
                   split="M5-F development (cost only; nothing predicted is kept or scored)",
                   n=int(meta["n_train_labelled"]), target=a.target,
                   notes="MEMLM diatom-variant cost probe for the lead's B7 ruling: one unit of the authors' code, "
                         "timed; no prediction stored or scored.",
                   extra={k: out[k] for k in ("variant", "track", "unit", "form", "memlm_unit", "n_features",
                                               "n_taxa", "wall_seconds", "cpu_seconds", "threads")}
                   | F.pre_review_extra(sha))
        run.metric("cpu_seconds", float(rec["cpu_seconds"]))
        print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
