#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Classifier genus for the second Warren version (round-3 amendment §4.3): train the RDP naive Bayesian classifier
(``sentinel/models/microbe_ea/rdp.py``) on SILVA 138.2 SSU Ref NR99 trimmed to the harmonised window, then assign
genus to the windows of one dataset.

**Datasets.**
- ``neon``: the NEON development events of the England tracks (the rows the Warren states are fitted on). It can
  run after the NEON freeze, before any England step.
- ``ea``: the England runs of the frozen ids file. It runs after the ids freeze, and is label-free.

**Steps.**
- Per dataset, the windows are ordered by read mass. Those carrying the last 0.5 % of it stay unassigned and are
  counted.
- The others are classified in chunks of ``--chunk`` windows. Each chunk is written once, so a stop resumes on the
  next call (2-h rule).
- At the end, the map ``genus_rdp_<dataset>.parquet`` (window, genus_rdp, confidence) is written once, with its
  sha256, in ``ea_prefit_inputs.json``.
- The SILVA file is checked against its recorded sha256 (log E47). It is downloaded data: run this with
  ``python -I``.

    python -I -B scripts/eval/microbe_ea_rdp.py --dataset neon --max-hours 1.75
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"          # host CPU rule of 2026-12-08: every python process at 4 threads

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "eval"))

import microbe_ea_prefit as EP  # noqa: E402
from sentinel.core import paths  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402

SILVA = paths.DATA_ROOT / "raw" / "silva_138_2" / "SILVA_138.2_SSURef_NR99_tax_silva.fasta.gz"
SILVA_SHA256 = "c779f51f1c605377f23d240005cbdd96068a77fdf85117f15d9f598b138a2072"   # log E47
RDP_DIR = EP.OUT / "rdp"


def dataset_mass(name: str) -> tuple[pd.Series, dict]:
    from sentinel.models.microbe_ea import rdp as R

    if name == "neon":
        from sentinel.models.microbe.design import load_design

        fp = EP.fixed_plan()
        tracks = sorted({fp["lists"][f]["track"] for f in ("P", "G")})
        d = load_design(with_release_v1=("lodo_x001" in tracks))
        ids = np.unique(np.concatenate([EP.train_ids(d, t) for t in tracks]))
        return R.window_mass(d, ids), {"tracks": tracks, "n_events": int(len(ids))}
    from sentinel.models.microbe.testlook_ea import load_ids
    from sentinel.models.microbe_ea import design as ED

    ids = load_ids()                                           # frozen, mode 0444
    runs = sorted(map(str, ids["runs"]))
    d = ED.build(paths.PROCESSED / "ea_biofilm", pd.DataFrame(columns=["genus", "family", "order"]))
    return R.window_mass(d, runs), {"n_runs": len(runs), "ids_sha256": EP.sha(EP.IDS)}


def main(argv=None) -> int:
    from sentinel.models.microbe_ea import rdp as R

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("neon", "ea"))
    ap.add_argument("--max-hours", type=float, default=1.75)
    ap.add_argument("--chunk", type=int, default=5000)
    a = ap.parse_args(argv)
    t0 = time.time()
    if not sys.flags.isolated:
        raise SystemExit("run with python -I: this script reads downloaded data (SILVA)")
    name = f"genus_rdp_{a.dataset}"
    if name in EP.inputs_record()["inputs"]:
        print(f"{name} already written")
        return 0
    pin = EP.code_pin()
    if os.stat(SILVA).st_size != 201107829 or EP.sha(SILVA) != SILVA_SHA256:
        raise SystemExit(f"{SILVA} differs from the recorded size or sha256 (log E47)")
    out = RDP_DIR / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"dataset": a.dataset, "k": R.K, "n_boot": R.N_BOOT, "min_conf": R.MIN_CONF, "keep_mass": R.KEEP_MASS,
           "silva_sha256": SILVA_SHA256, "chunk": a.chunk, "code_pin_row": pin["id"], "pre_review": True}
    with TrainingRun("M3-microbe", f"microbe_round3:ea_rdp:{a.dataset}", config=cfg, data=["silva_138_2"],
                     iteration="round3", plan_ref="round-3 amendment §4.3", artifacts_dir=str(out)) as run:
        mass, facts = dataset_mass(a.dataset)
        order, rep = R.mass_order(mass)
        wins, gens, counts = R.read_silva_windows(SILVA)
        clf = R.RDP.train(wins, gens)
        run.note(f"SILVA: {counts}; {len(clf.genera)} genera")
        chunks = [order[i:i + a.chunk] for i in range(0, len(order), a.chunk)]
        done = 0
        for i, ws in enumerate(chunks):
            f = out / f"chunk_{i:05d}.parquet"
            if f.exists():
                done += 1
                continue
            if (time.time() - t0) / 3600 > a.max_hours:
                run.note(f"stopped at the {a.max_hours} h budget; {len(chunks) - done} chunks remain")
                break
            res = [clf.classify(w) for w in ws]
            pd.DataFrame({"window": ws, "genus": [g for g, _ in res], "confidence": [c for _, c in res]}).to_parquet(
                f.with_suffix(".tmp"), index=False)
            f.with_suffix(".tmp").replace(f)
            done += 1
        run.metric("chunks_done", done)
        run.metric("chunks_total", len(chunks))
        if done == len(chunks):
            df = pd.concat([pd.read_parquet(out / f"chunk_{i:05d}.parquet") for i in range(len(chunks))],
                           ignore_index=True)
            if df["window"].tolist() != order:
                raise SystemExit("the chunks do not reproduce the mass order: inspect before writing the map")
            df["genus_rdp"] = np.where(df["confidence"] >= R.MIN_CONF, df["genus"], None)
            rel = f"{name}.parquet"
            if (EP.OUT / rel).exists():
                raise SystemExit(f"{EP.OUT / rel} exists without a record; inspect")
            df[["window", "genus_rdp", "confidence"]].to_parquet(EP.OUT / rel, index=False)
            m = mass.reindex(df["window"]).to_numpy(float)
            assigned = df["genus_rdp"].notna().to_numpy()
            stats = {**rep, **facts, "silva": counts, "n_genera_reference": int(len(clf.genera)),
                     "n_assigned": int(assigned.sum()),
                     "mass_assigned_share": float(m[assigned].sum() / rep["mass_total"]) if rep["mass_total"] else None,
                     "code_pin_row": pin["id"]}
            EP.record_input(name, rel, stats)
            (out / "report.json").write_text(json.dumps(stats, indent=1, default=str))
            run.metric("n_assigned", stats["n_assigned"])
            print(json.dumps(stats, indent=1, default=str))
        else:
            print(f"{a.dataset}: {done}/{len(chunks)} chunks; rerun to continue")
    return 0


if __name__ == "__main__":
    sys.exit(main())
