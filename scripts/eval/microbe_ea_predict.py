#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""England predictions of every model, BEFORE the claim (England driver review fix E4). Label-free.

**When:** after the ids freeze, the closed England pre-fit (`EA_PREFIT_CLOSED.json`) and the England RDP map, and
before the EA freeze, which pins the output.

**What:** every model of every family:
- the SENTINEL candidates and secondary models of the ids file's lists;
- every comparator;
- No TabPFN (deviations 05 and 06; ruling rev1, row `646092e919b2`): no model is predicted on a GPU, and the
  TabPFN package and checkpoint are neither verified nor loaded. A TabPFN name in the lists or the manifests is
  refused.

Each is predicted on every frozen England run.

**Output** (`microbe_ea.look.write_predictions`), written once and set to 0444 under
`sentinel_runs/microbe/ea_predictions/<version>/`:
- the seed-mean and per-seed frame of each model;
- `predicted.json`;
- the per-sample OOV read share (`oov_share.parquet`, ruling EA-1, descriptive);
- a manifest with every sha256 and the pins of the state manifests.

The look then verifies, copies, seals and scores; it predicts nothing.

    PYTHONPATH=. nice -n 10 python -B scripts/eval/microbe_ea_predict.py --version v1 [--min-free-mb 8000]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"          # host CPU rule of 2026-12-08

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "eval"))

import microbe_ea_prefit as EP  # noqa: E402
from sentinel.core import paths  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402


def names_from_ids(ids: dict) -> dict:
    from sentinel.models.microbe_ea import plan as PL

    out = {}
    for fam, heads in (("P", PL.P_HEADS), ("G", PL.G_HEADS)):
        m = ids["ea_models"]["by_family"][fam]
        nm = [m["candidate"], *m.get("secondary", [])]
        for h in heads:
            nm += [x for x in ids["comparators"][h] if x not in nm]
        out[fam] = nm
    return out


def block_from_closed() -> dict:
    from sentinel.models.microbe_ea.look import CLOSED_NAME

    rec = json.loads((EP.OUT / CLOSED_NAME).read_text())
    mans = {k: {"path": EP.manifest_path(*k.split(":")).name, "sha256": v} for k, v in rec["manifests"].items()}
    inp = {k: {"path": v["path"], "sha256": v["sha256"]} for k, v in EP.inputs_record()["inputs"].items()
           if k in ("neon_window_taxonomy", "genus_rdp_ea", "neon_windows230")}
    return {"dir": str(EP.OUT.relative_to(paths.RUNS_ROOT)), "manifests": mans, "inputs": inp,
            "closed": {"sha256": EP.sha(EP.OUT / CLOSED_NAME)}}


def main(argv=None) -> int:
    from sentinel.models.microbe.testlook_ea import load_ids
    from sentinel.models.microbe_ea import look as LK
    from sentinel.models.microbe_ea import plan as PL

    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, help="output version folder, e.g. v1 (a superseded run keeps its own)")
    ap.add_argument("--min-free-mb", type=int, default=8000)
    a = ap.parse_args(argv)
    pin = EP.code_pin()
    ids = load_ids()
    block = block_from_closed()
    LK.closed_record(block)
    LK.verify_pinned(block)
    names = names_from_ids(ids)
    mans = LK.load_manifests(block)
    device = "cpu"
    tab = sorted({nm for f in names.values() for nm in f if PL.is_tabpfn(nm)}
                 | {e["model"] for man in mans.values() for e in man["units"].values() if PL.is_tabpfn(e["model"])})
    if tab or LK.needs_gpu(mans):
        raise SystemExit(f"TabPFN is used nowhere (deviations 05/06): refused {tab}")
    out = paths.RUNS_ROOT / "microbe" / "ea_predictions" / a.version
    with TrainingRun("M3-microbe", "microbe_round3:ea_predict", config={"version": a.version, "device": device,
                     "code_pin_row": pin["id"], "pre_review": True}, data=["microbe_wq", "ea_biofilm"],
                     iteration="round3", artifacts_dir=str(out),
                     plan_ref="England review E4; dev02 §5.3 (England predictions before any label)") as run:
        design = LK.ea_design(block)
        runs = sorted(map(str, ids["runs"]))
        vocab = pd.read_parquet(LK.input_path(block, "neon_windows230"))
        from sentinel.models.microbe_ea.design import unit_overlap

        oov = unit_overlap(design, set(vocab["window"])).reindex(runs).rename("oov_read_share").to_frame()
        rec = LK.write_predictions(block, names, design, runs, out, device=device, mans=mans,
                                   extra_frames={"oov_share": oov})
        run.metric("n_files", rec["n_files"])
    print(json.dumps({**rec, "dir": str(out.relative_to(paths.RUNS_ROOT))}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
