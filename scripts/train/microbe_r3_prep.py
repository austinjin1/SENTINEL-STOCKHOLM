#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""R3-A preparation (round-3 amendment §3.2). Label-free and written once; R3-A line of the budget (MB-1).

**Outputs** (`sentinel_runs/microbe/r3a/prep/`), recorded with their sha256 in `prep_record.json`:
- `windows150.parquet`: every 150-bp window of the NEON development events on M\\*'s track `lodo`, with its read mass
  and its greedy ≤ 4-mismatch cluster id (abundance order). These clusters are the VD units and the DG-A removal units.
- `pca.npz`: the 5-mer PCA-64, fitted once on the NEON-development windows and the EMP-freshwater windows of the
  cycle-6 exclusion (sha-checked). No England sequence enters it.
- `phi_neon.npy`: φ of every NEON-development window, in the row order of `windows150.parquet`.

**Guards and records.**
- The script refuses without:
  - the round-3 stamp (`microbe_r3.guard`);
  - headroom on the R3-A budget line (`microbe_r3.budget`);
  - a `microbe_round3/code_pin_r3a` row that matches the current files (P3-1).
- It records user + sys, threads and wall (DG-2).

    PYTHONPATH=. nice -n 10 python -B scripts/train/microbe_r3_prep.py
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"          # host CPU rule of 2026-12-08

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "train"))

from sentinel.core import paths  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402

OUT = paths.RUNS_ROOT / "microbe" / "r3a" / "prep"
RECORD = OUT / "prep_record.json"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dev_ids(design) -> np.ndarray:
    S = design.samples
    ok = ((S["source_product"].astype(str) == "DP1.20141.002")
          & (pd.to_datetime(S["collect_date"]) < pd.Timestamp("2024-01-01")))
    return S.index[ok.to_numpy()].to_numpy()


def load_prep() -> dict:
    """The pinned prep outputs, each re-hashed against the record."""
    rec = json.loads(RECORD.read_text())
    for name, h in rec["sha256"].items():
        if sha(OUT / name) != h:
            raise SystemExit(f"R3-A prep output {name} differs from its record")
    w = pd.read_parquet(OUT / "windows150.parquet")
    phi = np.load(OUT / "phi_neon.npy")
    pca = dict(np.load(OUT / "pca.npz"))
    return {"windows": w, "phi": phi, "pca": pca, "record": rec}


def main(argv=None) -> int:
    import microbe_r3_code_pin as CP

    from sentinel.models.microbe.design import load_design
    from sentinel.models.microbe_r3 import budget as BU
    from sentinel.models.microbe_r3 import embed as EM
    from sentinel.models.microbe_r3 import gates as GT
    from sentinel.models.microbe_r3 import hamming as H
    from sentinel.models.microbe_r3.guard import require_round3_stamp

    require_round3_stamp("R3-A prep")
    BU.require_headroom()
    pin = CP.latest_row()
    if pin is None or not CP.current_matches(pin):
        raise SystemExit("no microbe_round3/code_pin_r3a row matches the current files: register one first (P3-1)")
    if RECORD.exists():
        print(f"{RECORD} exists: the prep is written once")
        return 0
    t0 = BU.snapshot()
    with TrainingRun("M3-microbe", "microbe_round3:r3a_prep", config={"code_pin_row": pin["id"], "pre_review": True},
                     data=["microbe_wq", "emp_freshwater"], iteration="round3", artifacts_dir=str(OUT),
                     plan_ref="microbe_round3_amendment.md §3.2; deviations 03") as run:
        d = load_design()
        ids = dev_ids(d)
        mass = GT.neon_vocabulary(d, ids)
        wins = list(mass.index)
        cid = H.greedy_clusters(wins, mass.to_numpy(), 4)
        emp = EM.emp_windows()
        pca = EM.fit_pca(list(set(wins) | set(emp.index)))
        phi = EM.embed(wins, pca)
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"w150": wins, "mass": mass.to_numpy(), "cluster": cid}).to_parquet(OUT / "windows150.parquet",
                                                                                       index=False)
        np.save(OUT / "phi_neon.npy", phi)
        np.savez(OUT / "pca.npz", **{k: v for k, v in pca.items() if isinstance(v, np.ndarray)})
        rec = {"created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "code_pin_row": pin["id"],
               "n_neon_windows": len(wins), "n_clusters": int(cid.max() + 1), "n_emp_windows": int(len(emp)),
               "n_pca_windows": pca["n_windows"], "n_dev_events": int(len(ids)),
               "sha256": {n: sha(OUT / n) for n in ("windows150.parquet", "phi_neon.npy", "pca.npz")}}
        rec["budget"] = BU.record(run, t0, threads=4)
        tmp = RECORD.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1))
        tmp.replace(RECORD)
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
