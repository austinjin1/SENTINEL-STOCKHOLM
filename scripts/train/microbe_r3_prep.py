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

**Versioned and write-once (R3-A review F15).**
- Each version lives in its own directory, `prep/<VERSION>`. Version v1, written 2026-12-08 under pin
  `742af654ad9f`, is superseded by v2 because the prep code changed with the review fixes.
- A process lock and an exclusive create guard the record. Every output is set to 0444.
- The record's sha256 is logged as a registry row (`microbe_round3/r3a_prep`) and carried by every DG-A unit (F9).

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

VERSION = "v2"
ROOT = paths.RUNS_ROOT / "microbe" / "r3a" / "prep"
OUT = ROOT / VERSION
RECORD = OUT / "prep_record.json"


def record_path() -> Path:
    return RECORD


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ write-once (F15)
def acquire(root: Path):
    """One prep process at a time: an exclusive, non-blocking lock on ``root/.lock_prep``."""
    import fcntl

    root.mkdir(parents=True, exist_ok=True)
    fh = open(root / ".lock_prep", "a")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        raise SystemExit("another R3-A prep process is running") from None
    return fh


def require_empty(out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: each prep version is written once (F15)")


def write_record(path: Path, rec: dict) -> str:
    """Exclusive create, then 0444. A second write of the same record raises ``FileExistsError``."""
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps(rec, indent=1))
    os.chmod(path, 0o444)
    return sha(path)


def registered(record_sha: str, registry_path: Path | None = None) -> str:
    """The id of the ``microbe_round3/r3a_prep`` row that registers this record's sha256; refuses otherwise."""
    reg = Path(registry_path) if registry_path else paths.REGISTRY_PATH
    if reg.is_file():
        with reg.open() as fh:
            for raw in fh:
                if "microbe_round3/r3a_prep" not in raw:
                    continue
                r = json.loads(raw)
                if r.get("experiment") == "microbe_round3/r3a_prep" and r.get("workstream") == "M3-microbe" and \
                        (r.get("extra") or {}).get("record_sha256") == record_sha:
                    return r["id"]
    raise SystemExit("the R3-A prep record is not registered at its current sha256 (F15)")


def dev_ids(design) -> np.ndarray:
    S = design.samples
    ok = ((S["source_product"].astype(str) == "DP1.20141.002")
          & (pd.to_datetime(S["collect_date"]) < pd.Timestamp("2024-01-01")))
    return S.index[ok.to_numpy()].to_numpy()


def load_prep() -> dict:
    """The pinned prep outputs, each re-hashed against the record."""
    registered(sha(RECORD))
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
    lock = acquire(ROOT)                                    # held until the process exits
    require_empty(OUT)
    with TrainingRun("M3-microbe", "microbe_round3:r3a_prep", config={"code_pin_row": pin["id"], "pre_review": True,
                     "version": VERSION}, data=["microbe_wq", "emp_freshwater"], iteration="round3",
                     artifacts_dir=str(OUT), plan_ref="microbe_round3_amendment.md §3.2; deviations 03/04") as run, \
            BU.Charge("microbe_round3:r3a_prep", threads=4, timeout_s=6900, run=run):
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
        for n in ("windows150.parquet", "phi_neon.npy", "pca.npz"):
            os.chmod(OUT / n, 0o444)
        rec = {"created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "code_pin_row": pin["id"],
               "version": VERSION, "supersedes": "v1 (pin 742af654ad9f; superseded by the R3-A review fixes, F15)",
               "n_neon_windows": len(wins), "n_clusters": int(cid.max() + 1), "n_emp_windows": int(len(emp)),
               "n_pca_windows": pca["n_windows"], "n_dev_events": int(len(ids)),
               "sha256": {n: sha(OUT / n) for n in ("windows150.parquet", "phi_neon.npy", "pca.npz")}}
        rec_sha = write_record(RECORD, rec)
        from sentinel.core.registry import log_result

        row = log_result(workstream="M3-microbe", experiment="microbe_round3/r3a_prep", model="r3a_prep",
                         metric="n_neon_windows", value=float(rec["n_neon_windows"]), split="neon_dev/r3a",
                         extra={"record_sha256": rec_sha, "version": VERSION, "code_pin_row": pin["id"]},
                         notes="R3-A prep (label-free): the record's sha256 is registered (review F15)")
        run.note(f"prep record row {row['id']}")
    print(json.dumps(rec, indent=1), "row", row["id"])
    lock.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
