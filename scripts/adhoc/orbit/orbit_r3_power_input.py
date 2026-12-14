#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Build the validation-row input of the R-16 power run (scripts/train/orbitv2_power.py --val-rows).

Lead ruling Q-A (a), 2026-12-14: neither the pinned comparator file nor the registered power script changes; the
input table is rebuilt so that turbidity's NTU class is O33's (NTU family + AquaCorr-unspecified), taken from
dev_v5m's ``turbidity_unit_class`` by row id, and the input's sha256 goes into the power record.

Rows and comparator columns: the frozen comparator set's ``val_rows.parquet`` (finalize of 2026-12-09; its sha256
must be the one listed in the frozen ``SHA256SUMS``, whose own sha256 is 11cd2682…). Arm columns ``arm:v1`` and
``arm:v2``: the validation point predictions exactly as the look computes them (the look's ``predict_v1`` and
``arm_networks`` + ``arm_columns``, produced by ``scripts/eval/orbitv2_conformal.py``), passed by path and sha256.
Base-target rows must all carry finite v1 and v2 predictions; Track N rows carry none (no Track N arm, §2.7).
Validation rows only (dev_v5m role ``val``); nothing protected is read.

    python -B scripts/adhoc/orbit/orbit_r3_power_input.py --preds <parquet> --preds-sha256 <sha> [--write]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sentinel.core import paths  # noqa: E402

CMP_ROOT = Path("orbit/v2/comparators/base")
SUMS_SHA256 = "11cd2682cf1f76516b1214298811ab0647ccff43a1a8c2951da9308238ee4dcd"
BASE = ("chla", "secchi", "tss", "turbidity")
NTU_CLASS = ("NTU", "unspecified")                  # data.TURBIDITY_FIT_CLASSES (O11 / O33)
OUT = Path("orbit/v2/power_input/val_rows_power_dev_v5m.parquet")


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build(val: pd.DataFrame, preds: pd.DataFrame, units: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    if preds.duplicated(["target", "row_id"]).any():
        raise SystemExit("the prediction table repeats a (target, row)")
    out = val.merge(preds[["target", "row_id", "v1", "v2"]].rename(columns={"v1": "arm:v1", "v2": "arm:v2"}),
                    on=["target", "row_id"], how="left", validate="many_to_one")
    base = out["target"].isin(BASE).to_numpy()
    for c in ("arm:v1", "arm:v2"):
        bad = base & ~np.isfinite(out[c].to_numpy(float))
        if bad.any():
            raise SystemExit(f"{int(bad.sum())} base-target rows have no finite {c}")
        if np.isfinite(out.loc[~base, c].to_numpy(float)).any():
            raise SystemExit(f"{c} on a Track N row (no Track N arm, §2.7)")
    cls = out["row_id"].astype(str).map(units.drop_duplicates("row_id").set_index("row_id")["turbidity_unit_class"])
    turb = (out["target"] == "turbidity").to_numpy()
    if cls[turb].isna().any():
        raise SystemExit(f"{int(cls[turb].isna().sum())} turbidity rows have no dev_v5m unit class")
    old = out["ntu_class"].astype(bool).to_numpy()
    out["ntu_class"] = cls.astype(str).isin(NTU_CLASS).to_numpy() & turb | (~turb & old)
    rec = {"n_rows": int(len(out)), "n_base_rows": int(base.sum()),
           "turbidity_rows": int(turb.sum()), "turbidity_ntu_class_o33": int(out.loc[turb, "ntu_class"].sum()),
           "turbidity_ntu_class_comparator_rule": int(old[turb].sum()),
           "changed_rows": int((out["ntu_class"].to_numpy() != old).sum())}
    return out, rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--preds-sha256", required=True)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    root = paths.RUNS_ROOT / CMP_ROOT
    if sha(root / "SHA256SUMS") != SUMS_SHA256:
        raise SystemExit("comparators/base/SHA256SUMS is not the frozen finalize's")
    listed = {ln.split()[1]: ln.split()[0] for ln in (root / "SHA256SUMS").read_text().splitlines() if ln.strip()}
    vr = root / "val_rows.parquet"
    if listed.get("val_rows.parquet") != sha(vr):
        raise SystemExit("val_rows.parquet is not at its SHA256SUMS hash")
    if sha(a.preds) != a.preds_sha256:
        raise SystemExit(f"{a.preds}: sha256 is not {a.preds_sha256}")
    val = pd.read_parquet(vr)
    preds = pd.read_parquet(a.preds)
    units = pd.read_parquet(paths.RUNS_ROOT / "orbit/cache/dev_v5m/table.parquet",
                            columns=["row_id", "role", "turbidity_unit_class"], filters=[("role", "==", "val")])
    if not (units["role"] == "val").all():
        raise SystemExit("a non-validation dev_v5m row was read")
    out, rec = build(val, preds, units)
    rec.update(val_rows_sha256=listed["val_rows.parquet"], comparator_sums_sha256=SUMS_SHA256,
               preds=str(a.preds), preds_sha256=a.preds_sha256, script_sha256=sha(Path(__file__)))
    print(json.dumps(rec, indent=1))
    if not a.write:
        return 0
    dst = paths.RUNS_ROOT / OUT
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        raise SystemExit(f"{dst} exists")
    tmp = dst.with_suffix(".tmp.parquet")
    out.to_parquet(tmp, index=False)
    os.replace(tmp, dst)
    os.chmod(dst, 0o444)
    side = dst.with_suffix(".json")
    side.write_text(json.dumps({**rec, "sha256": sha(dst)}, indent=1) + "\n")
    os.chmod(side, 0o444)
    print(json.dumps({"written": str(dst), "sha256": sha(dst), "record": str(side)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
