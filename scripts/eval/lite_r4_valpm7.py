# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""SENTINEL-Lite round 4: development scoring on VAL-PM7 (entry 24 draft §24.3, §24.4 B4, §24.7 G3).
DEVELOPMENT ONLY. FRESH-S is never loaded; every VAL-PM7 row passes ``r4.assert_disjoint`` (lock 03).

    # GPU, through the lock helper (never GPU 2; <= 2 h):
    SENTINEL_GPUS=9 python -m sentinel.core.gpu --name lite_r4_valpm7 --min-free-mb 8000 -- \
        python -B scripts/eval/lite_r4_valpm7.py dev-predict
    # after the lead's stamp of entry 24 only:
    python -B scripts/eval/lite_r4_valpm7.py dev-score --stamp-row <row id>

``dev-predict`` drives the PINNED TF25 look prediction functions unchanged (``scripts/eval/lite_tf25_look.py``:
``frozen_scripts``, ``base_inputs``, ``refit_pass``, ``predict_rows``): every comparator is refitted from frozen code on
the pinned training rows and predicts VAL-PM7 in the same calls as national validation; the networks (`r3dec_cf`,
`r3dec_cf_mt`, slot 7, the four DenseNets) and the INT8 carrier predict from their pinned checkpoints. Prediction
files go to /shared/data03/bcheng/lite_r4/valpm7_pred (uid + p_/s_ columns, never a label).

``dev-score`` (G3 for C0 / `r3dec_cf_mt`, and the B4 power figure) refuses to run before the lead's stamp of entry 24
(lead message 2026-12-15: those figures are computed under stamped rules). It is not implemented beyond that guard
until the stamped text fixes it.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"                                       # lead CPU rule: 4 threads per process

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.core.registry import log_result  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402
from sentinel.models.litev2 import r4 as R4  # noqa: E402

WS = "lite"
OUT = Path("/shared/data03/bcheng/lite_r4/valpm7_pred")
ROLE = "valpm7"
PLAN = "docs/preregistration/lite_round4_amendment.md §24.3-24.4 (draft); lead message 2026-12-15"


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def look_module():
    """The pinned TF25 look script, imported unchanged. Its import-time environment rule would hide the GPU for any
    sub-command other than its own; the caller's CUDA_VISIBLE_DEVICES and the 4-thread rule are restored after."""
    keep = {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                           "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
    spec = importlib.util.spec_from_file_location("lite_tf25_look_pinned",
                                                  paths.REPO_ROOT / "scripts" / "eval" / "lite_tf25_look.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for k, v in keep.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    return mod


def codepin() -> tuple[Path, str]:
    fs = sorted(R4.PREREG.glob("lite_r4_codepin_*.json"))
    rec = json.loads(fs[-1].read_text())
    bad = [f for f, h in rec["files"].items()
           if R4.sha256_file(f if f.startswith("/") else paths.REPO_ROOT / f) != h]
    if bad:
        raise SystemExit(f"{len(bad)} file(s) differ from {fs[-1].name}: {bad[:5]}")
    if "scripts/eval/lite_r4_valpm7.py" not in rec["files"]:
        raise SystemExit(f"{fs[-1].name} does not pin this script: register a new code pin first")
    return fs[-1], R4.sha256_file(fs[-1])


def valpm7_rows() -> pd.DataFrame:
    """VAL-PM7 rows in the v2 frame. The label table is read with a row filter on the VAL-PM7 chip ids, so no other
    row's values are materialised. ``water_body`` = ``national2b_wb`` (the unit of lock 03)."""
    import pyarrow.parquet as pq

    from sentinel.models.litev2 import rows as RW

    dev = R4.load_dev_analogue()
    ids = sorted(dev["naip_chip_id"].astype(str))
    lab = pq.read_table(R4.labels_path(), filters=[("naip_chip_id", "in", ids)]).to_pandas()
    if len(lab) != len(ids) or set(lab["naip_chip_id"].astype(str)) != set(ids):
        raise SystemExit("VAL-PM7 rows do not match the locked dev analogue")
    lab["naip_chip_id"] = lab["naip_chip_id"].astype(str)
    lab["role"] = ROLE
    lab["uid"] = lab["naip_chip_id"]
    lab["track"] = "national"
    lab["water_body"] = lab["national2b_wb"]
    lab["dt_label_days"] = (pd.to_datetime(lab["sample_date"]) - pd.to_datetime(lab["naip_date"])).dt.days.astype(float)
    rows = RW._finish(lab)
    R4.assert_disjoint(rows[["naip_chip_id", "site_id", "lat", "lon"]], "VAL-PM7 rows")
    return rows


def cmd_predict(_a) -> None:
    import torch

    pin, pin_sha = codepin()
    if not torch.cuda.is_available() or len(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")) != 1 \
            or os.environ.get("CUDA_VISIBLE_DEVICES") == "2":
        raise SystemExit("dev-predict needs exactly one GPU (never GPU 2) from the lock helper")
    LOOK = look_module()
    from sentinel.models.lite import data as D
    from sentinel.models.litev2 import harness as H

    OUT.mkdir(parents=True, exist_ok=True)
    cfg = {"code_pin_sha256": pin_sha, "rows": "VAL-PM7 (dev_valpm7_03)", "device": "cuda", "threads": 4}
    with TrainingRun(WS, "lite_r4/valpm7_predict", config=cfg, plan_ref=PLAN, artifacts_dir=str(OUT)) as run:
        t0 = time.time()
        rows = valpm7_rows()
        chips = np.asarray(D.load_chips(rows["naip_chip_id"].tolist()))
        feats = H.feature_store(rows, "valpm7_03", chips)
        fs = LOOK.frozen_scripts()
        os.environ["OMP_NUM_THREADS"] = "4"
        torch.set_num_threads(4)
        base = LOOK.base_inputs(fs)
        pre = LOOK.refit_pass(fs, base, log=log)
        log(f"pre refit done ({time.time() - t0:.0f} s)")
        info = LOOK.predict_rows(fs, base, pre, rows, chips, feats, OUT, "cuda", log)
        files = sorted(OUT.glob("*.parquet"))
        man = {f.name: R4.sha256_file(f) for f in files}
        (OUT / "SHA256SUMS.json").write_text(json.dumps(man, indent=1))
        row = log_result(workstream=WS, experiment="lite_r4/valpm7_predict", model="valpm7_prediction_pass",
                         metric="n_prediction_files", value=float(len(files)), n=int(len(rows)),
                         split="VAL-PM7 (development; dev_valpm7_03)", artifacts=[str(OUT / "SHA256SUMS.json")],
                         notes="Round-4 development prediction pass on VAL-PM7 with the pinned TF25 look functions; "
                               "no score is computed here (G3/B4 wait for the stamp of entry 24)",
                         extra={**{k: v for k, v in info.items() if k != "post_claim"}, "post_claim_check":
                                info.get("post_claim"), "code_pin": pin.name, "code_pin_sha256": pin_sha,
                                "pre_review": True, "seconds": round(time.time() - t0)})
        run.metric("n_files", len(files))
        log(json.dumps({"row": row["id"], "files": len(files), "seconds": round(time.time() - t0)}))


def cmd_score(a) -> None:
    from sentinel.core.registry import read_registry

    ok = [r for r in read_registry() if r.get("id") == a.stamp_row and r.get("workstream") == "lite"
          and "round4" in json.dumps(r).lower() and "stamp" in json.dumps(r).lower()]
    if not ok:
        raise SystemExit(f"no lead stamp row {a.stamp_row!r} of entry 24 found: G3/B4 are computed under stamped "
                         "rules only (lead message 2026-12-15)")
    raise SystemExit("dev-score is written against the stamped text of entry 24 after the stamp; not before")


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dev-predict").set_defaults(fn=cmd_predict)
    s = sub.add_parser("dev-score")
    s.add_argument("--stamp-row", required=True)
    s.set_defaults(fn=cmd_score)
    a = ap.parse_args()
    a.fn(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
