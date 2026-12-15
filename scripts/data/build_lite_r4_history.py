# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""SENTINEL-Lite round 4, C1 HistLite: plan and extract history chips (imagery only; development sites only).

    nice -n 10 python -B scripts/data/build_lite_r4_history.py plan       # requests + G2 coverage (label-free)
    nice -n 10 python -B scripts/data/build_lite_r4_history.py extract [--workers 4] [--max-hours 1.9]

Scope (lead message 2026-12-15): national-2b train/val/val_n and VAL-PM7 sites; FRESH-S is counted for G2 coverage
from the NAIP catalogue alone and never extracted here. ``r4.assert_disjoint`` (FRESH-S lock 03) runs on every
development site table. No WQP row, no label value. Outputs under /shared/data03/bcheng/lite_r4/history.
The extract subcommand stops after ``--max-hours`` (resumable: finished requests are skipped on restart).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import pandas as pd  # noqa: E402

from sentinel.core.registry import log_result  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402
from sentinel.models.litev2 import r4 as R4  # noqa: E402
from sentinel.models.litev2 import r4hist as H  # noqa: E402

WS = "lite"
PLAN = "docs/preregistration/lite_round4_amendment.md §24.8 (draft; lead message 2026-12-15: extractor approved)"


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def codepin() -> tuple[Path, str]:
    fs = sorted((R4.PREREG).glob("lite_r4_codepin_*.json"))
    rec = json.loads(fs[-1].read_text())
    bad = [f for f, h in rec["files"].items()
           if R4.sha256_file(f if f.startswith("/") else R4.paths.REPO_ROOT / f) != h]
    if bad:
        raise SystemExit(f"{len(bad)} file(s) differ from {fs[-1].name}: {bad[:5]}")
    if "sentinel/models/litev2/r4hist.py" not in rec["files"]:
        raise SystemExit(f"{fs[-1].name} does not pin r4hist.py: register a new code pin first")
    return fs[-1], R4.sha256_file(fs[-1])


def cmd_plan(_a) -> None:
    pin, pin_sha = codepin()
    with TrainingRun(WS, "lite_r4/history_plan", config={"code_pin_sha256": pin_sha, "max_cycles": H.MAX_CYCLES,
                                                         "footprint_m": H.FOOTPRINT_M}, plan_ref=PLAN,
                     artifacts_dir=str(H.ROOT)) as run:
        H.ROOT.mkdir(parents=True, exist_ok=True)
        cat, _items = H.load_catalog()
        log(f"catalogue: {len(cat)} items")
        dev = H.dev_chips()
        pairs = H.history_pairs(dev, cat)
        req = pairs.drop_duplicates(["point_key", "item_id"]).copy()
        req["request_key"] = req["point_key"] + "|" + req["item_id"]
        req[["request_key", "item_id", "lon", "lat", "site_id", "point_key"]].to_parquet(H.ROOT / "requests.parquet",
                                                                                          index=False)
        pairs.to_parquet(H.ROOT / "pairs_dev.parquet", index=False)
        keys = R4.read_keys()[["naip_chip_id", "national2b_wb"]]
        dev_u = dev.merge(keys, on="naip_chip_id", how="left")
        cov = {r: H.coverage(dev_u[dev_u["role"].isin(rs)], pairs, "national2b_wb")
               for r, rs in (("train", ["train"]), ("national_val", ["val", "val_n"]), ("valpm7", ["valpm7"]))}
        fr = H.fresh_chips().merge(keys, on="naip_chip_id", how="left")
        cov["fresh_s_label_free"] = H.coverage(fr, H.history_pairs(fr, cat), "national2b_wb")
        g2 = all(cov[k]["unit_share"] >= 0.70 for k in ("national_val", "valpm7", "fresh_s_label_free"))
        rec = {"code_pin": pin.name, "code_pin_sha256": pin_sha, "n_requests": int(len(req)),
               "n_items": int(req["item_id"].nunique()), "n_dev_chips": int(len(dev)),
               "pairs_per_chip": round(len(pairs) / max(len(dev), 1), 3), "coverage": cov, "g2_pass": bool(g2),
               "requests_sha256": R4.sha256_file(H.ROOT / "requests.parquet"),
               "estimated_gb": round(len(req) * 4 * 256 * 256 / 1e9, 2)}
        (H.ROOT / "plan.json").write_text(json.dumps(rec, indent=1))
        row = log_result(workstream=WS, experiment="lite_r4/history_plan", model="r4_histlite_plan",
                         metric="g2_pass", value=float(g2), split="train/val/VAL-PM7 keys; FRESH-S catalogue counts only",
                         n=int(len(req)), artifacts=[str(H.ROOT / "plan.json"), str(H.ROOT / "requests.parquet")],
                         notes="C1 HistLite history plan (imagery only; label-free). G2 is development-only and not "
                               "final before the lead's stamp of entry 24; G2 uses FRESH-S coverage counts "
                               "(test-covariate-informed, label-free).",
                         extra={**rec, "pre_review": True, "label_values_read": False})
        run.metric("n_requests", len(req))
        log(json.dumps({"row": row["id"], **rec}, indent=1))


def cmd_extract(a) -> None:
    pin, pin_sha = codepin()
    req = pd.read_parquet(H.ROOT / "requests.parquet")
    plan = json.loads((H.ROOT / "plan.json").read_text())
    if R4.sha256_file(H.ROOT / "requests.parquet") != plan["requests_sha256"]:
        raise SystemExit("requests.parquet differs from the registered plan")
    R4.assert_disjoint(req[["site_id", "lat", "lon"]], "C1 history requests")
    _cat, items = H.load_catalog()

    with TrainingRun(WS, "lite_r4/history_extract", config={"code_pin_sha256": pin_sha, "workers": a.workers,
                                                            "max_hours": a.max_hours}, plan_ref=PLAN,
                     artifacts_dir=str(H.ROOT)) as run:
        counts = H.extract(req, items, workers=a.workers, log=log, deadline=time.time() + a.max_hours * 3600)
        done = counts.get("deferred", 0) == 0
        run.metric("complete", float(done))
        log(json.dumps({"complete": done, **counts}))
        if done:
            log_result(workstream=WS, experiment="lite_r4/history_extract", model="r4_histlite_chips",
                       metric="n_ok", value=float(counts.get("ok", 0)), split="train/val/VAL-PM7 sites (imagery only)",
                       artifacts=[str(H.ROOT / "store")], notes="C1 HistLite history chips extracted (imagery only)",
                       extra={**counts, "code_pin": pin.name, "code_pin_sha256": pin_sha, "pre_review": True,
                              "label_values_read": False})


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan").set_defaults(fn=cmd_plan)
    e = sub.add_parser("extract")
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--max-hours", type=float, default=1.9)
    e.set_defaults(fn=cmd_extract)
    a = ap.parse_args()
    a.fn(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
