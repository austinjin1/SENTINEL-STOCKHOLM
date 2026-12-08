# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""L3 comparator refit-reproduction (entry 23 §23.7 "Refit for TF25"; lead ruling L3).

    nice -n 10 python -B scripts/train/lite_r3dec_refit_check.py      # CPU only; start only while load5 < 60

**Lead exception of 2026-12-08.** This one job runs at the ORIGINAL 6 threads. A reproduction must use the
recorded configuration, and LightGBM's floating-point sums depend on the thread count.
- The original run is `scripts/train/litev2_comparators.py --group tabular`, run 2026-11-11, directory
  `litev2_comparators_tabular_20261111-130735`. It called `runner.cpu_threads(6)`, and every GBM used the frozen
  `baselines.GBM_PARAMS` with `n_jobs=6`.
- This script forces the four thread variables to 6, calls `cpu_threads(6)`, asserts `GBM_PARAMS['n_jobs'] == 6`,
  and records both.

**What it does.**
- Refits the tabular comparator group with the frozen `tabular_group` of the original script (imported unchanged):
  S1–S5 and every P1 form; S6 as the registered anchor artefact; S7, S8, S9, P2a and P2b.
- Uses the pinned national-2b training rows, the registered anchor artefact and the cached teacher table.
- Scores national validation and `val_p2` with the frozen scorer.
- Compares every (comparator, target) score with its registered row.

**Pass rule (L3):** |refit − registered| ≤ 0.01 on the primary metric for every target of S1–S5 and S7–S9 on both
blocks. P1, P2a/b and S6 are reported too. S10 (TabPFN; the original was a GPU fit) is not in this CPU job.

**If it fails, nothing is changed to make it pass. The failure is reported to the lead.**
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "6"                         # forced: the original fit's configuration (lead exception)

import importlib.util  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sentinel.models.lite import runner as R  # noqa: E402

R.cpu_threads(6)

import numpy as np  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.core.registry import log_result, read_registry  # noqa: E402
from sentinel.models.lite import baselines as B  # noqa: E402
from sentinel.models.litev2 import anchor_store as AS  # noqa: E402
from sentinel.models.litev2 import harness as H  # noqa: E402
from sentinel.models.litev2 import r3dec as X  # noqa: E402
from sentinel.models.litev2 import rows as RW  # noqa: E402
from sentinel.models.litev2 import stamp  # noqa: E402

REQUIRED = ("S1_train_median", "S2_loc_knn", "S3_loc_season_gbm", "S4_gbm_rgbn", "S5_gbm_ctx", "S7_gbm_parity_unit",
            "S8_gbm_parity_mt", "S9_gbm_parity_aft")
TOL = 0.01
ORIGINAL = {"script": "scripts/train/litev2_comparators.py --group tabular",
            "run_dir": "litev2_comparators_tabular_20261111-130735", "cpu_threads": 6, "gbm_n_jobs": 6}


def load_comparators_module():
    spec = importlib.util.spec_from_file_location(
        "litev2_comparators_frozen", paths.REPO_ROOT / "scripts" / "train" / "litev2_comparators.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def registered_values() -> dict:
    """{(block, model, target, metric): (value, row id)} of the round-v2 comparator rows (latest per key)."""
    out = {}
    inv = {v: k for k, v in H.EXPERIMENT.items()}
    for r in read_registry():
        if r.get("experiment") in inv and str(r.get("model", "")).startswith("litev2_"):
            k = (inv[r["experiment"]], r["model"][len("litev2_"):], r.get("target"), r.get("metric"))
            out.setdefault(k, []).append((r["timestamp"], float(r["value"]), r["id"]))
    return {k: sorted(v)[-1][1:] + (len(v),) for k, v in out.items()}


def main() -> int:
    stamp.require_stamp("lite_r3dec refit check (validation blocks)")
    pin, pin_sha = X.current_codepin()
    X.verify_codepin(pin)
    threads = {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                              "NUMEXPR_NUM_THREADS")}
    import torch
    threads["torch"] = torch.get_num_threads()
    if B.GBM_PARAMS.get("n_jobs") != ORIGINAL["gbm_n_jobs"] or any(threads[v] != "6" for v in threads if v != "torch"):
        raise SystemExit(f"thread configuration differs from the original fit: {threads}, n_jobs {B.GBM_PARAMS.get('n_jobs')}")
    C = load_comparators_module()
    run_dir = paths.run_dir("lite", "r3dec_refit_check")
    reg = registered_values()
    with R.training_run("lite_r3dec/refit_check", {"threads": threads, "gbm_n_jobs": B.GBM_PARAMS["n_jobs"],
                        "original": ORIGINAL, "code_pin_sha256": pin_sha}, run_dir) as run:
        log = lambda m: (print(m, flush=True), run.note(m))[0]  # noqa: E731
        t0 = time.time()
        tr = RW.train_rows()
        ftr = H.feature_store(tr, "train", None)
        teacher, tinfo = H.teacher_table(tr)
        anc = AS.first_stage(tr)
        log(f"anchor artefact sha256 {anc['info']['anchor_sha256']}")
        table, worst = [], 0.0
        for b in RW.EVAL_BLOCKS:
            ev = RW.eval_rows(b)
            fev = H.feature_store(ev, b, None)
            a_ev = AS.eval_anchors(b, ev["uid"], fev["X"])
            preds, _info, _ = C.tabular_group(tr, ftr, ev, fev, teacher, log, anc, a_ev)
            for name, p in sorted(preds.items()):
                for t, sc in H.score_block(b, ev, p).items():
                    key = (b, name, t, sc["primary"])
                    if key not in reg:
                        table.append({"block": b, "comparator": name, "target": t, "refit": sc["value"],
                                      "registered": None, "note": "no registered row"})
                        continue
                    val, rid, nrows = reg[key]
                    d = float(sc["value"]) - val
                    rec = {"block": b, "comparator": name, "target": t, "metric": sc["primary"],
                           "refit": float(sc["value"]), "registered": val, "row": rid, "n_registered_rows": nrows,
                           "diff": d, "required": name in REQUIRED, "within_tol": bool(abs(d) <= TOL)}
                    table.append(rec)
                    if name in REQUIRED and np.isfinite(d):
                        worst = max(worst, abs(d))
            log(f"block {b} done ({time.time() - t0:.0f} s)")
        req = [r for r in table if r.get("required")]
        passed = bool(req) and all(r["within_tol"] for r in req)
        out = {"pass": passed, "tolerance": TOL, "max_abs_diff_required": worst, "n_required": len(req),
               "n_required_within_tol": sum(r["within_tol"] for r in req), "threads": threads,
               "gbm_n_jobs": B.GBM_PARAMS["n_jobs"], "original": ORIGINAL, "threads_match_original": True,
               "s10_tabpfn": "not in this CPU job (the original S10 was a GPU fit)", "table": table,
               "seconds": round(time.time() - t0)}
        f = run_dir / "refit_check.json"
        f.write_text(json.dumps(out, indent=1, default=str))
        row = log_result(workstream=X.WS, experiment="lite_r3dec/refit_check", model="tabular_group_refit",
                         metric="max_abs_mdsa_diff_required", value=float(worst), split="val",
                         n=len(req), artifacts=[str(f)],
                         notes="L3 refit-reproduction of the tabular comparators at the original 6 threads (lead "
                               "exception 2026-12-08); pass iff |refit - registered| <= 0.01 for S1-S5, S7-S9.",
                         extra={**X.pre_review_extra(pin, pin_sha), "pass": passed, "threads": threads,
                                "gbm_n_jobs": B.GBM_PARAMS["n_jobs"], "original": ORIGINAL,
                                "n_required": len(req), "n_required_within_tol": out["n_required_within_tol"]})
        run.metric("max_abs_diff_required", worst)
        log(f"refit check: pass={passed}, max |diff| {worst:.6f} over {len(req)} required cells; row {row['id']}")
    return 0 if passed else 3


if __name__ == "__main__":
    raise SystemExit(main())
