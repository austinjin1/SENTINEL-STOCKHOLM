# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""WaterMAE parity control in its STAMPED form (entry 23 §23.5): a GBM on the 16 principal components of the
self-supervised embedding only. CPU only (lead message of 2026-12-08: CPU, nice 10, 4 threads).

    nice -n 10 python -B scripts/train/lite_r3dec_wmae_pc16.py        # CPU only; start only while load5 < 60

**What it fits.**
- The S6 model set (`tabular.fit_parity`, frozen `GBM_PARAMS` with `n_jobs` 4, seeds 0–2) on the 16 principal
  components only. The pooled turbidity model also gets the unit indicators, as every S6-family model does.
- The PCA is fitted on the national-2b training rows only (`tabular.pca_fit`).
- The embedding is the one `stage_eval` of `lite_r3dec_wmae.py` computes: the centre-window-pooled decoder output of
  the self-supervised student `wmae_student.pt`. Here it is computed on the CPU in float32. The registered 98-feature
  version used the same code on GPU 9 (float32, no autocast).

**Consistency check (not a gate).** The 98-feature version (`tabular.fit_predict_stacked`, D23-8) is refitted on the
CPU embedding and compared with its registered rows (tolerance 0.01). It shows whether the CPU and GPU embeddings
give the same scores, so that the two forms can be compared directly. The check is one row of its own experiment; it
adds no validation row for any model.

Rows: `lite_r3dec/val_national` and `lite_r3dec/val_p2`, model `r3dec_wmae_gbm_on_ssl_pc16`; the check in
`lite_r3dec/wmae_parity_cpu_check`. Every row carries `extra.pre_review = true` and the code-pin sha256 (P3-1).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"                         # lead CPU rule of 2026-12-07
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # CPU job: no GPU is visible to this process

import importlib.util  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sentinel.models.lite import runner as R  # noqa: E402

R.cpu_threads(4)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.core.registry import log_result, read_registry  # noqa: E402
from sentinel.models.lite import baselines as B  # noqa: E402
from sentinel.models.litev2 import anchor_store as AS  # noqa: E402
from sentinel.models.litev2 import fit as FT  # noqa: E402
from sentinel.models.litev2 import harness as H  # noqa: E402
from sentinel.models.litev2 import labels2b as L  # noqa: E402
from sentinel.models.litev2 import r3dec as X  # noqa: E402
from sentinel.models.litev2 import rows as RW  # noqa: E402
from sentinel.models.litev2 import stamp  # noqa: E402
from sentinel.models.litev2 import tabular as T  # noqa: E402
from sentinel.models.litev2 import wmae as W  # noqa: E402

MODEL = "r3dec_wmae_gbm_on_ssl_pc16"
REG98 = "r3dec_wmae_gbm_on_ssl_embedding"        # the registered 98-feature version (D23-8)
TOL = 0.01
RUN = paths.run_dir("lite", "r3dec_wmae_pc16")
ROLE = ("parity control, STAMPED form of entry 23 §23.5: S6 model set on the 16 principal components of the "
        "self-supervised embedding only (no parity features); PCA on training rows; CPU embedding")
NOTES = ("SENTINEL-Lite project Round 3 (entry 23 §23.5), DESCRIPTIVE (L1): WaterMAE parity control in the stamped "
         "form, a GBM on the 16 SSL principal components only; reported beside the 98-feature version (D23-8). "
         "Pre-review.")


def wmae_script():
    """The pinned WaterMAE script, imported unchanged (``cfg_wmae``, ``ssl_student``)."""
    spec = importlib.util.spec_from_file_location(
        "lite_r3dec_wmae_pinned", paths.REPO_ROOT / "scripts" / "train" / "lite_r3dec_wmae.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@torch.no_grad()
def embed_cpu(state: dict, tens: FT.Tensors, batch: int = 64) -> np.ndarray:
    """``lite_r3dec_wmae.embed`` on the CPU: centre-window-pooled decoder output (48) of the SSL image branch."""
    m = W.WaterMAE(None)
    m.student.load_state_dict(state, strict=True)
    m = m.eval()
    out = []
    for i in range(0, tens.n, batch):
        dn = tens.dn[i:i + batch].float()
        top = m.features(m.normalise(dn)).float()
        out.append((top * tens.pool_w[i:i + batch].unsqueeze(1)).sum((2, 3)).numpy())
    return np.concatenate(out)


def registered(model: str) -> dict:
    """{(block, target): (value, row id, n rows)} of ``model`` in the lite_r3dec validation experiments."""
    inv = {v: k for k, v in X.EXPERIMENT.items()}
    out = {}
    for r in read_registry():
        if r.get("experiment") in inv and r.get("model") == model:
            out.setdefault((inv[r["experiment"]], r.get("target")), []).append(
                (r["timestamp"], float(r["value"]), r["id"]))
    return {k: sorted(v)[-1][1:] + (len(v),) for k, v in out.items()}


def log_scores(block, scores, extra, artifacts) -> list[str]:
    ids = []
    for t, sc in scores.items():
        if not np.isfinite(sc.get("value", np.nan)):
            continue
        sec = {k: v for k, v in sc.items() if k not in ("value", "ci_low", "ci_high")}
        ids.append(log_result(workstream=X.WS, experiment=X.EXPERIMENT[block], model=MODEL, metric=sc["primary"],
                              value=sc["value"], split="val", n=sc["n"], ci_low=sc["ci_low"], ci_high=sc["ci_high"],
                              ci_method=f"cluster bootstrap over water bodies (B=2000, {sc['n_groups']} groups)",
                              target=t, artifacts=[str(a) for a in artifacts], notes=NOTES,
                              extra={"secondary": sec, "block": block, "label_version": L.VERSION, **extra})["id"])
    return ids


def main() -> int:
    stamp.require_stamp("lite_r3dec wmae parity control, stamped form (validation blocks)")
    pin, pin_sha = X.current_codepin()
    X.verify_codepin(pin)
    if torch.cuda.is_available():
        raise SystemExit("CPU job: a GPU is visible")
    B.GBM_PARAMS["n_jobs"] = 4        # in-process: every NEW fit at 4 threads (lead rule); frozen value 6
    WM = wmae_script()
    cfg = WM.cfg_wmae()
    state, ssl_sha = WM.ssl_student()
    reg98 = registered(REG98)
    threads = {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                              "NUMEXPR_NUM_THREADS")}
    threads["torch"] = torch.get_num_threads()
    rcfg = {"form": "stamped §23.5: GBM on the 16 SSL principal components only", "device": "cpu",
            "threads": threads, "gbm_n_jobs": B.GBM_PARAMS["n_jobs"], "ssl_student_sha256": ssl_sha,
            "n_pcs": T.STACK_PCS, "seeds": list(T.SEEDS), "code_pin_sha256": pin_sha}
    with R.training_run("lite_r3dec/wmae_pc16", rcfg, RUN) as run:
        log = lambda m: (print(m, flush=True), run.note(m))[0]  # noqa: E731
        t0 = time.time()
        tr = RW.train_rows()
        ftr = H.feature_store(tr, "train", None)
        ttens = FT.build_tensors(tr, RW.chips(tr, cache_name="v2train"), ftr["sc"],
                                 AS.load_table("train", tr["uid"])[list(L.TARGETS)].reset_index(drop=True),
                                 cfg["targets"], reduced=False, with_set=False)
        Etr = embed_cpu(state, ttens)
        del ttens
        log(f"training embedding {Etr.shape} ({time.time() - t0:.0f} s)")
        pca = T.pca_fit(Etr)
        Ytr = tr[list(RW.Y_COLS)].reset_index(drop=True)
        m16 = T.fit_parity(T.pca_apply(pca, Etr), Ytr, None, seeds=T.SEEDS)
        log(f"16-PC GBM fitted ({time.time() - t0:.0f} s); n_fit {m16['n_fit']}")
        summary = {"model": MODEL, "role": ROLE, "ssl_student_sha256": ssl_sha, "code_pin": Path(pin).name,
                   "code_pin_sha256": pin_sha, "threads": threads, "gbm_n_jobs": B.GBM_PARAMS["n_jobs"],
                   "blocks": {}, "check": {"tolerance": TOL, "table": []}}
        worst = 0.0
        for b in RW.EVAL_BLOCKS:
            ev = RW.eval_rows(b)
            fev = H.feature_store(ev, b, None)
            anchors = AS.load_table(b, ev["uid"])[list(L.TARGETS)].reset_index(drop=True)
            tens = FT.build_tensors(ev, RW.chips(ev, cache_name="v2val" if b == "national_val" else None), fev["sc"],
                                    anchors[list(cfg["targets"])], cfg["targets"], reduced=False, with_set=False)
            Eev = embed_cpu(state, tens)
            p16 = T.parity_predictions(m16, T.pca_apply(pca, Eev))
            f = RUN / f"pred_{b}_{MODEL}.parquet"
            H.save_predictions(f, ev, p16, None)
            s16 = H.score_block(b, ev, p16, None)
            p98, _ = T.fit_predict_stacked(ftr["X"], tr[list(RW.Y_COLS)], Etr, fev["X"], Eev)
            s98 = H.score_block(b, ev, p98, None)
            for t, sc in s98.items():
                key = (b, t)
                if key not in reg98 or not np.isfinite(sc.get("value", np.nan)):
                    continue
                val, rid, nrows = reg98[key]
                d = float(sc["value"]) - val
                summary["check"]["table"].append({"block": b, "target": t, "metric": sc["primary"],
                                                  "refit_cpu": float(sc["value"]), "registered": val, "row": rid,
                                                  "n_registered_rows": nrows, "diff": d,
                                                  "within_tol": bool(abs(d) <= TOL)})
                worst = max(worst, abs(d))
            beside = {t: reg98[(b, t)][1] for t in s16 if (b, t) in reg98}
            ids = log_scores(b, s16, {**X.pre_review_extra(pin, pin_sha), "role": ROLE, "device": "cpu",
                                      "gbm_n_jobs": B.GBM_PARAMS["n_jobs"], "n_pcs": T.STACK_PCS,
                                      "ssl_student_sha256": ssl_sha, "rows_98_feature_version": beside},
                             [f])
            summary["blocks"][b] = {"pc16": s16, "registry_rows": ids,
                                    "registered_98_feature_rows": beside}
            for t, sc in s16.items():
                run.metric(f"{b}/{t}", sc["value"])
            log(f"{b}: 16 PCs {({t: round(v['value'], 3) for t, v in s16.items()})}; 98-feature CPU refit "
                f"{({t: round(v['value'], 3) for t, v in s98.items()})} ({time.time() - t0:.0f} s)")
        passed = bool(summary["check"]["table"]) and all(r["within_tol"] for r in summary["check"]["table"])
        summary["check"].update({"pass": passed, "max_abs_diff": worst, "n_cells": len(summary["check"]["table"])})
        fs = RUN / "summary.json"
        R.write_json(fs, summary)
        row = log_result(workstream=X.WS, experiment="lite_r3dec/wmae_parity_cpu_check",
                         model="r3dec_wmae_gbm_on_ssl_embedding_cpu_refit", metric="max_abs_primary_diff_vs_registered",
                         value=float(worst), split="val", n=len(summary["check"]["table"]), artifacts=[str(fs)],
                         notes="Consistency check, not a gate: the 98-feature parity control refitted on the CPU "
                               "embedding against its registered rows (GPU embedding); tolerance 0.01.",
                         extra={**X.pre_review_extra(pin, pin_sha), "pass": passed, "tolerance": TOL,
                                "table": summary["check"]["table"], "device": "cpu",
                                "gbm_n_jobs": B.GBM_PARAMS["n_jobs"]})
        summary["check"]["row"] = row["id"]
        R.write_json(fs, summary)
        log(f"check: 98-feature CPU refit vs registered, max |diff| {worst:.6f} over "
            f"{len(summary['check']['table'])} cells, pass={passed}; row {row['id']}")
        log(f"pc16 rows: {[i for v in summary['blocks'].values() for i in v['registry_rows']]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
