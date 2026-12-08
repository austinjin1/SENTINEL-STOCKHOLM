# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""SENTINEL-Lite project Round 3 (entry 23, stamp row fd1847aa7d3f): descriptive development work (lead ruling L2).

    python -B scripts/train/lite_r3dec_train.py anchors                       # CPU: nested S8 anchors (cf_mt)
    G="python -m sentinel.core.gpu --min-free-mb 8000"
    SENTINEL_GPUS=9 $G --name r3dec_cf_mt_s0 -- python -B scripts/train/lite_r3dec_train.py fit --seeds 0
    SENTINEL_GPUS=9 $G --name r3dec_cf_mt_eval -- python -B scripts/train/lite_r3dec_train.py eval
    python -B scripts/train/lite_r3dec_train.py perseed --arm context_free    # CPU: per-seed rows (§23.9)

Rules:
- Every stage first verifies the newest code-pin entry (``docs/preregistration/lite_r3dec_codepin_NN.json``): every
  pinned file must still match its sha256.
- Every registry row carries ``extra.pre_review = true`` and the code-pin sha256 (part 3, P3-1).
- Rows go to ``lite_r3dec/*`` experiments only, never to the round-v2 experiments. They are validation and training
  rows only.
- No TF25 row is loaded here: the TF25 look is a separate, sealed procedure (ruling L3).
- Nothing here selects, freezes or claims (P3-1 step 5).
"""

from __future__ import annotations

import argparse
import json
import signal
import time
from pathlib import Path

from sentinel.models.lite import runner as R

R.cpu_threads(4)                               # lead CPU rule of 2026-12-07 (pin 04): 4 threads

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.core.registry import log_result  # noqa: E402
from sentinel.models.litev2 import fit as FT  # noqa: E402
from sentinel.models.litev2 import harness as H  # noqa: E402
from sentinel.models.litev2 import labels2b as L  # noqa: E402
from sentinel.models.litev2 import launch as LA  # noqa: E402
from sentinel.models.litev2 import nets as NN  # noqa: E402
from sentinel.models.litev2 import r3dec as X  # noqa: E402
from sentinel.models.litev2 import rows as RW  # noqa: E402
from sentinel.models.litev2 import stamp  # noqa: E402

ARM = "r3dec_cf_mt"
BASE_ARM = "context_free"
RUN_DIR = paths.run_dir("lite", ARM)
TRAIN_CACHE, VAL_CACHE = "v2train", "v2val"
SEED_BUDGET_H, EVAL_BUDGET_H = 0.75, 0.5
NOTES = ("SENTINEL-Lite project Round 3 (entry 23), DESCRIPTIVE development (ruling L1/L2): the context_free network "
         "and configuration with the S8 multi-target anchor cross-fitted by a nested split. Pre-review (P3-1).")


def cfg_cf_mt() -> dict:
    cfg = FT.arm_config(BASE_ARM)                    # every value as context_free (KD 0, no context, BASE_CFG)
    cfg["arm"] = ARM
    cfg["anchor"] = "S8 GBM-parity-MT, nested cross-fit (r3dec.s8_nested)"
    return cfg


def budget(hours: float) -> None:
    def stop(*_):
        raise TimeoutError(f"job budget of {hours} h reached")
    signal.signal(signal.SIGALRM, stop)
    signal.alarm(int(hours * 3600))


def require_one_gpu() -> None:
    import os
    v = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not v or "," in v:
        raise SystemExit("run through the lock helper (sentinel.core.gpu): CUDA_VISIBLE_DEVICES must name one GPU")


# --------------------------------------------------------------------------- stages
def stage_anchors(_a, pin, pin_sha) -> None:
    if (RUN_DIR / "anchors_sha256.json").exists():
        raise SystemExit("the cf_mt anchor tables exist; they are written once")
    with R.training_run("lite_r3dec/cf_mt_anchors", {**cfg_cf_mt(), "code_pin_sha256": pin_sha}, RUN_DIR) as run:
        tr = RW.train_rows()
        ftr = H.feature_store(tr, "train", None)
        teacher, tinfo = H.teacher_table(tr)
        evs = {b: RW.eval_rows(b) for b in RW.EVAL_BLOCKS}
        fev = {b: H.feature_store(evs[b], b, None)["X"] for b in RW.EVAL_BLOCKS}
        t0 = time.time()
        out = X.s8_nested(tr, ftr["X"], teacher, fev, log=lambda m: (print(m, flush=True), run.note(m)))
        shas = X.write_anchor_tables(RUN_DIR, out, {"train": tr["uid"], **{b: evs[b]["uid"] for b in evs}})
        R.write_json(RUN_DIR / "anchors_info.json", {**out["info"], "teacher": tinfo, "seconds": round(time.time() - t0)})
        row = log_result(workstream=X.WS, experiment="lite_r3dec/cf_mt_anchor_tables", model=ARM + "_anchor",
                         metric="n_train_rows", value=float(len(tr)), split="train", n=int(len(tr)),
                         artifacts=[str(RUN_DIR / f) for f in shas], notes=NOTES,
                         extra={**X.pre_review_extra(pin, pin_sha), "anchor_sha256": shas, "info": out["info"]})
        run.note(f"registry row {row['id']}")
        print("anchor tables", shas, "row", row["id"], flush=True)


def stage_fit(a, pin, pin_sha) -> None:
    require_one_gpu()
    budget(SEED_BUDGET_H * len(a.seeds))
    cfg = cfg_cf_mt()
    todo = [s for s in a.seeds if not (RUN_DIR / f"model_seed{s}.pt").exists()]
    if not todo:
        print("every requested seed has a checkpoint; nothing is trained again")
        return
    with R.training_run("lite_r3dec/cf_mt_fit", {**cfg, "seeds": todo, "code_pin_sha256": pin_sha}, RUN_DIR) as run:
        log = lambda m: (print(m, flush=True), run.note(m))[0]  # noqa: E731
        tr = RW.train_rows()
        ftr = H.feature_store(tr, "train", None)
        chips = RW.chips(tr, cache_name=TRAIN_CACHE)
        anchors = X.load_anchor_table(RUN_DIR, "train", tr["uid"])
        tens = FT.build_tensors(tr, chips, ftr["sc"], anchors, cfg["targets"], reduced=False, with_set=False)
        for s in todo:
            t0 = time.time()
            lead = torch.load(LA.init_checkpoint(True, s), map_location="cpu", weights_only=True)["state_dict"]
            model, hist, info = FT.train(cfg, tens, seed=s, device="cuda", leader_state=lead,
                                         log=lambda m, s=s: log(f"seed {s} {m}"))
            ck = RUN_DIR / f"model_seed{s}.pt"
            if ck.exists():
                raise RuntimeError(f"{ck} appeared during training; not overwritten")
            torch.save({"state_dict": model.state_dict(), "cfg": cfg, "seed": s, "hist": hist, "info": info,
                        "init_run": LA.init_run_dir(True).name, "label_version": L.VERSION,
                        "code_pin_sha256": pin_sha}, ck)
            ev = info.get("loss_events", [])           # recorded by FT.train (fit.py:514); fix of pin 03
            row = log_result(workstream=X.WS, experiment="lite_r3dec/fit", model=ARM, metric="train_loss_final",
                             value=float(hist[-1]["loss"]), split="train", n=int(len(tr)),
                             config=R.public_config(cfg), artifacts=[str(ck)], notes=NOTES,
                             extra={**X.pre_review_extra(pin, pin_sha), "seed": s, "epochs": cfg["epochs"],
                                    "seconds": round(time.time() - t0, 1), "loss_events": ev,
                                    "n_parameters": NN.count_parameters(model), "checkpoint_sha256": X.sha256_file(ck),
                                    "init_run": LA.init_run_dir(True).name})
            run.metric(f"seed{s}/train_loss", hist[-1]["loss"])
            log(f"seed {s} done in {time.time() - t0:.0f} s; registry row {row['id']}")
            del model
            torch.cuda.empty_cache()


def _log_scores(block, model_name, scores, *, cfg, artifacts, extra, experiment) -> list[str]:
    ids = []
    for t, sc in scores.items():
        if not np.isfinite(sc.get("value", np.nan)):
            continue
        sec = {k: v for k, v in sc.items() if k not in ("value", "ci_low", "ci_high")}
        r = log_result(workstream=X.WS, experiment=experiment, model=model_name, metric=sc["primary"],
                       value=sc["value"], split="val", n=sc["n"], ci_low=sc["ci_low"], ci_high=sc["ci_high"],
                       ci_method=f"cluster bootstrap over water bodies (B=2000, {sc['n_groups']} groups)",
                       target=t, config=R.public_config(cfg), artifacts=[str(x) for x in artifacts], notes=NOTES,
                       extra={"secondary": sec, "block": block, "label_version": L.VERSION, **extra})
        ids.append(r["id"])
    return ids


def stage_eval(a, pin, pin_sha) -> None:
    require_one_gpu()
    budget(EVAL_BUDGET_H)
    cfg = cfg_cf_mt()
    cks = [RUN_DIR / f"model_seed{s}.pt" for s in (0, 1, 2)]
    if [c for c in cks if not c.is_file()]:
        raise SystemExit("evaluation needs all three seeds")
    if (RUN_DIR / "summary.json").exists():
        raise SystemExit("cf_mt was evaluated already; it is evaluated once")
    with R.training_run("lite_r3dec/cf_mt_eval", {**cfg, "code_pin_sha256": pin_sha}, RUN_DIR) as run:
        summary = {"arm": ARM, "blocks": {}, "code_pin_sha256": pin_sha}
        for b in RW.EVAL_BLOCKS:
            ev = RW.eval_rows(b)
            fev = H.feature_store(ev, b, None)
            chips = RW.chips(ev, cache_name=VAL_CACHE if b == "national_val" else None)
            anchors = X.load_anchor_table(RUN_DIR, b, ev["uid"])
            tens = FT.build_tensors(ev, chips, fev["sc"], anchors[list(cfg["targets"])], cfg["targets"],
                                    reduced=False, with_set=False)
            mus, sds, per_seed = [], [], {}
            for s, ck in zip((0, 1, 2), cks):
                d = torch.load(ck, map_location="cpu", weights_only=True)
                if d["cfg"]["arm"] != ARM:
                    raise RuntimeError(f"{ck} is not an {ARM} checkpoint")
                model = FT.build_model(cfg)
                model.load_state_dict(d["state_dict"], strict=True)
                p = FT.predict(model.to("cuda").eval(), {**cfg, "amp": False}, tens, device="cuda")
                mus.append(p["mu"])
                sds.append(p["sd"])
                pd_mu, pd_sd = FT.prediction_dict(cfg, p["mu"]), FT.prediction_dict(cfg, p["sd"])
                per_seed[s] = H.score_block(b, ev, pd_mu, pd_sd)
                H.save_predictions(RUN_DIR / f"pred_{b}_{ARM}_seed{s}.parquet", ev, pd_mu, pd_sd)
                del model
            mu, sd = FT.ensemble(mus, sds)
            preds, sig = FT.prediction_dict(cfg, mu), FT.prediction_dict(cfg, sd)
            f = RUN_DIR / f"pred_{b}_{ARM}.parquet"
            H.save_predictions(f, ev, preds, sig)
            scores = H.score_block(b, ev, preds, sig)
            anc_scores = H.score_block(b, ev, {t: anchors[t].to_numpy(float) for t in L.TARGETS}, None)
            base = {**X.pre_review_extra(pin, pin_sha), "seeds": [0, 1, 2],
                    "ensemble": "mean mu; var = mean var + var of mu", "precision": "fp32",
                    "per_seed": {f"seed{s}": {t: v["value"] for t, v in sc.items()} for s, sc in per_seed.items()},
                    "per_seed_mean": {t: float(np.mean([per_seed[s][t]["value"] for s in per_seed
                                                        if t in per_seed[s]])) for t in scores}}
            ids = _log_scores(b, ARM, scores, cfg=cfg, artifacts=[f, *cks], extra=base, experiment=X.EXPERIMENT[b])
            for s, sc in per_seed.items():
                ids += _log_scores(b, f"{ARM}_seed{s}", sc, cfg=cfg, artifacts=[RUN_DIR / f"pred_{b}_{ARM}_seed{s}.parquet"],
                                   extra={**X.pre_review_extra(pin, pin_sha), "seed": s}, experiment=X.PER_SEED_EXPERIMENT[b])
            ids += _log_scores(b, f"{ARM}_anchor_alone", anc_scores, cfg=cfg,
                               artifacts=[RUN_DIR / f"anchors_{b}.parquet"],
                               extra={**X.pre_review_extra(pin, pin_sha), "role": "anchor alone (descriptive)"},
                               experiment=X.EXPERIMENT[b])
            summary["blocks"][b] = {"ensemble": scores, "per_seed": per_seed, "anchor_alone": anc_scores,
                                    "n_rows": int(len(ev)), "registry_rows": ids}
            for t, sc in scores.items():
                run.metric(f"{b}/{t}/{sc['primary']}", sc["value"])
            print(b, {t: round(sc["value"], 3) for t, sc in scores.items()}, "anchor alone",
                  {t: round(sc["value"], 3) for t, sc in anc_scores.items()}, flush=True)
        R.write_json(RUN_DIR / "summary.json", summary)


def stage_perseed(a, pin, pin_sha) -> None:
    """Per-seed rows of an existing arm from its saved per-seed prediction files (no model is run)."""
    rd = paths.run_dir("lite", f"litev2_{a.arm}")
    done = []
    with R.training_run("lite_r3dec/per_seed_rows", {"arm": a.arm, "code_pin_sha256": pin_sha}, rd) as run:
        for b in RW.EVAL_BLOCKS:
            for s in (0, 1, 2):
                f = rd / f"pred_{b}_{a.arm}_seed{s}.parquet"
                if not f.is_file():
                    raise SystemExit(f"missing {f}")
                sc = X.per_seed_scores(f, b)
                ids = _log_scores(b, f"litev2_{a.arm}_seed{s}", sc, cfg={"arm": a.arm}, artifacts=[f],
                                  extra={**X.pre_review_extra(pin, pin_sha), "seed": s,
                                         "source": "re-scored by the frozen scorer from the saved per-seed "
                                                   "predictions of the existing arm; no model was run",
                                         "pred_file_sha256": X.sha256_file(f)},
                                  experiment=X.PER_SEED_EXPERIMENT[b])
                done += ids
                print(b, a.arm, f"seed{s}", {t: round(v["value"], 4) for t, v in sc.items()}, flush=True)
        run.metric("rows", len(done))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("anchors")
    f = sp.add_parser("fit")
    f.add_argument("--seeds", type=int, nargs="+", default=[0])
    sp.add_parser("eval")
    p = sp.add_parser("perseed")
    p.add_argument("--arm", required=True, choices=["context_free", "anchor_lite", "A1", "A3", "anchor_lite_nokd",
                                                    "A1_nokd", "A4", "A5", "anchor_set"])
    a = ap.parse_args(argv)
    if a.cmd == "fit" and set(a.seeds) - {0, 1, 2}:
        raise SystemExit("seeds are 0, 1 and 2")
    stamp.require_stamp(f"lite_r3dec {a.cmd}")
    pin, pin_sha = X.current_codepin()
    X.verify_codepin(pin)
    {"anchors": stage_anchors, "fit": stage_fit, "eval": stage_eval, "perseed": stage_perseed}[a.cmd](a, pin, pin_sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
