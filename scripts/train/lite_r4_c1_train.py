# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""SENTINEL-Lite round 4, candidate C1 HistLite: development fits (entry 24 §24.8, stamp row ``a3d966ccd489``).

    P=/home/bcheng/miniconda3/envs/sentinel2/bin/python        # the project environment (py3.11 + rasterio)
    nice -n 10 $P -B scripts/train/lite_r4_c1_train.py history --config C1a          # CPU: history medians
    G="$P -B -m sentinel.core.gpu --min-free-mb 8000"
    SENTINEL_GPUS=0 nice -n 10 $G --name lite_r4_c1a_s0 -- $P -B scripts/train/lite_r4_c1_train.py \
        fit --config C1a --seeds 0                                                   # GPU: one seed per segment
    SENTINEL_GPUS=0 nice -n 10 $G --name lite_r4_c1a_eval -- $P -B scripts/train/lite_r4_c1_train.py \
        eval --config C1a                                                            # GPU: dev predictions + scores

Rules this script enforces, not assumes:

* **Stamp condition 6** — a C1 *fit* needs this code's own code pin *and* a passed independent review. ``fit`` and
  ``eval`` refuse until the newest pin lists ``sentinel/models/litev2/r4c1.py`` and this script, and a review record
  ``docs/preregistration/reviews/lite_r4_c1_code_review_*.md`` records PASS. ``history`` (CPU data preparation,
  label-free) does not: it is the extraction's continuation, under the extraction's own pin.
* Every registry row carries ``extra.pre_review = true``, the code-pin sha256 and the stamp row (P3-1).
* **Development only.** Rows are the v2 training rows, ``national_val`` and VAL-PM7. No FRESH-S label is read, no
  test role is loaded, nothing is selected, frozen, claimed or scored on a test block.
* GPU only through ``sentinel.core.gpu``, exactly one card, never GPU 2, segments of at most 2 h. CPU 4 threads.
* Gate **G3** is evaluated by ``scripts/eval/lite_r4_valpm7.py``, never here: this script produces the arm's rows
  and prediction files and nothing else.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.core.registry import log_result  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402
from sentinel.models.litev2 import fit as FT  # noqa: E402
from sentinel.models.litev2 import harness as HR  # noqa: E402
from sentinel.models.litev2 import labels2b as L  # noqa: E402
from sentinel.models.litev2 import launch as LA  # noqa: E402
from sentinel.models.litev2 import nets as NN  # noqa: E402
from sentinel.models.litev2 import r4 as R4  # noqa: E402
from sentinel.models.litev2 import r4c1 as C1  # noqa: E402
from sentinel.models.litev2 import rows as RW  # noqa: E402

WS = "lite"
PLAN = "docs/preregistration/lite_round4_amendment.md §24.8 (entry 24, stamp row a3d966ccd489)"
STAMP_ROW = "a3d966ccd489"
SEEDS = (0, 1, 2)
OWN_FILES = ("sentinel/models/litev2/r4c1.py", "scripts/train/lite_r4_c1_train.py")
REVIEW_GLOB = "reviews/lite_r4_c1_code_review_*.md"
VALPM7_PASS = Path("/shared/data03/bcheng/lite_r4/valpm7_pred/lite_r4_codepin_06")
VALPM7_BLOCK = "valpm7_03"
NOTES = ("SENTINEL-Lite round 4 candidate C1 HistLite (entry 24 §24.8): the site's own earlier NAIP cycles as a "
         "13-channel input to r3dec_cf's network. Development only, pre-review (P3-1); no FRESH-S label, no test "
         "role, no selection and no claim.")


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ------------------------------------------------------------------------------------------ guards
def codepin(*, require_own: bool) -> tuple[Path, str]:
    """The round-4 code pin a run is under: the entry with the **highest registered** ``lite_r4/code_pin`` row, with
    every pinned file still at its sha256.

    Review finding 4.2/4.4: the entry is taken from the registry, not from ``sorted(glob(...))[-1]``, so an
    unregistered or mis-named JSON dropped into ``docs/preregistration`` cannot become the pin of a fit."""
    from sentinel.core.registry import read_registry

    pins = [r for r in read_registry() if r.get("experiment") == "lite_r4/code_pin"]
    if not pins:
        raise SystemExit("no round-4 code pin is registered (lite_r4/code_pin)")
    last = pins[-1]
    f = R4.PREREG / f"{last['model']}.json"
    if not f.is_file():
        raise SystemExit(f"the registered code pin {last['model']} is missing from {R4.PREREG}")
    sha = R4.sha256_file(f)
    want = (last.get("extra") or {}).get("sha256")
    if not want:
        raise SystemExit(f"code-pin row {last['id']} records no extra.sha256, so {f.name} cannot be bound to it "
                         "(review finding R2-8): register the pin again with its hash")
    if sha != want:
        raise SystemExit(f"{f.name} differs from the sha256 registered with row {last['id']}")
    rec = json.loads(f.read_text())
    bad = [p for p, h in rec["files"].items()
           if R4.sha256_file(p if p.startswith("/") else R4.paths.REPO_ROOT / p) != h]
    if bad:
        raise SystemExit(f"{len(bad)} file(s) differ from {f.name}: {bad[:5]}")
    if require_own:
        missing = [p for p in OWN_FILES if p not in rec["files"]]
        if missing:
            raise SystemExit(f"stamp condition 6: {f.name} does not pin {missing}; register the C1 code pin "
                             "before any C1 fit")
    return f, sha


VERDICT_RE = re.compile(r"^VERDICT: (PASS|PASS WITH CONCERNS)$")


def require_review(pin_rec: dict) -> dict:
    """Stamp condition 6: an independent review of the C1 training code, recorded as PASS, **bound to this code**.

    Review finding 4: the gate now (a) requires the verdict as a whole line matching :data:`VERDICT_RE` in the first
    40 lines, so neither "does not pass" nor an honest "fails" is mis-read; (b) requires the record to quote the
    current sha256 of **both** files under review, so a review of earlier code cannot license a later fit; (c) takes
    the newest record by modification time among those that name both hashes, not by file name."""
    own = {p: R4.sha256_file(R4.paths.REPO_ROOT / p) for p in OWN_FILES}
    # newest by modification time (review finding R2-6: by name, an older PASS shadows a newer non-PASS of the
    # same code, because a re-review is written in place or beside the first record)
    recs = sorted(R4.PREREG.glob(REVIEW_GLOB), key=lambda q: q.stat().st_mtime, reverse=True)
    if not recs:
        raise SystemExit(f"stamp condition 6: no C1 code review in docs/preregistration/{REVIEW_GLOB}; a C1 fit "
                         "waits for it")
    problems = []
    for r in recs:
        txt = r.read_text()
        lines = txt.splitlines()[:40]
        verdict = next((ln.strip() for ln in lines if VERDICT_RE.match(ln.strip())), None)
        missing = [p for p, h in own.items() if h not in txt]
        if verdict is None:
            problems.append(f"{r.name}: no 'VERDICT: PASS[ WITH CONCERNS]' line in its first 40 lines")
            continue
        if missing:
            problems.append(f"{r.name}: {verdict} but it does not quote the current sha256 of {missing}")
            continue
        return {"review": r.name, "review_sha256": R4.sha256_file(r), "review_verdict": verdict,
                "reviewed_files_sha256": own, "code_pin": pin_rec.get("entry")}
    raise SystemExit("stamp condition 6 is not met: " + "; ".join(problems))


# Ruling A4 (comparators before a candidate's numbers) is NOT enforced here by calling ``harness.require_gate``:
# its ``COMPARATORS`` list names ``S10_tabpfn``, and the owner's standing instruction is that no TabPFN model is
# reachable from Lite's code path at all (Lite's own no-TabPFN ruling, row e84863dd805e, and its rev1, 646092e919b2,
# already removed S10 and X8 from the look). A4's substance is met for round 4 by §24.5's frozen comparator set and
# the registered pin-06 VAL-PM7 prediction pass (row 751cfcb80613), which produced every G3 comparator's predictions
# before any C1 number exists. Recorded here so the omission reads as a decision, not an oversight (finding 10).
def require_one_gpu() -> str:
    v = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not v or "," in v or v.strip() == "2":
        raise SystemExit(f"run through the lock helper (sentinel.core.gpu): one GPU, never GPU 2 (got {v!r})")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available in this process")
    torch.set_num_threads(4)
    return v


def budget(hours: float):
    """Hard stop of the segment (§24.9: at most 2 h per GPU job)."""
    hours = min(float(hours), LA.JOB_CAP_H)

    def stop(*_):
        raise TimeoutError(f"segment budget of {hours} h reached")

    signal.signal(signal.SIGALRM, stop)
    signal.alarm(int(hours * 3600))
    return hours


def disk_ok() -> dict:
    """§24.9: every write stops if / drops below 65 GB. Large outputs go to /shared/data03."""
    import shutil

    free_root = shutil.disk_usage("/").free / 2 ** 30
    free_shared = shutil.disk_usage("/shared/data03").free / 2 ** 30
    if free_root < 65.0:
        raise SystemExit(f"/ has {free_root:.1f} GB free, below the 65 GB floor: no write")
    return {"free_root_gb": round(free_root, 1), "free_shared_gb": round(free_shared, 1)}


# ------------------------------------------------------------------------------------------ rows
def valpm7_rows() -> pd.DataFrame:
    """VAL-PM7 rows exactly as the registered scorer builds them (``scripts/eval/lite_r4_valpm7.py``)."""
    import importlib.util

    f = R4.paths.REPO_ROOT / "scripts" / "eval" / "lite_r4_valpm7.py"
    spec = importlib.util.spec_from_file_location("lite_r4_valpm7_rows", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.valpm7_rows()


def frame(block: str) -> pd.DataFrame:
    if block == "train":
        return RW.train_rows()
    if block == VALPM7_BLOCK:
        return valpm7_rows()
    return RW.eval_rows(block)


BLOCKS = ("train", "national_val", VALPM7_BLOCK)


def chips_of(block: str, rows: pd.DataFrame) -> np.ndarray:
    from sentinel.models.lite import data as D

    if block == VALPM7_BLOCK:
        return np.asarray(D.load_chips(rows["naip_chip_id"].astype(str).tolist()))
    cache = {"train": "v2train", "national_val": "v2val"}.get(block)
    return RW.chips(rows, cache_name=cache)


def anchors_of(block: str, rows: pd.DataFrame, targets) -> pd.DataFrame:
    """The S6 anchor table of a block, as ``r3dec_cf`` uses it. VAL-PM7 reuses the registered pin-06 prediction
    pass's ``S6_anchor.parquet`` (checked against its SHA256SUMS.json), so C1 and the G3 comparators share one
    anchor to the bit."""
    from sentinel.models.litev2 import anchor_store as AS

    if block == VALPM7_BLOCK:
        f = VALPM7_PASS / "S6_anchor.parquet"
        want = json.loads((VALPM7_PASS / "SHA256SUMS.json").read_text())[f.name]
        if R4.sha256_file(f) != want:
            raise SystemExit(f"{f} differs from the sha256 registered with the pin-06 VAL-PM7 pass")
        a = pd.read_parquet(f).set_index("uid")
        uid = rows["uid"].astype(str)
        # review finding 6: the anchor-store loader's guards are not available for this file, so they are applied
        # here — no duplicate uid, every row covered, and exactly the rows asked for.
        if a.index.duplicated().any() or not uid.isin(a.index).all() or len(a) != len(uid):
            raise SystemExit(f"{f.name} does not cover exactly the {len(uid)} rows asked for (it holds {len(a)})")
        a = a.loc[uid.to_numpy()]
        out = pd.DataFrame({t: a[f"p_{t}"].to_numpy(float) for t in targets})
        if not np.isfinite(out.to_numpy()).all():
            raise SystemExit(f"{f.name} holds a non-finite anchor")
        return out
    tab = AS.load_table(block, rows["uid"])
    out = tab[list(targets)].reset_index(drop=True)
    if len(out) != len(rows):
        raise SystemExit(f"anchor table for {block} has {len(out)} rows against {len(rows)}")
    return out


def tensors_of(block: str, rows: pd.DataFrame, cfg: dict):
    # review finding 10: every frame a fit or an evaluation touches is checked against FRESH-S lock 03, not only
    # the frames of the history stage.
    R4.assert_disjoint(rows[["naip_chip_id", "site_id", "lat", "lon"]], f"C1 {block} rows")
    chips = chips_of(block, rows)
    fs = HR.feature_store(rows, block, chips if block == VALPM7_BLOCK else None)
    anchors = anchors_of(block, rows, cfg["targets"])
    return FT.build_tensors(rows, chips, fs["sc"], anchors, cfg["targets"], reduced=False, with_set=False), anchors


# ------------------------------------------------------------------------------------------ stages
def hist_dir(config: str, block: str) -> Path:
    return C1.ROOT / config / block


def stage_history(a, pin, pin_sha) -> None:
    """CPU: the per-row history median, its validity and the has_hist indicator for every development frame."""
    cfg = C1.arm_config(a.config)
    out_all = {}
    state = C1.assert_store_complete()          # review finding 3: never build from a part-extracted store
    log(f"history store: {json.dumps(state)}")
    with TrainingRun(WS, "lite_r4/c1_history", config={"code_pin_sha256": pin_sha, "c1_config": a.config,
                                                       "max_cycles": cfg["max_cycles"], "threads": 4,
                                                       "store_state": state}, plan_ref=PLAN,
                     artifacts_dir=str(C1.ROOT / a.config)) as run:
        for block in (a.blocks or BLOCKS):
            d = hist_dir(a.config, block)
            if (d / "uid.json").exists() and not a.rebuild:
                log(f"{block}: {d} exists; not rebuilt")
                out_all[block] = {"skipped": True}
                continue
            disk_ok()
            rows = frame(block)
            R4.assert_disjoint(rows[["naip_chip_id", "site_id", "lat", "lon"]], f"C1 history median rows ({block})")
            t0 = time.time()
            counts = C1.build_history(rows, max_cycles=cfg["max_cycles"], out_dir=d, log=log)
            counts["block"] = block
            counts["bytes"] = int(sum(f.stat().st_size for f in d.iterdir() if f.is_file()))
            out_all[block] = counts
            log(f"{block}: {json.dumps(counts)} ({time.time() - t0:.0f} s)")
            run.metric(f"{block}/rows_with_history", counts["rows_with_history"])
        row = log_result(workstream=WS, experiment="lite_r4/c1_history", model=f"r4_c1_histlite_{a.config}_history",
                         metric="rows_with_history",
                         value=float(sum(c.get("rows_with_history", 0) for c in out_all.values())),
                         split="v2 training rows, national_val, VAL-PM7 (imagery only)",
                         n=int(sum(c.get("rows", 0) for c in out_all.values())),
                         artifacts=[str(C1.ROOT / a.config)], notes=NOTES + " History medians (label-free).",
                         extra={"blocks": out_all, "c1_config": a.config, "max_cycles": cfg["max_cycles"],
                                "store_state": state, "input_sha256": C1.input_hashes(),
                                "code_pin": pin.name, "code_pin_sha256": pin_sha, "stamp_row": STAMP_ROW,
                                "pre_review": True, "label_values_read": False, **disk_ok()})
        log(f"history row {row['id']}")


def stage_fit(a, pin, pin_sha) -> None:
    gpu = require_one_gpu()
    rev = require_review({"entry": pin.name})
    cfg = C1.arm_config(a.config, zero_history=a.ablation or None)
    rd = C1.run_dir(a.config, zero_history=a.ablation)
    rd.mkdir(parents=True, exist_ok=True)
    todo = [s for s in a.seeds if not (rd / f"model_seed{s}.pt").exists()]
    if not todo:
        log("every requested seed has a checkpoint; nothing is trained again")
        return
    hours = budget(a.max_hours)
    with TrainingRun(WS, "lite_r4/c1_fit", config={**{k: v for k, v in cfg.items() if k != "targets"},
                                                   "targets": list(cfg["targets"]), "seeds": todo, "gpu": gpu,
                                                   "code_pin_sha256": pin_sha, "segment_hours": hours,
                                                   "threads": 4, **rev}, plan_ref=PLAN,
                     artifacts_dir=str(rd)) as run:
        rows = frame("train")
        tens, _ = tensors_of("train", rows, cfg)
        hi = C1.load_history(hist_dir(a.config, "train"), rows, zero_history=a.ablation)
        log(f"train rows {tens.n}; history on {int(hi.has.sum())} of {hi.n} rows "
            f"({int(hi.has.sum()) / max(hi.n, 1):.3f})")
        for s in todo:
            disk_ok()
            t0 = time.time()
            ckp = LA.init_checkpoint(True, s)
            lead = torch.load(ckp, map_location="cpu", weights_only=True)["state_dict"]
            model, hist, info = C1.train(cfg, tens, hi, seed=s, device="cuda", leader_state=lead,
                                         log=lambda m, s=s: log(f"seed {s} {m}"))
            ck = rd / f"model_seed{s}.pt"
            if ck.exists():
                raise RuntimeError(f"{ck} appeared during training; not overwritten")
            torch.save({"state_dict": model.state_dict(), "cfg": cfg, "seed": s, "hist": hist, "info": info,
                        "init_run": LA.init_run_dir(True).name, "label_version": L.VERSION,
                        "code_pin_sha256": pin_sha}, ck)
            row = log_result(workstream=WS, experiment="lite_r4/c1_fit", model=cfg["arm"],
                             metric="train_loss_final", value=float(hist[-1]["loss"]), split="train",
                             n=int(len(rows)), artifacts=[str(ck)], notes=NOTES,
                             extra={"seed": s, "epochs": cfg["epochs"], "c1_config": a.config,
                                    "ablation_zero_history": bool(a.ablation),
                                    "rows_with_history": int(hi.has.sum()), "n_rows": int(hi.n),
                                    "seconds": round(time.time() - t0, 1),
                                    "loss_events": info.get("loss_events", []), "stem": info["stem"],
                                    "n_parameters": NN.count_parameters(model),
                                    "checkpoint_sha256": R4.sha256_file(ck), "gpu": gpu,
                                    "init_run": LA.init_run_dir(True).name,
                                    "init_checkpoint_sha256": R4.sha256_file(ckp),
                                    "code_pin": pin.name, "code_pin_sha256": pin_sha, "stamp_row": STAMP_ROW,
                                    "pre_review": True, "label_values_read": False, **rev})
            run.metric(f"seed{s}/train_loss", hist[-1]["loss"])
            log(f"seed {s} done in {time.time() - t0:.0f} s; registry row {row['id']}")
            del model
            torch.cuda.empty_cache()


def stage_eval(a, pin, pin_sha) -> None:
    gpu = require_one_gpu()
    rev = require_review({"entry": pin.name})
    cfg = C1.arm_config(a.config, zero_history=a.ablation or None)
    rd = C1.run_dir(a.config, zero_history=a.ablation)
    cks = [rd / f"model_seed{s}.pt" for s in SEEDS]
    missing = [c.name for c in cks if not c.is_file()]
    if missing:
        raise SystemExit(f"evaluation needs all three seeds; missing {missing}")
    hours = budget(a.max_hours)
    with TrainingRun(WS, "lite_r4/c1_eval", config={"arm": cfg["arm"], "gpu": gpu, "code_pin_sha256": pin_sha,
                                                    "segment_hours": hours, "threads": 4, **rev},
                     plan_ref=PLAN, artifacts_dir=str(rd)) as run:
        summary = {"arm": cfg["arm"], "blocks": {}, "code_pin_sha256": pin_sha, **rev}
        for block in (a.blocks or ("national_val", VALPM7_BLOCK)):
            rows = frame(block)
            tens, anchors = tensors_of(block, rows, cfg)
            hi = C1.load_history(hist_dir(a.config, block), rows, zero_history=a.ablation)
            mus, sds, per_seed = [], [], {}
            for s, ck in zip(SEEDS, cks):
                d = torch.load(ck, map_location="cpu", weights_only=True)
                if d["cfg"]["arm"] != cfg["arm"]:
                    raise RuntimeError(f"{ck} is not an {cfg['arm']} checkpoint")
                model = C1.build_model(cfg)
                model.load_state_dict(d["state_dict"], strict=True)
                p = C1.predict(model.to("cuda").eval(), {**cfg, "amp": False}, tens, hi, device="cuda")
                mus.append(p["mu"])
                sds.append(p["sd"])
                pmu, psd = FT.prediction_dict(cfg, p["mu"]), FT.prediction_dict(cfg, p["sd"])
                HR.save_predictions(rd / f"pred_{block}_{cfg['arm']}_seed{s}.parquet", rows, pmu, psd)
                per_seed[s] = HR.score_block(block, rows, pmu, psd) if block != VALPM7_BLOCK else None
                del model
                torch.cuda.empty_cache()
            mu, sd = FT.ensemble(mus, sds)
            preds, sig = FT.prediction_dict(cfg, mu), FT.prediction_dict(cfg, sd)
            f = rd / f"pred_{block}_{cfg['arm']}.parquet"
            HR.save_predictions(f, rows, preds, sig)
            rec: dict = {"n_rows": int(len(rows)), "rows_with_history": int(hi.has.sum()),
                         "prediction_files": sorted(p.name for p in rd.glob(f"pred_{block}_{cfg['arm']}*.parquet"))}
            if block == VALPM7_BLOCK:
                # VAL-PM7 is scored only by the registered scorer (scripts/eval/lite_r4_valpm7.py), never here.
                rec["scored_here"] = False
                log(f"{block}: {len(rows)} rows predicted to {rd}; scoring belongs to lite_r4_valpm7.py")
            else:
                scores = HR.score_block(block, rows, preds, sig)
                anc = HR.score_block(block, rows, {t: anchors[t].to_numpy(float) for t in cfg["targets"]}, None)
                rec["ensemble"] = scores
                rec["per_seed"] = {f"seed{s}": {t: v["value"] for t, v in sc.items()}
                                   for s, sc in per_seed.items() if sc}
                rec["per_seed_mean"] = {t: float(np.mean([per_seed[s][t]["value"] for s in per_seed
                                                          if per_seed[s] and t in per_seed[s]])) for t in scores}
                rec["anchor_alone"] = anc
                ids = []
                for t, sc in scores.items():
                    if not np.isfinite(sc.get("value", np.nan)):
                        continue
                    r = log_result(workstream=WS, experiment="lite_r4/c1_val_national", model=cfg["arm"],
                                   metric=sc["primary"], value=sc["value"], split="val", n=sc["n"],
                                   ci_low=sc["ci_low"], ci_high=sc["ci_high"],
                                   ci_method=f"cluster bootstrap over water bodies (B=2000, {sc['n_groups']} groups)",
                                   target=t, artifacts=[str(f), *map(str, cks)], notes=NOTES,
                                   extra={"secondary": {k: v for k, v in sc.items()
                                                        if k not in ("value", "ci_low", "ci_high")},
                                          "block": block, "seeds": list(SEEDS), "c1_config": a.config,
                                          "ablation_zero_history": bool(a.ablation),
                                          "per_seed": rec["per_seed"], "per_seed_mean": rec["per_seed_mean"],
                                          "label_version": L.VERSION, "code_pin": pin.name,
                                          "code_pin_sha256": pin_sha, "stamp_row": STAMP_ROW, "pre_review": True,
                                          **rev})
                    ids.append(r["id"])
                    run.metric(f"{block}/{t}/{sc['primary']}", sc["value"])
                rec["registry_rows"] = ids
                log(f"{block} " + json.dumps({t: round(sc["value"], 3) for t, sc in scores.items()}))
            summary["blocks"][block] = rec
        man = {p.name: R4.sha256_file(p) for p in sorted(rd.glob("pred_*.parquet"))}
        (rd / "SHA256SUMS.json").write_text(json.dumps(man, indent=1))
        (rd / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
        log(f"summary written to {rd / 'summary.json'}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("history", "fit", "eval"):
        p = sp.add_parser(name)
        p.add_argument("--config", required=True, choices=sorted(C1.CONFIGS))
        p.add_argument("--blocks", nargs="+", default=None)
        if name == "history":
            p.add_argument("--rebuild", action="store_true")
        else:
            p.add_argument("--ablation", action="store_true",
                           help="§24.8 ablation: median, difference and validity channels zeroed")
            p.add_argument("--max-hours", type=float, default=1.9)
        if name == "fit":
            p.add_argument("--seeds", type=int, nargs="+", default=[0])
    a = ap.parse_args(argv)
    if a.cmd == "fit" and set(a.seeds) - set(SEEDS):
        raise SystemExit(f"seeds are {list(SEEDS)}")
    pin, pin_sha = codepin(require_own=a.cmd != "history")
    log(f"code pin {pin.name} sha256 {pin_sha}")
    {"history": stage_history, "fit": stage_fit, "eval": stage_eval}[a.cmd](a, pin, pin_sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
