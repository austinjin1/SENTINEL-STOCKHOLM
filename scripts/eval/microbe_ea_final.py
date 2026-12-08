#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M3E/test — the England transfer look, single pass. Governing texts: M3E protocol §4–§5; deviations 02 §0 and
§4–§5; deviations 03 §2; round-3 amendment §4; route file §2; lead rulings ``microbe_round3_lead_rulings.md`` M1–M8.

**DO NOT RUN without the lead-written** ``docs/preregistration/FREEZE_microbe_ea.json`` (status FROZEN,
authorised_by). It reads the downloaded label file, so it runs only under ``python -I``:

    python -I -B scripts/eval/microbe_ea_final.py [--min-free-mb 8000] [--gpu-wait]

**Order** (the guard's driver obligations, ``sentinel/models/microbe/testlook_ea.py``):
1. ``load_freeze`` (code hash, ids freeze, design facts, label pin);
2. ``verify_data_pins``, then ``verify_artifacts``;
3. every England state, manifest and input hashed against the freeze (``microbe_ea.look.verify_pinned``), and the
   freeze's lists checked (:func:`check_freeze`);
4. a GPU lock (``sentinel/core/gpu.py``) when a TabPFN state is pinned; all of this happens before the claim, so a
   failure never burns the look;
5. ``claim``, then the predictions of every pinned model on every frozen England run, then ``seal_predictions``
   (access closes here). ``BaseException`` before the seal → ``abort``;
6. ``label_file``, read once, before any scoring row;
7. scoring rows, then ``mark_scored``.

**Nothing is fitted inside the claim.** Option 2 of 2026-12-07 applies: every state was fitted on NEON by
``scripts/eval/microbe_ea_prefit.py``.

**Rows (deviations 03 §2.4).** Every scoring row has:
- workstream ``M3-microbe``, experiment ``M3E/test``, a split beginning ``M3E/test/``;
- a metric outside ``testlook_ea.SETUP_METRICS``.

Every row carries the binding H3 sentence of dev02 §4.4.

**What is scored.**
- **The added family** (8 heads, dev02 §4.2). Candidate per head: M\\* for the primary heads, M\\*_GEO for the GEO
  heads. Its comparators are those of the freeze. The confirmatory heads are those of the ids file, minus the
  heads demoted by the count-only rule (dev02 §4.5). Fewer than 2 confirmatory heads → no comparative claim.
- **The registered TON analysis** (``log_no3`` ← ``TN_oxidised``). Holm across (SENTINEL model × comparator).
- **Descriptive:**
  - the secondary SENTINEL models on the added heads;
  - the nitrate-N sensitivity (``Nitrate_N`` against each model's ``log_no3`` prediction, and Warren's own nitrate-N
    state).

**Failures after the seal.** The guard cannot rescore a sealed look from another process. A part that fails here is
recorded as ``part_not_scored``, with its error, and the other parts are still scored.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"          # host CPU rule of 2026-12-08: every python process at 4 threads

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sentinel.models.microbe import testlook_ea as EA  # noqa: E402

LOOK = "M3E/test"
STATEMENT = ("H3 tests whether the NEON ceiling is portable to a second national network; it adds no development "
             "rows and cannot move the development ceiling.")
SPLIT = {"added": "M3E/test/added", "secondary": "M3E/test/added_secondary", "ton": "M3E/test/ton",
         "sensitivity": "M3E/test/nitrate_sensitivity", "summary": "M3E/test/summary"}
DATA_MANIFESTS = ["microbe_wq", "ea_biofilm"]
CI_METHOD = "letter-group cluster bootstrap B=2000 (22 groups)"
MAX_MODELS = 5                                     # dev02 §4.3 (B8): at most 5 SENTINEL models in the EA list
N_BOOT = 2000                                      # M3E §4: B = 2,000 for every interval of the look


def require_isolated() -> None:
    if not sys.flags.isolated:
        raise SystemExit("run with python -I: the scorer reads the downloaded label file")


def clean(x):
    """JSON-safe copy: non-finite floats become None, numpy scalars become Python numbers."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _fin(v):
    return None if v is None or not math.isfinite(float(v)) else float(v)


# ------------------------------------------------------------------------------------------------ before the claim
def check_freeze(fr: dict) -> dict:
    """The freeze's model, comparator and design blocks, checked against the fixed rules. Returns the model names
    predicted per family."""
    from sentinel.models.microbe_ea import plan as PL

    m, comps, des = fr["models"], fr["comparators"], fr["design"]
    bad = []
    for fam, heads in (("P", PL.P_HEADS), ("G", PL.G_HEADS)):
        blk = m.get(fam) if isinstance(m, dict) else None
        if not isinstance(blk, dict) or not blk.get("candidate"):
            bad.append(f"models.{fam}.candidate missing")
        elif list(blk.get("heads", heads)) != list(heads):
            bad.append(f"models.{fam}.heads differ from {heads}")
    if not isinstance(comps, dict) or set(comps) != set(PL.P_HEADS + PL.G_HEADS):
        bad.append("comparators must list every head of dev02 §4.2 and TON")
    elif any(not isinstance(comps[h], list) or not comps[h] for h in comps):
        bad.append("every head needs a non-empty comparator list")
    if des.get("column_map") != PL.COLUMN_MAP:
        bad.append("design.column_map differs from the fixed dev02 §4.2 mapping")
    if des.get("sensitivity", PL.SENSITIVITY) != PL.SENSITIVITY:
        bad.append("design.sensitivity differs from M3E §2.4")
    if not set(des.get("demoted_by_counts", [])) <= set(des.get("confirmatory_determinands", [])):
        bad.append("design.demoted_by_counts must be a subset of the confirmatory heads")
    if des.get("added_family", "run") not in ("run", "not_run"):
        bad.append("design.added_family must be 'run' or 'not_run'")
    if not (des.get("label_join") or {}).get("ea_field"):
        bad.append("design.label_join.ea_field missing")
    if bad:
        raise EA.ProtectedDataError(f"EA freeze lists refused: {bad}")
    sentinel_models = {m["P"]["candidate"], m["G"]["candidate"], *m["P"].get("secondary", []),
                       *m["G"].get("secondary", [])}
    if len(sentinel_models) > MAX_MODELS:
        raise EA.ProtectedDataError(f"{len(sentinel_models)} SENTINEL models listed; the cap is {MAX_MODELS} (B8)")
    names = {}
    for fam, heads in (("P", PL.P_HEADS), ("G", PL.G_HEADS)):
        nm = [m[fam]["candidate"], *m[fam].get("secondary", [])]
        for h in heads:
            nm += [x for x in comps[h] if x not in nm]
        names[fam] = nm
    return names


def check_states(fr: dict, names: dict) -> dict:
    """Every predicted model has pinned states in its family; every state hashes to its pin."""
    from sentinel.models.microbe_ea import look as LK
    from sentinel.models.microbe_ea import models as M

    counts = LK.verify_pinned(fr["ea_prefit"])
    mans = LK.load_manifests(fr["ea_prefit"])
    missing = [f"{fam}:{x}" for fam, nm in names.items() for n in nm for x in M.members(n)
               if not LK.units_of(mans, fam, x)]
    if missing:
        raise EA.ProtectedDataError(f"no pinned England state for {missing}")
    return {"counts": counts, "mans": mans}


# ------------------------------------------------------------------------------------------------ inside the claim
def check_ids_and_design(fr: dict) -> tuple[list, object]:
    """Before the claim: the frozen runs, each in exactly one of the 22 letter groups, and every one of them in the
    label-free England design built from the pinned stream outputs. Returns (runs, design)."""
    from sentinel.models.microbe_ea import look as LK

    ids = EA.load_ids(fr)
    runs = sorted(map(str, ids.get("runs") or []))
    by = ids.get("runs_by_group") or {}
    grouped = sorted(str(r) for v in by.values() for r in v)
    if not runs or grouped != runs or len(set(runs)) != len(runs) or len(by) != 22:
        raise EA.ProtectedDataError("the ids file must list each frozen run once, in exactly one of 22 letter groups")
    design = LK.ea_design(fr["ea_prefit"])
    absent = sorted(set(runs) - set(map(str, design.samples.index)))
    if absent:
        raise EA.ProtectedDataError(f"{len(absent)} frozen runs are absent from the England design, e.g. {absent[:3]}")
    return runs, design


def predict_and_seal(fr: dict, look: str, names: dict, mans: dict, device: str, runs: list, design) -> dict:
    from sentinel.models.microbe_ea import look as LK

    block = fr["ea_prefit"]
    out = EA.pred_dir(look)
    out.mkdir(parents=True, exist_ok=True)
    seeds: dict = {}
    for fam in ("P", "G"):
        res = LK.predict(block, fam, names[fam], design, runs, mans=mans, device=device)
        seeds[fam] = {}
        for nm, (mean, per) in res.items():
            mean.to_parquet(out / f"{fam}__{nm}.parquet")
            for s, f in per.items():
                f.to_parquet(out / f"{fam}__{nm}__seed{s}.parquet")
            seeds[fam][nm] = sorted(int(s) for s in per)
    meta = {"runs": runs, "names": names, "seeds": seeds, "device": device}
    (out / "predicted.json").write_text(json.dumps(meta, indent=1))
    return EA.seal_predictions(look, fr)


# ------------------------------------------------------------------------------------------------ the scoring window
def load_sealed(d: Path, meta: dict) -> tuple[dict, dict]:
    """{name: frame} and {name: {seed: frame}}, the two families merged by column (their heads are disjoint)."""
    pred, seeds = {}, {}
    for fam in ("P", "G"):
        for nm in meta["names"][fam]:
            f = pd.read_parquet(d / f"{fam}__{nm}.parquet")
            pred[nm] = f if nm not in pred else pd.concat([pred[nm], f], axis=1)
            for s in meta["seeds"][fam][nm]:
                fs = pd.read_parquet(d / f"{fam}__{nm}__seed{s}.parquet")
                seeds.setdefault(nm, {})
                seeds[nm][s] = fs if s not in seeds[nm] else pd.concat([seeds[nm][s], fs], axis=1)
    return pred, seeds


def sensitivity_frames(pred: dict, seeds: dict, key: str) -> tuple[dict, dict]:
    """Each model's prediction for the nitrate-N sensitivity: its own ``key`` column where it has one (Warren's
    nitrate-N state), else its ``log_no3`` column."""
    def pick(f):
        return pd.DataFrame({key: f[key] if key in f.columns else f["log_no3"]}, index=f.index)

    ok = [nm for nm, f in pred.items() if key in f.columns or "log_no3" in f.columns]
    return {nm: pick(pred[nm]) for nm in ok}, {nm: {s: pick(f) for s, f in seeds[nm].items()} for nm in ok}


def score_parts(fr: dict, Y: pd.DataFrame, groups: pd.Series, pred: dict, seeds: dict, n_lab: dict) -> tuple:
    from sentinel.models.microbe_ea import plan as PL
    from sentinel.models.microbe_ea import scoring as SC

    des, m, comps = fr["design"], fr["models"], fr["comparators"]
    conf = [h for h in des["confirmatory_determinands"] if h not in des.get("demoted_by_counts", [])]
    claimable = conf if len(conf) >= 2 else []
    cand = {**{h: m["P"]["candidate"] for h in PL.P_HEADS}, **{h: m["G"]["candidate"] for h in PL.G_HEADS}}
    res, err = {"confirmatory_effective": conf, "comparative_claims_allowed": bool(claimable)}, {}

    def described(head, names):
        idx = pred[cand[head]].index
        y = Y[head].reindex(idx).to_numpy(float)
        g = groups.reindex(idx).to_numpy()
        return {nm: SC.describe(y, g, pred[nm][head].reindex(idx).to_numpy(float), n_boot=N_BOOT) for nm in names}

    if des.get("added_family", "run") == "run":
        try:
            heads = list(PL.ADDED)
            res["added"] = SC.score_heads(Y[heads], groups, {h: cand[h] for h in heads}, pred, seeds,
                                          {h: comps[h] for h in heads}, claimable, n_boot=N_BOOT)
            for h in heads:
                res["added"][h]["described"] = described(h, comps[h])
                res["added"][h]["demoted_by_counts"] = h in des.get("demoted_by_counts", [])
        except Exception:
            err["added"] = traceback.format_exc()
        try:
            sec = {}
            for fam, fam_heads in (("P", PL.P_HEADS), ("G", PL.G_HEADS)):
                heads = [h for h in PL.ADDED if h in fam_heads]
                for s in m[fam].get("secondary", []):
                    sec[f"{fam}:{s}"] = SC.score_heads(Y[heads], groups, s, pred, seeds, {h: comps[h] for h in heads},
                                                       [], n_boot=N_BOOT)
            res["secondary"] = sec
        except Exception:
            err["secondary"] = traceback.format_exc()
    else:
        res["added"] = {"status": "not run (dev02 §4.5: fewer than 90 % of the grouped runs link; fixed in the freeze)"}
    try:
        models = [m["P"]["candidate"], *m["P"].get("secondary", [])]
        res["ton"] = SC.score_registered(Y[PL.REGISTERED_HEAD], groups, models, pred, seeds,
                                         comps[PL.REGISTERED_HEAD], PL.REGISTERED_HEAD, n_boot=N_BOOT)
        res["ton"]["described"] = described(PL.REGISTERED_HEAD, comps[PL.REGISTERED_HEAD])
    except Exception:
        err["ton"] = traceback.format_exc()
    try:
        key = next(iter(PL.SENSITIVITY))
        ps, ss = sensitivity_frames(pred, seeds, key)
        refs = [r for r in comps[PL.REGISTERED_HEAD] if r in ps]
        res["sensitivity"] = SC.score_heads(Y[[key]], groups, m["P"]["candidate"], ps, ss, {key: refs}, [],
                                            n_boot=N_BOOT)
    except Exception:
        err["sensitivity"] = traceback.format_exc()
    res["n_labels"] = n_lab
    return res, err


def log_rows(fr: dict, look: str, res: dict, err: dict, facts: dict) -> list:
    from sentinel.core.registry import log_result

    ids = []
    base = {"freeze_sha256": fr["_sha256"], "ids_sha256": fr["ids_sha256"], "statement": STATEMENT}

    def row(model, metric, value, split, *, target=None, ci=None, n=None, extra=None):
        r = log_result(workstream=EA.WORKSTREAM, experiment=look, model=model, metric=metric, value=float(value),
                       target=target, split=split, n=n, ci_low=_fin(ci[0]) if ci else None,
                       ci_high=_fin(ci[1]) if ci else None, ci_method=CI_METHOD if ci else None,
                       data_manifests=DATA_MANIFESTS, notes=STATEMENT, extra=clean({**base, **(extra or {})}))
        ids.append(r["id"])

    def rho_row(model, rec, split, target, extra):
        if rec.get("rho") is None or not math.isfinite(float(rec["rho"])):
            row(model, "rho_not_estimable", float(rec.get("n") or 0), split, target=target,
                extra={**extra, "reason": "fewer than 3 finite label-prediction pairs or a constant column"})
        else:
            row(model, "spearman_rho", rec["rho"], split, target=target, ci=(rec["ci_low"], rec["ci_high"]),
                n=rec["n"], extra={**extra, "r2": rec["r2"], "r2_group_centred": rec["r2_group_centred"]})

    added = res.get("added") or {}
    if isinstance(added, dict) and "status" not in added:
        for h, rec in added.items():
            rho_row(rec["candidate"], rec, SPLIT["added"], h,
                    {"role": "candidate", "confirmatory": rec["confirmatory"], "claim": rec["claim"],
                     "demoted_by_counts": rec.get("demoted_by_counts"), "vs": rec["vs"],
                     "described": rec.get("described")})
    for key, sec in (res.get("secondary") or {}).items():
        for h, rec in sec.items():
            rho_row(rec["candidate"], rec, SPLIT["secondary"], h, {"role": "secondary (descriptive)", "vs": rec["vs"]})
    ton = res.get("ton")
    if ton:
        for mname, rec in ton["models"].items():
            rho_row(mname, rec, SPLIT["ton"], ton["head"],
                    {"role": "primary" if mname == fr["models"]["P"]["candidate"] else "secondary (descriptive)",
                     "label": rec["label"], "n_tests_holm": ton["n_tests"], "vs": rec["vs"],
                     "described": ton.get("described")})
    for h, rec in (res.get("sensitivity") or {}).items():
        rho_row(rec["candidate"], rec, SPLIT["sensitivity"], h, {"role": "descriptive sensitivity", "vs": rec["vs"]})
    n_claims = sum(bool(r.get("claim")) for r in added.values()) if "status" not in added else 0
    row("microbe_ea_look", "h3_added_claims", n_claims, SPLIT["summary"],
        extra={"claimed": sorted(h for h, r in added.items() if r.get("claim")) if "status" not in added else [],
               "confirmatory_effective": res["confirmatory_effective"],
               "comparative_claims_allowed": res["comparative_claims_allowed"], **facts})
    if ton:
        row("microbe_ea_look", "h3_ton_label", float(ton["models"][fr["models"]["P"]["candidate"]]["label"]),
            SPLIT["summary"], extra={"better_than": {r: v["better_than"] for r, v in
                                                      ton["models"][fr["models"]["P"]["candidate"]]["vs"].items()}})
    for part, e in err.items():
        row("microbe_ea_look", "part_not_scored", 1.0, SPLIT["summary"], extra={"part": part, "error": e[-3000:]})
    return ids


def score(fr: dict, look: str) -> dict:
    from sentinel.models.microbe_ea import labels as LB
    from sentinel.models.microbe_ea import look as LK
    from sentinel.models.microbe_ea import plan as PL

    d = EA.check_sealed(look)
    EA.assert_no_scoring_rows(look)
    meta = json.loads((d / "predicted.json").read_text())
    runs = meta["runs"]
    lab = EA.label_file(look, fr)                      # the only access to the labels, before any scoring row
    table, read_rep = LB.read_labels(lab)
    linked, link_rep = LB.link(table, LK.ea_samples(), runs, fr["design"]["label_join"]["ea_field"])
    Y, n_lab = LB.heads_table(linked, {**PL.COLUMN_MAP, **PL.SENSITIVITY})
    del table, linked
    ids = EA.load_ids(fr)
    groups = pd.Series({str(r): g for g, rs in ids["runs_by_group"].items() for r in rs}).reindex(runs)
    pred, seeds = load_sealed(d, meta)
    res, err = score_parts(fr, Y, groups, pred, seeds, n_lab)
    facts = {"label_read": read_rep, "label_link": link_rep, "n_runs": len(runs),
             "n_groups": int(groups.nunique()), "device": meta.get("device")}
    row_ids = log_rows(fr, look, res, err, facts)
    out = {"facts": facts, "results": res, "errors": err, "row_ids": row_ids, "statement": STATEMENT}
    (EA.look_dir(look) / "RESULTS.json").write_text(json.dumps(clean(out), indent=1))
    return {"rows": len(row_ids), "errors": sorted(err), "results_file": str(EA.look_dir(look) / "RESULTS.json")}


def score_failed(fr: dict, look: str, error: str) -> None:
    """After the seal, a failure before any part could be scored (e.g. the label file cannot be linked). It is
    recorded as one scoring row and the look is marked scored with the error: the guard allows no rescore, and the
    registry must show the failure."""
    from sentinel.core.registry import log_result

    log_result(workstream=EA.WORKSTREAM, experiment=look, model="microbe_ea_look", metric="look_not_scored",
               value=1.0, split=SPLIT["summary"], data_manifests=DATA_MANIFESTS, notes=STATEMENT,
               extra={"error": error[-3000:], "freeze_sha256": fr["_sha256"]})
    EA.mark_scored(look, {"status": "failed", "error": error[-3000:]})


def main(argv=None) -> int:
    from sentinel.core.runlog import TrainingRun

    ap = argparse.ArgumentParser()
    ap.add_argument("--look", default=LOOK, choices=EA.LOOKS)
    ap.add_argument("--min-free-mb", type=int, default=8000, help="GPU memory needed for the TabPFN comparators")
    ap.add_argument("--gpu-wait", action="store_true", help="wait for a GPU instead of refusing (before the claim)")
    a = ap.parse_args(argv)
    require_isolated()
    fr = EA.load_freeze()                 # lead-written; code hash, ids freeze, design facts and label pin checked
    EA.verify_data_pins(fr)               # before the claim: a mismatch never burns the look
    EA.verify_artifacts(fr)
    if a.look not in fr["looks"]:
        raise EA.ProtectedDataError(f"the freeze has no block for {a.look}")
    names = check_freeze(fr)
    st = check_states(fr, names)
    runs, design = check_ids_and_design(fr)
    device = "cpu"
    from sentinel.models.microbe_ea import look as LK

    if LK.needs_gpu(st["mans"]):
        from sentinel.core import gpu

        gpu.acquire_gpu("M3E/test look", wait=a.gpu_wait, min_free_mb=a.min_free_mb)
        device = "cuda"
    cfg = {"look": a.look, "freeze_sha256": fr["_sha256"], "states": st["counts"], "device": device}
    with TrainingRun("M3-microbe", f"{a.look}:look", config=cfg, data=DATA_MANIFESTS, iteration="round3",
                     plan_ref="microbe_ea_protocol.md §5; deviations 02 §5.5", artifacts_dir=str(EA.look_dir(a.look))) as run:
        EA.claim(a.look, fr)
        try:
            predict_and_seal(fr, a.look, names, st["mans"], device, runs, design)
        except BaseException:          # incl. KeyboardInterrupt / SystemExit: the claim is closed, never left open
            EA.abort(a.look, traceback.format_exc())
            raise
        try:
            summary = score(fr, a.look)
        except Exception:              # nothing scorable: record it, close the look, and stop (no rescore exists)
            score_failed(fr, a.look, traceback.format_exc())
            raise
        EA.mark_scored(a.look, summary)
        run.metric("rows_logged", summary["rows"])
        run.note(f"parts not scored: {summary['errors'] or 'none'}")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
