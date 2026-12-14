#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M3E/test — the England transfer look, single pass. Governing texts: M3E protocol §4–§5; deviations 02 §0 and
§4–§5; deviations 03 §2; round-3 amendment §4; route file §2; lead rulings ``microbe_round3_lead_rulings.md`` M1–M8.

**DO NOT RUN without the lead-written** ``docs/preregistration/FREEZE_microbe_ea.json`` (status FROZEN,
authorised_by). It reads the downloaded label file, so it runs only under ``python -I``:

    python -I -B scripts/eval/microbe_ea_final.py

**Order** (the guard's driver obligations, ``sentinel/models/microbe/testlook_ea.py``; England review E4–E7):
1. ``load_freeze``: code hash, ids freeze, design facts, label pin.
2. ``verify_data_pins``, ``verify_artifacts``.
3. Before the claim, so a failure never burns the look:
   - the freeze's lists, checked against the stamped rules and against the ids file's record (E5);
   - the §4.5 decisions, recomputed from the pinned counts (E7);
   - every England state, its seed set and its fit-to-claim code tie, and the closed pre-fit record (E5, E6);
   - the frozen runs;
   - the pinned England predictions, made before the claim by ``scripts/eval/microbe_ea_predict.py`` (E4).
4. ``claim``. The pinned predictions are copied in, each re-hashed, then ``seal_predictions`` (access closes
   here). ``BaseException`` → ``abort``.
5. ``label_file``, read once, before any scoring row.
6. Scoring rows, then ``mark_scored``. After the seal, ``BaseException`` is recorded as ``look_not_scored`` (E11).

**Nothing is fitted or predicted inside the claim.** Every prediction was made in the pre-claim step, from the pinned
states (E3, E4). TabPFN is used nowhere (deviations 05 and 06; the no-TabPFN rulings; England re-check Z-5).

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

**Before the England FREEZE (lead E-1 to E-3).**
- **E-1.** Every England scoring module (the import closure of ``testlook_ea.ENTRY_POINTS``) is imported FIRST,
  before the freeze's hash check and the claim; the lead's edit hold on shared files covers the England look too.
  The scoring-code hash is re-checked immediately before scoring. England has no rescore path, so a mismatch is
  RECORDED (in ``SCORED.json`` and ``RESULTS.json``, and on the decision row ``h3_added_claims``), not refused.
- **E-2.** Every row is built and checked (``testlook.check_rows``) before the first is written. A row whose value is
  not finite is never logged: it is listed on the decision row (``rows_not_logged``). A part whose rows cannot be
  built or checked logs none, and is listed there too (``parts_not_logged``), with a ``part_not_scored`` row.
- **E-3.** ``mark_scored_always`` marks the look scored whatever happens. If the summary cannot be serialised, the
  error is written instead.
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
LABEL_TEXT = ("Comparisons are against the published methods for this task and the stamped baselines; TabPFN, a "
              "general-purpose tabular model not used for this task, was excluded by project decision.")
# ruling NO_TABPFN rev1 N-3 (row 646092e919b2), verbatim: carried by every row and by RESULTS.json (deviations 06)
STATEMENT = ("H3 tests whether the NEON ceiling is portable to a second national network; it adds no development "
             "rows and cannot move the development ceiling.")
SPLIT = {"added": "M3E/test/added", "secondary": "M3E/test/added_secondary", "ton": "M3E/test/ton",
         "sensitivity": "M3E/test/nitrate_sensitivity", "summary": "M3E/test/summary"}
DATA_MANIFESTS = ["microbe_wq", "ea_biofilm"]
CI_METHOD = "letter-group cluster bootstrap B=2000 (22 groups)"
MAX_MODELS = 5                                     # dev02 §4.3 (B8): at most 5 SENTINEL models in the EA list
N_BOOT = 2000                                      # M3E §4: B = 2,000 for every interval of the look


def install_signal_abort() -> None:
    """SIGTERM and SIGHUP raise ``SystemExit``, so a signal runs the abort path before the seal and the
    ``look_not_scored`` record after it (England review E11; NEON review R8). Never run the look under ``timeout``."""
    import signal

    def _raise(signum, frame):
        raise SystemExit(f"signal {signum} received during the England look")

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _raise)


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


def preload_scoring_modules() -> list[str]:
    """Lead E-1: import every ``sentinel`` module of the England scoring code's import closure (the guard's entry
    points, ``testlook_ea.ENTRY_POINTS``) before the hash check and the claim. Python never re-reads an imported module,
    so an edit to a shared file during the look cannot change the code that scores it. Returns the module names."""
    import importlib

    from sentinel.models.microbe import testlook as TL

    names = []
    for rel in TL.import_closure(EA.CODE_ROOT, EA.ENTRY_POINTS):
        if rel.startswith("sentinel/") and rel.endswith(".py"):
            mod = rel[:-3].replace("/", ".")
            mod = mod[: -len(".__init__")] if mod.endswith(".__init__") else mod
            importlib.import_module(mod)
            names.append(mod)
    return sorted(names)


def recheck_scoring_code(fr: dict) -> dict:
    """Lead E-1: the scoring-code hash, re-checked immediately before scoring. England has no rescore path, so a
    mismatch is RECORDED (the look record and the decision row) and scoring goes on. It NEVER raises (E-1 re-verify):
    a hash that cannot be computed (a closure file deleted, or left unparseable by an edit during the look) is
    recorded as a mismatch with its error."""
    try:
        now = EA.scoring_code_sha256()
    except Exception as e:                                   # noqa: BLE001 — recorded, never raised
        return {"freeze": fr.get("scoring_code_sha256"), "now": None, "match": False,
                "error": f"{type(e).__name__}: {e}"}
    return {"freeze": fr.get("scoring_code_sha256"), "now": now, "match": now == fr.get("scoring_code_sha256")}


def mark_scored_always(look: str, summary: dict) -> None:
    """Lead E-3: the look is always marked scored. ``testlook._excl_write`` serialises before it creates the file, so
    a summary that cannot be serialised leaves no file, and its error is written in its place."""
    try:
        json.dumps(summary, default=str)
    except (TypeError, ValueError) as e:
        summary = {"summary_not_serialisable": f"{type(e).__name__}: {e}", "summary_keys": sorted(map(str, summary))}
    EA.mark_scored(look, summary)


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


def check_lists_against_ids(fr: dict, ids: dict) -> None:
    """England review E5: the freeze's SENTINEL lists equal those recorded at the ids freeze (from
    ``plan.lists(NEON FREEZE)``), and its comparator lists contain them."""
    bad = []
    rec = (ids.get("ea_models") or {}).get("by_family") or {}
    for fam in ("P", "G"):
        want, got = rec.get(fam) or {}, fr["models"].get(fam) or {}
        if got.get("candidate") != want.get("candidate") or list(got.get("secondary", [])) != list(
                want.get("secondary", [])):
            bad.append(f"models.{fam} differs from the ids freeze record")
    for h, c in (ids.get("comparators") or {}).items():
        lack = sorted(set(c) - set(fr["comparators"].get(h, [])))
        if lack:
            bad.append(f"comparators[{h}] lacks {lack}, recorded at the ids freeze")
    if not rec or not ids.get("comparators"):
        bad.append("the ids file records no model or comparator lists")
    from sentinel.models.microbe_ea import plan as PL

    named = [fr["models"][f].get("candidate") for f in ("P", "G")] + [
        x for f in ("P", "G") for x in fr["models"][f].get("secondary", [])] + [
        x for c in (fr.get("comparators") or {}).values() for x in c]
    tab = sorted({x for x in named if x and PL.is_tabpfn(x)})
    if tab:                                  # no TabPFN in any look (rev1; deviations 06)
        bad.append(f"TabPFN models are listed {tab} (no TabPFN anywhere; rev1, deviations 06)")
    if bad:
        raise EA.ProtectedDataError(f"EA freeze lists refused (E5): {bad}")


FIT_MODULES = tuple(f"sentinel/models/microbe_ea/{m}.py" for m in ("models", "warren", "plan", "design", "rdp",
                                                                   "store")) + tuple(        # no tabpfn_pin (dev06)
    f"sentinel/models/microbe/{m}.py" for m in ("prefit", "baselines", "features", "v4mr", "niche", "wa", "dna",
                                               "design", "archv2")) + (
    "sentinel/data/microbe_geo.py",     # England re-check X-3: family G's training targets and the GEO transforms
)


def check_code_ties(fr: dict, mans: dict) -> list:
    """England review E6: the FREEZE names a ``microbe_round3/code_pin_ea`` row; that row and every unit's row hash
    the fit and transform modules to the current files."""
    import hashlib

    from sentinel.core import paths

    rows = {}
    reg = paths.REGISTRY_PATH
    if Path(reg).is_file():
        with open(reg) as fh:
            for line in fh:
                if "microbe_round3/code_pin_ea" in line:
                    r = json.loads(line)
                    if r.get("experiment") == "microbe_round3/code_pin_ea" and r.get("workstream") == "M3-microbe":
                        rows[r["id"]] = r
    named = (fr.get("ea_prefit") or {}).get("code_pin_row")
    used = {e.get("code_pin_row") for man in mans.values() for e in man["units"].values()}
    root = Path(__file__).resolve().parents[2]
    cur = {f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in FIT_MODULES}
    bad = [] if named in rows else [f"the FREEZE must name a registered code_pin_ea row (got {named!r})"]
    for rid in sorted({named, *used} - {None}):
        files = ((rows.get(rid) or {}).get("extra") or {}).get("files") or {}
        diff = [f for f in FIT_MODULES if files.get(f) != cur[f]]
        if rid not in rows or diff:
            bad.append(f"code pin {rid}: {'missing' if rid not in rows else f'modules differ: {diff}'}")
    if None in used:
        bad.append("a unit records no code_pin_row")
    if bad:
        raise EA.ProtectedDataError(f"fit-to-claim code ties refused (E6): {bad[:5]}")
    return sorted({named, *used} - {None})


def check_states(fr: dict, names: dict) -> dict:
    """Every predicted model has pinned states in its family, with the seed set (0, 1, 2) or (0,) of
    ``models.stochastic`` (E5); every state hashes to its pin; the code ties hold (E6); the pre-fit is closed."""
    from sentinel.models.microbe_ea import look as LK
    from sentinel.models.microbe_ea import models as M

    counts = LK.verify_pinned(fr["ea_prefit"])
    LK.closed_record(fr["ea_prefit"])
    mans = LK.load_manifests(fr["ea_prefit"])
    bad = []
    for fam, nm in names.items():
        for x in sorted({x for n in nm for x in M.members(n)}):
            seeds = sorted(int(e["seed"]) for e in LK.units_of(mans, fam, x))
            want = [0, 1, 2] if M.stochastic(x) else [0]
            if seeds != want:
                bad.append(f"{fam}:{x} seeds {seeds}, need {want}")
    if bad:
        raise EA.ProtectedDataError(f"pinned England states refused (E5): {bad[:6]}")
    pins = check_code_ties(fr, mans)
    return {"counts": counts, "mans": mans, "code_pins": pins}


# ------------------------------------------------------------------------------------------------ inside the claim
def check_ids(fr: dict) -> list:
    """Before the claim: the frozen runs, each in exactly one of the 22 letter groups."""
    ids = EA.load_ids(fr)
    runs = sorted(map(str, ids.get("runs") or []))
    by = ids.get("runs_by_group") or {}
    grouped = sorted(str(r) for v in by.values() for r in v)
    if not runs or grouped != runs or len(set(runs)) != len(runs) or len(by) != 22:
        raise EA.ProtectedDataError("the ids file must list each frozen run once, in exactly one of 22 letter groups")
    return runs


def check_predictions(fr: dict, names: dict, runs: list) -> tuple:
    """Before the claim (E4): the pinned England predictions exist, hash to their manifest, were made from the freeze's
    state manifests, cover every model with the seed sets of ``models.stochastic`` (E5), and cover exactly the
    frozen runs."""
    from sentinel.models.microbe_ea import look as LK
    from sentinel.models.microbe_ea import models as M

    d, meta = LK.verify_predictions(fr)
    bad = []
    if meta.get("runs") != sorted(map(str, runs)):
        bad.append("the predicted runs differ from the frozen runs")
    for fam, nm in names.items():
        for n in nm:
            want = sorted({s for x in M.members(n) for s in ((0, 1, 2) if M.stochastic(x) else (0,))})
            if sorted((meta.get("seeds", {}).get(fam) or {}).get(n, [])) != want:
                bad.append(f"{fam}:{n} predicted seeds differ from {want}")
    if bad:
        raise EA.ProtectedDataError(f"England predictions refused (E4/E5): {bad[:6]}")
    return d, meta


def predict_and_seal(fr: dict, look: str, pdir: Path, meta: dict) -> dict:
    """Inside the claim: copy the pinned England predictions (made before the claim, E4) into the predictions folder,
    re-check every hash, then seal. Nothing is fitted or predicted here."""
    import shutil

    from sentinel.models.microbe_ea import look as LK
    from sentinel.models.microbe_ea import store

    man = json.loads((pdir / LK.PRED_MANIFEST).read_text())
    out = EA.pred_dir(look)
    out.mkdir(parents=True, exist_ok=True)
    for name, h in sorted(man["files"].items()):
        shutil.copyfile(pdir / name, out / name)
        if store.sha_file(out / name) != h:
            raise EA.ProtectedDataError(f"{name} changed while it was copied into the look")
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
    """Lead E-2: every row is built and checked before the first is written; no non-finite row is ever logged. A row
    whose value is not finite, and a part whose rows cannot be built or checked, are listed on the decision row
    ``h3_added_claims``, which is always written (with a ``part_not_scored`` row per failed part)."""
    from sentinel.core.registry import log_result
    from sentinel.models.microbe import testlook as TL

    base = {"freeze_sha256": fr["_sha256"], "ids_sha256": fr["ids_sha256"], "statement": STATEMENT,
            "label_text": LABEL_TEXT}
    not_logged, part_failed = {}, {}

    def row(model, metric, value, split, *, target=None, ci=None, n=None, extra=None) -> dict:
        return dict(workstream=EA.WORKSTREAM, experiment=look, model=model, metric=metric, value=value,
                    target=target, split=split, n=n, ci_low=_fin(ci[0]) if ci else None,
                    ci_high=_fin(ci[1]) if ci else None, ci_method=CI_METHOD if ci else None,
                    data_manifests=DATA_MANIFESTS, notes=STATEMENT, extra=clean({**base, **(extra or {})}))

    def rho_row(model, rec, split, target, extra) -> dict:
        if rec.get("rho") is None or not math.isfinite(float(rec["rho"])):
            return row(model, "rho_not_estimable", float(rec.get("n") or 0), split, target=target,
                       extra={**extra, "reason": "fewer than 3 finite label-prediction pairs or a constant column"})
        return row(model, "spearman_rho", rec["rho"], split, target=target, ci=(rec["ci_low"], rec["ci_high"]),
                   n=rec["n"], extra={**extra, "r2": rec["r2"], "r2_group_centred": rec["r2_group_centred"]})

    def part(name, build) -> list:
        try:
            rows = build()
        except Exception:
            part_failed[name] = traceback.format_exc()[-2000:]
            return []
        keep = []
        for r in rows:
            if TL.finite(r["value"]):
                keep.append(r)
            else:
                not_logged[f"{name}|{r['metric']}|{r['model']}|{r.get('target')}"] = f"value not finite ({r['value']!r})"
        try:
            TL.check_rows(keep)
        except Exception:
            part_failed[name] = traceback.format_exc()[-2000:]
            return []
        return keep

    added = res.get("added") or {}
    is_added = isinstance(added, dict) and "status" not in added
    ton = res.get("ton")
    rows = part("added", lambda: [rho_row(rec["candidate"], rec, SPLIT["added"], h, {
        "role": "candidate", "confirmatory": rec["confirmatory"], "claim": rec["claim"],
        "demoted_by_counts": rec.get("demoted_by_counts"), "vs": rec["vs"], "described": rec.get("described")})
        for h, rec in added.items()] if is_added else [])
    rows += part("secondary", lambda: [rho_row(rec["candidate"], rec, SPLIT["secondary"], h, {
        "role": "secondary (descriptive)", "vs": rec["vs"]})
        for key, sec in (res.get("secondary") or {}).items() for h, rec in sec.items()])
    rows += part("ton", lambda: [rho_row(mname, rec, SPLIT["ton"], ton["head"], {
        "role": "primary" if mname == fr["models"]["P"]["candidate"] else "secondary (descriptive)",
        "label": rec["label"], "n_tests_holm": ton["n_tests"], "vs": rec["vs"], "described": ton.get("described")})
        for mname, rec in ton["models"].items()] if ton else [])
    rows += part("sensitivity", lambda: [rho_row(rec["candidate"], rec, SPLIT["sensitivity"], h, {
        "role": "descriptive sensitivity", "vs": rec["vs"]}) for h, rec in (res.get("sensitivity") or {}).items()])
    rows += part("ton_label", lambda: [row("microbe_ea_look", "h3_ton_label",
                                           ton["models"][fr["models"]["P"]["candidate"]]["label"], SPLIT["summary"],
                                           extra={"better_than": {r: v["better_than"] for r, v in ton["models"][
                                               fr["models"]["P"]["candidate"]]["vs"].items()}})] if ton else [])
    try:
        claimed = sorted(h for h, r in added.items() if r.get("claim")) if is_added else []
    except Exception:
        claimed, part_failed["claims"] = [], traceback.format_exc()[-2000:]
    for p, e in {**err, **part_failed}.items():
        rows.append(row("microbe_ea_look", "part_not_scored", 1.0, SPLIT["summary"], extra={"part": p, "error": e[-3000:]}))
    rows.append(row("microbe_ea_look", "h3_added_claims", float(len(claimed)), SPLIT["summary"],
                    extra={"claimed": claimed, "confirmatory_effective": res.get("confirmatory_effective"),
                           "comparative_claims_allowed": res.get("comparative_claims_allowed"),
                           "rows_not_logged": not_logged, "parts_not_logged": sorted(part_failed), **facts}))
    TL.check_rows(rows)                    # every row of the look, checked before the first is written
    return [log_result(**r)["id"] for r in rows]


def oov_summary(d: Path, runs) -> dict:
    """England re-check X-4 (ruling EA-1): the distribution of the per-sample OOV read share over the look's runs,
    from the sealed ``oov_share.parquet`` (computed before the claim). Descriptive."""
    f = Path(d) / "oov_share.parquet"
    if not f.is_file():
        return {"status": "not sealed"}
    v = pd.read_parquet(f).iloc[:, 0].reindex(pd.Index(list(runs))).astype(float)
    v = v[np.isfinite(v.to_numpy())]
    if not len(v):
        return {"status": "no finite share", "n": 0}
    q = v.quantile([0.25, 0.5, 0.75])
    return {"n": int(len(v)), "min": float(v.min()), "quartiles": [float(x) for x in q], "max": float(v.max()),
            "mean": float(v.mean()), "column": "oov_read_share (230-bp windows outside the NEON-dev vocabulary)"}


def score(fr: dict, look: str) -> dict:
    from sentinel.models.microbe_ea import labels as LB
    from sentinel.models.microbe_ea import look as LK
    from sentinel.models.microbe_ea import plan as PL

    d = EA.check_sealed(look)
    EA.assert_no_scoring_rows(look)
    recheck = fr.get("_scoring_code_recheck")         # lead E-1: set by main immediately before scoring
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
             "n_groups": int(groups.nunique()), "device": meta.get("device"),
             "oov_share": oov_summary(d, runs),                  # X-4: in RESULTS.json and the summary row
             "scoring_code_recheck": recheck}                    # E-1: recorded, never refused
    row_ids = log_rows(fr, look, res, err, facts)
    out = {"facts": facts, "results": res, "errors": err, "row_ids": row_ids, "statement": STATEMENT,
           "label_text": LABEL_TEXT}
    (EA.look_dir(look) / "RESULTS.json").write_text(json.dumps(clean(out), indent=1, default=str))
    return {"rows": len(row_ids), "errors": sorted(err), "results_file": str(EA.look_dir(look) / "RESULTS.json"),
            "scoring_code_recheck": recheck}


def score_failed(fr: dict, look: str, error: str) -> None:
    """After the seal, a failure before any part could be scored (e.g. the label file cannot be linked). It is
    recorded as one scoring row and the look is marked scored with the error: the guard allows no rescore, and the
    registry must show the failure."""
    from sentinel.core.registry import log_result

    recheck = fr.get("_scoring_code_recheck")         # lead E-1
    log_result(workstream=EA.WORKSTREAM, experiment=look, model="microbe_ea_look", metric="look_not_scored",
               value=1.0, split=SPLIT["summary"], data_manifests=DATA_MANIFESTS, notes=STATEMENT,
               extra={"error": error[-3000:], "freeze_sha256": fr["_sha256"],
                      "label_text": LABEL_TEXT,           # England re-check Z-1: every scoring row carries N-3
                      "scoring_code_recheck": recheck})
    mark_scored_always(look, {"status": "failed", "error": error[-3000:], "scoring_code_recheck": recheck})


def main(argv=None) -> int:
    from sentinel.core.runlog import TrainingRun

    ap = argparse.ArgumentParser()
    ap.add_argument("--look", default=LOOK, choices=EA.LOOKS)
    a = ap.parse_args(argv)
    require_isolated()
    preload_scoring_modules()             # lead E-1: every England scoring module in memory before the hash check
    fr = EA.load_freeze()                 # lead-written; code hash, ids freeze, design facts and label pin checked
    EA.verify_data_pins(fr)               # before the claim: a mismatch never burns the look
    EA.verify_artifacts(fr)
    if a.look not in fr["looks"]:
        raise EA.ProtectedDataError(f"the freeze has no block for {a.look}")
    names = check_freeze(fr)
    check_lists_against_ids(fr, EA.load_ids(fr))
    from sentinel.models.microbe_ea import counts as CN       # E7: the §4.5 decisions recomputed from the counts

    CN.check_against(fr, EA.load_ids(fr), Path(EA.FREEZE_DIR) / CN.NAME)
    st = check_states(fr, names)
    runs = check_ids(fr)
    pdir, pmeta = check_predictions(fr, names, runs)          # E4: every prediction made before the claim
    cfg = {"look": a.look, "freeze_sha256": fr["_sha256"], "states": st["counts"],
           "predictions": str(pdir), "device_of_predictions": pmeta.get("device")}
    with TrainingRun("M3-microbe", f"{a.look}:look", config=cfg, data=DATA_MANIFESTS, iteration="round3",
                     plan_ref="microbe_ea_protocol.md §5; deviations 02 §5.5", artifacts_dir=str(EA.look_dir(a.look))) as run:
        install_signal_abort()            # E11 / NEON R8: SIGTERM and SIGHUP raise SystemExit
        EA.claim(a.look, fr)
        try:
            predict_and_seal(fr, a.look, pdir, pmeta)
        except BaseException:          # incl. KeyboardInterrupt / SystemExit: the claim is closed, never left open
            EA.abort(a.look, traceback.format_exc())
            raise
        try:                           # E-1 re-verify: the re-check sits inside the try, so any failure is recorded
            fr["_scoring_code_recheck"] = recheck_scoring_code(fr)   # just before scoring; recorded, not refused
            summary = score(fr, a.look)
        except BaseException:          # E11: incl. KeyboardInterrupt/SystemExit/SIGTERM; no rescore exists
            score_failed(fr, a.look, traceback.format_exc())
            raise
        mark_scored_always(a.look, summary)       # lead E-3
        run.metric("rows_logged", summary["rows"])
        run.note(f"parts not scored: {summary['errors'] or 'none'}")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
