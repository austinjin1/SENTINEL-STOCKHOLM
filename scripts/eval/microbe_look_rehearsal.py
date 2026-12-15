# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M3 NEON: the FULL look rehearsal (lead, 2026-12-09, after the I-05 re-review R-1 crash findings).

The look's whole path runs on a synthetic test block built from DEVELOPMENT rows only:
- **The prediction half**, as the claim calls it, once:
  - ``seed_rule.write_p`` for H-M3 on both routes: every model's seed mean and seeds, and the strongest simple
    baselines;
  - ``geo_look.predict`` for H-GEO.
  It runs on one fold per domain (``prefit_look.dev_folds``): each domain's own development rows, predicted by the
  pinned states fitted without that domain.
- **The scoring half**, once per scenario on a fresh sandbox look: claim, seal, then ``microbe_final.score`` (H-M3 on
  both routes, H-GEO, the event track, the time-match sensitivities, every decision row), then
  ``testlook.mark_scored``.

| scenario | edit of the sandbox tables (development rows only) |
|---|---|
| base | none |
| grab_target_under_10 | reserve ``log_doc`` keeps 5 labels (the main loop skips it; the sensitivity still runs) |
| sparse_confirmatory_target | the first reserve target with a strongest-simple-baseline column keeps 12 labels (the
main loop, the baseline comparison and rule B4 all run on 12 rows) |
| route_time_matched | every reserve row but 5 is time-matched |
| geo_short_sensitivity | one GEO target keeps 12 labels, at most 4 of them outside the time-matched chemistry |
| event_without_rows | the target of the first event loses every timeout label (that event has no scorable row) |

**A scenario passes** when all of the following hold:
- every family's decision row is written exactly once (``hm3_targets_passing``, ``hm3_label_eligible``,
  ``hgeo_targets_passing``, ``events_claims``);
- no logged value is non-finite;
- neither the GEO nor the event family is recorded as failed;
- ``score`` and ``mark_scored`` both complete, and ``SCORED.json`` is written;
- **the content is right** (lead R-a):
  - there is exactly one r2 row for each route and target with at least 10 labels in the scenario's tables, and
    for each GEO target with at least 10 labels;
  - each sensitivity row is present unless its target is listed;
  - every event's rows are present unless its event is listed;
  - each status list holds EXACTLY the scenario's edited target (or route), and nothing else. In ``base``, every
    status list is empty.

**The code that ran is recorded** (lead R-b):
- ``testlook.scoring_code_sha256()`` is taken at the start and at the end. The run is refused if either differs from
  the candidate's ``scoring_code_sha256``.
- A copy of this script is kept in the work folder.
- Both hashes, and the script's sha256, are in every result row.

**Nothing real is touched.**
- The scoring half's runs root, registry, processed tables and GEO label file are all temporary.
- The development designs come from ``load_design(allow_holdout=False)``, so no holdout or protected row is read.
- The real registry receives one row per scenario (``log_result``), under ``TrainingRun``.

usage: PYTHONPATH=. python -B scripts/eval/microbe_look_rehearsal.py [--candidate PATH] [--scenarios ...]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sentinel.core import paths  # noqa: E402

LOOK = "M3/test"                        # the sandbox look; its runs root and registry are temporary
EXPERIMENT = "microbe_round3/look_rehearsal"
DECISION = ("hm3_targets_passing", "hm3_label_eligible", "hgeo_targets_passing", "events_claims")
FAILED = ("geo_family_not_scored", "event_track_not_run")
SCENARIOS = ("base", "grab_target_under_10", "sparse_confirmatory_target", "route_time_matched",
             "geo_short_sensitivity", "event_without_rows")
CANDIDATE = REPO / "docs" / "preregistration" / "FREEZE_microbe_candidate.json"


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_driver():
    spec = importlib.util.spec_from_file_location("microbe_final_rehearsal", REPO / "scripts/eval/microbe_final.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_record(path: Path) -> dict:
    """The record to rehearse (the candidate before the freeze), with the two keys a loaded freeze carries."""
    fr = json.loads(Path(path).read_text())
    fr["_path"], fr["_sha256"] = str(path), sha_file(path)
    if not fr.get("scoring_code_sha256"):
        raise SystemExit(f"{path}: the record carries no scoring_code_sha256 (R-b)")
    return fr


@contextmanager
def sandbox(root: Path, fr: dict | None = None):
    """Redirect every path the scoring half writes to or reads labels from, and restore them on exit. The record's
    pinned artefacts that live under the real runs root (e.g. the GEO tier-0 choice file) are copied, byte for byte and
    checked against their pins, to the same place under the sandbox runs root, so the scoring half reads them as the
    look will."""
    from sentinel.data import microbe_geo as G
    from sentinel.models.microbe import testlook as TL

    real_runs = Path(paths.RUNS_ROOT)
    for a, want in ((fr or {}).get("artifacts") or {}).items():
        src = Path(a)
        if src.is_absolute() and real_runs in src.parents and src.is_file():
            if sha_file(src) != want:
                raise SystemExit(f"{src}: differs from its pin in the record")
            dst = root / "runs" / src.relative_to(real_runs)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    saved = {k: getattr(paths, k) for k in ("RUNS_ROOT", "REGISTRY_PATH", "PROCESSED")}
    saved_g, saved_f = G.dataset_dir, TL.FREEZE_DIR
    gdir = root / "geo"
    for d in (root / "runs", root / "processed", gdir, root / "prereg"):
        d.mkdir(parents=True, exist_ok=True)
    paths.RUNS_ROOT, paths.REGISTRY_PATH, paths.PROCESSED = root / "runs", root / "registry.jsonl", root / "processed"
    G.dataset_dir = lambda root=None: gdir
    TL.FREEZE_DIR = root / "prereg"
    try:
        yield gdir
    finally:
        for k, v in saved.items():
            setattr(paths, k, v)
        G.dataset_dir, TL.FREEZE_DIR = saved_g, saved_f


def prediction_half(fr: dict, out: Path) -> dict:
    """The claim's prediction half (``microbe_final.predict_and_seal``), on development folds, into ``out``."""
    from sentinel.data.microbe_geo import GEO_TARGETS
    from sentinel.models.microbe import geo_look as GEO
    from sentinel.models.microbe import prefit_look as PLK
    from sentinel.models.microbe import seed_rule as SR

    designs = PLK.development_designs(fr)
    mans = PLK.load_parts(fr, PLK.P_PARTS)
    xmans = {k[len(PLK.EXTRA):]: v for k, v in PLK.load_extra_parts(
        fr, [q for q in PLK.required_extra_parts(fr) if q.startswith("P:")]).items()}
    out.mkdir(parents=True, exist_ok=True)
    track = fr["model"]["track"]
    PLK.reset_feature_caches()
    folds = {r: PLK.dev_folds(designs["P"], mans[f"P:{r}"], r, track) for r in ("timeout", "reserve")}
    (out / "seeds.json").write_text(json.dumps(SR.write_p(fr, designs["P"], folds, out, mans, xmans)))
    ids = {r: sorted(map(str, np.concatenate([f.test for f in folds[r]]))) for r in folds}
    (out / "test_ids.json").write_text(json.dumps(ids))
    S = designs["P"].samples
    GL = pd.DataFrame(index=pd.Index([], name="sample_id"), columns=list(GEO_TARGETS), dtype=float)
    if fr.get("model_geo"):
        PLK.reset_feature_caches()
        gm = PLK.load_parts(fr, PLK.G_PARTS)
        gf = PLK.dev_folds(designs["G"], gm["G:timeout"], "timeout", fr["model_geo"]["track"])
        GEO.predict(fr, "rehearsal", designs["G"], gf, out)
        gids = json.loads((out / GEO.IDS).read_text())["timeout"]
        GL = designs["G"].samples.loc[gids, list(GEO_TARGETS)].astype(float)
        GL.index.name = "sample_id"
    PLK.reset_feature_caches()
    S.to_parquet(out.parent / "base_samples.parquet")       # kept, so that ``--reuse`` can re-run the scoring half
    GL.to_parquet(out.parent / "base_geo_labels.parquet")
    (out.parent / "base_ids.json").write_text(json.dumps(ids))
    return {"S": S, "GL": GL, "ids": ids}


def reuse(work: Path) -> dict:
    """The prediction half of an earlier rehearsal (same candidate), for a re-run of the scoring half only."""
    return {"S": pd.read_parquet(work / "base_samples.parquet"), "GL": pd.read_parquet(work / "base_geo_labels.parquet"),
            "ids": json.loads((work / "base_ids.json").read_text())}


GRAB = ("log_tn", "log_tp", "log_doc", "log_no3")         # the targets of the time-match sensitivity (I5-1)


def _short(rows: list, S: pd.DataFrame, n_time: int = 8, n_other: int = 4) -> list:
    """Of ``rows`` (all labelled), keep 12: ``n_time`` time-matched and ``n_other`` not. Rows are marked as
    time-matched when too few are. The target is then scored (12 labels) but its sensitivity is short."""
    tm = [i for i in rows if str(S.at[i, "chem_match"]) == "time"]
    other = [i for i in rows if str(S.at[i, "chem_match"]) != "time"]
    need = max(0, n_time - len(tm))
    S.loc[other[:need], "chem_match"] = "time"
    return (tm + other[:need])[:n_time] + other[need:need + n_other]


def edit(scenario: str, S: pd.DataFrame, GL: pd.DataFrame, ids: dict, fr: dict, pred: Path) -> tuple[str, dict]:
    """The scenario's edit of the sandbox tables (in place). Returns what it did, and what each status list must hold
    (lead R-a): ``hm3`` (route|target with no sensitivity estimate), ``geo`` (GEO targets with no sensitivity
    estimate), ``event_target`` (the target whose events have no scorable row)."""
    from sentinel.models.microbe import seed_rule as SR
    from sentinel.models.microbe.design import TARGETS

    want = {"hm3": set(), "geo": set(), "event_target": None}
    if scenario == "base":
        return "none", want
    if scenario == "grab_target_under_10":
        raw = TARGETS["log_doc"][0]
        r = [i for i in ids["reserve"] if np.isfinite(S.at[i, raw])]
        S.loc[r[5:], raw] = np.nan
        want["hm3"] = {"reserve|log_doc"}
        return f"reserve log_doc keeps {min(5, len(r))} of {len(r)} labels", want
    if scenario == "sparse_confirmatory_target":
        cols = list(pd.read_parquet(pred / "reserve__ssb.parquet").columns) if (pred / "reserve__ssb.parquet").is_file() \
            else []
        for t in [c for c in cols if c in GRAB and c not in SR.DESCRIPTIVE]:
            raw = TARGETS[t][0]
            r = [i for i in ids["reserve"] if np.isfinite(S.at[i, raw])]
            if len(r) >= 30:
                keep = _short(r, S)
                S.loc[[i for i in r if i not in set(keep)], raw] = np.nan
                want["hm3"] = {f"reserve|{t}"}
                return f"reserve {t} keeps 12 of {len(r)} labels, 4 outside the time-matched chemistry", want
        raise SystemExit("sparse_confirmatory_target: no reserve grab target with a baseline column has 30 labels")
    if scenario == "route_time_matched":
        r = ids["reserve"]
        S.loc[r, "chem_match"] = "time"
        S.loc[r[:5], "chem_match"] = "parent"
        want["hm3"] = {f"reserve|{g}" for g in GRAB}
        return f"{len(r) - 5} of {len(r)} reserve rows time-matched", want
    if scenario == "geo_short_sensitivity":
        for t in GL.columns:
            lab = list(GL.index[np.isfinite(GL[t].to_numpy(float))])
            if len(lab) < 30:
                continue
            keep = _short(lab, S)
            GL.loc[GL.index.difference(keep), t] = np.nan
            want["geo"] = {t}
            return f"GEO {t} keeps 12 labels, 4 outside the time-matched chemistry", want
        raise SystemExit("geo_short_sensitivity: no GEO target has 30 labels")
    if scenario == "event_without_rows":
        maps = json.loads((paths.REPO_ROOT / fr["event_maps"]).read_text())["events"]
        code, ev = next(iter(maps.items()))
        raw = TARGETS[ev["target"]][0]
        S.loc[ids["timeout"], raw] = np.nan
        want["event_target"] = ev["target"]
        if ev["target"] in GRAB:
            want["hm3"] = {f"timeout|{ev['target']}"}
        return f"event {code}: timeout {ev['target']} loses every label", want
    raise ValueError(f"unknown scenario {scenario}")


def content_checks(rows: list, S: pd.DataFrame, GL: pd.DataFrame, ids: dict, want: dict, maps: dict) -> list[str]:
    """Lead R-a: what the families must hold, from the scenario's own tables. Returns the failures (empty = pass)."""
    from sentinel.models.microbe.design import TARGET_NAMES, TARGETS

    bad = []
    # pre-freeze review E87-a: the oracle counts finite RAW values and shares no code with the scorer's transforms
    Y = pd.DataFrame({t: pd.to_numeric(S[TARGETS[t][0]], errors="coerce") for t in TARGET_NAMES}, index=S.index)
    # The development routes share their rows (``timeout`` and ``reserve`` are the same 1215 development samples, each
    # predicted by its own route's states), so an edit of a target's labels or of chem_match reaches both routes. The
    # expected status lists are therefore derived from the scenario's own edited tables by the scorer's rule (fewer
    # than 10 finite labels outside chem_match == 'time'), and must (a) contain the scenario's edited target or route,
    # (b) be empty in base, and (c) hold nothing else.
    cm = S["chem_match"].astype(str)
    derived_hm3 = {f"{route}|{g}" for route in ids for g in GRAB
                   if (np.isfinite(Y.loc[ids[route], g].to_numpy(float)) & (cm.loc[ids[route]] != "time").to_numpy()).sum() < 10}
    gids = list(GL.index)
    derived_geo = {t for t in GL.columns
                   if np.isfinite(GL[t].to_numpy(float)).sum() >= 10
                   and (np.isfinite(GL[t].to_numpy(float)) & (cm.reindex(gids) != "time").to_numpy()).sum() < 10}
    if not want["hm3"] <= derived_hm3 or not want["geo"] <= derived_geo:
        bad.append(f"the edit did not produce its own status: want {sorted(want['hm3'] | want['geo'])}, "
                   f"derived {sorted(derived_hm3 | derived_geo)}")
    if not want["hm3"] and not want["geo"] and want["event_target"] is None and (derived_hm3 or derived_geo):
        bad.append(f"base: the development tables themselves leave {sorted(derived_hm3 | derived_geo)} without an estimate")
    want = {**want, "hm3": derived_hm3, "geo": derived_geo}
    r2 = [(r["split"], r["target"]) for r in rows if r["metric"] == "r2"]
    if len(r2) != len(set(r2)):
        bad.append("an r2 row is logged twice")
    want_r2 = {(f"M3/test/{route}", t) for route in ids for t in TARGET_NAMES
               if np.isfinite(Y.loc[ids[route], t].to_numpy(float)).sum() >= 10}
    geo_scored = {t for t in GL.columns if np.isfinite(GL[t].to_numpy(float)).sum() >= 10}
    want_r2 |= {("M3/test/geo", t) for t in geo_scored}
    if set(r2) != want_r2:
        bad.append(f"r2 rows: missing {sorted(want_r2 - set(r2))[:8]}, extra {sorted(set(r2) - want_r2)[:8]}")
    dec = {r["metric"]: r.get("extra") or {} for r in rows if r["metric"] in DECISION}
    hm3, geo, ev = (dec.get(k, {}) for k in ("hm3_targets_passing", "hgeo_targets_passing", "events_claims"))
    if hm3.get("targets_not_logged") or geo.get("targets_not_logged"):
        bad.append(f"targets_not_logged: {hm3.get('targets_not_logged')} {geo.get('targets_not_logged')}")
    if hm3.get("sensitivity_failed") or geo.get("sensitivity_failed"):
        bad.append(f"sensitivity_failed: {str(hm3.get('sensitivity_failed'))[:300]} {str(geo.get('sensitivity_failed'))[:300]}")
    if set(hm3.get("sensitivity_not_estimable") or {}) != want["hm3"]:
        bad.append(f"H-M3 sensitivity status {sorted(hm3.get('sensitivity_not_estimable') or {})} != {sorted(want['hm3'])}")
    if set(geo.get("sensitivity_not_estimable") or {}) != want["geo"]:
        bad.append(f"GEO sensitivity status {sorted(geo.get('sensitivity_not_estimable') or {})} != {sorted(want['geo'])}")
    sens = {(r["split"], r["target"]) for r in rows if r["metric"] == "r2_sens_no_time_match"}
    want_sens = {(f"M3/test/{route}/sens_no_time_match", g) for route in ids for g in GRAB
                 if f"{route}|{g}" not in want["hm3"]}
    want_sens |= {("M3/test/geo/sens_no_time_match", t) for t in geo_scored - want["geo"]}
    if sens != want_sens:
        bad.append(f"sensitivity rows: missing {sorted(want_sens - sens)[:8]}, extra {sorted(sens - want_sens)[:8]}")
    claims = ev.get("claims") or {}
    hit = {c for c, e in maps.items() if e["target"] == want["event_target"]}
    want_nl = {f"{c}_brier" for c in hit} | {f"{c}_delta_brier_vs_{x}" for c in hit for x in claims.get(c, {})}
    if set(ev.get("rows_not_logged") or {}) != want_nl:
        bad.append(f"event status {sorted(ev.get('rows_not_logged') or {})} != {sorted(want_nl)}")
    if set(claims) != set(maps):
        bad.append(f"events_claims covers {sorted(claims)}, the maps {sorted(maps)}")
    names = {r["metric"] for r in rows}
    want_ev = {f"{c}_brier" for c in maps if c not in hit} | {f"{c}_delta_brier_vs_{x}" for c in maps if c not in hit
                                                              for x in claims.get(c, {})}
    if not want_ev <= names:
        bad.append(f"event rows missing: {sorted(want_ev - names)[:8]}")
    return bad


def run_scenario(fr: dict, pred: Path, base: dict, scenario: str, root: Path) -> dict:
    from sentinel.models.microbe import testlook as TL

    S, GL = base["S"].copy(), base["GL"].copy()
    with sandbox(root, fr) as gdir:
        what, want = edit(scenario, S, GL, base["ids"], fr, pred)
        for name, frame in (("microbe_wq", S), ("microbe_wq_v1", S.iloc[:0])):
            (paths.PROCESSED / name).mkdir(parents=True, exist_ok=True)
            frame.reset_index(drop=True).to_parquet(paths.PROCESSED / name / "samples.parquet")
        GL.reset_index().to_parquet(gdir / "protected_labels.parquet")
        TL.claim(LOOK, fr)
        shutil.copytree(pred, TL.pred_dir(LOOK))
        TL.seal_predictions(LOOK)
        err, summary, t0 = None, None, time.time()
        try:
            TL.recheck_scoring_code(fr)       # as the look does (lead N-4): the hash, immediately before scoring
            summary = load_driver().score(fr, LOOK)
            TL.mark_scored(LOOK, summary)
        except Exception:
            err = traceback.format_exc()
        rows = [json.loads(x) for x in paths.REGISTRY_PATH.read_text().splitlines() if x.strip()]
        scored = (TL.look_dir(LOOK) / "SCORED.json").is_file()
    counts = {m: sum(r["metric"] == m for r in rows) for m in DECISION}
    nonfinite = [r["metric"] for r in rows if not np.isfinite(r["value"])]
    failed = {r["metric"]: str((r.get("extra") or {}).get("error", ""))[-600:] for r in rows if r["metric"] in FAILED}
    dec = {r["metric"]: r.get("extra") or {} for r in rows if r["metric"] in DECISION}
    maps = json.loads((paths.REPO_ROOT / fr["event_maps"]).read_text())["events"]
    content = content_checks(rows, S, GL, base["ids"], want, maps) if err is None else ["score or mark_scored raised"]
    ok = err is None and scored and all(v == 1 for v in counts.values()) and not nonfinite and not failed and not content
    return {"pass": bool(ok), "edit": what, "expected_status": {k: sorted(v) if isinstance(v, set) else v
                                                               for k, v in want.items()},
            "content_failures": content, "decision_rows": counts, "nonfinite_rows": nonfinite, "failed": failed,
            "error": (err or "")[-1500:], "scored_json": scored, "n_rows": len(rows), "minutes": (time.time() - t0) / 60,
            "statuses": {"hm3": {k: dec.get("hm3_targets_passing", {}).get(k) for k in
                                 ("targets_not_logged", "sensitivity_not_estimable", "sensitivity_failed")},
                         "geo": {k: dec.get("hgeo_targets_passing", {}).get(k) for k in
                                 ("targets_not_logged", "sensitivity_not_estimable", "sensitivity_failed")},
                         "events": {k: dec.get("events_claims", {}).get(k) for k in ("rows_not_logged", "status")}}}


def main(argv=None) -> int:
    from sentinel.core.registry import log_result
    from sentinel.core.runlog import TrainingRun
    from sentinel.models.microbe import testlook as TL

    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default=str(CANDIDATE))
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=SCENARIOS)
    ap.add_argument("--reuse", default=None, help="an earlier rehearsal folder: re-run the scoring half on its "
                                                    "predictions (refused unless it rehearsed the same candidate)")
    ap.add_argument("--reuse-candidate", default=None,
                    help="with --reuse, when the candidate has since been rebuilt: a copy of the candidate that the "
                         "earlier run predicted from (its sha256 must be the earlier run's). Accepted only if every "
                         "input of the prediction half is equal: model, model_geo, data_snapshots, split_sha256 and "
                         "prefit (code_pin_row aside)")
    a = ap.parse_args(argv)
    TL.preload_scoring_modules()             # as the look does (lead N-4): every scoring module before anything runs
    fr = load_record(Path(a.candidate))
    code0 = TL.scoring_code_sha256()          # R-b: the code that runs is the candidate's, or nothing runs
    if code0 != fr["scoring_code_sha256"]:
        raise SystemExit(f"R-b: the scoring code {code0[:12]} is not the candidate's {fr['scoring_code_sha256'][:12]}")
    drv = load_driver()
    drv.check_event_maps(fr)                 # the pre-claim checks of the look that need no claim
    TL.verify_governing(fr)
    TL.verify_artifacts(fr)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    work = paths.RUNS_ROOT / "microbe" / "round3" / "look_rehearsal" / stamp
    cfg = {"candidate": a.candidate, "candidate_sha256": fr["_sha256"], "scenarios": a.scenarios,
           "script_sha256": sha_file(__file__), "work": str(work), "reuse": a.reuse,
           "scoring_code_sha256_start": code0}
    if a.reuse:
        prev = json.loads((Path(a.reuse) / "config.json").read_text())
        if prev["candidate_sha256"] != fr["_sha256"]:
            if not a.reuse_candidate or sha_file(a.reuse_candidate) != prev["candidate_sha256"]:
                raise SystemExit("--reuse: that rehearsal ran on another candidate (give --reuse-candidate)")
            old = json.loads(Path(a.reuse_candidate).read_text())
            same = {k: old.get(k) == fr.get(k) for k in ("model", "model_geo", "data_snapshots", "split_sha256")}
            same["prefit"] = ({k: v for k, v in (old.get("prefit") or {}).items() if k != "code_pin_row"}
                              == {k: v for k, v in (fr.get("prefit") or {}).items() if k != "code_pin_row"})
            if not all(same.values()):
                raise SystemExit(f"--reuse: the prediction half's inputs differ: {same}")
            cfg["reuse_candidate"] = {"sha256": prev["candidate_sha256"], "prediction_inputs_equal": same,
                                      "differing_keys": sorted(k for k in set(old) | set(fr) - {"_path", "_sha256"}
                                                               if not k.startswith("_") and old.get(k) != fr.get(k))}
    work.mkdir(parents=True, exist_ok=True)
    shutil.copy2(__file__, work / Path(__file__).name)              # R-b: the script that ran, kept with its results
    (work / "config.json").write_text(json.dumps(cfg, indent=1))
    results = {}
    with TrainingRun("M3-microbe", "microbe_round3:look_rehearsal", config=cfg, data=["microbe_wq", "microbe_wq_geo"],
                     iteration="round3", artifacts_dir=str(work),
                     plan_ref="lead 2026-12-09: FULL look rehearsal before the freeze (I-05 re-review R-1)") as run:
        src = Path(a.reuse) if a.reuse else work
        base = reuse(src) if a.reuse else prediction_half(fr, work / "predictions")
        for sc in a.scenarios:
            results[sc] = run_scenario(fr, src / "predictions", base, sc, work / sc)
            print(sc, json.dumps({k: results[sc][k] for k in ("pass", "edit", "decision_rows", "failed",
                                                              "content_failures")}, default=str), flush=True)
            run.metric(f"{sc}_pass", float(results[sc]["pass"]))
        cfg["scoring_code_sha256_end"] = TL.scoring_code_sha256()
        if cfg["scoring_code_sha256_end"] != code0:                    # R-b: nothing changed under the run
            for res in results.values():
                res["pass"] = False
                res.setdefault("content_failures", []).append("the scoring code changed during the rehearsal")
        (work / "rehearsal_results.json").write_text(json.dumps(results, indent=1, default=str))
    for sc, res in results.items():          # the real registry, after every sandbox is closed
        for metric, value in (("scenario_pass", float(res["pass"])),
                              ("decision_rows_written", float(sum(res["decision_rows"].values())))):
            row = log_result(workstream="M3-microbe", experiment=EXPERIMENT, model=fr["model"]["name"],
                             metric=metric, value=value, split=f"rehearsal/{sc}",
                             data_manifests=["microbe_wq", "microbe_wq_geo"],
                             extra={**res, "scenario": sc, "expected_decision_rows": len(DECISION), **cfg},
                             notes="M3 FULL look rehearsal on development rows (sandbox); lead 2026-12-09, R-a, R-b")
            print("logged", sc, metric, value, row["id"])
    return 0 if all(r["pass"] for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
