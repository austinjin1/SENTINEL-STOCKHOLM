#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""SENTINEL-Microbe single-pass test scorer (protocol §8–§9; events protocol §7). DO NOT RUN without a
lead-written ``docs/preregistration/FREEZE_microbe.json`` (status FROZEN, authorised_by).

Look ``M3/test`` contains both H-M3 routes (16 hypotheses = 8 targets × 2 routes, Holm per resampling unit). Per
``docs/preregistration/microbe_round3_deviations_01.md`` (option 2) NOTHING is fitted inside the claim: every
per-domain final model below was fitted before the claim by ``scripts/eval/microbe_prefit.py`` and is loaded from its
pinned state (``sentinel/models/microbe/prefit.py``); the H-GEO family is predicted and scored by
``sentinel/models/microbe/geo_look.py`` in the same look:
* ``timeout``: for each NEON domain g, fit the frozen configuration on development events outside g
  (plus .001 2017–18 rows outside g if the frozen track is ``lodo_x001``); predict holdout events
  (collect date ≥ 2024-01-01) in g.
* ``reserve``: for each domain g, fit on .002 development events outside g (descriptors disabled); predict
  the reserved DP1.20141.001 events (< 2017-01-01) in g.
Every model and comparator comes from the freeze file, never from the command line. The guard sequence is
in ``sentinel/models/microbe/testlook.py``. The event track (``timeout`` route, frozen σ/Platt maps) never fails
the primary look: errors are recorded as ``event_track_not_run``.

    python -B scripts/eval/microbe_final.py                      # claim -> predict -> seal -> score
    python -B scripts/eval/microbe_final.py --rescore-from-saved # only if sealed and no scoring rows exist

**Runbook (review of 2026-12-07, R8).** Never run the look under ``timeout`` or any wrapper that signals it: the
look's job time is bounded by the pre-claim checks and the pinned states, not by a kill. SIGTERM and SIGHUP are
turned into ``SystemExit`` before the claim, so that a signal still runs the abort path.

**Pre-claim checks (review R1–R6, ``sentinel/models/microbe/prefit_look.py``).** Coverage of every unit the FREEZE
needs; code-pin and data ties of every state; training rows; the closed pre-fit record; a load-and-predict rehearsal
on development rows against the development OOF and the closed rehearsal. Any failure refuses the look before the
claim. Inside the claim the P path reads only the P manifests; the G manifest is read only inside the GEO ``try``.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sentinel.models.microbe import testlook as TL

N_JOBS = 4                     # host CPU rule of 2026-12-08 (thread cap 4); n_jobs does not change a fitted state


def _folds(S: pd.DataFrame, route: str, track: str):
    from sentinel.models.microbe.splits import Fold

    src = S["source_product"].astype(str)
    dom = S["domain_id"].astype(str)
    date = pd.to_datetime(S["collect_date"])
    v2, v1 = src == "DP1.20141.002", src == "DP1.20141.001"
    dev2 = v2 & (date < pd.Timestamp("2024-01-01"))
    hold = v2 & (date >= pd.Timestamp("2024-01-01"))
    dev1 = v1 & (date >= pd.Timestamp("2017-01-01"))
    resv = v1 & (date < pd.Timestamp("2017-01-01"))
    folds = []
    for g in sorted(dom.unique()):
        if route == "timeout":
            tr = (dev2 | (dev1 if track == "lodo_x001" else False)) & (dom != g)
            te = hold & (dom == g)
        else:
            tr = dev2 & (dom != g)
            te = resv & (dom == g)
        if te.sum() and tr.sum():
            f = Fold(f"{route}|domain={g}", S.index[tr].to_numpy(), S.index[te].to_numpy())
            assert not set(dom[f.train]) & {g} and not (date[f.train] >= pd.Timestamp("2024-01-01")).any()
            assert not ((src[f.train] == "DP1.20141.001") & (date[f.train] < pd.Timestamp("2017-01-01"))).any()
            folds.append(f)
    return folds


def predict_and_seal(fr: dict, look: str) -> None:
    from sentinel.models.microbe.design import TARGET_NAMES, load_design

    design = load_design(allow_holdout=True, with_release_v1=True)       # requires the open claim
    m = fr["model"]
    names = [m["name"]] + list(m["comparators"])
    out = TL.pred_dir(look)
    out.mkdir(parents=True, exist_ok=True)
    from sentinel.models.microbe import prefit as PF

    from sentinel.models.microbe import prefit_look as PLK

    mans = PLK.load_parts(fr, PLK.P_PARTS)   # review R5: the P path never reads the G manifest
    from sentinel.models.microbe import prefit_extra as PX

    xmans = {k[len(PLK.EXTRA):]: v for k, v in PLK.load_extra_parts(
        fr, [q for q in PLK.required_extra_parts(fr) if q.startswith("P:")]).items()}
    from sentinel.models.microbe import seed_rule as SR

    seeds_rec: dict = {"P": {}, "ssb": {}}
    for route in ("timeout", "reserve"):
        folds = _folds(design.samples, route, m["track"])
        seeds_rec["P"][route] = {}
        for nm in names:                 # ruling B4: every seed is sealed beside the seed mean
            mean, per = SR.predict_pinned_seeds(fr, "P", route, nm, design, folds, mans)
            mean[list(TARGET_NAMES)].to_parquet(out / f"{route}__{nm}.parquet")
            for s, f in per.items():
                f[list(TARGET_NAMES)].to_parquet(out / f"{route}__{nm}__seed{s}.parquet")
            seeds_rec["P"][route][nm] = sorted(per)
        # deviations 02: each non-descriptive target's strongest simple baseline, from its pinned states
        bm, bs, bseeds = PX.predict_baselines(fr, "P", route, design, folds, mans, xmans)
        bm.to_parquet(out / f"{route}__ssb.parquet")
        for s, f in bs.items():
            f.to_parquet(out / f"{route}__ssb__seed{s}.parquet")
        seeds_rec["ssb"][route] = bseeds
    (out / "seeds.json").write_text(json.dumps(seeds_rec))
    ids = {r: sorted(map(str, np.concatenate([f.test for f in _folds(design.samples, r, m["track"])])))
           for r in ("timeout", "reserve")}
    (out / "test_ids.json").write_text(json.dumps(ids))
    if fr.get("model_geo"):          # H-GEO (amendment §7.7): predicted and sealed with H-M3, timeout route only
        from sentinel.data.microbe_geo import ProtectedRowError
        from sentinel.models.microbe import geo_look as GEO

        try:
            GEO.predict(fr, look, design, _folds(design.samples, "timeout", fr["model_geo"]["track"]), out)
        except (TL.ProtectedDataError, ProtectedRowError):
            raise                    # an integrity refusal aborts the look
        except Exception:            # any other GEO failure never aborts the primary family; reported as not run
            (out / GEO.NOT_RUN).write_text(json.dumps({"error": traceback.format_exc()[-3000:]}))
    TL.seal_predictions(look)        # holdout access closes here


def score(fr: dict, look: str) -> dict:
    from sentinel.core.registry import log_result
    from sentinel.eval.bootstrap import holm_bonferroni
    from sentinel.models.microbe import evaluate as E
    from sentinel.models.microbe.design import TARGET_NAMES, add_targets
    from sentinel.core import paths

    d = TL.check_sealed(look)
    TL.assert_no_scoring_rows(look)
    geo_labels, geo_err = None, None
    if fr.get("model_geo"):          # GEO labels are read once, inside the scoring window, before any scoring row
        from sentinel.models.microbe import geo_look as GEO

        if (d / GEO.NOT_RUN).exists():
            geo_err = "GEO family not run at prediction: " + (d / GEO.NOT_RUN).read_text()[-1500:]
        else:
            try:
                geo_labels = GEO.scoring_labels(look, fr)
            except Exception:
                geo_err = traceback.format_exc()
    m = fr["model"]
    S = pd.concat([pd.read_parquet(paths.PROCESSED / n / "samples.parquet") for n in ("microbe_wq", "microbe_wq_v1")])
    S = add_targets(S).set_index("sample_id", drop=False)      # labels only; predictions come from the sealed files
    n_hyp = 2 * len(TARGET_NAMES)
    res, pv = {}, {"site": {}, "domain": {}}
    for route in ("timeout", "reserve"):
        P = {nm: pd.read_parquet(d / f"{route}__{nm}.parquet") for nm in [m["name"]] + list(m["comparators"])}
        idx = P[m["name"]].index
        Sx = S.loc[idx]
        dom, site = Sx["domain_id"].astype(str), Sx["site_id"].astype(str)
        for t in TARGET_NAMES:
            y = Sx[t].to_numpy(float)
            if np.isfinite(y).sum() < 10:
                continue
            sm = E.summary(y, P[m["name"]][t].to_numpy(float), dom.to_numpy())
            ci = E.cis(y, P[m["name"]][t].to_numpy(float), dom.to_numpy(), site.to_numpy(), n_boot=2000)
            rec = {"r2": sm["r2"], "ci": ci["r2"], "n": sm["n"], "vs": {}}
            for ref in m["pass_refs"][t] if isinstance(m["pass_refs"], dict) else m["pass_refs"]:
                pr = P[ref][t] if ref in P else None
                if pr is None:
                    continue
                a = E.paired_vs(y, P[m["name"]][t], pr, dom, site, n_boot=2000)
                b = E.paired_vs(y, P[m["name"]][t], pr, dom, dom, n_boot=2000)
                rec["vs"][ref] = {"diff": a["diff"], "ci_site": [a["ci_low"], a["ci_high"]], "p_site": a["p_value"],
                                  "ci_domain": [b["ci_low"], b["ci_high"]], "p_domain": b["p_value"]}
                pv["site"][(route, t, ref)] = a["p_value"]
                pv["domain"][(route, t, ref)] = b["p_value"]
            res[(route, t)] = rec
    # Holm over the 16 (route, target) hypotheses, per comparator and resampling unit
    refs = sorted({k[2] for k in pv["site"]})
    passed = {}
    for ref in refs:
        rej = {u: holm_bonferroni({f"{k[0]}|{k[1]}": v for k, v in pv[u].items() if k[2] == ref and np.isfinite(v)})
               for u in ("site", "domain")}
        for (route, t), rec in res.items():
            if ref in rec["vs"]:
                key = f"{route}|{t}"
                rec["vs"][ref]["holm_both"] = bool(rej["site"].get(key) and rej["domain"].get(key)
                                                   and rec["vs"][ref]["diff"] > 0)
    for (route, t), rec in res.items():
        passed[f"{route}|{t}"] = bool(rec["vs"]) and all(v.get("holm_both") for v in rec["vs"].values())
    hm3 = {r: sum(v for k, v in passed.items() if k.startswith(r)) for r in ("timeout", "reserve")}
    # deviations 02: the candidate against each target's strongest simple baseline (Holm across the (route, target)
    # hypotheses, site and domain units). A label is eligible only with a pass here as well; log_tn, log_doc and
    # log_no3 are descriptive.
    from sentinel.models.microbe import prefit_extra as PX

    recs = {}
    for route in ("timeout", "reserve"):
        f = d / f"{route}__ssb.parquet"
        if not f.is_file():
            continue
        Bp = pd.read_parquet(f)
        P0 = pd.read_parquet(d / f"{route}__{m['name']}.parquet")
        Sx = S.loc[P0.index]
        dom, site = Sx["domain_id"].astype(str), Sx["site_id"].astype(str)
        for t in TARGET_NAMES:
            if (route, t) in res and t in Bp.columns and t not in PX.DESCRIPTIVE:
                recs[(route, t)] = (Sx[t].to_numpy(float), P0[t], Bp[t].reindex(P0.index), dom, site)
    ssb = PX.ssb_compare(recs, 2000)
    # ruling B4: every candidate seed against every seed of every comparator (references and the baseline), the
    # same paired test at both units, Holm across the 16 hypotheses per (comparator, seed pair, unit)
    from sentinel.models.microbe import seed_rule as SR

    sj = json.loads((d / "seeds.json").read_text()) if (d / "seeds.json").is_file() else {"P": {}, "ssb": {}}
    cache: dict = {}

    def seed_frame(route, nm, s):
        k = (route, nm, s)
        if k not in cache:
            cache[k] = pd.read_parquet(d / f"{route}__{nm}__seed{s}.parquet")
        return cache[k]

    hyps = {}
    for (route, t), rec in res.items():
        sp = sj["P"].get(route, {})
        if m["name"] not in sp:
            continue
        P0 = pd.read_parquet(d / f"{route}__{m['name']}.parquet")
        Sx = S.loc[P0.index]
        dom, site = Sx["domain_id"].astype(str), Sx["site_id"].astype(str)
        cs = {s: seed_frame(route, m["name"], s)[t] for s in sp[m["name"]]}
        refs = {ref: {s: seed_frame(route, ref, s)[t] for s in sp.get(ref, [])} for ref in rec["vs"]}
        bseeds = (sj["ssb"].get(route) or {}).get(t)
        if t not in PX.DESCRIPTIVE and bseeds:
            refs["strongest_simple_baseline"] = {s: seed_frame(route, "ssb", s)[t].reindex(P0.index) for s in bseeds}
        hyps[(route, t)] = (Sx[t].to_numpy(float), dom, site, cs, refs)
    b4 = SR.b4_check(hyps, 2000)
    for (route, t), rec in res.items():
        rec["vs_ssb"] = ssb.get((route, t)) or {"status": "descriptive (deviations 02 §4.2)" if t in PX.DESCRIPTIVE
                                                 else "no baseline prediction"}
        rec["b4"] = b4.get((route, t)) or {"pass": False, "status": "no per-seed predictions"}
        rec["label_eligible"] = bool(passed[f"{route}|{t}"] and (ssb.get((route, t)) or {}).get("holm_both")
                                     and rec["b4"]["pass"])
    lab = m["name"]
    for (route, t), rec in res.items():
        log_result(workstream=TL.WORKSTREAM, experiment=look, model=lab, metric="r2", value=rec["r2"], target=t,
                   ci_low=rec["ci"]["ci_low"], ci_high=rec["ci"]["ci_high"], ci_method="cluster bootstrap B=2000, unit=site",
                   split=f"M3/test/{route}", n=rec["n"], data_manifests=["microbe_wq", "microbe_wq_v1"],
                   extra={"vs": rec["vs"], "passes_all_refs": passed[f"{route}|{t}"], "n_hypotheses": n_hyp,
                          "vs_strongest_simple_baseline": rec["vs_ssb"], "b4_seeds": rec["b4"],
                          "label_eligible": rec["label_eligible"], "freeze_sha256": fr["_sha256"]})
    log_result(workstream=TL.WORKSTREAM, experiment=look, model=lab, metric="hm3_targets_passing",
               value=float(max(hm3.values())), split="M3/test", data_manifests=["microbe_wq", "microbe_wq_v1"],
               extra={"by_route": hm3, "pass": any(v >= 2 for v in hm3.values()), "passed": passed})
    eligible = sorted(f"{r}|{t}" for (r, t), rec in res.items() if rec["label_eligible"])
    log_result(workstream=TL.WORKSTREAM, experiment=look, model=lab, metric="hm3_label_eligible", value=float(len(eligible)),
               split="M3/test", data_manifests=["microbe_wq", "microbe_wq_v1"],
               extra={"eligible": eligible, "descriptive_targets": list(PX.DESCRIPTIVE),
                      "rule": "an H-M3 pass, a Holm pass over the strongest simple baseline (deviations 02) and "
                              "every seed against every comparator seed (ruling B4)"})
    summary = {"hm3_by_route": hm3, "hm3_pass": any(v >= 2 for v in hm3.values()), "label_eligible": eligible}
    if fr.get("model_geo"):          # H-GEO rows after the H-M3 rows; a GEO failure never fails the primary look
        try:
            if geo_labels is None:
                raise RuntimeError(geo_err or "no GEO labels")
            summary["geo"] = GEO.score(fr, look, d, geo_labels)
        except Exception:
            err = traceback.format_exc() if geo_labels is not None else str(geo_err)
            GEO.record_not_scored(look, err)
            summary["geo"] = {"status": "not scored", "error": err[-1000:]}
    try:
        summary["events"] = score_events(fr, look, d, S)
    except Exception:      # never fails the primary look
        err = traceback.format_exc()
        TL.record_event_track_not_run(look, err)
        summary["events"] = {"status": "not run", "error": err[-1000:]}
    return summary


def score_events(fr: dict, look: str, d: Path, S: pd.DataFrame) -> dict:
    from sentinel.core.registry import log_result
    from sentinel.eval import events as EV
    from sentinel.events import microbe as ME

    maps = json.loads(Path(TL.paths.REPO_ROOT / fr["event_maps"]).read_text())
    m = fr["model"]
    P = {nm: pd.read_parquet(d / f"timeout__{nm}.parquet") for nm in [m["name"]] + list(m["comparators"])}
    idx = P[m["name"]].index
    Sx = S.loc[idx]
    out = {}
    for code, mp_all in maps.items():
        y = ME.labels(Sx, code)
        probs = {}
        for nm, mp in mp_all.items():
            mu = P[nm].loc[idx, mp["target"]].to_numpy(float)
            p_raw = EV.exceedance_probability(EV.Gaussian(mu, np.full(mu.shape, mp["sigma"]), space=mp["space"]),
                                              ME.event_def(code))
            a, b = mp["platt"].get("a", np.nan), mp["platt"].get("b", np.nan)
            ok = np.isfinite(a) and abs(a) <= ME.PLATT_MAX_SLOPE and np.isfinite(b)
            probs[nm] = EV.Calibrator("platt", mp["platt"]).transform(p_raw) if ok else p_raw
        dom = Sx["domain_id"].astype(str).to_numpy()
        site = Sx["site_id"].astype(str).to_numpy()
        rec = {"model": {u: EV.state_metrics(y, probs[m["name"]], groups=g) for u, g in (("domain", dom), ("site", site))},
               "paired": {c: {u: EV.compare_routes(y, probs[m["name"]], probs[c], groups=g)
                              for u, g in (("domain", dom), ("site", site))} for c in probs if c != m["name"]}}
        out[code] = rec
        br = rec["model"]["domain"]["brier"]
        log_result(workstream=TL.WORKSTREAM, experiment="microbe_events_test", model=m["name"], metric=f"{code}_brier",
                   value=br["point"], ci_low=br["ci_low"], ci_high=br["ci_high"], split="M3/test/timeout",
                   ci_method="cluster bootstrap B=2000, unit=domain", data_manifests=["microbe_wq"],
                   extra={"auprc": rec["model"]["domain"]["auprc"], "site": rec["model"]["site"]["brier"],
                          "paired": {c: v["domain"]["delta_brier"] for c, v in rec["paired"].items()}})
    return {"status": "scored", "events": list(out)}


def install_signal_abort() -> None:
    """SIGTERM and SIGHUP raise ``SystemExit`` (review R8), so the ``BaseException`` handler aborts the claim instead
    of leaving it open under a dead pid."""
    import signal

    def _raise(signum, frame):
        raise SystemExit(f"signal {signum} received during the look")

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _raise)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--look", default="M3/test", choices=TL.LOOKS)
    ap.add_argument("--rescore-from-saved", action="store_true")
    a = ap.parse_args(argv)
    fr = TL.load_freeze()                 # lead-written freeze only; code hash checked
    TL.verify_data_pins(fr)               # before the claim: a mismatch never burns the look
    TL.verify_artifacts(fr)
    if not a.rescore_from_saved:     # deviations 01 + review R1–R6: every check before the claim, never after
        from sentinel.models.microbe import prefit_look as PLK

        print(json.dumps(PLK.check_before_claim(fr), indent=1, default=str)[:4000], flush=True)
    if a.look not in fr["looks"]:
        raise TL.ProtectedDataError(f"the freeze has no block for {a.look}")
    if a.rescore_from_saved:
        TL.assert_no_scoring_rows(a.look)
    else:
        install_signal_abort()            # review R8: a signal reaches the BaseException abort below
        TL.claim(a.look, fr)
        try:
            predict_and_seal(fr, a.look)
        except BaseException:          # incl. KeyboardInterrupt / SystemExit: the claim is closed, never left open
            TL.abort(a.look, traceback.format_exc())
            raise
    summary = score(fr, a.look)
    TL.mark_scored(a.look, summary)
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
