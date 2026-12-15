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
    from sentinel.models.microbe.design import load_design
    from sentinel.models.microbe.prefit_look import reset_feature_caches

    reset_feature_caches()            # NEON delta review B-5: no table cached from a development design
    design = load_design(allow_holdout=True, with_release_v1=True)       # requires the open claim
    m = fr["model"]
    out = TL.pred_dir(look)
    out.mkdir(parents=True, exist_ok=True)
    from sentinel.models.microbe import prefit_look as PLK

    mans = PLK.load_parts(fr, PLK.P_PARTS)   # review R5: the P path never reads the G manifest
    xmans = {k[len(PLK.EXTRA):]: v for k, v in PLK.load_extra_parts(
        fr, [q for q in PLK.required_extra_parts(fr) if q.startswith("P:")]).items()}
    from sentinel.models.microbe import seed_rule as SR

    # ruling B4 (every seed sealed beside the seed mean) and deviations 02 (each non-descriptive target's strongest
    # simple baseline), written by the same function that the pre-claim exercise runs (NEON delta review B-2)
    seeds_rec = SR.write_p(fr, design, {r: _folds(design.samples, r, m["track"]) for r in ("timeout", "reserve")},
                           out, mans, xmans)
    (out / "seeds.json").write_text(json.dumps(seeds_rec))
    ids = {r: sorted(map(str, np.concatenate([f.test for f in _folds(design.samples, r, m["track"])])))
           for r in ("timeout", "reserve")}
    (out / "test_ids.json").write_text(json.dumps(ids))
    if fr.get("model_geo"):          # H-GEO (amendment §7.7): predicted and sealed with H-M3, timeout route only
        from sentinel.data.microbe_geo import ProtectedRowError
        from sentinel.models.microbe import geo_look as GEO

        try:
            reset_feature_caches()   # B-5: the G family's design (GEO targets attached) follows the P family's
            GEO.predict(fr, look, design, _folds(design.samples, "timeout", fr["model_geo"]["track"]), out)
        except (TL.ProtectedDataError, ProtectedRowError):
            raise                    # an integrity refusal aborts the look
        except Exception:            # any other GEO failure never aborts the primary family; reported as not run
            (out / GEO.NOT_RUN).write_text(json.dumps({"error": traceback.format_exc()[-3000:]}))
    TL.seal_predictions(look)        # holdout access closes here


HM3_ROLES = ("tier0", "rf_genus", "xgb_genus", "fusion", "context_genus")


def hm3_role(ref: str, tier0_model: str) -> str:
    """The reference ROLE of an H-M3 comparator (pre-freeze review F-1). The frozen ``pass_refs`` fill each role with a
    different model per target (tier-0: ``global_mean`` or ``context_ridge``; RF: ``rf_clr`` or ``rf_clr_tuned``; ...),
    so the Holm families must be keyed by role, not by model name."""
    if ref == tier0_model:
        return "tier0"
    if ref.startswith("ens_"):
        return "fusion"
    if ref.endswith("_context"):
        return "context_genus"
    if ref.startswith("rf_"):
        return "rf_genus"
    if ref.startswith("xgb_"):
        return "xgb_genus"
    raise ValueError(f"{ref}: no H-M3 reference role")


def hm3_roles(fr: dict, tier0_choice: dict) -> dict:
    """{target: {role: model}} from the frozen ``pass_refs``; one model per role per target, or a refusal."""
    from sentinel.models.microbe.design import TARGET_NAMES

    m = fr["model"]
    out = {}
    for t in TARGET_NAMES:
        refs = m["pass_refs"][t] if isinstance(m["pass_refs"], dict) else m["pass_refs"]
        roles = {}
        for ref in refs:
            r = hm3_role(ref, tier0_choice[t]["model"])
            if r in roles:
                raise ValueError(f"H-M3 {t}: two references in role {r}: {roles[r]}, {ref}")
            roles[r] = ref
        out[t] = roles
    return out


def holm_fixed(pvals: dict, family: list) -> tuple[dict, list]:
    """Holm over a FIXED family (pre-freeze review G-1): every key of ``family`` is in it; a key with no finite p (too
    few labels, no test) enters with p = 1, so it is not rejected and m never shrinks. Returns (rejections, filled)."""
    from sentinel.eval.bootstrap import holm_bonferroni

    fam = {k: 1.0 for k in family}
    filled = []
    for k in family:
        p = pvals.get(k)
        if p is not None and np.isfinite(p):
            fam[k] = float(p)
        else:
            filled.append(k)
    return holm_bonferroni(fam), filled


def score(fr: dict, look: str) -> dict:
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
    # Holm over the 16 stamped (route, target) hypotheses (protocol §C1, microbe_protocol.md:255-259), per reference
    # ROLE and resampling unit, with m FIXED at 16 (pre-freeze review F-1 and G-1, lead ruling option a): a
    # hypothesis with too few labels, no test or a NaN p stays in the family as not rejected, and is recorded.
    tier0_choice = json.loads((paths.RUNS_ROOT / "microbe" / "cv" / "lodo" / "tier0_best_choice.json").read_text())
    roles = hm3_roles(fr, tier0_choice)
    family = [f"{route}|{t}" for route in ("timeout", "reserve") for t in TARGET_NAMES]
    passed, holm_filled = {}, {}
    for role in HM3_ROLES:
        if not any(role in roles[t] for t in TARGET_NAMES):
            continue
        rej = {}
        for u in ("site", "domain"):
            pvals = {f"{route}|{t}": pv[u].get((route, t, roles[t][role])) for route in ("timeout", "reserve")
                     for t in TARGET_NAMES if role in roles[t]}
            rej[u], holm_filled[f"{role}|{u}"] = holm_fixed(pvals, family)
        for (route, t), rec in res.items():
            ref = roles[t].get(role)
            if ref in rec["vs"]:
                key = f"{route}|{t}"
                rec["vs"][ref].update(role=role, holm_m=len(family),
                                      holm_both=bool(rej["site"].get(key) and rej["domain"].get(key)
                                                     and rec["vs"][ref]["diff"] > 0))
    for (route, t), rec in res.items():               # every role's comparison must pass (intersection-union)
        need = set(roles[t].values())
        passed[f"{route}|{t}"] = bool(rec["vs"]) and set(rec["vs"]) >= need and all(
            v.get("holm_both") for v in rec["vs"].values())
    not_scored = sorted(k for k in family if tuple(k.split("|")) not in res)   # G-1: counted as not rejected
    hm3 = {r: sum(v for k, v in passed.items() if k.startswith(r)) for r in ("timeout", "reserve")}
    # protocol §2.2 (I-05 review I5-1): the registered sensitivity analysis without the ±24 h time-matched grab
    # chemistry, computed in this single pass (the labels are never re-read). It is DESCRIPTIVE: it runs inside
    # ``TL.descriptive_sensitivity`` when the rows are built below, so it can never stop the H-M3 family (I-05
    # re-review R-1 item 3).
    from sentinel.models.microbe import seed_rule as SR

    def route_sensitivity(route):
        P = {nm: pd.read_parquet(d / f"{route}__{nm}.parquet") for nm in [m["name"]] + list(m["comparators"])}
        refs_t = {t: [r for r in (m["pass_refs"][t] if isinstance(m["pass_refs"], dict) else m["pass_refs"])
                      if r in P] for t in GRAB}
        return SR.time_match_sensitivity(S, P, m["name"], refs_t, GRAB)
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
            if (route, t) in res and t in Bp.columns and t not in SR.DESCRIPTIVE:
                recs[(route, t)] = (Sx[t].to_numpy(float), P0[t], Bp[t].reindex(P0.index), dom, site)
    ssb = PX.ssb_compare(recs, 2000)
    # ruling B4: every candidate seed against every seed of every comparator (references and the baseline), the
    # same paired test at both units, Holm across the 16 hypotheses per (comparator, seed pair, unit)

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
        refs = {hm3_role(ref, tier0_choice[t]["model"]): {s: seed_frame(route, ref, s)[t] for s in sp.get(ref, [])}
                for ref in rec["vs"]}                  # F-1: keyed by ROLE, as the seed-mean test and H-GEO (B-1)
        bseeds = (sj["ssb"].get(route) or {}).get(t)
        if t not in SR.DESCRIPTIVE and bseeds:
            refs["strongest_simple_baseline"] = {s: seed_frame(route, "ssb", s)[t].reindex(P0.index) for s in bseeds}
        hyps[(route, t)] = (Sx[t].to_numpy(float), dom, site, cs, refs)
    b4 = SR.b4_check(hyps, 2000, family_keys=[(r, t) for r in ("timeout", "reserve") for t in TARGET_NAMES])
    for (route, t), rec in res.items():
        rec["vs_ssb"] = ssb.get((route, t)) or {"status": "descriptive (deviations 02 §4.2; 06)" if t in SR.DESCRIPTIVE
                                                 else "no baseline prediction"}
        rec["b4"] = b4.get((route, t)) or {"pass": False, "status": "no per-seed predictions"}
        rec["label_eligible"] = bool(passed[f"{route}|{t}"] and (ssb.get((route, t)) or {}).get("holm_both")
                                     and rec["b4"]["pass"])
    lab = m["name"]
    # I-05 re-review R-1, applied to H-M3: every row is built and checked before the first is logged
    # (``TL.log_family``). No NaN row is ever logged: a target without a finite R² is listed on the decision row
    # (``hm3_targets_passing``), and so is each sensitivity record without an estimate, and any sensitivity failure.
    base = {"workstream": TL.WORKSTREAM, "experiment": look, "model": lab, "data_manifests": ["microbe_wq", "microbe_wq_v1"]}
    rows, not_logged = [], {}
    for (route, t), rec in res.items():
        if not TL.finite(rec["r2"]):
            not_logged[f"{route}|{t}"] = f"R² not finite ({rec['r2']!r})"
            continue
        rows.append(dict(base, metric="r2", value=rec["r2"], target=t, ci_low=rec["ci"]["ci_low"],
                         ci_high=rec["ci"]["ci_high"], ci_method="cluster bootstrap B=2000, unit=site",
                         split=f"M3/test/{route}", n=rec["n"],
                         extra={"vs": rec["vs"], "passes_all_refs": passed[f"{route}|{t}"], "n_hypotheses": n_hyp,
                                "vs_strongest_simple_baseline": rec["vs_ssb"], "b4_seeds": rec["b4"],
                                "label_eligible": rec["label_eligible"], "freeze_sha256": fr["_sha256"],
                                "label_text": TL.LABEL_TEXT}))
    sens, sens_not_est, sens_failed = {}, {}, {}
    for route in ("timeout", "reserve"):             # I5-1: descriptive rows of the time-match sensitivity
        sens[route], sr, ne, failed = TL.descriptive_sensitivity(
            lambda route=route: route_sensitivity(route),
            lambda sn, route=route: TL.sensitivity_rows(sn, base, f"M3/test/{route}/sens_no_time_match", {
                "rule": "protocol §2.2 sensitivity (chem_match != 'time')", "freeze_sha256": fr["_sha256"]}))
        rows += sr
        sens_not_est.update({f"{route}|{t}": v for t, v in ne.items()})
        if failed:
            sens_failed[route] = failed
    rows.append(dict(base, metric="hm3_targets_passing", value=float(max(hm3.values())), split="M3/test",
                     extra={"by_route": hm3, "pass": any(v >= 2 for v in hm3.values()), "passed": passed,
                            "holm": {"grouping": "reference role (pre-freeze review F-1)", "m": len(family),
                                     "roles": roles, "filled_as_not_rejected": holm_filled,
                                     "hypotheses_not_scored": not_scored},
                            "label_text": TL.LABEL_TEXT, "targets_not_logged": not_logged,
                            "sensitivity_not_estimable": sens_not_est, "sensitivity_failed": sens_failed}))
    eligible = sorted(f"{r}|{t}" for (r, t), rec in res.items() if rec["label_eligible"])
    rows.append(dict(base, metric="hm3_label_eligible", value=float(len(eligible)), split="M3/test",
                     extra={"eligible": eligible, "descriptive_targets": list(SR.DESCRIPTIVE),
                            "rule": "an H-M3 pass, a Holm pass over the strongest simple baseline (deviations 02) and "
                                    "every seed against every comparator seed (ruling B4)", "label_text": TL.LABEL_TEXT}))
    TL.log_family(rows)
    summary = {"hm3_by_route": hm3, "hm3_pass": any(v >= 2 for v in hm3.values()), "label_eligible": eligible,
               "sensitivity_no_time_match": sens, "sensitivity_not_estimable": sens_not_est,
               "sensitivity_failed": sens_failed, "targets_not_logged": not_logged, "label_text": TL.LABEL_TEXT}
    if fr.get("model_geo"):          # H-GEO rows after the H-M3 rows; a GEO failure never fails the primary look
        try:
            if geo_labels is None:
                raise RuntimeError(geo_err or "no GEO labels")
            summary["geo"] = GEO.score(fr, look, d, geo_labels)
        except Exception:
            err = traceback.format_exc() if geo_labels is not None else str(geo_err)
            GEO.record_not_scored(look, err)
            summary["geo"] = {"status": "not scored", "error": err[-1000:]}
    try:            # its inputs were checked before the claim (check_event_maps, I5-2); a failure here is a code fault
        summary["events"] = score_events(fr, look, d, S)
    except Exception:      # never fails the primary look, and is recorded loudly as a failure, not as "not run"
        err = traceback.format_exc()
        TL.record_event_track_not_run(look, "FAILED after the seal (pre-claim checks passed): " + err)
        summary["events"] = {"status": "failed", "error": err[-1000:]}
    return summary


def score_events(fr: dict, look: str, d: Path, S: pd.DataFrame) -> dict:
    """The event track at test (protocol §5, §6). It takes the same steps as the development run, from one code path
    (I-05 review I5-3):
    - each method's probability comes from its frozen σ and Platt map, with the |slope| rule;
    - both §5.2 climatology comparators are frozen on all development rows, and the L2-logistic is the BSS
      reference;
    - each event gets its status (``ME.event_status``);
    - Holm and the claims follow ``ME.holm_and_claims``: both units, ΔBrier < 0.
    Rows are logged per event and per comparator for both units (ΔBrier and ΔAUPRC), under the look's own
    experiment, and one decision row (``events_claims``) holds every claim and every status. All rows are checked
    before the first is written, and no NaN row is logged (I-05 re-review R-1). The full record is returned into
    ``SCORED.json``."""
    from sentinel.eval import events as EV
    from sentinel.events import microbe as ME

    maps = json.loads(Path(TL.paths.REPO_ROOT / fr["event_maps"]).read_text())["events"]
    m = fr["model"]
    P = {nm: pd.read_parquet(d / f"timeout__{nm}.parquet") for nm in [m["name"]] + list(m["comparators"])}
    idx = P[m["name"]].index
    Sx = S.loc[idx]
    out = {}
    for code, ev in maps.items():
        y = ME.labels(Sx, code)
        probs = {}
        for nm, mp in ev["models"].items():
            mu = P[nm].loc[idx, mp["target"]].to_numpy(float)
            p_raw = EV.exceedance_probability(EV.Gaussian(mu, np.full(mu.shape, mp["sigma"]), space=mp["space"]),
                                              ME.event_def(code))
            a, b = mp["platt"].get("a", np.nan), mp["platt"].get("b", np.nan)
            ok = np.isfinite(a) and abs(a) <= ME.PLATT_MAX_SLOPE and np.isfinite(b)
            probs[nm] = EV.Calibrator("platt", mp["platt"]).transform(p_raw) if ok else p_raw
        clim = ME.climatology_from_frozen(ev["climatology"], Sx, idx)
        probs["event_climatology"] = clim
        probs["train_prevalence"] = np.full(len(idx), float(ev["prevalence"]))
        dom = Sx["domain_id"].astype(str).to_numpy()
        site = Sx["site_id"].astype(str).to_numpy()
        common = np.isfinite(y) & np.all([np.isfinite(v) for v in probs.values()], axis=0)
        yc, dc, sc = y[common], dom[common], site[common]
        pc = {k: v[common] for k, v in probs.items()}
        n_pos = int(np.nansum(yc))
        status, flag = ME.event_status(code, n_pos, len(np.unique(dc[yc == 1])))
        rec = {"status": status, "power_flag": flag, "n": int(common.sum()), "n_pos": n_pos,
               "domains_with_pos": int(len(np.unique(dc[yc == 1]))), "roles": ev.get("roles"),
               "models": {nm: {u: EV.state_metrics(yc, pv, groups=g, p_ref=pc["event_climatology"])
                               for u, g in (("domain", dc), ("site", sc))} for nm, pv in pc.items()},
               "paired": {c: {u: EV.compare_routes(yc, pc[m["name"]], pc[c], groups=g)
                              for u, g in (("domain", dc), ("site", sc))} for c in pc if c != m["name"]}}
        out[code] = rec
    ME.holm_and_claims(out)
    base = {"freeze_sha256": fr["_sha256"], "label_text": TL.LABEL_TEXT, "events_protocol": "§5, §6"}
    row0 = {"workstream": TL.WORKSTREAM, "experiment": look, "model": m["name"], "split": f"{look}/events/timeout",
            "data_manifests": ["microbe_wq"]}
    # I-05 re-review R-1: all rows built and checked, then logged together. No NaN row is ever logged: a Brier or
    # ΔBrier that is not finite (e.g. an event without scorable rows) is listed on the family's decision row
    # (``events_claims``), which is always written.
    rows, not_logged = [], {}
    for code, rec in out.items():
        mm = rec["models"][m["name"]]
        br = mm["domain"]["brier"]
        if TL.finite(br["point"]):
            rows.append(dict(row0, metric=f"{code}_brier", value=br["point"], ci_low=br["ci_low"],
                             ci_high=br["ci_high"], ci_method="cluster bootstrap B=2000, unit=domain",
                             extra={**base, "status": rec["status"], "power_flag": rec["power_flag"], "n": rec["n"],
                                    "n_pos": rec["n_pos"], "auprc": {u: mm[u]["auprc"] for u in mm},
                                    "brier_site": mm["site"]["brier"],
                                    "bss_vs_climatology": {u: mm[u].get("bss") for u in mm}}))
        else:
            not_logged[f"{code}_brier"] = f"Brier not finite ({br['point']!r}); n={rec['n']}"
        for c, pr in rec["paired"].items():
            db = pr["domain"]["delta_brier"]
            if not TL.finite(db["diff"]):
                not_logged[f"{code}_delta_brier_vs_{c}"] = f"ΔBrier not finite ({db['diff']!r})"
                continue
            rows.append(dict(row0, metric=f"{code}_delta_brier_vs_{c}", value=db["diff"], ci_low=db["ci_low"],
                             ci_high=db["ci_high"], ci_method="paired cluster bootstrap B=2000, units domain and site",
                             extra={**base, "status": rec["status"], "claim": pr["claim"],
                                    "domain": {k: pr["domain"][k] for k in ("delta_brier", "delta_auprc")} | {
                                        "holm_reject": pr["domain"].get("holm_reject")},
                                    "site": {k: pr["site"][k] for k in ("delta_brier", "delta_auprc")} | {
                                        "holm_reject": pr["site"].get("holm_reject")}}))
    claims = {code: {c: bool(pr.get("claim")) for c, pr in rec["paired"].items()} for code, rec in out.items()}
    rows.append(dict(row0, metric="events_claims", value=float(sum(v for cl in claims.values() for v in cl.values())),
                     extra={**base, "claims": claims, "rows_not_logged": not_logged,
                            "status": {code: rec["status"] for code, rec in out.items()},
                            "power_flag": {code: rec["power_flag"] for code, rec in out.items()},
                            "rule": "a claim needs both units Holm-rejected and a negative ΔBrier (protocol §6; I5-3)"}))
    TL.log_family(rows)
    return {"status": "scored", "events": out, "label_text": TL.LABEL_TEXT}


GRAB = ("log_tn", "log_tp", "log_doc", "log_no3")     # protocol §2.2: grab chemistry; the sonde targets are daily means


def check_event_maps(fr: dict) -> dict:
    """Before the claim (I-05 review I5-2): the freeze names the event maps, pins them, and every event carries what
    ``score_events`` reads. A failure refuses the look; the event track never falls into "not run" because of its
    inputs."""
    want = fr.get("event_maps")
    if not want:
        raise TL.ProtectedDataError("the freeze names no event_maps: the event track would be lost (I5-2)")
    f = Path(TL.paths.REPO_ROOT / want)
    pins = {Path(k).name: v for k, v in (fr.get("artifacts") or {}).items()}
    if not f.is_file() or TL.sha_file(f) != str(pins.get(f.name, "")).lower():
        raise TL.ProtectedDataError(f"{want} is missing or differs from its artifact pin (I5-2)")
    names = {fr["model"]["name"], *fr["model"]["comparators"]}
    evs = json.loads(f.read_text()).get("events") or {}
    if not evs:
        raise TL.ProtectedDataError(f"{want} holds no event (I5-2)")
    bad = []
    for code, ev in evs.items():
        if fr["model"]["name"] not in (ev.get("models") or {}):
            bad.append(f"{code}: no map of M*")
        bad += [f"{code}: {nm} is not a frozen prediction" for nm in (ev.get("models") or {}) if nm not in names]
        cl = ev.get("climatology") or {}
        if cl.get("kind") not in ("l2_logistic", "constant") or not np.isfinite(float(ev.get("prevalence", "nan"))):
            bad.append(f"{code}: no frozen climatology or prevalence")
    if bad:
        raise TL.ProtectedDataError(f"event maps refused before the claim: {bad[:6]}")
    return {"events": sorted(evs)}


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
    TL.preload_scoring_modules()          # lead N-4: every scoring module is in memory BEFORE the hash check and claim
    fr = TL.load_freeze()                 # lead-written freeze only; code hash checked
    TL.verify_data_pins(fr)               # before the claim: a mismatch never burns the look
    TL.verify_artifacts(fr)
    TL.verify_governing(fr)               # I-05 review I5-6: every governing file at its pin
    check_event_maps(fr)                  # I-05 review I5-2: the event track cannot fail on its inputs after the seal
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
    TL.recheck_scoring_code(fr, look=a.look)   # lead N-4: the hash again just before scoring; a refusal is audited
    summary = score(fr, a.look)
    TL.mark_scored(a.look, summary)
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
