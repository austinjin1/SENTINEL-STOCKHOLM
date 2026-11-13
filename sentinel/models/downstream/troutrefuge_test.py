# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""D7 TroutRefuge test path — both tracks, one look, one seal (protocol §2–§6, §8; transfer design + lead rulings).

Two pre-registered tracks are scored in one event and their predictions are sealed in **one** file before either is
scored:

* **main track** — new locations of the test cycle (NRSA 2023-24), fitted on the train + validation cycles
  (protocol §2, §4): primary AUROC on new locations, all first visits secondary;
* **transfer track** — each of the nine ``ag_eco9`` ecoregions held out in turn, fitted on train + validation rows
  outside the block, scoring test-cycle first visits inside it; primary metric the **within-ecoregion AUROC**
  (lead ruling 1 of 2026-11-12), pooled AUROC secondary.

Both tracks use the same family of six comparators and the same arithmetic: paired HUC4 cluster bootstrap,
B = 2000, **97.5 % percentile intervals and Holm at alpha = 0.025** — Bonferroni over the two tracks (lead ruling 2),
so a track may be called a claim only on its own 2.5 % budget. The per-seed rule (3 of 3 LightGBM seeds with a
positive paired point estimate) applies to each track.

Nothing is tuned here: every configuration is the frozen phase-1 selection. Forest **prediction** is single-threaded
(:func:`fit_predict_deterministic`), because a threaded forest sums its trees in thread-arrival order and the sealed
predictions must be bit-reproducible (D4 lesson, lead ruling 2026-11-10).
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

from . import biointegrity as BI
from . import common as C
from . import troutrefuge as TT
from . import troutrefuge_models as TM
from . import troutrefuge_transfer as TX

ALPHA = TX.ALPHA              # 0.025: Bonferroni over the two D7 tracks
N_BOOT = C.N_BOOT
SEEDS = TM.SEEDS
#: Thread count of the look, pinned here rather than taken from the caller's environment. LightGBM and the forests
#: reduce in thread order, so a 4-thread run and a 6-thread run of the same code agreed only to ~1e-13 — small
#: enough to change no result and large enough that "nearly deterministic" would have to be written down. The run
#: sets this itself and records it, so the sealed file depends on the code and the data, not on who launched it.
PINNED_THREADS = C.N_THREADS  # 6

#: Which tracks carry a claim. A failure in a PRIMARY track aborts the look — its result is the thing the look
#: exists to produce. A failure in a SECONDARY, descriptive track is **contained**: it is recorded as a skip in the
#: output and the look proceeds and reports the others (lead ruling 2026-11-13, condition (a)). A metric that
#: carries no claim must not be able to destroy a look that both claim-bearing tracks were ready for.
PRIMARY_TRACKS = ("main", "transfer")
SECONDARY_TRACKS = ("numeric",)


def contained(track: str, what: str, fn, res: dict):
    """Run one step of a SECONDARY track. Returns (ok, value).

    ``Exception`` is contained and recorded; ``BaseException`` that is not an ``Exception`` — a KeyboardInterrupt or
    a SystemExit — is **not**, because an interrupt is not a defect in the track and must still spend/stop the look.
    """
    if track in PRIMARY_TRACKS:
        raise AssertionError(f"{track} is a primary track: its failures must abort the look, never be contained")
    try:
        return True, fn()
    except Exception as e:                                        # noqa: BLE001 — contained on purpose
        import traceback

        rec = {"status": "failed", "track": track, "step": what, "error": f"{type(e).__name__}: {e}",
               "traceback_tail": traceback.format_exc().strip().splitlines()[-1],
               "contained": ("a secondary descriptive track may not abort a primary track "
                             "(lead ruling 2026-11-13, condition (a))")}
        res.setdefault("secondary_track_failures", {})[f"{track}/{what}"] = rec
        return False, rec


#: Pre-registered comparator family of six, per track. The strongest simple baseline of each track was fixed on
#: validation: main track = location kNN (protocol §8, phase-1 validation); transfer track = logistic-on-geography
#: (the within-ecoregion metric's choice, lead-confirmed 2026-11-12).
MAIN_SIMPLE = "location_knn"
TRANSFER_SIMPLE = "logistic_geo"


def fit_predict_deterministic(kind, Xtr, ytr, Xev, params, seed=0):
    """``troutrefuge_models._fit_predict`` with single-threaded forest PREDICTION.

    Same model, same fit (threaded fits are identical tree by tree), same imputation as the shared
    ``biointegrity.fit_predict``; only ``n_jobs`` is set to 1 on the fitted forest before predicting, so the trees
    are summed in a fixed order and a re-run reproduces the sealed file byte for byte. A unit test asserts that this
    agrees with the shared entry point to ~1e-12 and is bit-reproducible across repeat calls.
    """
    if kind in ("rf", "rf_reg"):
        model = BI.make_model(kind, seed, params=params)
        Xtr = Xtr.astype(float)
        Xev = Xev[Xtr.columns].astype(float)
        med = Xtr.median()
        Xtr, Xev = Xtr.fillna(med).fillna(0.0), Xev.fillna(med).fillna(0.0)
        model.fit(Xtr, ytr)
        model.set_params(n_jobs=1)
        return model.predict_proba(Xev)[:, 1] if kind == "rf" else -model.predict(Xev)
    return TM._fit_predict(kind, Xtr, ytr, Xev, params, seed=seed)


# --------------------------------------------------------------------------- scoring helpers (2.5 % per track)
def _ci(metric, y, s, groups, seed: int = 0) -> dict:
    from sentinel.eval import bootstrap as B

    y, s = np.asarray(y, float), np.asarray(s, float)
    m = np.isfinite(y) & np.isfinite(s)
    r = B.bootstrap_ci(lambda a, b: metric(a, b), y[m], s[m], groups=np.asarray(groups)[m], n_boot=N_BOOT,
                       alpha=ALPHA, seed=seed)
    return {"point": r["point"], "ci_low": r["ci_low"], "ci_high": r["ci_high"], "n": int(m.sum()),
            "n_pos": int(y[m].sum()), "n_groups": r.get("n_groups"), "n_boot_valid": r["n_boot_valid"], "alpha": ALPHA}


def _paired(y, a, b, groups, seed: int = 0) -> dict:
    from sentinel.eval import bootstrap as B

    y, a, b = (np.asarray(v, float) for v in (y, a, b))
    m = np.isfinite(y) & np.isfinite(a) & np.isfinite(b)
    d = B.paired_bootstrap(C.fast_auroc, y[m], a[m], b[m], groups=np.asarray(groups)[m], n_boot=N_BOOT,
                           alpha=ALPHA, seed=seed)
    d["n"] = int(m.sum())
    d["alpha"] = ALPHA
    return d


def _decide(paired: dict, comparators: list[str]) -> dict:
    """The pre-registered rule at 2.5 %, and the losing verdict as well (lead ruling D7-3, 2026-11-12).

    A claim needs every comparator beaten with the interval excluding 0, Holm over six, and a positive paired point
    estimate for each of the 3 seeds. The label can also be **negative**: if any comparator is significantly
    *better* than the challenger — its paired interval excludes 0 on the comparator's side — then the honest word
    is ``negative``, not ``competitive``. That direction is deliberately **not** Holm-corrected: a correction would
    make it harder to admit a loss, and the validation result of this very track is a published thermal score ahead
    of the challenger inside an unsurveyed ecoregion. ``competitive`` means only that no comparator is
    significantly better and the claim rule is unmet.
    """
    from sentinel.eval import bootstrap as B

    pv = {b: paired[b]["p_value"] for b in comparators}
    h = B.holm_bonferroni(pv, alpha=ALPHA)
    for b in comparators:
        paired[b]["holm_reject"] = bool(h[b])
    ci_ok = all(paired[b]["ci_low"] > 0 for b in comparators)
    seed_ok = all(all(x > 0 for x in paired[b]["per_seed_diff"]) for b in comparators)
    claim = bool(all(h.values()) and ci_ok and seed_ok)
    worse = [b for b in comparators if paired[b]["ci_high"] < 0]
    seeds_against = [b for b in comparators if all(x < 0 for x in paired[b]["per_seed_diff"])]
    label = "beats incumbents" if claim else ("negative" if worse else "competitive")
    return {"alpha": ALPHA, "m": len(comparators), "p_values": pv, "reject": {k: bool(v) for k, v in h.items()},
            "holm_ok": bool(all(h.values())), "all_ci_exclude_zero": bool(ci_ok), "seed_rule_ok": bool(seed_ok),
            "claim_met": claim, "comparators_significantly_better": worse,
            "comparators_ahead_on_every_seed": seeds_against, "label": label,
            "label_rule": ("'beats incumbents' = the full rule met at 2.5 %; 'negative' = at least one comparator's "
                           "paired interval excludes 0 on the comparator's side (not Holm-corrected, so a loss is "
                           "never harder to declare than a win); otherwise 'competitive'.")}


def _power(y, groups) -> dict:
    y = np.asarray(y, float)
    g = np.asarray(groups)
    npos = int(y.sum())
    nclus = int(pd.unique(g[y == 1]).size)
    return {"n": int(len(y)), "n_pos": npos, "huc4_with_pos": nclus,
            "rule": ">= 30 positives and >= 10 HUC4 with positives",
            "met": bool(npos >= TX.POWER_MIN_POS and nclus >= TX.POWER_MIN_CLUSTERS)}


# --------------------------------------------------------------------------- the two tracks
def main_track_predictions(u: pd.DataFrame, blocks: dict, sel: dict, *, fit_roles, eval_role: str):
    """Fit on the fitting cycles, score the evaluation cycle (protocol §2): national models, no block held out."""
    X_ch = pd.concat([blocks["geo"], blocks["streamcat"], blocks["wx"]], axis=1)
    X_inc, X_geo = blocks["streamcat"], blocks["geo"]
    for X in (X_ch, X_inc, X_geo):
        TT.assert_no_modelled_temperature(X.columns)
    fit_m = u["role"].isin(list(fit_roles)).to_numpy()
    ev_m = (u["role"] == eval_role).to_numpy()
    fit, ev = u[fit_m].reset_index(drop=True), u[ev_m].reset_index(drop=True)
    y = u.loc[fit_m, "y_cold"].to_numpy(float)
    Xf = {k: (X[fit_m].reset_index(drop=True), X[ev_m].reset_index(drop=True))
          for k, X in (("ch", X_ch), ("inc", X_inc), ("geo", X_geo))}
    p, per_seed = {}, {}
    for name, (kind, xs) in (("gbm_challenger", ("gbm", "ch")), ("rf_occupancy_incumbent", ("rf", "inc")),
                             ("feature_matched_rf", ("rf", "ch")), ("logistic_challenger", ("logistic", "ch"))):
        Xtr, Xev = Xf[xs]
        ss = SEEDS if kind in ("gbm", "rf") else (0,)
        preds = [fit_predict_deterministic(kind, Xtr, y, Xev, sel[name], seed=s) for s in ss]
        p[name] = np.mean(preds, axis=0)
        per_seed[name] = preds
    p["logistic_geo"] = fit_predict_deterministic("logistic", Xf["geo"][0], y, Xf["geo"][1], {"C": 1.0})
    p["ecoregion_rate"] = BI.ecoregion_rate(fit, ev, y="y_cold")
    p["location_knn"] = BI.knn_rate(fit, ev, k=15, y="y_cold")
    aw, aw_fit = TX.airwater_fit_predict(fit, ev, Xf["inc"][0], Xf["inc"][1])
    p["airwater_rule"] = -aw
    p["mast_rule"] = -ev["mast_c"].to_numpy(float)
    p["msst_rule"] = -ev["msst_c"].to_numpy(float)
    newloc = ~ev["location_id"].isin(set(fit["location_id"])).to_numpy()
    frame = pd.DataFrame({"track": "main", "visit_id": ev["visit_id"].to_numpy(), "held_out_eco": "",
                          "ag_eco9": ev["ag_eco9"].to_numpy(), "huc4": ev["huc4"].astype(str).to_numpy(),
                          "huc8": ev["huc8"].astype(str).to_numpy(), "y_cold": ev["y_cold"].to_numpy(float),
                          "newloc": newloc, **{f"s_{k}": v for k, v in p.items()},
                          **{f"s_gbm_seed{s}": q for s, q in zip(SEEDS, per_seed["gbm_challenger"])}})
    diag = {"fit_n": int(fit_m.sum()), "fit_pos": int(y.sum()), "eval_n": int(ev_m.sum()),
            "eval_pos": int(ev["y_cold"].sum()), "newloc_n": int(newloc.sum()),
            "newloc_pos": int(ev.loc[newloc, "y_cold"].sum()),
            "airwater_fit": {"b0": aw_fit[0], "b1": aw_fit[1], "n": aw_fit[2]},
            "mast_coverage": float(np.isfinite(p["mast_rule"]).mean()),
            "msst_coverage": float(np.isfinite(p["msst_rule"]).mean())}
    return frame, diag


def numeric_predictions(u: pd.DataFrame, blocks: dict, *, fit_roles, eval_role: str) -> tuple[pd.DataFrame, dict]:
    """Secondary descriptive track (protocol §8): Jul–Aug field water temperature, quantile LightGBM with the
    CQR margin calibrated on inner leave-one-ecoregion-out folds of the fitting cycles. No claim."""
    import lightgbm as lgb

    X = pd.concat([blocks["geo"], blocks["streamcat"], blocks["wx"], blocks["wx7"]], axis=1)
    X["doy"] = u["date"].dt.dayofyear.to_numpy(float)
    TT.assert_no_modelled_temperature(X.columns)
    jja = u["date"].dt.month.isin([7, 8]).to_numpy() & u["temp_field_degc"].notna().to_numpy()
    fm = u["role"].isin(list(fit_roles)).to_numpy() & jja
    em = (u["role"] == eval_role).to_numpy() & jja
    counts = {"fit_rows": int(fm.sum()), "eval_rows": int(em.sum()),
              "eval_cycle_rows": int((u["role"] == eval_role).sum()),
              "mask": "role == eval_role AND month in (7, 8) AND temp_field_degc present"}
    if counts["eval_rows"] == 0 or counts["fit_rows"] == 0:
        # Declared skip, not an exception: on the test cycle this mask selects no row, which is a stated fact in
        # the freeze rather than something discovered mid-look (lead ruling 2026-11-13, conditions (a) and (b)).
        return pd.DataFrame(), {"status": "skipped", "reason": "the numeric mask selects no row on this cycle",
                                "counts": counts, "cqr_margin_c": None,
                                "effect": "the numeric track is reported as skipped; no primary track is affected"}
    yt = u.loc[fm, "temp_field_degc"].to_numpy(float)

    def qfit(Xa, ya, Xb):
        return {a: lgb.LGBMRegressor(objective="quantile", alpha=a, random_state=0, verbose=-1, n_jobs=C.N_THREADS,
                                     **TM.QGBM).fit(Xa, ya).predict(Xb) for a in (0.05, 0.5, 0.95)}

    Xt, eco = X[fm].reset_index(drop=True), u.loc[fm, "ag_eco9"].reset_index(drop=True)
    lo_oof, hi_oof = np.full(len(yt), np.nan), np.full(len(yt), np.nan)
    for e in sorted(eco.dropna().unique()):
        te = (eco == e).to_numpy()
        if te.all() or not te.any():
            continue
        q = qfit(Xt[~te], yt[~te], Xt[te])
        lo_oof[te], hi_oof[te] = np.minimum(q[0.05], q[0.5]), np.maximum(q[0.95], q[0.5])
    margin = TM.cqr_margin(yt, lo_oof, hi_oof, 0.9)
    q = qfit(X[fm], yt, X[em])
    ev = u[em].reset_index(drop=True)
    eco_mean = ev["ag_eco9"].map(u.loc[fm].groupby("ag_eco9")["temp_field_degc"].mean()).fillna(float(np.mean(yt)))
    sc_fit, sc_ev = blocks["streamcat"][fm].reset_index(drop=True), blocks["streamcat"][em].reset_index(drop=True)
    aw, _ = TX.airwater_fit_predict(u[fm].reset_index(drop=True), ev, sc_fit, sc_ev)
    frame = pd.DataFrame({"track": "numeric", "visit_id": ev["visit_id"].to_numpy(), "held_out_eco": "",
                          "ag_eco9": ev["ag_eco9"].to_numpy(), "huc4": ev["huc4"].astype(str).to_numpy(),
                          "huc8": ev["huc8"].astype(str).to_numpy(), "y_cold": np.nan, "newloc": False,
                          "y_temp_c": ev["temp_field_degc"].to_numpy(float),
                          "n_qgbm_lo": np.minimum(q[0.05], q[0.5]), "n_qgbm_med": q[0.5],
                          "n_qgbm_hi": np.maximum(q[0.95], q[0.5]), "n_msst_c": ev["msst_c"].to_numpy(float),
                          "n_mast_c": ev["mast_c"].to_numpy(float), "n_airwater_c": aw,
                          "n_eco_mean_c": eco_mean.to_numpy(float)})
    return frame, {"status": "scored", "counts": counts,
                   "cqr_margin_c": margin, "n_cal": int(np.isfinite(lo_oof).sum()), "fit_n": int(fm.sum()),
                   "eval_n": int(em.sum()),
                   "oof_uncalibrated_coverage": float(np.nanmean(((lo_oof <= yt) & (yt <= hi_oof))[np.isfinite(lo_oof)]))}


# --------------------------------------------------------------------------- scoring of a sealed prediction frame
def _defined_models(d: pd.DataFrame) -> list[str]:
    """Score columns that actually carry a value on these rows.

    The sealed file holds both tracks, so a column may be empty for one of them — the ecoregion rate, for instance,
    is undefined for an ecoregion with no surveyed reach and is not a transfer comparator. An all-missing column is
    dropped here rather than registered as a non-finite metric.
    """
    out = []
    for c in d.columns:
        if not c.startswith("s_") or c.startswith("s_gbm_seed"):
            continue
        if np.isfinite(d[c].to_numpy(float)).any():
            out.append(c[2:])
    return out


def score_main(pred: pd.DataFrame, *, mode: str, split_sha: str, manifests) -> dict:
    from . import troutrefuge_guard as G

    d = pred[pred["track"] == "main"].reset_index(drop=True)
    comparators = ["rf_occupancy_incumbent", "mast_rule", "msst_rule", "airwater_rule", "feature_matched_rf", MAIN_SIMPLE]
    models = _defined_models(d)
    pre = "test_" if mode == "test" else "dryrun_val_"
    seed_cols = sorted(c for c in d.columns if c.startswith("s_gbm_seed"))
    out = {"comparators": comparators, "sets": {}}
    for sname, m in ((pre + "newloc", d["newloc"].to_numpy(bool)), (pre + "all", np.ones(len(d), bool))):
        y = d.loc[m, "y_cold"].to_numpy(float)
        g4 = d.loc[m, "huc4"].to_numpy()
        g8 = d.loc[m, "huc8"].to_numpy()
        r = {"n": int(m.sum()), "n_pos": int(y.sum()), "power": _power(y, g4), "scores": {}, "paired": {}}
        for name in models:
            r["scores"][name] = _ci(C.fast_auroc, y, d.loc[m, f"s_{name}"].to_numpy(float), g4)
        ch = d.loc[m, "s_gbm_challenger"].to_numpy(float)
        for b in comparators:
            sb = d.loc[m, f"s_{b}"].to_numpy(float)
            p = _paired(y, ch, sb, g4)
            p["huc8"] = _paired(y, ch, sb, g8)
            ok = np.isfinite(y) & np.isfinite(sb) & np.isfinite(ch)
            p["per_seed_diff"] = [C.fast_auroc(y[ok], d.loc[m, c].to_numpy(float)[ok]) - C.fast_auroc(y[ok], sb[ok])
                                  for c in seed_cols]
            p["comparator_coverage"] = float(np.isfinite(sb).mean())
            r["paired"][b] = p
        r["decision"] = _decide(r["paired"], comparators)
        out["sets"][sname] = r
        if mode == "test":
            for name, v in r["scores"].items():
                G.TL.log_test_metric(app=TT.APP, split_sha=split_sha, experiment="test_look/main", model=name,
                                     metric="auroc", value=v["point"], split=sname, n=v["n"],
                                     ci={"ci_low": v["ci_low"], "ci_high": v["ci_high"]},
                                     ci_method=f"cluster bootstrap over huc4, B={N_BOOT}, {100*(1-ALPHA):.1f} %",
                                     is_baseline=name != "gbm_challenger", data_manifests=manifests,
                                     extra={"n_pos": v["n_pos"], "mode": mode})
            for b, p in r["paired"].items():
                G.TL.log_test_metric(app=TT.APP, split_sha=split_sha, experiment="test_look/main",
                                     model=f"gbm_challenger-{b}", metric="auroc_diff_paired_huc4", value=p["diff"],
                                     split=sname, n=p["n"], ci=p,
                                     ci_method=f"paired cluster bootstrap over huc4, B={N_BOOT}, {100*(1-ALPHA):.1f} %",
                                     data_manifests=manifests,
                                     extra={"p_value": p["p_value"], "holm_reject": p["holm_reject"],
                                            "per_seed_diff": p["per_seed_diff"], "mode": mode})
    return out


def score_transfer(pred: pd.DataFrame, *, mode: str, split_sha: str, manifests) -> dict:
    from . import troutrefuge_guard as G

    d = pred[pred["track"] == "transfer"].reset_index(drop=True)
    comparators = ["rf_occupancy_incumbent", "mast_rule", "msst_rule", "airwater_rule", "feature_matched_rf",
                   TRANSFER_SIMPLE]
    models = _defined_models(d)
    seed_cols = sorted(c for c in d.columns if c.startswith("s_gbm_seed"))
    y = d["y_cold"].to_numpy(float)
    eco = d["held_out_eco"].to_numpy()
    g4 = d["huc4"].to_numpy()
    h2 = pd.Series(g4).str[:2].to_numpy()
    out = {"comparators": comparators, "counts": TX.eco_pair_counts(y, eco), "scores": {}, "paired": {}, "huc2": {}}
    pair_blocks = [e for e, v in out["counts"]["by_eco"].items() if v["pairs"] > 0]
    pm = np.isin(eco, pair_blocks)
    out["power"] = _power(y[pm], g4[pm])
    for mname, fn in TX.METRICS.items():
        out["scores"][mname] = {name: TX.cluster_ci(fn, y, d[f"s_{name}"].to_numpy(float), eco, g4) for name in models}
        block = {}
        ch = d["s_gbm_challenger"].to_numpy(float)
        for b in comparators:
            sb = d[f"s_{b}"].to_numpy(float)
            p = TX.paired_cluster_bootstrap(fn, y, ch, sb, eco, g4)
            ok = np.isfinite(y) & np.isfinite(sb) & np.isfinite(ch)
            p["per_seed_diff"] = [fn(y[ok], d[c].to_numpy(float)[ok], eco[ok]) - fn(y[ok], sb[ok], eco[ok])
                                  for c in seed_cols]
            p["comparator_coverage"] = float(np.isfinite(sb).mean())
            block[b] = p
        out["paired"][mname] = block
        out["huc2"][mname] = {b: TX.paired_cluster_bootstrap(fn, y, ch, d[f"s_{b}"].to_numpy(float), eco, h2)
                              for b in comparators}
    out["decision"] = _decide(out["paired"]["within_eco_auroc"], comparators)
    out["decision_pooled_secondary"] = _decide(out["paired"]["pooled_auroc"], comparators)
    out["per_block"] = {e: {**v, "gbm_challenger": TX.within_eco_auroc(y[eco == e], d.loc[eco == e, "s_gbm_challenger"].to_numpy(float), eco[eco == e]),
                            "rf_occupancy_incumbent": TX.within_eco_auroc(y[eco == e], d.loc[eco == e, "s_rf_occupancy_incumbent"].to_numpy(float), eco[eco == e])}
                        for e, v in out["counts"]["by_eco"].items()}
    if mode == "test":
        for mname in TX.METRICS:
            for name, v in out["scores"][mname].items():
                G.TL.log_test_metric(app=TT.APP, split_sha=split_sha, experiment="test_look/transfer", model=name,
                                     metric=mname, value=v["point"], split="test_transfer", n=v["n"],
                                     ci={"ci_low": v["ci_low"], "ci_high": v["ci_high"]},
                                     ci_method=f"cluster bootstrap over huc4, B={N_BOOT}, {100*(1-ALPHA):.1f} %",
                                     is_baseline=name != "gbm_challenger", data_manifests=manifests,
                                     extra={"primary_metric": mname == "within_eco_auroc", "mode": mode})
            for b, p in out["paired"][mname].items():
                G.TL.log_test_metric(app=TT.APP, split_sha=split_sha, experiment="test_look/transfer",
                                     model=f"gbm_challenger-{b}", metric=f"{mname}_diff_paired_huc4", value=p["diff"],
                                     split="test_transfer", n=p["n"], ci=p,
                                     ci_method=f"paired cluster bootstrap over huc4, B={N_BOOT}, {100*(1-ALPHA):.1f} %",
                                     data_manifests=manifests,
                                     extra={"p_value": p["p_value"], "holm_reject": p["holm_reject"],
                                            "per_seed_diff": p["per_seed_diff"],
                                            "primary_metric": mname == "within_eco_auroc", "mode": mode})
    return out


def score_numeric(pred: pd.DataFrame, margin: float) -> dict:
    """Descriptive only: RMSE / R² against the published scores and the ecoregion mean, plus 90 % PI coverage."""
    from sentinel.eval import bootstrap as B

    d = pred[pred["track"] == "numeric"].reset_index(drop=True)
    if not len(d) or margin is None:
        return {"n": 0, "status": "skipped",
                "reason": "no numeric row was sealed for this cycle (declared skip; see numeric_diag)"}
    y = d["y_temp_c"].to_numpy(float)
    g = d["huc4"].to_numpy()
    out = {"n": int(len(d)), "cqr_margin_c": margin, "models": {}}
    for name, col in (("qgbm_med", "n_qgbm_med"), ("msst", "n_msst_c"), ("mast", "n_mast_c"),
                      ("airwater", "n_airwater_c"), ("eco_mean", "n_eco_mean_c")):
        out["models"][name] = C.regression_scores(y, d[col].to_numpy(float), g)
    lo0, hi0 = d["n_qgbm_lo"].to_numpy(float), d["n_qgbm_hi"].to_numpy(float)
    out["pi90"] = {}
    for tag, lo, hi in (("uncalibrated", lo0, hi0), ("cqr", lo0 - margin, hi0 + margin)):
        cov = ((lo <= y) & (y <= hi)).astype(float)
        ci = B.bootstrap_ci(lambda a, b: float(np.mean(a)), cov, cov, groups=g, n_boot=N_BOOT, alpha=ALPHA, seed=0)
        out["pi90"][tag] = {"coverage": float(cov.mean()), "coverage_ci": [ci["ci_low"], ci["ci_high"]],
                            "mean_width_c": float((hi - lo).mean())}
    return out


# --------------------------------------------------------------------------- the look
def run(mode: str, split: dict, sha: str) -> dict:
    """``mode`` is 'test' (the one authorised look) or 'dryrun' (validation rows through the identical path).

    There is no rescore mode (lead ruling D7-1, 2026-11-12): if a scoring run dies between the seal and the result,
    the recovery is a lead ruling naming the spent look, not a flag.
    """
    if mode not in ("test", "dryrun"):
        raise ValueError(f"mode must be 'test' or 'dryrun' (there is no rescore path): {mode!r}")
    from sentinel.core.runlog import TrainingRun

    from . import troutrefuge_guard as G

    t0 = time.time()
    C.limit_threads(PINNED_THREADS)           # pinned, not inherited: see PINNED_THREADS
    bad = {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
           if os.environ.get(v) not in (None, str(PINNED_THREADS))}
    if bad:
        raise RuntimeError(f"thread count is not pinned at {PINNED_THREADS}: {bad}")
    manifests = list(TT.DATA_MANIFESTS) + ["d7_mast"]
    p1 = json.loads((C.run_dir(TT.APP, "phase1") / "phase1_results.json").read_text())
    if p1["split_sha256"] != sha:
        raise RuntimeError("phase-1 results belong to another split")
    sel = {k: v["params"] for k, v in p1["selection"].items()}
    if p1["primary_challenger"] != "gbm_challenger":
        raise RuntimeError(f"unexpected frozen primary challenger: {p1['primary_challenger']}")
    fit_roles = ("train", "val") if mode == "test" else ("train",)
    eval_role = "test" if mode == "test" else "val"
    out_dir = C.run_dir(TT.APP, "test_look" if mode == "test" else "testpath_dryrun")
    res = {"mode": mode, "split_sha256": sha, "alpha_per_track": ALPHA, "fit_roles": list(fit_roles),
           "eval_role": eval_role, "frozen_configurations": sel,
           "tracks": ["main (new locations, protocol §2/§4)", "transfer (nine ecoregions held out, lead ruling 1)"],
           "is_claim": mode == "test",
           "prior_knowledge": "validation numbers of both tracks were seen before this look; see the freeze candidate"}

    if mode == "test":
        G.pre_claim(sha)
        rec = G.claim(sha)              # marker and claim row FIRST: a crash spends the look (lead ruling 2)
        res["claim"] = rec
    try:
        u, blocks = TT.build_frame(include_test=mode == "test", split_sha=sha)
        if mode == "dryrun":
            C.assert_no_test(u)
        main, res["main_diag"] = main_track_predictions(u, blocks, sel, fit_roles=fit_roles, eval_role=eval_role)
        tr, res["transfer_diag"] = TX.transfer_predictions(u, blocks, sel, fit_roles=fit_roles,
                                                           eval_role=eval_role,
                                                           fit_predict=fit_predict_deterministic)
        tr = tr.assign(track="transfer", newloc=False,
                       huc8=lambda f: f["visit_id"].map(dict(zip(u["visit_id"], u["huc8"].astype(str)))))
        ok, got = contained("numeric", "predictions", lambda: numeric_predictions(
            u, blocks, fit_roles=fit_roles, eval_role=eval_role), res)
        if ok:
            num, res["numeric_diag"] = got
        else:
            num, res["numeric_diag"] = pd.DataFrame(), got
        margin = (res["numeric_diag"] or {}).get("cqr_margin_c")
        frames = [main, tr] + ([num] if len(num) else [])
        for name, f in (("main", main), ("transfer", tr)):        # a primary track must never be empty
            if not len(f):
                raise RuntimeError(f"primary track {name} produced no row")
        cols = sorted(set().union(*(set(f.columns) for f in frames)))
        pred = pd.concat([f.reindex(columns=cols) for f in frames], ignore_index=True)
        res["sealed_rows"] = {"main": int(len(main)), "transfer": int(len(tr)), "numeric": int(len(num))}
        res["tracks_sealed"] = sorted(pred["track"].unique())
        if mode == "test":
            res["seal"] = G.seal(sha, pred)                      # sealed BEFORE any scoring row
        else:
            out_dir.mkdir(parents=True, exist_ok=True)
            pred.to_parquet(out_dir / "predictions.parquet", index=False)
    except BaseException as e:   # noqa: BLE001
        if mode == "test":
            G.abort(sha, f"{type(e).__name__}: {e}")
        raise

    with TrainingRun(C.WORKSTREAM, f"{TT.APP}/{'test_look' if mode == 'test' else 'testpath_dryrun'}",
                     config={"split_sha256": sha, "mode": mode, "alpha": ALPHA}, data=manifests,
                     plan_ref=C.PLAN_REF, artifacts_dir=str(out_dir)):
        res["main"] = score_main(pred, mode=mode, split_sha=sha, manifests=manifests)
        res["transfer"] = score_transfer(pred, mode=mode, split_sha=sha, manifests=manifests)
        ok, got = contained("numeric", "scoring", lambda: score_numeric(pred, margin), res)
        res["numeric"] = got if ok else {"n": 0, **got}
    main_primary = next(k for k in res["main"]["sets"] if k.endswith("newloc"))
    main_dec = res["main"]["sets"][main_primary]["decision"]
    tr_dec = res["transfer"]["decision"]                 # the WITHIN-ecoregion decision, never the pooled one
    res["claim_met"] = {"main_newloc": main_dec["claim_met"], "transfer_within_eco": tr_dec["claim_met"]}
    res["track_labels"] = {"main_newloc": main_dec["label"], "transfer_within_eco": tr_dec["label"]}
    if any(res["claim_met"].values()):
        res["label"] = "beats incumbents"
    elif "negative" in res["track_labels"].values():
        res["label"] = "negative"
    else:
        res["label"] = "competitive"
    res["label_note"] = ("Bonferroni over the two tracks (2.5 % each): D7 counts toward H-G4 only if a track meets "
                         "its full rule, and the write-up names the track. A track is 'negative' when a comparator "
                         "is significantly better than the challenger on that track's PRIMARY metric; the app label "
                         "is 'negative' if either track is. The transfer verdict comes from the within-ecoregion "
                         "decision (lead ruling 1); the pooled decision is reported beside it and decides nothing.")
    res["secondary_tracks"] = {
        "policy": ("no secondary, descriptive track may abort a primary track (lead ruling 2026-11-13): a failure "
                   "or an empty evaluation set is contained to that track, recorded here, and the look proceeds"),
        "numeric": ((res.get("numeric_diag") or {}).get("status")          # how the predictions step ended
                    or (res.get("numeric") or {}).get("status")            # else how the scoring step ended
                    or "scored"),
        "failures": res.get("secondary_track_failures", {})}
    res["first_look_note"] = ("The first authorised look of D7 aborted before the seal on a defect in a secondary "
                              "descriptive track, produced no result of any kind, and the reported result comes "
                              "from the second look. Spent look: claim row e522eacac72d, abort row fb05a7371d68, "
                              "FREEZE b5fac9e07f36675579fda3382bb372508ee21e2e20ac5256a81b9b23a24f896f; "
                              "re-authorisation: downstream_troutrefuge_relook_ruling_01.md "
                              "(cd491a5ff1c1be285803bd1a34667f4094b7aad60cefee2ea44348b6600dbf95), row 82820001ef7e.")
    res["wall_seconds"] = round(time.time() - t0, 1)
    res["threads"] = PINNED_THREADS
    C.write_json(out_dir / "results.json", res)
    if mode == "test":
        G.mark_scored({"claim_met": res["claim_met"], "label": res["label"]})
    return res
