# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""D7 TroutRefuge — ecoregion-transfer track (validation event only).

Design: ``docs/preregistration/downstream_troutrefuge_ecoregion_transfer_design.md`` (sha256 ``c7404951…d35d``).
Lead rulings that override it where they differ:
``docs/preregistration/downstream_troutrefuge_transfer_lead_rulings_20261112.md`` (sha256 ``2ebe5afc…f45f13``,
registry row ``0d6462029288``):

1. **Primary metric = the WITHIN-ecoregion AUROC** (pair-weighted mean of the per-block AUROCs). Pooled AUROC is a
   secondary with no decision weight.
2. **Bonferroni over the two D7 tracks:** each track is tested at 2.5 % — 97.5 % percentile intervals and Holm at
   alpha = 0.025 within the track.
3. Configuration log stays at 36 of 40: the nine held-out re-fits of each frozen configuration are folds, not
   configurations, and nothing here is tuned.
4. The validation transfer event runs **once**; its result cannot change the design.

Each of the nine NARS aggregated ecoregions is held out in turn: the models are fitted on training-cycle first visits
**outside** the ecoregion and score the validation-cycle (2018–19) first visits **inside** it. Test-cycle rows are
never built (``TT.build_frame()`` drops them and asserts).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import biointegrity as BI
from . import common as C
from . import troutrefuge as TT
from . import troutrefuge_models as TM

ALPHA = 0.025        # lead ruling 2: Bonferroni over the two D7 tracks -> 97.5 % intervals, Holm at 2.5 %
N_BOOT = C.N_BOOT    # 2000
POWER_MIN_POS = 30   # events power rule (protocol §4)
POWER_MIN_CLUSTERS = 10
ECOS = tuple(BI.ECO9)

#: The six pre-registered comparators (design §8). ``strongest_simple`` is resolved at run time.
COMPARATORS = ("rf_occupancy_incumbent", "mast_rule", "msst_rule", "airwater_rule", "feature_matched_rf",
               "strongest_simple")
SIMPLE_CANDIDATES = ("location_knn", "logistic_geo")   # ecoregion rate / prevalence are undefined for an unseen block


# --------------------------------------------------------------------------- metrics
def within_eco_auroc(y, s, eco) -> float:
    """Pair-weighted mean of the per-ecoregion AUROCs (design §6).

    Only positive–negative pairs **inside** one ecoregion count, so between-ecoregion ordering — and the levels of
    the nine separately fitted models — cannot contribute. Blocks without both classes carry no pairs and drop out.
    Returns NaN if no block has both classes.
    """
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    eco = np.asarray(eco)
    m = np.isfinite(y) & np.isfinite(s)
    y, s, eco = y[m], s[m], eco[m]
    num = den = 0.0
    for e in np.unique(eco):
        k = eco == e
        ye, se = y[k], s[k]
        n1, n0 = float(ye.sum()), float((1.0 - ye).sum())
        if n1 < 1 or n0 < 1:
            continue
        a = C.fast_auroc(ye, se)
        if not np.isfinite(a):
            continue
        w = n1 * n0
        num += w * a
        den += w
    return float(num / den) if den > 0 else float("nan")


def pooled_auroc(y, s, eco=None) -> float:
    """AUROC over the union of the nine blocks' scored rows (secondary; design §5)."""
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    m = np.isfinite(y) & np.isfinite(s)
    return C.fast_auroc(y[m], s[m])


METRICS = {"within_eco_auroc": within_eco_auroc, "pooled_auroc": pooled_auroc}


def eco_pair_counts(y, eco) -> dict:
    """Per-block positives, negatives and within-ecoregion pair counts, plus the pooled pair count."""
    y = np.asarray(y, float)
    eco = np.asarray(eco)
    out, pairs = {}, 0
    for e in sorted(np.unique(eco)):
        k = eco == e
        n1, n0 = int(y[k].sum()), int((1 - y[k]).sum())
        out[str(e)] = {"n": int(k.sum()), "pos": n1, "neg": n0, "pairs": n1 * n0}
        pairs += n1 * n0
    tot1, tot0 = int(y.sum()), int((1 - y).sum())
    return {"by_eco": out, "within_eco_pairs": pairs, "pooled_pairs": tot1 * tot0,
            "within_share_of_pooled": (pairs / (tot1 * tot0)) if tot1 * tot0 else float("nan")}


# --------------------------------------------------------------------------- paired cluster bootstrap
def _group_index(groups, n: int):
    """Identical grouping to ``sentinel.eval.bootstrap._group_index`` (verified by a unit test)."""
    groups = np.asarray(groups)
    _, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.flatnonzero(np.diff(inv[order])) + 1
    return np.split(order, bounds)


def paired_cluster_bootstrap(metric, y, pred_a, pred_b, eco, groups, *, n_boot: int = N_BOOT, alpha: float = ALPHA,
                             seed: int = 0) -> dict:
    """Paired percentile interval and sign-based p-value for ``metric(y, a, eco) - metric(y, b, eco)``.

    Whole clusters (HUC4) are resampled with replacement, exactly as the shared paired bootstrap does; the only
    difference is that the metric also receives the ecoregion labels, which the shared signature cannot pass. Rows
    where either score is missing are dropped pairwise first (as in the main track, where MAST/MSST cover ~90 % of
    units).
    """
    y, a, b = (np.asarray(v, float) for v in (y, pred_a, pred_b))
    eco = np.asarray(eco)
    g = np.asarray(groups)
    m = np.isfinite(y) & np.isfinite(a) & np.isfinite(b)
    y, a, b, eco, g = y[m], a[m], b[m], eco[m], g[m]
    idx_groups = _group_index(g, len(y))
    rs = np.random.default_rng(seed)
    point = float(metric(y, a, eco) - metric(y, b, eco))
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        pick = rs.integers(0, len(idx_groups), len(idx_groups))
        idx = np.concatenate([idx_groups[k] for k in pick])
        diffs[i] = metric(y[idx], a[idx], eco[idx]) - metric(y[idx], b[idx], eco[idx])
    ok = diffs[np.isfinite(diffs)]
    if not ok.size:
        return {"diff": point, "ci_low": float("nan"), "ci_high": float("nan"), "p_value": float("nan"),
                "n": int(len(y)), "n_groups": len(idx_groups), "n_boot_valid": 0, "alpha": alpha}
    return {"diff": point, "ci_low": float(np.quantile(ok, alpha / 2)), "ci_high": float(np.quantile(ok, 1 - alpha / 2)),
            "p_value": float(min(1.0, 2 * min(np.mean(ok <= 0), np.mean(ok >= 0)))),
            "a_better": bool(point > 0), "unit": "group", "n": int(len(y)), "n_groups": len(idx_groups),
            "n_boot_valid": int(ok.size), "alpha": alpha}


def cluster_ci(metric, y, s, eco, groups, *, n_boot: int = N_BOOT, alpha: float = ALPHA, seed: int = 0) -> dict:
    """Percentile interval of a single model's metric under the same cluster resampling."""
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    eco = np.asarray(eco)
    g = np.asarray(groups)
    m = np.isfinite(y) & np.isfinite(s)
    y, s, eco, g = y[m], s[m], eco[m], g[m]
    idx_groups = _group_index(g, len(y))
    rs = np.random.default_rng(seed)
    point = float(metric(y, s, eco))
    vals = np.empty(n_boot)
    for i in range(n_boot):
        pick = rs.integers(0, len(idx_groups), len(idx_groups))
        idx = np.concatenate([idx_groups[k] for k in pick])
        vals[i] = metric(y[idx], s[idx], eco[idx])
    ok = vals[np.isfinite(vals)]
    return {"point": point, "ci_low": float(np.quantile(ok, alpha / 2)) if ok.size else float("nan"),
            "ci_high": float(np.quantile(ok, 1 - alpha / 2)) if ok.size else float("nan"),
            "n": int(len(y)), "n_groups": len(idx_groups), "n_boot_valid": int(ok.size), "alpha": alpha}


def airwater_fit_predict(fit: pd.DataFrame, ev: pd.DataFrame, sc_fit: pd.DataFrame, sc_ev: pd.DataFrame):
    """Thermal incumbent 2, re-fitted outside the held-out ecoregion: OLS of Jul–Aug field water temperature on the
    watershed PRISM 1991–2020 tmax normal; score = −prediction.

    Numerically the same fit as ``troutrefuge_models.airwater_rule`` (asserted in a unit test), written here only so
    that the nine fold re-fits do **not** append to ``configs_tried.jsonl``: under lead ruling 3 they are folds, not
    configurations, and the D7 log must stay at 36 of 40.
    """
    m = (fit["date"].dt.month.isin([7, 8]).to_numpy() & fit["temp_field_degc"].notna().to_numpy()
         & sc_fit["tmax9120ws"].notna().to_numpy())
    x = sc_fit.loc[m, "tmax9120ws"].to_numpy(float)
    t = fit.loc[m, "temp_field_degc"].to_numpy(float)
    b1, b0 = np.polyfit(x, t, 1)
    return b0 + b1 * sc_ev["tmax9120ws"].to_numpy(float), (float(b0), float(b1), int(m.sum()))


# --------------------------------------------------------------------------- the nine held-out fits
def transfer_predictions(u: pd.DataFrame, blocks: dict, sel: dict, *, fit_roles=("train",), eval_role: str = "val",
                         fit_predict=None) -> tuple[pd.DataFrame, dict]:
    """Score every evaluation-cycle first visit with the model that never saw its ecoregion.

    ``sel`` holds the frozen phase-1 configurations; nothing is tuned here (lead ruling 3). Returns the long
    prediction frame and a per-block diagnostic dict.

    ``fit_roles`` / ``eval_role`` select the event: the validation event of 2026-11-12 ran with the defaults
    (fit on the training cycles, score 2018-19); the test event fits on ``("train", "val")`` and scores the test
    cycle. ``fit_predict`` overrides the learner entry point — the test path passes a single-threaded-prediction
    version so that the sealed predictions are bit-reproducible (threaded forests sum trees in arrival order);
    the default is the phase-1 entry point, unchanged, so the validation event's numbers are untouched.
    """
    fp = fit_predict or TM._fit_predict
    X_ch = pd.concat([blocks["geo"], blocks["streamcat"], blocks["wx"]], axis=1)
    X_inc = blocks["streamcat"]
    X_geo = blocks["geo"]
    for X in (X_ch, X_inc, X_geo):
        TT.assert_no_modelled_temperature(X.columns)
    tr_m = u["role"].isin(list(fit_roles)).to_numpy()
    va_m = (u["role"] == eval_role).to_numpy()
    y_all = u["y_cold"].to_numpy(float)
    parts, diag = [], {}
    for e in ECOS:
        inside = (u["ag_eco9"] == e).to_numpy()
        ev_m = va_m & inside
        if not ev_m.any():
            diag[e] = {"skipped": f"no {eval_role} row in this ecoregion"}
            continue
        # fit rows: training cycles outside the held-out ecoregion, and not sharing a location cluster with it
        inside_locs = set(u.loc[inside, "location_id"])
        shares_loc = u["location_id"].isin(inside_locs).to_numpy()
        fit_m = tr_m & ~inside & u["ag_eco9"].notna().to_numpy() & ~shares_loc
        dropped = int((tr_m & ~inside & shares_loc).sum())
        assert not (fit_m & ev_m).any(), "a fit row is also scored"
        assert not set(u.loc[fit_m, "location_id"]) & set(u.loc[ev_m, "location_id"]), "location overlap"
        assert e not in set(u.loc[fit_m, "ag_eco9"]), "held-out ecoregion leaked into the fit rows"
        fit, ev = u[fit_m].reset_index(drop=True), u[ev_m].reset_index(drop=True)
        y = y_all[fit_m]
        Xf = {k: (X[fit_m].reset_index(drop=True), X[ev_m].reset_index(drop=True))
              for k, X in (("ch", X_ch), ("inc", X_inc), ("geo", X_geo))}
        p = {}
        seeds = {}
        for name, (kind, xs) in (("gbm_challenger", ("gbm", "ch")), ("rf_occupancy_incumbent", ("rf", "inc")),
                                 ("feature_matched_rf", ("rf", "ch")), ("logistic_challenger", ("logistic", "ch"))):
            Xtr, Xev = Xf[xs]
            ss = TM.SEEDS if kind in ("gbm", "rf") else (0,)
            preds = [fp(kind, Xtr, y, Xev, sel[name], seed=s) for s in ss]
            p[name] = np.mean(preds, axis=0)
            if name == "gbm_challenger":
                seeds = {f"gbm_seed{s}": q for s, q in zip(ss, preds)}
        p["logistic_geo"] = fp("logistic", Xf["geo"][0], y, Xf["geo"][1], {"C": 1.0})
        p["location_knn"] = BI.knn_rate(fit, ev, k=15, y="y_cold")
        aw, aw_fit = airwater_fit_predict(fit, ev, Xf["inc"][0], Xf["inc"][1])
        p["airwater_rule"] = -aw
        p["mast_rule"] = -ev["mast_c"].to_numpy(float)
        p["msst_rule"] = -ev["msst_c"].to_numpy(float)
        parts.append(pd.DataFrame({"visit_id": ev["visit_id"].to_numpy(), "held_out_eco": e,
                                   "ag_eco9": ev["ag_eco9"].to_numpy(), "huc4": ev["huc4"].astype(str).to_numpy(),
                                   "y_cold": ev["y_cold"].to_numpy(float),
                                   **{f"s_{k}": v for k, v in p.items()}, **{f"s_{k}": v for k, v in seeds.items()}}))
        diag[e] = {"fit_n": int(fit_m.sum()), "fit_pos": int(y.sum()), "eval_n": int(ev_m.sum()),
                   "eval_pos": int(ev["y_cold"].sum()), "eval_neg": int((1 - ev["y_cold"]).sum()),
                   "eval_huc4": int(ev["huc4"].astype(str).nunique()),
                   "eval_huc4_with_pos": int(ev.loc[ev["y_cold"] == 1, "huc4"].astype(str).nunique()),
                   "fit_rows_dropped_for_location_overlap": dropped,
                   "airwater_fit": {"b0": aw_fit[0], "b1": aw_fit[1], "n": aw_fit[2]},
                   "mast_coverage": float(np.isfinite(p["mast_rule"]).mean()),
                   "msst_coverage": float(np.isfinite(p["msst_rule"]).mean())}
    pred = pd.concat(parts, ignore_index=True)
    assert len(pred) == len(pred["visit_id"].unique()), "a validation visit was scored more than once"
    return pred, diag


# --------------------------------------------------------------------------- the event
def transfer_registry_rows() -> int:
    """How many transfer rows this app already has (the event may run only once)."""
    import json

    from ...core import paths

    reg = paths.REPO_ROOT / "results" / "registry.jsonl"
    if not reg.is_file():
        return 0
    n = 0
    with reg.open() as fh:
        for line in fh:
            if "transfer_val" not in line:
                continue
            r = json.loads(line)
            if str(r.get("experiment", "")).startswith(f"{TT.APP}/transfer_val"):
                n += 1
    return n


def validation_event(split: dict, sha: str) -> dict:
    """The one pre-registered validation transfer event (lead ruling 4). Validation rows only.

    Every registry write happens **after** all computation: a crash therefore leaves no row and no results file, so
    "the event has not run" stays an honest statement and the single run is not spent.
    """
    import json

    from sentinel.core.runlog import TrainingRun
    from sentinel.eval import bootstrap as B

    if transfer_registry_rows():
        raise RuntimeError("the validation transfer event has already been run (registry rows exist); it runs once")
    rows: list[dict] = []          # registry writes are queued here and flushed at the end
    t0 = time.time()
    p1_dir = C.run_dir(TT.APP, "phase1")
    p1 = json.loads((p1_dir / "phase1_results.json").read_text())
    if p1["split_sha256"] != sha:
        raise RuntimeError("phase-1 results belong to another split")
    sel = {k: v["params"] for k, v in p1["selection"].items()}
    primary_family = p1["primary_challenger"]
    if primary_family != "gbm_challenger":
        raise RuntimeError(f"unexpected frozen primary challenger: {primary_family}")

    u, blocks = TT.build_frame()          # drops test-cycle rows and asserts none remain
    C.assert_no_test(u)
    out_dir = C.run_dir(TT.APP, "transfer_val")
    res = {"event": "validation ecoregion transfer (single pre-registered run)", "split_sha256": sha,
           "design_note_sha256": C.sha256_text((C.PREREG / "downstream_troutrefuge_ecoregion_transfer_design.md").read_text()),
           "lead_rulings_sha256": C.sha256_text((C.PREREG / "downstream_troutrefuge_transfer_lead_rulings_20261112.md").read_text()),
           "lead_rulings_registry_row": "0d6462029288",
           "frozen_configurations": sel, "alpha_per_track": ALPHA,
           "primary_metric": "within_eco_auroc", "secondary_metric": "pooled_auroc",
           "configuration_note": ("The nine held-out re-fits of each frozen configuration are folds, not "
                                  "configurations (lead ruling 3): no hyperparameter, feature set or selection choice "
                                  "changed, and the four free slots of the 40 may never be used now that a transfer "
                                  "number exists. The log therefore stays at 36 of 40 and nothing is written to "
                                  "configs_tried.jsonl by this event."),
           "is_claim": False, "claim_note": "validation event — no claim of any kind is made from these numbers"}
    with TrainingRun(C.WORKSTREAM, f"{TT.APP}/transfer_val", config={"split_sha256": sha, "alpha": ALPHA,
                                                                     "primary_metric": "within_eco_auroc"},
                     data=list(TT.DATA_MANIFESTS) + ["d7_mast"], plan_ref=C.PLAN_REF, artifacts_dir=str(out_dir)) as run:
        t_fit = time.time()
        pred, diag = transfer_predictions(u, blocks, sel)
        res["fit_seconds"] = round(time.time() - t_fit, 1)
        res["blocks"] = diag

        y = pred["y_cold"].to_numpy(float)
        eco = pred["held_out_eco"].to_numpy()
        g4 = pred["huc4"].fillna("NA").to_numpy()
        res["counts"] = eco_pair_counts(y, eco)
        res["counts"]["n"] = int(len(pred))
        res["counts"]["pos"] = int(y.sum())
        res["counts"]["huc4"] = int(pd.unique(g4).size)
        res["counts"]["huc4_with_pos"] = int(pd.unique(g4[y == 1]).size)
        res["counts"]["evaluable_blocks"] = sorted(e for e, v in res["counts"]["by_eco"].items() if v["pairs"] > 0)
        # events power rule, on the set that actually carries within-ecoregion pairs
        pair_m = np.isin(eco, [e for e, v in res["counts"]["by_eco"].items() if v["pairs"] > 0])
        res["power_rule"] = {"rule": f">= {POWER_MIN_POS} positives and >= {POWER_MIN_CLUSTERS} HUC4 with positives",
                             "pair_set_n": int(pair_m.sum()), "pair_set_pos": int(y[pair_m].sum()),
                             "pair_set_huc4_with_pos": int(pd.unique(g4[pair_m & (y == 1)]).size),
                             "pooled_pos": int(y.sum()), "pooled_huc4_with_pos": res["counts"]["huc4_with_pos"]}
        res["power_rule"]["met"] = bool(res["power_rule"]["pair_set_pos"] >= POWER_MIN_POS
                                        and res["power_rule"]["pair_set_huc4_with_pos"] >= POWER_MIN_CLUSTERS)

        # strongest simple baseline (design §8 item 6)
        simple = {}
        for mname, fn in METRICS.items():
            simple[mname] = max(SIMPLE_CANDIDATES, key=lambda k: (fn(y, pred[f"s_{k}"].to_numpy(float), eco)
                                                                  if np.isfinite(fn(y, pred[f"s_{k}"].to_numpy(float), eco)) else -np.inf))
        res["strongest_simple"] = {"by_primary_metric": simple["within_eco_auroc"], "by_pooled_metric": simple["pooled_auroc"],
                                   "scores": {k: {m: fn(y, pred[f"s_{k}"].to_numpy(float), eco) for m, fn in METRICS.items()}
                                              for k in SIMPLE_CANDIDATES},
                                   "rule": ("lead ruling 1 substitutes the within-ecoregion AUROC for the pooled AUROC in the "
                                            "decision rule, so the primary-metric choice is the designated one; the pooled "
                                            "choice of design §8 is reported next to it")}
        chosen_simple = simple["within_eco_auroc"]
        models = {"gbm_challenger": "s_gbm_challenger", "rf_occupancy_incumbent": "s_rf_occupancy_incumbent",
                  "feature_matched_rf": "s_feature_matched_rf", "logistic_challenger": "s_logistic_challenger",
                  "mast_rule": "s_mast_rule", "msst_rule": "s_msst_rule", "airwater_rule": "s_airwater_rule",
                  "location_knn": "s_location_knn", "logistic_geo": "s_logistic_geo"}
        comparators = [chosen_simple if c == "strongest_simple" else c for c in COMPARATORS]
        res["comparators"] = {"listed": list(COMPARATORS), "resolved": comparators, "m_holm": len(comparators)}

        # --- single-model metrics with 97.5 % intervals
        t_boot = time.time()
        res["scores"] = {}
        for name, col in models.items():
            s = pred[col].to_numpy(float)
            res["scores"][name] = {m: cluster_ci(fn, y, s, eco, g4) for m, fn in METRICS.items()}
            for m in METRICS:
                v = res["scores"][name][m]
                rows.append(dict(app=TT.APP, experiment="transfer_val/blocks_pooled", model=name, metric=m, value=v["point"],
                                 split="transfer_val_nrsa1819", n=v["n"],
                                 ci={"ci_low": v["ci_low"], "ci_high": v["ci_high"]},
                                 ci_method=f"cluster bootstrap over HUC4, B={N_BOOT}, {100*(1-ALPHA):.1f} % percentile "
                                           "(Bonferroni over the two D7 tracks)",
                                 is_baseline=name != "gbm_challenger", data_manifests=list(TT.DATA_MANIFESTS),
                                 notes="validation ecoregion-transfer event; not a claim",
                                 extra={"event": "transfer_validation", "primary_metric": m == "within_eco_auroc"}))

        # --- paired differences of the primary challenger against each of the six comparators
        res["paired"] = {}
        res["holm"] = {}
        ch = pred["s_gbm_challenger"].to_numpy(float)
        seed_cols = sorted(c for c in pred.columns if c.startswith("s_gbm_seed"))
        for m, fn in METRICS.items():
            pv, block = {}, {}
            for b in comparators:
                sb = pred[models[b]].to_numpy(float)
                d = paired_cluster_bootstrap(fn, y, ch, sb, eco, g4)
                ok = np.isfinite(sb) & np.isfinite(ch) & np.isfinite(y)
                d["per_seed_diff"] = [fn(y[ok], pred[c].to_numpy(float)[ok], eco[ok]) - fn(y[ok], sb[ok], eco[ok])
                                      for c in seed_cols]
                d["per_seed_all_positive"] = bool(all(x > 0 for x in d["per_seed_diff"]))
                d["comparator_coverage"] = float(np.isfinite(sb).mean())
                block[b] = d
                pv[b] = d["p_value"]
                rows.append(dict(app=TT.APP, experiment="transfer_val/paired", model="gbm_challenger",
                                 metric=f"{m}_diff_vs_{b}", value=d["diff"], split="transfer_val_nrsa1819", n=d["n"],
                                 ci=d, ci_method=f"paired cluster bootstrap over HUC4, B={N_BOOT}, "
                                                 f"{100*(1-ALPHA):.1f} % percentile (Bonferroni over the two D7 tracks)",
                                 data_manifests=list(TT.DATA_MANIFESTS),
                                 notes="validation ecoregion-transfer event; not a claim",
                                 extra={"p_value": d["p_value"], "per_seed_diff": d["per_seed_diff"],
                                        "primary_metric": m == "within_eco_auroc", "event": "transfer_validation"}))
            h = B.holm_bonferroni(pv, alpha=ALPHA)
            for b in comparators:
                block[b]["holm_reject"] = bool(h[b])
            res["paired"][m] = block
            res["holm"][m] = {"alpha": ALPHA, "m": len(comparators), "p_values": pv,
                              "reject": {k: bool(v) for k, v in h.items()},
                              "all_rejected": bool(all(h.values())),
                              "all_ci_exclude_zero": bool(all(block[b]["ci_low"] > 0 for b in comparators)),
                              "all_per_seed_positive": bool(all(block[b]["per_seed_all_positive"] for b in comparators))}
        res["boot_seconds"] = round(time.time() - t_boot, 1)

        # --- HUC2 sensitivity (no decision weight, design §7)
        h2 = pd.Series(g4).str[:2].to_numpy()
        res["huc2_sensitivity"] = {m: {b: paired_cluster_bootstrap(fn, y, ch, pred[models[b]].to_numpy(float), eco, h2)
                                       for b in comparators} for m, fn in METRICS.items()}

        # --- per-block descriptive AUROCs (no decision weight, design §8)
        res["per_block"] = {}
        for e, v in res["counts"]["by_eco"].items():
            k = eco == e
            row = {"n": v["n"], "pos": v["pos"], "neg": v["neg"], "pairs": v["pairs"],
                   "evaluable": bool(v["pos"] >= POWER_MIN_POS and v["neg"] >= POWER_MIN_POS
                                     and pd.unique(g4[k & (y == 1)]).size >= POWER_MIN_CLUSTERS
                                     and pd.unique(g4[k & (y == 0)]).size >= POWER_MIN_CLUSTERS)}
            for name, col in models.items():
                row[name] = C.fast_auroc(y[k][np.isfinite(pred[col].to_numpy(float)[k])],
                                         pred[col].to_numpy(float)[k][np.isfinite(pred[col].to_numpy(float)[k])]) \
                    if v["pairs"] > 0 else float("nan")
            row["challenger_minus_incumbent"] = (row["gbm_challenger"] - row["rf_occupancy_incumbent"]
                                                 if v["pairs"] > 0 else float("nan"))
            res["per_block"][e] = row
        ev_blocks = [e for e, r in res["per_block"].items() if r["pairs"] > 0]
        res["per_block_summary"] = {"blocks_with_pairs": len(ev_blocks),
                                    "blocks_evaluable_by_power_rule": [e for e in ev_blocks if res["per_block"][e]["evaluable"]],
                                    "challenger_ahead_of_incumbent_in": int(sum(res["per_block"][e]["challenger_minus_incumbent"] > 0
                                                                                for e in ev_blocks)),
                                    "of_blocks": len(ev_blocks)}

        res["wall_seconds"] = round(time.time() - t0, 1)
        res["threads"] = C.N_THREADS
        # ---- all computation done: now (and only now) write the registry rows and the results file
        if transfer_registry_rows():
            raise RuntimeError("transfer rows appeared while the event was running; refusing to write twice")
        for r in rows:
            C.log_metric(**r)
        res["registry_rows_written"] = len(rows)
        pred.to_parquet(out_dir / "transfer_val_predictions.parquet", index=False)
        run.metric("transfer_val/within_eco_auroc/gbm_challenger", res["scores"]["gbm_challenger"]["within_eco_auroc"]["point"])
        run.metric("transfer_val/pooled_auroc/gbm_challenger", res["scores"]["gbm_challenger"]["pooled_auroc"]["point"])
        C.write_json(out_dir / "transfer_val_results.json", res)
    return res
