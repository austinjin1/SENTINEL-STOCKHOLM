#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Discharge-input step 1: the lever engineer's OWN parallel metric, exactly as declared before any number in
``sentinel_runs/hydromet/sota/discharge_input_v1/own_metric_definition.json`` (0444, 2026-11-14 02:06:42 EST).

    python -B scripts/eval/sota_hydromet_dq_own_metric.py [--register]

**THIS METRIC IS NOT THE BAR.** The bar (3-seed claim-form J_sonde <= 0.10958) is produced by the code and rows that
produced G1's figure, not here (lead ruling 2 of 2026-11-14; ``stop_rule.json`` "computed_by").

Definition (copied from the declaration):
* cell: 256 reference inner sites × train block; cells where the observation is approved and BOTH compared members
  are finite; a site enters an endpoint only with >= 60 such days;
* per endpoint: MSE(member) / Var(observation) on those cells; also RMSE (original units) and median per-site RMSE;
* summary: mean over the 4 primary endpoints of the standardised MSE;
* comparison: flow-scaled member minus its unscaled counterpart on identical rows (per endpoint and summary);
* uncertainty: paired bootstrap over basin groups, B = 2000, descriptive;
* seeds: one flow-scaled calibration per Q̂ seed (0, 1, 2); the unscaled counterpart once.

Members (construction (b), the bar-facing donor rule): temperature endpoints from ``dq_air2stream_q_regional_ws_s{k}``
against ``dq_air2stream_regional_ws``; DO endpoints from ``dq_dosat_ratio[air2stream_q_regional]_ws_s{k}`` against
``dq_dosat_ratio[air2stream_regional]_ws``. Every row carries the travelling sentence of
``member_construction_ruling.json``: the inner split is a development cell; no number from it estimates
generalisation for any model.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

PRIMARY = ("temp_c_mean", "temp_c_7dadm", "do_mgl_mean", "do_mgl_min")
RUN = "discharge_input_v1"
TRAVEL = ("the inner split is a DEVELOPMENT cell in which every compared model - ours and every reference - is fitted "
          "and selected; no number from it estimates generalisation for any of them")
NOT_BAR = "OWN PARALLEL METRIC - NOT THE BAR (the bar is the lead's claim-form J_sonde <= 0.10958)"
SNAPSHOT_ROW = "e5204edddc21"
B, MIN_DAYS = 2000, 60


def _pair_stats(obs, a, b, groups):
    """Per-basin-group sufficient statistics for one endpoint on cells where obs, a and b are all finite, after the
    >= 60-day site rule. Returns dict group -> (n, sum_obs, sum_obs2, sse_a, sse_b) and site-level RMSEs."""
    ok = np.isfinite(obs) & np.isfinite(a) & np.isfinite(b)
    keep = ok.sum(axis=1) >= MIN_DAYS
    ok &= keep[:, None]
    st, rm_a, rm_b = {}, [], []
    for i in np.flatnonzero(keep):
        m = ok[i]
        o, x, y = obs[i, m].astype("float64"), a[i, m].astype("float64"), b[i, m].astype("float64")
        g = groups[i]
        n0, s0, q0, ea, eb = st.get(g, (0, 0.0, 0.0, 0.0, 0.0))
        st[g] = (n0 + len(o), s0 + o.sum(), q0 + (o ** 2).sum(), ea + ((x - o) ** 2).sum(), eb + ((y - o) ** 2).sum())
        rm_a.append(float(np.sqrt(np.mean((x - o) ** 2))))
        rm_b.append(float(np.sqrt(np.mean((y - o) ** 2))))
    return st, int(keep.sum()), int(ok.sum()), rm_a, rm_b


def _std_mse(st, gs):
    n = sum(st[g][0] for g in gs)
    s = sum(st[g][1] for g in gs)
    q = sum(st[g][2] for g in gs)
    var = q / n - (s / n) ** 2
    return sum(st[g][3] for g in gs) / n / var, sum(st[g][4] for g in gs) / n / var


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    from sentinel.core.registry import file_sha256, log_result
    from sentinel.core.runlog import TrainingRun
    from sentinel.hydromet_sota import runner as SR
    from sentinel.hydromet_sota.data import load_lever_train
    from sentinel.models.hydromet import evaluate as E

    root = SR.ROOT / RUN
    mdir = root / "dq_members_b"
    defn = root / "own_metric_definition.json"
    sr = root / "stop_rule.json"
    names = {"u_T": "dq_air2stream_regional_ws", "u_DO": "dq_dosat_ratio[air2stream_regional]_ws"}
    for k in (0, 1, 2):
        names[f"q_T{k}"] = f"dq_air2stream_q_regional_ws_s{k}"
        names[f"q_DO{k}"] = f"dq_dosat_ratio[air2stream_q_regional]_ws_s{k}"
    files = {key: mdir / "predictions" / f"{nm}__inner.npz" for key, nm in names.items()}
    miss = [str(f) for f in files.values() if not f.exists()]
    if miss:
        raise SystemExit(f"member predictions missing (run the members stage for seeds 0,1,2 first): {miss}")
    for k in (0, 1, 2):
        info = json.loads((root / f"dq_qstack_s{k}" / "qstack_info.json").read_text())
        if info.get("qhat_provenance") != "qhat_clean_stop" or info.get("n_inner_rows_in_fit_or_stop") != 0:
            raise SystemExit(f"Q-hat seed {k} is not a clean-stop build: {info.get('qhat_provenance')}")
    from sentinel.core import paths

    prov = {"entry_sha256": file_sha256(paths.REPO_ROOT / "docs/preregistration/hydromet_sota_discharge_input_entry.md"),
            "stop_rule_sha256": file_sha256(sr), "own_metric_definition_sha256": file_sha256(defn),
            "prereg_snapshot_row": SNAPSHOT_ROW, "qhat_provenance": "qhat_clean_stop",
            "gbm_py_sha256": file_sha256(paths.REPO_ROOT / "sentinel/hydromet_sota/gbm.py")}
    out = mdir / "own_metric.json"
    t0 = time.time()
    with TrainingRun("M6-hydromet", "M6SOTA/discharge_input_v1 own metric (NOT THE BAR)", config=prov,
                     data=["sonde_daily", "hydromet_sota"], plan_ref="hydromet_sota_discharge_input_entry.md §5",
                     iteration="round3", artifacts_dir=str(mdir)) as run:
        data, fit_idx, inner_idx, _w, _aux, info = load_lever_train(lever1a=False, q_only_sites=False, weak=False,
                                                                     aux_q=True, log=print)
        ii = np.asarray(inner_idx, int)
        ti = np.flatnonzero(data.block_mask("train"))
        groups = np.asarray(data.basin_group)[ii]
        obs = {}
        for v in PRIMARY:
            y = data.y[ii][:, ti, data.vi(v)].astype("float64")
            appr = data.target_mask(v, "train", ii, approved_only=True)[ii][:, ti]
            obs[v] = np.where(appr, y, np.nan)
        P = {key: E.align_predictions(E.load_predictions(f), data, ii, ti) for key, f in files.items()}
        res = {"definition": str(defn), "not_the_bar": NOT_BAR, "travelling_sentence": TRAVEL, **prov, "seeds": {}}
        rs = np.random.default_rng(0)
        ug = sorted(set(groups))
        boot_idx = [rs.choice(len(ug), len(ug), replace=True) for _ in range(B)]
        for k in (0, 1, 2):
            per, stats = {}, {}
            for v in PRIMARY:
                key_q, key_u = (f"q_T{k}", "u_T") if v.startswith("temp") else (f"q_DO{k}", "u_DO")
                st, n_sites, n_cells, rm_q, rm_u = _pair_stats(obs[v], P[key_q][v], P[key_u][v], groups)
                sq, su = _std_mse(st, list(st))
                stats[v] = st
                per[v] = {"std_mse_flow_scaled": sq, "std_mse_unscaled": su, "delta": sq - su,
                          "n_sites": n_sites, "n_cells": n_cells, "n_groups": len(st),
                          "median_site_rmse_flow_scaled": float(np.median(rm_q)),
                          "median_site_rmse_unscaled": float(np.median(rm_u))}
            summ = float(np.mean([per[v]["delta"] for v in PRIMARY]))
            bd = []
            for bi in boot_idx:
                gsel = [ug[j] for j in bi]
                vals = []
                for v in PRIMARY:
                    gs = [g for g in gsel if g in stats[v]]
                    sq, su = _std_mse(stats[v], gs)
                    vals.append(sq - su)
                bd.append(float(np.mean(vals)))
            lo, hi = np.percentile(bd, [2.5, 97.5])
            res["seeds"][k] = {"per_endpoint": per, "summary_delta": summ, "ci95": [float(lo), float(hi)],
                               "summary_flow_scaled": float(np.mean([per[v]["std_mse_flow_scaled"] for v in PRIMARY])),
                               "summary_unscaled": float(np.mean([per[v]["std_mse_unscaled"] for v in PRIMARY]))}
        res["three_seed_mean_summary_delta"] = float(np.mean([res["seeds"][k]["summary_delta"] for k in (0, 1, 2)]))
        res["minutes"] = round((time.time() - t0) / 60, 2)
        out.write_text(json.dumps(res, indent=1, default=str))
        run.metric("three_seed_mean_summary_delta", res["three_seed_mean_summary_delta"])
        print(json.dumps({k: v for k, v in res.items() if k != "seeds"}, indent=1, default=str))
        if a.register:
            common = dict(workstream="M6-hydromet", experiment="M6SOTA/discharge_input_v1",
                          split="inner (256 reference inner sites x train block); development cell",
                          artifacts=[str(out)], data_manifests=["sonde_daily", "hydromet_sota"])
            ex = {**prov, "bar": 0.10958, "bar_met": "not computed here (lead's scorer)", "not_the_bar": True,
                  "travelling_sentence": TRAVEL}
            for k in (0, 1, 2):
                s = res["seeds"][k]
                row = log_result(**common, model=f"flow-scaled s{k} minus unscaled (construction b)",
                                 metric="own_std_mse_delta_obs_sd", value=s["summary_delta"], ci_low=s["ci95"][0],
                                 ci_high=s["ci95"][1], ci_method=f"paired basin-group bootstrap B={B}",
                                 n=int(sum(s["per_endpoint"][v]["n_sites"] for v in PRIMARY)),
                                 notes=f"{NOT_BAR}. {TRAVEL}.",
                                 extra={**ex, "seed": k, "members": [names[f"q_T{k}"], names[f"q_DO{k}"],
                                                                     names["u_T"], names["u_DO"]],
                                        "per_endpoint": s["per_endpoint"]})
                print("registered", row["id"], "seed", k)
            row = log_result(**common, model="flow-scaled 3-seed mean minus unscaled (construction b)",
                             metric="own_std_mse_delta_obs_sd_3seed_mean", value=res["three_seed_mean_summary_delta"],
                             notes=f"{NOT_BAR}. {TRAVEL}.", extra={**ex, "seeds": [0, 1, 2]})
            print("registered", row["id"], "3-seed mean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
