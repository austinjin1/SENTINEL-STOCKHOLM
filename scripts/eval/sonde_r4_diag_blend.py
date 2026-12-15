#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Round-4 DEVELOPMENT diagnostic: how much could a simple, unfitted combination of GBM-hourly Q19 and Chronos-2
zero-shot (cov mode) gain on fold-1 OOF rows? It reads existing forecasts only; nothing is fitted or registered.
- vincent: the quantile-wise mean of the two forecasts (equal weights, no fitting).
- oracle_lead: the better arm per (variable, lead), picked on these same rows. It is an optimistic upper bound for
  a lead-wise switch; never a result.
Skill is against GBM Q19: 1 - CRPS_arm / CRPS_gbm, as the median over sites and pooled.
It runs under the M1 round-4 code pin. With --register it writes development rows, experiment
``sonde_r4/diag_blend_fold<F>``: the equal-weight average's median per-site skill against GBM Q19, per
(variable, lead).

Usage: python -B scripts/eval/sonde_r4_diag_blend.py --fold 1 [--register]"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from sentinel.models.sonde.evaluate import score_rows  # noqa: E402
from sentinel.models.sonde_r3 import hx_data as HD  # noqa: E402

spec = importlib.util.spec_from_file_location("diag", REPO / "scripts" / "eval" / "sonde_r4_diag_gbm_vs_hx.py")
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    from sentinel.models.sonde_r4 import pins
    pin = pins.require(__file__)
    m = D._driver()
    fdir = D.RUN / f"fold{a.fold}"
    hx_file = fdir / "sonde_hx_C1_s0" / "oof_sonde_hx_C1_s0.npz"
    gbm_file = fdir / "gbm_hourly_Q19" / "oof_gbm_hourly_Q19.npz"
    res = []
    for v in HD.PRIMARY:
        c = m._oof_var(hx_file, v)
        g = m.align_reference(c, m._oof_var(gbm_file, v), v)["qm"]
        ch = D.chronos_on(c, "cov", v)["qm"]
        for li, lead in enumerate(HD.LEADS_H):
            y = c["ym"][:, li]
            ok = np.isfinite(y) & np.isfinite(g[:, li]).all(1) & np.isfinite(ch[:, li]).all(1)
            sites = c["sites"][ok]
            arms = {"gbm": g[ok, li], "chronos_cov": ch[ok, li],
                    "vincent": 0.5 * (np.sort(g[ok, li], 1) + np.sort(ch[ok, li], 1))}
            crps = {k: score_rows(v, q, y[ok], sites, np.zeros(ok.sum(), "datetime64[D]"), lead, k)["crps"]
                    .to_numpy(float) for k, q in arms.items()}
            df = pd.DataFrame({"site": sites, **crps}).groupby("site").mean()
            row = {"var": v, "lead": lead, "n_sites": len(df)}
            for k in ("chronos_cov", "vincent"):
                sk = 1 - df[k] / df["gbm"]
                row[f"{k}_med"] = float(np.median(sk))
                row[f"{k}_pool"] = float(1 - crps[k].sum() / crps["gbm"].sum())
            res.append(row)
    t = pd.DataFrame(res)
    t["oracle_lead_med"] = t[["chronos_cov_med"]].clip(lower=0).max(axis=1)
    pd.set_option("display.width", 200)
    print(t.round(3).to_string(index=False))
    out = D.RUN.parent / "round4_dev" / f"diag_fold{a.fold}" / "blend.csv"
    t.to_csv(out, index=False)
    if a.register:
        from sentinel.core.registry import log_result
        for _, r in t.iterrows():
            log_result(workstream="M1-sonde", experiment=f"sonde_r4/diag_blend_fold{a.fold}",
                       model="vincent_gbm_chronos_cov", metric="median_site_crps_skill_vs_gbm_Q19",
                       value=float(r["vincent_med"]), target=r["var"],
                       split=f"round-3 fold {a.fold} OOF rows (round-4 development diagnosis)",
                       notes="unfitted equal-weight quantile average; development diagnosis, not a gate",
                       extra={"pre_review": True, "lead_h": int(r["lead"]), "pooled_skill": float(r["vincent_pool"]),
                              "n_sites": int(r["n_sites"]), "r4_codepin_row": pin["codepin_row"]})
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
