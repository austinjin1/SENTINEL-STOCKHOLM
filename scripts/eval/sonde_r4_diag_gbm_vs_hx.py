#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Round-4 DEVELOPMENT diagnostic (lead, 2026-12-15): why did the tuned hourly GBM (Q19) beat SONDE-HX C1 on fold 1?
It reads existing out-of-fold forecasts only. Nothing is fitted, nothing is registered, and no round-3 claim is
touched.

What it scores, with exactly the S-1 scorer (score_oof's path: plausible clip, back-transform, pinball CRPS on the
common rows):
- SONDE-HX C1 against GBM-hourly Q19;
- the three Chronos-2 zero-shot modes (uni, multi, cov), from the per-site files restricted to fold-1 OOF rows;
Not scored here: climatology. Its reference needs the stamped climatology product.

Breakdowns, each by variable and lead:
- the median per-site skill and the pooled skill;
- site type (sites.parquet site_type);
- season of the issue date (DJF, MAM, JJA, SON);
- drainage-area tercile;
- the 5-95 % interval coverage and the median absolute error of the median.

It runs under the M1 round-4 code pin (sonde_r4.pins.require). With --register it writes development rows,
experiment ``sonde_r4/diag_fold<F>``, pre_review true: one per (variable, lead, arm), the median per-site CRPS skill
against GBM-hourly Q19, with the pooled skill and 90 % coverage in extra.

Usage: python -B scripts/eval/sonde_r4_diag_gbm_vs_hx.py --fold 1 --out <dir> [--register]"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sentinel.core import paths  # noqa: E402
from sentinel.models.baselines.sonde_baselines import QUANTILES  # noqa: E402
from sentinel.models.sonde.evaluate import score_rows  # noqa: E402
from sentinel.models.sonde_r3 import hx_data as HD  # noqa: E402

RUN = paths.RUNS_ROOT / "sonde" / "round3"
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON",
          10: "SON", 11: "SON"}
Q05, Q50, Q95 = (list(np.round(QUANTILES, 2)).index(x) for x in (0.05, 0.5, 0.95))


def _driver():
    spec = importlib.util.spec_from_file_location("sonde_r3_cv", REPO / "scripts" / "train" / "sonde_r3_cv.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["sonde_r3_cv"] = m
    spec.loader.exec_module(m)
    return m


def chronos_on(c: dict, mode: str, v: str) -> dict:
    """Chronos-2 per-site forecasts on the candidate's (si, ti) rows (NaN where a site file lacks the row)."""
    t = HD.PRIMARY.index(v)
    src = RUN / "chronos_sites" / f"{mode}_t{t}"
    q = np.full(c["qm"].shape, np.nan, np.float32)
    key = c["si"].astype(np.int64) * 1_000_000 + c["ti"].astype(np.int64)
    pos = {k: i for i, k in enumerate(key)}
    for sid in np.unique(c["sites"]):
        f = src / f"{sid}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        idx = np.array([pos.get(int(s) * 1_000_000 + int(tt), -1) for s, tt in zip(z["si"], z["ti"])])
        ok = idx >= 0
        q[idx[ok]] = z["qm"][ok][:, :, 0, :]
    return {"qm": q}


def dates_of(ti: np.ndarray) -> pd.DatetimeIndex:
    """Issue dates from any per-site Chronos file (ti indexes the shared daily cube)."""
    for f in sorted((RUN / "chronos_sites" / "uni_t0").glob("*.npz"))[:50]:
        z = np.load(f)
        if z["ti"].size:
            d0 = pd.Timestamp(z["dates"][0]) - pd.Timedelta(days=int(z["ti"][0]))
            return d0 + pd.to_timedelta(ti, unit="D")
    raise RuntimeError("no per-site file to anchor the date axis")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    from sentinel.models.sonde_r4 import pins
    pin = pins.require(__file__)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = _driver()
    fdir = RUN / f"fold{a.fold}"
    hx_file = fdir / "sonde_hx_C1_s0" / "oof_sonde_hx_C1_s0.npz"
    gbm_file = fdir / "gbm_hourly_Q19" / "oof_gbm_hourly_Q19.npz"
    meta = pd.read_parquet(paths.PROCESSED / "sites" / "sites.parquet").set_index("site_id")
    rows = []
    for v in HD.PRIMARY:
        c = m._oof_var(hx_file, v)
        from sentinel.data import reserved
        reserved.assert_no_reserved(np.unique(c["sites"]), "round-4 diagnosis loader")   # ruling 01
        r = m.align_reference(c, m._oof_var(gbm_file, v), v)
        arms = {"sonde_hx_C1": c["qm"], "gbm_Q19": r["qm"]}
        for mode in ("uni", "multi", "cov"):
            arms[f"chronos2_{mode}"] = chronos_on(c, mode, v)["qm"]
        dates = dates_of(c["ti"])
        for li, lead in enumerate(HD.LEADS_H):
            y = c["ym"][:, li]
            ok = np.isfinite(y)
            for q in arms.values():
                ok &= np.isfinite(q[:, li]).all(1)
            sites = c["sites"][ok]
            d = {"site": sites, "var": v, "lead": lead, "season": [SEASON[x] for x in dates[ok].month],
                 "site_type": meta.reindex(sites)["site_type"].fillna("NA").to_numpy(),
                 "drain_km2": meta.reindex(sites)["drain_area_km2"].to_numpy(float)}
            for name, q in arms.items():
                s = score_rows(v, q[ok, li], y[ok], sites, np.zeros(ok.sum(), "datetime64[D]"), lead, name)
                d[f"crps_{name}"] = s["crps"].to_numpy(float)
                qs = np.sort(m_from(v, q[ok, li]), axis=1)
                yy = m_from(v, y[ok])
                d[f"cov90_{name}"] = ((yy >= qs[:, Q05]) & (yy <= qs[:, Q95])).astype(float)
                d[f"ae50_{name}"] = np.abs(yy - qs[:, Q50])
            rows.append(pd.DataFrame(d))
    df = pd.concat(rows, ignore_index=True)
    df["area_tercile"] = pd.qcut(df["drain_km2"].rank(method="first"), 3, labels=["small", "mid", "large"]) \
        .astype(str).where(np.isfinite(df["drain_km2"]), "NA")
    arms = [c[5:] for c in df.columns if c.startswith("crps_")]

    def summary(g: pd.DataFrame) -> pd.Series:
        site = g.groupby("site")[[f"crps_{x}" for x in arms]].mean()
        res = {"n_rows": len(g), "n_sites": len(site)}
        for x in arms:
            if x == "gbm_Q19":
                continue
            sk = 1 - site[f"crps_{x}"] / site["crps_gbm_Q19"]
            res[f"median_site_skill_{x}_vs_gbm"] = float(np.median(sk[np.isfinite(sk)])) if len(sk) else np.nan
            res[f"pooled_skill_{x}_vs_gbm"] = float(1 - g[f"crps_{x}"].sum() / g["crps_gbm_Q19"].sum())
        for x in arms:
            res[f"crps_mean_{x}"] = float(g[f"crps_{x}"].mean())
            res[f"cov90_{x}"] = float(g[f"cov90_{x}"].mean())
            res[f"mae50_{x}"] = float(g[f"ae50_{x}"].mean())
        return pd.Series(res)

    tabs = {}
    for name, keys in {"by_var_lead": ["var", "lead"], "by_var_lead_sitetype": ["var", "lead", "site_type"],
                       "by_var_season": ["var", "season"], "by_var_area": ["var", "area_tercile"],
                       "by_var_sitetype": ["var", "site_type"]}.items():
        t = df.groupby(keys).apply(summary).reset_index()
        t.to_csv(out / f"{name}.csv", index=False)
        tabs[name] = t
    (out / "README.json").write_text(json.dumps({
        "what": "round-4 DEVELOPMENT diagnostic; fold-1 OOF; nothing registered", "fold": a.fold,
        "files": {"sonde_hx_C1": str(hx_file), "gbm_Q19": str(gbm_file), "chronos": str(RUN / "chronos_sites")},
        "rows": int(len(df)), "skill": "1 - CRPS_arm / CRPS_gbm per site (median over sites) and pooled"}, indent=1))
    if a.register:
        from sentinel.core.registry import log_result
        t = tabs["by_var_lead"]
        for _, r in t.iterrows():
            for x in arms:
                if x == "gbm_Q19":
                    continue
                log_result(workstream="M1-sonde", experiment=f"sonde_r4/diag_fold{a.fold}", model=x,
                           metric="median_site_crps_skill_vs_gbm_Q19", value=float(r[f"median_site_skill_{x}_vs_gbm"]),
                           target=r["var"], split=f"round-3 fold {a.fold} OOF rows (round-4 development diagnosis)",
                           notes="round-4 development diagnosis (lead 2026-12-15); not a gate or claim",
                           extra={"pre_review": True, "lead_h": int(r["lead"]),
                                  "pooled_skill": float(r[f"pooled_skill_{x}_vs_gbm"]),
                                  "cov90": float(r[f"cov90_{x}"]), "cov90_gbm_Q19": float(r["cov90_gbm_Q19"]),
                                  "n_sites": int(r["n_sites"]), "n_rows": int(r["n_rows"]),
                                  "r4_codepin_row": pin["codepin_row"]})
    pd.set_option("display.width", 250)
    print(tabs["by_var_lead"][["var", "lead", "n_sites"] + [c for c in tabs["by_var_lead"].columns
                                                          if c.startswith("median_site_skill")]].round(4))
    return 0


def m_from(v, x):
    from sentinel.models.sonde.data import to_model_space  # noqa: F401  (the inverse lives beside it)
    from sentinel.models.sonde.evaluate import from_model_space
    return from_model_space(v, np.asarray(x, dtype="float64"))


if __name__ == "__main__":
    raise SystemExit(main())
