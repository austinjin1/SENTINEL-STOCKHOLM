#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Round-4 DEVELOPMENT SCREEN of R4-A (lead, 2026-12-15): a lead-wise stacked quantile combination of GBM-hourly
Q19, Chronos-2 zero-shot cov and Chronos-2 zero-shot uni. It runs under the M1 round-4 code pin. It is a SCREEN
only: no gate, no claim.

- Weights: per (variable, lead), fitted on the fold's EARLY-STOPPING rows (sonde_r4_gbm_es_forecast.py output plus
  the Chronos per-site files).
- Scored: the fold's OUT-OF-FOLD rows (the round-3 OOF file plus the Chronos per-site files). Their sites are
  disjoint from the ES sites (checked; refused otherwise).
- References: each member alone. The worst case over references is reported.
- Rows registered with --register: experiment ``sonde_r4/screen_R4A_fold<F>``, pre_review true, marked SCREEN.

Usage: python -B scripts/eval/sonde_r4_stack_screen.py --fold 1 [--register]"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from sentinel.core import paths  # noqa: E402
from sentinel.models.sonde_r3 import hx_data as HD  # noqa: E402
from sentinel.models.sonde_r4 import pins  # noqa: E402
from sentinel.models.sonde_r4 import stack as ST  # noqa: E402

spec = importlib.util.spec_from_file_location("r4diag", REPO / "scripts" / "eval" / "sonde_r4_diag_gbm_vs_hx.py")
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)
MEMBERS = ("gbm_Q19", "chronos2_cov", "chronos2_uni")


def members_on(m, gbm_file: Path, v: str) -> dict:
    """The three members on the GBM file's rows (si, ti, sites)."""
    g = m._oof_var(gbm_file, v)
    out = {"si": g["si"], "ti": g["ti"], "sites": g["sites"], "ym": g["ym"], "gbm_Q19": g["qm"]}
    for mode in ("cov", "uni"):
        out[f"chronos2_{mode}"] = D.chronos_on({**g, "qm": g["qm"]}, mode, v)["qm"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    pin = pins.require(__file__)
    m = D._driver()
    es_file = paths.RUNS_ROOT / "sonde" / "round4_dev" / f"fold{a.fold}" / "gbm_Q19_es.npz"
    oof_file = m.RUN / f"fold{a.fold}" / "gbm_hourly_Q19" / "oof_gbm_hourly_Q19.npz"
    res = []
    for v in HD.PRIMARY:
        es, oof = members_on(m, es_file, v), members_on(m, oof_file, v)
        from sentinel.data import reserved
        reserved.assert_no_reserved(np.unique(np.r_[es["sites"], oof["sites"]]), "round-4 R4-A loader")  # ruling 01
        ST.disjoint_sites(es["sites"], oof["sites"])
        for li, lead in enumerate(HD.LEADS_H):
            def rows(d):
                ok = np.isfinite(d["ym"][:, li])
                for k in MEMBERS:
                    ok &= np.isfinite(d[k][:, li]).all(1)
                return ok
            ke, ko = rows(es), rows(oof)
            fit = ST.fit_weights(v, [es[k][ke, li] for k in MEMBERS], es["ym"][ke, li], es["sites"][ke])
            cand = ST.combine([oof[k][ko, li] for k in MEMBERS], np.asarray(fit["weights"]))
            sk = ST.skill_table(v, cand, {k: oof[k][ko, li] for k in MEMBERS}, oof["ym"][ko, li], oof["sites"][ko])
            worst = min(sk, key=lambda k: sk[k]["median_site_skill"])
            res.append({"var": v, "lead": lead, "weights": dict(zip(MEMBERS, fit["weights"])),
                        "es_rows": fit["n_rows"], "es_sites": fit["n_sites"], "skill": sk, "worst_reference": worst,
                        "worst_median_site_skill": sk[worst]["median_site_skill"]})
            print(f"{v:18s} {lead:3d}h  w={np.round(fit['weights'], 2)}  worst={worst:13s} "
                  f"{sk[worst]['median_site_skill']:+.3f}  vs GBM {sk['gbm_Q19']['median_site_skill']:+.3f}",
                  flush=True)
    out = paths.RUNS_ROOT / "sonde" / "round4_dev" / f"fold{a.fold}" / "screen_R4A.json"
    out.write_text(json.dumps({"screen": "R4-A, development only", "pin": pin, "results": res}, indent=1))
    if a.register:
        from sentinel.core.registry import log_result
        for r in res:
            for ref, s in r["skill"].items():
                log_result(workstream="M1-sonde", experiment=f"sonde_r4/screen_R4A_fold{a.fold}", model="R4A_stack",
                           metric=f"median_site_crps_skill_vs_{ref}", value=s["median_site_skill"], target=r["var"],
                           split=f"round-3 fold {a.fold} OOF rows (development SCREEN; weights on ES sites only)",
                           notes="R4-A SCREEN only (lead 2026-12-15); not a gate or claim",
                           extra={"pre_review": True, "screen": True, "lead_h": r["lead"], "weights": r["weights"],
                                  "pooled_skill": s["pooled_skill"], "n_sites": s["n_sites"], "n_rows": s["n_rows"],
                                  "es_rows": r["es_rows"], "es_sites": r["es_sites"],
                                  "r4_codepin_row": pin["codepin_row"]})
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
