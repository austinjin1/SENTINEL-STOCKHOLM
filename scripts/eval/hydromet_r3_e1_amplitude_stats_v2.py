#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""US development statistics for the lead's ruling E-1 (row ``94e23d91c498``, 2026-12-08): C1-B's diel amplitude
carries θ^−a4 (``r3/a2s.py``, ``DielHead``), so it has no upper bound at low θ. US development data only: no England
value is read.

    SENTINEL_GPUS=7,8,9 python -B scripts/eval/hydromet_r3_e1_amplitude_stats_v2.py [--register]

**C1-B, per fold.** The registered model (``loro/c1_B/<fold>/s0/best.pt``) and the fold's θ from its clean-stop Q̂.
On every (site, day) cell of the fold's fit, early-stopping and scored sites, it computes:
- θ^−a4: the amplitude factor, θ clipped to [1e-3, 1e3] as in the model;
- the base amplitude ``softplus(w·h + b·[drange, cloud])``, before the factor;
- the amplitude = base x factor;
- the equilibrium E = (a1 + a2·Ta + a5·season)/a3, the exact step's target. The second review notes it is unbounded
  as a3 → 0.

It also takes the predicted tw, dmax and d7. Fit sites are re-predicted with ``r3.predict.predict_windowed``; the
early-stopping and scored sites come from the registered files.

**Every arm, US predictions.** The maxima of tw, dmax, d7 and amp in each arm's registered ``pred_scored.npz`` and
``pred_es.npz`` that exist now.

**Observed, US development labels** (the round-3 pool's train-block rows): the maxima and upper quantiles of
temp_c_mean, temp_c_max, temp_c_7dadm and the diel amplitude temp_c_max − temp_c_mean, on paired days.

**For each candidate guard form**, the record states the bound a US-derived rule would set, and whether that bound
would leave every US development prediction unchanged (bitwise-neutral: min(x, bound) == x everywhere).

Written for the E-1 proposal and not pinned: its sha256 is in its row, as for the C1 check. It reports figures; it
changes no prediction. ``--register`` writes one row: value = the largest θ^−a4 over all US development cells.

**Version 2** (reviewer's note 4, lead 2026-12-08). Version 1 (sha256 ``62be5eb5…``) wrote
``gates/e1_amplitude_stats.json`` even without ``--register``, so a dry run would overwrite the registered record and
break its ``record_sha256``. This version writes the record only with ``--register``, and refuses, before any work, if
the record exists. Version 1 is never run again; its one ``--register`` run (PID 1578820) records its own sha256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

FOLDS = ["R1_northeast", "R2_southeast", "R3_midwest_greatlakes", "R4_plains_texas", "R5_southwest_basin", "R6_pacific"]
ARMS = ["c1_B", "free_head_B", "pc", "pcq", "rtd_fixed", "rtd_published", "g1c", "g2c", "g1c_ta"]
QS = (0.5, 0.9, 0.99, 0.999, 0.9999)


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _q(x: np.ndarray) -> dict:
    x = np.asarray(x, "float64")
    x = x[np.isfinite(x)]
    if not x.size:
        return {"n": 0}
    return {"n": int(x.size), "max": float(x.max()), **{f"q{q}": float(np.quantile(x, q)) for q in QS}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    from sentinel.core import gpu as GPU
    from sentinel.core import paths
    from sentinel.core.registry import log_result
    from sentinel.hydromet_sota.r3 import pins as PINS

    entry_sha, _, entry_row = PINS.verify_entry(None)
    out = paths.RUNS_ROOT / "hydromet" / "round3" / "gates" / "e1_amplitude_stats.json"
    if a.register and out.exists():
        raise SystemExit(f"{out} exists: the record is written once (version 2 never overwrites)")
    import torch

    from sentinel.hydromet_sota import physics as PHQ
    from sentinel.hydromet_sota.r3 import a2s as M
    from sentinel.hydromet_sota.r3 import pool as P
    from sentinel.hydromet_sota.r3 import predict as PR
    from sentinel.hydromet_sota.r3 import schema_gbm as SG
    from sentinel.hydromet_sota.r3 import train as TRN
    from sentinel.hydromet_sota.r3.loro import fold_sets

    torch.set_num_threads(4)
    t0 = time.time()
    pool = P.load_r3_pool()
    g = GPU.acquire_gpu("hydromet_r3_e1_amplitude_stats", min_free_mb=10000)
    dev = torch.device("cuda")
    loro = paths.RUNS_ROOT / "hydromet" / "round3" / "loro"
    qroot = paths.RUNS_ROOT / "hydromet" / "round3" / "qhat"
    c1 = {}
    for f in FOLDS:
        qdir = qroot / f / "s0"
        qinfo = json.loads((qdir / "qhat_info.json").read_text())
        if _sha(qdir / "qhat_log.npy") != qinfo["qhat_sha256"]:
            raise SystemExit(f"{f}: qhat_log.npy differs from its recorded sha256")
        theta = SG.theta_from_qhat(np.load(qdir / "qhat_log.npy"))
        fit_idx, es_idx, scored = fold_sets(pool, f)
        sc = TRN.fit_scales(pool, fit_idx)
        model = M.build("c1", n_static=len(sc.z_mean), config="B").to(dev)
        model.load_state_dict(torch.load(loro / "c1_B" / f / "s0" / "best.pt", map_location=dev))
        model.eval()
        rec = {}
        for name, idx in (("fit", fit_idx), ("es", es_idx), ("scored", scored)):
            fac, base, amp, eq = [], [], [], []
            with torch.no_grad():
                for c in range(0, len(idx), 256):
                    s = np.asarray(idx)[c:c + 256]
                    t = lambda arr: torch.tensor(np.ascontiguousarray(arr[s]), dtype=torch.float32, device=dev)  # noqa: E731
                    h = model.enc(TRN.z_tensor(pool, s, sc, dev))
                    p = model.params(h)
                    th = t(theta)
                    inv = torch.pow(th.clamp(1e-3, 1e3), -p["a4"][:, None])
                    b = torch.nn.functional.softplus(model.diel.w(h) + model.diel.b(
                        torch.stack([t(pool.drange), t(pool.cloud)], dim=-1)).squeeze(-1))
                    doy = torch.as_tensor(np.asarray(pool.doy, float), dtype=torch.float32, device=dev)
                    season = torch.cos(2 * np.pi * (doy[None, :] / 365.25 - p["a6"][:, None]))
                    e = (p["a1"][:, None] + p["a2"][:, None] * t(pool.ta) + p["a5"][:, None] * season) / p["a3"][:, None]
                    fac.append(inv.cpu().numpy())
                    base.append(b.cpu().numpy())
                    amp.append((b * inv).cpu().numpy())
                    eq.append(e.cpu().numpy())
            fac, base, amp, eq = (np.concatenate(x, 0) for x in (fac, base, amp, eq))
            if name == "fit":
                pr = PR.predict_windowed(model, pool, idx, sc, dev, theta=theta)
            else:
                pr = np.load(loro / "c1_B" / f / "s0" / f"pred_{name}.npz")
            rec[name] = {"sites": int(len(idx)), "inv_delta": _q(fac), "base_amp": _q(base), "amp_factor_x_base": _q(amp),
                         "equilibrium_E": _q(eq), "pred_tw": _q(pr["tw"]), "pred_dmax": _q(pr["dmax"]),
                         "pred_d7": _q(pr["d7"]), "pred_amp": _q(pr["amp"]),
                         "theta_min": float(np.nanmin(theta[idx])), "a4_max": None}
            with torch.no_grad():
                a4 = []
                for c in range(0, len(idx), 1024):
                    s = np.asarray(idx)[c:c + 1024]
                    a4.append(model.params(model.enc(TRN.z_tensor(pool, s, sc, dev)))["a4"].cpu().numpy())
            rec[name]["a4_max"] = float(np.concatenate(a4).max())
        c1[f] = rec
        print(f"[e1] {f}: inv_delta max fit/es/scored "
              f"{rec['fit']['inv_delta']['max']:.4g}/{rec['es']['inv_delta']['max']:.4g}/{rec['scored']['inv_delta']['max']:.4g}; "
              f"pred d7 max {rec['fit']['pred_d7']['max']:.4g}/{rec['es']['pred_d7']['max']:.4g}/"
              f"{rec['scored']['pred_d7']['max']:.4g}", flush=True)
    arms = {}
    for arm in ARMS:
        vals = {}
        for f in FOLDS:
            for name in ("scored", "es"):
                fp = loro / arm / f / "s0" / f"pred_{name}.npz"
                if fp.exists():
                    z = np.load(fp)
                    for k in ("tw", "dmax", "d7", "amp"):
                        if k in z.files:
                            x = np.asarray(z[k], float)
                            if np.isfinite(x).any():
                                vals[k] = max(vals.get(k, -np.inf), float(np.nanmax(x)))
        arms[arm] = vals
    obs = {}
    allsites = np.arange(len(pool.sites))
    ym, yx, y7 = (np.asarray(pool.y[k], float) for k in ("temp_c_mean", "temp_c_max", "temp_c_7dadm"))
    obs["temp_c_mean"], obs["temp_c_max"], obs["temp_c_7dadm"] = _q(ym[allsites]), _q(yx[allsites]), _q(y7[allsites])
    pair = np.isfinite(ym) & np.isfinite(yx)
    obs["diel_amplitude_max_minus_mean"] = _q((yx - ym)[pair])
    c1_max = lambda key: max(c1[f][n][key]["max"] for f in FOLDS for n in ("fit", "es", "scored"))  # noqa: E731
    pred_max = lambda key: max(c1[f][n][key]["max"] for f in FOLDS for n in ("es", "scored"))  # noqa: E731
    all_pred = lambda k: max([v[k] for v in arms.values() if k in v] + [c1_max(f"pred_{k}")])  # noqa: E731
    forms = {
        "F1_factor_cap_at_us_dev_max": {
            "bound": c1_max("inv_delta"), "on": "theta^-a4 in DielHead",
            "bitwise_neutral_us_dev": True,
            "why": "the cap is the largest factor on any US development cell (fit, early-stopping, scored): min() returns "
                   "the factor itself everywhere",
            "worst_amp_at_cap": c1_max("base_amp") * c1_max("inv_delta")},
        "F2_amplitude_cap_observed_max": {
            "bound": obs["diel_amplitude_max_minus_mean"].get("max"), "on": "amp",
            "pred_amp_max_us_dev": c1_max("pred_amp"),
            "bitwise_neutral_us_dev": c1_max("pred_amp") <= obs["diel_amplitude_max_minus_mean"].get("max", -1)},
        "F3_dmax_bound_observed_max": {
            "bound": obs["temp_c_max"].get("max"), "on": "dmax (so d7 <= bound)",
            "pred_dmax_max_all_arms": all_pred("dmax"),
            "bitwise_neutral_us_dev": all_pred("dmax") <= obs["temp_c_max"].get("max", -1)},
        "F4_tw_bound_observed_max": {
            "bound": obs["temp_c_mean"].get("max"), "on": "tw (and the exact step's target E)",
            "pred_tw_max_all_arms": all_pred("tw"),
            "bitwise_neutral_us_dev": all_pred("tw") <= obs["temp_c_mean"].get("max", -1),
            "equilibrium_E_max_us_dev": c1_max("equilibrium_E")},
    }
    res = {"c1_B": c1, "arms_pred_max": arms, "observed_us_dev": obs, "candidate_forms": forms, "gpu": g,
           "minutes": round((time.time() - t0) / 60, 1), "code_pin_entry_sha256": entry_sha,
           "code_pin_entry_row": entry_row, "script_sha256": _sha(Path(__file__).resolve()),
           "england_values_read": False}
    print(json.dumps({"observed_us_dev": obs, "candidate_forms": forms, "arms_pred_max": arms}, indent=1))
    if not a.register:
        print("dry run: nothing written")
        return 0
    out.write_text(json.dumps(res, indent=1))
    if a.register:
        row = log_result(workstream="M6-hydromet", experiment="hydromet_round3/e1_amplitude_stats",
                         model="c1_B diel amplitude factor theta^-a4 (US development cells)", metric="inv_delta_max_us_dev",
                         value=float(c1_max("inv_delta")), split="US LORO-dev fit, early-stopping and scored cells; six folds",
                         artifacts=[str(out)], notes="lead ruling E-1 (94e23d91c498): US-only figures for the guard proposal",
                         extra={"pre_review": True, "candidate_forms": forms, "record_sha256": _sha(out),
                                "script_sha256": res["script_sha256"], "code_pin_entry_sha256": entry_sha,
                                "england_values_read": False})
        print("registered", row["id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
