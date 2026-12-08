"""Site-bootstrap diagnostic of the stamped step-1 statistic (reading rule declared in
docs/preregistration/sonde_arch_v2_step1_bootstrap_reading_rule_20261114.md BEFORE this runs). Calls the stamped
step1_statistic on resampled site index arrays; recomputes the point estimates first and stops on a mismatch with
STEP1_RESULT.json if that file exists. Writes one JSON into the scratch directory; no registry row, no GPU."""
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path("/home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM")
SP = Path("/tmp/claude-1016/-home-bcheng-STOCKHOLM/dbc009e4-477d-4528-910a-e89e964c5c0f/scratchpad/m1_f03_followup")
sys.path.insert(0, str(REPO))
B, SEED, T = 2000, 20261114, 0.01

spec = importlib.util.spec_from_file_location("sonde_v2_step1", REPO / "scripts/train/sonde_v2_step1.py")
s1 = importlib.util.module_from_spec(spec)
sys.modules["sonde_v2_step1"] = s1
spec.loader.exec_module(s1)
from sentinel.models.sonde.data import to_model_space  # noqa: E402
from sentinel.models.sonde_v2.prep import prepare_v2  # noqa: E402


def log(m):
    print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)


a, b = np.load(s1.RUN / "pred_hf.npz"), np.load(s1.RUN / "pred_gbm.npz")
assert str(a["pp_sha256"]) == str(b["pp_sha256"]) and np.array_equal(a["si"], b["si"]) and np.array_equal(a["ti"], b["ti"])
hashes = {f: hashlib.sha256((s1.RUN / f).read_bytes()).hexdigest() for f in ("pred_hf.npz", "pred_gbm.npz")}
data = prepare_v2(blocks=("train",), roles=("train",), use_weather=False, use_catchment=False, log=log)
si, ti = a["si"].astype(np.int64), a["ti"].astype(np.int64)
assert np.array_equal(np.asarray(data.sites)[si].astype(str), a["sites"])
min_rows = int(s1.S1["min_rows_per_site"])
sites = np.unique(si)
rows_of = {s: np.flatnonzero(si == s) for s in sites}
out = {"written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "B": B, "seed": SEED, "threshold": T, "n_sites": int(sites.size),
       "n_rows": int(si.size), "inputs": hashes, "pp_sha256": str(a["pp_sha256"]), "variables": {}}
stamped = json.loads((s1.RUN / "STEP1_RESULT.json").read_text()) if (s1.RUN / "STEP1_RESULT.json").exists() else None
for j, v in enumerate(s1.VARS_DECISION):
    z = to_model_space(v, data.cube.y[:, :, data.cube.var_index(v)])
    iok = data.issue_ok(v, si, ti)
    y = {k: z[si, ti + h] for k, h in enumerate(s1.H_DECISION)}
    ok = {k: iok & np.isfinite(y[k]) for k in y}
    qh, qg = a["q"][:, :, j], b["q"][:, :, j]
    point = s1.step1_statistic(si, y, ok, qh, qg, min_rows)
    if stamped is not None:
        assert abs(point["mean"] - stamped[v]) < 1e-12, (v, point["mean"], stamped[v])
        for k, h in enumerate(s1.H_DECISION):
            assert abs(point[k]["median_site_skill"] - stamped[f"{v}_h{h}"]["median_site_skill"]) < 1e-12
    log(f"{v}: stamped point estimate mean {point['mean']:.5f}; per h " + str({h: round(point[k]['median_site_skill'], 5) for k, h in enumerate(s1.H_DECISION)}) + (" (reproduces STEP1_RESULT.json)" if stamped else " (STEP1_RESULT.json absent: eval not yet run)"))
    rng = np.random.default_rng(SEED)
    means, meds = np.empty(B), np.empty((B, len(s1.H_DECISION)))
    for i in range(B):
        draw = rng.choice(sites, size=sites.size, replace=True)
        idx = np.concatenate([rows_of[s] for s in draw])
        lab = np.concatenate([np.full(rows_of[s].size, d) for d, s in enumerate(draw)])     # each draw its own site
        st = s1.step1_statistic(lab, {k: y[k][idx] for k in y}, {k: ok[k][idx] for k in ok}, qh[idx], qg[idx], min_rows)
        means[i] = st["mean"]
        meds[i] = [st[k]["median_site_skill"] for k in range(len(s1.H_DECISION))]
        if i % 500 == 499:
            log(f"  {v}: {i + 1}/{B} resamples")
    L, U = np.percentile(means, [2.5, 97.5])
    w = (U - L) / 2
    if L <= T <= U:
        reading = "T inside the noise"
    elif min(abs(L - T), abs(U - T)) >= w:
        reading = "comfortably outside"
    else:
        reading = "indeterminate"
    per_h = {}
    for k, h in enumerate(s1.H_DECISION):
        l_, u_ = np.percentile(meds[:, k], [2.5, 97.5])
        per_h[f"h{h}"] = {"point": point[k]["median_site_skill"], "ci95": [float(l_), float(u_)], "n_sites": point[k]["n_sites"],
                          "n_rows": point[k]["n_rows"], "n_rows_without_forecast": point[k]["n_rows_without_forecast"]}
    signs = [np.sign(per_h[f"h{h}"]["ci95"][0]) == np.sign(per_h[f"h{h}"]["ci95"][1]) != 0 for h in s1.H_DECISION]
    same = len({np.sign(per_h[f"h{h}"]["point"]) for h in s1.H_DECISION}) == 1
    out["variables"][v] = {"point_mean": point["mean"], "ci95_mean": [float(L), float(U)], "half_width": float(w),
                           "reading": reading, "bootstrap_mean": float(means.mean()), "bias": float(means.mean() - point["mean"]),
                           "share_ge_threshold": float((means >= T).mean()), "share_ge_zero": float((means >= 0).mean()),
                           "per_horizon": per_h, "sign_consistent_across_horizons": bool(all(signs) and same),
                           "stamped_decision_component": bool(point["mean"] >= T)}
    log(f"{v}: mean {point['mean']:.5f} CI95 [{L:.5f}, {U:.5f}] w {w:.5f} -> {reading}; share>=T {(means >= T).mean():.3f}; "
        f"per h " + str({h: [round(x, 5) for x in per_h[f'h{h}']['ci95']] for h in s1.H_DECISION}))
dest = SP / "bootstrap_step1_statistic.json"
dest.write_text(json.dumps(out, indent=1))
log(f"written {dest} sha256 {hashlib.sha256(dest.read_bytes()).hexdigest()}; no registry row, no GPU")
