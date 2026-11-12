# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
# Read-only diagnostic: score the completed LPCMCI confirm2 sites from their .npz files.
# Writes nothing. Reproduces exactly the site selection, generator seeds and scoring of
# scripts/eval/sim_causal_step1.py --site-set confirm2 (gen_seed = seed + 2000).
import json

import numpy as np

from sentinel.analysis.causal import controls as C
from sentinel.analysis.causal import synthetic as SY
from sentinel.core import paths
from sentinel.models.sim import data as D
from sentinel.models.sim import runner

OUT = paths.RUNS_ROOT / "sim" / "causal_synthetic" / "lpcmci_a0.01_q0.01" / "confirm2"
SEED, N = 0, 20

d = runner.load_data("validation")
tm = D.block_mask(d.dates, "train")
dev = np.random.default_rng(0).choice(d.idx("train"), 20, replace=False)
pool = np.setdiff1d(d.idx("train"), dev)
conf = np.random.default_rng(1).choice(pool, 20, replace=False)
sites = np.random.default_rng(2).choice(np.setdiff1d(pool, conf), N, replace=False)
gen_seed = SEED + 2000

rows, tot = [], {"tp": 0, "fn": 0, "fp": 0, "tn": 0}
for k, i in enumerate(sites):
    f = OUT / f"graphs_lpcmci_fdr_site{k:02d}.npz"
    if not f.exists():
        rows.append({"site": k, "status": "NOT COMPLETED"})
        continue
    fo = d.forcing[i]
    eff = SY.true_links(0.5 * (fo[tm, 0] + fo[tm, 1]), fo[tm, 2], fo[tm, 3], d.dates[tm], float(d.lat[i]),
                        seed=gen_seed + k)
    truth = SY.truth_set(eff)
    scored = [p for p in eff if p not in (("dmax", "dmin"), ("dmin", "dmax"))]
    z = np.load(f, allow_pickle=False)
    g, v, names = z["graphs"], z["vals"].astype("float32"), [str(n) for n in z["names"]]
    s = C.recovery_scores(g, v, names, truth, scored)
    for key in tot:
        tot[key] += s[key]
    rows.append({"site": k, "n_truth": len(truth), **{key: s[key] for key in ("tp", "fn", "fp", "tn")},
                 "recall": round(s["recall"], 3), "fpr": round(s["fpr"], 3)})
    print(f"site{k:02d} recall {s['recall']:.3f} fpr {s['fpr']:.3f} (tp {s['tp']} fn {s['fn']} "
          f"fp {s['fp']} tn {s['tn']})", flush=True)

n_done = sum(1 for r in rows if "recall" in r)
res = {**tot, "n_sites_scored": n_done, "n_sites_total": N,
       "recall": tot["tp"] / max(tot["tp"] + tot["fn"], 1),
       "fpr": tot["fp"] / max(tot["fp"] + tot["tn"], 1),
       "precision": tot["tp"] / max(tot["tp"] + tot["fp"], 1)}
res["gate_pass_on_scored_sites"] = bool(res["recall"] >= 0.8 and res["fpr"] <= 0.05)
# Best case for the 2 missing sites: assume they recover EVERY true link and raise no false positive.
per_site_truth = np.mean([r["n_truth"] for r in rows if "recall" in r]) if n_done else 0
per_site_neg = np.mean([r["fp"] + r["tn"] for r in rows if "recall" in r]) if n_done else 0
miss = N - n_done
best_recall = (tot["tp"] + miss * per_site_truth) / max(tot["tp"] + tot["fn"] + miss * per_site_truth, 1)
res["max_possible_recall_if_missing_sites_perfect"] = float(best_recall)
print(json.dumps(res, indent=1))
