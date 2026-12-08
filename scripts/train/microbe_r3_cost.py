#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Label-free cost measurement for DG-A's re-sizing (R3-A review F2; deviations 03 ruling DG-3). R3-A budget line.

**No label is read.**
- Every target here is random noise (numpy seed 0), written over the target columns of a copy of the design.
- The windows, φ, clusters and bags are the real NEON-development ones, taken from the registered prep.
- No DG-A number exists after this script; its only output is the cost of the steps.

**What is timed** (the process's user + sys CPU time and the wall time, 4 threads, `nice`), for draw 0 and two
outer domains (the one with the most training rows, and the one with the median held-out size):
- the unit's label-free preparation: the reduced design, the bags, and the nearest-neighbour reassignment;
- one inner anchor fit and the outer anchor, on random targets. The inner fit is `ridge_v4clr` + `xgb_v4clr`
  seed 0 on 4/5 of the training rows; the outer anchor is ridge + XGB seeds 0–2 on every training row;
- g_θ: `EPOCHS` epochs of `fit_g`, with VD and with early stopping switched off for the measurement only. This is
  done on 4/5 of the training rows (an s-selection fit) and on all of them (the final fit), with random residual
  targets;
- the s criterion's evaluation and one test-domain residual.

**Projection** (six-thread job-hours, DG-2): the measured costs summed over 57 part-a units and 19 part-b units,
with g_θ's epochs per fit at the lower bound (PATIENCE + 1 = 21) and the upper bound (MAX_EPOCHS = 200). The true
epoch count lies between the two and is known only after DG-A runs.

**Record.** One registry row: experiment `microbe_round3/r3a_cost`, metric `dga_projection_job_hours_upper`. Its
`extra` carries every measurement and the lower bound.

    PYTHONPATH=. nice -n 10 timeout --signal=TERM 6900 python -B scripts/train/microbe_r3_cost.py
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"          # host CPU rule of 2026-12-08

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "train"))

from sentinel.core.runlog import TrainingRun  # noqa: E402

EPOCHS = 4
N_UNITS_A, N_UNITS_B = 57, 19
INNER_K = 5
SEEDS = 3


def cpu_s() -> float:
    s = resource.getrusage(resource.RUSAGE_SELF)
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime


class Clock:
    def __init__(self):
        self.out = {}

    def __call__(self, name):
        clock = self

        class _C:
            def __enter__(self):
                self.c0, self.w0 = cpu_s(), time.time()

            def __exit__(self, *exc):
                clock.out[name] = {"cpu_s": cpu_s() - self.c0, "wall_s": time.time() - self.w0}
                return False

        return _C()


def noise_design(design, targets, seed: int = 0):
    """A copy of ``design`` whose target columns are random noise and whose raw label columns are empty."""
    from sentinel.models.microbe.design import TARGETS, Design

    S = design.samples.copy()
    for raw, _, _ in TARGETS.values():
        if raw in S:
            S[raw] = np.nan
    rng = np.random.default_rng(seed)
    for t in targets:
        S[t] = rng.normal(size=len(S))
    return Design(S, design.tokens, design.sequences, design.holdout_rule, design.includes_holdout)


def batch_breakdown(bags, rows_all, n: int = 20) -> dict:
    """CPU seconds per training batch, split into building the pooled matrix (with the VD mask), the network's
    forward pass and the backward step, with the mean number of distinct windows and clusters per batch. These are
    the same steps as ``residual._pool`` plus one optimiser step; they are measured here only."""
    import torch

    from sentinel.models.microbe_r3 import residual as RS

    rng = np.random.default_rng(0)
    net = RS._Net(8, bags.phi.shape[0], False, 0, "cpu")
    opt = torch.optim.AdamW(net.mod.parameters(), lr=RS.LR, weight_decay=RS.WD)
    t = {"build": 0.0, "forward": 0.0, "backward": 0.0}
    n_cols, n_cl = [], []
    for i in range(n):
        rows = rng.choice(rows_all, size=min(RS.BATCH, len(rows_all)), replace=False)
        c0 = cpu_s()
        sub = bags.pi[rows]
        cols = np.unique(sub.indices)
        P = sub[:, cols].toarray()
        ucl, inv = np.unique(bags.cluster[cols], return_inverse=True)
        P = P * RS.vd_keep(0, i, rows, ucl)[:, inv]
        tot = P.sum(1, keepdims=True)
        P = np.divide(P, tot, out=np.zeros_like(P), where=tot > 0)
        c1 = cpu_s()
        out = torch.as_tensor(P, dtype=torch.float32) @ net.window_out(bags.phi[cols], cols)
        loss = (out ** 2).mean()
        c2 = cpu_s()
        opt.zero_grad()
        loss.backward()
        opt.step()
        c3 = cpu_s()
        t["build"] += c1 - c0
        t["forward"] += c2 - c1
        t["backward"] += c3 - c2
        n_cols.append(len(cols))
        n_cl.append(len(ucl))
    return {**{k: v / n for k, v in t.items()}, "windows_per_batch": float(np.mean(n_cols)),
            "clusters_per_batch": float(np.mean(n_cl))}


def project(m: dict, epochs: int) -> dict:
    """Six-thread job-hours of DG-A from the measured CPU seconds of one unit (``m``) at ``epochs`` per g_θ fit."""
    ep_inner = m["g_epoch_inner"]["cpu_s"]
    ep_final = m["g_epoch_final"]["cpu_s"]
    per_seed = INNER_K * ep_inner * epochs + ep_final * epochs + m["g_eval"]["cpu_s"]
    inner_anchor = INNER_K * m["anchor_inner"]["cpu_s"]
    unit_a = (m["reduce"]["cpu_s"] + m["bags"]["cpu_s"] + m["nn"]["cpu_s"] + inner_anchor
              + m["anchor_outer"]["cpu_s"] + m["predict"]["cpu_s"] + SEEDS * per_seed)
    unit_b = m["bags"]["cpu_s"] + inner_anchor + m["predict"]["cpu_s"] + SEEDS * per_seed
    total = N_UNITS_A * unit_a + N_UNITS_B * unit_b
    return {"epochs": epochs, "per_seed_cpu_s": per_seed, "unit_a_cpu_s": unit_a, "unit_b_cpu_s": unit_b,
            "job_hours": total / 3600 / 6, "g_share": (N_UNITS_A + N_UNITS_B) * SEEDS * per_seed / total}


def main(argv=None) -> int:
    import microbe_r3_code_pin as CP
    import microbe_r3_prep as PR
    import torch

    from sentinel.core.registry import log_result
    from sentinel.models.microbe.design import TARGET_NAMES, load_design
    from sentinel.models.microbe_r3 import budget as BU
    from sentinel.models.microbe_r3 import dga as DG
    from sentinel.models.microbe_r3 import gates as GT
    from sentinel.models.microbe_r3 import residual as RS
    from sentinel.models.microbe_r3.guard import require_round3_stamp

    torch.set_num_threads(4)
    require_round3_stamp("R3-A cost measurement")
    pin = CP.latest_row()
    if pin is None or not CP.current_matches(pin):
        raise SystemExit("no microbe_round3/code_pin_r3a row matches the current files (P3-1)")
    BU.require_headroom()
    targets = list(TARGET_NAMES)
    with TrainingRun("M3-microbe", "microbe_round3:r3a_cost", config={"code_pin_row": pin["id"], "epochs": EPOCHS,
                     "label_free": True}, data=["microbe_wq"], iteration="round3",
                     plan_ref="R3-A review F2; deviations 03 DG-3") as run, \
            BU.Charge("microbe_round3:r3a_cost", threads=4, timeout_s=6900, run=run):
        d0 = load_design()
        dev = PR.dev_ids(d0)
        d = noise_design(d0, targets)                      # from here on, no real label exists in memory
        del d0
        prep = PR.load_prep()
        w = prep["windows"]
        cluster_of = dict(zip(w["w150"], w["cluster"].astype(int)))
        phi_of = dict(zip(w["w150"], prep["phi"]))
        t150 = GT.view150(d)
        t150 = t150[t150["sample_id"].isin(set(map(str, dev)))]
        seq_cluster = t150.drop_duplicates("seq_id").set_index("seq_id")["w150"].map(cluster_of)
        dom = d.samples.loc[dev, "domain_id"].astype(str)
        size = dom.value_counts()
        picks = {"largest_training": str(size.idxmin()),
                 "median_heldout": str(size.sort_values().index[len(size) // 2])}
        meas = {}
        for label, g in picks.items():
            ck = Clock()
            tr, te = dev[(dom != g).to_numpy()], dev[(dom == g).to_numpy()]
            with ck("reduce"):
                rem = DG.removed_clusters(list(cluster_of.values()), 0)
                red = DG.reduce_training(d, tr, seq_cluster, rem)
            with ck("bags"):
                rmset = set(rem.tolist())
                tr_mask = t150["sample_id"].isin(set(map(str, tr))).to_numpy()
                cl = t150["w150"].map(cluster_of).to_numpy()
                tt = t150.loc[~(tr_mask & np.array([c in rmset for c in cl], bool))]
                bags = RS.make_bags(tt, np.concatenate([tr, te]), phi_of, dict(cluster_of))
            from sentinel.models.microbe_r3 import nn_tables as NN

            with ck("nn"):
                nn_design, nn_rep = NN.reassign_tokens(red, tr, te)
            from sklearn.model_selection import GroupKFold

            folds = list(GroupKFold(n_splits=INNER_K).split(tr, groups=dom.loc[tr].to_numpy()))
            itr = tr[folds[0][0]]
            with ck("anchor_inner"):
                fi = DG.anchor_fit(red, itr, targets, (0,), n_jobs=4)
            with ck("anchor_outer"):
                fo = DG.anchor_fit(red, tr, targets, DG.SEEDS, n_jobs=4)
            with ck("predict"):
                DG.anchor_predict(fi, red, tr[folds[0][1]], 0)
                for s in DG.SEEDS:
                    DG.anchor_predict(fo, red, te, s)
                    DG.predict(fo["xgb"][s], nn_design, te)
            m_batch = batch_breakdown(bags, bags.rows(tr))
            rng = np.random.default_rng(1)
            resid = pd.DataFrame(rng.normal(size=(len(tr), len(targets))), index=pd.Index(tr), columns=targets)
            old = (RS.MAX_EPOCHS, RS.PATIENCE)
            RS.MAX_EPOCHS, RS.PATIENCE = EPOCHS, 10 ** 9   # the measurement only: a fixed number of epochs
            try:
                with ck("g_inner"):
                    fg = RS.fit_g(bags, d.samples, itr, resid, seed=0, vd=True)
                with ck("g_final"):
                    RS.fit_g(bags, d.samples, tr, resid, seed=0, vd=True)
            finally:
                RS.MAX_EPOCHS, RS.PATIENCE = old
            with ck("g_eval"):
                RS.residual(fg, bags, tr[folds[0][1]], vd_seed=0)
                RS.residual(fg, bags, te)
            m = dict(ck.out)
            m["batch_breakdown_cpu_s"] = m_batch
            m["g_epoch_inner"] = {k: v / EPOCHS for k, v in m["g_inner"].items()}
            m["g_epoch_final"] = {k: v / EPOCHS for k, v in m["g_final"].items()}
            m.update({"domain": g, "n_train": int(len(tr)), "n_test": int(len(te)), "n_windows": int(len(bags.windows)),
                      "nn": {**ck.out["nn"], **nn_rep}})
            meas[label] = m
            for k, v in m.items():
                if isinstance(v, dict) and "cpu_s" in v:
                    run.metric(f"{label}:{k}:cpu_s", v["cpu_s"])
                    run.metric(f"{label}:{k}:wall_s", v["wall_s"])
            DG.clear_feature_caches()
        big = meas["largest_training"]
        proj = {"lower": project(big, RS.PATIENCE + 1), "upper": project(big, RS.MAX_EPOCHS),
                "median_domain_lower": project(meas["median_heldout"], RS.PATIENCE + 1),
                "median_domain_upper": project(meas["median_heldout"], RS.MAX_EPOCHS)}
        row = log_result(workstream="M3-microbe", experiment="microbe_round3/r3a_cost", model="r3a_seqshare_x",
                         metric="dga_projection_job_hours_upper", value=proj["upper"]["job_hours"],
                         split="neon_dev/label_free", data_manifests=["microbe_wq"],
                         extra={"measurements": meas, "projection": proj, "code_pin_row": pin["id"],
                                "epochs_timed": EPOCHS, "label_free": True, "cap_job_hours": BU.CAP},
                         notes="DG-A cost, measured on random targets (R3-A review F2); no DG-A number exists")
        run.note(f"row {row['id']}")
    print(json.dumps({"projection": proj, "row": row["id"]}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
