#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Step 1 of the stamped discharge-as-input entry (`docs/preregistration/hydromet_sota_discharge_input_entry.md`,
sha256 c220463c…52ce; lead rulings 7d876fec…9202, registry row e5204edddc21).

    python -B scripts/train/sota_hydromet_discharge_input.py qstack --seed 0   # rebuild Qhat, clean early stopping
    python -B scripts/train/sota_hydromet_discharge_input.py members           # calibrate and predict on inner rows

* ``qstack`` rebuilds Q̂ with ``QStack.fit_oof(..., stop_on="fit_holdout")``: the early-stopping set is drawn from
  held-out FIT basin groups, so no inner-cell observation of any kind enters the discharge model. Written to a new
  run directory (``dq_qstack_s<k>``) **beside** the 2026-11-10 artefacts, never over them.
* ``members`` calibrates the flow-scaled pair (`air2stream_q_regional_ws`,
  `dosat_ratio[air2stream_q_regional]_ws`) with that Q̂, and their unscaled counterparts on the **same data and the
  same rows**, then writes inner-row predictions for every member.

Inner split only: 256 reference inner sites × train block. No validation, test, track-N or England row is touched,
no claim is made, G-DO stays closed. The bar (3-seed claim-form J_sonde ≤ 0.10958) is **not** computed here: the
lead's scorer produces it from these predictions. The own-metric comparison this script does compute is declared in
``own_metric_definition.json`` before it runs and is NOT the bar.
"""

from __future__ import annotations

import argparse
import copy
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

PRIMARY = ("temp_c_mean", "temp_c_7dadm", "do_mgl_mean", "do_mgl_min")
ENTRY = "docs/preregistration/hydromet_sota_discharge_input_entry.md"
RULINGS = "docs/preregistration/hydromet_sota_discharge_input_lead_rulings.md"
RUN = "discharge_input_v1"
C2A_DATA = {"lever1a": False, "q_only_sites": False, "weak": False, "aux_q": True}


def _prov() -> dict:
    from sentinel.core import paths
    from sentinel.core.registry import file_sha256
    from sentinel.hydromet_sota import runner as SR

    sr = SR.ROOT / RUN / "stop_rule.json"
    if not sr.is_file():
        raise SystemExit("stop_rule.json is missing: it is written before the first fit of this entry")
    return {"entry_sha256": file_sha256(paths.REPO_ROOT / ENTRY),
            "lead_rulings_sha256": file_sha256(paths.REPO_ROOT / RULINGS),
            "stop_rule_sha256": file_sha256(sr), "stop_rule_mtime":
                time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(sr.stat().st_mtime))}


def _data(log=print):
    from sentinel.hydromet_sota.data import load_lever_train

    data, fit_idx, inner_idx, weak_idx, aux_y, info = load_lever_train(**C2A_DATA, log=log)
    ti = np.flatnonzero(data.block_mask("train"))
    log(f"[dq] inner cell {len(inner_idx)} sites x {len(ti)} train-block days; fit sites {len(fit_idx)}")
    return data, fit_idx, np.asarray(inner_idx, int), weak_idx, aux_y, ti, info


def cmd_qstack(a) -> int:
    import dataclasses

    from sentinel.core import paths
    from sentinel.hydromet_sota import gbm as G
    from sentinel.hydromet_sota import runner as SR
    from sentinel.models.hydromet import runner as HR
    from sentinel.models.hydromet.baselines import LGBMConfig
    from sentinel.models.hydromet.features import FeatureSet

    HR.env_threads(6)
    prov = _prov()
    rdir = SR.run_dir(f"{RUN}/dq_qstack_s{a.seed}")
    if (rdir / "qhat.npy").exists():
        print(f"[dq] qstack seed {a.seed} already rebuilt")
        return 0
    base = HR.load_config(paths.REPO_ROOT / "configs" / "hydromet" / "baselines_ws_gbmbag.yaml")
    lcfg = LGBMConfig(**{**base["lgbm"], "n_jobs": 6})
    log = HR.make_logger(rdir / "log.txt")
    log(f"[dq] qstack rebuild seed {a.seed}, stop_on=fit_holdout; provenance {json.dumps(prov)}")
    t0 = time.time()
    data, fit_idx, inner_idx, _w, aux_y, _ti, info = _data(log=log)
    SR.assert_training_sites_clean(data.sites, where="discharge-input qstack")
    fs = FeatureSet.build(data, lag=0)
    cols = fs.columns()
    with SR.training_run(f"dq_qstack_s{a.seed}", {"model": "dq_qstack", "lever_id": "C2a", "lever": 2,
                                                  "seed": a.seed, "data": C2A_DATA, "stop_on": "fit_holdout",
                                                  **prov}, rdir) as run:
        qs = G.QStack(cols, dataclasses.replace(lcfg, max_rows_per_site=1000), seed=a.seed)
        qhat = qs.fit_oof(data, fs, aux_y[:, :, 0], fit_idx, inner_idx, log=log, stop_on="fit_holdout")
        np.save(rdir / "qhat.npy", qhat)
        with open(rdir / "qstack.pkl", "wb") as fh:
            pickle.dump({"model": qs.full, "columns": cols, "info": qs.info, "sites": data.sites}, fh)
        SR.write_json(rdir / "qstack_info.json", {**qs.info, **prov,
                                                  "inner_cell_finite_frac": float(np.isfinite(qhat[inner_idx]).mean())})
        run.metric("stop_rmse_logq", qs.info["stop_rmse_logq"])          # stopping set = held-out FIT sites
    log(f"[dq] qstack seed {a.seed} done in {(time.time() - t0) / 60:.1f} min: {qs.info}")
    return 0


def cmd_members(a) -> int:
    from sentinel.core import paths
    from sentinel.hydromet_sota import physics as PH
    from sentinel.hydromet_sota import runner as SR
    from sentinel.models.hydromet import runner as HR
    from sentinel.models.hydromet.baselines import BaselineBase
    from sentinel.models.hydromet.data import FORCING_VARS
    from sentinel.models.hydromet.evaluate import save_predictions
    from sentinel.models.hydromet.features import FeatureSet

    HR.env_threads(6)
    prov = _prov()
    con = a.construction
    inner_free = con == "a"
    tag, pre = ("innerfree", "dqA_") if inner_free else ("prereg_s5", "dq_")
    rdir = SR.run_dir(f"{RUN}/dq_members_{con}")
    log = HR.make_logger(rdir / "log.txt")
    t0 = time.time()
    seeds = [int(s) for s in a.seeds.split(",")]
    qdirs = {k: SR.ROOT / RUN / f"dq_qstack_s{k}" for k in seeds}
    for k, d in qdirs.items():
        if not (d / "qhat.npy").exists():
            raise SystemExit(f"clean Qhat for seed {k} is missing ({d}); run the qstack stage first")
    base = HR.load_config(paths.REPO_ROOT / "configs" / "hydromet" / "baselines_ws_physics.yaml")
    dev = "cpu"
    if a.gpu:                       # rule 7 is enforced by the helper: permitted list + >= min-free-mb + flock
        g = SR.acquire_gpu("hydromet_dq_members")
        dev = "cuda"
        log(f"[dq] GPU {g} acquired through sentinel.core.gpu (min free {SR.MIN_FREE_MB} MiB); device={dev}")
    a2s_kw = dict(base["air2stream"], device=dev)
    data, fit_idx, inner_idx, weak_idx, _aux, ti, info = _data(log=log)
    fit_inner = np.array([], int) if inner_free else inner_idx      # what the members may calibrate on
    log(f"[dq] construction {con} ({tag}): members calibrate on fit sites"
        + ("" if inner_free else " + inner sites (protocol §5 donor rule)")
        + f"; prediction cell is always the {len(inner_idx)} inner sites")
    SR.assert_training_sites_clean(data.sites, where="discharge-input members")
    dphys = copy.copy(data)
    dphys.forc = data.forc[:, :, len(FORCING_VARS):]
    fs = FeatureSet.build(dphys, lag=0)
    ref = BaselineBase.load(paths.RUNS_ROOT / "hydromet" / "basews_v1" / "models" / "air2stream_regional_ws.pkl")
    models: dict = {}
    with SR.training_run("dq_members", {"model": "dq_members", "lever_id": "C2a", "lever": 2, "data": C2A_DATA,
                                        "seeds": seeds, "physics": {"air2stream": a2s_kw}, **prov}, rdir) as run:
        if inner_free:                       # (a): recalibrate the regional member on fit sites only
            base_a2s = copy.deepcopy(ref)
            base_a2s.name = f"{pre}air2stream_regional_ws_{tag}"
            base_a2s.fit(dphys, fs, fit_idx, fit_inner, log=log)
        else:                                # (b): the pre-registered donor set of basews_v1, unchanged
            base_a2s = PH.extend_air2stream(ref, dphys, fs, np.array([], int),
                                            name=f"{pre}air2stream_regional_ws", log=log)
        models[base_a2s.name] = base_a2s
        base_do = PH.WeightedDOSatRatio(base_a2s, "air2stream_regional")
        base_do.name = f"{pre}dosat_ratio[air2stream_regional]_ws" + (f"_{tag}" if inner_free else "")
        base_do.fit(dphys, fs, fit_idx, fit_inner, weak_idx=weak_idx, weak_share=0.0, log=log)
        models[base_do.name] = base_do
        run.metric("air2stream_donors", float(len(base_a2s.donor_sites)))
        for k in seeds:
            qhat = np.load(qdirs[k] / "qhat.npy")
            aq = PH.Air2StreamQ(qhat, **a2s_kw)
            aq.name = f"{pre}air2stream_q_regional_ws" + (f"_{tag}" if inner_free else "") + f"_s{k}"
            aq.fit(dphys, fs, fit_idx, fit_inner, log=log)
            models[aq.name] = aq
            dq = PH.WeightedDOSatRatio(aq, "air2stream_q_regional")
            dq.name = f"{pre}dosat_ratio[air2stream_q_regional]_ws" + (f"_{tag}" if inner_free else "") + f"_s{k}"
            dq.fit(dphys, fs, fit_idx, fit_inner, weak_idx=weak_idx, weak_share=0.0, log=log)
            models[dq.name] = dq
            log(f"[dq] seed {k}: flow-scaled members calibrated ({(time.time() - t0) / 60:.1f} min elapsed)")
        SR.write_json(rdir / f"fit_info_s{'_'.join(str(s) for s in seeds)}.json",
                      {k: m.info for k, m in models.items()})
    meta = {"smoke": False, "split_sha256": data.split.sha256(), "track_r_fold": None, "freeze_sha256": None,
            "cell": "inner split (256 reference inner sites x train block)", "qhat_provenance": "qhat_clean_stop",
            "construction": con,
            "donors": "fit sites only (inner-free)" if inner_free else "protocol §5: fit + inner sites",
            "faces_the_bar": not inner_free,
            "bar_note": ("DIAGNOSTIC ONLY: an inner-free member cannot face 0.10958, which was produced by "
                         "references that are themselves early-stopped, selected and refit on inner rows"
                         if inner_free else "bar-facing: like-for-like with the references, which also use inner rows"),
            "development_cell": ("the inner split is a DEVELOPMENT cell in which every compared model - ours and "
                                 "every reference - is fitted and selected; no number from it estimates "
                                 "generalisation for any of them"),
            **prov}
    pdir = rdir / "predictions"
    for nm, m in models.items():
        p = m.predict(dphys, fs, inner_idx, ti)
        save_predictions(pdir / f"{nm}__inner.npz", model=nm, preds=p,
                         sites=[data.sites[i] for i in inner_idx], dates=data.dates[ti], block="train", meta=meta)
    for nm, m in models.items():
        if hasattr(m, "_theta"):
            m._theta = None
        m.save(rdir / "models" / f"{nm}.pkl")
    (pdir / ".done").touch()
    log(f"[dq] members done in {(time.time() - t0) / 60:.1f} min: {sorted(models)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("qstack")
    p.add_argument("--seed", type=int, required=True)
    p = sub.add_parser("members")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--gpu", action="store_true", help="calibrate on one GPU taken through sentinel.core.gpu")
    p.add_argument("--construction", default="b", choices=["b", "a"],
                   help="b = pre-registered §5 donors (fit + inner), bar-facing; a = inner-free, DIAGNOSTIC ONLY")
    a = ap.parse_args()
    return cmd_qstack(a) if a.cmd == "qstack" else cmd_members(a)


if __name__ == "__main__":
    sys.exit(main())
