#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""B-2 closure, default-path byte-identity check (round-3 lead rulings 2026-12-07, section B, M6, "B-2: NOW").

    python -B scripts/eval/hydromet_r3_b2_identity.py [--register]

Compares ``QStack.fit_oof`` of ``sentinel/hydromet_sota/gbm.py`` at its two states on one fixed synthetic fixture:

* OLD = sha256 ``e97af854…`` (git ``9b4293e``), read with ``git show`` and loaded as a private module;
* NEW = sha256 ``be352230…`` (the file on disk), called both with ``stop_on="inner"`` and with no ``stop_on``
  argument (the default).

The fixture is ``tests/test_hydromet.py::synth`` (seeded synthetic forcings and labels; **no observation of any kind
is read**) plus a seeded synthetic log-discharge array. Cases: 2 fixture seeds × 2 QStack seeds × n_jobs {1, 6} ×
max_rows_per_site {1000, 50}. Per case the check requires, OLD against NEW-inner and NEW-default:

1. ``qhat`` byte-identical (``tobytes()``; NaN positions included);
2. the full model's booster text identical (``model_to_string()``);
3. the shared ``info`` fields identical: ``best_iteration``, ``n_rows``, ``n_sites``, ``inner_rmse_logq``,
   ``n_inner_rows``, ``fold_sizes``.

A run of NEW with ``stop_on="fit_holdout"`` is made once per fixture to show the switch is live (it must differ and
must report ``n_inner_rows_in_fit_or_stop == 0``); it is not part of the identity verdict. Writes
``$SENTINEL_RUNS/hydromet/round3/b2_identity/result.json`` (with the extracted OLD file beside it) and, with
``--register``, one registry row. The guard test's ``B2_HASHES`` is NOT edited here (the lead re-pins it).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import subprocess
import sys
import time

import numpy as np

OLD_COMMIT = "9b4293e"
GBM_REL = "sentinel/hydromet_sota/gbm.py"
OLD_SHA = "e97af8545638ff398b6c12325bf4478aa8e9d1be7361c0c5e9f3fa5b23a99126"
NEW_SHA = "be352230cebfc2546a47a7fbaa9aae3999020ac7ba29d64cfa3ec23dc2258b9d"
INFO_KEYS = ("best_iteration", "n_rows", "n_sites", "inner_rmse_logq", "n_inner_rows", "fold_sizes")


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _load_old(repo, rdir):
    blob = subprocess.run(["git", "-C", str(repo), "show", f"{OLD_COMMIT}:{GBM_REL}"], check=True,
                          capture_output=True).stdout
    if _sha_bytes(blob) != OLD_SHA:
        raise SystemExit(f"git {OLD_COMMIT}:{GBM_REL} has sha256 {_sha_bytes(blob)}, not the B-2 pin {OLD_SHA}")
    p = rdir / "gbm_e97af854_from_git_9b4293e.py"
    p.write_bytes(blob)
    spec = importlib.util.spec_from_file_location("sentinel.hydromet_sota._gbm_b2_old", p)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "sentinel.hydromet_sota"          # its relative imports resolve to the installed package
    spec.loader.exec_module(mod)
    return mod, p


def _fixture(seed: int):
    """Fixed synthetic fixture: 16 train-role locations; 6 fit groups of 2, one inner group of 2, two other sites
    (no discharge). Synthetic log-Q depends on the synthetic precipitation so the trees have something to fit."""
    import pandas as pd

    from test_hydromet import synth
    from sentinel.models.hydromet import data as D
    from sentinel.models.hydromet.features import FeatureSet

    S = 16
    groups = [f"g{i // 2}" for i in range(12)] + ["in0", "in0", "x0", "x1"]
    d = synth(S=S, roles=["train"] * S, groups=groups, end="2021-09-30", seed=seed, blocks=("train",))
    rs = np.random.default_rng(1000 + seed)
    pr = d.forc[:, :, D.FORCING_VARS.index("precip_mm")].astype("float64")
    wet = pd.DataFrame(pr.T).rolling(10, min_periods=1).mean().to_numpy().T
    q = (np.log1p(3.0 * wet) + rs.normal(0.0, 0.3, pr.shape) + rs.uniform(-1, 1, (S, 1))).astype("float32")
    q[:, :400] = np.nan
    q[rs.random(q.shape) < 0.15] = np.nan
    q[14:] = np.nan
    fit_idx, inner_idx = np.arange(12), np.array([12, 13])
    return d, FeatureSet.build(d, lag=0), q, fit_idx, inner_idx


def _run(qs_cls, cols, cfg, seed, d, fs, q, fit_idx, inner_idx, **kw):
    qs = qs_cls(cols, cfg, seed=seed)
    qhat = qs.fit_oof(d, fs, q, fit_idx, inner_idx, log=lambda *_a, **_k: None, **kw)
    return qhat, qs.full.booster_.model_to_string(), qs.info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--register", action="store_true", help="append one registry row with the verdict")
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.core.registry import file_sha256, log_result
    from sentinel.core.runlog import TrainingRun

    sys.path.insert(0, str(paths.REPO_ROOT / "tests"))
    from sentinel.hydromet_sota import gbm as NEW
    from sentinel.models.hydromet.baselines import LGBMConfig

    new_sha = file_sha256(paths.REPO_ROOT / GBM_REL)
    if new_sha != NEW_SHA:
        raise SystemExit(f"{GBM_REL} on disk has sha256 {new_sha}, not {NEW_SHA}: stop and tell the lead")
    rdir = paths.RUNS_ROOT / "hydromet" / "round3" / "b2_identity"
    rdir.mkdir(parents=True, exist_ok=True)
    fixture_sha = file_sha256(paths.REPO_ROOT / "tests" / "test_hydromet.py")
    cfg_pub = {"old": f"git {OLD_COMMIT} {GBM_REL} sha256 {OLD_SHA}", "new": f"{GBM_REL} sha256 {NEW_SHA}",
               "fixture": f"tests/test_hydromet.py::synth sha256 {fixture_sha} + seeded synthetic log-Q",
               "cases": "fixture seeds 0,1 x QStack seeds 0,1 x n_jobs 1,6 x max_rows_per_site 1000,50"}
    t0 = time.time()
    cases, live = [], []
    with TrainingRun("M6-hydromet", "hydromet_round3/b2_identity", config=cfg_pub, data=["synthetic fixture only"],
                     plan_ref="docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md §B M6 B-2",
                     iteration="round3", artifacts_dir=str(rdir)) as run:
        OLD, old_path = _load_old(paths.REPO_ROOT, rdir)
        for fseed in (0, 1):
            d, fs, q, fit_idx, inner_idx = _fixture(fseed)
            cols = fs.columns()
            for qseed in (0, 1):
                for nj in (1, 6):
                    for mr in (1000, 50):
                        cfg = dataclasses.replace(LGBMConfig(n_estimators=200, early_stopping_rounds=10,
                                                             min_child_samples=20), n_jobs=nj)
                        args = (cols, cfg, qseed, d, fs, q, fit_idx, inner_idx)
                        old = _run(lambda c, g, seed: OLD.QStack(c, g, seed=seed, max_rows_per_site=mr), *args)
                        new_in = _run(lambda c, g, seed: NEW.QStack(c, g, seed=seed, max_rows_per_site=mr), *args,
                                      stop_on="inner")
                        new_df = _run(lambda c, g, seed: NEW.QStack(c, g, seed=seed, max_rows_per_site=mr), *args)
                        rec = {"fixture_seed": fseed, "qstack_seed": qseed, "n_jobs": nj, "max_rows_per_site": mr,
                               "old_qhat_sha256": _sha_bytes(old[0].tobytes()),
                               "old_info": {k: old[2].get(k) for k in INFO_KEYS}}
                        for tag, new in (("new_inner", new_in), ("new_default", new_df)):
                            rec[f"{tag}_qhat_bytes_identical"] = old[0].tobytes() == new[0].tobytes()
                            rec[f"{tag}_booster_identical"] = old[1] == new[1]
                            rec[f"{tag}_info_identical"] = all(old[2].get(k) == new[2].get(k) for k in INFO_KEYS)
                            rec[f"{tag}_stop_on"] = new[2].get("stop_on")
                        rec["identical"] = all(rec[f"{t}_{c}"] for t in ("new_inner", "new_default")
                                               for c in ("qhat_bytes_identical", "booster_identical",
                                                         "info_identical"))
                        cases.append(rec)
                        print(f"fixture {fseed} qseed {qseed} n_jobs {nj} max_rows {mr}: identical={rec['identical']} "
                              f"best_it={old[2]['best_iteration']}", flush=True)
            hold = _run(lambda c, g, seed: NEW.QStack(c, g, seed=seed), cols,
                        dataclasses.replace(LGBMConfig(n_estimators=200, early_stopping_rounds=10,
                                                       min_child_samples=20), n_jobs=6),
                        0, d, fs, q, fit_idx, inner_idx, stop_on="fit_holdout")
            ref = [c for c in cases if c["fixture_seed"] == fseed and c["qstack_seed"] == 0 and c["n_jobs"] == 6
                   and c["max_rows_per_site"] == 1000][0]["old_qhat_sha256"]
            live.append({"fixture_seed": fseed, "differs_from_inner_path": _sha_bytes(hold[0].tobytes()) != ref,
                         "n_inner_rows_in_fit_or_stop": hold[2].get("n_inner_rows_in_fit_or_stop"),
                         "qhat_provenance": hold[2].get("qhat_provenance")})
        n_ok = sum(c["identical"] for c in cases)
        verdict = n_ok == len(cases)
        run.metric("cases", len(cases))
        run.metric("cases_identical", n_ok)
        run.note(f"default path byte-identical in {n_ok} of {len(cases)} cases")
        out = {"verdict_default_path_byte_identical": verdict, "cases_identical": n_ok, "cases": len(cases),
               "old_file": str(old_path), "old_sha256": OLD_SHA, "new_sha256": NEW_SHA,
               "fixture": cfg_pub["fixture"], "per_case": cases, "fit_holdout_switch_is_live": live,
               "minutes": round((time.time() - t0) / 60, 2),
               "note": "synthetic fixture only; no observation read; the guard test is not edited (the lead re-pins "
                       "B2_HASHES)"}
        (rdir / "result.json").write_text(json.dumps(out, indent=1, default=str))
        print(json.dumps({k: v for k, v in out.items() if k not in ("per_case",)}, indent=1, default=str))
        if a.register:
            row = log_result(workstream="M6-hydromet", experiment="hydromet_round3/b2_identity",
                             model="gbm.py e97af854 (git 9b4293e) -> be352230", metric="default_path_byte_identical",
                             value=1.0 if verdict else 0.0, n=len(cases),
                             split="synthetic fixture (tests/test_hydromet.py::synth + seeded log-Q); no observation",
                             config=cfg_pub, artifacts=[str(rdir / "result.json"), str(old_path)],
                             notes=(f"QStack.fit_oof default/'inner' path vs the B-2-pinned file: qhat bytes, booster "
                                    f"text and shared info fields identical in {n_ok} of {len(cases)} cases"),
                             extra={"cases_identical": n_ok, "old_sha256": OLD_SHA, "new_sha256": NEW_SHA,
                                    "fit_holdout_switch_is_live": live})
            print("registered", row["id"])
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
