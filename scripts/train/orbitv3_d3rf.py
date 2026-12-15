#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Fit one D3 published-method RF (orbit_round3_amendment.md §3 item 6; lead ruling O40): "RF re-implemented after
Hanly, Webster, Soranno 2025" (chl-a, Secchi) or "RF re-implemented after Rubin et al. 2021" (Secchi). The recipe,
the R-to-sklearn mapping and the deviation list are in ``sentinel/models/orbit_v3/d3rf.py``.

**Order (O40):** code, tests, independent review, code pin, then the fit. The O39 Test-L draw is written and pinned
before any D3 fit. A real run therefore refuses, before it reads any data:
- a (paper, target) pair outside {(hanly, chla), (hanly, secchi), (rubin, secchi)};
- a registry without the O39 draw pin row (``orbit_round3/testL_draw_pin``), or whose pinned draw files changed;
- a registry that already holds a ``orbit_round3/d3_rf`` row of this model and target (one fit per pair);
- an existing output folder ``sentinel_runs/orbit/v3/d3rf/<paper>_<target>/``;
- a missing pre-review code pin of this script's import closure (``codepin.require_code_pin``, P3-1);
- a K2 script whose sha256 differs from its pin row (``orbit_round3/atlas_selection_pin``): the scoring cell is that
  script's ``landsat_cell``, imported, and must equal ``d3rf.k2_cell``.
- for Rubin, a missing or changed pin of the non-test copy (``orbit_round3/d3rf_copy_pin``).

**Rows.** Labels and split from ``dev_v6a`` (``atlas_data.load_v6a``: hashes and audit checked). Fit rows:
``d3rf.fit_cell`` (the Landsat subset of Atlas's fit rows with the target labelled). Scoring rows: the labelled rows of
the K2 Landsat validation cell (O24). Every fit-cell and K2-cell row must have its acquisition in dev_v6a's
acq.parquet. Band statistics (O43 item 3; the raw AquaCorr table is never opened):
- Hanly: the window medians of dev_v6a's ``acq.parquet`` (``d3rf.hanly_frame``), loaded by ``atlas_data.load_v6a``;
- Rubin: the window means of the Test-free, test-role-free copy (``scripts/data/orbitv3_aquacorr_landsat_nontest.py``),
  read by ``d3rf.read_rubin_means`` after its sha256 equals the pin row ``orbit_round3/d3rf_copy_pin``; a real Rubin
  fit refuses without that pin.

**Outputs** (each written once, mode 0444): ``model.joblib``; ``record.json`` (fit record: filters with counts,
imputation medians, NaN-ratio counts per split, mapping, deviations, versions, seed, input sha256, model sha256);
``k2_score.json`` (natural row-weighted MdSA on the K2 cell, for the record only, scored through ``d3rf.predict``);
``k2_preds.parquet`` (per-row K2 predictions, for the §6.5 binding MDE); ``DONE``. With ``--register``, two registry
rows under ``orbit_round3/d3_rf`` (model ``rf_after_hanly2025`` / ``rf_after_rubin2021``), both carrying the model
sha256.

``--dry-run`` loads the data and prints row counts (fit rows before and after the filters, K2 cell rows, NaN-ratio
counts per split). It fits and scores nothing and writes nothing. For Rubin before the copy is pinned it prints the
band-free counts only.

    python -B scripts/train/orbitv3_d3rf.py --paper hanly --target chla --dry-run
    python -B scripts/train/orbitv3_d3rf.py --paper hanly --target chla --register      # after review and pin
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import platform
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "4"
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.models.orbit_v3 import d3rf as D3  # noqa: E402

SCRIPT_REL = "scripts/train/orbitv3_d3rf.py"
EXPERIMENT = "orbit_round3/d3_rf"
WORKSTREAM = "M2-orbit"
DRAW_PIN_EXPERIMENT = "orbit_round3/testL_draw_pin"
K2_SCRIPT = REPO / "scripts" / "adhoc" / "orbit" / "orbit_r3_atlas_selection.py"
K2_PIN_EXPERIMENT = "orbit_round3/atlas_selection_pin"
OUT_ROOT = paths.RUNS_ROOT / "orbit" / "v3" / "d3rf"
SPLIT_FIT = "fit_landsat_atlas_fit_cell"
SPLIT_K2 = "landsat_val_le2023"            # the K2 script's split label
RULINGS = ("docs/preregistration/orbit_round3_lead_ruling_o40_d3_recipes_20261214.md",
           "docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part2.md",
           "docs/preregistration/orbit_round3_amendment.md",
           "docs/preregistration/orbit_round3_lead_rulings_06.md")


class D3RunError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ guards
def out_dir(paper: str, target: str, root: Path = OUT_ROOT) -> Path:
    D3.check_pair(paper, target)
    return Path(root) / f"{paper}_{target}"


def require_draw_pin(registry_path=None, repo: Path = REPO) -> dict:
    """O40 order: the O39 draw is written and pinned before any D3 fit."""
    from sentinel.core.registry import read_registry

    rows = [r for r in read_registry(registry_path) if r.get("experiment") == DRAW_PIN_EXPERIMENT]
    if not rows:
        raise D3RunError(f"no {DRAW_PIN_EXPERIMENT} row: the O39 Test-L draw must be pinned before any D3 fit")
    if len(rows) > 1:
        raise D3RunError(f"{len(rows)} {DRAW_PIN_EXPERIMENT} rows; the draw is pinned once")
    e = rows[0].get("extra") or {}
    for f, s in ((e.get("csv"), e.get("csv_sha256")), (e.get("record"), e.get("record_sha256"))):
        if not f or not s or not (Path(repo) / f).is_file() or D3.sha_file(Path(repo) / f) != s:
            raise D3RunError(f"draw pin {rows[0]['id']}: {f} is missing or differs from its pinned sha256")
    return rows[0]


def require_no_prior_fit(paper: str, target: str, registry_path=None) -> None:
    from sentinel.core.registry import read_registry

    prev = [r["id"] for r in read_registry(registry_path) if r.get("experiment") == EXPERIMENT
            and r.get("model") == D3.MODEL_NAMES[paper] and r.get("target") == target]
    if prev:
        raise D3RunError(f"{EXPERIMENT} already holds {D3.MODEL_NAMES[paper]} / {target}: {prev} (one fit per pair)")


def k2_reference(rows: pd.DataFrame, registry_path=None) -> tuple[np.ndarray, dict]:
    """The K2 script's own ``landsat_cell`` (imported), after its sha256 is checked against its latest pin row."""
    from sentinel.core.registry import read_registry

    pins = [r for r in read_registry(registry_path) if r.get("experiment") == K2_PIN_EXPERIMENT]
    if not pins:
        raise D3RunError(f"no {K2_PIN_EXPERIMENT} row")
    sha = D3.sha_file(K2_SCRIPT)
    if sha != (pins[-1].get("extra") or {}).get("sha256"):
        raise D3RunError(f"{K2_SCRIPT.name}: sha256 {sha[:12]} differs from its latest pin row {pins[-1]['id']}")
    spec = importlib.util.spec_from_file_location("orbit_r3_atlas_selection_ro", K2_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m = np.asarray(mod.landsat_cell(rows.assign(kind="aq")), bool)
    return m, {"script": str(K2_SCRIPT.relative_to(REPO)), "script_sha256": sha, "pin_row": pins[-1]["id"]}


# -------------------------------------------------------------------------------------------------- data
def require_copy_pin(registry_path=None) -> dict:
    """O43 item 3: Rubin reads only the reviewed, pinned Test-free copy."""
    from sentinel.core.registry import read_registry

    rows = [r for r in read_registry(registry_path) if r.get("experiment") == D3.COPY_PIN_EXPERIMENT]
    if not rows:
        raise D3RunError(f"no {D3.COPY_PIN_EXPERIMENT} row: the non-test copy is not built, reviewed and pinned")
    if len(rows) > 1:
        raise D3RunError(f"{len(rows)} {D3.COPY_PIN_EXPERIMENT} rows; the copy is pinned once")
    e = rows[0].get("extra") or {}
    if Path(e.get("path", "")) != D3.NONTEST_COPY:
        raise D3RunError(f"copy pin {rows[0]['id']} names {e.get('path')}, not {D3.NONTEST_COPY}")
    log = Path(e.get("log", ""))
    if not log.is_file() or D3.sha_file(log) != e.get("log_sha256"):
        raise D3RunError(f"copy pin {rows[0]['id']}: its build log is missing or changed")
    return rows[0]


def load(paper: str, target: str, *, registry_path=None, need_bands: bool = True) -> dict:
    """dev_v6a rows, fit / K2 masks, and the band statistics of exactly the fit and labelled K2 rows: Hanly from
    dev_v6a's acq.parquet medians, Rubin from the pinned non-test copy. The raw AquaCorr table is never opened."""
    from sentinel.models.orbit_v3 import atlas_data as AD
    from sentinel.models.orbit_v3 import devv6a as V

    if D3.RHO_MAX != AD.RHO_MAX:
        raise D3RunError("d3rf.RHO_MAX differs from atlas_data.RHO_MAX")
    v6 = AD.load_v6a()
    rows = v6["rows"].reset_index(drop=True)
    if rows.matchup_id.duplicated().any():
        raise D3RunError("dev_v6a rows hold a duplicated matchup_id")
    fit = D3.fit_cell(rows, target)
    k2 = D3.k2_cell(rows)
    k2_ref, k2_info = k2_reference(rows, registry_path)
    if not np.array_equal(k2, k2_ref):
        raise D3RunError("d3rf.k2_cell differs from the K2 script's landsat_cell")
    if (fit & k2).any():
        raise D3RunError("a row is in both the fit cell and the K2 cell")
    k2_lab = k2 & D3.labelled(rows, target)
    mid = rows.matchup_id.to_numpy(np.int64)
    acq_ids = v6["acq"].matchup_id.to_numpy(np.int64)
    no_acq = (fit | k2) & ~np.isin(mid, acq_ids)
    if no_acq.any():
        raise D3RunError(f"{int(no_acq.sum())} fit-cell or K2-cell rows have no acquisition in acq.parquet")
    inputs = {"dev_v6a_info_sha256": D3.sha_file(V.OUT / "info.json"),
              "dev_v6a_rows_sha256": v6["info"]["sha256"]["rows.parquet"],
              "dev_v6a_acq_sha256": v6["info"]["sha256"]["acq.parquet"],
              "dev_v6a_build_row": v6["info"].get("build_row"),
              "testL_ids": str(D3.TESTL_IDS.relative_to(REPO)), "testL_ids_sha256": D3.TESTL_SHA256,
              "k2_reference": k2_info, "raw_aquacorr_opened": False,
              "rulings_sha256": {r: D3.sha_file(REPO / r) for r in RULINGS}}
    out = {"rows": rows, "fit": fit, "k2": k2, "k2_lab": k2_lab, "inputs": inputs,
           "y_fit": rows[target].to_numpy(float)[fit], "y_k2": rows[target].to_numpy(float)[k2_lab]}
    if not need_bands:
        return out
    if paper == "hanly":
        ff = D3.hanly_frame(v6["acq"], mid[fit])
        fk = D3.hanly_frame(v6["acq"], mid[k2_lab])
        inputs["band_source"] = "dev_v6a acq.parquet window medians (med_k at nm_k)"
        inputs["band_source_dtype"] = str(v6["acq"]["med_0"].dtype)        # float32: ~1e-7 rounding (deviation 15)
    else:
        pin = require_copy_pin(registry_path)
        feats = D3.read_rubin_means(mid[fit | k2_lab], copy_sha256=pin["extra"]["sha256"])
        pos = pd.Series(np.arange(len(feats)), index=feats.matchup_id.to_numpy(np.int64))
        ff = feats.iloc[pos.loc[mid[fit]].to_numpy()].reset_index(drop=True)
        fk = feats.iloc[pos.loc[mid[k2_lab]].to_numpy()].reset_index(drop=True)
        for f, m in ((ff, fit), (fk, k2_lab)):
            if not np.array_equal(f.role.astype(str).to_numpy(), rows.role[m].astype(str).to_numpy()):
                raise D3RunError("the copy's split role differs from dev_v6a's for some row")
        inputs.update(band_source="pinned non-test copy, window means", copy=str(D3.NONTEST_COPY),
                      copy_sha256=pin["extra"]["sha256"], copy_pin_row=pin["id"])
    for f, m in ((ff, fit), (fk, k2_lab)):
        if not np.array_equal(f.sensor.astype(str).to_numpy(), rows.sensor[m].astype(str).to_numpy()):
            raise D3RunError("the band source's sensor differs from dev_v6a's for some row")
    out.update(feats_fit=ff, feats_k2=fk)
    return out


def dry_counts(paper: str, target: str, data: dict) -> dict:
    """Row counts only: nothing is fitted or scored; of the validation labels only their presence is counted.
    Without band statistics (Rubin before the copy is pinned) only the band-free counts are given."""
    out = {"paper": paper, "target": target, "fit_rule": D3.FIT_RULE, "k2_rule": D3.K2_RULE,
           "n_fit_rows_before_filters": int(data["fit"].sum()), "n_k2_cell_rows": int(data["k2"].sum()),
           "n_k2_cell_labelled": int(data["k2_lab"].sum()),
           "fit_sensors": data["rows"].sensor[data["fit"]].astype(str).value_counts().sort_index().to_dict()}
    if "feats_fit" not in data:
        out["filters"] = "not available: the non-test copy is not built and pinned (O43 item 3)"
        return out
    d = D3.design(paper, data["feats_fit"])
    keep, steps = D3.fit_filters(paper, target, d, data["y_fit"])
    dk = D3.design(paper, data["feats_k2"])
    out.update(n_fit_rows_after_filters=int(keep.sum()), filters=steps,
               design_counts={"fit_before_filters": d.counts(), "fit": d.counts(keep), "k2": dk.counts()})
    return out


# ---------------------------------------------------------------------------------------------- outputs
def _json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n").encode()


def record_of(paper: str, target: str, payload: dict, info: dict, data: dict, model_sha: str, guards: dict) -> dict:
    import joblib
    import sklearn

    rf = payload["rf"]
    dk = D3.design(paper, data["feats_k2"])
    _, imp_k2 = D3.impute(dk.X, payload["medians"])
    return {"name": D3.CLAIM_NAMES[paper], "model_name": D3.MODEL_NAMES[paper], "paper": paper, "target": target,
            "transform": D3.TRANSFORM[(paper, target)], "features": payload["features"],
            "recipe_R": D3.RF_RECIPE[paper], "mapping": D3.R_MAPPING, "mapping_residuals": list(D3.MAPPING_RESIDUALS),
            "sklearn_params": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                               for k, v in rf.get_params().items()},
            "n_jobs": {"fit": D3.N_JOBS, "predict": rf.n_jobs},
            "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
                         "joblib": joblib.__version__, "python": platform.python_version()},
            "seed": payload["seed"], "fit_rule": D3.FIT_RULE, "k2_rule": D3.K2_RULE,
            "n_fit_rows_before_filters": info["n_fit_rows_before_filters"], "n_fit_rows": info["n_fit_rows"],
            "n_k2_labelled": int(data["k2_lab"].sum()), "filters": info["filters"],
            "imputation_medians": payload["medians"],
            "design_counts": {**info["design_counts"], "k2": dk.counts()},
            "imputed_cells": {**info["imputed_cells"], "k2": imp_k2},
            "roy_slopes": payload["roy_slopes"], "band_nm": payload["band_nm"], "rho_max": payload["rho_max"],
            "rubin_thresholds": ({"swir2_rho_max": D3.RUBIN_SWIR2_RHO_MAX, "red_rho_min": D3.RUBIN_RED_RHO_MIN,
                                  "rrs_equivalents": D3.RUBIN_RRS_EQUIV, "iqr_k": D3.RUBIN_IQR_K}
                                 if paper == "rubin" else None),
            "chla_max": D3.CHLA_MAX if (paper, target) == ("hanly", "chla") else None,
            "deviations": list(D3.DEVIATIONS), "inputs": data["inputs"], "guards": guards,
            "disclosures": _disclosures(paper, info["filters"]),
            "fit_matchup_ids_sha256": _ids_sha(data["rows"].matchup_id[data["fit"]].to_numpy(np.int64)[info["keep"]]),
            "model_file": D3.MODEL_FILE, "model_sha256": model_sha, "selected_on_validation": False}


def _disclosures(paper: str, steps: list) -> dict:
    """Review F-3: Rubin's SWIR2 share, overall and per sensor, beside every Rubin result."""
    if paper != "rubin":
        return {}
    sw = steps[0]
    return {"swir2_rule": {"n_fit_rows": sw["n_before"], "n_removed": sw["n_fail_alone"],
                           "share_removed": sw["share_fail_alone"],
                           "by_sensor": {s: v["share_fail_alone"] for s, v in sw["by_sensor"].items()},
                           "note": "LEDAPS/LaSRC threshold applied to ACOLITE rho; K2 and Test-L rows are scored "
                                   "regardless (O40 Q2; review F-3)"}}


def _ids_sha(ids) -> str:
    import hashlib

    return hashlib.sha256(",".join(str(int(i)) for i in np.sort(ids)).encode()).hexdigest()


def run(paper: str, target: str, *, register: bool, registry_path=None, root: Path = OUT_ROOT,
        repo: Path = REPO) -> dict:
    D3.check_pair(paper, target)
    draw = require_draw_pin(registry_path, repo)
    require_no_prior_fit(paper, target, registry_path)
    out = out_dir(paper, target, root)
    if out.exists():
        raise D3RunError(f"{out} exists; outputs are never overwritten")
    copy_pin = require_copy_pin(registry_path) if paper == "rubin" else None
    from sentinel.models.orbit_v3.codepin import require_code_pin

    pin = require_code_pin((SCRIPT_REL,), what=f"D3 fit {D3.MODEL_NAMES[paper]} / {target}",
                           registry_path=registry_path)
    guards = {"draw_pin_row": draw["id"], "code_pin_row": pin["id"],
              **({"copy_pin_row": copy_pin["id"]} if copy_pin else {})}
    data = load(paper, target, registry_path=registry_path)
    payload, info = D3.fit(paper, target, data["feats_fit"], data["y_fit"], seed=D3.SEED)
    out.mkdir(parents=True, exist_ok=False)
    model_sha = D3.save_model(payload, out)
    rec = record_of(paper, target, payload, info, data, model_sha, guards)
    D3.write_once(out / D3.RECORD_FILE, _json_bytes(rec))
    pred, pinfo = D3.predict(out, data["feats_k2"], expected_sha256=model_sha, return_info=True)
    y = data["y_k2"]
    score = D3.mdsa(pred, y)
    rows = data["rows"]
    preds = pd.DataFrame({"matchup_id": rows.matchup_id[data["k2_lab"]].to_numpy(np.int64),
                          "block": rows.block[data["k2_lab"]].astype(str).to_numpy(),
                          "sensor": rows.sensor[data["k2_lab"]].astype(str).to_numpy(),
                          "target": target, "y": y, "pred": pred})
    buf = io.BytesIO()
    preds.to_parquet(buf, index=False)
    D3.write_once(out / "k2_preds.parquet", buf.getvalue())
    sc = {"model_name": D3.MODEL_NAMES[paper], "target": target, "split": SPLIT_K2, "metric": "mdsa_natural",
          "value": score, "n": int(len(y)), "model_sha256": model_sha,
          "record_sha256": D3.sha_file(out / D3.RECORD_FILE),
          "preds_sha256": D3.sha_file(out / "k2_preds.parquet"), "predict_counts": pinfo,
          "note": "for the record and the section 6.5 binding MDE only; nothing is selected on it (O40 Q3)"}
    D3.write_once(out / "k2_score.json", _json_bytes(sc))
    D3.write_once(out / "DONE", b"")
    res = {"out": str(out), "model_sha256": model_sha, "n_fit_rows": info["n_fit_rows"], "k2_mdsa": score,
           "n_k2": int(len(y)), "registered": []}
    if register:
        res["registered"] = register_rows(paper, target, out, rec, sc, registry_path)
    return res


def register_rows(paper: str, target: str, out: Path, rec: dict, sc: dict, registry_path=None) -> list[str]:
    from sentinel.core.registry import log_result

    if not np.isfinite(sc["value"]):
        raise D3RunError("non-finite K2 MdSA")
    extra = {"model_sha256": rec["model_sha256"], "record_sha256": sc["record_sha256"],
             "score_sha256": D3.sha_file(out / "k2_score.json"), "preds_sha256": sc["preds_sha256"],
             "model_dir": str(out), "claim_name": rec["name"], "paper": paper, **rec["guards"],
             "seed": rec["seed"], "sklearn_version": rec["versions"]["sklearn"],
             "k2_reference": rec["inputs"]["k2_reference"], "selected_on_validation": False}
    model = D3.MODEL_NAMES[paper]
    ids = []
    r = log_result(workstream=WORKSTREAM, experiment=EXPERIMENT, model=model, metric="n_fit_rows",
                   value=float(rec["n_fit_rows"]), split=SPLIT_FIT, n=int(rec["n_fit_rows"]), target=target,
                   is_baseline=True, artifacts=[str(out / D3.MODEL_FILE), str(out / D3.RECORD_FILE)],
                   notes=f"D3 fit: {rec['name']} ({target}); O40", extra=extra, registry_path=registry_path)
    ids.append(r["id"])
    r = log_result(workstream=WORKSTREAM, experiment=EXPERIMENT, model=model, metric="k2_cell_mdsa",
                   value=float(sc["value"]), split=SPLIT_K2, n=int(sc["n"]), target=target, is_baseline=True,
                   artifacts=[str(out / "k2_score.json"), str(out / "k2_preds.parquet")],
                   notes="natural row-weighted MdSA on the K2 Landsat validation cell (O24/O26 form); for the record "
                         "and the binding MDE only, nothing selected (O40 Q3)", extra=extra,
                   registry_path=registry_path)
    ids.append(r["id"])
    return ids


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--paper", required=True, choices=D3.PAPERS)
    ap.add_argument("--target", required=True, choices=("chla", "secchi"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args(argv)
    D3.check_pair(a.paper, a.target)
    if a.dry_run:
        if a.register:
            raise D3RunError("--dry-run registers nothing")
        draw = require_draw_pin()
        need = a.paper == "hanly"
        if not need:
            try:
                require_copy_pin()
                need = True
            except D3RunError as e:
                print(f"[dry-run] {e}; band-free counts only", file=sys.stderr)
        data = load(a.paper, a.target, need_bands=need)
        out = dry_counts(a.paper, a.target, data)
        out["draw_pin_row"] = draw["id"]
        out["inputs"] = data["inputs"]
        print(json.dumps(out, indent=1, default=str))
        return 0
    print(json.dumps(run(a.paper, a.target, register=a.register), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
