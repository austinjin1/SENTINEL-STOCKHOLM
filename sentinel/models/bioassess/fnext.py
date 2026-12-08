# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Round-3 TabPFN-2.5 / TabPFN-3.5 comparators for M5-F.

Sources: amendment §6.1, stamp rulings B1 / B2, and the user's decision of 2026-12-07 (rulings part 2, C2).

**Comparators only.** These models are never a member of a SENTINEL-credited model or ensemble and never the swap
partner of a matched control (B1). Their weights are under non-commercial licences (`docs/licenses.md`). The lead
provides them in `$DATA/models/tabpfn_nc`; agents handle no credential.

**Separate environment.** They run in `tabpfn_r3`, never in `sentinel2`, through
`scripts/eval/bioassess_r3_tabpfn_next_worker.py` (`python -I`, offline, local weight files only).

**What this module does (sentinel2 side).** It builds each unit's inputs so that a TabPFN-2.5 / 3.5 unit gets
exactly the inputs of the stamped TabPFN v2 comparator `fdev.ML_SPECS["tabpfn__<variant>"]`:
* the same featurizer;
* the same labelled invertebrate training rows;
* the same seeded source × region stratified subsample.

Only the context size differs. It is fixed per release by the VRAM test on UK rows (amendment §6.1) and the rule in
`choose_context`. That is the method's own limit, disclosed, and under A4 the only allowed comparator row cap.

**Settings.**
* `n_estimators`: the release's own default (`"auto"`, read from the checkpoint).
* Features: the release's feature limit (`RELEASE_MAX_FEATURES`) replaces the v2-era 300-taxon cap (review B4).
* Context: the VRAM-test rule uses peak RESERVED memory (lead ruling B3). The 900-second unit limit is a compute limit
  (lead ruling B2), disclosed as such.
* `ignore_pretraining_limits=True`, as the v2 comparator.
* float32 inputs.
* Prediction in chunks of 1,000 rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sentinel.core import paths
from sentinel.models.bioassess import fdev as FV

RELEASES = {
    "2.5": {"prefix": "tabpfn25", "file": "tabpfn-v2.5-regressor-v2.5_default.ckpt", "hf_repo": "Prior-Labs/tabpfn_2_5",
            "hf_revision": "6c45f3a6", "licence": "TabPFN-2.5 License v1.1 (non-commercial)"},
    "3.5": {"prefix": "tabpfn35", "file": "tabpfn-v3.5-20260909.safetensors", "hf_repo": "Prior-Labs/tabpfn_3_5",
            "hf_revision": "06bf2ba3", "licence": "TabPFN-3.5 License v1.0 (non-commercial)"},
}
WEIGHTS_DIR = paths.DATA_ROOT / "models" / "tabpfn_nc"
WORK_DIR = paths.RUNS_ROOT / "bioassess" / "round3" / "tabpfn_next"
VARIANTS = ("community", "coords", "nocoords")
TABPFN_ENV_PY = "/home/bcheng/miniconda3/envs/tabpfn_r3/bin/python"
# VRAM test (amendment §6.1). The grid, the limits and the rule are fixed here, before the test runs.
CONTEXT_GRID = (6000, 10000, 20000, 30000, 40000, 50000)
VRAM_LIMIT_MB = 10000                 # peak RESERVED VRAM (torch max_memory_reserved; lead ruling B3), of 11,019 MiB
UNIT_SECONDS_LIMIT = 900              # a COMPUTE limit (lead ruling B2 of 2026-12-08), not the method's own limit
# The v2-era 300-taxon cap is not 2.5's method limit (review B4): tabpfn 10.2.0 allows 2,000 features for v2.5
# (`inference_config.py`); 3.5's limit is read from its checkpoint at the VRAM test and recorded.
RELEASE_MAX_FEATURES = {"2.5": 2000, "3.5": 2000}
PREDICT_CHUNK = 1000
N_ESTIMATORS = "auto"


def model_name(release: str, variant: str) -> str:
    if release not in RELEASES or variant not in VARIANTS:
        raise ValueError(f"unknown TabPFN release / variant {release!r} / {variant!r}")
    return f"{RELEASES[release]['prefix']}__{variant}"


def unit_inputs(variant: str, target: str, D, TB, train_ids, test_ids, cap: int, seed: int = 0,
                release: str | None = None) -> dict:
    """The inputs of one unit (one variant × fold × target).

    They are the stamped v2 comparator's inputs (`fdev.fit_predict`, TabPFN branch) with the context ``cap`` in place
    of 6,000:
    * the featurizer is fitted on every labelled invertebrate training row;
    * the context rows are the seeded source × region stratified subsample of those rows (all of them if they fit).

    Returns float32 ``Xtr`` / ``Xte``, ``ytr`` and the parity record (amendment §3.2)."""
    from sentinel.models.bioassess import xdev as XD

    kind, kw = FV.ML_SPECS[f"tabpfn__{variant}"]
    if kind != "tabpfn":
        raise AssertionError("not a TabPFN spec")
    if release is not None:                       # B4: the release's own feature limit replaces the v2 taxon cap
        kw = {**kw, "max_taxa": {"invertebrate": int(RELEASE_MAX_FEATURES[release])}}
    S = D.samples
    train_ids, test_ids = pd.Index(train_ids), pd.Index(test_ids)
    if len(train_ids.intersection(test_ids)):
        raise AssertionError("train and test ids overlap")
    ids = train_ids[S.loc[train_ids, "has_inv"].to_numpy(bool)]
    y_all = D.Y.loc[ids, target].to_numpy(float)
    ok = np.isfinite(y_all)
    lab, y = ids[ok], y_all[ok]
    if len(lab) == 0:
        raise ValueError(f"no labelled training row for {target}")
    fz = FV.FFeaturizer(**kw).fit(TB, lab)
    pick = XD.stratified_subsample(FV._strata(S.loc[lab]), int(cap), seed)
    Xtr = fz.transform(TB, lab[pick]).astype(np.float32)
    Xte = fz.transform(TB, test_ids).astype(np.float32)
    parity = {"label": target, "n_labelled": int(len(lab)), "n_fit_rows": int(len(pick)),
              "rows": "labelled rows with an invertebrate list",
              "row_cap": f"TabPFN context {int(cap)} (method limit, VRAM test)",
              "blocks": {k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()},
              "n_features": int(Xtr.shape[1])}
    return {"Xtr": Xtr, "ytr": y[pick].astype(np.float64), "Xte": Xte, "parity": parity}


def choose_context(records: list[dict], n_available: int | None = None) -> dict:
    """The context of a release, by the pre-declared rule (addendum_02).

    Input: one VRAM-test record per grid point, with ``context``, ``ok`` (no error), ``peak_mb`` and ``seconds``, all
    measured on the largest UK unit.

    Rule:
    * the largest grid context whose fit + predict ran without error, at peak VRAM ≤ `VRAM_LIMIT_MB` and in ≤
      `UNIT_SECONDS_LIMIT` seconds;
    * a grid point at or above ``n_available`` (the largest labelled pool of the test) is reported as "all rows";
    * if no grid point passes, there is no context and the lead rules (never a silent fallback).

    Returns ``{"context": int | None, "reason": str, "passed": [...]}``."""
    passed = sorted(int(r["context"]) for r in records
                    if r.get("ok") and float(r.get("peak_reserved_mb", np.inf)) <= VRAM_LIMIT_MB
                    and float(r.get("seconds", np.inf)) <= UNIT_SECONDS_LIMIT)
    if not passed:
        return {"context": None, "reason": "no grid point passed; the lead rules", "passed": []}
    best = passed[-1]
    note = ""
    if n_available is not None and best >= int(n_available):
        note = f" (≥ the largest UK labelled pool, {int(n_available)} rows: all rows)"
    return {"context": best, "reason": f"largest grid context within {VRAM_LIMIT_MB} MB peak reserved VRAM (the "
            f"method's memory limit on this GPU) and {UNIT_SECONDS_LIMIT} s (a compute limit, lead ruling B2)" + note,
            "passed": passed}


__all__ = ["RELEASES", "WEIGHTS_DIR", "WORK_DIR", "VARIANTS", "CONTEXT_GRID", "VRAM_LIMIT_MB", "UNIT_SECONDS_LIMIT",
           "RELEASE_MAX_FEATURES",
           "PREDICT_CHUNK", "N_ESTIMATORS", "model_name", "unit_inputs", "choose_context"]
