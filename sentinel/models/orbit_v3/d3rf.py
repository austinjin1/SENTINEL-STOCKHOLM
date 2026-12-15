# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The D3 published-method comparators of Test-L (orbit_round3_amendment.md §3 item 6; lead rulings part 2 D3;
lead ruling O40, rows of 2026-12-14). Neither authors' code runs on our inputs, so both are re-implemented:

- **"RF re-implemented after Hanly, Webster, Soranno 2025"**, for chl-a and Secchi (O40 Q1: Hanly published both
  models, ``lagos_us_tt_full_compare.R``);
- **"RF re-implemented after Rubin et al. 2021"**, for Secchi.

One RF per (paper, target). The hyperparameters are the papers'; nothing is selected on validation. The fit script
is ``scripts/train/orbitv3_d3rf.py``; the Test-L look calls :func:`predict`.

**Hanly 2025 recipe** (R ``randomForest``; ``lagos_us_tt_full_compare.R`` lines 109–112, GEE extraction code):
- response: ``log10(median_chl)`` for chl-a, untransformed ``median_secchi`` (m) for Secchi;
- 21 predictors, in their formula's order: the six band medians ``Redmedian, Bluemedian, Greenmedian, SWIR1median,
  SWIR2median, NIRmedian``, then the 15 ratios ``BluedivGreenmedian … SWIR1divSWIR2median`` (:data:`HANLY_RATIOS`,
  numerator first, as their GEE ``calcNbr`` functions);
- ``ntree`` 500 and the regression defaults ``mtry`` = floor(21 / 3) = 7, ``nodesize`` 5, bootstrap with replacement
  of n rows. Their caret arguments (``method``, ``trControl``) are swallowed by ``randomForest``'s ``...``: no tuning;
- TM / ETM+ mapped to OLI by the Roy et al. slopes (:data:`ROY_SLOPES`) before the ratios, as their ``etmToOli``;
  OLI unchanged; OLI-2 (L9) treated as OLI;
- fit-row filters (their code and paper): chl-a 0 < chl ≤ 800 µg/L, Secchi > 0, and every one of the six band
  medians ≥ 0.

**Rubin 2021 recipe** (R ``randomForest``; ``Random Forest Full Dataset 128 trees 11Jan2021.R``):
- ``secchi_depth_m ~ B1 + B2 + B3 + B4`` (blue, green, red, NIR of each sensor; TM / ETM+ B1–B4, OLI B2–B5) on buffer
  MEANS; untransformed Secchi; no cross-sensor harmonisation;
- ``ntree`` 128, ``mtry`` = max(floor(4 / 3), 1) = 1, ``nodesize`` 5, bootstrap with replacement;
- ``na.action = na.roughfix`` becomes median imputation fitted on the fit rows;
- fit-row filters (paper §2.3 and their code; O40 Q2; O43), in the paper's order: SWIR2 scaled reflectance > 250
  (ρ > 0.025, Rrs > 0.00796 sr⁻¹) removed; red scaled reflectance < 3 (ρ < 0.0003, Rrs < 9.56e-5 sr⁻¹) removed, with
  their code's ``filter(B3 >= 3)`` semantics (a missing red value is removed as well); then the IQR rule of O40 Q4,
  its quartiles taken over the fit rows that remain after the SWIR2 and red rules (O43 R2).

**Units.** AquaCorr's ``rrs_*`` columns hold the reflectance (ρ) scale, not Rrs in sr⁻¹ (``atlas_data`` module
docstring; reported to the lead 2026-12-08; the MDN_B comparators take Rrs = ρ / π). Rubin's thresholds are therefore
applied in ρ, the paper's primary unit and O40 Q2's wording ("SWIR2 > 0.025, red < 3"), confirmed by O43 R1:
:data:`RUBIN_SWIR2_RHO_MAX`, :data:`RUBIN_RED_RHO_MIN`. RF splits are invariant to a positive rescaling of a predictor, so Hanly's ×10⁴ integer
scale and Rubin's scaled reflectance need no factor.

**R-to-sklearn mapping** (:func:`make_rf`; O40 asks the independent review to check it against the randomForest
source):
- ``RandomForestRegressor(n_estimators=ntree, max_features=mtry (int), min_samples_split=nodesize + 1,
  min_samples_leaf=1, bootstrap=True, max_samples=None, max_depth=None, criterion="squared_error")``, a fixed
  ``random_state`` (:data:`SEED`), recorded with the sklearn version.
- **Why nodesize + 1:** R ``regTree.c`` marks a child node terminal when ``numPointsInEachNode <= nthsize``
  (nthsize = nodesize), so a node is split only if it holds MORE than nodesize points. sklearn splits a node only if
  ``n_node_samples >= min_samples_split``. R has no minimum leaf size, hence ``min_samples_leaf = 1``.
- ``mtry``: R draws mtry variables without replacement at each node; sklearn's integer ``max_features`` does the same.
- ``replace = TRUE, sampsize = n``: ``bootstrap=True, max_samples=None``.
- Trees are built with ``n_jobs`` = :data:`N_JOBS` (each tree has its own seed, so the forest does not depend on it);
  the saved forest predicts with ``n_jobs=1``, because sklearn's threaded ``predict`` adds tree outputs in thread
  completion order and its last bits then vary between calls.
- Known residual differences (:data:`MAPPING_RESIDUALS`; deviations 13–14, O43 item 4): sklearn realises the bootstrap as integer sample weights and
  counts DISTINCT rows against ``min_samples_split``, while R counts draws with multiplicity, so sklearn may stop at a
  node R would split; sklearn keeps drawing features past ``max_features`` when the drawn ones are constant in the
  node, while R counts them towards mtry and leaves the node terminal; random streams and tie-breaking differ.

**Data rules** (O40 Q2, Q3, Q5):
- Fit rows (:func:`fit_cell`): the Landsat subset of Atlas's fit rows: the AquaCorr rows of ``dev_v6a`` in
  ``orbit.features.fit_and_inner(rows, "base")``'s fit mask (cell ``trainxtrain``: role train × years ≤ 2021, not
  buffer-excluded, inner blocks removed), sensor L5 / L7 / L8 / L9, with a finite log10 label of the target (Atlas's
  ``cells()['fit']`` per target). Role train and date ≤ 2023-12-31 (O40 Q3) are implied and checked.
- Scoring cell (:func:`k2_cell`): O24's K2 Landsat validation cell, the K2 script's ``landsat_cell``: role val, L5 /
  L7 / L8 / L9, dated ≤ 2023-12-31, in-lake, not buffer-excluded. Scored for the record only.
- Filters apply to fit rows only. Every validation and Test-L row is predicted; a missing predictor takes the frozen
  fit-row median.
- A Hanly ratio whose denominator is ≤ 0 or non-finite is NaN, then the fit-row median (O40 Q5); the cells are counted
  per split (:meth:`Design.counts`).
- A band value with |ρ| > :data:`RHO_MAX` (2.0) is a fill value and missing, the guard of ``atlas_data``.

**Band sources (O43 item 3: no D3 fit opens the raw AquaCorr table).**
- **Hanly** (:func:`hanly_frame`): the window MEDIANS of dev_v6a's ``acq.parquet`` (slots ``med_k`` with wavelength
  ``nm_k``: the AquaCorr window median as stored, ρ), loaded by ``atlas_data.load_v6a``, which checks dev_v6a's
  hashes. dev_v6a holds no Test-L or test-role row (amendment §4.2).
- **Rubin** (:func:`read_rubin_means`): the window MEANS of the one-time Test-free and test-role-free copy built by
  ``scripts/data/orbitv3_aquacorr_landsat_nontest.py`` (:data:`NONTEST_COPY`), opened only after its sha256 equals
  the pinned value; a request that names a Test-L id is refused, and a path to the raw table is refused.
- Both return the frame :func:`design` and :func:`predict` take: ``matchup_id``, ``sensor`` and ``rrs_<nm>_<stat>``.

**Deviations** (D3; :data:`DEVIATIONS`, written into every record):
1. 3×3 station window (median for Hanly, mean for Rubin) instead of the whole-lake polygon (Hanly) or the 1.8-pixel
   (54 m) buffer around the station (Rubin).
2. Hanly ratios are ratios of window medians, not medians of per-pixel ratios (their "pixel-wise" variant; the paper
   found the ratio-of-medians variant weaker). AquaCorr stores window statistics only.
3. ACOLITE Rrs-product reflectance instead of USGS Collection-1 surface reflectance (LEDAPS / LaSRC).
4. All of L5 / L7 / L8 / L9 at any date rather than Hanly's sensor handoff dates; L9 (OLI-2) treated as OLI.
5. Roy slopes only, as their code effectively applied them (the intercepts are in reflectance units but were added to
   ×10⁴ integers, then rounded away); no rounding to integer scaled reflectance.
6. Same-day pairs only (Hanly: ≤ 1 day for chl-a, ≤ 7 days for Secchi; Rubin: ±5 days).
7. No scene-cloud (``CLOUD_COVER < 50``) or pixel_qa / CFMASK mask; AquaCorr's ``passed_qc`` only.
8. Our §4.3 label rules and orbit split v3 (fit cell above) instead of their GRTS 75 / 25 (Hanly) or 90 / 10 (Rubin)
   splits.
9. scikit-learn instead of R ``randomForest`` (mapping above, residual differences listed).
10. Rubin: median imputation fitted on the fit rows in place of ``na.roughfix``; the IQR rule in O40 Q4's reading.
11. The published row filters apply to fit rows only (O40 Q2).
12. Fill-value guard |ρ| > 2 → missing; a Hanly fit row with a missing band median fails "≥ 0" and is removed (their
    extraction never produced one).
13. sklearn counts DISTINCT rows of a node against ``min_samples_split``; R counts bootstrap draws with multiplicity
    (node-size counting).
14. sklearn redraws features past ``max_features`` when the drawn ones are constant in the node; R counts them towards
    mtry and leaves the node terminal (feature redraw on constant features).
15. Hanly reads dev_v6a ``acq.parquet`` medians (the AquaCorr window median as stored, ρ); Rubin reads the window
    means of the pinned non-test copy (O43 item 3). acq stores the medians as float32: a relative rounding of about
    1e-7 against the table's values, which changes no filter count (review Addendum 1).
16. Rubin's SWIR2 rule (ρ > 0.025) screened haze and glare in LEDAPS / LaSRC surface reflectance; here it acts on
    ACOLITE ρ, whose SWIR2 carries a different aerosol and glint handling, so it removes a large and different subset:
    29,615 of 97,692 fit rows (30 %) in the 2026-12-14 dry run. Every fit record gives the share per sensor. K2 and
    Test-L rows are predicted and scored regardless (O40 Q2). (Review F-3.)
17. Hanly bounded each chl-a SAMPLE to 0–800 µg/L before the daily median (``lagos_us_matchup.R`` line 46), then
    required ``median_chl > 0``; our labels are §4.3 daily medians, so the bound is applied to the label:
    0 < chl-a ≤ 800 (34 fit rows removed in the dry run). (Review F-6; next to deviation 8.)
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ...core import paths
from ..orbit import evaluate as E
from ..orbit import features as F1
from . import srf as SRF

# ------------------------------------------------------------------------------------------------- constants
PAPERS = ("hanly", "rubin")
PAIRS = (("hanly", "chla"), ("hanly", "secchi"), ("rubin", "secchi"))
MODEL_NAMES = {"hanly": "rf_after_hanly2025", "rubin": "rf_after_rubin2021"}
CLAIM_NAMES = {"hanly": "RF re-implemented after Hanly, Webster, Soranno 2025",
               "rubin": "RF re-implemented after Rubin et al. 2021"}
TRANSFORM = {("hanly", "chla"): "log10", ("hanly", "secchi"): "identity", ("rubin", "secchi"): "identity"}
LANDSAT = ("L5", "L7", "L8", "L9")
TM_ETM = ("L5", "L7")                       # mapped to OLI (Roy slopes); L8 and L9 are OLI / OLI-2
BANDS6 = ("Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2")
COASTAL_NM = 443                            # OLI / OLI-2 coastal aerosol band: not used by either paper
BAND_RANGES = {"Blue": (455, 525), "Green": (525, 600), "Red": (620, 700), "NIR": (750, 900),
               "SWIR1": (1500, 1750), "SWIR2": (2050, 2350)}
# Roy et al. ETM+ -> OLI (GEE_Extraction_Code.txt, ``coefficients``), applied by ``etmToOli`` to TM and ETM+
ROY_SLOPES = {"Blue": 0.8474, "Green": 0.8483, "Red": 0.9047, "NIR": 0.8462, "SWIR1": 0.8937, "SWIR2": 0.9071}
ROY_INTERCEPTS_NOT_APPLIED = {"Blue": 0.0003, "Green": 0.0088, "Red": 0.0061, "NIR": 0.0412, "SWIR1": 0.0254,
                              "SWIR2": 0.0172}
HANLY_BANDS = ("Red", "Blue", "Green", "SWIR1", "SWIR2", "NIR")          # their formula order
HANLY_RATIOS = (("Blue", "Green"), ("Blue", "NIR"), ("Blue", "Red"), ("Blue", "SWIR1"), ("Blue", "SWIR2"),
                ("Green", "NIR"), ("Green", "Red"), ("Green", "SWIR1"), ("Green", "SWIR2"), ("NIR", "SWIR1"),
                ("NIR", "SWIR2"), ("Red", "NIR"), ("Red", "SWIR1"), ("Red", "SWIR2"), ("SWIR1", "SWIR2"))
HANLY_FEATURES = tuple(f"{b}median" for b in HANLY_BANDS) + tuple(f"{a}div{b}median" for a, b in HANLY_RATIOS)
RUBIN_BANDS = ("Blue", "Green", "Red", "NIR")
RUBIN_FEATURES = ("B1", "B2", "B3", "B4")
FEATURES = {"hanly": HANLY_FEATURES, "rubin": RUBIN_FEATURES}
READ_BANDS = {"hanly": BANDS6, "rubin": RUBIN_BANDS + ("SWIR2",)}        # Rubin reads SWIR2 for its filter only
STAT = {"hanly": "median", "rubin": "mean"}
RF_RECIPE = {"hanly": {"ntree": 500, "mtry": 7, "nodesize": 5, "replace": True},
             "rubin": {"ntree": 128, "mtry": 1, "nodesize": 5, "replace": True}}
SEED = 20261214
N_JOBS = 4
CHLA_MAX = 800.0                           # Hanly: chl-a bounded to 0-800 ug/L
RUBIN_SWIR2_RHO_MAX = 0.025                # scaled reflectance 250; Rrs 0.00796 sr^-1
RUBIN_RED_RHO_MIN = 0.0003                 # scaled reflectance 3 (code: filter(B3 >= 3)); Rrs 9.56e-5 sr^-1
RUBIN_RRS_EQUIV = {"swir2_max_sr-1": 0.00796, "red_min_sr-1": 9.56e-5}
RUBIN_IQR_K = 1.5
RHO_MAX = 2.0                              # atlas_data.RHO_MAX: fill-value guard
K2_END = pd.Timestamp("2023-12-31")
RAW_NAME = "aquacorr_matchups.parquet"               # the raw table: refused by every reader here (O43 item 3)
NONTEST_COPY = paths.PROCESSED / "aquacorr_global" / "derived" / "aquacorr_landsat_nontest_means_20261214.parquet"
COPY_PIN_EXPERIMENT = "orbit_round3/d3rf_copy_pin"
N_ACQ_SLOTS = 7
TESTL_IDS = paths.REPO_ROOT / "docs" / "preregistration" / "orbit_testL_ids_20261207.txt"
TESTL_SHA256 = "d0d6713cf8b9e9c0f3b0a5746e1166a732b0d1efde97158ad0cda39dbdc6409f"
MODEL_FILE = "model.joblib"
RECORD_FILE = "record.json"
FORMAT = "orbit_v3.d3rf/1"

FIT_RULE = ("AquaCorr rows of dev_v6a (rows.parquet) in orbit.features.fit_and_inner(rows, 'base')[0] (cell "
            "trainxtrain = role train x years <= 2021, not buffer-excluded, minus inner blocks), sensor in "
            "L5/L7/L8/L9, finite log10 label of the target: the Landsat subset of Atlas's cells()['fit'] per target. "
            "Role train and date <= 2023-12-31 (O40 Q3) are implied and checked.")
K2_RULE = "AquaCorr rows of dev_v6a, role val, L5/L7/L8/L9, date <= 2023-12-31, in-lake, not buffer-excluded (O24)"

R_MAPPING = {
    "R": "randomForest(formula, data, ntree, mtry = regression default, nodesize = 5, replace = TRUE, sampsize = n)",
    "sklearn": "RandomForestRegressor(n_estimators=ntree, max_features=mtry (int), min_samples_split=nodesize+1, "
               "min_samples_leaf=1, bootstrap=True, max_samples=None, max_depth=None, criterion='squared_error', "
               "random_state=SEED)",
    "nodesize": "R regTree.c: a child node is terminal if numPointsInEachNode <= nthsize (= nodesize), i.e. a node is "
                "split only if it holds more than nodesize points; sklearn splits only if n_node_samples >= "
                "min_samples_split, hence min_samples_split = nodesize + 1. R has no leaf minimum: "
                "min_samples_leaf = 1.",
    "mtry": "R samples mtry variables without replacement at each node (findBestSplit); sklearn integer "
            "max_features likewise.",
    "bootstrap": "R replace = TRUE, sampsize = nrow(x); sklearn bootstrap = True, max_samples = None.",
    "depth": "R nrnodes = 2 * sampsize + 1 (no depth limit); sklearn max_depth = None, max_leaf_nodes = None.",
}
MAPPING_RESIDUALS = (
    "sklearn realises the bootstrap as integer sample weights and counts DISTINCT rows of a node against "
    "min_samples_split; R counts bootstrap draws with multiplicity, so sklearn can leave terminal a node that R "
    "would split (a node of <= 5 distinct rows holding > 5 draws).",
    "When the drawn features are constant in a node, sklearn keeps drawing beyond max_features until a "
    "non-constant feature is found; R counts a constant variable towards mtry and leaves the node terminal if "
    "none of its mtry draws splits.",
    "Random streams and tie-breaking between equal-gain split points differ (R picks among ties at random).",
)
DEVIATIONS = (
    "3x3 station window (median for Hanly, mean for Rubin) instead of the whole-lake polygon (Hanly) or the 1.8-pixel "
    "(54 m) buffer (Rubin)",
    "Hanly ratios are ratios of window medians, not medians of per-pixel ratios (their pixel-wise variant; the paper "
    "found the ratio-of-medians variant weaker)",
    "ACOLITE Rrs-product reflectance (rho scale as stored) instead of USGS Collection-1 surface reflectance",
    "all of L5/L7/L8/L9 at any date rather than Hanly's sensor handoff dates; L9 (OLI-2) treated as OLI",
    "Roy et al. slopes only, as their GEE code effectively applied them (intercepts added to x1e4 integers and "
    "rounded away); no rounding to integer scaled reflectance",
    "same-day pairs only (Hanly: <= 1 day for chl-a, <= 7 days for Secchi; Rubin: +-5 days)",
    "no scene-cloud (CLOUD_COVER < 50) or pixel_qa / CFMASK mask; AquaCorr passed_qc only",
    "our section 4.3 label rules and orbit split v3 fit cell instead of their GRTS 75/25 (Hanly) or 90/10 (Rubin) "
    "splits",
    "scikit-learn RandomForestRegressor instead of R randomForest (mapping and residual differences recorded)",
    "Rubin: median imputation fitted on fit rows in place of na.roughfix; the IQR rule in O40 Q4's reading "
    "(Secchi, m, untransformed; quartiles of the fit rows left after the SWIR2 and red rules, the paper's order, "
    "O43 R2; R quantile type 7)",
    "the published row filters apply to fit rows only (O40 Q2); every validation and Test-L row is predicted",
    "fill-value guard |rho| > 2 -> missing; a Hanly fit row with a missing band median fails '>= 0' and is removed",
    "node-size counting: sklearn counts DISTINCT rows of a node against min_samples_split; R counts bootstrap draws "
    "with multiplicity (O43 item 4)",
    "feature redraw on constant features: sklearn keeps drawing past max_features when the drawn features are "
    "constant in the node; R counts them towards mtry and leaves the node terminal (O43 item 4)",
    "Hanly reads dev_v6a acq.parquet medians (the AquaCorr window median as stored, rho); Rubin reads the window "
    "means of the pinned Test-free, test-role-free copy; no D3 fit opens the raw AquaCorr table (O43 item 3); acq "
    "stores the medians as float32, a relative rounding of about 1e-7 that changes no filter count (review Addendum 1)",
    "Rubin's SWIR2 rule (rho > 0.025) screened haze and glare in LEDAPS/LaSRC surface reflectance; here it acts on "
    "ACOLITE rho, whose SWIR2 carries a different aerosol and glint handling, so it removes a large and different "
    "subset: 29,615 of 97,692 fit rows (30%) in the 2026-12-14 dry run; the share per sensor is in every fit record; "
    "K2 and Test-L rows are predicted and scored regardless (O40 Q2; review F-3)",
    "Hanly bounded each chl-a SAMPLE to 0-800 ug/L before the daily median (lagos_us_matchup.R line 46), then "
    "required median_chl > 0; our labels are section 4.3 daily medians, so the bound applies to the label: "
    "0 < chl-a <= 800 (34 fit rows in the dry run; review F-6, next to the label-rule deviation)",
)


class D3Error(RuntimeError):
    pass


class TestLRefusal(D3Error):
    __test__ = False


class ModelShaError(D3Error):
    pass


class RawTableRefusal(D3Error):
    pass


# --------------------------------------------------------------------------------------------------- helpers
def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def check_pair(paper: str, target: str) -> None:
    if (paper, target) not in PAIRS:
        raise D3Error(f"({paper}, {target}) is not a D3 comparator; allowed: {PAIRS}")


def band_nm(sensor: str) -> dict:
    """{band: AquaCorr nominal nm} of a Landsat sensor, from ``srf.AQUACORR_BANDS`` without the coastal band."""
    if sensor not in LANDSAT:
        raise D3Error(f"sensor {sensor!r} is not Landsat L5/L7/L8/L9")
    nm = tuple(n for n in SRF.AQUACORR_BANDS[sensor] if n != COASTAL_NM)
    if len(nm) != len(BANDS6):
        raise D3Error(f"{sensor}: {len(nm)} non-coastal AquaCorr bands, expected 6")
    out = dict(zip(BANDS6, nm))
    for b, n in out.items():
        lo, hi = BAND_RANGES[b]
        if not lo <= n <= hi:
            raise D3Error(f"{sensor} {b}: {n} nm outside {lo}-{hi} nm")
    return out


def columns(paper: str, sensors=LANDSAT) -> list[str]:
    """AquaCorr band columns a paper reads, over ``sensors``."""
    out = []
    for s in sensors:
        nm = band_nm(s)
        for b in READ_BANDS[paper]:
            c = f"rrs_{nm[b]}_{STAT[paper]}"
            if c not in out:
                out.append(c)
    return out


def labelled(rows: pd.DataFrame, target: str) -> np.ndarray:
    """Rows with a finite log10 label (Atlas's ``y_log`` finite)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.isfinite(np.log10(rows[target].to_numpy(float)))


def fit_cell(rows: pd.DataFrame, target: str) -> np.ndarray:
    """O40 Q3: the Landsat subset of Atlas's fit rows for ``target`` (:data:`FIT_RULE`)."""
    fit, _inner = F1.fit_and_inner(rows, "base")
    m = fit & rows.sensor.astype(str).isin(LANDSAT).to_numpy() & labelled(rows, target)
    implied = (rows.role.astype(str) == "train").to_numpy() & (pd.to_datetime(rows.date) <= K2_END).to_numpy()
    if (m & ~implied).any():
        raise D3Error(f"{int((m & ~implied).sum())} fit rows are not role train or are dated after 2023 (O40 Q3)")
    return m


def k2_cell(rows: pd.DataFrame) -> np.ndarray:
    """O24 K2 Landsat validation cell (:data:`K2_RULE`); the same rule as the K2 script's ``landsat_cell``."""
    return (rows.sensor.astype(str).isin(LANDSAT).to_numpy() & (rows.role.astype(str) == "val").to_numpy()
            & (pd.to_datetime(rows.date) <= K2_END).to_numpy() & rows.in_lake.to_numpy(bool)
            & ~rows.buffer_excluded.to_numpy(bool))


# ---------------------------------------------------------------------------------------------------- reader
def load_testl_ids(path=TESTL_IDS, sha256: str = TESTL_SHA256) -> np.ndarray:
    path = Path(path)
    if sha_file(path) != sha256:
        raise D3Error(f"{path}: sha256 differs from the Test-L lock ({sha256[:12]})")
    return np.array([int(x) for x in path.read_text().split()], np.int64)


def refuse_raw(path) -> Path:
    """O43 item 3: no D3 reader opens the raw AquaCorr table."""
    path = Path(path)
    if path.name == RAW_NAME:
        raise RawTableRefusal(f"{path}: the raw AquaCorr table is never opened by a D3 fit (O43 item 3)")
    return path


def hanly_frame(acq: pd.DataFrame, ids) -> pd.DataFrame:
    """``matchup_id``, ``sensor`` and ``rrs_<nm>_median`` of exactly ``ids`` from dev_v6a's ``acq.parquet``
    (slots ``med_k`` at wavelength ``nm_k``; the AquaCorr window median as stored, ρ). Every id must have its
    acquisition in acq; a band whose slot is absent is NaN."""
    ids = np.asarray(ids, np.int64)
    if pd.Index(ids).duplicated().any():
        raise D3Error("duplicated ids requested")
    if acq.matchup_id.duplicated().any():
        raise D3Error("acq holds a duplicated matchup_id")
    pos = pd.Series(np.arange(len(acq)), index=acq.matchup_id.to_numpy(np.int64))
    miss = ~np.isin(ids, pos.index.to_numpy())
    if miss.any():
        raise D3Error(f"{int(miss.sum())} rows have no acquisition in acq.parquet (e.g. {ids[miss][:3].tolist()})")
    a = acq.iloc[pos.loc[ids].to_numpy()].reset_index(drop=True)
    sensor = a.sensor.astype(str).to_numpy()
    if not np.isin(sensor, LANDSAT).all():
        raise D3Error(f"non-Landsat acquisitions: {sorted(set(sensor) - set(LANDSAT))}")
    nm = np.stack([a[f"nm_{k}"].to_numpy(float) for k in range(N_ACQ_SLOTS)], 1)
    med = np.stack([a[f"med_{k}"].to_numpy(float) for k in range(N_ACQ_SLOTS)], 1)
    out = pd.DataFrame({"matchup_id": ids, "sensor": sensor})
    for c in columns("hanly"):
        out[c] = np.nan
    for s in LANDSAT:
        m = sensor == s
        if not m.any():
            continue
        for b, n in band_nm(s).items():
            hit = nm[m] == n
            if (hit.sum(1) > 1).any():
                raise D3Error(f"{s}: more than one acq slot at {n} nm")
            v = np.full(int(m.sum()), np.nan)
            r, k = np.nonzero(hit)
            v[r] = med[m][r, k]
            out.loc[m, f"rrs_{n}_median"] = v
    return out


def read_rubin_means(ids, *, copy_sha256: str, path=NONTEST_COPY, testl_path=TESTL_IDS,
                     testl_sha256: str = TESTL_SHA256) -> pd.DataFrame:
    """``matchup_id``, ``sensor``, ``role`` and Rubin's ``rrs_<nm>_mean`` columns of exactly ``ids``, from the pinned
    Test-free, test-role-free copy only. Refused before the copy is opened: the raw table's path, any Test-L id;
    then a copy whose sha256 differs from ``copy_sha256`` (the pin)."""
    import pyarrow as pa
    import pyarrow.dataset as ds

    path = refuse_raw(path)
    ids = np.unique(np.asarray(ids, np.int64))
    if ids.size == 0:
        raise D3Error("no ids requested")
    bad = np.intersect1d(ids, load_testl_ids(testl_path, testl_sha256))
    if bad.size:
        raise TestLRefusal(f"{bad.size} requested ids are Test-L ids (e.g. {bad[:3].tolist()}); a D3 fit or "
                           "validation score never reads a Test-L row")
    if not copy_sha256 or sha_file(path) != copy_sha256:
        raise D3Error(f"{path}: sha256 differs from the pinned non-test copy ({str(copy_sha256)[:12]})")
    cols = ["matchup_id", "sensor", "role", *columns("rubin")]
    df = ds.dataset(str(path), format="parquet").to_table(
        columns=cols, filter=ds.field("matchup_id").isin(pa.array(ids, pa.int64()))).to_pandas()
    got = df.matchup_id.to_numpy(np.int64)
    if len(got) != len(ids) or not np.array_equal(np.sort(got), ids):
        raise D3Error(f"the copy returned {len(got)} rows for {len(ids)} ids (missing or duplicated matchup_id)")
    if (df.role.astype(str) == "test").any():
        raise D3Error("the non-test copy holds a test-role row")
    return df.sort_values("matchup_id", kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------- design
@dataclass
class Design:
    """Predictors before imputation (NaN = missing) and the per-row flags the counts are made from."""
    paper: str
    X: pd.DataFrame                       # FEATURES[paper], NaN where missing
    bands: pd.DataFrame                   # READ_BANDS[paper] after the fill guard (and Roy for Hanly)
    flags: dict = field(default_factory=dict)   # name -> bool [n, k] with labels flag_cols[name]
    flag_cols: dict = field(default_factory=dict)
    sensor: np.ndarray | None = None            # [n] sensor of each row

    def counts(self, mask=None) -> dict:
        m = np.ones(len(self.X), bool) if mask is None else np.asarray(mask, bool)
        out = {"n_rows": int(m.sum())}
        for name, f in self.flags.items():
            per = f[m].sum(0)
            out[name] = {"total": int(per.sum()), **{c: int(v) for c, v in zip(self.flag_cols[name], per)}}
        nan = self.X.to_numpy(float)[m]
        out["nan_cells"] = {"total": int(np.isnan(nan).sum()),
                            **{c: int(v) for c, v in zip(self.X.columns, np.isnan(nan).sum(0))}}
        return out


def design(paper: str, df: pd.DataFrame) -> Design:
    """Hanly or Rubin predictors from AquaCorr band columns (``sensor`` + ``rrs_<nm>_<stat>``)."""
    if paper not in PAPERS:
        raise D3Error(f"unknown paper {paper!r}")
    sensor = df.sensor.astype(str).to_numpy()
    if not np.isin(sensor, LANDSAT).all():
        raise D3Error(f"non-Landsat sensors: {sorted(set(sensor) - set(LANDSAT))}")
    n = len(df)
    bands, fill, miss = {}, [], []
    for b in READ_BANDS[paper]:
        v = np.full(n, np.nan)
        for s in LANDSAT:
            m = sensor == s
            if m.any():
                c = f"rrs_{band_nm(s)[b]}_{STAT[paper]}"
                if c not in df.columns:
                    raise D3Error(f"column {c} ({s} {b}) is missing")
                v[m] = pd.to_numeric(df[c], errors="raise").to_numpy(float)[m]
        f = np.isfinite(v) & (np.abs(v) > RHO_MAX)
        v[f | ~np.isfinite(v)] = np.nan
        if paper == "hanly":
            v = np.where(np.isin(sensor, TM_ETM), v * ROY_SLOPES[b], v)
        bands[b] = v
        fill.append(f)
        miss.append(np.isnan(v))
    B = pd.DataFrame(bands, index=df.index)
    flags = {"fill_value": np.stack(fill, 1), "band_missing": np.stack(miss, 1)}
    cols = {"fill_value": list(READ_BANDS[paper]), "band_missing": list(READ_BANDS[paper])}
    if paper == "hanly":
        X = {f"{b}median": bands[b] for b in HANLY_BANDS}
        den_le0, inp_miss = [], []
        for a, b in HANLY_RATIOS:
            num, den = bands[a], bands[b]
            ok = np.isfinite(num) & np.isfinite(den) & (den > 0)
            r = np.full(n, np.nan)
            with np.errstate(over="ignore"):
                r[ok] = num[ok] / den[ok]
            r[~np.isfinite(r)] = np.nan
            dle0 = np.isfinite(den) & (den <= 0)
            den_le0.append(dle0)
            inp_miss.append(np.isnan(r) & ~dle0)
            X[f"{a}div{b}median"] = r
        X = pd.DataFrame(X, index=df.index)[list(HANLY_FEATURES)]
        rc = [f"{a}div{b}median" for a, b in HANLY_RATIOS]
        flags.update(ratio_den_le0=np.stack(den_le0, 1), ratio_nan_other=np.stack(inp_miss, 1))
        cols.update(ratio_den_le0=rc, ratio_nan_other=rc)
    else:
        X = pd.DataFrame({f: bands[b] for f, b in zip(RUBIN_FEATURES, RUBIN_BANDS)}, index=df.index)
    return Design(paper, X, B, flags, cols, sensor)


# --------------------------------------------------------------------------------------------- fit filters
def iqr_bounds(y) -> tuple[float, float, float, float]:
    """(Q1, Q3, lower, upper) with R's default quantile (type 7 = numpy 'linear')."""
    y = np.asarray(y, float)
    q1, q3 = (float(v) for v in np.quantile(y, [0.25, 0.75], method="linear"))
    iqr = q3 - q1
    return q1, q3, q1 - RUBIN_IQR_K * iqr, q3 + RUBIN_IQR_K * iqr


def fit_filters(paper: str, target: str, d: Design, y) -> tuple[np.ndarray, list[dict]]:
    """Keep mask over FIT rows and one record per rule (each rule is a row-wise mask; their AND is kept).

    Only ever called on fit rows (O40 Q2)."""
    check_pair(paper, target)
    y = np.asarray(y, float)
    if len(y) != len(d.X):
        raise D3Error("labels and predictors differ in length")
    if not np.isfinite(y).all():
        raise D3Error("a fit row has no finite label")
    rules: list[tuple[str, np.ndarray, dict]] = []
    if paper == "hanly":
        if target == "chla":
            rules.append(("label: 0 < chl-a <= 800 ug/L", (y > 0) & (y <= CHLA_MAX), {}))
        else:
            rules.append(("label: Secchi > 0", y > 0, {}))
        B = d.bands[list(BANDS6)].to_numpy(float)
        neg = (np.isfinite(B) & (B < 0)).any(1)
        miss = np.isnan(B).any(1)
        rules.append(("six band medians >= 0 (negative)", ~neg, {}))
        rules.append(("six band medians >= 0 (missing band median)", ~miss, {}))
    else:
        sw = d.bands["SWIR2"].to_numpy(float)
        red = d.bands["Red"].to_numpy(float)
        ok_sw = ~(np.isfinite(sw) & (sw > RUBIN_SWIR2_RHO_MAX))
        ok_red = np.isfinite(red) & (red >= RUBIN_RED_RHO_MIN)
        q1, q3, lo, hi = iqr_bounds(y[ok_sw & ok_red])          # O43 R2: quartiles after the SWIR2 and red rules
        rules.append(("SWIR2 window mean rho > 0.025 removed", ok_sw,
                      {"threshold_rho": RUBIN_SWIR2_RHO_MAX, "threshold_rrs_sr-1": RUBIN_RRS_EQUIV["swir2_max_sr-1"]}))
        rules.append(("red window mean rho < 0.0003 removed (filter(B3 >= 3): missing red removed)", ok_red,
                      {"threshold_rho": RUBIN_RED_RHO_MIN, "threshold_rrs_sr-1": RUBIN_RRS_EQUIV["red_min_sr-1"],
                       "n_missing_red": int((~np.isfinite(red)).sum())}))
        rules.append(("IQR: Secchi outside [Q1 - 1.5 IQR, Q3 + 1.5 IQR] of the fit rows left after the SWIR2 and red "
                      "rules removed (O40 Q4, O43 R2)", (y >= lo) & (y <= hi),
                      {"q1": q1, "q3": q3, "lower": lo, "upper": hi, "n_quartile_rows": int((ok_sw & ok_red).sum())}))
    keep = np.ones(len(y), bool)
    steps = []
    sens = np.asarray(d.sensor).astype(str) if d.sensor is not None else np.full(len(y), "?")
    for name, ok, extra in rules:
        by = {}
        for s in sorted(set(sens)):
            m = sens == s
            by[s] = {"n": int(m.sum()), "n_fail_alone": int((m & ~ok).sum()),
                     "share_fail_alone": float((m & ~ok).sum() / max(int(m.sum()), 1))}
        steps.append({"rule": name, "n_fail_alone": int((~ok).sum()),
                      "share_fail_alone": float((~ok).sum() / max(len(y), 1)), "n_before": int(keep.sum()),
                      "n_removed": int((keep & ~ok).sum()), "by_sensor": by, **extra})
        keep &= ok
        steps[-1]["n_after"] = int(keep.sum())
    return keep, steps


# ---------------------------------------------------------------------------------------- imputation / RF
def fit_medians(X: pd.DataFrame) -> dict:
    """Column medians over the fitted rows, NaN ignored (``na.roughfix``'s numeric rule)."""
    med = {}
    for c in X.columns:
        v = X[c].to_numpy(float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            raise D3Error(f"predictor {c} has no finite value on the fit rows")
        med[c] = float(np.median(v))
    return med


def impute(X: pd.DataFrame, medians: dict) -> tuple[np.ndarray, dict]:
    if list(X.columns) != list(medians):
        raise D3Error("predictor columns differ from the frozen medians")
    A = X.to_numpy(float).copy()
    nan = np.isnan(A)
    for j, c in enumerate(X.columns):
        A[nan[:, j], j] = medians[c]
    if not np.isfinite(A).all():
        raise D3Error("non-finite predictor after imputation")
    return A, {"total": int(nan.sum()), **{c: int(v) for c, v in zip(X.columns, nan.sum(0))}}


def make_rf(paper: str, seed: int = SEED):
    """The R-to-sklearn mapping (module docstring)."""
    from sklearn.ensemble import RandomForestRegressor

    r = RF_RECIPE[paper]
    return RandomForestRegressor(n_estimators=r["ntree"], criterion="squared_error", max_depth=None,
                                 min_samples_split=r["nodesize"] + 1, min_samples_leaf=1,
                                 min_weight_fraction_leaf=0.0, max_features=int(r["mtry"]), max_leaf_nodes=None,
                                 min_impurity_decrease=0.0, bootstrap=True, oob_score=False, n_jobs=N_JOBS,
                                 random_state=int(seed), max_samples=None)


def to_response(target_pair: tuple, y) -> np.ndarray:
    y = np.asarray(y, float)
    return np.log10(y) if TRANSFORM[target_pair] == "log10" else y


def from_response(target_pair: tuple, p) -> np.ndarray:
    p = np.asarray(p, float)
    return 10.0 ** p if TRANSFORM[target_pair] == "log10" else p


def fit(paper: str, target: str, feats: pd.DataFrame, y, *, seed: int = SEED) -> tuple[dict, dict]:
    """Fit one RF on the fit rows ``feats`` / ``y`` (labels in natural units). Returns (payload, info)."""
    import sklearn

    check_pair(paper, target)
    y = np.asarray(y, float)
    d = design(paper, feats)
    keep, steps = fit_filters(paper, target, d, y)
    if keep.sum() < 2 * (RF_RECIPE[paper]["nodesize"] + 1):
        raise D3Error(f"{int(keep.sum())} fit rows left after the filters")
    Xk = d.X[keep]
    med = fit_medians(Xk)
    A, n_imp = impute(Xk, med)
    rf = make_rf(paper, seed).fit(A, to_response((paper, target), y[keep]))
    rf.set_params(n_jobs=1)               # prediction: one thread, so tree outputs are summed in a fixed order
    payload = {"format": FORMAT, "paper": paper, "target": target, "model_name": MODEL_NAMES[paper],
               "claim_name": CLAIM_NAMES[paper], "features": list(FEATURES[paper]), "medians": med,
               "transform": TRANSFORM[(paper, target)], "stat": STAT[paper],
               "roy_slopes": dict(ROY_SLOPES) if paper == "hanly" else None,
               "band_nm": {s: band_nm(s) for s in LANDSAT}, "rho_max": RHO_MAX, "seed": int(seed),
               "sklearn_version": sklearn.__version__, "rf": rf}
    info = {"n_fit_rows_before_filters": int(len(y)), "n_fit_rows": int(keep.sum()), "filters": steps,
            "design_counts": {"fit_before_filters": d.counts(), "fit": d.counts(keep)},
            "imputed_cells": {"fit": n_imp}, "keep": keep}
    return payload, info


# ----------------------------------------------------------------------------------------- save / predict
def write_once(p: Path, data: bytes) -> None:
    fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)


def save_model(payload: dict, out_dir) -> str:
    """joblib dump to ``out_dir/model.joblib`` (refuses to overwrite); returns its sha256."""
    import io

    import joblib

    buf = io.BytesIO()
    joblib.dump(payload, buf)
    p = Path(out_dir) / MODEL_FILE
    write_once(p, buf.getvalue())
    return sha_file(p)


def predict_payload(payload: dict, features_df: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Predictions (natural units) of a loaded payload; the frozen preprocessing is checked against this module."""
    paper, target = payload["paper"], payload["target"]
    check_pair(paper, target)
    if payload.get("format") != FORMAT:
        raise D3Error(f"model format {payload.get('format')!r} is not {FORMAT}")
    frozen = {"features": list(FEATURES[paper]), "transform": TRANSFORM[(paper, target)], "stat": STAT[paper],
              "roy_slopes": dict(ROY_SLOPES) if paper == "hanly" else None,
              "band_nm": {s: band_nm(s) for s in LANDSAT}, "rho_max": RHO_MAX}
    for k, v in frozen.items():
        if payload[k] != v:
            raise D3Error(f"the model's frozen {k} differs from this module's: preprocessing changed since the fit")
    d = design(paper, features_df)
    A, n_imp = impute(d.X, payload["medians"])
    rf = payload["rf"]
    if rf.n_jobs != 1:
        raise D3Error("the saved RF must predict with n_jobs=1 (deterministic summation order)")
    p = from_response((paper, target), rf.predict(A))
    if not np.isfinite(p).all():
        raise D3Error("non-finite prediction")
    return p, {"design_counts": d.counts(), "imputed_cells": n_imp}


def predict(model_dir, features_df: pd.DataFrame, *, expected_sha256: str | None = None,
            return_info: bool = False):
    """Predictions in natural units (chl-a ug/L, Secchi m) for ``features_df`` (``sensor`` + the paper's
    ``rrs_<nm>_<stat>`` columns).

    The model file's sha256 must equal the record's ``model_sha256`` and, when given, ``expected_sha256`` (the
    registry row's). Preprocessing is the fit's: Roy slopes (Hanly), ratios, imputation with the frozen fit-row
    medians, and the log10 back-transform for Hanly chl-a."""
    import joblib

    d = Path(model_dir)
    rec = json.loads((d / RECORD_FILE).read_text())
    sha = sha_file(d / MODEL_FILE)
    if sha != rec.get("model_sha256"):
        raise ModelShaError(f"{d / MODEL_FILE}: sha256 {sha[:12]} differs from the record's model_sha256")
    if expected_sha256 is not None and sha != expected_sha256:
        raise ModelShaError(f"{d / MODEL_FILE}: sha256 {sha[:12]} differs from the expected {expected_sha256[:12]}")
    payload = joblib.load(d / MODEL_FILE)
    if (payload["paper"], payload["target"]) != (rec.get("paper"), rec.get("target")):
        raise D3Error("the model and its record name different (paper, target)")
    p, info = predict_payload(payload, features_df)
    return (p, info) if return_info else p


def mdsa(pred, y) -> float:
    """MdSA (%) of natural-unit predictions against natural-unit labels (``orbit.evaluate.mdsa_log10``)."""
    pred, y = np.asarray(pred, float), np.asarray(y, float)
    if (pred <= 0).any() or (y <= 0).any():
        raise D3Error("MdSA needs positive predictions and labels")
    return E.mdsa_log10(np.log10(pred) - np.log10(y))
