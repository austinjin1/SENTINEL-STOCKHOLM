# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Tests of the D3 RFs (sentinel/models/orbit_v3/d3rf.py, scripts/train/orbitv3_d3rf.py; lead ruling O40).
Synthetic data only. No test reads a label or a band value of the real tables, and none writes the real registry."""

import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentinel.models.orbit import evaluate as E
from sentinel.models.orbit import features as F1
from sentinel.models.orbit_v3 import d3rf as D3

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("orbitv3_d3rf_script", REPO / "scripts/train/orbitv3_d3rf.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
cspec = importlib.util.spec_from_file_location("orbitv3_nontest_copy_script",
                                               REPO / "scripts/data/orbitv3_aquacorr_landsat_nontest.py")
C = importlib.util.module_from_spec(cspec)
cspec.loader.exec_module(C)

# their formula, lagos_us_tt_full_compare.R lines 109-112 (chl-a; the Secchi formula has the same right-hand side)
HANLY_FORMULA_RHS = (
    "Redmedian + Bluemedian + Greenmedian +  SWIR1median + SWIR2median + NIRmedian + BluedivGreenmedian + "
    "BluedivNIRmedian + BluedivRedmedian + BluedivSWIR1median + BluedivSWIR2median + GreendivNIRmedian + "
    "GreendivRedmedian + GreendivSWIR1median + GreendivSWIR2median + NIRdivSWIR1median + NIRdivSWIR2median + "
    "ReddivNIRmedian + ReddivSWIR1median + ReddivSWIR2median + SWIR1divSWIR2median")


def _feats(n=300, sensors=D3.LANDSAT, seed=0, lo=0.002, hi=0.05):
    """Synthetic AquaCorr rows: every Landsat band column, median and mean."""
    r = np.random.default_rng(seed)
    sens = np.array(sensors)[r.integers(0, len(sensors), n)]
    df = pd.DataFrame({"matchup_id": np.arange(10_000, 10_000 + n, dtype=np.int64), "sensor": sens})
    for s in D3.LANDSAT:
        for nm in D3.band_nm(s).values():
            for st in ("median", "mean"):
                c = f"rrs_{nm}_{st}"
                if c not in df:
                    df[c] = r.uniform(lo, hi, n)
    return df


def _set_band(df, i, band, value, stat):
    s = df.sensor.iloc[i]
    df.loc[df.index[i], f"rrs_{D3.band_nm(s)[band]}_{stat}"] = value


def _y(df, paper, target, seed=1):
    d = D3.design(paper, df)
    g = np.maximum(d.bands["Green"].to_numpy() / d.bands["Red"].to_numpy(), 1e-3)
    r = np.random.default_rng(seed)
    if target == "chla":
        return 10 ** np.clip(1.0 + 0.8 * np.log(g) + r.normal(0, 0.05, len(df)), -1, 2.5)
    return np.clip(1.5 + 2.0 * np.log(g) + r.normal(0, 0.1, len(df)), 0.1, 12.0)


def _save(payload, d: Path):
    d.mkdir(parents=True)
    sha = D3.save_model(payload, d)
    (d / D3.RECORD_FILE).write_text(json.dumps({"paper": payload["paper"], "target": payload["target"],
                                                 "model_sha256": sha}))
    return sha


# ------------------------------------------------------------------------------------------------- mapping
def test_r_to_sklearn_mapping_parameters():
    assert D3.RF_RECIPE["hanly"] == {"ntree": 500, "mtry": 7, "nodesize": 5, "replace": True}
    assert D3.RF_RECIPE["rubin"] == {"ntree": 128, "mtry": 1, "nodesize": 5, "replace": True}
    # randomForest's regression defaults: mtry = max(floor(p / 3), 1), nodesize = 5
    assert D3.RF_RECIPE["hanly"]["mtry"] == max(len(D3.HANLY_FEATURES) // 3, 1) == 7
    assert D3.RF_RECIPE["rubin"]["mtry"] == max(len(D3.RUBIN_FEATURES) // 3, 1) == 1
    for paper in D3.PAPERS:
        p = D3.make_rf(paper, seed=11).get_params()
        r = D3.RF_RECIPE[paper]
        assert p["n_estimators"] == r["ntree"]
        assert p["max_features"] == r["mtry"] and isinstance(p["max_features"], int)
        assert p["min_samples_split"] == r["nodesize"] + 1 == 6
        assert p["min_samples_leaf"] == 1 and p["min_weight_fraction_leaf"] == 0.0
        assert p["bootstrap"] is True and p["max_samples"] is None and p["max_depth"] is None
        assert p["max_leaf_nodes"] is None and p["min_impurity_decrease"] == 0.0 and p["ccp_alpha"] == 0.0
        assert p["criterion"] == "squared_error" and p["random_state"] == 11 and p["oob_score"] is False
    assert D3.make_rf("hanly").get_params()["random_state"] == D3.SEED
    assert "nodesize" in D3.R_MAPPING and "nthsize" in D3.R_MAPPING["nodesize"]


def test_pairs_names_and_transforms():
    assert D3.PAIRS == (("hanly", "chla"), ("hanly", "secchi"), ("rubin", "secchi"))
    assert D3.MODEL_NAMES == {"hanly": "rf_after_hanly2025", "rubin": "rf_after_rubin2021"}
    assert D3.TRANSFORM == {("hanly", "chla"): "log10", ("hanly", "secchi"): "identity",
                            ("rubin", "secchi"): "identity"}
    assert all("re-implemented after" in v for v in D3.CLAIM_NAMES.values())
    assert len(D3.DEVIATIONS) >= 11


def test_constants_agree_with_the_project():
    from sentinel.models.orbit_v3 import atlas_data as AD
    from sentinel.models.orbit_v3 import devv6a as V
    assert D3.RHO_MAX == AD.RHO_MAX
    assert C.AQUACORR == V.AQUACORR and D3.TESTL_IDS == V.TESTL_IDS and D3.RAW_NAME == V.AQUACORR.name
    assert not hasattr(D3, "AQUACORR") and not hasattr(D3, "read_predictors")
    assert D3.LANDSAT == AD.LANDSAT


# --------------------------------------------------------------------------------------------- bands / Roy
def test_band_map_drops_coastal_and_uses_483_482_blue():
    assert D3.band_nm("L8")["Blue"] == 483 and D3.band_nm("L9")["Blue"] == 482
    assert D3.band_nm("L5") == dict(zip(D3.BANDS6, (486, 571, 660, 839, 1678, 2217)))
    assert D3.band_nm("L7") == dict(zip(D3.BANDS6, (479, 561, 661, 835, 1650, 2208)))
    for s in ("L8", "L9"):
        assert 443 not in D3.band_nm(s).values()
        assert all("rrs_443" not in c for c in D3.columns("hanly", (s,)) + D3.columns("rubin", (s,)))
    with pytest.raises(D3.D3Error):
        D3.band_nm("S2A")
    assert set(D3.columns("rubin")) == {f"rrs_{D3.band_nm(s)[b]}_mean" for s in D3.LANDSAT
                                        for b in ("Blue", "Green", "Red", "NIR", "SWIR2")}


def test_roy_slopes_per_sensor():
    assert D3.ROY_SLOPES == {"Blue": 0.8474, "Green": 0.8483, "Red": 0.9047, "NIR": 0.8462, "SWIR1": 0.8937,
                             "SWIR2": 0.9071}
    df = _feats(4, seed=3)
    df["sensor"] = ["L5", "L7", "L8", "L9"]
    for i in range(4):
        for k, b in enumerate(D3.BANDS6):
            _set_band(df, i, b, 0.01 * (k + 1), "median")
            _set_band(df, i, b, 0.01 * (k + 1), "mean")
    h = D3.design("hanly", df)
    for k, b in enumerate(D3.BANDS6):
        v = h.bands[b].to_numpy()
        assert v[0] == pytest.approx(0.01 * (k + 1) * D3.ROY_SLOPES[b])        # L5: TM -> OLI
        assert v[1] == pytest.approx(0.01 * (k + 1) * D3.ROY_SLOPES[b])        # L7: ETM+ -> OLI
        assert v[2] == 0.01 * (k + 1) and v[3] == 0.01 * (k + 1)              # L8 OLI, L9 treated as OLI
    # ratios are of the harmonised bands (etmToOli precedes calcNbr in their GEE code)
    assert h.X["BluedivGreenmedian"].iloc[0] == pytest.approx(
        (0.01 * D3.ROY_SLOPES["Blue"]) / (0.02 * D3.ROY_SLOPES["Green"]))
    r = D3.design("rubin", df)                                                  # Rubin: no harmonisation
    for f, b in zip(D3.RUBIN_FEATURES, D3.RUBIN_BANDS):
        assert np.allclose(r.X[f].to_numpy(), 0.01 * (D3.BANDS6.index(b) + 1))


def test_design_reads_the_stat_of_each_paper():
    df = _feats(2, sensors=("L8",), seed=4)
    _set_band(df, 0, "Red", 0.123, "median")
    _set_band(df, 0, "Red", 0.456, "mean")
    assert D3.design("hanly", df).X["Redmedian"].iloc[0] == 0.123
    assert D3.design("rubin", df).X["B3"].iloc[0] == 0.456


# ---------------------------------------------------------------------------------------------------- ratios
def test_ratio_set_and_orientation():
    names = tuple(x.strip() for x in HANLY_FORMULA_RHS.split("+"))
    assert D3.HANLY_FEATURES == names and len(names) == 21
    assert {frozenset(p) for p in D3.HANLY_RATIOS} == {frozenset(p) for p in itertools.combinations(D3.BANDS6, 2)}
    assert len(D3.HANLY_RATIOS) == 15
    # orientation of their GEE calcNbr functions (numerator, denominator) and of the formula names
    gee = {("Blue", "Green"), ("Blue", "Red"), ("Blue", "NIR"), ("Blue", "SWIR1"), ("Blue", "SWIR2"), ("Green", "Red"),
           ("Green", "NIR"), ("Green", "SWIR1"), ("Green", "SWIR2"), ("Red", "NIR"), ("Red", "SWIR1"),
           ("Red", "SWIR2"), ("NIR", "SWIR1"), ("NIR", "SWIR2"), ("SWIR1", "SWIR2")}
    assert set(D3.HANLY_RATIOS) == gee
    assert tuple(f"{a}div{b}median" for a, b in D3.HANLY_RATIOS) == names[6:]
    assert ("Green", "Red") in D3.HANLY_RATIOS and ("Red", "Green") not in D3.HANLY_RATIOS
    assert ("Red", "NIR") in D3.HANLY_RATIOS and ("NIR", "Red") not in D3.HANLY_RATIOS
    df = _feats(1, sensors=("L8",), seed=5)
    vals = dict(zip(D3.BANDS6, (0.02, 0.03, 0.05, 0.07, 0.011, 0.013)))
    for b, v in vals.items():
        _set_band(df, 0, b, v, "median")
    X = D3.design("hanly", df).X
    assert list(X.columns) == list(D3.HANLY_FEATURES)
    for a, b in D3.HANLY_RATIOS:
        assert X[f"{a}div{b}median"].iloc[0] == pytest.approx(vals[a] / vals[b])
    for b in D3.BANDS6:
        assert X[f"{b}median"].iloc[0] == vals[b]


def test_nan_ratio_rule_and_counts():
    df = _feats(6, sensors=("L8",), seed=6)
    _set_band(df, 0, "Green", 0.0, "median")         # denominator 0
    _set_band(df, 1, "Green", -0.001, "median")      # denominator < 0
    _set_band(df, 2, "Green", np.nan, "median")      # denominator missing
    _set_band(df, 3, "SWIR2", 5.0, "median")         # fill value (|rho| > 2) -> missing
    d = D3.design("hanly", df)
    r = d.X["BluedivGreenmedian"].to_numpy()
    assert np.isnan(r[:3]).all() and np.isfinite(r[4:]).all()
    c = d.counts()
    # Green is the denominator of 3 ratios (Blue/Green) ... and numerator of 4; rows 0-1 give den <= 0 once each
    assert c["ratio_den_le0"]["BluedivGreenmedian"] == 2
    assert c["ratio_den_le0"]["total"] == 2
    assert c["ratio_nan_other"]["BluedivGreenmedian"] == 1                       # row 2
    # row 2's missing Green also blanks the 4 ratios where Green is the numerator; row 3's SWIR2 blanks 5 ratios
    assert c["ratio_nan_other"]["total"] == 1 + 4 + 5
    assert c["fill_value"]["SWIR2"] == 1 and c["band_missing"]["SWIR2"] == 1 and c["band_missing"]["Green"] == 1
    assert c["nan_cells"]["Greenmedian"] == 1 and c["nan_cells"]["SWIR2median"] == 1
    assert d.counts(np.array([True, False, False, False, False, False]))["ratio_den_le0"]["total"] == 1
    # NaN ratios take the fit-row median: impute with frozen medians
    med = D3.fit_medians(d.X.iloc[4:])
    A, n = D3.impute(d.X, med)
    j = list(D3.HANLY_FEATURES).index("BluedivGreenmedian")
    assert A[0, j] == A[1, j] == A[2, j] == med["BluedivGreenmedian"]
    assert n["BluedivGreenmedian"] == 3 and np.isfinite(A).all()


def test_imputation_medians_are_fitted_on_the_kept_fit_rows():
    df = _feats(200, sensors=("L8",), seed=25)
    for i in range(0, 200, 2):                      # every other row fails the negative-median rule ...
        _set_band(df, i, "NIR", -0.001, "median")
        _set_band(df, i, "Red", 0.9, "median")      # ... and carries an extreme red value
    payload, info = D3.fit("hanly", "chla", df, _y(df, "hanly", "chla"), seed=8)
    kept = D3.design("hanly", df).X[info["keep"]]
    assert info["n_fit_rows"] == 100
    assert payload["medians"] == D3.fit_medians(kept)
    assert payload["medians"]["Redmedian"] < 0.9


def test_fit_records_nan_ratio_counts_per_split():
    df = _feats(200, seed=7)
    _set_band(df, 5, "Green", 0.0, "median")        # passes ">= 0": its ratio over Green is NaN -> fit median
    y = _y(df, "hanly", "chla")
    payload, info = D3.fit("hanly", "chla", df, y, seed=1)
    assert info["design_counts"]["fit"]["ratio_den_le0"]["total"] == 1
    assert info["design_counts"]["fit_before_filters"]["n_rows"] == 200
    assert info["imputed_cells"]["fit"]["BluedivGreenmedian"] == 1
    v = D3.design("hanly", df).X["BluedivGreenmedian"].to_numpy()
    assert payload["medians"]["BluedivGreenmedian"] == float(np.median(v[np.isfinite(v)]))


# --------------------------------------------------------------------------------------------------- filters
def test_hanly_filters_are_their_rules():
    df = _feats(10, sensors=("L8",), seed=8)
    y = np.full(10, 5.0)
    y[0], y[1], y[2] = 800.0, 800.5, 0.0
    _set_band(df, 3, "NIR", -0.0001, "median")
    _set_band(df, 4, "SWIR1", np.nan, "median")
    _set_band(df, 5, "Red", 0.0, "median")           # zero passes ">= 0"
    d = D3.design("hanly", df)
    keep, steps = D3.fit_filters("hanly", "chla", d, y)
    assert keep.tolist() == [True, False, False, False, False, True, True, True, True, True]
    assert [s["n_removed"] for s in steps] == [2, 1, 1]
    keep_s, _ = D3.fit_filters("hanly", "secchi", d, y)
    assert keep_s.tolist() == [True, True, False, False, False, True, True, True, True, True]


def test_filters_apply_to_fit_rows_only_and_failing_validation_rows_are_scored(tmp_path):
    fit_df = _feats(250, seed=9)
    y = _y(fit_df, "hanly", "chla")
    payload, _ = D3.fit("hanly", "chla", fit_df, y, seed=2)
    _save(payload, tmp_path / "h")
    val = _feats(4, sensors=("L7",), seed=10)
    _set_band(val, 0, "Red", -0.01, "median")       # would fail the negative-median rule
    _set_band(val, 1, "Green", 0.0, "median")       # zero denominator
    _set_band(val, 2, "NIR", np.nan, "median")      # missing
    p = D3.predict(tmp_path / "h", val)
    assert p.shape == (4,) and np.isfinite(p).all() and (p > 0).all()
    # Rubin: a validation row that fails every Rubin rule is still predicted
    fit_r = _feats(250, seed=11)
    yr = _y(fit_r, "rubin", "secchi")
    pr, info = D3.fit("rubin", "secchi", fit_r, yr, seed=3)
    _save(pr, tmp_path / "r")
    vr = _feats(3, sensors=("L5",), seed=12)
    _set_band(vr, 0, "SWIR2", 0.2, "mean")
    _set_band(vr, 1, "Red", 1e-5, "mean")
    _set_band(vr, 2, "Red", np.nan, "mean")
    q = D3.predict(tmp_path / "r", vr)
    assert q.shape == (3,) and np.isfinite(q).all()
    # and the fit removed rows that fail them
    fit_r2 = fit_r.copy()
    _set_band(fit_r2, 0, "SWIR2", 0.2, "mean")
    _set_band(fit_r2, 1, "Red", 1e-5, "mean")
    _, info2 = D3.fit("rubin", "secchi", fit_r2, yr, seed=3)
    assert not info2["keep"][0] and not info2["keep"][1]
    assert info2["n_fit_rows"] == int((info["keep"] & (np.arange(len(yr)) > 1)).sum())


def test_rubin_thresholds_in_rho_and_missing_red_removed():
    assert D3.RUBIN_SWIR2_RHO_MAX == 0.025 and D3.RUBIN_RED_RHO_MIN == 0.0003
    assert D3.RUBIN_SWIR2_RHO_MAX / np.pi == pytest.approx(D3.RUBIN_RRS_EQUIV["swir2_max_sr-1"], rel=1e-3)
    assert D3.RUBIN_RED_RHO_MIN / np.pi == pytest.approx(D3.RUBIN_RRS_EQUIV["red_min_sr-1"], rel=2e-3)
    df = _feats(8, sensors=("L9",), seed=13, lo=0.002, hi=0.02)
    _set_band(df, 0, "SWIR2", 0.025, "mean")        # not > 0.025: kept
    _set_band(df, 1, "SWIR2", 0.0251, "mean")       # removed
    _set_band(df, 2, "SWIR2", np.nan, "mean")       # not > 0.025: kept
    _set_band(df, 3, "Red", 0.0003, "mean")         # B3 >= 3: kept
    _set_band(df, 4, "Red", 0.000299, "mean")       # removed
    _set_band(df, 5, "Red", np.nan, "mean")         # dplyr filter drops NA: removed
    y = np.full(8, 2.0)
    keep, steps = D3.fit_filters("rubin", "secchi", D3.design("rubin", df), y)
    assert keep.tolist() == [True, False, True, True, False, False, True, True]
    assert steps[1]["n_missing_red"] == 1
    assert steps[0]["n_fail_alone"] == 1 and steps[0]["share_fail_alone"] == pytest.approx(1 / 8)
    assert steps[0]["by_sensor"] == {"L9": {"n": 8, "n_fail_alone": 1, "share_fail_alone": 1 / 8}}
    assert S._disclosures("rubin", steps)["swir2_rule"]["by_sensor"] == {"L9": 1 / 8}
    assert S._disclosures("hanly", steps) == {}
    assert [s["rule"].split(" ")[0] for s in steps] == ["SWIR2", "red", "IQR:"]       # the paper's order (O43 R2)


def test_swir2_share_is_recorded_per_sensor():
    """Review F-3: the SWIR2 rule's share, overall and per sensor, in the filter steps and the record's disclosure."""
    df = _feats(10, sensors=("L5",), seed=32, lo=0.002, hi=0.02)
    df["sensor"] = ["L5"] * 4 + ["L8"] * 6
    for i in (0, 1, 4):
        _set_band(df, i, "SWIR2", 0.05, "mean")
    _, steps = D3.fit_filters("rubin", "secchi", D3.design("rubin", df), np.full(10, 2.0))
    assert steps[0]["n_fail_alone"] == 3 and steps[0]["share_fail_alone"] == pytest.approx(0.3)
    assert steps[0]["by_sensor"] == {"L5": {"n": 4, "n_fail_alone": 2, "share_fail_alone": 0.5},
                                     "L8": {"n": 6, "n_fail_alone": 1, "share_fail_alone": 1 / 6}}
    disc = S._disclosures("rubin", steps)["swir2_rule"]
    assert disc["n_removed"] == 3 and disc["by_sensor"] == {"L5": 0.5, "L8": 1 / 6}
    assert any("ACOLITE" in x and "29,615 of 97,692" in x for x in D3.DEVIATIONS)
    assert any("SAMPLE to 0-800" in x for x in D3.DEVIATIONS)
    assert any("float32" in x and "1e-7" in x for x in D3.DEVIATIONS)       # deviation 15 (review Addendum 1)


def test_iqr_rule_bounds():
    y = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 20.0, 0.01])
    q1, q3, lo, hi = D3.iqr_bounds(y)
    # R quantile type 7
    s = np.sort(y)
    h = (len(s) - 1) * 0.25
    assert q1 == pytest.approx(s[int(h)] + (h - int(h)) * (s[int(h) + 1] - s[int(h)]))
    assert (lo, hi) == pytest.approx((q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)))
    df = _feats(len(y), sensors=("L8",), seed=14)
    for i in range(len(y)):
        _set_band(df, i, "SWIR2", 0.001, "mean")
        _set_band(df, i, "Red", 0.01, "mean")
    keep, steps = D3.fit_filters("rubin", "secchi", D3.design("rubin", df), y)
    assert keep.tolist() == [bool(lo <= v <= hi) for v in y] and not keep[8]
    st = steps[2]
    assert (st["q1"], st["q3"], st["lower"], st["upper"]) == pytest.approx((q1, q3, lo, hi))
    # boundary values are kept (only values OUTSIDE the closed interval are dropped): Q1 2, Q3 4, bounds [-1, 7]
    y3 = np.array([-1.0, 2.0, 2.0, 2.0, 4.0, 4.0, 4.0, 7.0, 7.0001])
    assert D3.iqr_bounds(y3) == pytest.approx((2.0, 4.0, -1.0, 7.0))
    df3 = _feats(len(y3), sensors=("L8",), seed=15)
    for i in range(len(y3)):
        _set_band(df3, i, "SWIR2", 0.001, "mean")
        _set_band(df3, i, "Red", 0.01, "mean")
    k3, _ = D3.fit_filters("rubin", "secchi", D3.design("rubin", df3), y3)
    assert k3.tolist() == [True] * 8 + [False]


def test_iqr_quartiles_are_taken_after_the_swir2_and_red_rules():
    """O43 R2: the quartiles come from the fit rows left after the SWIR2 and red rules (the paper's order)."""
    y = np.array([1.0] * 4 + [2.0] * 4 + [10.0] * 3 + [30.0] * 5)
    df = _feats(len(y), sensors=("L8",), seed=28, lo=0.002, hi=0.02)
    for i in range(11, 16):
        _set_band(df, i, "SWIR2", 0.05, "mean")    # the five 30 m rows fail the SWIR2 rule
    for i in range(8, 11):
        _set_band(df, i, "Red", 1e-5, "mean")      # the three 10 m rows fail the red rule
    keep, steps = D3.fit_filters("rubin", "secchi", D3.design("rubin", df), y)
    q1, q3, lo, hi = D3.iqr_bounds(y[:8])
    st = steps[2]
    assert st["n_quartile_rows"] == 8
    assert (st["q1"], st["q3"], st["lower"], st["upper"]) == pytest.approx((q1, q3, lo, hi))
    # neither all-row quartiles nor quartiles after the SWIR2 rule alone give these bounds
    assert (st["q1"], st["q3"]) != pytest.approx(D3.iqr_bounds(y)[:2])
    assert (st["q1"], st["q3"]) != pytest.approx(D3.iqr_bounds(y[:11])[:2])
    assert keep.tolist() == [True] * 8 + [False] * 8


# --------------------------------------------------------------------------------------------- fit / predict
def test_log10_round_trip_for_hanly_chla(tmp_path):
    df = _feats(120, seed=16)
    y = np.full(120, 37.0)
    payload, _ = D3.fit("hanly", "chla", df, y, seed=4)
    A, _ = D3.impute(D3.design("hanly", df).X, payload["medians"])
    assert np.allclose(payload["rf"].predict(A), np.log10(37.0))      # fitted on log10(chl)
    _save(payload, tmp_path / "m")
    assert np.allclose(D3.predict(tmp_path / "m", df), 37.0)           # back-transformed
    ys = np.full(120, 3.3)                                              # Secchi: untransformed
    ps, _ = D3.fit("hanly", "secchi", df, ys, seed=4)
    assert np.allclose(ps["rf"].predict(A), 3.3)
    assert D3.to_response(("hanly", "chla"), [100.0]) == pytest.approx([2.0])
    assert D3.from_response(("hanly", "chla"), [2.0]) == pytest.approx([100.0])
    assert D3.to_response(("rubin", "secchi"), [2.0]) == pytest.approx([2.0])


def test_predict_verifies_the_model_sha(tmp_path):
    df = _feats(80, seed=17)
    payload, _ = D3.fit("rubin", "secchi", df, _y(df, "rubin", "secchi"), seed=5)
    d = tmp_path / "m"
    sha = _save(payload, d)
    assert np.isfinite(D3.predict(d, df, expected_sha256=sha)).all()
    with pytest.raises(D3.ModelShaError):
        D3.predict(d, df, expected_sha256="0" * 64)
    rec = json.loads((d / D3.RECORD_FILE).read_text())
    (d / D3.RECORD_FILE).write_text(json.dumps({**rec, "model_sha256": "f" * 64}))
    with pytest.raises(D3.ModelShaError):
        D3.predict(d, df)
    (d / D3.RECORD_FILE).write_text(json.dumps(rec))
    os.chmod(d / D3.MODEL_FILE, 0o644)
    with open(d / D3.MODEL_FILE, "ab") as fh:                       # tampered model bytes
        fh.write(b"\0")
    with pytest.raises(D3.ModelShaError):
        D3.predict(d, df)


def test_predict_refuses_changed_preprocessing(tmp_path, monkeypatch):
    df = _feats(80, seed=18)
    payload, _ = D3.fit("hanly", "secchi", df, _y(df, "hanly", "secchi"), seed=6)
    _save(payload, tmp_path / "m")
    monkeypatch.setitem(D3.ROY_SLOPES, "Blue", 0.9)
    with pytest.raises(D3.D3Error, match="roy_slopes"):
        D3.predict(tmp_path / "m", df)


def test_save_refuses_overwrite(tmp_path):
    df = _feats(60, seed=19)
    payload, _ = D3.fit("rubin", "secchi", df, _y(df, "rubin", "secchi"), seed=7)
    _save(payload, tmp_path / "m")
    with pytest.raises(FileExistsError):
        D3.save_model(payload, tmp_path / "m")


def test_determinism_with_a_fixed_seed(tmp_path):
    df = _feats(200, seed=20)
    for paper, target in D3.PAIRS:
        y = _y(df, paper, target)
        a, _ = D3.fit(paper, target, df, y, seed=123)
        b, _ = D3.fit(paper, target, df, y, seed=123)
        c, _ = D3.fit(paper, target, df, y, seed=124)
        A, _ = D3.impute(D3.design(paper, df).X, a["medians"])
        pa, pb, pc = (m["rf"].predict(A) for m in (a, b, c))
        assert np.array_equal(pa, pb) and not np.array_equal(pa, pc)
        assert a["rf"].n_jobs == 1 and a["seed"] == 123
        for ta, tb in zip(a["rf"].estimators_, b["rf"].estimators_):
            assert np.array_equal(ta.tree_.threshold, tb.tree_.threshold)
            assert np.array_equal(ta.tree_.feature, tb.tree_.feature)
    p1, _ = D3.fit("rubin", "secchi", df, _y(df, "rubin", "secchi"), seed=9)
    p2, _ = D3.fit("rubin", "secchi", df, _y(df, "rubin", "secchi"), seed=9)
    assert _save(p1, tmp_path / "x") == _save(p2, tmp_path / "y")


def test_invalid_pairs_are_refused(tmp_path):
    for paper, target in (("rubin", "chla"), ("hanly", "tss"), ("other", "secchi")):
        with pytest.raises(D3.D3Error):
            D3.check_pair(paper, target)
        with pytest.raises(D3.D3Error):
            S.out_dir(paper, target, tmp_path)
    df = _feats(30, seed=21)
    with pytest.raises(D3.D3Error):
        D3.fit("rubin", "chla", df, np.ones(30))
    with pytest.raises(D3.D3Error):
        S.main(["--paper", "rubin", "--target", "chla", "--dry-run"])
    with pytest.raises(D3.D3Error):
        S.run("rubin", "chla", register=False, registry_path=tmp_path / "reg.jsonl", root=tmp_path)


def test_mdsa_is_the_k2_form():
    y = np.array([1.0, 2.0, 4.0, 8.0])
    p = np.array([1.1, 1.5, 4.0, 10.0])
    assert D3.mdsa(p, y) == E.mdsa_log10(np.log10(p) - np.log10(y))
    with pytest.raises(D3.D3Error):
        D3.mdsa(np.array([0.0, 1, 1, 1]), y)


# ---------------------------------------------------------------------------------------------------- readers
def _copy(tmp_path, n=50, testl=(), role="train"):
    """A synthetic non-test copy: keys, split columns and Rubin's mean columns."""
    df = _feats(n, seed=22)
    if testl:
        df.loc[0:len(testl) - 1, "matchup_id"] = list(testl)
    df["role"] = role
    keep = ["matchup_id", "sensor", "role", *D3.columns("rubin")]
    p = tmp_path / "copy.parquet"
    df[keep].to_parquet(p, index=False)
    return p, df


def _idlist(tmp_path, ids):
    p = tmp_path / "ids.txt"
    p.write_text("\n".join(str(i) for i in sorted(ids)) + "\n")
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def _acq(n=6, seed=29):
    """Synthetic dev_v6a acq rows: L5, L7, L8, L9 slot layouts as the build writes them."""
    r = np.random.default_rng(seed)
    sens = ["L5", "L7", "L8", "L9", "L8", "L5"][:n]
    rec = []
    for i, s in enumerate(sens):
        nms = list(C.D3.SRF.AQUACORR_BANDS[s]) + [np.nan] * (7 - len(C.D3.SRF.AQUACORR_BANDS[s]))
        row = {"matchup_id": 500 + i, "sensor": s}
        for k in range(7):
            row[f"nm_{k}"] = nms[k]
            row[f"med_{k}"] = np.nan if not np.isfinite(nms[k]) else float(r.uniform(0.001, 0.05))
        rec.append(row)
    return pd.DataFrame(rec)


def test_hanly_reads_the_acq_medians_by_sensor_and_nm():
    acq = _acq()
    acq.loc[2, "med_3"] = np.nan                   # L8 red (655) missing
    f = D3.hanly_frame(acq, [503, 500, 502])
    assert f.matchup_id.tolist() == [503, 500, 502] and f.sensor.tolist() == ["L9", "L5", "L8"]
    for _, row in f.iterrows():
        a = acq[acq.matchup_id == row.matchup_id].iloc[0]
        for b, nm in D3.band_nm(row.sensor).items():
            k = [a[f"nm_{j}"] for j in range(7)].index(nm)
            want = a[f"med_{k}"]
            got = row[f"rrs_{nm}_median"]
            assert (np.isnan(want) and np.isnan(got)) or got == want, (row.sensor, b)
    assert np.isnan(f.loc[2, "rrs_655_median"])
    assert all(c.endswith("_median") for c in f.columns[2:]) and "rrs_443_median" not in f
    d = D3.design("hanly", f)
    assert d.X["Bluemedian"].iloc[1] == pytest.approx(acq.loc[0, "med_0"] * D3.ROY_SLOPES["Blue"])   # L5: Roy
    with pytest.raises(D3.D3Error, match="no acquisition"):
        D3.hanly_frame(acq, [500, 999])


def test_rubin_reader_reads_only_requested_ids_and_columns_of_the_copy(tmp_path):
    p, df = _copy(tmp_path)
    ids_p, ids_sha = _idlist(tmp_path, [1, 2, 3])
    want = df.matchup_id.to_numpy()[[4, 9, 7]]
    out = D3.read_rubin_means(want, copy_sha256=D3.sha_file(p), path=p, testl_path=ids_p, testl_sha256=ids_sha)
    assert sorted(out.matchup_id) == sorted(want)
    assert list(out.columns) == ["matchup_id", "sensor", "role", *D3.columns("rubin")]
    with pytest.raises(D3.D3Error, match="copy returned"):
        D3.read_rubin_means([999_999], copy_sha256=D3.sha_file(p), path=p, testl_path=ids_p, testl_sha256=ids_sha)
    (tmp_path / "t").mkdir()
    pt, _ = _copy(tmp_path / "t", role="test")
    with pytest.raises(D3.D3Error, match="test-role row"):
        D3.read_rubin_means(want, copy_sha256=D3.sha_file(pt), path=pt, testl_path=ids_p, testl_sha256=ids_sha)


def test_rubin_reader_checks_the_copy_sha_against_the_pin(tmp_path):
    p, df = _copy(tmp_path)
    ids_p, ids_sha = _idlist(tmp_path, [1])
    for bad in ("0" * 64, "", None):
        with pytest.raises(D3.D3Error, match="pinned non-test copy"):
            D3.read_rubin_means(df.matchup_id[:3], copy_sha256=bad, path=p, testl_path=ids_p, testl_sha256=ids_sha)


def test_rubin_reader_refuses_a_testL_id_before_opening_the_copy(tmp_path):
    p, df = _copy(tmp_path, testl=(777,))
    ids_p, ids_sha = _idlist(tmp_path, [777, 778])
    with pytest.raises(D3.TestLRefusal):
        D3.read_rubin_means([df.matchup_id[3], 777], copy_sha256=D3.sha_file(p), path=p, testl_path=ids_p,
                            testl_sha256=ids_sha)
    with pytest.raises(D3.TestLRefusal):              # the copy is never opened: a missing path is not reached
        D3.read_rubin_means([777], copy_sha256="x", path=tmp_path / "absent.parquet", testl_path=ids_p,
                            testl_sha256=ids_sha)
    with pytest.raises(D3.D3Error, match="Test-L lock"):
        D3.read_rubin_means([1], copy_sha256="x", path=p, testl_path=ids_p, testl_sha256="0" * 64)
    first = int(D3.TESTL_IDS.read_text().split()[0])   # the real lock list (keys only)
    with pytest.raises(D3.TestLRefusal):
        D3.read_rubin_means([first], copy_sha256="x", path=tmp_path / "absent.parquet")


def test_the_raw_aquacorr_table_is_never_opened_by_d3rf(tmp_path, monkeypatch):
    """Every file d3rf opens during a Hanly and a Rubin fit-and-predict is recorded: the raw table is not among
    them, and a reader handed the raw table's path refuses before opening it."""
    import builtins

    import pyarrow.dataset as pds
    import pyarrow.parquet as pq
    opened = []
    real = {"open": builtins.open, "ds": pds.dataset, "rt": pq.read_table, "rp": pd.read_parquet, "os": os.open}

    def rec(key):
        def f(path, *a, **k):
            opened.append(str(path))
            return real[key](path, *a, **k)
        return f
    monkeypatch.setattr(builtins, "open", rec("open"))
    monkeypatch.setattr(pds, "dataset", rec("ds"))
    monkeypatch.setattr(pq, "read_table", rec("rt"))
    monkeypatch.setattr(pd, "read_parquet", rec("rp"))
    monkeypatch.setattr(os, "open", rec("os"))
    raw = tmp_path / D3.RAW_NAME
    p, df = _copy(tmp_path)
    raw.write_bytes(p.read_bytes())
    ids_p, ids_sha = _idlist(tmp_path, [1])
    feats = D3.read_rubin_means(df.matchup_id, copy_sha256=D3.sha_file(p), path=p, testl_path=ids_p,
                                testl_sha256=ids_sha)
    pr, _ = D3.fit("rubin", "secchi", feats, _y(feats, "rubin", "secchi"), seed=1)
    _save(pr, tmp_path / "r")
    D3.predict(tmp_path / "r", feats)
    acq = pd.concat([_acq(6, seed=s).assign(matchup_id=lambda a, s=s: a.matchup_id + 10 * s) for s in range(30)])
    hf = D3.hanly_frame(acq, acq.matchup_id)
    ph, _ = D3.fit("hanly", "secchi", hf, np.full(len(hf), 2.0), seed=1)
    _save(ph, tmp_path / "h")
    D3.predict(tmp_path / "h", hf)
    assert opened and not any(Path(o).name == D3.RAW_NAME for o in opened)
    n = len(opened)
    with pytest.raises(D3.RawTableRefusal):
        D3.read_rubin_means(df.matchup_id, copy_sha256="x", path=raw, testl_path=ids_p, testl_sha256=ids_sha)
    assert not any(Path(o).name == D3.RAW_NAME for o in opened[n:])
    for f in (REPO / "sentinel/models/orbit_v3/d3rf.py", REPO / "scripts/train/orbitv3_d3rf.py"):
        src = real["open"](f).read()
        assert "read_predictors" not in src and "aquacorr_sha256" not in src
        assert "aquacorr_matchups" not in src.replace('RAW_NAME = "aquacorr_matchups.parquet"', "")


def _rows(n=400, seed=23):
    r = np.random.default_rng(seed)
    role = r.choice(["train", "val", "test"], n)
    year = r.integers(2015, 2024, n)
    tb = np.where(year <= 2021, "train", "val")
    return pd.DataFrame({
        "matchup_id": np.arange(n, dtype=np.int64), "sensor": r.choice(["L5", "L7", "L8", "L9", "S2A"], n),
        "role": role, "block": [f"blk{b}" for b in r.integers(0, 60, n)], "tblock": tb,
        "cell": [f"{a}x{b}" for a, b in zip(role, tb)], "buffer_excluded": r.random(n) < 0.1,
        "in_lake": r.random(n) < 0.8, "date": pd.to_datetime([f"{y}-06-01" for y in year]),
        "chla": np.where(r.random(n) < 0.3, np.nan, r.uniform(-1, 50, n)),
        "secchi": np.where(r.random(n) < 0.3, np.nan, r.uniform(0.1, 5, n))})


def test_fit_cell_is_the_landsat_subset_of_atlas_fit_rows():
    rows = _rows()
    for t in ("chla", "secchi"):
        fit, _ = F1.fit_and_inner(rows, "base")
        with np.errstate(divide="ignore", invalid="ignore"):
            lab = np.isfinite(np.log10(rows[t].to_numpy()))
        want = fit & rows.sensor.isin(["L5", "L7", "L8", "L9"]).to_numpy() & lab
        got = D3.fit_cell(rows, t)
        assert np.array_equal(got, want) and got.any()
        assert (rows.role[got] == "train").all() and (rows.date[got] <= "2021-12-31").all()
        assert not rows.buffer_excluded[got].any() and not (rows[t][got] <= 0).any()
        assert not (F1.inner_mask(rows) & got).any()


def test_k2_cell_equals_the_k2_scripts_landsat_cell():
    rows = _rows(seed=24)
    k2 = D3.k2_cell(rows)
    want = (rows.sensor.isin(["L5", "L7", "L8", "L9"]) & (rows.role == "val") & (rows.date <= "2023-12-31")
            & rows.in_lake & ~rows.buffer_excluded).to_numpy()
    assert np.array_equal(k2, want) and k2.any()
    ks = importlib.util.spec_from_file_location("k2_ro", REPO / "scripts/adhoc/orbit/orbit_r3_atlas_selection.py")
    K = importlib.util.module_from_spec(ks)
    ks.loader.exec_module(K)
    assert np.array_equal(k2, np.asarray(K.landsat_cell(rows.assign(kind="aq")), bool))
    assert not (D3.fit_cell(rows, "secchi") & k2).any()


# ------------------------------------------------------------------------------------------- script guards
def _draw_files(tmp_path):
    (tmp_path / "d").mkdir()
    c, r = tmp_path / "d" / "draw.csv", tmp_path / "d" / "draw.json"
    c.write_text("target,role_block,matchup_id\n")
    r.write_text("{}\n")
    return {"csv": "d/draw.csv", "csv_sha256": D3.sha_file(c), "record": "d/draw.json",
            "record_sha256": D3.sha_file(r)}


def _log(reg, experiment, extra=None, **kw):
    from sentinel.core.registry import log_result
    return log_result(workstream="test", experiment=experiment, model=kw.pop("model", "m"), metric="x", value=1.0,
                      split="s", extra=extra or {}, registry_path=reg, **kw)


def test_refusal_without_the_draw_pin(tmp_path):
    reg = tmp_path / "reg.jsonl"
    with pytest.raises(S.D3RunError, match="draw must be pinned"):
        S.require_draw_pin(reg, tmp_path)
    with pytest.raises(S.D3RunError, match="draw must be pinned"):
        S.run("hanly", "chla", register=False, registry_path=reg, root=tmp_path / "out", repo=tmp_path)
    extra = _draw_files(tmp_path)
    _log(reg, S.DRAW_PIN_EXPERIMENT, extra)
    assert S.require_draw_pin(reg, tmp_path)["experiment"] == S.DRAW_PIN_EXPERIMENT
    os.chmod(tmp_path / "d" / "draw.csv", 0o644)
    (tmp_path / "d" / "draw.csv").write_text("changed\n")
    with pytest.raises(S.D3RunError, match="differs from its pinned"):
        S.require_draw_pin(reg, tmp_path)


def test_run_refusal_order_prior_fit_existing_output_and_code_pin(tmp_path, monkeypatch):
    from sentinel.models.orbit_v3 import codepin
    from sentinel.models.orbit_v3.codepin import CodePinError
    syn = tmp_path / "srf_info_synthetic.parquet"     # review F-4: no real data-root file is hashed
    syn.write_bytes(b"synthetic")
    monkeypatch.setattr(codepin, "DATA_ABS", (syn,))
    reg = tmp_path / "reg.jsonl"
    _log(reg, S.DRAW_PIN_EXPERIMENT, _draw_files(tmp_path))
    out = tmp_path / "out"
    with pytest.raises(S.D3RunError, match="not built, reviewed and pinned"):     # Rubin: no copy pin
        S.run("rubin", "secchi", register=False, registry_path=reg, root=out, repo=tmp_path)
    with pytest.raises(CodePinError):                 # no pre-review code pin of the script's closure
        S.run("hanly", "secchi", register=False, registry_path=reg, root=out, repo=tmp_path)
    assert not out.exists()
    (out / "hanly_secchi").mkdir(parents=True)
    with pytest.raises(S.D3RunError, match="never overwritten"):
        S.run("hanly", "secchi", register=False, registry_path=reg, root=out, repo=tmp_path)
    _log(reg, S.EXPERIMENT, model="rf_after_hanly2025", target="secchi")
    with pytest.raises(S.D3RunError, match="one fit per pair"):
        S.run("hanly", "secchi", register=False, registry_path=reg, root=out, repo=tmp_path)
    reg2 = tmp_path / "reg2.jsonl"
    _log(reg2, S.DRAW_PIN_EXPERIMENT, {})
    _log(reg2, S.DRAW_PIN_EXPERIMENT, {})
    with pytest.raises(S.D3RunError, match="pinned once"):
        S.require_draw_pin(reg2, tmp_path)


def test_k2_reference_refuses_an_unpinned_k2_script(tmp_path):
    reg = tmp_path / "reg.jsonl"
    with pytest.raises(S.D3RunError, match="no orbit_round3/atlas_selection_pin"):
        S.k2_reference(_rows(), reg)
    _log(reg, S.K2_PIN_EXPERIMENT, {"sha256": "0" * 64})
    with pytest.raises(S.D3RunError, match="differs from its latest pin"):
        S.k2_reference(_rows(), reg)
    _log(reg, S.K2_PIN_EXPERIMENT, {"sha256": D3.sha_file(S.K2_SCRIPT)})
    m, info = S.k2_reference(_rows(), reg)
    assert np.array_equal(m, D3.k2_cell(_rows())) and info["script_sha256"] == D3.sha_file(S.K2_SCRIPT)


def test_run_end_to_end_on_synthetic_data(tmp_path, monkeypatch):
    """run() with the data loader and the code-pin check replaced by synthetic stand-ins (no real data read)."""
    from sentinel.core.registry import read_registry
    from sentinel.models.orbit_v3 import codepin
    reg = tmp_path / "reg.jsonl"
    _log(reg, S.DRAW_PIN_EXPERIMENT, _draw_files(tmp_path))
    ff, fk = _feats(150, seed=26), _feats(40, seed=27)
    _set_band(fk, 0, "Red", -0.01, "median")        # fails the Hanly rule: still scored
    rows = pd.DataFrame({"matchup_id": np.concatenate([ff.matchup_id, fk.matchup_id + 1000]),
                         "block": [f"b{i % 7}" for i in range(190)], "sensor": np.concatenate([ff.sensor, fk.sensor])})
    fit = np.r_[np.ones(150, bool), np.zeros(40, bool)]
    data = {"rows": rows, "fit": fit, "k2": ~fit, "k2_lab": ~fit, "feats_fit": ff, "feats_k2": fk,
            "y_fit": _y(ff, "hanly", "chla"), "y_k2": _y(fk, "hanly", "chla", seed=5), "inputs": {"k2_reference": {}}}
    monkeypatch.setattr(S, "load", lambda paper, target, registry_path=None: data)
    monkeypatch.setattr(codepin, "require_code_pin", lambda entries, what, registry_path=None: {"id": "pin0"})
    res = S.run("hanly", "chla", register=True, registry_path=reg, root=tmp_path / "out", repo=tmp_path)
    out = Path(res["out"])
    assert out == tmp_path / "out" / "hanly_chla"
    for f in (D3.MODEL_FILE, D3.RECORD_FILE, "k2_score.json", "k2_preds.parquet", "DONE"):
        assert (out / f).is_file() and not os.access(out / f, os.W_OK)
    rec = json.loads((out / D3.RECORD_FILE).read_text())
    assert rec["model_sha256"] == D3.sha_file(out / D3.MODEL_FILE) == res["model_sha256"]
    assert rec["name"] == "RF re-implemented after Hanly, Webster, Soranno 2025" and rec["deviations"]
    assert rec["guards"] == {"draw_pin_row": read_registry(reg)[0]["id"], "code_pin_row": "pin0"}
    assert rec["sklearn_params"]["min_samples_split"] == 6 and rec["versions"]["sklearn"]
    assert rec["selected_on_validation"] is False and "k2" in rec["design_counts"]
    preds = pd.read_parquet(out / "k2_preds.parquet")
    assert len(preds) == 40 and np.allclose(preds.pred, D3.predict(out, fk, expected_sha256=rec["model_sha256"]))
    assert res["k2_mdsa"] == pytest.approx(D3.mdsa(preds.pred.to_numpy(), preds.y.to_numpy()))
    rows_reg = [r for r in read_registry(reg) if r["experiment"] == S.EXPERIMENT]
    assert [r["metric"] for r in rows_reg] == ["n_fit_rows", "k2_cell_mdsa"]
    assert {r["model"] for r in rows_reg} == {"rf_after_hanly2025"} and {r["target"] for r in rows_reg} == {"chla"}
    assert all(r["extra"]["model_sha256"] == rec["model_sha256"] for r in rows_reg)
    with pytest.raises(S.D3RunError):              # one fit per pair, and no overwrite
        S.run("hanly", "chla", register=True, registry_path=reg, root=tmp_path / "out", repo=tmp_path)


# ----------------------------------------------------------------------------------------- the non-test copy
def _aq_table(tmp_path):
    """Synthetic AquaCorr table: keys, Rubin mean columns, a median column and a label column."""
    r = np.random.default_rng(30)
    n = 80
    df = _feats(n, sensors=("L5", "L7", "L8", "L9", "L8"), seed=31)
    df.loc[70:74, "sensor"] = "S2A"
    df["site_id"] = [f"s{i % 20}" for i in range(n)]
    df["lat"] = [30.0 + (i % 20) for i in range(n)]            # site s0..s4: lat 30-34 -> test (synthetic rule)
    df["lon"] = -90.0
    df.loc[75, "lat"] = np.nan                                  # no coordinate: no role, never kept
    df.loc[75, "site_id"] = "s_nan"
    df["date_insitu"] = pd.to_datetime(["2019-07-01"] * 45 + ["2024-06-01"] * 5 + ["2019-07-01"] * 10
                                       + ["2024-06-01"] * 5 + ["2022-07-01"] * 15)
    # rows 45-49 (sites s5-s9, val role) and 60-64 (sites s0-s4, test role) are dated 2024: protected
    df["passed_qc"] = True
    df.loc[0, "passed_qc"] = False                             # a test-role row outside the lock's candidates (QC)
    df["region"] = "US_conus"
    df.loc[20, "region"] = "CA_other"                          # ... (region)
    df["source"] = "AquaSat_v1"
    df["chla_value"] = r.uniform(1, 50, n)                     # a label column: must never be read
    p = tmp_path / "aq.parquet"
    df.to_parquet(p, index=False)
    return p, df


def _roles(lon, lat):
    """Synthetic frozen roles: lat < 35 test, < 40 val, else train; site lat 33 is not in-lake and lat 34 is
    buffer-excluded (both test role, outside the lock's candidate definition)."""
    lat = np.asarray(lat, float)
    role = np.where(lat < 35, "test", np.where(lat < 40, "val", "train"))
    return pd.DataFrame({"waterbody": [f"w{int(v)}" for v in lat], "in_lake": lat != 33,
                         "block": [f"b{int(v)}" for v in lat], "role": role, "buffer_excluded": lat == 34})


def _lock_candidates(df) -> int:
    """The Test-L lock's candidate definition, computed independently on the synthetic table."""
    return int((df.sensor.isin(D3.LANDSAT) & (df.lat < 35) & ~df.lat.isin([33, 34]) & df.passed_qc
                & df.region.str.startswith("US_conus") & (df.date_insitu <= "2023-12-31")).sum())


def _v6a_and_lock(tmp_path, p, *, role_flip=0, block_flip=0, drop_from_table=None, lock_delta=0):
    """Synthetic dev_v6a rows (matchup_id, role, block: an AquaCorr subset with the frozen roles, optionally corrupted)
    and a synthetic Test-L lock record whose candidates_before_exclusions is computed independently from the table."""
    df = pd.read_parquet(p)
    x = C.assign_roles(C.read_keys(p), _roles)
    v = x.loc[x.lat.notna(), ["matchup_id", "role", "block"]].iloc[::2].reset_index(drop=True)
    for i in range(role_flip):
        v.loc[i, "role"] = "val" if v.loc[i, "role"] != "val" else "train"
    for i in range(block_flip):
        v.loc[i, "block"] = "b_other"
    if drop_from_table is not None:
        v = pd.concat([v, pd.DataFrame({"matchup_id": [drop_from_table], "role": ["train"], "block": ["b"]})])
    vp = tmp_path / "v6a_rows.parquet"
    v.to_parquet(vp, index=False)
    cand = _lock_candidates(df)
    lp = tmp_path / "lock.json"
    lp.write_text(json.dumps({"candidates_before_exclusions": cand + lock_delta}))
    return dict(v6a_rows=vp, v6a_rows_sha256=D3.sha_file(vp), lock_path=lp, lock_sha256=D3.sha_file(lp))


def _copy_args(tmp_path, p, testl_ids=(), **v6):
    ids_p, ids_sha = _idlist(tmp_path, list(testl_ids) or [1])
    return dict(path=p, out=tmp_path / "out" / "copy.parquet", log_path=tmp_path / "out" / "copy.json",
                role_fn=_roles, aquacorr_sha256=D3.sha_file(p), testl_path=ids_p, testl_sha256=ids_sha,
                **_v6a_and_lock(tmp_path, p, **v6))


def test_copy_writes_no_test_role_row_and_reads_bands_only_after_the_key_selection(tmp_path, monkeypatch):
    import pyarrow.parquet as pq
    p, df = _aq_table(tmp_path)
    args = _copy_args(tmp_path, p)                 # synthetic dev_v6a rows and lock record, before the spies
    events = []
    real_rt, real_bands, real_roles = pq.read_table, C.read_bands, C.assign_roles

    def rt(path, *a, columns=None, **k):
        events.append(("read_table", tuple(columns or ())))
        return real_rt(path, *a, columns=columns, **k)

    def bands(path, ids):
        events.append(("bands", tuple(sorted(int(i) for i in ids))))
        return real_bands(path, ids)

    def roles(keys, role_fn):
        events.append(("roles", tuple(keys.columns)))
        return real_roles(keys, role_fn)
    monkeypatch.setattr(pq, "read_table", rt)
    monkeypatch.setattr(C, "read_bands", bands)
    monkeypatch.setattr(C, "assign_roles", roles)
    log = C.build(write=True, **args)
    # AquaCorr keys, roles, dev_v6a keys (check b), and only then the band columns
    assert [e[0] for e in events] == ["read_table", "roles", "read_table", "bands"]
    assert events[0][1] == tuple(C.KEY_COLS)                   # keys only: no band and no label column
    assert set(events[1][1]) == set(C.KEY_COLS)
    assert events[2][1] == ("matchup_id", "role", "block")     # dev_v6a rows: keys only
    o = pd.read_parquet(tmp_path / "out" / "copy.parquet")
    lat = df.set_index("matchup_id").lat
    kept_want = df[df.sensor.isin(D3.LANDSAT) & (df.lat >= 35) & (df.date_insitu < "2024-01-01")].matchup_id
    assert ((df.date_insitu >= "2024-01-01") & (df.lat >= 35) & df.sensor.isin(D3.LANDSAT)).sum() == 5
    assert sorted(o.matchup_id) == sorted(kept_want) and events[3][1] == tuple(sorted(kept_want))
    assert not (o.role == "test").any() and not (lat.loc[o.matchup_id] < 35).any()
    assert set(o.sensor) <= set(D3.LANDSAT) and (pd.to_datetime(o.date) < "2024-01-01").all()
    assert "chla_value" not in o and not any(c.endswith("_median") for c in o.columns)
    assert set(D3.columns("rubin")) <= set(o.columns)
    for c in D3.columns("rubin"):
        assert np.allclose(o[c], df.set_index("matchup_id").loc[o.matchup_id, c])
    rec = json.loads((tmp_path / "out" / "copy.json").read_text())
    assert rec["statement"] == ("column pages holding test-role rows are decoded once in memory by the parquet "
                                "reader and discarded; only non-test rows are written; no protected value is "
                                "retained, compared or logged")
    assert rec["label_values_read"] is False and rec["output_sha256"] == D3.sha_file(tmp_path / "out" / "copy.parquet")
    assert rec["inputs_sha256"]["aquacorr_matchups"] == D3.sha_file(p)
    assert rec["inputs_sha256"]["orbit_split_v3"] == C.SPLIT_SHA256
    assert rec["counts"]["n_kept"] == len(o) and rec["counts"]["landsat_by_role_sensor"]
    assert log["n_rows_written"] == len(o)
    for f in ("copy.parquet", "copy.json"):
        assert not os.access(tmp_path / "out" / f, os.W_OK)
    with pytest.raises(C.CopyError, match="built once"):
        C.build(write=True, **args)


def test_copy_dry_run_reads_keys_only_and_writes_nothing(tmp_path, monkeypatch):
    p, _ = _aq_table(tmp_path)
    monkeypatch.setattr(C, "read_bands", lambda *a, **k: pytest.fail("the dry run read a band column"))
    log = C.build(write=False, **_copy_args(tmp_path, p))
    assert log["dry_run"] is True and log["counts"]["n_kept"] > 0 and not (tmp_path / "out").exists()


def test_copy_refuses_a_changed_table_and_a_kept_testL_id(tmp_path):
    p, df = _aq_table(tmp_path)
    args = _copy_args(tmp_path, p)
    with pytest.raises(C.CopyError, match="sha256"):
        C.build(write=False, **{**args, "aquacorr_sha256": "0" * 64})
    kept_id = int(df[(df.lat >= 35) & df.sensor.isin(D3.LANDSAT)].matchup_id.iloc[0])
    (tmp_path / "x").mkdir()
    with pytest.raises(C.CopyError, match="Test-L check failed"):  # a Test-L id at a non-test lake: refused
        C.build(write=False, **_copy_args(tmp_path / "x", p, testl_ids=[kept_id]))


def test_copy_check_a_every_landsat_testL_id_is_protected_and_none_kept(tmp_path):
    p, df = _aq_table(tmp_path)
    t_test = df[(df.lat < 35) & df.sensor.isin(D3.LANDSAT)].matchup_id.astype(int).tolist()[:3]   # test-role
    t_s2 = int(df[df.sensor == "S2A"].matchup_id.iloc[0])                                        # not Landsat
    log = C.build(write=False, **_copy_args(tmp_path, p, testl_ids=t_test + [t_s2, 999_999]))
    c = log["checks"]["testL"]
    assert c == {"n_testL_ids": 5, "n_testL_landsat_rows_in_table": 3, "n_testL_in_table_not_landsat": 1,
                 "n_testL_ids_absent_from_table": 1, "n_testL_landsat_not_protected": 0, "n_testL_kept": 0}
    # a locked id at a val-role lake dated 2024 is protected but not test-role: still passes (a)
    prot_val = int(df[(df.lat >= 35) & (df.lat < 40) & (df.date_insitu >= "2024-01-01")
                      & df.sensor.isin(D3.LANDSAT)].matchup_id.iloc[0])
    (tmp_path / "y").mkdir()
    assert C.build(write=False, **_copy_args(tmp_path / "y", p, testl_ids=[prot_val]))["checks"]["testL"][
        "n_testL_landsat_not_protected"] == 0
    # unit level: an unprotected locked row, and a kept locked row, are each refused
    x = C.assign_roles(C.read_keys(p), _roles)
    keep = C.kept_mask(x)
    kept_id = x.matchup_id[keep].to_numpy(np.int64)[:1]
    with pytest.raises(C.CopyError, match="not protected"):
        C.check_testl(x, np.zeros(len(x), bool), kept_id)
    x2 = x.copy()
    x2["protected"] = True
    with pytest.raises(C.CopyError, match="1 are kept"):
        C.check_testl(x2, keep, kept_id)


def test_copy_check_b_roles_equal_dev_v6a_and_reconcile_with_the_lock(tmp_path):
    p, df = _aq_table(tmp_path)
    log = C.build(write=False, **_copy_args(tmp_path, p))
    v = log["checks"]["v6a_roles"]
    assert v["n_overlap"] == v["n_v6a_rows"] > 0 and v["n_role_mismatch"] == v["n_block_mismatch"] == 0
    r = log["checks"]["lock_reconciliation"]
    want = _lock_candidates(df)
    assert r["n_lock_candidates_here"] == r["n_lock_candidates_recorded"] == want
    # every lock condition excludes something in the synthetic table
    land_test = df.sensor.isin(D3.LANDSAT) & (df.lat < 35)
    assert want < int((land_test & (df.date_insitu <= "2023-12-31")).sum()) < int(land_test.sum())
    assert (land_test & ~df.passed_qc).any() and (land_test & ~df.region.str.startswith("US_conus")).any()
    assert (land_test & (df.lat == 33)).any() and (land_test & (df.lat == 34)).any()
    assert r["n_test_role_landsat"] == int((df.sensor.isin(D3.LANDSAT) & (df.lat < 35)).sum())
    assert r["n_test_role_landsat_protected"] == r["n_test_role_landsat"]
    cases = [({"role_flip": 1}, "dev_v6a role check failed"), ({"block_flip": 2}, "dev_v6a role check failed"),
             ({"drop_from_table": 888_888}, "dev_v6a role check failed"),
             ({"lock_delta": 1}, "reconciliation failed"), ({"lock_delta": -1}, "reconciliation failed")]
    for i, (kw, msg) in enumerate(cases):
        d = tmp_path / f"c{i}"
        d.mkdir()
        with pytest.raises(C.CopyError, match=msg):
            C.build(write=False, **_copy_args(d, p, **kw))
    d = tmp_path / "sha"
    d.mkdir()
    args = _copy_args(d, p)
    with pytest.raises(C.CopyError, match="dev_v6a's recorded"):
        C.build(write=False, **{**args, "v6a_rows_sha256": "0" * 64})
    with pytest.raises(C.CopyError, match="Test-L lock record"):
        C.build(write=False, **{**args, "lock_sha256": "0" * 64})
    # the real constants are the recorded ones
    assert C.V6A_ROWS_SHA256 == json.loads((C.V6A_ROWS.parent / "info.json").read_text())["sha256"]["rows.parquet"] \
        if (C.V6A_ROWS.parent / "info.json").is_file() else True
    assert C.TESTL_LOCK_SHA256 == D3.sha_file(C.TESTL_LOCK)


def test_require_copy_pin(tmp_path, monkeypatch):
    reg = tmp_path / "reg.jsonl"
    with pytest.raises(S.D3RunError, match="not built, reviewed and pinned"):
        S.require_copy_pin(reg)
    log = tmp_path / "copy.json"
    log.write_text("{}")
    _log(reg, D3.COPY_PIN_EXPERIMENT, {"path": str(tmp_path / "other.parquet"), "sha256": "a", "log": str(log),
                                       "log_sha256": D3.sha_file(log)})
    with pytest.raises(S.D3RunError, match="names"):
        S.require_copy_pin(reg)
    reg2 = tmp_path / "reg2.jsonl"
    _log(reg2, D3.COPY_PIN_EXPERIMENT, {"path": str(D3.NONTEST_COPY), "sha256": "a", "log": str(log),
                                        "log_sha256": "0" * 64})
    with pytest.raises(S.D3RunError, match="build log"):
        S.require_copy_pin(reg2)
    reg3 = tmp_path / "reg3.jsonl"
    _log(reg3, D3.COPY_PIN_EXPERIMENT, {"path": str(D3.NONTEST_COPY), "sha256": "a", "log": str(log),
                                        "log_sha256": D3.sha_file(log)})
    assert S.require_copy_pin(reg3)["extra"]["sha256"] == "a"
    _log(reg3, D3.COPY_PIN_EXPERIMENT, {})
    with pytest.raises(S.D3RunError, match="pinned once"):
        S.require_copy_pin(reg3)


def test_load_refuses_a_copy_whose_role_differs_from_dev_v6a(tmp_path, monkeypatch):
    """Review F-8: the fit script's load() checks that the copy's split role equals dev_v6a's on every fit and K2 row
    (dev_v6a, the copy pin, the copy reader and the K2 reference replaced by synthetic stand-ins)."""
    from sentinel.models.orbit_v3 import atlas_data as AD
    from sentinel.models.orbit_v3 import devv6a as V
    rows = _rows(seed=33)
    rows = rows[rows.sensor != "S2A"].reset_index(drop=True)
    acq = pd.DataFrame({"matchup_id": rows.matchup_id, "sensor": rows.sensor})
    (tmp_path / "v6").mkdir()
    (tmp_path / "v6" / "info.json").write_text("{}")
    v6 = {"rows": rows, "acq": acq, "info": {"sha256": {"rows.parquet": "r", "acq.parquet": "a"}, "build_row": "b"}}
    monkeypatch.setattr(AD, "load_v6a", lambda *a, **k: v6)
    monkeypatch.setattr(V, "OUT", tmp_path / "v6")
    monkeypatch.setattr(S, "RULINGS", ())
    monkeypatch.setattr(S, "k2_reference", lambda r, reg=None: (D3.k2_cell(r), {}))
    monkeypatch.setattr(S, "require_copy_pin", lambda reg=None: {"id": "pin", "extra": {"sha256": "c"}})
    flip = {"n": 0}

    def reader(ids, *, copy_sha256, **k):
        assert copy_sha256 == "c"
        f = rows.set_index("matchup_id").loc[np.sort(np.asarray(ids, np.int64)), ["sensor", "role"]].reset_index()
        for c in D3.columns("rubin"):
            f[c] = 0.01
        if flip["n"]:
            f.loc[f.role == "train", "role"] = "val"          # the copy disagrees with dev_v6a on fit rows
        return f
    monkeypatch.setattr(D3, "read_rubin_means", reader)
    data = S.load("rubin", "secchi", registry_path=tmp_path / "reg.jsonl")
    assert len(data["feats_fit"]) == int(data["fit"].sum()) > 0 and data["inputs"]["copy_pin_row"] == "pin"
    assert (data["feats_fit"].role.to_numpy() == rows.role[data["fit"]].to_numpy()).all()
    flip["n"] = 1
    with pytest.raises(S.D3RunError, match="split role differs"):
        S.load("rubin", "secchi", registry_path=tmp_path / "reg.jsonl")
    hd = S.load("hanly", "secchi", registry_path=tmp_path / "reg.jsonl", need_bands=False)
    assert hd["inputs"]["raw_aquacorr_opened"] is False
