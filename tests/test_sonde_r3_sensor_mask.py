# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Tests of the D-1 / W6 same-sensor mask (`sentinel.models.sonde_r3.sensor_mask`; codepin07 review F7).

Synthetic, CPU: a fake daily cube, small fake tier files and a fake DV series catalog in ``tmp_path``. As in NWIS,
every statistic has its own series id, and the sensor of an id is its catalog `loc_web_ds`. The expected mask is
computed day by day on sensor labels, independently of the module."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sentinel.data.reserved import ReservedSiteError, is_reserved, reserved_ids
from sentinel.models.sonde.data import Cube
from sentinel.models.sonde_r3 import sensor_mask as SM
from sentinel.models.sonde_v2 import prep as PR

DATES = pd.date_range("2007-10-01", "2012-09-30", freq="D")
EXTRA = pd.date_range("2012-10-01", "2012-12-31", freq="D")    # tier rows after the cube's last date: never read
T = len(DATES)
SITES = ["99000001", "99000002", "99000003", "99000004", "99000005"]
VARS = ["temp_c_mean", "do_mgl_mean", "do_mgl_min", "spcond_uscm_mean", "turb_fnu_mean", "temp_c_max", "temp_c_min",
        "do_mgl_max", "spcond_uscm_max", "turb_fnu_max", "gage_ft_mean"]
FAMS = ("temp_c", "do_mgl", "spcond_uscm", "turb_fnu")
MINMAX = {"do_mgl_min", "temp_c_max", "temp_c_min", "do_mgl_max", "spcond_uscm_max", "turb_fnu_max"}
BASE = {"temp_c": 12.0, "do_mgl": 9.0, "spcond_uscm": 400.0, "turb_fnu": 10.0, "gage_ft": 3.0}
OFF = {"min": -1.0, "mean": 0.0, "max": 1.0}
# sensor label -> loc_web_ds (distinct within every site-family that uses two labels; "6" needs stripping)
LOC = {"1": "", "2": "BOTTOM", "3": "TOP", "4": "", "5": "LEFT BANK", "6": " [Sonde 6] ", "7": ""}


def _quiet(_m):
    pass


def _scenario():
    """{site: {'<family>_<stat>': object array of SENSOR labels on DATES (None = no value)}}."""
    r = np.random.default_rng(0)

    def series(p_present, ids, p):
        return np.where(r.random(T) < p_present, r.choice(ids, T, p=p), None).astype(object)

    lab = {s: {} for s in SITES}
    s = SITES[0]                       # everything; random other-sensor days and missing means
    for f in FAMS:
        lab[s][f"{f}_mean"] = series(0.95, ["1"], [1.0])
        lab[s][f"{f}_min"] = series(0.97, ["1", "2"], [0.96, 0.04])
        lab[s][f"{f}_max"] = series(0.97, ["1", "3"], [0.96, 0.04])
    lab[s]["gage_ft_mean"] = series(1.0, ["1"], [1.0])
    s = SITES[1]                       # T min/max only, no mean series at all
    lab[s]["temp_c_min"] = np.where(np.arange(T) < 1100, "7", None).astype(object)
    lab[s]["temp_c_max"] = lab[s]["temp_c_min"].copy()
    s = SITES[2]                       # T max from another sensor for its first 200 days: its window moves
    lab[s]["temp_c_mean"] = np.full(T, "1", object)
    lab[s]["temp_c_min"] = np.full(T, "1", object)
    lab[s]["temp_c_max"] = np.where(np.arange(T) < 200, "2", "1").astype(object)
    lab[s]["do_mgl_mean"] = series(0.9, ["4"], [1.0])
    lab[s]["do_mgl_min"] = lab[s]["do_mgl_mean"].copy()
    lab[s]["do_mgl_max"] = np.where(pd.notna(lab[s]["do_mgl_mean"]) & (r.random(T) < 0.05), "5",
                                    lab[s]["do_mgl_mean"]).astype(object)
    s = SITES[3]                       # SC min (not a cube variable) from another sensor: SC max masked (partner)
    lab[s]["spcond_uscm_mean"] = np.full(T, "1", object)
    lab[s]["spcond_uscm_max"] = np.full(T, "1", object)
    lab[s]["spcond_uscm_min"] = np.where(r.random(T) < 0.1, "5", "1").astype(object)
    s = SITES[4]                       # one sensor everywhere: never masked
    for f in FAMS:
        for st in ("min", "mean", "max"):
            lab[s][f"{f}_{st}"] = np.full(T, "6", object)
    return lab


def _tsid(site: str, name: str, label: str) -> str:
    """NWIS-like: a distinct series id per site, family, STATISTIC and sensor."""
    f, st = name.rsplit("_", 1)
    fi = FAMS.index(f) if f in FAMS else 9
    return str(100000 + 1000 * SITES.index(site) + 100 * fi + 10 * ("min", "mean", "max").index(st) + int(label))


def _ids(lab):
    return {s: {n: np.array([None if x is None else _tsid(s, n, x) for x in a], dtype=object)
                for n, a in lab[s].items()} for s in lab}


def _catalog(lab, drop=()):
    """Catalog rows for every (site, family, stat, sensor) used, except the (site, name) pairs in ``drop``; plus rows
    of a non-cube site and of a reserved site, which must never be returned."""
    rows = []
    for s in SITES:
        for n, a in lab[s].items():
            f, st = n.rsplit("_", 1)
            if f not in FAMS or (s, n) in drop:
                continue
            for x in sorted({x for x in a if x is not None}):
                rows.append({"site_no": s, "data_type_cd": "dv", "parm_cd": SM.FAMILY_PARM[f],
                             "stat_cd": SM.STAT_CODE[st], "ts_id": _tsid(s, n, x), "loc_web_ds": LOC[x]})
    for other in ("99000099", min(reserved_ids())):
        rows.append({"site_no": other, "data_type_cd": "dv", "parm_cd": "00010", "stat_cd": "00003",
                     "ts_id": "100111", "loc_web_ds": "ELSEWHERE"})
    df = pd.DataFrame(rows)
    df.insert(1, "station_nm", "fake")
    return df


def _values(lab):
    r = np.random.default_rng(1)
    vals = {}
    for s in SITES:
        vals[s] = {}
        for name, a in lab[s].items():
            f, st = name.rsplit("_", 1)
            v = BASE[f] + OFF[st] + r.normal(0, 0.5, T)
            vals[s][name] = np.where(pd.notna(a), v, np.nan).astype(np.float32)
    return vals


def _write_tier(root: Path, ids, vals, sites=SITES):
    idx = pd.DatetimeIndex(DATES.append(EXTRA), name="date")
    for s in sites:
        cols = {}
        for name, a in ids[s].items():
            cols[name] = np.concatenate([vals[s][name], np.full(len(EXTRA), 5.0, np.float32)])
            cols[f"{name}_prov"] = np.zeros(len(idx), bool)
            cols[f"{name}_ts"] = np.concatenate([a, np.full(len(EXTRA), "424242", object)])  # unknown id, if read
        pd.DataFrame(cols, index=idx).to_parquet(root / f"{s}.parquet", compression="zstd")


def _data(vals, sites=SITES, roles=None):
    """What prepare_v2 returns, in miniature: cube → add_derived_targets → reference-window climatology."""
    S, V = len(sites), len(VARS)
    y = np.full((S, T, V), np.nan, np.float32)
    for i, s in enumerate(sites):
        for j, v in enumerate(VARS):
            if v in vals[s]:
                y[i, :, j] = vals[s][v]
    prov = np.random.default_rng(2).random(y.shape) < 0.05
    cube = Cube(list(sites), DATES, list(VARS), y, prov)
    static = pd.DataFrame({"lat": 40.0, "lon": -90.0, "huc2": "05", "elev_m": np.linspace(0, 800, S),
                           "log_drain_area_km2": 3.0}, index=list(sites))
    roles = np.array(roles if roles is not None else ["train"] * (S - 1) + ["val"])
    nan = np.full((S, 366, V), np.nan)
    d = PR.SondeDataV2(cube, nan, nan.copy(), roles, static, None, {}, {}, ("train", "val"))
    PR.add_derived_targets(d)
    PR.apply_reference_window_climatology(d)
    return d


def _expected(tsd, fam, policy):
    """Independent day-by-day rule on sensor labels: {'min', 'max', 'own_<st>', 'partner_<st>', 'mm_<st>'}."""
    none = np.full(T, None, object)
    mn, me, mx = (tsd.get(f"{fam}_{st}", none) for st in ("min", "mean", "max"))
    out = {k: np.zeros(T, bool) for k in ("min", "max", "own_min", "own_max", "partner_min", "partner_max",
                                          "mm_min", "mm_max")}
    for t in range(T):
        a, m, b = mn[t], me[t], mx[t]
        if m is not None:
            fire = (a is not None and a != m) or (b is not None and b != m)
        elif policy == "mask":
            fire = a is not None or b is not None
        elif policy == "pair":
            fire = a is not None and b is not None and a != b
        else:
            fire = False
        for st, x in (("min", a), ("max", b)):
            if not (fire and x is not None):
                continue
            out[st][t] = True
            if m is None:
                out[f"mm_{st}"][t] = True
            elif x != m:
                out[f"own_{st}"][t] = True
            else:
                out[f"partner_{st}"][t] = True
    return out


@pytest.fixture(scope="module")
def scen():
    lab = _scenario()
    return lab, _values(lab)


@pytest.fixture()
def tier(scen, tmp_path, monkeypatch):
    lab, vals = scen
    assert not any(is_reserved(s) for s in SITES)
    ids = _ids(lab)
    for s in SITES:                    # NWIS-like ids: min, mean and max never share an id, even on one sensor
        for f in FAMS:
            got = [ids[s].get(f"{f}_{st}") for st in ("min", "mean", "max")]
            got = [a for a in got if a is not None]
            for i in range(len(got)):
                for j in range(i + 1, len(got)):
                    assert not ((got[i] == got[j]) & pd.notna(got[i])).any()
    (tmp_path / "sites").mkdir()
    _write_tier(tmp_path / "sites", ids, vals)
    _catalog(lab).to_parquet(tmp_path / "dv_series_catalog.parquet", index=False)
    monkeypatch.setattr(SM, "SITE_DIR", tmp_path / "sites")
    monkeypatch.setattr(SM, "CATALOG", tmp_path / "dv_series_catalog.parquet")
    return lab, vals


def test_masked_variables_are_tier_min_max_only():
    mv = SM.masked_variables(list(PR.V2_VARS) + list(PR.DERIVED) + ["cl_mgl_max", "ph_median"])
    assert set(mv) == MINMAX
    assert mv["spcond_uscm_max"] == ("spcond_uscm", "max") and mv["do_mgl_min"] == ("do_mgl", "min")


@pytest.mark.parametrize("policy", SM.MEAN_MISSING_POLICIES)
def test_masks_exactly_the_rule_days_and_counts(tier, policy):
    lab, vals = tier
    d = _data(vals)
    y0, p0 = d.cube.y.copy(), d.cube.prov.copy()
    out = SM.apply_same_sensor_mask(d, log=_quiet, mean_missing=policy)
    assert out["mean_missing"] == policy and out["n_sites"] == len(SITES) and out["n_sites_read"] == len(SITES)
    assert set(out["variables"]) == MINMAX and sum(out["catalog"]["site_days_unknown_sensor"].values()) == 0
    any_site = np.zeros(len(SITES), bool)
    for v, (fam, st) in SM.masked_variables(d.cube.variables).items():
        j = d.cube.var_index(v)
        exp = dict.fromkeys(("compared", "masked", "sites", "own", "partner", "mm"), 0)
        by = {q: {"site_days_masked": 0, "sites_affected": 0} for q in SM.MEAN_MISSING_POLICIES}
        for i, s in enumerate(SITES):
            e = _expected(lab[s], fam, policy)
            np.testing.assert_array_equal(d.cube.y[i, :, j], np.where(e[st], np.nan, y0[i, :, j]))
            has = pd.notna(lab[s].get(f"{fam}_{st}", np.full(T, None, object)))
            exp["compared"] += int(has.sum())
            exp["masked"] += int(e[st].sum())
            exp["sites"] += int(e[st].any())
            exp["own"] += int(e[f"own_{st}"].sum())
            exp["partner"] += int(e[f"partner_{st}"].sum())
            exp["mm"] += int(e[f"mm_{st}"].sum())
            any_site[i] |= e[st].any()
            for q in SM.MEAN_MISSING_POLICIES:
                eq = _expected(lab[s], fam, q)[st]
                by[q]["site_days_masked"] += int(eq.sum())
                by[q]["sites_affected"] += int(eq.any())
        c = out["variables"][v]
        assert (c["site_days_compared"], c["site_days_masked"], c["sites_affected"]) == \
               (exp["compared"], exp["masked"], exp["sites"]), v
        assert (c["masked_own_sensor_differs"], c["masked_partner_sensor_differs"], c["masked_mean_missing"]) == \
               (exp["own"], exp["partner"], exp["mm"]), v
        assert c["site_days_newly_masked"] == exp["masked"]
        assert c["by_mean_missing_policy"] == by
    assert out["n_sites_affected"] == int(any_site.sum())
    # means, gage and the derived series are untouched by the mask itself; flags never change
    other = [j for j, v in enumerate(d.cube.variables) if v not in MINMAX]
    np.testing.assert_array_equal(d.cube.y[:, :, other], y0[:, :, other])
    np.testing.assert_array_equal(d.cube.prov, p0)


def test_specific_cases(tier):
    lab, vals = tier
    d = _data(vals)
    out = SM.apply_same_sensor_mask(d, log=_quiet)                                    # default: "pair"
    assert SM.DEFAULT_MEAN_MISSING == "pair" and out["mean_missing"] == "pair"
    sc = out["variables"]["spcond_uscm_max"]
    n_partner = int((lab[SITES[3]]["spcond_uscm_min"] == "5").sum())
    assert sc["masked_partner_sensor_differs"] >= n_partner > 0                        # SC min decides SC max
    jx, jn = d.cube.var_index("temp_c_max"), d.cube.var_index("temp_c_min")
    assert np.isfinite(d.cube.y[1, :1100, jx]).all()           # no mean series, min and max on one sensor: kept
    assert out["variables"]["temp_c_max"]["by_mean_missing_policy"]["mask"]["sites_affected"] == 3   # ... not here
    assert np.isnan(d.cube.y[2, :200, jx]).all() and np.isfinite(d.cube.y[2, 200:, jx]).all()
    assert np.isnan(d.cube.y[2, :200, jn]).all() and np.isfinite(d.cube.y[2, 200:, jn]).all()   # BOTH masked
    assert np.isfinite(d.cube.y[4, :, jx]).all()       # one sensor ("[Sonde 6]", stripped): ids differ, never masked
    assert out["variables"]["turb_fnu_max"]["sites_affected"] == 1
    assert out["variables"]["temp_c_max"]["by_mean_missing_policy"]["pair"]["sites_affected"] == 2


def test_unknown_series_id_is_its_own_sensor(scen, tmp_path, monkeypatch):
    lab, vals = scen
    (tmp_path / "sites").mkdir()
    _write_tier(tmp_path / "sites", _ids(lab), vals)
    _catalog(lab, drop={(SITES[4], "temp_c_mean")}).to_parquet(tmp_path / "cat.parquet", index=False)
    monkeypatch.setattr(SM, "SITE_DIR", tmp_path / "sites")
    monkeypatch.setattr(SM, "CATALOG", tmp_path / "cat.parquet")
    d = _data(vals)
    out = SM.apply_same_sensor_mask(d, log=_quiet)
    assert out["catalog"]["site_days_unknown_sensor"]["temp_c_mean_ts"] == T
    assert np.isnan(d.cube.y[4, :, d.cube.var_index("temp_c_max")]).all()             # cannot be verified: masked
    assert np.isfinite(d.cube.y[4, :, d.cube.var_index("do_mgl_max")]).all()


def test_conflicting_catalog_rows_raise(scen, tmp_path, monkeypatch):
    lab, _vals = scen
    cat = _catalog(lab)
    bad = cat.iloc[[0]].assign(loc_web_ds="SOMEWHERE ELSE")
    pd.concat([cat, bad]).to_parquet(tmp_path / "cat.parquet", index=False)
    monkeypatch.setattr(SM, "CATALOG", tmp_path / "cat.parquet")
    with pytest.raises(ValueError, match="more than one loc_web_ds"):
        SM.sensor_catalog(SITES, FAMS)


def test_reads_only_ts_and_catalog_columns_of_cube_sites(tier, monkeypatch):
    import pyarrow.parquet as pq

    lab, vals = tier
    calls = []
    real = pq.read_table

    def spy(path, columns=None, **kw):
        calls.append((Path(path).stem, list(columns), kw.get("filters")))
        return real(path, columns=columns, **kw)

    monkeypatch.setattr(pq, "read_table", spy)
    d = _data(vals, sites=SITES[:3])
    SM.apply_same_sensor_mask(d, log=_quiet)
    tier_calls = [c for c in calls if c[0] != "dv_series_catalog"]
    cat_calls = [c for c in calls if c[0] == "dv_series_catalog"]
    assert {s for s, _, _ in tier_calls} == set(SITES[:3])                            # only the cube's own sites
    allowed = {"date"} | set(SM.ts_columns(FAMS))
    for _, cols, flt in tier_calls:
        assert set(cols) <= allowed and flt is not None
    assert len(cat_calls) == 1 and cat_calls[0][1] == SM.CATALOG_COLUMNS and cat_calls[0][2] is not None
    cat, info = SM.sensor_catalog(SITES[:3], FAMS)
    assert set(cat) == set(SITES[:3]) and info["n_sites"] == 3                       # no other site's row
    with pytest.raises(ValueError):
        SM.read_ts(SM.SITE_DIR / f"{SITES[0]}.parquet", ["temp_c_max"], DATES)          # a value column: refused
    r = SM.read_ts(SM.SITE_DIR / f"{SITES[0]}.parquet", ["temp_c_max_ts", "ph_mean_ts"], DATES)
    assert set(r) == {"temp_c_max_ts"} and r["temp_c_max_ts"].shape == (T,)            # rows after the cube: no
    assert list(r["temp_c_max_ts"]) == list(_ids(lab)[SITES[0]]["temp_c_max"])


def test_reserved_test_role_and_late_dates_are_refused_before_any_read(tier, monkeypatch):
    import pyarrow.parquet as pq

    lab, vals = tier
    calls = []
    for name in ("read_table", "read_schema"):
        real = getattr(pq, name)
        monkeypatch.setattr(pq, name, lambda *a, _r=real, _n=name, **k: (calls.append(_n), _r(*a, **k))[1])
    rid = min(reserved_ids())
    _write_tier(SM.SITE_DIR, {rid: _ids(lab)[SITES[0]]}, {rid: vals[SITES[0]]}, sites=[rid])   # a readable file
    d = _data(vals)
    d.cube.sites[1] = rid
    with pytest.raises(ReservedSiteError):
        SM.apply_same_sensor_mask(d, log=_quiet)
    with pytest.raises(ReservedSiteError):
        SM.sensor_catalog([rid], FAMS)
    d = _data(vals, roles=["train", "test", "train", "val", "train"])
    with pytest.raises(PermissionError):
        SM.apply_same_sensor_mask(d, log=_quiet)
    late = pd.date_range("2023-09-01", "2023-10-05", freq="D")
    fake = SimpleNamespace(cube=Cube(SITES[:1], late, ["temp_c_max"], np.full((1, len(late), 1), np.nan, np.float32),
                                     np.zeros((1, len(late), 1), bool)), roles=np.array(["train"]), _bl={}, _rows={})
    with pytest.raises(PermissionError):
        SM.apply_same_sensor_mask(fake, log=_quiet)
    assert calls == []
    assert SM.LAST_DATE == pd.Timestamp("2023-09-30")


def test_idempotent(tier):
    _lab, vals = tier
    d = _data(vals)
    a = SM.apply_same_sensor_mask(d, log=_quiet)
    y1 = d.cube.y.copy()
    b = SM.apply_same_sensor_mask(d, log=_quiet)
    np.testing.assert_array_equal(d.cube.y, y1)
    for v in a["variables"]:
        ca, cb = dict(a["variables"][v]), dict(b["variables"][v])
        assert ca.pop("site_days_newly_masked") == ca["site_days_masked"] > 0
        assert cb.pop("site_days_newly_masked") == 0
        assert ca == cb
    rec = SM.recompute_after_mask(d, log=_quiet)
    y2, rs = d.cube.y.copy(), d.ref_issue_start.copy()
    SM.apply_same_sensor_mask(d, log=_quiet)                       # a no-op now: keeps the rebuilt issue rule
    np.testing.assert_array_equal(d.cube.y, y2)
    assert d.ref_issue_start is not None and np.array_equal(d.ref_issue_start, rs)
    assert SM.recompute_after_mask(d, log=_quiet) is rec


def test_contract_mask_before_rows_tensors_and_features(tier):
    _lab, vals = tier
    d = _data(vals)
    d._rows[("temp_c_mean", "train")] = object()
    with pytest.raises(RuntimeError, match="before any baseline"):
        SM.apply_same_sensor_mask(d, log=_quiet)
    d = _data(vals)
    d._bl["temp_c_mean"] = object()
    with pytest.raises(RuntimeError, match="before any baseline"):
        SM.apply_same_sensor_mask(d, log=_quiet)
    d = _data(vals)
    with pytest.raises(RuntimeError, match="has not been applied"):
        SM.recompute_after_mask(d, log=_quiet)
    SM.apply_same_sensor_mask(d, log=_quiet)
    si, ti = np.array([0]), np.array([T - 1])
    # until recompute_after_mask, the issue rule is unbuilt: no row, tensor (V2Tensors reads ref_issue_start) or
    # clim_usable-blanked feature can be built from the stale reference windows
    assert d.ref_issue_start is None
    with pytest.raises(RuntimeError, match="issue rule not built"):
        d.issue_ok("temp_c_max", si, ti)
    with pytest.raises(RuntimeError, match="issue rule not built"):
        PR.clim_usable(d, si, ti)
    SM.recompute_after_mask(d, log=_quiet)
    assert d.issue_ok("temp_c_max", si, ti).shape == (1,)
    d._rows[("temp_c_max", "train")] = object()
    with pytest.raises(RuntimeError, match="before any baseline"):  # a late mask (after rows) is refused
        SM.apply_same_sensor_mask(d, log=_quiet)


@pytest.mark.parametrize("policy", ["mask", "pair"])
def test_recompute_equals_masking_before_the_prepare_steps(tier, policy):
    lab, vals = tier
    a = _data(vals)                                                # prepare_v2's steps on the unmasked cube ...
    SM.apply_same_sensor_mask(a, log=_quiet, mean_missing=policy)  # ... then the mask and the recompute
    rec = SM.recompute_after_mask(a, log=_quiet)
    first = {s: dict(vals[s]) for s in SITES}                      # the same steps on a cube masked FIRST
    for s in SITES:
        for f in FAMS:
            e = _expected(lab[s], f, policy)
            for st in ("min", "max"):
                if f"{f}_{st}" in first[s]:
                    first[s][f"{f}_{st}"] = np.where(e[st], np.nan, first[s][f"{f}_{st}"]).astype(np.float32)
    b = _data(first)
    assert a.cube.variables == b.cube.variables
    np.testing.assert_array_equal(a.cube.y, b.cube.y)              # incl. do_amp_mgl and temp_c_7dadm
    np.testing.assert_array_equal(a.cube.prov, b.cube.prov)
    np.testing.assert_array_equal(a.clim_mean, b.clim_mean)
    np.testing.assert_array_equal(a.clim_std, b.clim_std)
    np.testing.assert_array_equal(a.ref_issue_start, b.ref_issue_start)
    assert rec["derived"]["do_amp_mgl"]["site_days_masked"] > 0
    assert rec["derived"]["temp_c_7dadm"]["site_days_masked"] > 0
    rw = rec["reference_window"]
    assert rw["temp_c_max"]["site_vars_issue_start_later"] >= 1    # site 3: its first 200 T-max days are masked
    assert rw["temp_c_7dadm"]["site_vars_issue_start_changed"] >= 1
    assert set(rw) == MINMAX | {"do_amp_mgl", "temp_c_7dadm"}      # every other variable came back bitwise identical


def test_sites_kept_only_by_minmax_are_reported(tier):
    _lab, vals = tier
    d = _data(vals)
    SM.apply_same_sensor_mask(d, log=_quiet, mean_missing="mask")
    r = SM.recompute_after_mask(d, log=_quiet)["site_retention"]
    assert r == {"n_sites_checked": 4, "n_sites_prepare_data_would_drop": 1, "n_of_those_with_a_usable_issue_day": 0}
    assert (d.ref_issue_start[1] >= PR.NEVER).all()                # site 2 (T min/max only) keeps no issue day
    d = _data(vals)
    SM.apply_same_sensor_mask(d, log=_quiet, mean_missing="pair")
    assert SM.recompute_after_mask(d, log=_quiet)["site_retention"]["n_sites_prepare_data_would_drop"] == 0


def test_cube_value_without_tier_ts_raises(tier):
    _lab, vals = tier
    d = _data(vals)
    d.cube.y[1, 1500, d.cube.var_index("temp_c_max")] = 20.0       # site 2 has no T-max series after day 1099
    with pytest.raises(RuntimeError, match="cube and tier differ"):
        SM.apply_same_sensor_mask(d, log=_quiet)
