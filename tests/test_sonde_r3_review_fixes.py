# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Tests of the fixes to the review of code-pin entry 08 (F1, F5, F9, F10). Each fails on entry 08's code."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sentinel.models.sonde_r3 import hx_data as HD
from sentinel.models.sonde_r3.hx_data import HX_VARS, HXHourly, HXTensors, N_FC_CH

REPO = Path(__file__).resolve().parents[1]
S, T = 3, 900


class FakeTen:
    variables = ["a", "b", "c"]

    def __init__(self):
        self.data = SimpleNamespace(cube=SimpleNamespace(sites=["A", "B", "C"],
                                                         dates=pd.date_range("2015-01-01", periods=T, freq="D")))

    def batch(self, si, ti, use):
        n = len(si)
        return {"x_dyn": np.zeros((n, 365, 9 + 2), np.float32), "x_hourly": np.zeros((n, 336, 16), np.float32)}


def _hxt(seed=0):
    r = np.random.default_rng(seed)
    V = len(HX_VARS)
    x = (10 + 2 * r.normal(size=(S, T * 24, V))).astype(np.float32)
    cm = np.full((S, V, 24, 12), 10.0, np.float32)
    cs = np.full_like(cm, 2.0)
    cs[0, 0, 5, :] = 1e-6                                          # a degenerate temperature cell (hour 5)
    hx = HXHourly(d0=pd.Timestamp("2015-01-01"), T=T, x=x, clim_mean=cm, clim_sd=cs,
                  ref_end_day=np.array([[100] * V, [100] * V, [500] * V]), has=np.ones(S, bool))
    h = HXTensors(FakeTen(), hx, np.array([40.0, 41.0, 42.0]), np.array([-90.0, -91.0, -92.0]), {})
    prod = np.zeros((S, T, 7, 5), np.float32)
    from sentinel.models.sonde_v2.nwp import F_IDX
    prod[..., F_IDX["tmax_c"]], prod[..., F_IDX["tmin_c"]], prod[..., F_IDX["srad_wm2"]] = 20.0, 8.0, 200.0
    h.set_raw_product("train", prod)
    return h


def _rows(n=600, seed=1):
    r = np.random.default_rng(seed)
    return r.integers(0, S, n), r.integers(200, T - 10, n)


def test_f1_floor_is_required_bounds_z_and_is_reported():
    h = _hxt()
    si, ti = _rows()
    with pytest.raises(RuntimeError, match="scale floor not set"):
        h.hourly_targets(si, ti)
    info = h.set_scale_floor((si, ti))
    t = info["per_variable"]["temp_c_mean"]
    assert abs(t["floor"] - 0.05 * t["pooled_raw_sd"]) < 1e-9 and 0.05 < t["floor"] < 0.2
    assert t["n_sites_floored"] == 1 and t["max_abs_z_before"] > 1e4 and t["max_abs_z_after"] < 300
    assert t["n_sites_cell_sd_below_sensor_resolution"] == 1          # counts only; nothing dropped
    out = h.hourly_targets(si, ti)
    assert np.nanmax(np.abs(out["yh"])) < 300
    j = HX_VARS.index("temp_c_mean")
    assert (out["yh_cs"][..., j] >= h.sd_floor[j] * (1 - 1e-6)).all()  # the floored SD is what back-transforms use
    ym = out["yh_cm"] + out["yh_cs"] * out["yh"]
    tgt = (ti[:, None] + 1) * 24 + np.asarray(HD.LEADS_H)[None, :] - 1
    raw = h.hx.x[si[:, None], tgt]
    ok = np.isfinite(out["yh"])
    assert np.allclose(ym[ok], raw[ok], atol=1e-3)                    # exact round trip on the floored scale


def test_f5_hindcast_and_decoder_channels():
    h = _hxt()
    si, ti = np.array([0, 2, 2]), np.array([300, 300, 600])          # site 2's window ends on day 500
    h.set_scale_floor(_rows())
    b = h.batch(si, ti, "train")
    V = len(HX_VARS)
    assert b["x_hourly"].shape == (3, 336, 16 + V + 2) and b["x_dyn"].shape == (3, 365, 12)
    assert b["fc_h"].shape == (3, 72, N_FC_CH) and N_FC_CH == 9 and HD.FC_NWP_CHANNELS == (0, 1, 2, 7)
    anom = b["x_hourly"][..., 16:16 + V]
    assert np.abs(anom[0]).sum() > 0 and np.abs(anom[1]).sum() == 0 and np.abs(anom[2]).sum() > 0   # V24 blanking
    elev, dlen = b["x_hourly"][..., 16 + V], b["x_hourly"][..., 16 + V + 1]
    assert (np.abs(elev) <= 1).all() and elev.max() > 0.3 and ((dlen > 0.3) & (dlen < 0.8)).all()
    assert ((b["fc_h"][..., 8] > 0.3) & (b["fc_h"][..., 8] < 0.8)).all()     # day length / 24 in the decoder
    assert int(b["v_daily"]) == 3


def _script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / ("data" if "manifest" in name else "train")
                                                  / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def test_f9_manifest_hashes_only_train_val_non_reserved_site_files(tmp_path, monkeypatch):
    m = _script("sonde_r3_tier_manifest")
    from sentinel.data import reserved
    monkeypatch.setattr(reserved, "reserved_ids", lambda: frozenset({"R1"}))
    root = tmp_path / "tier"
    (root / "sites").mkdir(parents=True)
    for s_ in ("T1", "V1", "X1", "R1"):
        (root / "sites" / f"{s_}.parquet").write_bytes(s_.encode())
    (root / "index.parquet").write_bytes(b"all sites")
    keep, others = m.eligible(root, {"T1": "train", "V1": "val", "X1": "test", "R1": "train"})
    assert [p.stem for p in keep] == ["T1", "V1"] and others == ["index.parquet"]


def test_f10_snapshot_gate_and_folds_row(tmp_path):
    m = _script("sonde_r3_cv")
    from sentinel.models.sonde_r3 import guard as G
    man = tmp_path / "sonde_hourly_round3.json"
    with pytest.raises(SystemExit, match="not finalised"):
        m.snapshot_gate({"verify": {}}, manifest=man)
    man.write_text("{}")
    with pytest.raises(SystemExit, match="does not pin"):
        m.snapshot_gate({"verify": {}}, manifest=man)
    rec = G.pin_record(man, "file")
    assert m.snapshot_gate({"verify": {str(man): rec}}, manifest=man) == rec["sha256"]
    man.write_text('{"x": 1}')
    with pytest.raises(SystemExit, match="differs"):
        m.snapshot_gate({"verify": {str(man): rec}}, manifest=man)
    reg = tmp_path / "registry.jsonl"
    reg.write_text(json.dumps({"id": "r1", "experiment": "sonde_r3/folds", "extra": {"folds_sha256": "abc"}}) + "\n")
    assert m.check_folds_row({"sha256": "abc"}, registry_path=reg) == "r1"
    with pytest.raises(SystemExit, match="folds.json sha"):
        m.check_folds_row({"sha256": "abd"}, registry_path=reg)


def test_cached_month_lookup_equals_pandas():                           # entry 16: speed only, identical values
    h = _hxt()
    r = np.random.default_rng(5)
    hours = r.integers(0, T * 24, size=(50, 336))
    old = (h.hx.d0 + pd.to_timedelta(np.clip(hours, 0, None).ravel() // 24, unit="D")).month.to_numpy().reshape(
        hours.shape) - 1
    new = HD._month_of_day(h.hx, int(hours.max()) // 24 + 1)[hours // 24]
    assert np.array_equal(old, new)
    for j in range(len(HX_VARS)):
        m_, s_ = HD._clim_at(h.hx, np.zeros(50, np.int64), j, hours)
        ref_m = h.hx.clim_mean[0, j][hours % 24, old]
        assert np.array_equal(m_, ref_m)
