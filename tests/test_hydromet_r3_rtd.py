# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""R-TDc in the round-3 schema (``sentinel.hydromet_sota.r3.rtd``): fold index sets and schema inputs."""

import dataclasses
import types

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from sentinel.hydromet_sota.r3 import loro as L  # noqa: E402
from sentinel.hydromet_sota.r3 import rtd as RT  # noqa: E402


@dataclasses.dataclass
class _V2:
    fit_idx: np.ndarray
    inner_idx: np.ndarray
    final_fit_idx: np.ndarray
    grab_fit_idx: np.ndarray
    grab_inner_idx: np.ndarray
    inst_val: np.ndarray
    inst_hour: np.ndarray


def _r(S=60, T=10, seed=0):
    rs = np.random.default_rng(seed)
    region = np.array(["R1", "R2", "R3"])[np.arange(S) % 3]
    kind = np.array(["final_sonde", "lever_usgs", "grab"])[(np.arange(S) // 3) % 3]
    basin = np.array([f"{(i // 2) % 20:04d}" for i in range(S)])
    v2 = _V2(*(np.array([], int) for _ in range(5)), rs.normal(size=(S, T, 2)).astype("float32"),
             np.full((S, T, 2), 12.0, "float32"))
    return RT.R3V2(v2, [f"s{i}" for i in range(S)], kind, region, basin, pd.DataFrame(), {})


@pytest.mark.parametrize("form", ["fixed", "published"])
def test_fold_sets_respect_region_and_early_stopping_groups(form):
    r = _r()
    v2f, es, scored = RT.fold_v2(r, "R2", form)
    fit_all, es_ref, scored_ref = L.fold_sets(r, "R2")
    np.testing.assert_array_equal(es, es_ref)
    np.testing.assert_array_equal(scored, scored_ref)
    used = np.r_[v2f.fit_idx, v2f.inner_idx, v2f.final_fit_idx, v2f.grab_fit_idx, v2f.grab_inner_idx].astype(int)
    assert not (r.region[used] == "R2").any()                              # nothing of the held-out region
    assert set(r.kind[v2f.fit_idx]) <= {"final_sonde", "lever_usgs"}
    assert set(r.kind[v2f.final_fit_idx]) <= {"final_sonde"} and set(r.kind[v2f.inner_idx]) <= {"final_sonde"}
    es_groups = {r.basin_group[i] for i in np.setdiff1d(np.flatnonzero(r.region != "R2"), fit_all)}
    assert not ({r.basin_group[i] for i in np.r_[v2f.fit_idx, v2f.grab_fit_idx].astype(int)} & es_groups)
    if form == "published":
        assert len(v2f.grab_fit_idx) == 0 and len(v2f.grab_inner_idx) == 0 and np.isnan(v2f.inst_val).all()
    else:
        assert len(v2f.grab_fit_idx) > 0 and set(r.kind[v2f.grab_fit_idx]) == {"grab"}
        assert {r.basin_group[i] for i in v2f.grab_inner_idx} <= es_groups


def test_schema_inputs_shapes_and_reference_standardisation():
    S, T = 8, 30
    rs = np.random.default_rng(1)
    dates = pd.date_range("2006-01-01", periods=T, freq="D")
    v2 = types.SimpleNamespace(data=types.SimpleNamespace(forc=rs.normal(5, 3, (S, T, 13)), dates=dates),
                               solar=rs.uniform(0, 1, (S, T, 4)))
    static = pd.DataFrame({"elev_m": np.ones(S), "UPLAND_SKM": rs.uniform(1, 1e4, S), "ele_mt_cav": rs.uniform(0, 900, S)})
    dyn, st, dn, sn = RT.r3_inputs(v2, static, np.arange(4))
    assert dyn.shape == (S, T, 11 + 4 + 4) and st.shape == (S, 2) and len(dn) == 19 and sn == ["UPLAND_SKM", "ele_mt_cav"]
    np.testing.assert_allclose(dyn[:4, :, :11].reshape(-1, 11).mean(0), 0, atol=1e-5)
    np.testing.assert_allclose(st[:4].mean(0), 0, atol=1e-5)
    assert np.isfinite(dyn).all() and np.isfinite(st).all()
