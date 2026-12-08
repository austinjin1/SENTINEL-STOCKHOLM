# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""G1c-Ta's hour-resolved members (``sentinel.hydromet_sota.r3.gbm_c_ta``; synthetic arrays only)."""

import numpy as np
import pytest

pytest.importorskip("lightgbm")

from sentinel.hydromet_sota.gso_mt import gbm_ref as G  # noqa: E402
from sentinel.hydromet_sota.gso_mt.data import fit_scales  # noqa: E402
from sentinel.hydromet_sota.gso_mt.synthetic import synth_v2  # noqa: E402
from sentinel.hydromet_sota.r3 import gbm_c as GC  # noqa: E402
from sentinel.hydromet_sota.r3 import gbm_c_ta as TA  # noqa: E402
from sentinel.models.hydromet.features import FeatureSet  # noqa: E402


def tiny():
    return G.lgbm_config({"num_leaves": 7, "n_estimators": 40, "min_child_samples": 5, "early_stopping_rounds": 10,
                          "learning_rate": 0.2, "no_inner_n_estimators": 30}, n_jobs=1)


@pytest.fixture(scope="module")
def v2():
    return synth_v2(8, 3, 6, 3, seed=1)


@pytest.fixture(scope="module")
def fs_full(v2):
    return G.v2_inputs(FeatureSet.build(v2.data, lag=0), v2.solar, None)


@pytest.fixture(scope="module")
def fs_ta(fs_full):
    return GC.restrict_ta(fs_full)


def _all_rows(fs):
    S, T = fs.dyn.shape[:2]
    si, ti = np.meshgrid(np.arange(S), np.arange(T), indexing="ij")
    return si.ravel(), ti.ravel()


def test_the_frozen_inst_model_cannot_be_built_on_g1c_ta_inputs(fs_ta):
    assert "f_srad_wm2_m1" not in fs_ta.dyn_names and all(c in fs_ta.dyn_names for c in TA.SRAD_FROM)
    with pytest.raises(ValueError, match="f_srad_wm2_m1"):
        G.InstGBM("T", fs_ta.columns(), tiny())                       # the v6 defect, reproduced
    m = TA.InstGBMTa("T", fs_ta.columns(), tiny())
    assert [m.columns[i] for i in m.ix] == list(TA.TA_INTERACT)


def test_the_rebuilt_srad_equals_the_forcing_feature_wherever_the_clip_does_not_bind(fs_full):
    cols = fs_full.columns()
    si, ti = _all_rows(fs_full)
    base = fs_full.design_matrix(si, ti, cols)
    x3 = TA.InstGBMTa("T", cols, tiny()).x3(base)
    frozen = base[:, [cols.index(c) for c in G.INTERACT]]
    np.testing.assert_array_equal(x3[:, :2], frozen[:, :2])             # tmax and tmin are the frozen columns
    cloud = base[:, cols.index("f_solar_cloud_ratio")]
    rso = base[:, cols.index("f_solar_clearsky_wm2")]
    ok = np.isfinite(frozen[:, 2]) & (cloud < 1.2 - 1e-6)
    assert ok.sum() > 1000                                             # not vacuous
    np.testing.assert_allclose(x3[ok, 2], frozen[ok, 2], rtol=1e-5, atol=1e-3)
    clip = np.isfinite(frozen[:, 2]) & ~ok
    np.testing.assert_allclose(x3[clip, 2], 1.2 * rso[clip], rtol=1e-5)    # 1.2 x clear-sky where the clip binds
    assert (x3[clip, 2] <= frozen[clip, 2] * (1 + 1e-5)).all()
    assert np.array_equal(np.isnan(x3[:, 2]), np.isnan(frozen[:, 2]))    # missing srad stays missing


def test_a_g1c_ta_derived_candidate_fits_and_predicts_through_the_production_path(v2, fs_ta):
    sc = fit_scales(v2)
    with TA.installed():
        assert G.InstGBM is TA.InstGBMTa
        ref = GC.fit_candidate("g1c_ta", ("derived", 300, 0.5), v2, fs_ta, sc, tiny(), 0, log=lambda *_: None)
    assert G.InstGBM is TA.FROZEN
    assert set(ref.inst) == {("T", 300, 0.5), ("DO", 300, 0.5)}
    assert all(type(m) is TA.InstGBMTa for m in ref.inst.values())
    for m in ref.info["members"]["inst"].values():
        assert m["interaction"] == TA.InstGBMTa.interaction
        assert m["n_columns"] == len(fs_ta.columns()) + G.N_EXTRA        # the frozen block width
    idx = np.asarray(v2.inner_idx, int)
    p = GC.predict_scored(ref, fs_ta, idx, fs_ta.dyn.shape[1])
    for k in ("tw", "d7", "do_mean", "do_min"):                         # the four targets (predict_daily fills PRIMARY)
        assert p[k].shape == (len(idx), fs_ta.dyn.shape[1]) and np.isfinite(p[k]).mean() > 0.5


def test_mean_over_agrees_with_the_hour_resolved_design(v2, fs_ta):
    m = TA.InstGBMTa("T", fs_ta.columns(), tiny()).fit(v2, fs_ta, cap=300, share=0.5, log=lambda *_: None)
    si, ti = _all_rows(fs_ta)
    si, ti = si[::97], ti[::97]
    hours = (3.5, 9.5, 15.5)
    got = m.mean_over(fs_ta, si, ti, hours)
    want = np.mean([m.model.predict(m.design(fs_ta, si, ti, np.full(len(si), h), np.zeros(len(si))))
                    for h in hours], axis=0)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)


def test_installed_restores_the_frozen_class_on_error_and_refuses_to_stack():
    with pytest.raises(KeyError):
        with TA.installed():
            raise KeyError("x")
    assert G.InstGBM is TA.FROZEN
    with TA.installed():
        with pytest.raises(RuntimeError, match="not the frozen class"):
            with TA.installed():
                pass
    assert G.InstGBM is TA.FROZEN
