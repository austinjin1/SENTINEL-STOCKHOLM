# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""England-form model states (sentinel/models/microbe_ea/models.py). SYNTHETIC data only."""

import types

import numpy as np
import pandas as pd
import pytest

from sentinel.models.microbe import features as F
from sentinel.models.microbe import prefit as PF
from sentinel.models.microbe import wa as WA
from sentinel.models.microbe.design import Design
from sentinel.models.microbe_ea import models as M
from tests.microbe_synth import lodo_folds, make_design

TARGETS = ["log_sc", "ph"]


@pytest.fixture(scope="module")
def synth():
    d, _ = make_design(seed=9, n_domains=4, sites_per_domain=2, per_site=8, n_units=60)
    tr, te = lodo_folds(d.samples)[0]
    return d, tr, te


def _thin(d, te, keep_share=0.5, seed=0):
    """An 'England-like' design: the test samples only, with half of their sequences removed (NEON labels absent)."""
    tok = d.tokens[d.tokens["sample_id"].isin(set(te))]
    seqs = np.array(sorted(tok["seq_id"].unique()))
    keep = set(np.random.default_rng(seed).choice(seqs, int(len(seqs) * keep_share), replace=False))
    tok = tok[tok["seq_id"].isin(keep)].reset_index(drop=True)
    return Design(d.samples.loc[te], tok, d.sequences, d.holdout_rule, False)


def test_doy_context_equals_the_doy_columns_of_the_neon_context(synth):
    d, tr, _ = synth
    np.testing.assert_array_equal(M.doy_context(d.samples, tr), F.context_features(d.samples, tr)[0][:, :2])


def test_wapls_state_reproduces_wa_fit_predict_exactly(synth):
    d, tr, te = synth
    ref = WA.fit_predict("wa_pls", d, tr, te, targets=TARGETS)
    st = M.fit_wapls(d, tr, targets=TARGETS)
    np.testing.assert_allclose(M.predict_wapls(st, d, te)[TARGETS].to_numpy(float), ref[TARGETS].to_numpy(float),
                               rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", ("xgb_v4mr", "xgb_v4clr_3000"))
def test_vm_features_equal_prefit_features_when_every_label_is_present(synth, name):
    d, tr, te = synth
    st = PF.fit_state(name, d, tr, targets=TARGETS, seed=0, n_jobs=1, params=M.OFF)
    ref, _ = PF._vm_features(st.feat, name, d, te, False, {**PF.B.DEFAULTS, **M.OFF}, False)
    np.testing.assert_array_equal(M.vm_features(st, d, te), ref)
    np.testing.assert_array_equal(M.predict_any(st, d, te).to_numpy(float),
                                  PF.predict_state(st, d, te, params=M.OFF).to_numpy(float))


def test_absent_neon_labels_are_zero_columns_not_errors(synth):
    d, tr, te = synth
    st = M.fit_any("xgb_v4mr", d, tr, targets=TARGETS, seed=0, n_jobs=1)
    ea = _thin(d, te)
    with pytest.raises(PF.PrefitError):
        PF.predict_state(st, ea, te, params=M.OFF)
    p = M.predict_any(st, ea, te)
    assert np.isfinite(p[TARGETS].to_numpy(float)).all()
    for name in ("xgb_v4clr", "ridge_v4clr", "xgb_v4clr_150", "wa_pls"):     # B tables and WA-PLS reindex too
        s2 = M.fit_any(name, d, tr, targets=TARGETS, seed=0, n_jobs=1)
        assert np.isfinite(M.predict_any(s2, ea, te)[TARGETS].to_numpy(float)).all()


@pytest.mark.parametrize("name", ("xgb_v4clr_tuned", "xgb_v4mr_tuned"))
def test_tuned_twins_select_from_the_w6_grid_and_predict(synth, name):
    d, tr, te = synth
    st = M.fit_any(name, d, tr, targets=TARGETS, seed=0, n_jobs=1)
    assert not st.descriptors and st.meta["twin"] == name
    assert all(m[0] == "est" and m[2] in PF.B.TUNE_GRIDS["xgb_clr_tuned"] for m in st.models.values())
    assert np.isfinite(M.predict_any(st, d, te)[TARGETS].to_numpy(float)).all()


@pytest.mark.parametrize("name", ("ridge_doy", "xgb_clr_context", "rf_clr_context", "xgb_v4clr_context",
                                  "xgb_v4clr_150"))
def test_simple_forms_read_training_rows_only(synth, name):
    d, tr, te = synth
    a = M.fit_any(name, d, tr, targets=TARGETS, seed=0, n_jobs=1)
    S = d.samples.copy()
    S.loc[te, TARGETS] = 1e6
    S.loc[:, ["latitude", "longitude", "elevation"]] = 0.0          # coordinates never enter an England form
    d2 = Design(S, d.tokens, d.sequences, d.holdout_rule, False)
    b = M.fit_any(name, d2, tr, targets=TARGETS, seed=0, n_jobs=1)
    np.testing.assert_array_equal(M.predict_any(a, d, te).to_numpy(float), M.predict_any(b, d2, te).to_numpy(float))


def test_v150_units_are_keyed_by_the_first_150_bp(synth):
    d, _, _ = synth
    t = M.tokens_for(d, "v4_150")
    t4 = M.tokens_for(d, "v4")
    assert t["v4_150"].notna().sum() == t4["v4"].notna().sum()
    assert t["v4_150"].dropna().nunique() <= t4["v4"].dropna().nunique()


def test_descriptors_are_off_in_every_prefit_form(synth):
    d, tr, _ = synth
    for name in ("ridge_v4clr", "xgb_v4clr", "xgb_clr", "rf_clr_tuned", "xgb_v4mr"):
        assert M.fit_any(name, d, tr, targets=TARGETS, seed=0, n_jobs=1).descriptors is False
    with pytest.raises(ValueError):
        M.fit_any("context_ridge", d, tr, targets=TARGETS)


def test_dev06_tabpfn_is_refused_everywhere(synth):
    """No TabPFN anywhere (deviations 05/06; failing before the change): fit_any and predict_any refuse every TabPFN
    model, so no England path can fit or run it. It replaces the TabPFN state and pin tests (England review E3)."""
    d, tr, _ = synth
    for name in M.TABPFN:
        with pytest.raises(ValueError, match="TabPFN"):
            M.fit_any(name, d, tr, targets=TARGETS)
        with pytest.raises(ValueError, match="TabPFN"):              # refused by name (England re-check Z-4)
            M.predict_any(types.SimpleNamespace(name=name), d, tr[:3])


def test_combine_averages_members_and_aligns_seeds():
    idx = pd.Index(["a", "b"], name="sample_id")
    f = lambda v: pd.DataFrame({"ph": v}, index=idx)          # noqa: E731
    frames = {"ridge_x": {0: f([1.0, 1.0])}, "xgb_x": {0: f([2.0, 2.0]), 1: f([4.0, 4.0]), 2: f([6.0, 6.0])}}
    mean, per = M.combine("ens_ridge_x+xgb_x", frames)
    assert mean["ph"].tolist() == [2.5, 2.5]
    assert {s: v["ph"].iloc[0] for s, v in per.items()} == {0: 1.5, 1: 2.5, 2: 3.5}
    m1, p1 = M.combine("xgb_x", frames)
    assert m1["ph"].tolist() == [4.0, 4.0] and sorted(p1) == [0, 1, 2]
    with pytest.raises(KeyError):
        M.combine("ens_ridge_x+missing", frames)


def test_z4_the_dead_tabpfn_code_is_gone():
    """England re-check Z-4 (fails on 889ac6dba6e1): the unreachable TabPFN functions and state are removed, so no
    England path can reach TabPFN code. ``tabpfn_pin.py`` stays (deviations 05 §4)."""
    for name in ("fit_tabpfn", "predict_tabpfn", "TabPFNState", "_tabpfn_X", "tabpfn_features"):
        assert not hasattr(M, name), name
