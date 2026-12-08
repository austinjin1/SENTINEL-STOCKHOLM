# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The Warren et al. recipe as the England comparator (sentinel/models/microbe_ea/warren.py). SYNTHETIC data only."""

import numpy as np
import pandas as pd
import pytest

from sentinel.models.microbe_ea import warren as WR
from tests.microbe_synth import lodo_folds, make_design


@pytest.fixture(scope="module")
def synth():
    d, _ = make_design(seed=5, n_domains=4, sites_per_domain=2, per_site=8, n_units=60)
    tr, te = lodo_folds(d.samples)[0]
    return d, tr, te


def test_relative_abundance_uses_all_reads_and_skips_unassigned(synth):
    d, tr, _ = synth
    rel = WR.genus_relab(d, tr[:5])
    assert (rel.sum(1) < 1.0).all()                # the unassigned reads and the short sequence are in the total
    assert (rel.to_numpy() >= 0).all()


def test_filter_drops_rare_and_low_prevalence_genera():
    rel = pd.DataFrame({"common": [0.5] * 12, "rare_prev": [0.5] * 5 + [0.0] * 7, "tiny": [1e-7] * 12})
    assert WR.fit_filter(rel) == ["common"]


def test_published_hyperparameters_are_used_for_ton(synth):
    d, tr, te = synth
    st = WR.fit_state("xgb", d, tr, {"log_no3": "ton"}, seed=1, n_jobs=1)
    assert st.source["log_no3"] == "published:ton" and st.params["log_no3"]["min_child_weight"] == 5
    st2 = WR.fit_state("rf", d, tr, {"log_no3": "ton"}, seed=1, n_jobs=1)
    assert st2.params["log_no3"]["min_samples_split"] == 9 and st2.params["log_no3"]["n_estimators"] == 400
    p = WR.predict_state(st, d, te)
    assert p.shape == (len(te), 1) and np.isfinite(p["log_no3"]).all()


def test_filter_and_fit_see_training_rows_only(synth):
    d, tr, te = synth
    a = WR.fit_state("xgb", d, tr, {"log_no3": "ton"}, seed=0, n_jobs=1)
    S = d.samples.copy()
    S.loc[te, "log_no3"] = 1e6
    d2 = type(d)(S, d.tokens, d.sequences, d.holdout_rule, False)
    b = WR.fit_state("xgb", d2, tr, {"log_no3": "ton"}, seed=0, n_jobs=1)
    assert a.genera == b.genera
    np.testing.assert_array_equal(WR.predict_state(a, d, te).to_numpy(), WR.predict_state(b, d2, te).to_numpy())


def test_search_runs_the_authors_settings_on_a_small_budget(synth, monkeypatch):
    d, tr, _ = synth
    monkeypatch.setitem(WR.SEARCH, "n_iter", 3)
    monkeypatch.setitem(WR.SEARCH, "cv", 3)
    st = WR.fit_state("xgb", d, tr, {"ph": "search"}, seed=0, n_jobs=1)
    assert st.source["ph"] == "search" and set(st.params["ph"]) <= set(WR.xgb_space())


def test_a_variant_key_fits_the_same_head_with_the_nitrate_values(synth):
    d, tr, te = synth
    st = WR.fit_state("rf", d, tr, {"log_no3": "ton", "log_no3:nitrate": "nitrate"}, seed=0, n_jobs=1)
    assert st.params["log_no3:nitrate"]["min_samples_split"] == 5 and st.source["log_no3:nitrate"] == "published:nitrate"
    assert list(WR.predict_state(st, d, te).columns) == ["log_no3", "log_no3:nitrate"]
