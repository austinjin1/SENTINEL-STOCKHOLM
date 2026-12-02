"""Tests for the selection report: the stamped rule unchanged, the uncertainty beside it, and
the reading rule. Synthetic scores and residuals only."""

from __future__ import annotations

import numpy as np
import pytest

from sentinel.models.chemtox import arch_v2_selection as S


def _scores(track="T1", n=6, seed=0, gap=0.02):
    rng = np.random.default_rng(seed)
    folds = S.TRACK_FOLDS[track]
    out = {}
    for i in range(n):
        base = 1.0 + gap * i
        out[("rx_lightgbm", i)] = {f: base + rng.normal(0, 0.005) for f in folds}
    return out


def test_rank_is_lowest_mean_then_worst_fold_and_ignores_the_t6b_fold():
    sc = _scores("T6")
    for k in sc:
        sc[k][S.T6B_FOLD] = 99.0          # present but must not enter the mean
    r = S.rank(sc, track="T6")
    assert r[0].key == ("rx_lightgbm", 0)
    assert all(f != S.T6B_FOLD for f in r[0].per_fold)
    assert [x.mean for x in r] == sorted(x.mean for x in r)
    # tie on the mean -> worst fold decides
    tie = {("a", 0): {"G0": 1.0, "G1": 1.2, "G2": 1.0, "G3": 1.0},
           ("b", 0): {"G0": 1.05, "G1": 1.05, "G2": 1.05, "G3": 1.05}}
    assert S.rank(tie, track="T1")[0].key == ("b", 0)


def test_rank_refuses_a_configuration_missing_a_fold():
    sc = _scores()
    del sc[("rx_lightgbm", 2)]["G3"]
    with pytest.raises(S.SelectionError, match="missing"):
        S.rank(sc, track="T1")


def test_fold_sign_count_is_a_count_not_a_test():
    r = S.rank(_scores(), track="T1")
    cmp = S.paired_fold_comparison(r[0], r[1:3])
    assert cmp[0]["n_folds"] == 4 and 0 <= cmp[0]["winner_better_on_folds"] <= 4
    assert "not a test" in cmp[0]["note"]


def test_unit_bootstrap_separates_a_real_gap_and_not_a_null_one():
    rng = np.random.default_rng(1)
    n_units, rows_per = 300, 20
    units = np.repeat(np.arange(n_units), rows_per)
    base = rng.normal(0, 1.0, units.size)
    same = base + rng.normal(0, 0.05, units.size)             # same model, tiny noise
    worse = base * 1.25                                      # clearly larger residuals
    b_same = S.paired_unit_bootstrap(same, base, units, B=1000)
    b_worse = S.paired_unit_bootstrap(worse, base, units, B=1000)
    assert not b_same["excludes_zero"]
    assert b_worse["excludes_zero"] and b_worse["point_difference"] > 0
    assert b_worse["clustering"] == "holdout_unit" and b_worse["n_units"] == n_units


def test_unit_bootstrap_refuses_unpaired_or_degenerate_input():
    with pytest.raises(S.SelectionError):
        S.paired_unit_bootstrap(np.ones(5), np.ones(4), np.arange(5))
    with pytest.raises(S.SelectionError, match="fewer than two"):
        S.paired_unit_bootstrap(np.ones(5), np.zeros(5), np.zeros(5))


def test_selection_report_keeps_the_winner_and_names_the_indistinguishable_set():
    rng = np.random.default_rng(2)
    sc = _scores(n=5, gap=0.001)                 # five configurations within noise of each other
    units = np.repeat(np.arange(200), 10)
    base = rng.normal(0, 1, units.size)
    resid = {k: (base + rng.normal(0, 0.02, units.size), units) for k in sc}
    rep = S.selection_report("T1", sc, resid, top_k=5, B=500)
    assert rep["winner"]["key"] == S.rank(sc, track="T1")[0].key      # the stamped winner, unchanged
    assert rep["t6b_fold_in_mean"] is False
    assert len(rep["indistinguishable_set"]) == 5
    assert "not separable" in rep["verdict"]
    assert len(rep["worse_half"]) == 3 and rep["top_k_spread"] >= 0
    # a clearly worse configuration IS separated
    sc[("rx_lightgbm", 9)] = {f: 1.3 for f in S.TRACK_FOLDS["T1"]}
    resid[("rx_lightgbm", 9)] = (base * 1.3, units)
    rep2 = S.selection_report("T1", sc, resid, top_k=6, B=500)
    assert ("rx_lightgbm", 9) not in rep2["indistinguishable_set"]


def test_selection_report_refuses_residuals_on_different_rows():
    sc = _scores(n=2)
    units = np.repeat(np.arange(50), 4)
    resid = {("rx_lightgbm", 0): (np.zeros(200), units),
             ("rx_lightgbm", 1): (np.zeros(200), np.roll(units, 1))}
    with pytest.raises(S.SelectionError, match="identical rows"):
        S.selection_report("T1", sc, resid, top_k=2, B=100)
