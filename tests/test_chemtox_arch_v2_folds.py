"""Tests for the arch-v2 selection folds (amendment §7.1): the declared structure is asserted.

Synthetic frames carry ``holdout_unit`` and ``duration_h`` only — no target. The two tests on the
real pinned split file read ``chemtox_t1t6_split_v2.parquet``, which is label-free by construction
(amendment §2.1) and is not a protected table; they skip when it is absent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sentinel.models.chemtox import arch_v2 as A
from sentinel.models.chemtox import arch_v2_folds as F


def _pool(n_units=60, seed=1, n_rows=3000):
    rng = np.random.default_rng(seed)
    # heavy-tailed unit sizes, like the real pool (one unit holds 13.5 % of rows)
    w = rng.pareto(1.2, n_units) + 1
    units = rng.choice(np.arange(100, 100 + n_units), size=n_rows, p=w / w.sum())
    dur = rng.choice([24.0, 28.0, 36.0, 48.0, 50.0, 72.0, 80.0, 96.0], size=n_rows)
    return pd.DataFrame({"holdout_unit": units, "duration_h": dur,
                         "result_id": [f"r{i}" for i in range(n_rows)]})


# ------------------------------------------------------------------------------ T1 groups

def test_unit_groups_cover_every_unit_once_in_four_groups():
    p = _pool()
    g = F.unit_groups(p)
    assert set(g.index) == set(p["holdout_unit"].unique())
    assert set(g.unique()) == {0, 1, 2, 3}
    assert sum(g.attrs["group_rows"]) == len(p)


def test_unit_groups_are_greedy_largest_first():
    """Re-simulate: in processing order every unit went to a group of minimal running total."""
    p = _pool()
    g = F.unit_groups(p)
    sizes = p.groupby("holdout_unit").size()
    # whole units: no unit is split across groups (by construction, but asserted)
    assert p["holdout_unit"].map(g).groupby(p["holdout_unit"]).nunique().max() == 1
    # near-equal: the spread between groups cannot exceed the largest unit under greedy LPT
    rows = np.array(g.attrs["group_rows"])
    assert rows.max() - rows.min() <= sizes.max()
    # largest-first: the recorded processing order is non-increasing in unit size and covers
    # every unit once; replaying the greedy rule along it must place every unit on a group whose
    # running total was minimal at that moment and reproduce the recorded group totals.
    order = list(g.attrs["processing_order"])
    assert sorted(order) == sorted(sizes.index)
    s_in_order = sizes.loc[order].to_numpy()
    assert (np.diff(s_in_order) <= 0).all()
    assert order[0] == sizes.idxmax()
    totals = np.zeros(4, dtype=int)
    for u in order:
        k = int(g[u])
        assert totals[k] == totals.min(), f"unit {u} was not placed on a minimal group"
        totals[k] += int(sizes[u])
    assert totals.tolist() == g.attrs["group_rows"]


def test_unit_groups_deterministic_under_the_seed_and_tie_broken_by_it():
    p = _pool()
    a, b = F.unit_groups(p), F.unit_groups(p)
    pd.testing.assert_series_equal(a, b)
    assert a.attrs["seed"] == 20261110 == A.SPLIT_SEED
    # a frame whose units all have equal size is decided entirely by the seeded tie-break
    eq = pd.DataFrame({"holdout_unit": np.repeat(np.arange(40), 5), "duration_h": 48.0})
    g1, g2 = F.unit_groups(eq, seed=1), F.unit_groups(eq, seed=2)
    assert not g1.equals(g2)
    assert F.unit_groups(eq, seed=1).equals(g1)


def test_unit_groups_refuses_too_few_units_and_missing_column():
    with pytest.raises(F.FoldError, match="units"):
        F.unit_groups(pd.DataFrame({"holdout_unit": [1, 1, 2], "duration_h": 24.0}))
    with pytest.raises(F.FoldError, match="lacks"):
        F.unit_groups(pd.DataFrame({"duration_h": [24.0]}))


def test_t1_folds_are_leave_one_group_out_and_exhaustive():
    p = _pool()
    folds = F.t1_folds(p)
    assert [f.name for f in folds] == ["G0", "G1", "G2", "G3"]
    val_count = np.sum([f.val for f in folds], axis=0)
    assert (val_count == 1).all()                      # every row validates exactly once
    for f in folds:
        assert not (f.train & f.val).any()
        assert (f.train | f.val).all()                 # T1 folds leave no row aside
        tr_units = set(p.loc[f.train, "holdout_unit"])
        va_units = set(p.loc[f.val, "holdout_unit"])
        assert not (tr_units & va_units)               # whole units held out
        assert "unit group" in f.definition


# -------------------------------------------------------------------------------- T6 folds

def test_t6_folds_apply_the_declared_bounds_exactly():
    p = _pool()
    d = p["duration_h"].to_numpy()
    s1, s2, s3 = F.t6_folds(p)
    # S1: train 24-72 (closed), validate >72-96
    assert s1.train.tolist() == ((d >= 24) & (d <= 72)).tolist()
    assert s1.val.tolist() == ((d > 72) & (d <= 96)).tolist()
    assert (s1.train | s1.val).all()
    # S2: train 48-96 (closed), validate 24-<36 ; 36-<48 belongs to neither
    assert s2.train.tolist() == ((d >= 48) & (d <= 96)).tolist()
    assert s2.val.tolist() == ((d >= 24) & (d < 36)).tolist()
    neither = ~(s2.train | s2.val)
    assert (d[neither] >= 36).all() and (d[neither] < 48).all()
    # S3: train 24-48 (closed), validate >48-96
    assert s3.train.tolist() == ((d >= 24) & (d <= 48)).tolist()
    assert s3.val.tolist() == ((d > 48) & (d <= 96)).tolist()
    assert (s3.train | s3.val).all()
    # the edge rows: exactly 48 h trains in S3 and S2, validates in neither; 72 h trains in S1
    assert "[24, 72] h" in s1.definition and "(72, 96] h" in s1.definition
    assert "[24, 36) h" in s2.definition
    for f in (s1, s2, s3):
        assert d[f.val].max() <= 96 and d[f.train].min() >= 24


def test_t6_folds_refuse_out_of_window_or_missing_duration():
    p = _pool()
    bad = p.copy(); bad.loc[0, "duration_h"] = 120.0
    with pytest.raises(F.FoldError, match="window"):
        F.t6_folds(bad)
    bad = p.copy(); bad.loc[0, "duration_h"] = np.nan
    with pytest.raises(F.FoldError, match="no duration"):
        F.t6_folds(bad)


def test_t6b_fold_holds_out_a_unit_group_and_the_top_band_together():
    p = _pool()
    g = F.unit_groups(p)
    f = F.t6b_fold(p, groups=g)
    d = p["duration_h"].to_numpy()
    grp = p["holdout_unit"].map(g).to_numpy()
    assert F.T6B_GROUP == 20261110 % 4 == 2
    assert f.val.tolist() == ((grp == 2) & (d > 72) & (d <= 96)).tolist()
    assert f.train.tolist() == ((grp != 2) & (d >= 24) & (d <= 72)).tolist()
    # no validation unit and no validation duration is seen in training
    assert not (set(p.loc[f.train, "holdout_unit"]) & set(p.loc[f.val, "holdout_unit"]))
    assert d[f.train].max() <= 72 < d[f.val].min()


def test_folds_for_returns_the_declared_counts_per_track():
    p = _pool()
    assert [f.name for f in F.folds_for("T1", p)] == ["G0", "G1", "G2", "G3"]
    assert [f.name for f in F.folds_for("T6", p)] == ["S1", "S2", "S3", "G2xTOP"]
    with pytest.raises(F.FoldError):
        F.folds_for("T2", p)


def test_fold_report_carries_counts_only():
    rep = F.fold_report(_pool())
    assert rep["seed"] == 20261110 and rep["t6b_group"] == 2
    assert len(rep["T1"]) == 4 and len(rep["T6"]) == 3
    for row in [*rep["T1"], *rep["T6"], rep["T6b"]]:
        assert row["train_rows"] > 0 and row["val_rows"] > 0
        assert not any("conc" in k or "label" in k for k in row)


# ------------------------------------------------------------ the real, label-free split file

def _real_pool():
    if not A.SPLIT_PATH.is_file():
        pytest.skip("pinned split file absent")
    s = pd.read_parquet(A.SPLIT_PATH)
    assert "log10_conc_mol_L" not in s.columns          # label-free by construction
    return s[s["block"] == "train_pool"].reset_index(drop=True)


def test_real_pool_t1_groups_match_the_amendment_figures():
    p = _real_pool()
    assert len(p) == 32106 and p["holdout_unit"].nunique() == 1293
    g = F.unit_groups(p)
    rows = np.array(g.attrs["group_rows"])
    assert rows.sum() == 32106 and len(g) == 1293
    largest = p.groupby("holdout_unit").size().max()
    assert largest == 4321                                  # the 13.5 % unit of amendment §3.2
    assert rows.max() - rows.min() <= largest
    folds = F.t1_folds(p, groups=g)
    assert (np.sum([f.val for f in folds], axis=0) == 1).all()


def test_real_pool_t6_fold_counts_are_what_the_bounds_imply():
    p = _real_pool()
    c = {f.name: f.counts(p) for f in F.t6_folds(p)}
    assert c["S1"]["train_rows"] + c["S1"]["val_rows"] == 32106
    assert c["S3"]["train_rows"] + c["S3"]["val_rows"] == 32106
    assert c["S2"]["neither_rows"] == 32106 - c["S2"]["train_rows"] - c["S2"]["val_rows"]
    d = p["duration_h"].to_numpy()
    assert c["S1"]["val_rows"] == int(((d > 72) & (d <= 96)).sum())
    assert c["S2"]["val_rows"] == int(((d >= 24) & (d < 36)).sum())
    assert c["S3"]["val_rows"] == int(((d > 48) & (d <= 96)).sum())
    b = F.t6b_fold(p).counts(p)
    assert b["val_rows"] > 0 and b["train_rows"] > 0
    assert b["val_duration_h"][0] > 72 and b["train_duration_h"][1] <= 72
