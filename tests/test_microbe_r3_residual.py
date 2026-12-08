# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The SeqShare-X residual (sentinel/models/microbe_r3/residual.py). SYNTHETIC bags only; CPU."""

import numpy as np
import pandas as pd
import pytest

from sentinel.models.microbe_r3 import residual as RS

rng = np.random.default_rng(2)


def _world(n_dom=10, per=24, n_win=40):
    ids = [f"s{i:03d}" for i in range(n_dom * per)]
    S = pd.DataFrame({"sample_id": ids, "domain_id": np.repeat([f"D{d}" for d in range(n_dom)], per),
                      "site_id": [f"x{i % 9}" for i in range(n_dom * per)]}).set_index("sample_id", drop=False)
    wins = [f"w{i:03d}" for i in range(n_win)]
    phi = {w: rng.normal(size=64).astype(np.float32) for w in wins}
    signal = {w: float(phi[w][0]) for w in wins}                      # the residual is a function of φ
    rows = []
    for s in ids:
        for w in rng.choice(wins, 8, replace=False):
            rows.append((s, w, int(rng.integers(1, 20))))
    T = pd.DataFrame(rows, columns=["sample_id", "w150", "count"])
    pi = T.assign(p=T["count"] / T.groupby("sample_id")["count"].transform("sum"))
    r = pi.assign(v=pi["w150"].map(signal) * pi["p"]).groupby("sample_id")["v"].sum()
    resid = pd.DataFrame({"t1": r.reindex(ids).to_numpy(), "t2": np.nan}, index=ids)
    cluster = {w: i // 2 for i, w in enumerate(wins)}
    bags = RS.make_bags(T, ids, dict(phi), cluster)
    return S, bags, resid


def test_bags_hold_relative_abundance_and_clusters():
    S, bags, _ = _world()
    assert np.allclose(np.asarray(bags.pi.sum(1)).ravel(), 1.0)
    assert bags.phi.shape[1] == 64 and len(bags.cluster) == bags.phi.shape[0]


def test_g_learns_a_residual_that_is_a_function_of_the_sequence():
    S, bags, resid = _world()
    ids = S.index.to_numpy()
    f = RS.fit_g(bags, S, ids, resid, seed=0, vd=False)
    pred = RS.residual(f, bags, ids)
    rho = np.corrcoef(pred["t1"], resid["t1"])[0, 1]
    assert rho > 0.5 and f.meta["epochs"] <= RS.MAX_EPOCHS        # learns with the stamped constants


def test_vd_draw_is_seeded_and_seq_off_leaves_unseen_units_at_zero():
    S, bags, resid = _world()
    ids = S.index.to_numpy()
    f = RS.fit_g(bags, S, ids[:120], resid, seed=1, vd=True, seq_off=True)
    a = RS.residual(f, bags, ids[120:], vd_seed=3)
    b = RS.residual(f, bags, ids[120:], vd_seed=3)
    pd.testing.assert_frame_equal(a, b)
    seen = np.unique(bags.pi[bags.rows(ids[:120])].indices)
    unseen = np.setdiff1d(np.arange(bags.phi.shape[0]), seen)
    if unseen.size:
        w = f.net.table.weight.detach().cpu().numpy()
        assert np.allclose(w[unseen], 0.0)


def test_s_is_chosen_from_the_grid_with_ties_to_the_smaller_value():
    S, bags, resid = _world()
    ids = S.index.to_numpy()
    y = pd.DataFrame({"t1": resid["t1"] + 0.0, "t2": np.nan}, index=ids)
    anchor = pd.DataFrame({"t1": 0.0, "t2": 0.0}, index=ids)
    out = RS.select_s(bags, S, ids, resid, anchor, y, seed=0, vd=False)
    assert out["s"] in RS.S_GRID and out["s"] > 0
    flat = RS.select_s(bags, S, ids, resid * 0.0, anchor, y * 0.0 + 1.0, seed=0, vd=False)
    assert flat["s"] == 0.0                               # no signal: every s scores alike → the smallest s
