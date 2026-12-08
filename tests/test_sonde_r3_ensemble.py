# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Tests of the E2-H / E2-H-B combiners (synthetic members)."""

import numpy as np
import pytest
from scipy.stats import norm

from sentinel.models.sonde_r3 import ensemble_h3 as E


def _member(y, bias, sd):
    return y[:, None] + bias + sd * norm.ppf(E.LEVELS)[None, :]


@pytest.mark.parametrize("variant", E.VARIANTS)
def test_weights_prefer_the_better_member_and_stay_on_the_simplex(variant):
    r = np.random.default_rng(0)
    y = r.normal(size=600)
    good = _member(y + 0.3 * r.normal(size=600), 0.0, 0.3)
    bad = _member(y + 1.5 * r.normal(size=600), 0.0, 1.5)
    w, v = E.fit_weights(np.stack([good, bad]), y, variant)
    assert np.isclose(w.sum(), 1.0) and (w >= 0).all() and w[0] > 0.7
    assert v <= E.crps_rows(good, y).mean() + 1e-9                     # never worse than the best single member


def test_vincent_and_pool_basic_properties():
    r = np.random.default_rng(1)
    y = r.normal(size=50)
    a, b = _member(y, -1.0, 0.5), _member(y, 1.0, 0.5)
    qs = np.stack([a, b])
    v = E.combine(qs, np.array([0.5, 0.5]), "vincent")
    assert np.allclose(v, (a + b) / 2)
    p = E.combine(qs, np.array([0.5, 0.5]), "pool")
    assert np.all(np.diff(p, axis=1) >= -1e-9)
    assert (p[:, -1] - p[:, 0] > v[:, -1] - v[:, 0]).all()             # the pool of two shifted members is wider
    assert np.allclose(E.combine(qs, np.array([1.0, 0.0]), "pool"), a, atol=0.02)


def test_cross_fit_never_uses_the_held_fold():
    r = np.random.default_rng(2)
    n, L = 300, 5
    y = r.normal(size=(n, L))
    fold = np.repeat([1, 2, 3], n // 3)
    m1 = np.stack([_member(y[:, j], 0.0, 0.5) for j in range(L)], 1)
    m2 = np.stack([_member(y[:, j], 0.0, 0.5) for j in range(L)], 1)
    m2[fold == 1] += 5.0                                               # member 2 is bad only on fold 1
    out, w = E.cross_fit(np.stack([m1, m2]), y, fold, (6, 12, 24, 48, 72), "vincent")
    assert out.shape == (n, L, 19) and np.isfinite(out).all()
    assert set(k[0] for k in w) == {1, 2, 3} and set(k[1] for k in w) == set(E.LEAD_BLOCKS)
    # weights fitted without fold 1 cannot see member 2's fold-1 failure; weights for folds 2 and 3 do see it
    assert w[(1, (6, 12))][1] > 0.2 and w[(2, (6, 12))][1] < 0.05 and w[(3, (24, 48, 72))][1] < 0.05
