# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Ungapped Hamming geometry for R3-A (sentinel/models/microbe_r3/hamming.py). SYNTHETIC windows only."""

import numpy as np
import pytest

from sentinel.models.microbe_r3 import hamming as H

rng = np.random.default_rng(3)


def _rand(L=150):
    return "".join(rng.choice(list("ACGT"), L))


def _mut(w, d):
    w = list(w)
    for i in rng.choice(len(w), d, replace=False):
        w[i] = "ACGT"[("ACGT".index(w[i]) + 1 + rng.integers(3)) % 4]
    return "".join(w)


def _naive(a, b):
    return sum(x != y for x, y in zip(a, b))


def test_packed_distances_equal_the_naive_count():
    ws = [_rand() for _ in range(20)] + [_rand(150)[:149] + "A"]
    P, ok = H.encode(ws, 150)
    assert ok.all()
    D = H.distances(P, P)
    for i in range(len(ws)):
        for j in range(len(ws)):
            assert D[i, j] == _naive(ws[i], ws[j])
    _, ok2 = H.encode(["N" * 150, _rand(149)], 150)
    assert not ok2.any()


def test_block_index_finds_exactly_the_windows_within_the_radius():
    base = _rand()
    refs = [_mut(base, d) for d in (0, 1, 2, 3, 4, 5, 8)] + [_rand() for _ in range(30)]
    idx = H.BlockIndex(refs, 4)
    got, dist = idx.within(base)
    want = [i for i, r in enumerate(refs) if _naive(base, r) <= 4]
    assert sorted(got.tolist()) == want and all(d <= 4 for d in dist)
    got3, _ = idx.within(base, 3)
    assert sorted(got3.tolist()) == [i for i, r in enumerate(refs) if _naive(base, r) <= 3]
    with pytest.raises(ValueError):
        idx.within(base, 5)


def test_greedy_clusters_follow_abundance_order():
    a, b = _rand(), _rand()
    ws = [a, _mut(a, 2), _mut(a, 4), b, _mut(b, 1), _mut(a, 9)]
    ab = [100, 5, 3, 50, 2, 1]
    cid = H.greedy_clusters(ws, ab, 4)
    assert cid[0] == cid[1] == cid[2] and cid[3] == cid[4] and len({cid[0], cid[3], cid[5]}) == 3
    assert cid[0] == 0 and cid[3] == 1                    # the most abundant window founds the first cluster


def test_far_share_and_nearest():
    refs = [_rand() for _ in range(40)]
    near = _mut(refs[3], 2)
    far = _rand()
    assert H.far_share([near, far], [3.0, 1.0], refs, 4) == pytest.approx(0.25)
    r7 = refs[7]
    pos = 10
    alt = [b for b in "ACGT" if b != r7[pos]]
    twin = r7[:pos] + alt[0] + r7[pos + 1:]               # 1 mismatch from refs[7]
    q = r7[:pos] + alt[1] + r7[pos + 1:]                  # 1 mismatch from both refs[7] and the twin: a tie
    refs2 = refs + [twin]
    ab = np.ones(len(refs2))
    ab[-1] = 10.0
    best, dist = H.nearest([near, q], refs2, ab)
    assert best[0] == 3 and dist[0] == 2
    assert dist[1] == 1 and best[1] == len(refs2) - 1      # the tie goes to the more abundant reference
