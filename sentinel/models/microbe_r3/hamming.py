# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Ungapped Hamming geometry of harmonised windows for R3-A (round-3 amendment §3.2, §3.4, §3.7). Label-free.

**Encoding.** A window of length L is packed 2 bits per base into ``ceil(2L / 64)`` uint64 words (A=0, C=1, G=2,
T=3). Two windows differ at a position when either bit of its 2-bit code differs. The distance is therefore the
popcount of ``(x | x >> 1) & 0x5555…`` over ``x = a XOR b``. Windows with a non-ACGT base are not encoded; the
callers drop them, as the read stream does.

**Radius search** (:class:`BlockIndex`). By the pigeonhole principle, two windows within distance d share at least
one of d + 1 contiguous blocks exactly. Candidates come from the block tables and are verified on the packed words.

**Uses:**
- :func:`greedy_clusters`: clusters by abundance order at distance ≤ 4. These are the units of clustered vocabulary
  dropout (§3.2).
- :func:`far_share`: the OOV read mass more than 3 mismatches from every NEON development window (gate G-A2, §3.4).
- :func:`nearest`: nearest-neighbour reassignment for V4-XGB-nn and V4-Ridge-nn (§3.7). Ties go to the more abundant
  reference, then to the smaller window string. It is exhaustive on the packed words, in chunks.
"""

from __future__ import annotations

import numpy as np

_CODE = np.full(256, 255, np.uint8)
for _i, _c in enumerate(b"ACGT"):
    _CODE[_c] = _i
_MASK = np.uint64(0x5555555555555555)


def encode(windows, L: int) -> tuple[np.ndarray, np.ndarray]:
    """(packed uint64 [n x words], ok mask). A window with a base outside ACGT, or of another length, is not ok."""
    n = len(windows)
    words = (2 * L + 63) // 64
    out = np.zeros((n, words), np.uint64)
    ok = np.zeros(n, bool)
    for i, w in enumerate(windows):
        if not isinstance(w, str) or len(w) != L:
            continue
        a = _CODE[np.frombuffer(w.encode(), np.uint8)]
        if (a == 255).any():
            continue
        bits = np.zeros(words * 32, np.uint64)
        bits[:L] = a.astype(np.uint64)
        sh = (2 * np.arange(32, dtype=np.uint64))[None, :]
        out[i] = (bits.reshape(words, 32) << sh).sum(1, dtype=np.uint64)
        ok[i] = True
    return out, ok


def distances(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Hamming distances [len(q) x len(r)] between packed windows, one 64-bit word at a time (bounded memory)."""
    out = np.zeros((len(q), len(r)), np.int32)
    for k in range(q.shape[1]):
        x = q[:, k][:, None] ^ r[:, k][None, :]
        out += np.bitwise_count((x | (x >> np.uint64(1))) & _MASK).astype(np.int32)
    return out


class BlockIndex:
    """Exact radius search over a fixed reference set of windows of one length."""

    def __init__(self, windows, max_d: int):
        self.windows = list(windows)
        self.L = len(self.windows[0]) if self.windows else 0
        self.max_d = int(max_d)
        nb = self.max_d + 1
        edges = np.linspace(0, self.L, nb + 1).round().astype(int)
        self.blocks = list(zip(edges[:-1], edges[1:]))
        self.tables = [dict() for _ in self.blocks]
        for i, w in enumerate(self.windows):
            for b, (s, e) in enumerate(self.blocks):
                self.tables[b].setdefault(w[s:e], []).append(i)
        self.tables = [{k: np.asarray(v, np.int64) for k, v in t.items()} for t in self.tables]
        self.packed, self.ok = encode(self.windows, self.L)

    def candidates(self, w: str) -> np.ndarray:
        parts = [self.tables[b].get(w[s:e]) for b, (s, e) in enumerate(self.blocks)]
        parts = [x for x in parts if x is not None]
        return np.unique(np.concatenate(parts)) if parts else np.zeros(0, np.int64)

    def within(self, w: str, d: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(reference indices, distances) of the references within ``d`` (default ``max_d``) of ``w``."""
        d = self.max_d if d is None else d
        if d > self.max_d:
            raise ValueError("radius above the index's max_d")
        c = self.candidates(w)
        if not c.size:
            return c, np.zeros(0, np.int32)
        q, okq = encode([w], self.L)
        if not okq[0]:
            return np.zeros(0, np.int64), np.zeros(0, np.int32)
        c = c[self.ok[c]]
        dist = distances(q, self.packed[c])[0]
        keep = dist <= d
        return c[keep], dist[keep]


def greedy_clusters(windows, abundance, max_d: int = 4) -> np.ndarray:
    """Cluster id per window. Windows are visited by decreasing abundance (ties: window string); an unassigned window
    founds a cluster and takes every unassigned window within ``max_d`` of it."""
    windows = list(windows)
    ab = np.asarray(abundance, float)
    order = sorted(range(len(windows)), key=lambda i: (-ab[i], windows[i]))
    idx = BlockIndex(windows, max_d)
    cid = np.full(len(windows), -1, np.int64)
    k = 0
    for i in order:
        if cid[i] >= 0:
            continue
        nb, _ = idx.within(windows[i])
        free = nb[cid[nb] < 0]
        cid[free] = k
        cid[i] = k
        k += 1
    return cid


def far_share(oov_windows, oov_mass, ref_windows, min_mismatch: int = 4) -> float:
    """Share of the pooled OOV read mass whose windows are at least ``min_mismatch`` mismatches (that is, more than
    ``min_mismatch - 1``) from every reference window. Gate G-A2 uses ``min_mismatch`` = 4."""
    idx = BlockIndex(ref_windows, min_mismatch - 1)
    m = np.asarray(oov_mass, float)
    far = np.array([idx.within(w)[0].size == 0 for w in oov_windows], bool)
    return float(m[far].sum() / m.sum()) if m.sum() > 0 else float("nan")


def nearest(query_windows, ref_windows, ref_abundance, *, chunk: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """(index of the nearest reference, distance) per query, exhaustive on packed words. Ties go to the larger
    abundance, then to the smaller window string. A query that cannot be encoded gets -1."""
    L = len(ref_windows[0])
    R, okr = encode(ref_windows, L)
    ab = np.asarray(ref_abundance, float)
    rank = np.lexsort((np.asarray(ref_windows, object).astype(str), -ab))        # tie order: abundance, then string
    pos = np.empty(len(rank), np.int64)
    pos[rank] = np.arange(len(rank))
    valid = np.flatnonzero(okr)
    Q, okq = encode(query_windows, L)
    best = np.full(len(query_windows), -1, np.int64)
    dist = np.full(len(query_windows), -1, np.int32)
    qi = np.flatnonzero(okq)
    for s in range(0, len(qi), chunk):
        sl = qi[s:s + chunk]
        D = distances(Q[sl], R[valid])
        dmin = D.min(1)
        cand = D == dmin[:, None]
        tie = np.where(cand, pos[valid][None, :], np.iinfo(np.int64).max)
        best[sl] = valid[np.argmin(tie, 1)]
        dist[sl] = dmin
    return best, dist
