# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""R3-A gates G-A1/G-A2 (sentinel/models/microbe_r3/gates.py) and the embedding (embed.py). SYNTHETIC windows."""

import numpy as np
import pandas as pd
import pytest

from sentinel.models.microbe.design import Design
from sentinel.models.microbe_r3 import embed as EM
from sentinel.models.microbe_r3 import gates as GT

rng = np.random.default_rng(11)


def _rand(n=230):
    return "".join(rng.choice(list("ACGT"), n))


def _mut(w, d, lo=0, hi=150):
    w = list(w)
    for i in rng.choice(np.arange(lo, hi), d, replace=False):
        w[i] = "ACGT"[("ACGT".index(w[i]) + 1) % 4]
    return "".join(w)


def _design(samples_tokens: dict, seqs: dict) -> Design:
    S = pd.DataFrame({"sample_id": list(samples_tokens), "primer_set": "V4V5"}).set_index("sample_id", drop=False)
    rows = [(s, q, c) for s, tok in samples_tokens.items() for q, c in tok.items()]
    T = pd.DataFrame(rows, columns=["sample_id", "seq_id", "count"])
    Q = pd.DataFrame({"seq_id": list(seqs), "sequence": list(seqs.values())})
    return Design(S, T, Q, {"kind": "date_from", "date": "2100-01-01"}, False)


def test_gates_count_oov_reads_at_150_bp_and_the_far_mass():
    neon = {f"n{i}": _rand() for i in range(6)}
    nd = _design({"N1": {k: 10 for k in neon}}, neon)
    vocab = GT.neon_vocabulary(nd, ["N1"])
    assert len(vocab) == 6
    shared = neon["n0"][:150] + _rand(80)            # same 150-bp view, different tail: in vocabulary
    near = _mut(neon["n1"], 2)                         # OOV, within 3 mismatches
    far = _rand()                                      # OOV, far
    ea = {"shared": shared, "near": near, "far": far}
    ed = _design({"E1": {"shared": 6, "near": 2, "far": 2}, "E2": {"shared": 1, "near": 0, "far": 3}}, ea)
    g = GT.gate_values(ed, vocab)
    assert g["oov_share_median"] == pytest.approx(np.median([0.4, 0.75]))
    assert g["oov_far_share"] == pytest.approx(5 / 7)
    assert g["g_a1_pass"] and g["g_a2_pass"] and g["n_oov_windows"] == 2


def test_pca_is_deterministic_and_embeds_to_64_dimensions():
    ws = [_rand(150) for _ in range(200)]
    a = EM.fit_pca(ws, dim=16)
    b = EM.fit_pca(list(reversed(ws)), dim=16)
    np.testing.assert_allclose(a["components"], b["components"], atol=1e-5)
    e = EM.embed(ws[:5], a)
    assert e.shape == (5, 16) and np.isfinite(e).all()
    assert (np.diff(a["eigenvalues"]) <= 1e-12).all()
