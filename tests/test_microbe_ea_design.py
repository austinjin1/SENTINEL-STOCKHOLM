# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Label-free England design (sentinel/models/microbe_ea/design.py). SYNTHETIC sequences and counts only."""

import hashlib

import numpy as np
import pandas as pd
import pytest

from sentinel.models.microbe import baselines as B
from sentinel.models.microbe import dna
from sentinel.models.microbe.design import Design
from sentinel.models.microbe_ea import design as ED

rng = np.random.default_rng(0)
W = ["".join(rng.choice(list("ACGT"), dna.V4_LEN)) for _ in range(4)]       # SYNTHETIC windows


def _neon():
    seqs = [W[0] + "A" * 100, W[0] + "C" * 100, W[1] + "G" * 100]            # V4V5 reads start with the window
    Q = pd.DataFrame({"seq_id": [dna.seq_key(s) for s in seqs], "sequence": seqs, "length": [len(s) for s in seqs]})
    T = pd.DataFrame({"sample_id": ["N1", "N1", "N2"], "seq_id": Q["seq_id"], "count": [10, 5, 7],
                      "genus": ["gA", "gB", "gC"], "family": ["fA", "fA", "fC"], "order": ["oA", "oA", "oC"]})
    S = pd.DataFrame({"sample_id": ["N1", "N2"], "primer_set": ["V4V5", "V4V5"]})
    return T, Q, S


def _ea(tmp_path, bad_hash=False):
    win = [W[0], W[2], W[3]]
    sid = [hashlib.sha1(w.encode()).hexdigest() for w in win]
    if bad_hash:
        sid[1] = "0" * 40
    pd.DataFrame({"sample_id": ["ERR1", "ERR2"], "sample_title": ["A001", "B002"], "group": ["A", "B"],
                  "collection_date": ["2021-04-01", "2022-10-01"], "n_reads": [30, 20]}).to_parquet(tmp_path / "samples.parquet")
    pd.DataFrame({"sample_id": ["ERR1", "ERR1", "ERR2"], "seq_id": [sid[0], sid[1], sid[2]],
                  "count": [20, 10, 20]}).to_parquet(tmp_path / "tokens.parquet")
    pd.DataFrame({"seq_id": sid, "sequence": win}).to_parquet(tmp_path / "sequences.parquet")
    return tmp_path


def test_neon_taxonomy_is_the_read_weighted_majority_per_window():
    tax = ED.neon_window_taxonomy(*_neon())
    assert tax.loc[W[0], "genus"] == "gA" and tax.loc[W[0], "family"] == "fA" and tax.loc[W[1], "genus"] == "gC"


def test_england_windows_get_neon_taxonomy_by_exact_match_only(tmp_path):
    tax = ED.neon_window_taxonomy(*_neon())
    d = ED.build(_ea(tmp_path), tax)
    t = d.tokens.set_index("seq_id")
    assert t.loc[hashlib.sha1(W[0].encode()).hexdigest(), "genus"] == "gA"
    assert pd.isna(t.loc[hashlib.sha1(W[2].encode()).hexdigest(), "genus"])       # unmatched = unassigned
    assert list(d.samples["group"]) == ["A", "B"] and d.samples["latitude"].isna().all()


def test_england_v4_units_carry_the_neon_unit_key_of_the_same_window(tmp_path):
    T, Q, S = _neon()
    neon = Design(S.assign(source_product="DP1.20141.002").set_index("sample_id", drop=False), T, Q,
                  {"kind": "date_from", "date": "2100-01-01"}, False)
    ea = ED.build(_ea(tmp_path), ED.neon_window_taxonomy(T, Q, S))
    k_neon = set(B.v4_tokens(neon)["v4"].dropna())
    k_ea = set(B.v4_tokens(ea)["v4"].dropna())
    assert "v4:" + hashlib.sha1(W[0].encode()).hexdigest()[:16] in k_neon & k_ea


def test_a_window_that_does_not_hash_to_its_id_is_refused(tmp_path):
    with pytest.raises(ValueError):
        ED.build(_ea(tmp_path, bad_hash=True), ED.neon_window_taxonomy(*_neon()))


def test_out_of_vocabulary_share_per_sample(tmp_path):
    d = ED.build(_ea(tmp_path), ED.neon_window_taxonomy(*_neon()))
    oov = ED.unit_overlap(d, {W[0], W[1]})
    assert abs(oov["ERR1"] - 10 / 30) < 1e-12 and abs(oov["ERR2"] - 1.0) < 1e-12


def test_e9_unassigned_counts_as_a_category_in_the_window_majority():
    """England review E9 / ruling EA-2 (failing before the fix): the vote dropped unassigned reads first, so a window
    whose NEON reads are mostly unassigned took a minority genus."""
    w = "A" * 230
    S = pd.DataFrame({"sample_id": ["n1"], "primer_set": ["V4V5"]})
    Q = pd.DataFrame({"seq_id": ["q1", "q2"], "sequence": [w + "C", w + "G"]})
    T = pd.DataFrame({"sample_id": ["n1", "n1"], "seq_id": ["q1", "q2"], "count": [90, 10],
                      "genus": [None, "GenusMinor"], "family": ["Fam", "Fam"], "order": [None, None]})
    tax = ED.neon_window_taxonomy(T, Q, S)
    assert tax.loc[w, "genus"] is None and tax.loc[w, "family"] == "Fam" and tax.loc[w, "order"] is None
