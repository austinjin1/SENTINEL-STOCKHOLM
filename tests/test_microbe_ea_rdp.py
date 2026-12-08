# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""RDP naive Bayesian genus classifier (sentinel/models/microbe_ea/rdp.py). SYNTHETIC reference sequences only."""

import gzip

import numpy as np
import pandas as pd

from sentinel.models.microbe_ea import rdp as R

rng = np.random.default_rng(1)


def _mutate(s, n):
    s = list(s)
    for i in rng.choice(len(s), n, replace=False):
        s[i] = "ACGT"[(("ACGT".index(s[i])) + 1) % 4]
    return "".join(s)


def _ref():
    proto = {g: "".join(rng.choice(list("ACGT"), 230)) for g in ("Alpha", "Beta", "Gamma")}
    seqs, gens = [], []
    for g, p in proto.items():
        for _ in range(8):
            seqs.append(_mutate(p, 6))
            gens.append(g)
    return proto, seqs, gens


def _dense_classify(clf, seq, n_boot=R.N_BOOT, seed=0):
    """The textbook formula: dense log P(w | g) over all genera (reference for the sparse computation)."""
    w = R.words(seq)
    pw = (clf.n_w[w] + 0.5) / (clf.N + 1)
    L = np.log(clf.counts[w].toarray() + pw[:, None]) - np.log(clf.M + 1)[None, :]
    best = int(np.argmax(L.sum(0)))
    r = np.random.default_rng(seed)
    k = max(1, len(w) // 8)
    draws = r.integers(0, len(w), (n_boot, k))
    cnt = np.zeros((n_boot, len(w)))
    np.add.at(cnt, (np.repeat(np.arange(n_boot), k), draws.ravel()), 1.0)
    return str(clf.genera[best]), float(np.mean(np.argmax(cnt @ L, axis=1) == best))


def test_words_are_distinct_8mers_and_skip_ambiguous_bases():
    w = R.words("ACGTACGTAC")
    assert len(w) == 3 and len(set(w)) == 3
    assert len(R.words("ACGTNCGTACGTACGT")) == len(set(R.words("ACGTNCGTACGTACGT")))
    assert R.words("ACGTACGTAC").tolist() == R.words("acgtacgtac").tolist()
    assert len(R.words("ACG")) == 0


def test_genus_parsing_keeps_bacteria_and_archaea_and_drops_placeholders():
    assert R.genus_of("Bacteria;Proteobacteria;Gamma;Ord;Fam;Pseudomonas") == "Pseudomonas"
    assert R.genus_of("Bacteria;Proteobacteria;Gamma;Ord;Fam;uncultured") is None
    assert R.genus_of("Eukaryota;A;B;C;D;E") is None
    assert R.genus_of("Bacteria;Proteobacteria") is None


def test_classifier_recovers_the_genus_with_high_confidence_and_rejects_noise():
    proto, seqs, gens = _ref()
    clf = R.RDP.train(seqs, gens)
    g, conf = clf.classify(_mutate(proto["Beta"], 5))
    assert g == "Beta" and conf >= 0.9
    noise = "".join(rng.choice(list("ACGT"), 230))
    assert clf.assign([noise])[0] is None or clf.classify(noise)[1] < 0.9


def test_sparse_computation_equals_the_dense_formula():
    proto, seqs, gens = _ref()
    clf = R.RDP.train(seqs, gens)
    for q in [_mutate(proto["Alpha"], 20), _mutate(proto["Gamma"], 40), "".join(rng.choice(list("ACGT"), 230))]:
        g1, c1 = clf.classify(q, seed=3)
        g2, c2 = _dense_classify(clf, q, seed=3)
        assert g1 == g2 and c1 == c2


def test_assignment_is_reproducible_and_order_free():
    proto, seqs, gens = _ref()
    clf = R.RDP.train(seqs, gens)
    q = [_mutate(proto["Alpha"], 4), _mutate(proto["Gamma"], 4)]
    assert clf.assign(q) == clf.assign(q) == clf.assign(q[::-1])[::-1]


def test_silva_reader_extracts_windows_anywhere_and_counts_drops(tmp_path):
    f = tmp_path / "silva.fasta.gz"
    w1 = "".join(rng.choice(list("ACGT"), 230))
    with gzip.open(f, "wt") as fh:
        fh.write(">X1 Bacteria;P;C;O;F;Genus1\n" + ("A" * 500 + "GCAGCCGCGGTAA" + w1 + "C" * 20).replace("T", "U") + "\n")
        fh.write(">X2 Bacteria;P;C;O;F;uncultured\nACGU\n")
        fh.write(">X3 Bacteria;P;C;O;F;Genus3\nACGUACGU\n")
    wins, gens, n = R.read_silva_windows(f)
    assert gens == ["Genus1"] and wins == [w1] and n == {"records": 3, "no_genus": 1, "no_window": 1, "kept": 1}


def test_mass_order_leaves_the_last_half_percent_unassigned():
    mass = pd.Series({"a": 900.0, "b": 95.0, "c": 3.0, "d": 2.0})
    sel, rep = R.mass_order(mass)
    assert sel == ["a", "b"] and rep["n_left_unassigned"] == 2 and rep["mass_classified_share"] == 0.995
    sel2, _ = R.mass_order(pd.Series({"a": 900.0, "b": 94.0, "c": 4.0, "d": 2.0}))
    assert sel2 == ["a", "b", "c"]


def test_genus_rdp_column_follows_the_window_of_each_token():
    from tests.microbe_synth import make_design

    d, _ = make_design(seed=2, n_domains=2, sites_per_domain=1, per_site=4, n_units=10)
    w = R.seq_windows(d)
    some = w.dropna()
    gmap = pd.Series({some.iloc[0]: "GenusX"})
    d2 = R.with_genus_rdp(d, gmap)
    hit = d2.tokens["seq_id"].map(w) == some.iloc[0]
    assert (d2.tokens.loc[hit, "genus_rdp"] == "GenusX").all() and d2.tokens.loc[~hit, "genus_rdp"].isna().all()
    assert len(d2.tokens) == len(d.tokens) and d2.samples is d.samples
