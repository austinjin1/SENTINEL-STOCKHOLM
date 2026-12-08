# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Rule (b′) of bioassess_round3_deviations_01.md (protocol §3 taxonomy): the candidate chain, the rule order, the
group restriction, and determinism / independence of record order. Synthetic names and tables only, except the last
test, which re-checks the uniqueness the tie rule relies on in the real tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sentinel.models.bioassess import ftaxa as FX


@pytest.mark.parametrize("clean, want", [
    ("EUNOTIA INCISA VAR. INCISA", ["EUNOTIA INCISA", "EUNOTIA"]),
    ("ACHNANTHIDIUM MINUTISSIMUM F. ABNORMAL", ["ACHNANTHIDIUM MINUTISSIMUM", "ACHNANTHIDIUM"]),
    ("NAVICULA CF. CRYPTOCEPHALA", ["NAVICULA"]),                    # cf. is never promoted to a species
    ("GOMPHONEMA SP. 1", ["GOMPHONEMA"]),
    ("NITZSCHIA 1_ATLAS_RÉUNION_2019", ["NITZSCHIA"]),
    ("FRAGILARIA CAPUCINA RUMPENS", ["FRAGILARIA CAPUCINA", "FRAGILARIA"]),
    ("BAETIS LATO-SENSU", ["BAETIS"]),
    ("COCCONEIS PLACENTULA SUBSP. EUGLYPTA MORPHOTYPE 2", ["COCCONEIS PLACENTULA", "COCCONEIS"]),
    ("LIMNIUS", []),                                                 # a one-word name has no (b′) candidate
    ("BAETIS/CENTROPTILUM", []),                                     # two alternative taxa: no candidate
    (None, []),
])
def test_b_prime_candidate_chain(clean, want):
    assert FX.b_prime_candidates(clean) == want


def test_rule_order_and_group_restriction():
    inv = {"BAETIS", "BAETIS RHODANI", "LIMNIUS"}
    alg = {"EUNOTIA", "EUNOTIA INCISA", "BAETIS"}                    # a homonym in the other group
    assert FX.match("Baetis rhodani", "", "macroinvertebrate", known=inv) == ("BAETIS RHODANI", "a")
    assert FX.match("Baetis lato-sensu", "", "macroinvertebrate", known=inv) == ("BAETIS", "b_prime")
    assert FX.match("Baetis lato-sensu", "", "macroinvertebrate", known=inv, b_prime=False) == (None, "c")
    assert FX.match("Unknownus x", "Baetidae|Baetis", "macroinvertebrate", known=inv) == ("BAETIS", "b")
    assert FX.match("Eunotia incisa var. incisa", "", "algae", known=alg) == ("EUNOTIA INCISA", "b_prime")
    assert FX.match("Eunotia incisa var. incisa", "", "macroinvertebrate", known=inv) == (None, "c")
    assert FX.match("Limnius", "", "algae", known=alg) == (None, "c")          # never matched across groups


def _records(n, rng):
    names = ["Eunotia incisa var. incisa", "Eunotia incisa", "Navicula cf. cryptocephala", "Navicula sp. 1",
             "Nitzschia 2_ATLAS_RÉUNION_2019", "Unknownia x", "Baetis/Centroptilum"]
    return pd.DataFrame({"op": rng.integers(0, 15, n).astype(str),
                         "libelle_appel_taxon": rng.choice(names, n),
                         "libelles_taxons_parents": "",
                         "n": rng.integers(1, 50, n).astype(float)})


def test_deterministic_and_independent_of_record_order(monkeypatch):
    K = pd.DataFrame({"name_clean": ["EUNOTIA INCISA", "EUNOTIA", "NAVICULA", "NITZSCHIA"],
                      "phylum": "Bacillariophyta", "class": "Bacillariophyceae", "order": ["Eunotiales"] * 2 + ["Naviculales", "Bacillariales"],
                      "family": ["Eunotiaceae"] * 2 + ["Naviculaceae", "Bacillariaceae"],
                      "genus": ["Eunotia", "Eunotia", "Navicula", "Nitzschia"], "table": "taxon_map"}).set_index("name_clean")
    monkeypatch.setattr(FX, "known_names", lambda group: K)
    rng = np.random.default_rng(0)
    R = _records(400, rng)
    base = FX.match_table(R, "10")
    tok = base.dropna(subset=["name"]).groupby(["op", "name"])["n"].sum()      # abundance carried up
    for seed in range(5):
        perm = R.sample(frac=1.0, random_state=seed)
        again = FX.match_table(perm, "10").loc[perm.index.argsort()] if False else FX.match_table(perm, "10")
        again.index = perm.index
        again = again.loc[R.index]
        pd.testing.assert_series_equal(again["name"].reset_index(drop=True), base["name"].reset_index(drop=True),
                                       check_names=False)
        assert (again["rule"].to_numpy() == base["rule"].to_numpy()).all()
        tok2 = again.dropna(subset=["name"]).groupby(["op", "name"])["n"].sum()
        pd.testing.assert_series_equal(tok, tok2)
    assert set(base.loc[base["libelle_appel_taxon"] == "Baetis/Centroptilum", "rule"]) == {"c"}
    assert set(base.loc[base["libelle_appel_taxon"] == "Navicula cf. cryptocephala", "name"]) == {"NAVICULA"}
    assert base.loc[base["name"] == "EUNOTIA INCISA", "genus"].eq("Eunotia").all()


def test_real_tables_keep_one_lineage_per_name():
    try:
        for g in FX.GROUP.values():
            K = FX.known_names(g)
            assert K.index.is_unique and set(K["table"]) <= {"taxon_map", "name_backbone"}
    except FileNotFoundError:
        pytest.skip("taxonomy_harmonised tables not present")
