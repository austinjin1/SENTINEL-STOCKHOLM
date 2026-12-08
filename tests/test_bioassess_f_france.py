# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M5-F French design builder (`ffrance`): rows, (b′) names, abundance carried up, the UK-resolution OTU, the
pool-end diatom attachment and the ≥ 3-taxa rule. Synthetic records and tables only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sentinel.models.bioassess import ffrance as FR
from sentinel.models.bioassess import ftaxa as FX


@pytest.fixture()
def tables(monkeypatch):
    inv = pd.DataFrame({"name_clean": ["BAETIS", "BAETIS RHODANI", "LIMNIUS", "GAMMARUS", "ELMIDAE"],
                        "phylum": "Arthropoda", "class": "Insecta", "order": ["Ephemeroptera"] * 2 + ["Coleoptera",
                                                                                                   "Amphipoda",
                                                                                                   "Coleoptera"],
                        "family": ["Baetidae", "Baetidae", "Elmidae", "Gammaridae", "Elmidae"],
                        "genus": ["Baetis", "Baetis", "Limnius", "Gammarus", None], "table": "taxon_map"})
    alg = pd.DataFrame({"name_clean": ["EUNOTIA", "EUNOTIA INCISA", "NAVICULA", "NITZSCHIA"],
                        "phylum": "Bacillariophyta", "class": "Bacillariophyceae", "order": "x",
                        "family": ["Eunotiaceae", "Eunotiaceae", "Naviculaceae", "Bacillariaceae"],
                        "genus": ["Eunotia", "Eunotia", "Navicula", "Nitzschia"], "table": "taxon_map"})
    K = {"macroinvertebrate": inv.set_index("name_clean"), "algae": alg.set_index("name_clean")}
    monkeypatch.setattr(FX, "known_names", lambda g: K[g])
    ranks = {"BAETIS": "genus", "BAETIS RHODANI": "species", "LIMNIUS": "genus", "GAMMARUS": "genus",
             "ELMIDAE": "family", "EUNOTIA": "genus", "EUNOTIA INCISA": "species", "NAVICULA": "genus",
             "NITZSCHIA": "genus"}
    monkeypatch.setattr(FR, "identification_ranks", lambda g: pd.Series(ranks))
    monkeypatch.setattr(FR, "uk_genus_families", lambda: {"Gammaridae"})       # one UK genus-consistent family


def _rec(station, date, sup, name, n, meth="0"):
    return {"code_station_hydrobio": station, "date_prelevement": f"{date}T00:00:00Z", "code_support": sup,
            "libelle_appel_taxon": name, "libelles_taxons_parents": "", "code_type_resultat": "1",
            "resultat_taxon": str(n), "code_qualification": "1", "code_methode": meth}


def test_operations_tokens_otu_and_three_taxa_rule(tables):
    R = pd.DataFrame([_rec("S1", "2016-05-02", "13", "Baetis rhodani", 10, "1029"),
                      _rec("S1", "2016-05-02", "13", "Baetis lato-sensu", 5, "1029"),       # (b′) -> BAETIS
                      _rec("S1", "2016-05-02", "13", "Limnius", 3, "0"),
                      _rec("S1", "2016-05-02", "13", "Gammarus", 40, "1029"),
                      _rec("S2", "2016-06-01", "13", "Gammarus", 4),                         # only 2 taxa: dropped
                      _rec("S2", "2016-06-01", "13", "Limnius", 2),
                      _rec("S3", "2006-06-01", "13", "Gammarus", 4)])                        # before 2007: dropped
    tok, ops = FR.operations(R, "invertebrate")
    assert list(ops.index) == ["fr:S1:2016-05-02:13"] and ops.iloc[0]["protocol"] == "fr:1029"
    t = tok.set_index("name")
    assert t.loc["BAETIS", "count"] == 5 and t.loc["BAETIS RHODANI", "count"] == 10
    assert t.loc["BAETIS RHODANI", "mixed_otu"] == "Baetidae"           # UK resolution: family
    assert t.loc["GAMMARUS", "mixed_otu"] == "Gammarus"                 # UK genus-consistent family: genus
    assert t.loc["GAMMARUS", "log_class"] == 2.0 and set(FR.TOKEN_COLS) == set(tok.columns)


def test_pool_end_diatom_attachment():
    inv = pd.DataFrame({"station": ["S1", "S1"], "date": ["2017-12-20", "2019-03-01"]}, index=["i1", "i2"])
    dia = pd.DataFrame({"station": ["S1", "S1", "S1"], "date": ["2017-10-01", "2018-01-05", "2019-02-20"]},
                       index=["d1", "d2", "d3"])
    dev = FR.attach(inv, dia, "dev")
    assert dev.loc["i1", "diatom_key"] == "d1"            # d2 is nearer but after the dev training end (2017-12-31)
    assert dev.loc["i2", "diatom_key"] == "d3"
    test = FR.attach(inv, dia, "test")
    assert test.loc["i1", "diatom_key"] == "d2"           # test design: diatoms up to 2021-12-31
    with pytest.raises(ValueError):
        FR.attach(inv, dia, "other")


def test_build_assembles_a_design_without_labels(tables):
    R = pd.DataFrame([_rec("S1", "2016-05-02", "13", nm, n) for nm, n in
                      (("Baetis rhodani", 10), ("Limnius", 3), ("Gammarus", 40))]
                     + [_rec("S1", "2016-05-20", "10", nm, n) for nm, n in
                        (("Eunotia incisa var. incisa", 30), ("Navicula cf. cryptocephala", 20), ("Nitzschia", 9))]
                     + [_rec("S9", "2016-05-02", "13", nm, n) for nm, n in
                        (("Baetis rhodani", 1), ("Limnius", 1), ("Gammarus", 1))])        # S9: no coordinates
    st = pd.DataFrame({"code_station_hydrobio": ["S1"], "latitude": [48.0], "longitude": [2.5],
                       "code_departement": ["77"], "code_commune": ["77001"]})
    D = FR.build("dev", R, st, altitude=pd.Series({"S1": 55.0}))
    S = D.samples
    assert set(S.index) == {"fr:S1:2016-05-02:13", "fr:S1:2016-05-20:10"}
    row = S.loc["fr:S1:2016-05-02:13"]
    assert row["diatom_key"] == "fr:S1:2016-05-20:10" and row["diatom_offset_days"] == 18
    assert row["fold"] == "G2" and row["region"] == "G2" and row["altitude_m"] == 55.0 and row["source"] == "fr"
    assert S.loc["fr:S1:2016-05-20:10", "source"] == "fr" and not S.loc["fr:S1:2016-05-20:10", "has_inv"]
    assert D.Y.isna().all().all() and list(D.Y.columns) == list(FR.FD.Y_COLUMNS)
    dtok = D.tokens["diatom"].set_index("name")
    assert dtok.loc["EUNOTIA INCISA", "mixed_otu"] == "Eunotia" and dtok.loc["NAVICULA", "count"] == 20


def test_combine_stacks_designs_and_refuses_key_collisions(tables):
    R = pd.DataFrame([_rec("S1", "2016-05-02", "13", nm, n) for nm, n in
                      (("Baetis rhodani", 10), ("Limnius", 3), ("Gammarus", 40))])
    st = pd.DataFrame({"code_station_hydrobio": ["S1"], "latitude": [48.0], "longitude": [2.5],
                       "code_departement": ["77"], "code_commune": ["77001"]})
    D = FR.build("dev", R, st, altitude=pd.Series(dtype=float))
    C = FR.combine(D, FR.FD.restrict(D, []))
    assert list(C.samples.index) == list(D.samples.index) and len(C.tokens["invertebrate"]) == 3
    with pytest.raises(ValueError):
        FR.combine(D, D)
