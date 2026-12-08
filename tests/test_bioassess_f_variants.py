# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Comparator variants (protocol §8 "Comparator variants"): the name grammar, the row rules and their parity, and the
region-descriptor and pool-prevalence blocks. Synthetic data only; logs and guards redirected or stubbed."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from test_bioassess_f_fdev_runner import R, _designs, _label, _ns, _split  # noqa: E402,F401


def test_variant_grammar():
    from sentinel.models.bioassess import fdata as FD
    from sentinel.models.bioassess import fdev as FV

    assert FV.parse_variant("rf__cctx+dia") == ("rf__cctx", frozenset({"+dia"}), None)
    assert FV.parse_variant("lgbm_full_tuned__cctx+prev@fr") == ("lgbm_full_tuned__cctx", frozenset({"+prev"}), "fr")
    assert FV.parse_variant("rf__nocoords+aux@nrsa") == ("rf__nocoords", frozenset({"+aux"}), "nrsa")
    assert FV.parse_variant("mo_rf__cctx+rd") == ("mo_rf__cctx", frozenset({"+rd"}), None)
    assert FV.parse_variant("gbm__nocoords+dionly")[1] == {"+dionly", "+dia"}
    for bad in ("rf__cctx+prev+dia", "tabpfn__cctx+dia", "f_rf_member+dia", "lgbm_full_tuned_2a__cctx+rd",
                "rf__cctx+dionly@fr", "nope+dia", "lgbm_full_tuned__cctx+aux", "mo_rf__cctx+aux",
                "rf__cctx@fr@nrsa"):
        with pytest.raises(KeyError):
            FV.parse_variant(bad)
    assert FV.spec_of("mo_rf__cctx+dia")[0] == "mo_rf" and FV.variant_pool("gbm__coords@nrsa") == "nrsa"
    kind, kw = FV.spec_of("rf__cctx+dia+prev")
    assert kind == "rf" and kw["modalities"] == tuple(FD.MODALITIES) and kw["prevalence"]
    assert FV.spec_of("rf__cctx") == ("rf", dict(FV.ML_SPECS["rf__cctx"][1]))
    assert FV.all_rows("rf__cctx+dionly") and not FV.all_rows("rf__cctx+dia")
    assert FV.france_only("rf__cctx@fr") and not FV.france_only("rf__cctx")


def test_variant_rows_and_parity_on_the_toy():
    import test_bioassess_f as T

    from sentinel.models.bioassess import bioset_ma as MA
    from sentinel.models.bioassess import fdata as FD
    from sentinel.models.bioassess import fdev as FV
    from sentinel.models.bioassess import ftrack as F

    D = T._toy()
    S = D.samples
    TB = FV.TaxonBlocks(D)
    tr, te = F.training_ids(S, "F-A", "G1", "dev"), F.test_ids(S, "G1", "dev")
    t = "ph__pm30d"
    lab = lambda ids: int(np.isfinite(D.Y.loc[ids, t].to_numpy(float)).sum())   # noqa: E731
    inv = tr[S.loc[tr, "has_inv"].to_numpy(bool)]
    fr_inv = inv[(S.loc[inv, "source"] == "fr").to_numpy()]
    n_pool = int(len(MA.usable_ids(S, tr, FD.MODALITIES)))
    for name, want in (("rf__cctx+dia", lab(inv)), ("rf__cctx+dionly", lab(tr)), ("rf__cctx@fr", lab(fr_inv)),
                       ("gbm__cctx+prev", lab(inv))):
        inf = {}
        p = FV.fit_predict(name, t, D, TB, tr, te, seed=0, n_jobs=1, device="cpu", info=inf)
        assert np.isfinite(p).all() and inf["parity"]["n_fit_rows"] == want == FV.expected_fit_rows(name, D, tr, t)
        FV.parity_against_pool(name, inf["parity"], lab(tr), lab(inv), n_pool_of_7=n_pool,
                               n_fr_inv_rows_of_7=lab(fr_inv))
    inf = {}
    FV.fit_predict("gbm__cctx+prev", t, D, TB, tr, te, seed=0, n_jobs=1, device="cpu", info=inf)
    with pytest.raises(AssertionError, match="pool prevalence"):           # built on another pool: refused
        FV.parity_against_pool("gbm__cctx+prev", inf["parity"], lab(tr), lab(inv), n_pool_of_7=n_pool + 1)
    with pytest.raises(ValueError, match="region descriptors"):
        FV.fit_predict("rf__cctx+rd", t, D, TB, tr, te, seed=0, n_jobs=1, device="cpu")


def test_region_descriptor_variant_runs_after_g4_only(R, tmp_path):
    from sentinel.models.bioassess import ftrack as F

    _, D = _designs(R)
    with pytest.raises(SystemExit):                                         # inputs design: no units, refused
        R.stage_refs(_ns(track="F-Z", models="rf__nocoords+rd", targets="ph__pm30d"))
    Dl = _label(R, D, _split(tmp_path / "split.json", units=("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8")))
    assert R.stage_refs(_ns(track="F-A", models="rf__cctx+rd,rf__cctx@fr", units="G1")) == 0
    P = pd.read_parquet(R.pred_file("F-A", "rf__cctx+rd", "G1"))
    assert set(P.index) == set(F.test_ids(Dl.samples, "G1", "dev")) and np.isfinite(P.to_numpy()).all()
    side = json.loads(R.pred_file("F-A", "rf__cctx+rd", "G1").with_suffix(".json").read_text())
    assert side["parts"][0]["info"]["ph__pm30d"]["parity"]["blocks"]["region_descriptors"] == 20
    with pytest.raises(SystemExit):                                         # "@fr" is not an F-Z pool
        R.stage_refs(_ns(track="F-Z", models="rf__nocoords@fr", targets="ph__pm30d"))


# ------------------------------------------------------------------------------------------------ the protocol
def test_single_changes_per_track():
    import importlib.util

    spec = importlib.util.spec_from_file_location("fdev_runner_v", ROOT / "scripts/eval/bioassess_f_fdev.py")
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    assert M.single_changes("rf__cctx", "F-A") == ["rf__cctx+dia", "rf__cctx+dionly", "rf__cctx+prev", "rf__cctx+rd",
                                                   "rf__cctx+aux", "rf__cctx@fr"]
    assert M.single_changes("mo_rf__nocoords", "F-Z") == ["mo_rf__nocoords+dia", "mo_rf__nocoords+dionly",
                                                          "mo_rf__nocoords+prev", "mo_rf__nocoords+rd",
                                                          "mo_rf__nocoords@nrsa"]       # no "+aux" on a multi-output RF
    assert not [v for v in M.single_variants("F-A") if v.startswith("lgbm_full_tuned")]   # the tuned GBM: proxy rule
    assert M.combine("rf__cctx", ["@fr", "+prev"]) == "rf__cctx+prev@fr"
    assert M.combine("rf__cctx", ["+dionly", "@fr"]) is None


def test_variant_plan_combines_the_best_two_and_tunes_on_the_proxy_choice():
    import importlib.util

    spec = importlib.util.spec_from_file_location("fdev_runner_v2", ROOT / "scripts/eval/bioassess_f_fdev.py")
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    rows = [("rf__cctx", "a", 0.30), ("rf__cctx+dia", "a", 0.33), ("rf__cctx+prev", "a", 0.32),
            ("rf__cctx+dionly", "a", 0.31), ("rf__cctx", "b", 0.30), ("rf__cctx+dia", "b", 0.305),
            ("gbm__cctx", "a", 0.30), ("gbm__cctx+aux", "a", 0.50), ("gbm__cctx+prev", "a", 0.35),
            ("gbm__cctx@fr", "a", 0.20)]
    T = pd.DataFrame(rows, columns=["model", "target", "selection_component"])
    plan = M.variant_plan(T, "F-A", ["a", "b"], "combos")
    assert plan["runs"] == {"rf__cctx+dia+prev": ["a"], "gbm__cctx+prev+aux": ["a"]}   # b: gain 0.005, no combination
    T2 = pd.concat([T, pd.DataFrame([("gbm__cctx+prev+aux", "a", 0.60)], columns=T.columns)])
    plan = M.variant_plan(T2, "F-A", ["a", "b"], "tuned", plan)
    assert plan["runs"]["lgbm_full_tuned__cctx+prev"] == ["a"]           # the proxy's best without "+aux"
    assert plan["phases"] == ["combos", "tuned"]


def test_aux_features_are_out_of_fold_by_station():
    import test_bioassess_f as T

    from sentinel.models.bioassess import fdev as FV
    from sentinel.models.bioassess import ftrack as F

    D = T._toy()
    S = D.samples
    TB = FV.TaxonBlocks(D)
    tr, te = F.training_ids(S, "F-A", "G1", "dev"), F.test_ids(S, "G1", "dev")
    A = FV.aux_oof_features("rf__cctx", D, TB, tr, te, seed=0, n_jobs=1)
    assert set(A.columns) <= set(FV.AUX_COLUMNS) and len(A.columns) >= 3
    assert set(A.index) == set(tr) | set(te) and np.isfinite(A.to_numpy()).all()
    c = A.columns[0]
    full = FV.fit_predict("rf__cctx", c, D, TB, tr, te, seed=0, n_jobs=1, device="cpu")
    np.testing.assert_allclose(A.loc[te, c].to_numpy(float), full)       # rows to predict: the fit on all rows
    inf = {}
    p = FV.fit_predict("rf__cctx+aux", "ph__pm30d", D, TB, tr, te, seed=0, n_jobs=1, device="cpu", info=inf,
                       aux_feats=A)
    assert np.isfinite(p).all() and "ph__pm30d" not in inf["parity"]["blocks"]["auxiliary_oof"]
    A2 = A.copy()
    A2["ph__pm30d"] = 0.0                                                # a target's own prediction is never a feature
    inf2 = {}
    FV.fit_predict("rf__cctx+aux", "ph__pm30d", D, TB, tr, te, seed=0, n_jobs=1, device="cpu", info=inf2,
                   aux_feats=A2)
    assert "ph__pm30d" not in inf2["parity"]["blocks"]["auxiliary_oof"]


def _with_nrsa(D, n=30, seed=0):
    from sentinel.models.bioassess import fdata as FD

    rng = np.random.default_rng(seed)
    S = D.samples.copy()
    S["nrsa_allowed"] = False
    rows, toks = [], []
    names = sorted(set(D.tokens["invertebrate"]["name"]))[:20]
    tk = D.tokens["invertebrate"].drop_duplicates("name").set_index("name")
    for i in range(n):
        key = f"nrsa:v{i}"
        rows.append({"key": key, "source": "nrsa", "station": f"nrsa:s{i}", "date": pd.Timestamp("2009-07-01"),
                     "lat": 40.0 + rng.uniform(-3, 3), "lon": -100.0 + rng.uniform(-3, 3), "altitude_m": 500.0,
                     "region": "nrsa:R", "location_id": f"nrsaL{i}", "has_inv": True, "inv_key": key,
                     "diatom_key": None, "diatom_offset_days": np.nan, "protocol_invertebrate": "nrsa:benthic",
                     "protocol_diatom": None, "fold": "NRSA", "lock_role": None, "uk_allowed": False,
                     "nrsa_allowed": True})
        for nm in rng.choice(names, size=6, replace=False):
            r = tk.loc[nm]
            toks.append({"key": key, "name": nm, **{c: r[c] for c in ("phylum", "class", "order", "family", "genus",
                                                                       "mixed_otu")}, "count": 5.0, "log_class": 1.0})
    N = pd.DataFrame(rows).set_index("key")
    N["doy_sin"], N["doy_cos"] = FD.doy_features(N["date"])
    S2 = pd.concat([S, N])
    Y = pd.concat([D.Y, pd.DataFrame(rng.normal(size=(n, len(FD.Y_COLUMNS))), index=N.index, columns=D.Y.columns)])
    tok = {"invertebrate": pd.concat([D.tokens["invertebrate"], pd.DataFrame(toks)], ignore_index=True),
           "diatom": D.tokens["diatom"]}
    return FD.MADesign(S2, tok, Y, {})


def test_nrsa_pool_option_is_f_z_only_and_never_the_candidate_pool():
    import test_bioassess_f as T

    from sentinel.models.bioassess import fdev as FV
    from sentinel.models.bioassess import ftrack as F

    D = _with_nrsa(T._toy())
    S = D.samples
    base = F.training_ids(S, "F-Z", None, "dev")
    ext = F.training_ids(S, "F-Z", None, "dev", extra=("nrsa",))
    assert not (S.loc[base, "source"] == "nrsa").any() and (S.loc[ext, "source"] == "nrsa").sum() == 30
    with pytest.raises(ValueError):
        F.training_ids(S, "F-A", "G1", "dev", extra=("nrsa",))
    with pytest.raises(F.FitGuardError):                                 # the default guard refuses NRSA rows
        F.assert_fit_ids(ext, S, "F-Z", None, "dev")
    F.assert_fit_ids(ext, S, "F-Z", None, "dev", extra=("nrsa",))
    TB = FV.TaxonBlocks(D)
    te = S.index[(S["source"] == "fr").to_numpy()][:10]
    inf = {}
    p = FV.fit_predict("rf__nocoords@nrsa", "ph__pm30d", D, TB, ext, te, seed=0, n_jobs=1, device="cpu", info=inf)
    assert np.isfinite(p).all()
    assert inf["parity"]["n_fit_rows"] == FV.expected_fit_rows("rf__nocoords@nrsa", D, ext, "ph__pm30d")
    assert inf["parity"]["n_fit_rows"] > FV.expected_fit_rows("rf__nocoords", D, base, "ph__pm30d")


def test_nrsa_rows_map_the_f_z_targets_and_the_uk_resolution():
    from sentinel.models.bioassess import fdata as FD
    from sentinel.models.bioassess import fdesign as FS

    class N:
        samples = pd.DataFrame({"site_id": ["a", "b"], "lat": [40.0, 41.0], "lon": [-100.0, -101.0],
                                "elevation_m": [300.0, np.nan], "ag_eco9": ["X", "Y"], "location_id": [1, 2]},
                               index=["nrsa0809-1", "nrsa1314-2"])
        tokens = pd.DataFrame({"visit_id": ["nrsa0809-1", "nrsa0809-1", "nrsa1314-2"],
                               "name": ["BAETIS", "CHIRONOMIDAE", "BAETIS"], "phylum": ["A", "A", "A"],
                               "class": ["I", "I", "I"], "order": ["E", "D", "E"],
                               "family": ["BAETIDAE", "CHIRONOMIDAE", "BAETIDAE"], "genus": ["BAETIS", None, "BAETIS"],
                               "identification_rank": ["genus", "family", "genus"], "count": [10.0, 3.0, 200.0]})
    chem = pd.DataFrame({"ph_lab_su": [7.1, np.nan], "cond_us_cm": [250.0, 0.5], "chloride_mg_l": [10.0, 3.0],
                         "no3_n_mg_l": [0.5, 0.001], "nh4_n_mg_l": [0.02, 0.05]}, index=["nrsa0809-1", "nrsa1314-2"])
    dates = pd.Series(["2009-07-01", "2013-08-01"], index=["nrsa0809-1", "nrsa1314-2"])
    D = FS.nrsa_rows(N, chem, dates, genus_families={"BAETIDAE"})
    S, Y = D.samples, D.Y
    assert list(S.index) == ["nrsa:nrsa0809-1", "nrsa:nrsa1314-2"] and (S["source"] == "nrsa").all()
    assert S["nrsa_allowed"].all() and not S["uk_allowed"].any() and (S["fold"] == "NRSA").all()
    assert Y.loc["nrsa:nrsa0809-1", "ph__pm30d"] == pytest.approx(7.1)
    assert Y.loc["nrsa:nrsa1314-2", "log10_cond25_us_cm__pm30d"] == pytest.approx(0.0)      # floor 1 µS/cm
    assert Y.loc["nrsa:nrsa1314-2", "log10_no3n_mg_l__pm30d"] == pytest.approx(-2.0)        # floor 0.01 mg N/L
    assert Y[[c for c in FD.Y_COLUMNS if c.endswith("__p365") or c.startswith("log10_po4p")]].isna().all().all()
    t = D.tokens["invertebrate"]
    assert set(t["mixed_otu"]) == {"BAETIS", "CHIRONOMIDAE"}            # the UK EA resolution (genus family: genus)
    assert t.loc[t["count"] == 200.0, "log_class"].iloc[0] == 3.0
