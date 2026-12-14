# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Addendum_11: the delivered-index regressions (F-A / F-T), the multi-output RF and bio.infer on the French design.

Synthetic data only. The run log, the registry, the code-pin guard and the ledger are redirected or stubbed (as in
`test_bioassess_f_fdev_runner.py`)."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from test_bioassess_f_fdev_runner import R, _designs, _label, _ns, _split  # noqa: E402,F401  (fixture and helpers)
SUPERSEDED_A20 = ("superseded by the published-comparators-only rulings of 2026-12-09 (rows cd0b3e328877, "
                  "da4d6bb7c3a4; addendum_20): the model or stage this test covers is dropped")



# ------------------------------------------------------------------------------------------------ delivered indices
def test_delivered_indices_attach_by_operation_and_support():
    from sentinel.models.bioassess import fdesign as FS
    from sentinel.models.bioassess import fdev as FV

    S = pd.DataFrame({"inv_key": ["fr:S1:2020-05-01:13", "fr:S2:2020-06-01:13", None],
                      "diatom_key": ["fr:S1:2020-05-20:10", None, "fr:S3:2019-01-01:10"]},
                     index=["fr:S1:2020-05-01:13", "fr:S2:2020-06-01:13", "fr:S3:2019-01-01:10"])
    rec = pd.DataFrame([
        ("7613", "S1", "2020-05-01T00:00:00Z", "0.61", "13"),
        ("7613", "S1", "2020-05-01T00:00:00Z", "0.65", "13"),     # two operations: the mean
        ("8057", "S1", "2020-05-01T00:00:00Z", "5.2", "13"),      # an I2M2 component metric
        ("5856", "S1", "2020-05-01T00:00:00Z", "99", "13"),       # a diatom code on support 13: ignored
        ("5856", "S1", "2020-05-20T00:00:00Z", "14.5", "10"),     # IBD of the attached diatom operation
        ("1022", "S3", "2019-01-01T00:00:00Z", "12.0", "10"),
        ("9999", "S2", "2020-06-01T00:00:00Z", "1", "13"),        # not a listed index
        ("1000", "S2", "2020-06-01T00:00:00Z", "n/a", "13"),      # not a number: missing
    ], columns=FS.INDEX_RECORD_COLS)
    X = FS.delivered_indices(S, rec)
    assert list(X.columns) == list(FV.DELIVERED_COLS)
    assert X.loc["fr:S1:2020-05-01:13", "didx_7613"] == pytest.approx(0.63)
    assert X.loc["fr:S1:2020-05-01:13", "didx_8057"] == pytest.approx(5.2)
    assert X.loc["fr:S1:2020-05-01:13", "didx_5856"] == pytest.approx(14.5)
    assert X.loc["fr:S3:2019-01-01:10", "didx_1022"] == pytest.approx(12.0)
    assert np.isnan(X.loc["fr:S2:2020-06-01:13"]).all()


def _with_indices(D, seed=1):
    from sentinel.models.bioassess import fdev as FV

    rng = np.random.default_rng(seed)
    S = D.samples
    fr = (S["source"] == "fr").to_numpy()
    for c in FV.DELIVERED_COLS:
        v = rng.normal(10, 2, len(S))
        v[~fr] = np.nan
        v[rng.random(len(S)) < 0.3] = np.nan
        S[c] = v
    return D


def test_delivered_index_models_train_on_french_rows_only_with_the_parity_rule():
    import test_bioassess_f as T

    from sentinel.models.bioassess import fdev as FV
    from sentinel.models.bioassess import ftrack as F

    D = _with_indices(T._toy())
    S = D.samples
    tr, te = F.training_ids(S, "F-A", "G1", "dev"), F.test_ids(S, "G1", "dev")
    TB = FV.TaxonBlocks(D)
    for m in FV.FRANCE_ONLY:
        inf = {}
        p = FV.fit_predict(m, "ph__pm30d", D, TB, tr, te, seed=0, n_jobs=1, device="cpu", info=inf)
        assert np.isfinite(p).all() and len(p) == len(te)
        want = FV.expected_fit_rows(m, D, tr, "ph__pm30d")
        fr_inv = tr[((S.loc[tr, "source"] == "fr") & S.loc[tr, "has_inv"]).to_numpy()]
        assert inf["parity"]["n_fit_rows"] == want == int(D.Y.loc[fr_inv, "ph__pm30d"].notna().sum())
        FV.parity_against_pool(m, inf["parity"], 10 ** 6, 10 ** 6, n_pool_of_7=1, n_fr_inv_rows_of_7=want)
        with pytest.raises(TypeError):                     # the French row count is required for these models
            FV.parity_against_pool(m, inf["parity"], want, want, n_pool_of_7=1)
        with pytest.raises(AssertionError):
            FV.parity_against_pool(m, inf["parity"], want, want, n_pool_of_7=1, n_fr_inv_rows_of_7=want + 1)


# ------------------------------------------------------------------------------------------------ multi-output RF
def test_mo_rf_leaf_values_are_the_observed_label_means():
    """Comparator table §4: a leaf's value for a target is the mean of the OBSERVED z-scored labels of the training
    rows in it (missing labels count as 0 only in the split search); the tree's own value where none is observed."""
    from sklearn.ensemble import RandomForestRegressor

    from sentinel.models.bioassess import fdev as FV

    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 5))
    Y = np.column_stack([X[:, 0] * 2 + rng.normal(0, 0.1, 400), 10 + X[:, 1] + rng.normal(0, 0.1, 400)])
    Y[rng.random(400) < 0.5, 1] = np.nan                    # half of the second target missing
    Xte = rng.normal(size=(50, 5))
    info = {}
    P = FV.mo_rf_fit_predict(X, Y, Xte, seed=3, n_jobs=1, info=info)
    # independent reference: the same forest, leaf means computed row by row
    obs = np.isfinite(Y)
    mu = np.array([Y[obs[:, j], j].mean() for j in range(2)])
    sd = np.array([Y[obs[:, j], j].std() for j in range(2)])
    Z = np.where(obs, (Y - mu) / sd, 0.0)
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.3, n_jobs=1, random_state=3)
    rf.fit(X, Z)
    ref = np.zeros((50, 2))
    for est in rf.estimators_:
        lt, le = est.apply(X), est.apply(Xte)
        for i, leaf in enumerate(le):
            for j in range(2):
                m = (lt == leaf) & obs[:, j]
                ref[i, j] += Z[m, j].mean() if m.any() else est.tree_.value[leaf, j, 0]
    ref = ref / 300 * sd + mu
    np.testing.assert_allclose(P, ref, rtol=1e-9, atol=1e-9)
    assert info["n_targets"] == 2 and info["max_samples"] is None
    assert np.corrcoef(P[:, 0], Xte[:, 0])[0, 1] > 0.9 and np.corrcoef(P[:, 1], Xte[:, 1])[0, 1] > 0.8


def test_mo_rf_reference_runs_once_per_unit_with_parity(R, tmp_path):
    from sentinel.models.bioassess import fdata as FD
    from sentinel.models.bioassess import ftrack as F

    _, D = _designs(R)
    Dl = _label(R, D, _split(tmp_path / "split.json", units=("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8")))
    assert R.stage_refs(_ns(track="F-A", models="mo_rf__cctx", units="G1")) == 0
    P = pd.read_parquet(R.pred_file("F-A", "mo_rf__cctx", "G1"))
    assert set(P.index) == set(F.test_ids(Dl.samples, "G1", "dev")) and np.isfinite(P.to_numpy()).all()
    side = json.loads(R.pred_file("F-A", "mo_rf__cctx", "G1").with_suffix(".json").read_text())
    inf = side["parts"][0]["info"]["ph__pm30d"]
    assert set(inf["target_matrix"]) <= set(FD.Y_COLUMNS) and "ph__p365" in inf["target_matrix"]
    assert inf["parity"]["n_fit_rows"] == inf["parity"]["n_inv_rows_of_7"]


def test_france_only_models_are_refused_on_f_z(R):
    _designs(R)
    with pytest.raises(SystemExit):
        R.stage_refs(_ns(track="F-Z", models="idx_delivered_ols", targets="ph__pm30d"))


# ------------------------------------------------------------------------------------------------ bio.infer
@pytest.mark.skipif(not (Path("/home/bcheng/miniconda3/envs/rbioinfer/bin/Rscript")).exists(),
                    reason="the bio.infer R environment is not installed")
def test_bioinfer_runs_through_r_and_stores_predictions(R, tmp_path):
    """End to end on a toy with real taxon names: the R `taxonomy` and `fold` modes of the M5-X script, the ITIS
    coverage report, and the parity record (every labelled invertebrate row of the pool)."""
    import test_bioassess_f as T

    from sentinel.models.bioassess import fdata as FD
    from sentinel.models.bioassess import ftrack as F

    D = T._toy(n_inv=200)
    # real names, binomials among them: bio.infer 1.3.6's get.taxonomic matches nothing when every name is one word
    names = ["Baetis rhodani", "Gammarus pulex", "Chironomidae", "Simuliidae", "Hydropsyche siltalai",
             "Leuctra", "Elmis aenea", "Asellus aquaticus", "Oligochaeta", "Ephemerella ignita", "Rhyacophila",
             "Limnephilidae", "Ancylus fluviatilis", "Potamopyrgus antipodarum", "Sericostoma personatum",
             "Heptagenia", "Caenis", "Tipulidae", "Ceratopogonidae", "Glossosomatidae", "Lymnaea", "Pisidium",
             "Nemoura", "Perlodidae", "Polycentropus flavomaculatus", "Silo", "Orectochilus villosus", "Esolus",
             "Limnius volckmari", "Hydraena"]
    tok = D.tokens["invertebrate"].copy()
    tok["name"] = [names[int(str(g)[2:]) % len(names)] for g in tok["genus"]]
    D = FD.MADesign(D.samples, {**D.tokens, "invertebrate": tok}, D.Y, {})
    fr = (D.samples["source"] == "fr").to_numpy()
    Din = FD.MADesign(D.samples.copy(), D.tokens, D.Y.mask(np.repeat(fr[:, None], D.Y.shape[1], 1)), {})
    R.OUT.mkdir(parents=True, exist_ok=True)
    import pickle

    with open(R.design_path("inputs"), "wb") as fh:
        pickle.dump(Din, fh)
    Dl = _label(R, D, _split(tmp_path / "split.json", units=("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8")))
    assert R.stage_refs(_ns(track="F-A", models="bioinfer", units="G1", targets="ph__pm30d")) == 0
    P = pd.read_parquet(R.pred_file("F-A", "bioinfer", "G1"))
    assert set(P.index) == set(F.test_ids(Dl.samples, "G1", "dev")) and np.isfinite(P["ph__pm30d"]).all()
    cov = json.loads((R.OUT / "bioinfer" / "itis_coverage.json").read_text())
    assert cov["french"]["names"] > 0 and cov["french"]["matched_to_itis"] >= 0.8 * cov["french"]["names"]
    side = json.loads(R.pred_file("F-A", "bioinfer", "G1").with_suffix(".json").read_text())
    par = side["parts"][0]["info"]["ph__pm30d"]["parity"]
    assert par["n_fit_rows"] == par["n_inv_rows_of_7"]
    shutil.rmtree(R.OUT / "bioinfer", ignore_errors=True)


# ------------------------------------------------------------------------------------------------ region controls
def test_region_descriptors_follow_the_rules():
    import test_bioassess_f as T

    from sentinel.models.bioassess import fdev as FV
    from sentinel.models.bioassess import fregion as RG
    from sentinel.models.bioassess import ftrack as F

    D = T._toy()
    S = D.samples
    TB = FV.TaxonBlocks(D)
    tr = F.training_ids(S, "F-A", "G1", "dev")
    reg = RG.training_pseudo_regions(S, tr, seed=0)
    assert (reg == RG.training_pseudo_regions(S, tr, seed=0)).all()          # fixed grid, seed 0
    RD = RG.RegionDescriptors().fit(TB, tr, reg)
    n_reg = reg[S.loc[tr, "has_inv"].to_numpy(bool)].nunique()
    assert RD.comp_.shape[0] == min(RG.N_DESC, n_reg - 1)                     # < 21 pseudo-regions: n - 1 components
    assert RD.region_desc_.shape[1] == RG.N_DESC
    assert set(RD.taxa_) <= set(TB.prevalence("invertebrate", tr[S.loc[tr, "has_inv"].to_numpy(bool)]).index)
    te = F.test_ids(S, "G1", "dev")
    d1 = RD.row_descriptors(TB, te, ["G1"] * len(te), seed=0, region_index={"G1": 0})
    assert d1.shape == (len(te), RG.N_DESC) and np.isfinite(d1).all()
    # the context of a row excludes the row itself: dropping one row changes every other row's descriptor
    d2 = RD.row_descriptors(TB, te[1:], ["G1"] * (len(te) - 1), seed=0, region_index={"G1": 0})
    assert not np.allclose(d1[1:], d2)
    # fold assignment: whole pseudo-regions per fold, 5 folds
    folds = RG.oof_folds(reg)
    assert set(folds) <= set(range(RG.N_OOF)) and (folds.groupby(reg).nunique() == 1).all()


def test_region_offset_ridge_and_alpha_choice():
    from sentinel.models.bioassess import fregion as RG

    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, RG.N_DESC))
    r = X[:, 0] * 0.5 + rng.normal(0, 0.05, 40)
    desc = pd.DataFrame(X, index=[f"r{i}" for i in range(40)])
    resid = pd.Series(r, index=desc.index)
    q = rng.normal(size=(10, RG.N_DESC))
    off10, i10 = RG.offset_fit_predict(desc, resid, q, alpha=10.0)
    offcv, icv = RG.offset_fit_predict(desc, resid, q, alpha="cv")
    assert i10["alpha"] == 10.0 and icv["alpha"] in RG.ALPHAS and icv["alpha"] < 100
    assert np.corrcoef(offcv, q[:, 0])[0, 1] > 0.95
    flat = pd.Series(np.zeros(40), index=desc.index)                       # all-tied errors: the larger alpha
    assert RG.choose_alpha(X, flat.to_numpy()) == max(RG.ALPHAS)
    assert np.allclose(RG.offset_fit_predict(desc.iloc[:1], resid.iloc[:1], q)[0], 0.0)     # < 2 regions: no offset


@pytest.mark.skip(reason=SUPERSEDED_A20)
def test_table_forms_item7_ensembles_and_region_offset_runs(R, tmp_path):
    from sentinel.models.bioassess import ftrack as F

    _, D = _designs(R)
    Dl = _label(R, D, _split(tmp_path / "split.json", units=("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8")))
    assert R.stage_refs(_ns(track="F-A", models="rf__community,rf__cctx,gbm__cctx,mo_rf__cctx,pool_mean",
                            units="G1,G2")) == 0
    assert R.stage_table(_ns(track="F-A")) == 0
    T = pd.read_csv(R.OUT / "fdev_table_F-A.csv")
    assert "bens_top3" in set(T["model"])                                  # three item-6 singles are stored
    assert not [m for m in T["model"] if "tabpfn" in m]                    # no TabPFN ensemble (e84863dd805e)
    spec = json.loads((R.OUT / "strongest_ensemble_F-A.json").read_text())
    for t, v in spec.items():        # ranked on the selection score (lead ruling B6, row ecbe4739dc25; addendum_18)
        r2 = T[(T["target"] == t) & T["model"].isin(v["members"])]["selection_component"]
        others = T[(T["target"] == t) & T["model"].isin(R.ITEM6["F-A"]) & ~T["model"].isin(v["members"])][
            "selection_component"]
        assert len(v["members"]) == 3 and (others.empty or r2.min() >= others.max())
    assert R.stage_region_offset(_ns(track="F-A", units="G1")) == 0
    for n in R.REGION_OFFSET:
        P = pd.read_parquet(R.pred_file("F-A", n, "G1"))
        assert set(P.index) == set(F.test_ids(Dl.samples, "G1", "dev")) and np.isfinite(P.to_numpy()).all()
    side = json.loads(R.pred_file("F-A", "region_offset_cv", "G1").with_suffix(".json").read_text())
    t0 = next(iter(spec))
    assert side["info"][t0]["members"] == spec[t0]["members"] and side["info"][t0]["n_oof_rows"] > 0


# ------------------------------------------------------------------------------------------------ decisions
def _table(scores: dict, targets, r2_shift: dict | None = None):
    rows = []
    for m, v in scores.items():
        for t in targets:
            sc = v[t] if isinstance(v, dict) else v
            r2 = sc + (r2_shift or {}).get(m, 0.0)
            rows.append({"model": m, "target": t, "candidate": m.startswith(("ma_", "ens_", "fxr_", "fzr_")),
                         "r2": r2, "r2_anomaly": 2 * sc - r2, "selection_component": sc})
    return pd.DataFrame(rows)


@pytest.mark.skip(reason=SUPERSEDED_A20)
def test_decisions_g6_g7_c_single_member_and_switches(R):
    tg = {"F-A": [f"a{i}" for i in range(6)], "F-T": [f"b{i}" for i in range(6)]}
    base = {"rf__cctx": 0.30, "lgbm_full_tuned__cctx": 0.32, "region_offset": 0.31, "region_offset_cv": 0.305,
            "bens_top3": 0.40, "ma_inv": 0.33, "ma_full": 0.34, "ma_full_rc": 0.341, "ma_full_noattn": 0.30,
            "ma_full_st": 0.339}
    tabs = {k: _table(base, tg[k]) for k in tg}
    d = R.decisions(tabs, tg)
    assert d["g7"]["F-A"]["pass"] and not d["g6"]["fires"]
    assert d["c_single"] == {"F-A": "ma_full", "F-T": "ma_full"}      # #3 ahead by 0.001 only: a tie goes to #2
    assert d["ens_f_member"] == "ma_full"
    assert d["switches"]["F-A"] == {"K-DIA": False, "K-ATT": False, "K-MT": True}    # #9 within 0.002 of #2
    better = {**base, "ma_full_rc": 0.36}
    d = R.decisions({k: _table(better, tg[k]) for k in tg}, tg)
    assert d["c_single"] == {"F-A": "ma_full_rc", "F-T": "ma_full_rc"} and d["ens_f_member"] == "ma_full_rc"
    # G7 fails on F-T (the region-offset ensemble beats #3 on mean pooled R² there): #3 leaves F-T and membership
    t2 = {"F-A": _table(better, tg["F-A"]), "F-T": _table({**better, "region_offset_cv": 0.50}, tg["F-T"])}
    d = R.decisions(t2, tg)
    assert d["g7"]["F-A"]["pass"] and not d["g7"]["F-T"]["pass"]
    assert d["c_single"] == {"F-A": "ma_full_rc", "F-T": "ma_full"} and d["ens_f_member"] == "ma_full"
    # G6: the best of #1-#4' is > 0.02 below the best single comparator on 4 of 6 F-A targets -> no C-single anywhere
    g6 = {**base, "lgbm_full_tuned__cctx": {t: (0.40 if i < 4 else 0.30) for i, t in enumerate(tg["F-A"])}}
    tabs = {"F-A": _table(g6, tg["F-A"]), "F-T": _table(base, tg["F-T"])}
    d = R.decisions(tabs, tg)
    assert d["g6"]["fires"] and d["c_single"] == {"F-A": None, "F-T": None} and d["ens_f_member"] == "ma_full"
    assert d["g6"]["threshold"] == 4 and len(d["g6"]["targets_below"]) == 4
    # the item-7 ensembles and the region-offset models are not "single comparators" for G6 (bens_top3 = 0.40 would
    # have made G6 fire in the base case above)
    d0 = R.decisions({k: _table(base, tg[k]) for k in tg}, tg)
    assert max(d0["g6"]["best_comparator"].values()) == pytest.approx(0.32)


# ------------------------------------------------------------------------------------------------ assemblage variants
def test_assemblage_variants_use_diatom_rows_and_fall_back_to_the_invertebrate_variant():
    import test_bioassess_f as T

    from sentinel.models.bioassess import fdev as FV
    from sentinel.models.bioassess import ftrack as F

    D = T._toy()
    S = D.samples
    TB = FV.TaxonBlocks(D)
    tr, te = F.training_ids(S, "F-A", "G1", "dev"), F.test_ids(S, "G1", "dev")
    te_d = S.loc[te, "diatom_key"].notna().to_numpy()
    assert te_d.any() and (~te_d).any()
    for name, (base, mods) in FV.TRANSFER_VARIANTS.items():
        inf = {}
        p = FV.fit_predict(name, "ph__pm30d", D, TB, tr, te, seed=0, n_jobs=1, device="cpu", info=inf)
        p0 = FV.fit_predict(base, "ph__pm30d", D, TB, tr, te, seed=0, n_jobs=1, device="cpu")
        np.testing.assert_allclose(p[~te_d], p0[~te_d])              # no diatom sample: the invertebrate variant
        assert not np.allclose(p[te_d], p0[te_d])
        want = FV.expected_fit_rows(name, D, tr, "ph__pm30d")
        assert inf["parity"]["n_fit_rows"] == want > 0
        inv = tr[S.loc[tr, "has_inv"].to_numpy(bool)]
        n7d = int(D.Y.loc[inv[S.loc[inv, "diatom_key"].notna().to_numpy()], "ph__pm30d"].notna().sum())
        n7a = int(D.Y.loc[tr[S.loc[tr, "diatom_key"].notna().to_numpy()], "ph__pm30d"].notna().sum())  # A2: + diatom-only
        FV.parity_against_pool(name, inf["parity"], 0, 0, n_pool_of_7=1, n_inv_dia_rows_of_7=n7d, n_dia_rows_of_7=n7a)
        with pytest.raises(TypeError):
            FV.parity_against_pool(name, inf["parity"], 0, 0, n_pool_of_7=1)
