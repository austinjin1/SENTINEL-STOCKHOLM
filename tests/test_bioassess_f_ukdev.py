# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M5-F UK development design (protocol §9.4): fold invariants, fit guard, featurizer rules.

The design tests read the stored design of allowed UK rows (``scripts/eval/bioassess_f_ukdev.py design``) and are
skipped when it is absent. No French file is read; no model is fitted.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentinel.models.bioassess import fdev as FV
from sentinel.models.bioassess import ftrack as F

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (ROOT / "sentinel/models/bioassess/fdev.py", ROOT / "scripts/eval/bioassess_f_ukdev.py")


def test_sources_keep_the_m5f_separation():
    for f in SOURCES:
        s = f.read_text()
        for banned in ("load_pretrained_encoder", "load_uk(", "keys.env", "torch.load(", "locked_dir("):
            assert banned not in s, (f.name, banned)
    runner = SOURCES[1].read_text()
    assert "assert_fit_ids(" in runner and "assert_stamped()" in runner


def test_reference_set_and_members_are_defined():
    known = set(FV.SIMPLE) | set(FV.TRANSFER) | set(FV.INDEX_MODELS) | set(FV.ML_SPECS)
    assert set(FV.UK_REFERENCES) <= known and set(FV.MEMBERS_B2) <= set(FV.ML_SPECS)
    assert not set(FV.UK_REFERENCES) & set(FV.MEMBERS_B2)
    for m in FV.MEMBERS_B2:                                    # ruling B2: no coordinates, no count descriptors
        kw = FV.ML_SPECS[m][1]
        assert kw["numeric"] == F.CONTEXT_COLS_NO_COORDS and kw["descriptors"] is False
    assert FV.fold_tag("A - B") == "ukdev:A - B"


@pytest.fixture(scope="module")
def dev():
    f = FV.UKDEV_DIR / "design.pkl"
    if not f.exists():
        pytest.skip("UK development design not built")
    with open(f, "rb") as fh:
        D, role = pickle.load(fh)
    return FV.UKDev(D, role)


def _km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(a))


def test_fold_invariants_and_guard(dev):
    S = dev.D.samples
    assert S["source"].isin(("uk", "ukd")).all()             # UK invertebrate rows and UK diatom-only rows
    for g in (dev.areas[0], dev.areas[len(dev.areas) // 2], dev.areas[-1]):
        tr, te, ctx = dev.training_ids(g), dev.test_ids(g), dev.context_ids(g)
        assert len(tr) and len(te) and not len(tr.intersection(te)) and not len(tr.intersection(ctx))
        assert set(te) <= set(ctx)
        assert pd.to_datetime(S.loc[tr, "date"]).max() <= pd.Timestamp(FV.UKDEV_TRAIN_TO)
        d = pd.to_datetime(S.loc[te, "date"])
        assert d.min() >= pd.Timestamp(FV.UKDEV_TEST_FROM) and d.max() <= pd.Timestamp(FV.UKDEV_TEST_TO)
        assert (S.loc[te, "region"] == g).all() and not (S.loc[tr, "region"] == g).any()
        assert not set(S.loc[tr, "location_id"]) & set(S.loc[te, "location_id"])
        st = S.loc[te, ["lat", "lon"]].drop_duplicates().to_numpy(float)
        box = S.loc[tr, ["lat", "lon"]].drop_duplicates().to_numpy(float)
        near = box[(np.abs(box[:, 0][:, None] - st[:, 0][None]) < 0.02).any(axis=1)]
        if len(near):
            dmin = min(_km(a, b, st[:, 0], st[:, 1]).min() for a, b in near)
            assert dmin > 1.0
        dev.assert_fit_ids(tr, g)
        with pytest.raises(F.FitGuardError):
            dev.assert_fit_ids(te[:5], g)                       # pseudo-test rows
        other = S.index[(S["region"] == g) & (pd.to_datetime(S["date"]) <= pd.Timestamp(FV.UKDEV_TRAIN_TO))]
        if len(other):
            with pytest.raises(F.FitGuardError):
                dev.assert_fit_ids(other[:5], g)                # rows of the held-out area


def test_featurizer_rules(dev):
    TB = FV.TaxonBlocks(dev.D)
    g = dev.areas[0]
    tr, te = dev.training_ids(g)[:20000], dev.test_ids(g)[:50]
    kind, kw = FV.ML_SPECS["b2_tabpfn_zs"]
    fz = FV.FFeaturizer(**kw).fit(TB, tr)
    X = fz.transform(TB, te)
    assert X.shape[0] == len(te) and X.shape[1] <= FV.TABPFN_MAX_COLS == 500
    assert fz.transform(TB, tr[:30]).shape[1] == X.shape[1]
    kind, kw = FV.ML_SPECS["rf__nocoords"]
    fr = FV.FFeaturizer(**kw).fit(TB, tr)
    Xr = fr.transform(TB, te)
    assert np.isfinite(Xr).all()                              # RF inputs: no missing values
    idx = TB.indices(te)
    assert idx.shape == (len(te), len(FV.INDEX_COLS))
    ok = np.isfinite(idx).all(axis=1)
    assert ok.any() and (idx[ok, 1] <= idx[ok, 0]).all() and ((idx[ok, 2] >= 0) & (idx[ok, 2] <= 1)).all()


def test_memlm_is_the_published_model_in_two_input_forms():
    """Comparator table §9 (2026-11-12T06:05Z, 06:25Z): MEMLM is RF + extremely randomised trees + LightGBM,
    1,000 trees each, stacked by a multiple linear regression whose weights come from an internal 5-fold CV of the
    training rows; it exists in both input forms, and only the published tree count is a comparator."""
    assert FV.MEMLM_PARAMS == {"n_estimators": 1000, "min_samples_leaf": 3, "max_features": 0.3, "cv_folds": 5}
    assert FV.MEMLM_REDUCED == 300
    comparator = {k for k, v in FV.MEMLM_SPECS.items() if v[2]}
    assert comparator == {"memlm__raw", "memlm__hellinger"}
    assert {v[0] for v in FV.MEMLM_SPECS.values()} == {"raw", "hellinger"}
    for name, (_form, trees, is_cmp) in FV.MEMLM_SPECS.items():
        assert (trees == FV.MEMLM_PARAMS["n_estimators"]) is is_cmp, name
        assert (trees == FV.MEMLM_REDUCED) is (not is_cmp), name
    assert "not the published setting" in FV.MEMLM_LABEL[False] and "300" in FV.MEMLM_LABEL[False]
    assert FV.MEMLM_LABEL[True] == "MEMLM (reimplemented)"
    rng = np.random.default_rng(3)
    X = rng.normal(size=(90, 5))
    y = 1.5 * X[:, 0] - X[:, 2] + rng.normal(0, 0.25, 90)
    Xte = rng.normal(size=(15, 5))
    info: dict = {}
    p = FV.memlm_fit_predict(X, y, Xte, seed=0, n_jobs=2, n_estimators=10, info=info)
    assert p.shape == (15,) and np.isfinite(p).all()
    assert set(info["memlm_weights"]) == {"rf", "ert", "gbm"}        # three members, one weight each
    assert info["memlm_cv_folds"] == 5 and info["memlm_n_estimators"] == 10
    assert info["memlm_fit_seconds"] > 0 and set(info["memlm_member_seconds"]) == {"rf", "ert", "gbm"}
    # the stack is fitted on out-of-fold predictions, so it is not a plain average
    assert not np.allclose(list(info["memlm_weights"].values()), 1 / 3, atol=1e-6)
    same = FV.memlm_fit_predict(X, y, Xte, seed=0, n_jobs=2, n_estimators=10)
    assert np.allclose(p, same)                                      # seeded: the same cell reproduces


def test_hellinger_is_a_row_wise_closure_not_a_per_feature_transform(dev):
    """Why the MEMLM input form is a real choice (comparator table §9, 2026-11-12T06:25Z): the Hellinger value is
    sqrt(count / sample total), so two samples with the SAME raw count for a taxon can be ordered differently
    under the two forms — a threshold split does not partition the rows the same way, and the fitted trees differ.
    """
    TB = FV.TaxonBlocks(dev.D)
    ids = dev.D.samples.index[dev.D.samples["has_inv"].to_numpy(bool)][:4000]
    taxa = list(TB.prevalence("invertebrate", ids).sort_values(ascending=False).index[:40])
    raw, has_r = TB.raw_counts("invertebrate", ids, taxa)
    hel, has_h = TB.hellinger("invertebrate", ids, taxa)
    assert (has_r == has_h).all() and raw.shape == hel.shape
    assert np.nanmax(raw) > 1.5 and np.nanmax(hel) <= 1.0 + 1e-9     # counts vs shares of the sample total
    inversions = 0
    for j in range(raw.shape[1]):
        r, h = raw[:, j], hel[:, j]
        for a in range(0, len(r) - 1, 97):                           # sample pairs cheaply
            b = a + 1
            if r[a] == r[b] and r[a] > 0 and not np.isclose(h[a], h[b]):
                inversions += 1                                      # equal raw count, different Hellinger value
            elif r[a] > r[b] and h[a] < h[b]:
                inversions += 1                                      # the order itself inverts
    assert inversions > 0, "the two input forms would be interchangeable, which the §9 line denies"
    # and the featurizer really serves the two forms
    fz_r = FV.FFeaturizer(descriptors=False, taxon_form="raw").fit(TB, ids[:500])
    fz_h = FV.FFeaturizer(descriptors=False, taxon_form="hellinger").fit(TB, ids[:500])
    A, B = fz_r.transform(TB, ids[:50]), fz_h.transform(TB, ids[:50])
    assert A.shape == B.shape and not np.allclose(A, B)
    with pytest.raises(ValueError, match="taxon_form"):
        FV.FFeaturizer(taxon_form="relative").fit(TB, ids[:50]).transform(TB, ids[:50])


# ------------------------------------------------------------------------------------------------ round 3 (fdev)
def test_round3_lgbm_settings_are_the_parity_check_settings():
    import importlib.util

    from sentinel.models.bioassess import fdev as FV

    spec = importlib.util.spec_from_file_location("kgbm", ROOT / "scripts/eval/bioassess_r3_parity_kgbm.py")
    K = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(K)
    assert FV.lgbm_settings() == K.settings() and len(FV.lgbm_settings()) == 24


def test_round3_lgbm_tuned_runs_on_all_rows_and_records_its_choice():
    import numpy as np

    from sentinel.models.bioassess import fdev as FV

    rng = np.random.default_rng(0)
    X, Xt = rng.normal(size=(240, 6)), rng.normal(size=(30, 6))
    y = X[:, 0] + 0.3 * rng.normal(size=240)
    info = {}
    p = FV.lgbm_tuned_fit_predict(X, y, np.repeat(["a", "b", "c", "d"], 60), Xt, seed=0, n_jobs=2, info=info)
    t = info["lgbm_tuned"]
    assert p.shape == (30,) and np.isfinite(p).all() and t["n_rows"] == 240 and t["n_trees"] >= 50
    assert t["inner_grouped"] and 0 <= t["setting"] < 24


def test_round3_rf_below_the_sample_size_is_the_yaml_rf_exactly():
    import numpy as np

    from sentinel.models.bioassess import fdev as FV
    from sentinel.models.bioassess import xdev as XD

    rng = np.random.default_rng(1)
    X, Xt = rng.normal(size=(200, 5)), rng.normal(size=(20, 5))
    y = X[:, 1] + rng.normal(size=200)
    np.testing.assert_allclose(FV.rf_fit_predict(X, y, Xt, seed=3, n_jobs=2),
                               XD._fit_learner("rf", X, y, Xt, 3, 2), atol=0)


def test_round3_b1_members_and_no_row_cap_except_tabpfn():
    import re

    from sentinel.models.bioassess import fdev as FV

    assert FV.MEMBERS_B2 == ("b2_rf_zs", "b2_lgbm_zs") and FV.ML_SPECS["b2_lgbm_zs"][0] == "lgbm_tuned"
    assert all(FV.ML_SPECS[m][0] != "tabpfn" for m in FV.MEMBERS_B2)       # B1: no TabPFN in a credited ensemble
    assert all("modalities" in FV.ML_SPECS[m][1] for m in FV.ALL_ROW_2A)    # FIC.3: the GBM that sees S1
    src = (ROOT / "sentinel/models/bioassess/fdev.py").read_text()
    body = src[src.index("def fit_predict("):]
    calls = re.findall(r"stratified_subsample\(([^)]*)\)", body)
    assert calls and all("TABPFN_MAX_ROWS" in c for c in calls), calls      # A4: only TabPFN keeps a context cap


def test_round3_rule_controls_noset_and_swap():
    import numpy as np
    import pandas as pd
    import pytest

    from sentinel.models.bioassess import fdev as FV

    idx = pd.Index(["a", "b", "c"])
    P = {n: pd.DataFrame({"t1": np.full(3, v), "t2": np.full(3, 10 * v)}, index=idx)
         for n, v in (("b2_rf_zs", 1.0), ("b2_lgbm_zs", 3.0), ("wapls2", 5.0), ("knn_mat", 7.0), ("tabpfn__nocoords", 9.0),
                      ("ma_zs", 100.0))}
    scores = {"wapls2": {"t1": 0.30, "t2": 0.10}, "knn_mat": {"t1": 0.20, "t2": 0.40},
              "tabpfn__nocoords": {"t1": 0.99, "t2": 0.99}, "ma_zs": {"t1": 1.0, "t2": 1.0}}
    out, chosen = FV.rule_controls(FV.MEMBERS_B2, P, scores, eligible=list(P))
    assert chosen == {"t1": "tabpfn__nocoords", "t2": "tabpfn__nocoords"}   # F8 (addendum_05): TabPFN may be the partner
    out, chosen = FV.rule_controls(FV.MEMBERS_B2, P, scores, eligible=[n for n in P if not n.startswith("tabpfn")])
    assert chosen == {"t1": "wapls2", "t2": "knn_mat"}                 # never a BioSet-MA model
    np.testing.assert_allclose(out["noset"]["t1"], 2.0)
    np.testing.assert_allclose(out["swap"]["t1"], (1 + 3 + 5) / 3)
    np.testing.assert_allclose(out["swap"]["t2"], (10 + 30 + 70) / 3)
    scores["knn_mat"]["t1"] = 0.30                                     # tie: the first name in sorted order
    no_pfn = [n for n in P if not n.startswith("tabpfn")]
    assert FV.rule_controls(FV.MEMBERS_B2, P, scores, eligible=no_pfn)[1]["t1"] == "knn_mat"
    with pytest.raises(ValueError):
        FV.rule_controls(("ma_zs", "b2_rf_zs"), P, scores, eligible=list(P))
    with pytest.raises(KeyError):
        FV.rule_controls(("b2_rf_zs", "gbm__nocoords"), P, scores, eligible=list(P))


# ------------------------------------------------------------------------------------------------ addendum_03
def test_knn_mat_is_deterministic_and_equals_sklearn_without_ties():
    """Review F12: ties are broken by training-row order; without ties the prediction is scikit-learn's."""
    import numpy as np
    from sklearn.neighbors import KNeighborsRegressor

    from sentinel.models.bioassess import fdev as FV

    rng = np.random.default_rng(3)
    X, Xt, y = rng.random((300, 12)), rng.random((40, 12)), rng.random(300)
    ref = KNeighborsRegressor(n_neighbors=10, weights="distance").fit(X, y).predict(Xt)
    np.testing.assert_allclose(FV.knn_distance_predict(X, y, Xt), ref, atol=1e-12)
    Xd, yd = np.repeat(X[:20], 4, axis=0), rng.random(80)                       # exact ties everywhere
    a = FV.knn_distance_predict(Xd, yd, Xt)
    perm = rng.permutation(80)
    assert np.array_equal(a, FV.knn_distance_predict(Xd, yd, Xt))
    assert np.isfinite(FV.knn_distance_predict(Xd, yd, Xd[:3])).all()           # zero distances: unweighted mean
    assert np.isfinite(FV.knn_distance_predict(Xd[perm], yd[perm], Xt)).all()


def test_pool_prevalence_columns_leave_one_out_and_missing_rule():
    """Review F1 / protocol §9.1: one column per feature taxon; own sample left out; pool < 10 -> missing."""
    import numpy as np
    import pandas as pd

    from sentinel.models.bioassess import fdev as FV
    from sentinel.models.bioassess import fdata as FD

    n = 30
    S = pd.DataFrame({"inv_key": [f"i{k}" for k in range(n)], "diatom_key": None, "lat": 50.0, "lon": 2.0,
                      "has_inv": True}, index=[f"r{k}" for k in range(n)])
    tok = pd.DataFrame({"key": [f"i{k}" for k in range(n)] * 2, "mixed_otu": ["A"] * n + ["B"] * n,
                        "count": [1.0] * n + [1.0 if k < 10 else 0.0 for k in range(n)]})
    tok = tok[tok["count"] > 0]
    D = FD.MADesign(S, {"invertebrate": tok, "diatom": tok.iloc[:0]}, pd.DataFrame(index=S.index))
    TB = FV.TaxonBlocks(D)
    tr = S.index[:20]
    pp = FV.pool_prevalence_fit(TB, "invertebrate", tr, ["A", "B"])
    P = FV.pool_prevalence_columns(pp, TB, "invertebrate", S.index, ["A", "B"])
    np.testing.assert_allclose(P[:, 0], 1.0)                                    # every pool sample lists A
    np.testing.assert_allclose(P[0, 1], 9 / 19)                                 # own sample (lists B) left out
    np.testing.assert_allclose(P[15, 1], 10 / 19)
    np.testing.assert_allclose(P[25, 1], 10 / 20)                               # a test row is not in the pool
    small = FV.pool_prevalence_fit(TB, "invertebrate", S.index[:9], ["A", "B"])
    assert np.isnan(FV.pool_prevalence_columns(small, TB, "invertebrate", S.index[20:], ["A", "B"])).all()


def test_2a_carries_prevalence_and_pool_parity_refuses_otherwise():
    import pytest

    from sentinel.models.bioassess import fdev as FV

    assert all(FV.ML_SPECS[m][1].get("prevalence") for m in FV.ALL_ROW_2A)
    ok = {"n_fit_rows": 50, "blocks": {"modalities": ["invertebrate", "diatom"], "prevalence": True}}
    FV.parity_against_pool("lgbm_full_tuned_2a__nocoords", ok, 50, 40)
    with pytest.raises(AssertionError, match="pool-prevalence"):
        FV.parity_against_pool("lgbm_full_tuned_2a__nocoords", {**ok, "blocks": {"modalities": ["invertebrate",
                                                                                                "diatom"]}}, 50, 40)
    with pytest.raises(AssertionError, match="candidate"):
        FV.parity_against_pool("lgbm_full_tuned_2a__nocoords", ok, 51, 40)
    FV.parity_against_pool("rf__nocoords", {"n_fit_rows": 40}, 50, 40)          # invertebrate rows of #7
    with pytest.raises(ValueError):
        FV.rule_controls(("b2_rf_zs", "b2_tabpfn_zs"), {}, {}, eligible=[])     # F7: never a TabPFN member


def test_f8_tabpfn_may_be_the_swap_partner_but_never_a_member():
    """Lead ruling F8 of 2026-12-08 (addendum_05): v2, 2.5 and 3.5 are eligible swap partners; the baseline members of
    a matched control, like the credited ensembles (B1), contain no TabPFN; the retired b2_tabpfn_zs is never eligible."""
    import numpy as np
    import pandas as pd
    import pytest

    from sentinel.models.bioassess import fdev as FV

    idx = pd.Index(["a", "b"])
    P = {n: pd.DataFrame({"t": np.full(2, v)}, index=idx) for n, v in
         (("b2_rf_zs", 1.0), ("b2_lgbm_zs", 3.0), ("tabpfn35__coords", 8.0), ("b2_tabpfn_zs", 9.0), ("wapls2", 2.0))}
    S = {"tabpfn35__coords": {"t": 0.5}, "b2_tabpfn_zs": {"t": 0.9}, "wapls2": {"t": 0.1}}
    out, chosen = FV.rule_controls(FV.MEMBERS_B2, P, S, eligible=list(P))
    assert chosen == {"t": "tabpfn35__coords"}                         # b2_tabpfn_zs (0.9) is not eligible
    np.testing.assert_allclose(out["swap"]["t"], (1 + 3 + 8) / 3)
    for bad in (("b2_rf_zs", "tabpfn35__coords"), ("b2_rf_zs", "b2_tabpfn_zs")):
        with pytest.raises(ValueError):
            FV.rule_controls(bad, P, S, eligible=list(P))
    assert not any("tabpfn" in m for m in FV.MEMBERS_B2 + FV.ENS_ZS)  # credited ensembles: no TabPFN (B1)


def test_round3_uk_ma_stage_fits_f_z_configs_only_and_is_never_scored():
    """Addendum_06 (lead ruling of 2026-12-08): the UK 'ma' stage fits #7 / #10 under the code-pin guard, prints no
    inner-validation number, writes pred_r3/, and the table keeps every BioSet-MA model and ensemble out (B2)."""
    import ast

    src = (ROOT / "scripts/eval/bioassess_f_ukdev.py").read_text()
    body = src[src.index("def stage_ma("):src.index("def _stored(")]
    assert "round3_guard(a)" in body and "PRED_R3" in body and '"log": None}' in body
    assert "the 'ma' stage is closed" not in body
    tree = ast.parse(src)
    consts = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
              for t in n.targets if isinstance(t, ast.Name) and t.id in ("UK_MA_RECIPES", "NOT_TABLED_R3")}
    assert consts["UK_MA_RECIPES"] == ("ma_zs", "ma_zs_inv")
    assert all(any(m.startswith(p) for p in consts["NOT_TABLED_R3"]) for m in
               ("ma_zs", "ma_zs_inv", "ma_zs_inv_noregion", "ens_zs"))


def test_r5_table_refuses_candidates(monkeypatch):
    """Re-check R5: the B2 refusal itself. `table --candidates` must raise before reading any prediction."""
    import importlib.util
    import types

    import pytest

    spec = importlib.util.spec_from_file_location("ukrun_r5", ROOT / "scripts/eval/bioassess_f_ukdev.py")
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    monkeypatch.setattr(R, "round3_guard", lambda a: "f" * 64)
    monkeypatch.setattr(R, "load_dev", lambda: (_ for _ in ()).throw(AssertionError("read before refusing")))
    with pytest.raises(SystemExit):
        R.stage_table(types.SimpleNamespace(candidates=True, seed=0, log_registry=False, codepin_sha="f" * 64))


# ------------------------------------------------------------------------------------------------ addendum_07
def test_r1_2a_prevalence_is_built_on_the_candidate_pool_not_the_labelled_rows(monkeypatch):
    """Re-check R1: `_2a` receives exactly the candidate's pool-prevalence columns. BioSet-MA fits PoolPrevalence on
    the whole training pool (`usable_ids`), so a pool built on one target's labelled rows must fail this test."""
    import sys

    import numpy as np

    sys.path.insert(0, str(ROOT / "tests"))
    import test_bioassess_f as T

    from sentinel.models.bioassess import bioset_ma as MA
    from sentinel.models.bioassess import fdata as FD
    from sentinel.models.bioassess import fdev as FV
    from sentinel.models.bioassess import ftrack as F

    D = T._toy()
    S = D.samples
    te = F.test_ids(S, "G1", "dev")
    tr = S.index.difference(te)
    t = list(FD.PRIMARY["F-A"])[0]
    D.Y.loc[tr[: len(tr) // 2], t] = np.nan                             # half the pool unlabelled for t
    TB = FV.TaxonBlocks(D)
    seen = {}
    real_fit = FV.FFeaturizer.fit

    def spy(self, TB_, ids, *args, **kwargs):
        out = real_fit(self, TB_, ids, *args, **kwargs)
        if self.prevalence:
            seen["keys"] = {m: set(self.prev_[m].keys) for m in self.modalities}
        return out

    monkeypatch.setattr(FV.FFeaturizer, "fit", spy)
    info = {}
    FV.fit_predict("lgbm_full_tuned_2a__nocoords", t, D, TB, tr, te, seed=0, n_jobs=1, device="cpu", info=info)
    pool = MA.usable_ids(S, tr, FD.MODALITIES)
    for m, kc in (("invertebrate", "inv_key"), ("diatom", "diatom_key")):
        want = set(S.loc[pool, kc].dropna().astype(str))
        assert seen["keys"][m] == want, m                                # the candidate's whole pool, every row
    assert info["parity"]["prevalence_pool_rows"] == len(pool) > info["parity"]["n_fit_rows"]
    FV.parity_against_pool("lgbm_full_tuned_2a__nocoords", info["parity"], info["parity"]["n_fit_rows"],
                           0, n_pool_of_7=len(pool))


def test_r2_knn_ties_pick_the_lowest_training_indices():
    """Re-check R2: with 12 identical training rows and k = 10, the stable rule takes rows 0-9. A threaded or
    partition-based search would not be bound to these rows; this test then fails."""
    import numpy as np

    from sentinel.models.bioassess import fdev as FV

    X = np.ones((12, 4))
    y = np.arange(12, dtype=float)
    q = np.ones((3, 4)) + 1e-3                                       # equal non-zero distance to every row
    np.testing.assert_allclose(FV.knn_distance_predict(X, y, q, k=10), np.mean(y[:10]))
    src = (ROOT / "sentinel/models/bioassess/fdev.py").read_text()
    body = src[src.index("def fit_predict("):]
    assert "KNeighborsRegressor" not in body and "knn_distance_predict(Htr, y, Hte, k=10)" in body
