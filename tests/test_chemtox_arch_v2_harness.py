"""Tests for the arch-v2 selection harness and the configuration grids. Synthetic frames only:
no pool row, no sealed row, no cache read; the guard is never called."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sentinel.models.chemtox import arch_v2_arms as ARMS
from sentinel.models.chemtox import arch_v2_grid as GRID
from sentinel.models.chemtox import arch_v2_harness as H

SMILES = ["CCO", "CCCO", "c1ccccc1", "CC(=O)O", "CCN", "ClCCl", "CCCCCC", "c1ccncc1",
          "OCC(O)CO", "CC(C)O"]
EMB = 8


def _frame(n=240, seed=0, chronic=False):
    rng = np.random.default_rng(seed)
    smi = rng.choice(SMILES, n)
    f = pd.DataFrame({
        "result_id": [f"r{seed}_{i}" for i in range(n)],
        "test_cas": [str(SMILES.index(s)) for s in smi],
        "chem_smiles": smi,
        "duration_h": rng.choice([24.0, 48.0, 72.0, 96.0], n),
        "duration_band": "w24_96",
        "latin_name": rng.choice(["Danio rerio", "Daphnia magna", "Oncorhynchus mykiss"], n),
        "class": rng.choice(["Actinopterygii", "Branchiopoda"], n),
        "taxon_group": rng.choice(["fish", "crustaceans"], n),
        "endpoint_norm": rng.choice(["NOEC", "EC10"], n) if chronic else rng.choice(["LC50", "EC50"], n),
        "water_type": rng.choice(["FW", "SW", None], n),
        "media_type_norm": rng.choice(["natural", "reconstituted"], n),
        "exposure_type_norm": rng.choice(["static", "flow"], n),
        "test_location_norm": "lab",
        "organism_lifestage_norm": rng.choice(["adult", "juvenile"], n),
        "conc1_type_norm": "active",
        "media_ph_mean_value": rng.choice([7.0, 7.8, np.nan], n),
        "media_temperature_mean_value": rng.normal(20, 2, n),
        "media_hardness_mean_value": np.nan,
        "dissolved_oxygen_mean_value": rng.normal(8, 1, n),
        "media_salinity_mean_value": np.nan,
        "holdout_unit": [SMILES.index(s) // 2 for s in smi],
    })
    base = {s: rng.normal() for s in SMILES}
    y = np.array([base[s] for s in smi]) - 0.4 * np.log10(f["duration_h"]) + rng.normal(0, 0.3, n)
    f["log10_conc_mol_L"] = y
    for j in range(EMB):
        f[f"emb_{j}"] = np.array([hash((s, j)) % 97 / 97.0 for s in smi], dtype=np.float32)
    return f


EMB_COLS = [f"emb_{j}" for j in range(EMB)]


# ----------------------------------------------------------------------------- the block

def test_parity_block_learns_on_train_only_and_handles_missing_condition_columns():
    tr, te = _frame(seed=1), _frame(seed=2)
    b = H.ParityBlock().fit(tr)
    X = b.transform(te)
    assert list(X.columns) == b.names_ and X.shape == (len(te), b.n_features)
    assert X.columns[0] == "dur_scaled" and all(c.startswith("dur_hinge_") for c in X.columns[1:4])
    # a frame without the condition columns (the guarded auxiliary rows) transforms as missing
    aux = te.drop(columns=[*H.CONDITION_CATEGORICAL, *H.CONDITION_NUMERIC, "taxon_group"])
    Xa = b.transform(aux)
    assert Xa.shape[1] == X.shape[1]
    assert (Xa[[c for c in X.columns if c.endswith("_missing")]] == 1).all().all()
    cond = [c for c in X.columns if any(c.startswith(k + "__") for k in H.CONDITION_CATEGORICAL)]
    assert cond and (Xa[cond] == 0).all().all()
    # the chemistry block is deterministic from SMILES and standardised on training rows
    desc = [c for c in X.columns if c.startswith("desc__")]
    assert len(desc) == 23 and any(c.startswith("maccs_") for c in X.columns)
    assert np.allclose(b.transform(tr)[desc].mean().to_numpy(), 0.0, atol=1e-5)


def test_duration_features_are_monotone_non_decreasing_in_duration():
    tr = _frame()
    b = H.ParityBlock().fit(tr)
    grid = tr.iloc[:1].copy()
    rows = pd.concat([grid.assign(duration_h=d) for d in (24, 30, 48, 60, 72, 96)], ignore_index=True)
    X = b.transform(rows)
    for c in [c for c in X.columns if c.startswith("dur_")]:
        assert (np.diff(X[c].to_numpy()) >= 0).all(), c


# ------------------------------------------------------------------------- feature sets / F10

def test_feature_columns_follow_f10_and_the_information_control():
    b = H.ParityBlock().fit(_frame())
    base = H.feature_columns_for("rx_lightgbm", b, emb_columns=EMB_COLS)
    assert base == [*b.names_, *EMB_COLS]
    dur = H.feature_columns_for("rx_lightgbm_dur", b, emb_columns=EMB_COLS)
    assert dur == [*base, "duration_h"]                       # the parent + duration_h, nothing else
    noemb = H.feature_columns_for("lightgbm_noemb", b, emb_columns=EMB_COLS)
    assert noemb == list(b.names_)
    r3 = H.feature_columns_for("r3_multitask_stack_gbm", b, emb_columns=EMB_COLS,
                               aux_columns=["endpoint_kind", "endpoint__NOEC"])
    assert r3[-2:] == ["endpoint_kind", "endpoint__NOEC"]
    # parity: every R4 arm on a track gets the identical block + embedding
    fps = {n: ARMS.feature_fingerprint(H.feature_columns_for(n, b, emb_columns=EMB_COLS))["feature_sha256"]
           for n in ("rx_lightgbm", "rx_catboost", "xgboost_emb", "rf_emb", "r1_monotone_gbm")}
    assert len(set(fps.values())) == 1


def test_r1_constraints_cover_every_duration_derived_column():
    cols = ["dur_scaled", "dur_hinge_36", "x", "emb_0", "duration_h"]
    assert H.r1_constraints(cols) == [-1, -1, 0, 0, -1]


# ------------------------------------------------------------------------------- fitting

@pytest.mark.parametrize("name,track", [
    ("rx_lightgbm", "T1"), ("lightgbm_noemb", "T1"), ("xgboost_emb", "T1"), ("rf_emb", "T1"),
    ("rx_catboost", "T1"), ("r1_monotone_gbm", "T1"), ("r2_aft_gbm", "T1"),
    ("rx_lightgbm_dur", "T6"), ("xgboost_emb_dur", "T6"), ("rf_emb_dur", "T6"),
    ("r1_monotone_gbm", "T6"), ("trivial_global_mean", "T1"), ("haber_rule", "T6"),
    ("nearest_duration_carry_forward", "T6"), ("trivial_per_species_x_band_mean", "T6")])
def test_fit_then_predict_round_trip(name, track):
    tr, te = _frame(seed=3), _frame(seed=4)
    b = H.ParityBlock().fit(tr)
    small = {"n_estimators": 20} if name not in ("r2_aft_gbm",) else {"num_boost_round": 20}
    if name in ARMS._FIXED_BUILDERS:
        small = {}
    fitted = H.fit_entry(name, track, tr, b, emb_columns=EMB_COLS, threads=2, params=small)
    assert fitted.n_rows == len(tr) and fitted.aux_rows == 0
    pred = H.predict_entry(fitted, te, b)
    assert pred.shape == (len(te),) and np.isfinite(pred).all()
    rec = H.parity_record(fitted)
    assert rec["n_features"] == len(fitted.columns)
    if name.endswith("_dur"):
        assert "duration_h" in fitted.columns
    if name in ("rx_lightgbm", "xgboost_emb", "rf_emb", "rx_catboost"):
        assert "duration_h" not in fitted.columns            # F10: the parent has no raw duration


def test_fitted_r1_is_monotone_non_increasing_in_duration_on_both_tracks():
    tr = _frame(seed=5)
    # make the training relationship NON-monotone, so monotonicity can only come from the constraint
    tr["log10_conc_mol_L"] = tr["log10_conc_mol_L"] + np.where(tr["duration_h"] == 48.0, 2.0, 0.0)
    b = H.ParityBlock().fit(tr)
    for track in ("T1", "T6"):
        fitted = H.fit_entry("r1_monotone_gbm", track, tr, b, emb_columns=EMB_COLS, threads=2,
                             params={"n_estimators": 60})
        cons = fitted.model._sentinel_monotone
        assert all(v == -1 for c, v in cons.items() if c.startswith("dur_") or c == "duration_h")
        assert all(v == 0 for c, v in cons.items() if not (c.startswith("dur_") or c == "duration_h"))
        row = tr.iloc[:5].copy()
        preds = [H.predict_entry(fitted, row.assign(duration_h=d), b) for d in (24, 30, 48, 60, 72, 96)]
        P = np.vstack(preds)
        assert (np.diff(P, axis=0) <= 1e-9).all(), track


def test_r3_stacks_chronic_rows_with_an_endpoint_indicator():
    tr, aux = _frame(seed=6), _frame(seed=7, chronic=True).drop(
        columns=[*H.CONDITION_CATEGORICAL, *H.CONDITION_NUMERIC, "taxon_group", "holdout_unit"])
    b = H.ParityBlock().fit(tr)
    fitted = H.fit_entry("r3_multitask_stack_gbm", "T1", tr, b, emb_columns=EMB_COLS, aux=aux,
                         threads=2, params={"n_estimators": 20})
    assert fitted.aux_rows == len(aux) and fitted.n_rows == len(tr) + len(aux)
    assert "endpoint_kind" in fitted.columns
    assert {"endpoint__NOEC", "endpoint__EC10", "endpoint__LC50", "endpoint__EC50"} <= set(fitted.columns)
    pred = H.predict_entry(fitted, _frame(seed=8), b)
    assert np.isfinite(pred).all()
    assert H.parity_record(fitted)["aux_targets"] == ["H3"]


def test_r2_refuses_h2_rows_without_a_censoring_direction_and_accepts_them_with_one():
    tr, aux = _frame(seed=9), _frame(seed=10)
    b = H.ParityBlock().fit(tr)
    with pytest.raises(H.HarnessError, match="censor_kind"):
        H.fit_entry("r2_aft_gbm", "T1", tr, b, emb_columns=EMB_COLS, aux=aux, threads=2,
                    params={"num_boost_round": 10})
    aux["censor_kind"] = np.where(np.arange(len(aux)) % 2 == 0, "right", "left")
    fitted = H.fit_entry("r2_aft_gbm", "T1", tr, b, emb_columns=EMB_COLS, aux=aux, threads=2,
                         params={"num_boost_round": 10})
    assert fitted.aux_rows == len(aux) and fitted.aux_target == "H2"
    assert np.isfinite(H.predict_entry(fitted, _frame(seed=11), b)).all()


def test_aux_rows_are_refused_for_entries_that_take_none():
    tr = _frame(seed=12)
    b = H.ParityBlock().fit(tr)
    with pytest.raises(H.HarnessError, match="no auxiliary"):
        H.fit_entry("rx_lightgbm", "T1", tr, b, emb_columns=EMB_COLS, aux=tr, threads=2)


def test_attach_embedding_is_by_smiles_and_counts_unmatched():
    f = _frame(seed=13).drop(columns=EMB_COLS)
    table = pd.DataFrame({"chem_smiles": SMILES[:-1], **{f"emb_{j}": np.arange(9.0) for j in range(EMB)}})
    out, unmatched = H.attach_embedding(f, table)
    assert unmatched == int((f["chem_smiles"] == SMILES[-1]).sum())
    assert len(out) == len(f) and all(c in out.columns for c in EMB_COLS)


# --------------------------------------------------------------------------------- the grid

def test_grids_have_exactly_the_declared_cap_and_are_deterministic():
    cfg = ARMS.load_config()
    for track in ("T1", "T6"):
        for name, spec in ARMS.entries(cfg, track).items():
            if name not in GRID._FAMILY:
                continue
            g = GRID.grid(name, track)
            assert len(g) == int(spec["configs"]), (name, track)
            assert g[0] == {}                                       # index 0 is the default
            assert len({tuple(sorted((k, str(v)) for k, v in c.items())) for c in g}) == len(g)
            assert g == GRID.grid(name, track)
    assert GRID.grid("rx_lightgbm", "T1") != GRID.grid("rx_lightgbm_dur", "T6")[:32]
    with pytest.raises(GRID.GridError):
        GRID.grid("ted", "T1")


def test_cpu_entries_are_declared_cpu_entries_of_their_track():
    cfg = ARMS.load_config()
    for track, names in H.CPU_ENTRIES.items():
        es = ARMS.entries(cfg, track)
        for n in names:
            assert n in es, (track, n)
            assert not es[n].get("gpu", False), (track, n)


# ============================== the probe's fit failure, and the sibling audit it prompted
#
# The probe's `T6 nearest_duration_carry_forward` died with "The truth value of a DataFrame is
# ambiguous". The predicate was NOT in the baseline: the harness had put the embedding TABLE into
# `pool.attrs`, pandas propagated attrs into every derived frame, and `__finalize__` after the
# groupby's internal concat compared two attrs dicts with `==`. The fix is the invariant below.
# These tests use pool-shaped frames (thousands of rows, many groups), never a one-row fixture.

def _poolish(n=4000, seed=21):
    """A frame shaped like the real pool: string dtypes, many groups, 4 standard durations."""
    rng = np.random.default_rng(seed)
    cas = rng.choice([str(i) for i in range(300)], n)
    return pd.DataFrame({
        "test_cas": pd.array(cas, dtype="string"),
        "latin_name": pd.array(rng.choice([f"sp{i}" for i in range(80)], n), dtype="string"),
        "duration_h": rng.choice([24.0, 48.0, 72.0, 96.0], n),
        "duration_band": "w24_96",
        "chem_smiles": rng.choice(SMILES, n),
    })


def test_attrs_invariant_catches_a_pandas_object_and_the_loader_asserts_it():
    f = _poolish()
    f.attrs["split_sha256"] = "a" * 64            # scalars are fine
    H.assert_attrs_are_plain(f, where="t")
    f.attrs["embedding_table"] = pd.DataFrame({"chem_smiles": ["CCO"], "emb_0": [0.1]})
    with pytest.raises(H.HarnessError, match="attrs"):
        H.assert_attrs_are_plain(f, where="t")


def test_the_exact_shape_that_broke_the_probe_now_fits():
    """A pool-shaped frame carrying a DataFrame in attrs: the baseline's groupby used to raise
    inside pandas. With the table out of attrs the same fit succeeds."""
    f = _poolish()
    y = np.linspace(-3, 3, len(f))
    f.attrs["embedding_table"] = pd.DataFrame({"chem_smiles": ["CCO"], "emb_0": [0.1]})
    with pytest.raises(ValueError, match="truth value"):
        ARMS.build_arm("nearest_duration_carry_forward").fit(f, y)
    clean = f.copy()
    clean.attrs = {"split_sha256": "a" * 64, "embedding_cache_key": "k"}
    m = ARMS.build_arm("nearest_duration_carry_forward").fit(clean, y)
    assert np.isfinite(m.predict(_poolish(seed=22))).all()


@pytest.mark.parametrize("entry", ["trivial_global_mean", "trivial_per_species_mean",
                                   "trivial_per_chemical_mean", "trivial_per_species_x_band_mean",
                                   "haber_rule", "nearest_duration_carry_forward"])
def test_fixed_baselines_survive_the_inputs_that_could_break_them(entry):
    """The sibling audit: what input would make each 0-feature baseline fail, and does anything
    supply it? Every case below is reachable from the real pool or a real validation fold."""
    tr = _poolish(seed=23)
    y = np.linspace(-4, 2, len(tr))
    m = ARMS.build_arm(entry).fit(tr, y)

    # 1. unseen chemical AND unseen species at predict time — this IS the T1 regime
    unseen = _poolish(n=500, seed=24)
    unseen["test_cas"] = pd.array([f"new{i}" for i in range(len(unseen))], dtype="string")
    unseen["latin_name"] = pd.array(["novel sp"] * len(unseen), dtype="string")
    p = m.predict(unseen)
    assert p.shape == (len(unseen),) and np.isfinite(p).all()

    # 2. a duration outside the training window — the T6 regime (bands reach 26,298 h)
    far = _poolish(n=300, seed=25)
    far["duration_h"] = np.concatenate([np.full(150, 0.5), np.full(150, 26298.0)])
    far["duration_band"] = "gt2160"
    p = m.predict(far)
    assert p.shape == (len(far),) and np.isfinite(p).all()

    # 3. missing values in the keys and in the duration
    holes = _poolish(n=300, seed=26)
    holes.loc[holes.index[:100], "duration_h"] = np.nan
    holes.loc[holes.index[100:200], "latin_name"] = pd.NA
    holes.loc[holes.index[200:], "test_cas"] = pd.NA
    p = m.predict(holes)
    assert p.shape == (len(holes),) and np.isfinite(p).all()

    # 4. a non-unique index, as any boolean-masked fold slice has
    sliced = pd.concat([_poolish(n=200, seed=27), _poolish(n=200, seed=27)])
    assert not sliced.index.is_unique
    assert np.isfinite(m.predict(sliced)).all()


def test_haber_rule_refuses_a_training_set_with_no_positive_duration_rather_than_dividing_by_zero():
    tr = _poolish(n=200, seed=28)
    tr["duration_h"] = 0.0
    with pytest.raises(ARMS.ArmError, match="positive duration"):
        ARMS.build_arm("haber_rule").fit(tr, np.zeros(len(tr)))
    # and a zero duration at PREDICT time falls back to the intercept instead of producing inf
    ok = ARMS.build_arm("haber_rule").fit(_poolish(n=200, seed=29), np.linspace(-1, 1, 200))
    z = _poolish(n=10, seed=30); z["duration_h"] = 0.0
    assert np.isfinite(ok.predict(z)).all()


def test_group_mean_baselines_fall_back_to_the_training_mean_not_to_nan():
    tr = _poolish(seed=31)
    y = np.linspace(-2, 2, len(tr))
    for entry, by in (("trivial_per_species_mean", "latin_name"),
                      ("trivial_per_chemical_mean", "test_cas")):
        m = ARMS.build_arm(entry).fit(tr, y)
        unseen = _poolish(n=50, seed=32)
        unseen[by] = pd.array([f"unseen{i}" for i in range(50)], dtype="string")
        assert np.allclose(m.predict(unseen), float(np.mean(y)))


def test_every_configuration_of_every_cpu_entry_constructs_an_estimator():
    """The upper-end sweep found that rx_* configurations 1-31 did not construct: the grid used
    LightGBM/CatBoost parameter names the pinned RxGbmConfig refuses. Index 0 alone had ever been
    exercised. Every configuration of every entry is now built (not fitted) here."""
    b = H.ParityBlock().fit(_frame(seed=40))
    cfg = ARMS.load_config()
    for track in ("T1", "T6"):
        for name in H.CPU_ENTRIES[track]:
            if name not in GRID._FAMILY:
                continue
            cols = H.feature_columns_for(name, b, emb_columns=EMB_COLS,
                                         aux_columns=["endpoint_kind", "endpoint__NOEC"])
            for i, params in enumerate(GRID.grid(name, track)):
                model = H.build_entry(name, track, cols, seed=0, **params)
                assert model is not None, (track, name, i)
            assert i + 1 == int(ARMS.entries(cfg, track)[name]["configs"])
