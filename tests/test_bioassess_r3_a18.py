# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Addendum_18 (M5-F round 3, stage B of the review fix order: before any candidate number): review items B1-B6,
B8-B12, the reviewer's S1 and S2, and MEMLM's diatom variants (lead ruling B7, row 3e6181336374, and its clarification
B7a, row 0ac9b177fc94). Each B test fails on the addendum_17b code. The B12, S1 and S2 tests pin rules the code
already had; each fails on the mutation the review or the re-check named (addendum_18 lists the probes). Synthetic
data only; nothing real is fitted or scored."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "scripts/eval"
sys.path.insert(0, str(ROOT / "tests"))

from test_bioassess_f_fdev_runner import R, _designs, _label, _ns, _split  # noqa: E402,F401
from test_bioassess_f_memlm_fdev import M  # noqa: E402,F401

T1, T2 = "ph__pm30d", "log10_cond25_us_cm__pm30d"
UNITS8 = ("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8")
SUPERSEDED_A20 = ("superseded by the published-comparators-only rulings of 2026-12-09 (rows cd0b3e328877, "
                  "da4d6bb7c3a4; addendum_20): the model or stage this test covers is dropped")



def _labelled(R, tmp_path):
    _, D = _designs(R)
    return _label(R, D, _split(tmp_path / "split.json", units=UNITS8))


def _store(R, track, model, te, cols, value=0.1):
    pd.DataFrame({c: value for c in cols}, index=te).to_parquet(R.pred_file(track, model, R.ALL))


def _noisy(Y, te, sd, seed, cols=(T1, T2)):
    y = Y.loc[te, list(cols)]
    return y + np.random.default_rng(seed).normal(0.0, sd, y.shape)


def _module(name, file):
    spec = importlib.util.spec_from_file_location(name, EV / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _table(R, scores: dict, targets) -> pd.DataFrame:
    """A development table: model -> score (every target) or {target: score}."""
    rows = []
    for m, v in scores.items():
        for t in targets:
            s = v[t] if isinstance(v, dict) else v
            rows.append({"model": m, "target": t, "candidate": m.startswith(R.CANDIDATE_PREFIXES),
                         "selection_component": s, "r2": s})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ B1, B2, B4
def test_a18_b1_b2_per_target_loading_tables_memlm_and_drops_the_d4_records(R, tmp_path):
    Dl = _labelled(R, tmp_path)
    te = R.scored_rows(Dl.samples)
    _store(R, "F-Z", "pool_mean", te, [T1, T2])
    _store(R, "F-Z", "memlm_authors", te, [T1])                       # confirmatory target only (B1)
    _store(R, "F-Z", "memlm_authors__proportion", te, [T1])           # a D-4 record, never a comparator
    _store(R, "F-Z", "rf__nocoords+dia+prev", te, [T2])               # a planned combination, its target only (B2)
    assert R.stage_table(_ns(track="F-Z")) == 0
    T = pd.read_csv(R.OUT / "fdev_table_F-Z.csv")
    assert set(T.loc[T["model"] == "memlm_authors", "target"]) == {T1}
    assert "memlm_authors__proportion" not in set(T["model"])
    assert set(T.loc[T["model"] == "rf__nocoords+dia+prev", "target"]) == {T2}
    chosen = json.loads((R.OUT / "chosen_variants_F-Z.json").read_text())
    assert chosen["memlm"] == {T1: "memlm_authors"}   # item-6 choices: dropped (addendum_20)


def test_a18_b1_b11_candidates_table_has_memlm_rows_only_after_the_kill_rule(R, monkeypatch, tmp_path):
    from sentinel.models.bioassess import fdev as FV
    from sentinel.models.bioassess import ftrack as F

    Dl = _labelled(R, tmp_path)
    S = Dl.samples
    te = R.scored_rows(S)
    monkeypatch.setattr(F, "assert_g4", lambda *a, **k: None)
    monkeypatch.setattr(FV, "cost_probes_logged", lambda: True)
    monkeypatch.setattr(FV, "UKDEV_DIR", tmp_path / "ukdev")
    monkeypatch.setattr(R, "REQUIRED_REFS", {**R.REQUIRED_REFS, "F-Z": ("pool_mean",)})
    monkeypatch.setattr(R, "single_variants", lambda track: [])
    monkeypatch.setattr(R, "confirmatory_targets", lambda track: [T1])
    _store(R, "F-Z", "pool_mean", te, [T1, T2])
    for m in R.MEMLM_REFS:                                             # every track's confirmatory cell (B7 order)
        _store(R, "F-Z", m, te, [T1])
        for k in ("F-A", "F-T"):
            for g in R.units_of(S):
                pd.DataFrame({T1: 0.2}, index=R.F.test_ids(S, g, "dev")).to_parquet(R.pred_file(k, m, g))
    (R.OUT / "variant_plan_F-Z.json").write_text(json.dumps({"runs": {}, "phases": ["combos", "tuned"]}))
    _store(R, "F-Z", "ma_zs", te, [T1, T2], 0.3)
    with pytest.raises(SystemExit, match="kill rule"):                # B11: C-FZ is fixed first
        R.stage_table(_ns(track="F-Z", candidates=True))
    (tmp_path / "ukdev").mkdir()
    (tmp_path / "ukdev" / "fz_kill_rule.json").write_text("{}")
    assert R.stage_table(_ns(track="F-Z", candidates=True)) == 0
    T = pd.read_csv(R.OUT / "fdev_table_F-Z_candidates.csv")
    assert set(T.loc[T["model"] == "memlm_authors", "target"]) == {T1}          # B1
    assert {"memlm_authors_dia", "memlm_authors_2a", "ma_zs"} <= set(T["model"])


def test_a18_b4_stored_checks_every_units_file(R, tmp_path):
    Dl = _labelled(R, tmp_path)
    S = Dl.samples
    units = R.units_of(S)
    for i, g in enumerate(units):
        cols = [T1, T2] if i else [T1]                                 # one unit's file lacks T2
        pd.DataFrame({c: 0.0 for c in cols}, index=R.F.test_ids(S, g, "dev")).to_parquet(
            R.pred_file("F-A", "pool_mean", g))
    assert R.stored("F-A", "pool_mean", units, [T1, T2]) is None
    assert R.stored("F-A", "pool_mean", units, [T1]) is not None
    assert list(R.stored_targets("F-A", "pool_mean", units, [T1, T2]).columns) == [T1]


# ------------------------------------------------------------------------------------------------ B3, B6
@pytest.mark.skip(reason=SUPERSEDED_A20)
def test_a18_b3_spec_names_the_chosen_variants(R, tmp_path):
    Dl = _labelled(R, tmp_path)
    S, Y = Dl.samples, Dl.Y
    te = R.scored_rows(S)
    for i, m in enumerate(R.TOP3["F-Z"]["bens_top3__nocoords"]):
        _noisy(Y, te, 1.0, i).to_parquet(R.pred_file("F-Z", m, R.ALL))             # weak bases
    _noisy(Y, te, 0.05, 99).to_parquet(R.pred_file("F-Z", "rf__nocoords+prev", R.ALL))  # a strong variant
    assert R.stage_table(_ns(track="F-Z")) == 0
    spec = json.loads((R.OUT / "strongest_ensemble_F-Z.json").read_text())
    assert "rf__nocoords+prev" in spec[T1]["members"] and "rf__nocoords" not in spec[T1]["members"]


def test_a18_b3_region_offset_staleness_and_oof_descriptors(R, tmp_path):
    from sentinel.models.bioassess import fdev as FV
    from sentinel.models.bioassess import fregion as RG

    Dl = _labelled(R, tmp_path)
    (R.OUT / "strongest_ensemble_F-A.json").write_text(json.dumps({T1: {"name": "bens_top3", "members": ["a"]}}))
    for n in R.REGION_OFFSET:
        f = R.pred_file("F-A", n, "G1")
        pd.DataFrame({T1: [0.0]}).to_parquet(f)
        f.with_suffix(".json").write_text(json.dumps({"spec_sha256": "old"}))
    assert R.region_offset_stale("F-A", ["G1"]) == [f"{n}/G1" for n in R.REGION_OFFSET]
    S = Dl.samples
    TB = FV.TaxonBlocks(Dl)
    tr = R.F.training_ids(S, "F-A", "G1", "dev")
    regions = RG.training_pseudo_regions(S, tr, seed=0)
    folds = RG.oof_folds(regions)
    trf, ctx = tr[(folds.reindex(tr) != 0).to_numpy()], tr[(folds.reindex(tr) == 0).to_numpy()]
    assert (S.loc[ctx, "fold"] == "UK").any()                         # the review's note: UK rows are held out
    d = R.region_descriptors(Dl, TB, trf, ctx, "oof0", te_regions=regions.reindex(ctx))
    assert d.shape == (len(trf) + len(ctx), RG.N_DESC) and np.isfinite(d.to_numpy()).all()


@pytest.mark.skip(reason=SUPERSEDED_A20)
def test_a18_b3_region_offset_refits_a_rd_member_out_of_fold(R, monkeypatch, tmp_path):
    """The chosen variant of a member is refitted out of fold, a "+rd" one with pseudo-region context (UK rows held
    out included), and each sidecar records the spec it was built from. The context cap is lowered so that the toy's
    groups exceed it, as real groups do: a region unit's index would then be looked up for "UK" (the review's note)."""
    from sentinel.models.bioassess import fregion as RG

    monkeypatch.setattr(RG, "CAP", 3)
    _, D = _designs(R)
    Dl = _label(R, D, _split(tmp_path / "split.json", units=UNITS8))
    assert R.stage_refs(_ns(track="F-A", models="rf__community,rf__community+rd,rf__cctx,gbm__cctx,pool_mean",
                            units="G1")) == 0
    spec = {t: {"name": "bens_top3", "members": ["rf__community+rd", "rf__cctx", "gbm__cctx"]}
            for t in R.track_targets("F-A", "labelled")}
    (R.OUT / "strongest_ensemble_F-A.json").write_text(json.dumps(spec, indent=1))
    assert R.stage_region_offset(_ns(track="F-A", units="G1")) == 0
    side = json.loads(R.pred_file("F-A", "region_offset", "G1").with_suffix(".json").read_text())
    assert side["spec_sha256"] == R.spec_sha256("F-A") and R.region_offset_stale("F-A", ["G1"]) == []
    t0 = next(iter(spec))
    assert side["info"][t0]["members"][0] == "rf__community+rd" and side["info"][t0]["n_oof_rows"] > 0
    P = pd.read_parquet(R.pred_file("F-A", "region_offset", "G1"))
    assert np.isfinite(P.to_numpy()).all()


def test_a18_b6_top3_ranks_on_the_selection_score(R):
    idx = pd.RangeIndex(4)
    preds = {f: pd.DataFrame({T1: float(i)}, index=idx) for i, f in enumerate(
        ("rf__community", "gbm__community", "mo_rf__community", "lgbm_full_tuned__community"))}
    sc = {"rf__community": {T1: {"r2": 0.9, "selection_component": 0.10}},        # first on pooled R², last here
          "gbm__community": {T1: {"r2": 0.5, "selection_component": 0.40}},
          "mo_rf__community": {T1: {"r2": 0.4, "selection_component": 0.30}},
          "lgbm_full_tuned__community": {T1: {"r2": 0.3, "selection_component": 0.20}}}
    _, mem = R.baseline_ensembles("F-A", preds, sc, [T1])
    assert mem["bens_top3"][T1] == ["gbm__community", "mo_rf__community", "lgbm_full_tuned__community"]


# ------------------------------------------------------------------------------------------------ B5
@pytest.mark.skip(reason=SUPERSEDED_A20)
def test_a18_b5_g5_recomputes_the_variant_plan(R, tmp_path):
    Dl = _labelled(R, tmp_path)
    S, Y = Dl.samples, Dl.Y
    te, units, tg = R.scored_rows(S), R.units_of(S), [T1, T2]
    region = S.loc[te, "fold"].astype(str).to_numpy()
    fill = {g: {t: 0.0 for t in tg} for g in units}
    _noisy(Y, te, 1.0, 1).to_parquet(R.pred_file("F-Z", "rf__nocoords", R.ALL))
    _noisy(Y, te, 0.05, 2).to_parquet(R.pred_file("F-Z", "rf__nocoords+prev", R.ALL))
    _noisy(Y, te, 0.06, 3).to_parquet(R.pred_file("F-Z", "rf__nocoords+dia", R.ALL))
    (R.OUT / "variant_plan_F-Z.json").write_text(json.dumps({"runs": {}, "phases": ["combos", "tuned"]}))
    with pytest.raises(SystemExit, match="not the plan of the current references table"):
        R.check_plan("F-Z", units, tg, te, S, Y, region, fill)
    preds, _ = R.load_references("F-Z", units, tg, te, S, lambda m: False)
    T = pd.DataFrame(R.score_models(preds, Y, te, region, fill, tg)[0])
    plan = R.variant_plan(T, "F-Z", tg, "tuned", R.variant_plan(T, "F-Z", tg, "combos"))
    assert plan["runs"]                                               # a combination is planned
    (R.OUT / "variant_plan_F-Z.json").write_text(json.dumps(plan))
    R.check_plan("F-Z", units, tg, te, S, Y, region, fill)            # the same plan: G5 passes
    body = (EV / "bioassess_f_fdev.py").read_text()
    body = body[body.index("def stage_table("):body.index("def variant_plan(")]
    assert body.index("check_plan(") < body.index("load_references(a.track")   # before any candidate is read


# ------------------------------------------------------------------------------------------------ B7, B7a
def test_a18_b7_names_rows_and_families():
    Mm = _module("memlm_a18_names", "bioassess_f_memlm_fdev.py")
    Rr = _module("fdev_a18_names", "bioassess_f_fdev.py")
    assert Mm.required_name("memlm", "dia") == "memlm_authors_dia" and Mm.required_name("memlm") == "memlm_authors"
    assert Rr.MEMLM_REFS == ("memlm_authors", "memlm_authors_dia", "memlm_authors_2a")
    assert Rr.FAMILIES["memlm"] == Rr.MEMLM_REFS
    assert Rr.DIATOM_TRAINED == ("wapls2_dia", "knn_mat_dia", "memlm_authors_dia")
    assert Rr.FORM_NAME_RE.match("memlm_authors__hellinger") and not Rr.FORM_NAME_RE.match("memlm_authors_dia")
    import test_bioassess_f as T

    S = T._toy().samples
    inv, dia, both = (Mm.variant_rows(S, S.index, v) for v in ("inv", "dia", "2a"))
    assert set(both) == set(inv) & set(dia) and (~S.loc[dia, "has_inv"]).any()     # (i) keeps diatom-only rows


def test_a18_b7_variant_needs_the_chosen_form_and_the_fallback_then_fills_from_it(M, monkeypatch, tmp_path):
    R = M._R
    _, D = _designs(R)
    Dl = _label(R, D, _split(tmp_path / "split.json", units=UNITS8))
    S = Dl.samples
    a = types.SimpleNamespace(track="F-A", method="memlm", form="hellinger", variant="dia", targets=T1, units="G1",
                              max_minutes=30, codepin_sha="f" * 64, threads=4)
    with pytest.raises(SystemExit, match="D-4 form chosen"):                       # B7a: after D-4, its form
        M.cmd_run(a)
    M.OUT.mkdir(parents=True, exist_ok=True)
    (M.OUT / "chosen_form_memlm.json").write_text(json.dumps({"form": "hellinger"}))
    with pytest.raises(SystemExit, match="not stored yet"):                        # the fallback comes first
        M.cmd_run(a)
    _, te_all = R.pool_and_test(S, "F-A", "G1")
    ids = [str(i) for i in te_all]
    pd.DataFrame({T1: 1.0}, index=pd.Index(ids)).to_parquet(R.pred_file("F-A", "memlm_authors", "G1"))

    def unit(d, method, u, sha):
        rec = {"cpu_seconds": 1.0, "six_thread_job_hours": 0.0, "wall_seconds": 0.1}
        (d / f"authors__{u}.cost.json").write_text(json.dumps(rec))
        return rec

    monkeypatch.setattr(M, "run_unit", unit)
    monkeypatch.setattr(M, "combine", lambda d, method: np.full(json.loads((d / "meta.json").read_text())["n_test"],
                                                                5.0))
    assert M.cmd_run(a) == 0
    P = pd.read_parquet(R.pred_file("F-A", "memlm_authors_dia", "G1"))[T1].reindex(ids).to_numpy()
    has_dia = S.loc[te_all, "diatom_key"].notna().to_numpy()
    assert has_dia.any() and (~has_dia).any()
    assert (P[has_dia] == 5.0).all() and (P[~has_dia] == 1.0).all()             # §2.3: the invertebrate fallback
    assert not R.pred_file("F-A", "memlm_authors_dia__hellinger", "G1").exists()
    meta = json.loads((M.cell_dir("F-A", "G1", T1, "memlm", "hellinger", "dia") / "meta.json").read_text())
    assert list(meta["n_taxa"]) == ["diatom"] and meta["n_test"] == int(has_dia.sum())


def test_a18_b7_invertebrate_variant_inputs_are_unchanged(M, tmp_path):
    """The invertebrate variant's inputs are those of addendum_17b (every scored row predicted)."""
    from sentinel.models.bioassess import fdev as FV

    R = M._R
    _, D = _designs(R)
    Dl = _label(R, D, _split(tmp_path / "split.json", units=UNITS8))
    S, TB = Dl.samples, FV.TaxonBlocks(Dl)
    d = M.prepare(R, Dl, TB, "F-A", "G1", T1, "memlm", "proportion")
    tr, te = R.pool_and_test(S, "F-A", "G1")
    inv = tr[S.loc[tr, "has_inv"].to_numpy(bool)]
    lab = inv[np.isfinite(Dl.Y.loc[inv, T1].to_numpy(float))]
    taxa = list(FV.FFeaturizer(descriptors=False, taxon_form="raw").fit(TB, lab).taxa_["invertebrate"])
    with np.load(d / "in.npz") as z:
        assert np.array_equal(z["Xtr"], np.hstack([M.taxon_block(TB, lab, taxa, "proportion"),
                                                   TB.descriptors("invertebrate", lab, 0.0)]))
        assert np.array_equal(z["Xte"], np.hstack([M.taxon_block(TB, te, taxa, "proportion"),
                                                   TB.descriptors("invertebrate", te, 0.0)]))
    assert json.loads((d / "meta.json").read_text())["test_ids"] == [str(i) for i in te]


def test_a18_b7_order_rule_needs_every_tracks_memlm_variants(R, monkeypatch, tmp_path):
    Dl = _labelled(R, tmp_path)
    S = Dl.samples
    monkeypatch.setattr(R, "confirmatory_targets", lambda track: [T1])
    for m in R.MEMLM_REFS:
        _store(R, "F-Z", m, R.scored_rows(S), [T1])
    assert R.memlm_missing_all(R.units_of(S)) == [f"{k}:{m}" for k in R.F.TRACKS if k != "F-Z"
                                                  for m in R.MEMLM_REFS]


def test_a18_b7_f_ma_stratum_names_the_diatom_trained_variants(R, tmp_path):
    Dl = _labelled(R, tmp_path)
    S = Dl.samples
    for g in R.units_of(S):
        te = R.F.test_ids(S, g, "dev")
        for m in ("pool_mean", "wapls2_dia"):
            pd.DataFrame({T1: 0.1, T2: 0.2}, index=te).to_parquet(R.pred_file("F-A", m, g))
    assert R.stage_table(_ns(track="F-A")) == 0
    F = pd.read_csv(R.OUT / "fdev_table_F-MA.csv")
    sc = R.scored_rows(S)
    fma = sc[S.loc[sc, "diatom_key"].notna().to_numpy()]
    assert set(F["model"]) == {"pool_mean", "wapls2_dia"} and (F["n"] <= len(fma)).all()
    assert F.loc[F["model"] == "wapls2_dia", "named_diatom_trained"].all()
    assert not F.loc[F["model"] == "pool_mean", "named_diatom_trained"].any()


# ------------------------------------------------------------------------------------------------ B8
def test_a18_b8_bioinfer_fills_reach_the_table_and_a_no_taxon_unit_is_refused(R, tmp_path):
    Dl = _labelled(R, tmp_path)
    S = Dl.samples
    units = R.units_of(S)

    def sidecars(no_taxon_units):
        for g in units:
            te_g = R.F.test_ids(S, g, "dev")
            f = R.pred_file("F-A", "bioinfer", g)
            pd.DataFrame({T1: 0.5, T2: 0.5}, index=te_g).to_parquet(f)
            info = {T1: {"bioinfer": {"n_mean_filled": 3, "n_taxa_modelled": 12}},
                    T2: {"bioinfer": {"n_mean_filled": len(te_g),
                                      "n_taxa_modelled": 0 if g in no_taxon_units else 5}}}
            f.with_suffix(".json").write_text(json.dumps({"parts": [{"info": info}]}))
            pd.DataFrame({T1: 0.1, T2: 0.1}, index=te_g).to_parquet(R.pred_file("F-A", "pool_mean", g))

    sidecars([units[0]])
    assert R.stage_table(_ns(track="F-A")) == 0
    T = pd.read_csv(R.OUT / "fdev_table_F-A.csv")
    b = T[T["model"] == "bioinfer"].set_index("target")
    assert int(b.loc[T1, "bioinfer_n_mean_filled"]) == 3 * len(units)
    assert b.loc[T2, "bioinfer_units_no_taxon"] == units[0]
    n0 = int(np.isfinite(Dl.Y.loc[R.F.test_ids(S, units[0], "dev"), T2].to_numpy(float)).sum())
    assert int(b.loc[T2, "n_missing_filled"]) == n0                   # the refused unit's rows count as missing
    texts = json.loads((R.OUT / "not_compared_F-A.json").read_text())["claim_texts"]
    assert any(s.startswith(f"bio.infer, {T2}:") and units[0] in s for s in texts)
    sidecars(units)                                                   # no taxon on any unit: not a comparator
    preds, _ = R.load_references("F-A", units, [T1, T2], R.scored_rows(S), S, lambda m: False)
    assert list(preds["bioinfer"].columns) == [T1]


# ------------------------------------------------------------------------------------------------ B9
def test_a18_b9_the_d4_choice_is_registered(M, monkeypatch, tmp_path):
    from sentinel.core import registry
    from sentinel.models.bioassess import ftrack as F

    R = M._R
    _, D = _designs(R)
    Dl = _label(R, D, _split(tmp_path / "split.json", units=UNITS8))
    S, Y = Dl.samples, Dl.Y
    monkeypatch.setattr(F, "assert_g4", lambda *a, **k: None)
    rows = []
    monkeypatch.setattr(registry, "log_result", lambda **k: rows.append(k))
    for g in R.units_of(S):
        te = R.F.test_ids(S, g, "dev")
        _noisy(Y, te, 1.0, 1, (T1,)).to_parquet(R.pred_file("F-A", "memlm_authors__proportion", g))
        _noisy(Y, te, 0.05, 2, (T1,)).to_parquet(R.pred_file("F-A", "memlm_authors__hellinger", g))
    a = types.SimpleNamespace(track="F-A", method="memlm", targets=T1, codepin_sha="f" * 64, threads=4)
    assert M.cmd_choose_form(a) == 0
    assert sorted(r["model"] for r in rows) == ["memlm_authors__hellinger", "memlm_authors__proportion"]
    assert all(r["metric"] == "mean_selection_score" and "six_thread_job_hours" in r["extra"] for r in rows)
    assert [r["model"] for r in rows if r["extra"]["chosen"]] == ["memlm_authors__hellinger"]
    assert json.loads((M.OUT / "chosen_form_memlm.json").read_text())["form"] == "hellinger"


# ------------------------------------------------------------------------------------------------ B10
@pytest.mark.skip(reason=SUPERSEDED_A20)
def test_a18_b10_g6_and_the_kill_rule_use_explicit_single_lists(R):
    models = ["pool_mean", "wapls2_dia", "memlm_authors_2a", "rf__community+dia", "mo_rf__cctx", "bioinfer",
              "lgbm_full_tuned_2a__cctx", "idx_delivered_rf", "f_rf_member", "f_lgbm_member", "b2_rf_zs",
              "bens_top3", "region_offset", "region_offset_cv", "fxr_swap", "fxr_noset", "ma_full", "ens_f",
              "memlm_authors__hellinger"]
    assert R.g6_comparators(models) == sorted(["pool_mean", "wapls2_dia", "memlm_authors_2a", "rf__community+dia",
                                               "mo_rf__cctx", "bioinfer", "lgbm_full_tuned_2a__cctx",
                                               "idx_delivered_rf"])
    tg = ["t1", "t2", "t3", "t4", "t5", "t6"]
    T = _table(R, {"ma_full": 0.50, "pool_mean": 0.51, "f_rf_member": 0.60}, tg)   # the B1 member is no single
    assert not R.decisions({"F-A": T, "F-T": T}, {"F-A": tg, "F-T": tg})["g6"]["fires"]
    U = _module("ukdev_a18_t", "bioassess_f_ukdev.py")
    K = pd.DataFrame({"model": ["ma_zs", "b2_lgbm_zs", "rf__nocoords"], "target": T1,
                      "candidate": [True, False, False], "selection_component": [0.30, 0.90, 0.31]})
    assert U.fz_kill_rule(K, [T1])["best_single"][T1] == pytest.approx(0.31)


# ------------------------------------------------------------------------------------------------ B12
def test_a18_b12_g6_threshold_and_margin(R):
    """M8 (⌈4n/6⌉ at n = 5) and M9 (the 0.02 margin)."""
    tg = ["t1", "t2", "t3", "t4", "t5"]
    gap3 = {t: (0.47 if i < 3 else 0.50) for i, t in enumerate(tg)}               # 3 of 5 below: ⌈20/6⌉ = 4
    T = _table(R, {"ma_full": gap3, "wapls2": 0.50}, tg)
    assert not R.decisions({"F-A": T, "F-T": T}, {"F-A": tg, "F-T": tg})["g6"]["fires"]
    gap4 = {t: (0.47 if i < 4 else 0.50) for i, t in enumerate(tg)}
    T = _table(R, {"ma_full": gap4, "wapls2": 0.50}, tg)
    g6 = R.decisions({"F-A": T, "F-T": T}, {"F-A": tg, "F-T": tg})["g6"]
    assert g6["threshold"] == 4 and g6["fires"]
    T = _table(R, {"ma_full": 0.475, "wapls2": 0.50}, tg)                    # 0.025 below on every target
    assert R.decisions({"F-A": T, "F-T": T}, {"F-A": tg, "F-T": tg})["g6"]["fires"]


def test_a18_b12_k_dia_tie_band(R):
    """M15: K-DIA holds within 0.002 of #2, not beyond."""
    tg = ["t1"]
    T = _table(R, {"ma_full": 0.5000, "ma_inv": 0.4985}, tg)
    assert R.decisions({"F-A": T, "F-T": T}, {"F-A": tg, "F-T": tg})["switches"]["F-A"]["K-DIA"]
    T = _table(R, {"ma_full": 0.5000, "ma_inv": 0.4975}, tg)
    assert not R.decisions({"F-A": T, "F-T": T}, {"F-A": tg, "F-T": tg})["switches"]["F-A"]["K-DIA"]


def test_a18_b12_combination_gain(R):
    """M17: a combination is planned only when the best single change beats the base by more than 0.01."""
    T = _table(R, {"rf__nocoords": 0.50, "rf__nocoords+prev": 0.505, "rf__nocoords+dia": 0.504}, [T1])
    assert R.variant_plan(T, "F-Z", [T1], "combos")["runs"] == {}
    T = _table(R, {"rf__nocoords": 0.50, "rf__nocoords+prev": 0.515, "rf__nocoords+dia": 0.512}, [T1])
    assert R.variant_plan(T, "F-Z", [T1], "combos")["runs"] == {"rf__nocoords+dia+prev": [T1]}


def test_a18_b12_d4_tie_keeps_the_swap_form():
    """M22."""
    Mm = _module("memlm_a18_d4", "bioassess_f_memlm_fdev.py")
    assert Mm.d4_choice({"proportion": 0.30, "hellinger": 0.30}) == "proportion"
    assert Mm.d4_choice({"proportion": 0.30, "hellinger": 0.3001}) == "hellinger"


@pytest.mark.skip(reason=SUPERSEDED_A20)
def test_a18_b12_g5_plan_checks(R, monkeypatch, tmp_path):
    """M6 (both phases) and M7 (every planned run stored on its targets)."""
    Dl = _labelled(R, tmp_path)
    S = Dl.samples
    te, units = R.scored_rows(S), R.units_of(S)
    monkeypatch.setattr(R, "REQUIRED_REFS", {**R.REQUIRED_REFS, "F-Z": ("pool_mean",)})
    monkeypatch.setattr(R, "single_variants", lambda track: [])
    monkeypatch.setattr(R, "confirmatory_targets", lambda track: [])
    _store(R, "F-Z", "pool_mean", te, [T1, T2])
    plan_f = R.OUT / "variant_plan_F-Z.json"
    plan_f.write_text(json.dumps({"runs": {}, "phases": ["combos"]}))
    assert R.missing_references("F-Z", units, [T1, T2]) == ["variant plan of F-Z: phases ['combos'] of "
                                                              "['combos', 'tuned']"]
    plan_f.write_text(json.dumps({"runs": {"rf__nocoords+dia+prev": [T1]}, "phases": ["combos", "tuned"]}))
    assert R.missing_references("F-Z", units, [T1, T2]) == ["rf__nocoords+dia+prev"]
    _store(R, "F-Z", "rf__nocoords+dia+prev", te, [T1])
    assert R.missing_references("F-Z", units, [T1, T2]) == []


# ------------------------------------------------------------------------------------------------ S1, S2
def test_a18_s1_aux_block_is_never_reused_for_other_rows(R, monkeypatch):
    import test_bioassess_f as T

    from sentinel.models.bioassess import fdev as FV

    D = T._toy()
    S = D.samples
    tr = S.index[(S["source"] != "fr").to_numpy()]
    te = S.index[(S["source"] == "fr").to_numpy()][:5]
    calls = []

    def fake(base, D_, TB_, pool_ids, test_ids, **k):
        calls.append(len(pool_ids))
        idx = pd.Index(pool_ids).append(pd.Index(test_ids))
        return pd.DataFrame({"aux_x": np.zeros(len(idx))}, index=idx)

    monkeypatch.setattr(FV, "aux_oof_features", fake)
    a = types.SimpleNamespace(track="F-A", threads=1)
    R.aux_features(a, D, None, "rf__cctx+aux", tr, te, "G1")
    R.aux_features(a, D, None, "rf__cctx+aux", tr[:-3], te, "G1")        # a cached superset is not reused
    R.aux_features(a, D, None, "rf__cctx+aux", tr[:-3], te, "G1")        # the same rows are
    assert calls == [len(tr), len(tr) - 3]


def test_a18_s2_two_processes_write_one_unit_file(tmp_path):
    code = f"""
import importlib.util, sys, types
import numpy as np
spec = importlib.util.spec_from_file_location("m", r"{EV / 'bioassess_f_memlm_fdev.py'}")
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
R = types.SimpleNamespace(pred_file=lambda track, nm, g: __import__("pathlib").Path(r"{tmp_path}") / "f.parquet")
t = sys.argv[1]
for k in range(25):
    M.store(R, "F-A", "G1", t, ["memlm_authors"], np.full(50, float(k)), [f"r{{i}}" for i in range(50)])
"""
    ps = [subprocess.Popen([sys.executable, "-B", "-c", code, t], cwd=ROOT, stderr=subprocess.PIPE, text=True)
          for t in ("t1", "t2", "t3")]
    errs = [p.communicate(timeout=600)[1] for p in ps]                # addendum_20: show a writer's error, if any
    assert all(p.returncode == 0 for p in ps), [e[-2000:] for e in errs]
    P = pd.read_parquet(tmp_path / "f.parquet")
    assert set(P.columns) == {"t1", "t2", "t3"} and (P == 24.0).all().all()      # no write lost


# ------------------------------------------------------------------------------------------------ launchers
def test_a18_launchers_parse_and_resume_without_the_plan_stages():
    p, m = EV / "bioassess_r3_postg4_18.sh", EV / "bioassess_r3_memlm_lanes_18.sh"
    for f in (p, m):
        assert subprocess.run(["bash", "-n", str(f)]).returncode == 0
    s = p.read_text()
    cmds = "\n".join(line for line in s.splitlines() if not line.lstrip().startswith("#"))
    for stage in ("variant-plan", "region-offset", "table", "decide"):    # after the reviewer's re-check of this entry
        assert f'"$S" {stage}' not in cmds
    assert "--candidates" not in cmds
    assert 'pgrep -f -- "bioassess_f_fdev\\.py refs "' in cmds and 'pgrep -f -- "bioassess_f_fdev\\.py $w"' in cmds
    assert "fz_done ma_zs &&" in cmds and "fz_done ma_zs_inv &&" in cmds
    t = m.read_text()
    assert 'MARK="$RUNS/bioassess/round3/fdev_r3/memlm_items_18"' in t and '--variant "$4"' in t
    for item in ('run_item "$1" F-A dia "$form" "$t"', 'run_item "$1" F-A 2a "$form" "$t"',
                 'run_item "$1" F-T dia "$form" "$t"', 'run_item "$1" F-T 2a "$form" "$t"',
                 'for v in inv dia 2a; do run_item "$1" F-Z "$v" "$form" "$FZL"'):
        assert item in t
    assert t.index("choose-form --method memlm --track F-A") < t.index('run_item "$1" F-A dia')
