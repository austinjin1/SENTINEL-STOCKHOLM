# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The French development design and its runner (`fdesign`, `scripts/eval/bioassess_f_fdev.py`; addendum_10).

Synthetic data only (the M5-F toy design of `test_bioassess_f`). Every test redirects the run log and the registry to a
temporary folder and stubs the code-pin guard and the G10 ledger, so nothing is written to the project's records."""
from __future__ import annotations

import importlib.util
import json
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))


class _Ledger:
    n = 0

    def __init__(self, *a, **k):
        pass

    def entry(self, label):
        _Ledger.n += 1


@pytest.fixture
def R(monkeypatch, tmp_path):
    """The runner module with OUT, the run log, the registry, the code-pin guard and the ledger redirected or stubbed."""
    from sentinel.core import runlog
    from sentinel.models.bioassess import fledger as LG

    spec = importlib.util.spec_from_file_location("fdev_runner_t", ROOT / "scripts/eval/bioassess_f_fdev.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fdev_runner_t"] = mod
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "OUT", tmp_path / "fdev")
    monkeypatch.setattr(mod, "guard", lambda a: "f" * 64)
    monkeypatch.setattr(mod, "paths_split", lambda: tmp_path / "split.json")
    rows = []
    monkeypatch.setattr(mod, "log_result", lambda **k: rows.append(k))
    mod._rows = rows
    monkeypatch.setattr(runlog, "TRAINING_LOG_MD", tmp_path / "TRAINING_LOG.md")
    monkeypatch.setattr(runlog, "TRAINING_LOG_JSONL", tmp_path / "training_runs.jsonl")
    from sentinel.core import paths                                    # review R18-1 (addendum_18a): a sandboxed
    monkeypatch.setattr(paths, "REGISTRY_PATH", tmp_path / "registry.jsonl")   # registry, never the real one
    monkeypatch.setattr(LG, "Process", _Ledger)
    from sentinel.models.bioassess import ftrack as F                  # design provenance (addendum_17) is tested in
    monkeypatch.setattr(F, "assert_design_codes", lambda info, *a, **k: {})   # test_bioassess_r3_a17; toys lack it
    return mod


def _ns(**k):
    base = dict(track="F-Z", models="", recipe="", units="", targets="", threads=1, max_minutes=30, chunk_epochs=2,
                time_only=0, cpu=True, log_registry=False, candidates=False, codepin_sha="f" * 64, form="inputs")
    base.update(k)
    return types.SimpleNamespace(**base)


def _split(path: Path, units=("G1", "G2+G3", "G4", "G5", "G6", "G7", "G8")):
    doc = {"pairing": "same SANDRE station (G3: same_station_pairing_kept)", "units": list(units),
           "n_region_units": len(units),
           "final_targets": {"F-A": ["ph", "log10_cond"], "F-T": ["ph", "do_sat"], "F-Z": ["ph", "log10_cond"]}}
    path.write_text(json.dumps(doc))
    return path


def _designs(R):
    """(inputs design, labelled design) of the toy: French labels missing in the first; units applied in the second."""
    import test_bioassess_f as T

    from sentinel.models.bioassess import fdata as FD

    D = T._toy()
    fr = (D.samples["source"] == "fr").to_numpy()
    Yin = D.Y.copy()
    Yin.loc[fr, :] = np.nan
    Din = FD.MADesign(D.samples.copy(), D.tokens, Yin, {})
    R.OUT.mkdir(parents=True, exist_ok=True)
    with open(R.design_path("inputs"), "wb") as fh:
        pickle.dump(Din, fh)
    return Din, D


def _label(R, D, split_path):
    from sentinel.models.bioassess import fdesign as FS

    Dl = FS.apply_units(D, FS.split_units(split_path)["unit"])
    with open(R.design_path("labelled"), "wb") as fh:
        pickle.dump(Dl, fh)
    return Dl


# ------------------------------------------------------------------------------------------------ fdesign
def test_target_names_and_split_units(tmp_path):
    from sentinel.models.bioassess import fdata as FD
    from sentinel.models.bioassess import fdesign as FS
    from sentinel.models.bioassess import ftrack as F

    assert FS.target_column("F-A", "log10_cond") == "log10_cond25_us_cm__pm30d"
    assert FS.target_column("F-T", "log10_bod5") == "log10_bod5_mg_l__p365"
    assert FS.target_column("F-T", "do_sat") == "do_sat_pct__p365"
    assert {FS.target_column("F-A", s) for s in FS.SHORT} <= set(FD.Y_COLUMNS)
    sp = FS.split_units(_split(tmp_path / "s.json"))
    assert sp["unit"]["G2"] == sp["unit"]["G3"] == "G2+G3" and sp["k_of"]["G2+G3"] == 1
    assert set(sp["unit"]) == set(F.FOLDS)
    assert sp["final_targets"]["F-T"] == ["ph__p365", "do_sat_pct__p365"]
    bad = json.loads((tmp_path / "s.json").read_text())
    bad["pairing"] = "fallback"
    (tmp_path / "b.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="pairing"):
        FS.split_units(tmp_path / "b.json")
    bad["pairing"], bad["units"] = "same SANDRE station", ["G1", "G2"]
    (tmp_path / "c.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="cover"):
        FS.split_units(tmp_path / "c.json")


def test_apply_units_changes_french_rows_only(tmp_path):
    import test_bioassess_f as T

    from sentinel.models.bioassess import fdesign as FS

    D = T._toy()
    Du = FS.apply_units(D, FS.split_units(_split(tmp_path / "s.json", units=("G1+G2", "G3", "G4", "G5", "G6", "G7",
                                                                            "G8")))["unit"])
    fr = (D.samples["source"] == "fr").to_numpy()
    assert set(Du.samples.loc[fr, "fold"]) == {"G1+G2"} and (Du.samples.loc[fr, "region"] == "G1+G2").all()
    pd.testing.assert_frame_equal(Du.samples.loc[~fr], D.samples.loc[~fr])


def test_build_dev_and_labels_need_g4(monkeypatch):
    from sentinel.models.bioassess import fdesign as FS
    from sentinel.models.bioassess import ftrack as F

    monkeypatch.setattr(F, "assert_g4", lambda *a, **k: (_ for _ in ()).throw(F.StampError("no G4 row")))
    with pytest.raises(F.StampError):
        FS.french_labels(pd.DataFrame({"station": ["S1"], "date": [pd.Timestamp("2020-01-01")]}))
    with pytest.raises(F.StampError):
        FS.build_dev(None)


# ------------------------------------------------------------------------------------------------ refs
def test_fz_refs_on_the_inputs_design_one_fit_predicts_every_french_dev_row(R):
    from sentinel.models.bioassess import ftrack as F

    Din, _ = _designs(R)
    a = _ns(track="F-Z", models="pool_mean,rf__nocoords,b2_rf_zs", targets="ph__pm30d")
    assert R.stage_refs(a) == 0
    want = set(R.scored_rows(Din.samples))
    assert want == set(F.test_ids(Din.samples, "G1", "dev")) | set(F.test_ids(Din.samples, "G2", "dev"))
    for m in ("pool_mean", "rf__nocoords", "b2_rf_zs"):
        P = pd.read_parquet(R.pred_file("F-Z", m, R.ALL))
        assert set(P.index) == want and np.isfinite(P["ph__pm30d"]).all()
        side = json.loads(R.pred_file("F-Z", m, R.ALL).with_suffix(".json").read_text())
        par = side["parts"][0]["info"]["ph__pm30d"]["parity"]
        assert par["n_pool_of_7"] > 0 and side["parts"][0]["design_form"] == "inputs"
    # a target added later is appended; the stored column is not refitted
    before = pd.read_parquet(R.pred_file("F-Z", "pool_mean", R.ALL))
    assert R.stage_refs(_ns(track="F-Z", models="pool_mean", targets="ph__pm30d,log10_cond25_us_cm__pm30d")) == 0
    after = pd.read_parquet(R.pred_file("F-Z", "pool_mean", R.ALL))
    assert list(after.columns) == ["ph__pm30d", "log10_cond25_us_cm__pm30d"]
    pd.testing.assert_series_equal(after["ph__pm30d"], before["ph__pm30d"])
    # F-A needs the labelled design (French labels and units)
    with pytest.raises(SystemExit, match="no usable design"):
        R.stage_refs(_ns(track="F-A", models="pool_mean", targets="ph__pm30d"))


def test_fa_refs_per_unit_on_the_labelled_design(R, tmp_path):
    from sentinel.models.bioassess import ftrack as F

    _, D = _designs(R)
    Dl = _label(R, D, _split(tmp_path / "split.json", units=("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8")))
    a = _ns(track="F-A", models="pool_mean,rf__cctx,f_rf_member,lgbm_full_tuned_2a__cctx", units="G1")
    assert R.stage_refs(a) == 0
    te = F.test_ids(Dl.samples, "G1", "dev")
    for m in ("pool_mean", "rf__cctx", "f_rf_member", "lgbm_full_tuned_2a__cctx"):
        P = pd.read_parquet(R.pred_file("F-A", m, "G1"))
        assert set(P.index) == set(te) and list(P.columns) == ["ph__pm30d", "log10_cond25_us_cm__pm30d"]
    side = json.loads(R.pred_file("F-A", "f_rf_member", "G1").with_suffix(".json").read_text())
    par = side["parts"][0]["info"]["ph__pm30d"]["parity"]
    assert par["n_fit_rows"] == par["n_rows_of_7"]          # B1 members: every labelled row of the candidate's pool


def test_refs_refuse_unimplemented_candidates_and_tabpfn(R):
    _designs(R)
    for m in ("region_offset", "memlm_authors", "ma_full", "ens_zs", "tabpfn__nocoords", "b2_tabpfn_zs"):
        with pytest.raises(SystemExit):
            R.stage_refs(_ns(track="F-Z", models=m, targets="ph__pm30d"))


# ------------------------------------------------------------------------------------------------ BioSet-MA
def _tiny(monkeypatch):
    """The recipes at a toy size (the `_small` sizes of test_bioassess_f), so a fit takes seconds on CPU."""
    from sentinel.models.bioassess import bioset_ma as MA

    real = MA.recipe
    small = {"d_model": 32, "trunk": 48, "max_epochs": 3, "patience": 3, "batch_size": 64, "prevalence_min_pool": 5}
    monkeypatch.setattr(MA, "recipe", lambda name, **over: real(name, **{**small, **over}))


def test_fz_fit_runs_before_g4_and_predicts_after(R, monkeypatch, tmp_path):
    from sentinel.models.bioassess import ftrack as F

    _tiny(monkeypatch)
    _, D = _designs(R)
    assert R.stage_ma(_ns(track="F-Z", recipe="ma_zs", chunk_epochs=2)) == 0
    ck = R.OUT / "ckpt" / "F-Z" / "ma_zs" / "seed0" / "all.pt"
    side = json.loads(Path(str(ck) + F.SIDECAR_SUFFIX).read_text())
    assert (side["track"], side["fold"], side["design"]) == ("F-Z", None, "dev")
    assert all(k.startswith(("uk:", "ukd:")) for k in side["train_ids"])      # no French row in an F-Z fit
    assert not (R.OUT / "pred" / "F-Z" / "ma_zs").exists()                    # predictions wait for the units (G4)
    Dl = _label(R, D, _split(tmp_path / "split.json", units=("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8")))
    assert R.stage_ma(_ns(track="F-Z", recipe="ma_zs", chunk_epochs=2)) == 0   # the stored fit is reused
    for u in ("G1", "G2"):
        for nm in ("ma_zs", "ma_zs_noregion"):
            P = pd.read_parquet(R.pred_file("F-Z", nm, u))
            assert set(P.index) == set(F.test_ids(Dl.samples, u, "dev"))
            assert "ph__pm30d" in P.columns and "scale__ph__pm30d" in P.columns
    assert not [r for r in R._rows if r.get("metric") not in ("resume_epoch",)]   # no number logged by a fit


def test_fa_fit_serves_fa_and_ft_and_st_is_fa_only(R, monkeypatch, tmp_path):
    from sentinel.models.bioassess import ftrack as F

    _tiny(monkeypatch)
    _, D = _designs(R)
    with pytest.raises(SystemExit):
        R.stage_ma(_ns(track="F-A", recipe="ma_full", units="G1"))           # no labelled design yet
    Dl = _label(R, D, _split(tmp_path / "split.json", units=("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8")))
    assert R.stage_ma(_ns(track="F-A", recipe="ma_full", units="G1", chunk_epochs=2)) == 0
    side = json.loads(Path(str(R.OUT / "ckpt" / "F-A" / "ma_full" / "seed0" / "G1.pt") + F.SIDECAR_SUFFIX).read_text())
    F.assert_fit_ids(side["train_ids"], Dl.samples, "F-A", "G1", "dev")
    assert not set(side["train_ids"]) & set(F.test_ids(Dl.samples, "G1", "dev"))
    for t in ("F-A", "F-T"):
        assert R.pred_file(t, "ma_full", "G1").exists()
    assert R.stage_ma(_ns(track="F-A", recipe="ma_full_st", units="G1", chunk_epochs=2)) == 0
    assert R.pred_file("F-A", "ma_full_st", "G1").exists()
    assert not (R.OUT / "pred" / "F-T" / "ma_full_st").exists()
    with pytest.raises(SystemExit):
        R.stage_ma(_ns(track="F-T", recipe="ma_full", units="G1"))           # F-T shares the F-A fit
    with pytest.raises(SystemExit):
        R.stage_ma(_ns(track="F-Z", recipe="ma_full"))                       # F-Z runs #7 / #10 only


def test_ma_primary_columns_follow_the_protocol():
    spec = importlib.util.spec_from_file_location("fdev_runner_p", ROOT / "scripts/eval/bioassess_f_fdev.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from sentinel.models.bioassess import fdata as FD

    assert mod.ma_primary("ma_zs", "F-Z") == list(FD.PRIMARY["F-Z"])
    assert mod.ma_primary("ma_full_st", "F-A") == list(FD.PRIMARY["F-A"])
    both = mod.ma_primary("ma_full", "F-A")
    assert set(both) == set(FD.PRIMARY["F-A"]) | set(FD.PRIMARY["F-T"]) and len(both) == len(set(both))


# ------------------------------------------------------------------------------------------------ table and gates
def test_table_gates_g4_g5_and_cost(R, monkeypatch, tmp_path):
    from sentinel.models.bioassess import ftrack as F

    _, D = _designs(R)
    _label(R, D, _split(tmp_path / "split.json", units=("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8")))
    monkeypatch.setattr(F, "assert_g4", lambda *a, **k: (_ for _ in ()).throw(F.StampError("no G4 row")))
    with pytest.raises(F.StampError):
        R.stage_table(_ns(track="F-Z", candidates=True))
    monkeypatch.setattr(F, "assert_g4", lambda *a, **k: {"ok": True})
    with pytest.raises(SystemExit, match="G5"):
        R.stage_table(_ns(track="F-Z", candidates=True))
    from sentinel.core import paths

    rows = R.scored_rows(R.load_design("F-Z")[0].samples)
    for m in R.REQUIRED_REFS["F-Z"] + tuple(R.single_variants("F-Z")):   # every reference and single change stored
        pd.DataFrame({"ph__pm30d": 0.0, "log10_cond25_us_cm__pm30d": 0.0}, index=rows).to_parquet(
            R.pred_file("F-Z", m, R.ALL))
    # addendum_20: G5 no longer asks for a variant plan (the item-6 variant protocol is dropped)
    (R.OUT / "variant_plan_F-Z.json").write_text(json.dumps({"runs": {}, "phases": ["combos", "tuned"]}))
    assert not [m for m in R.REQUIRED_REFS["F-Z"] if "tabpfn" in m]     # lead ruling e84863dd805e: no TabPFN
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    with pytest.raises(SystemExit, match="power_f_v1"):     # G4 is incomplete without its power file
        R.stage_table(_ns(track="F-Z", candidates=True))
    (tmp_path / "docs" / "preregistration").mkdir(parents=True)
    (tmp_path / "docs" / "preregistration" / "power_f_v1.json").write_text(json.dumps({"cells": [
        {"track": "F-Z", "target": "log10_cond", "metric": "r2", "confirmatory": True},
        {"track": "F-Z", "target": "ph", "metric": "r2", "confirmatory": False}]}))
    with pytest.raises(SystemExit, match="memlm_authors"):  # ruling 1: MEMLM / MEMLMc on confirmatory targets
        R.stage_table(_ns(track="F-Z", candidates=True))
    for m in R.MEMLM_REFS:
        pd.DataFrame({"log10_cond25_us_cm__pm30d": 0.0}, index=rows).to_parquet(R.pred_file("F-Z", m, R.ALL))
    from sentinel.models.bioassess import fdev as FV

    monkeypatch.setattr(FV, "cost_probes_logged", lambda *a, **k: False)
    with pytest.raises(SystemExit, match="3.3"):
        R.stage_table(_ns(track="F-Z", candidates=True))


def test_table_scores_references_on_the_same_rows(R, monkeypatch, tmp_path):
    _, D = _designs(R)
    Dl = _label(R, D, _split(tmp_path / "split.json", units=("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8")))
    te = R.scored_rows(Dl.samples)
    full = pd.DataFrame({"ph__pm30d": 0.1, "log10_cond25_us_cm__pm30d": 0.2}, index=te)
    full.to_parquet(R.pred_file("F-Z", "pool_mean", R.ALL))
    holes = full.copy()
    holes.iloc[:3, 0] = np.nan
    holes.to_parquet(R.pred_file("F-Z", "rf__nocoords", R.ALL))
    pd.DataFrame({"ph__pm30d": 9.0, "log10_cond25_us_cm__pm30d": 9.0}, index=te).to_parquet(
        R.pred_file("F-Z", "ma_zs", R.ALL))                # a candidate: never tabled without --candidates
    assert R.stage_table(_ns(track="F-Z")) == 0
    T = pd.read_csv(R.OUT / "fdev_table_F-Z.csv")
    assert set(T["model"]) == {"pool_mean", "rf__nocoords"}
    n = T.groupby("target")["n"].nunique()
    assert (n == 1).all()                                  # every model on the same rows
    assert int(T.loc[(T["model"] == "rf__nocoords") & (T["target"] == "ph__pm30d"), "n_missing_filled"].iloc[0]) \
        == min(3, int(np.isfinite(Dl.Y.loc[te[:3], "ph__pm30d"]).sum()))
