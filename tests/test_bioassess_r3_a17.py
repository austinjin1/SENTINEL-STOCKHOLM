# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Addendum_17 (M5-F round 3): the fixes of review items A1-A7 of `bioassess_addenda10_15_review_20261208.md`, with
the lead's rulings A1-A1d (eligible method codes and the test-key rule) and B6's companion record, plus the early B4
lock and the D-items folded in. Each test fails on the addendum_16 code. Synthetic data and the stored SANDRE records
only; no label of the real design is read and nothing real is fitted."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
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

from test_bioassess_f_france import _rec, tables  # noqa: E402,F401  (the synthetic taxon tables fixture)

INELIGIBLE = {("13", "726"), ("13", "1497"), ("13", "1021"), ("10", "1019"), ("10", "1498"), ("10", "1536"),
              ("10", "734")}


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------------------------------------------------ A1
def test_a17_codes_entry_lists_every_pair_with_its_source_and_decision():
    from sentinel.models.bioassess import ffrance as FR
    from sentinel.models.bioassess import ftrack as F

    entry = json.loads((ROOT / F.CODES_FILE).read_text())[FR.METHOD_ENTRY]
    pairs = {(p["support"], p["code_methode"]): p for p in entry["pairs"]}
    assert len(pairs) == 24 and {k for k, p in pairs.items() if p["decision"] == "ineligible"} == INELIGIBLE
    assert set(entry["rulings"]) == {"A1", "A1a", "A1b", "A1c", "A1d"}
    assert "distinct (support, station, date, code_methode)" in entry["counts"]
    for (sup, code), p in pairs.items():
        tok = p["protocol_token"]
        assert tok == ("unknown" if code == "0" else f"fr:{code}") if p["decision"] == "eligible" else tok is None
        assert p["deciding_part"] and p["sandre_title"] and p["source"]["fetched_utc"].endswith("Z")
        f = Path("/home/bcheng/STOCKHOLM/sentinel_runs/bioassess/f_track/reference_docs") / p["source"]["file"]
        if f.exists():
            assert hashlib.sha256(f.read_bytes()).hexdigest() == p["source"]["sha256"]
    rules = FR.method_rules()
    assert {k for k, v in rules.items() if v is None} == INELIGIBLE and rules[("13", "0")] == "unknown"
    exp = Path("/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/recheck/"
               "expected_eligibility_a1b.json")
    if exp.exists():                                       # the reviewer's expected list (21 pairs; 206 by A1c)
        for k, (dec, _) in json.loads(exp.read_text()).items():
            sup, code = k.split("|")
            want = "ineligible" if dec.startswith("ineligible") else "eligible"
            assert pairs[(sup, code)]["decision"] == want, k


def test_a17_operations_drop_ineligible_codes_and_write_the_unknown_token(tables):
    from sentinel.models.bioassess import ffrance as FR

    def op(st, meth):
        return [_rec(st, "2016-05-02", "13", nm, n, meth) for nm, n in
                (("Baetis rhodani", 10), ("Limnius", 3), ("Gammarus", 40))]

    R = pd.DataFrame(op("S1", "726") + op("S2", "1029") + op("S3", "0") + op("S4", None) + op("S5", "1497"))
    _, ops = FR.operations(R, "invertebrate")
    assert set(ops.index) == {"fr:S2:2016-05-02:13", "fr:S3:2016-05-02:13", "fr:S4:2016-05-02:13"}
    assert ops.loc["fr:S2:2016-05-02:13", "protocol"] == "fr:1029"
    assert ops.loc["fr:S3:2016-05-02:13", "protocol"] == ops.loc["fr:S4:2016-05-02:13", "protocol"] == "unknown"
    D = pd.DataFrame([_rec("S6", "2016-05-20", "10", nm, n, "1536") for nm, n in
                      (("Eunotia incisa var. incisa", 30), ("Navicula cf. cryptocephala", 20), ("Nitzschia", 9))])
    assert FR.operations(D, "diatom")[1].empty                   # a lake diatom protocol leaves every design
    with pytest.raises(ValueError, match="not in the G4 list"):
        FR.operations(pd.DataFrame(op("S7", "9999")), "invertebrate")


def test_a17_test_keys_are_section3_operations(tables, monkeypatch, tmp_path):
    """The locked-input check: a key with only non-count records, fewer than 3 taxa or an ineligible code is not an
    operation; G3's test keys (and so the split) keep only operations (A1d)."""
    from sentinel.models.bioassess import ffrance as FR
    from sentinel.models.bioassess import ftrack as F

    def op(st, meth, n=3, typ="1"):
        rows = [_rec(st, "2024-05-02", "13", nm, c, meth) for nm, c in
                (("Baetis rhodani", 10), ("Limnius", 3), ("Gammarus", 40))[:n]]
        for r in rows:
            r["code_type_resultat"] = typ
        return rows

    R = pd.DataFrame(op("T1", "1029") + op("T2", "726") + op("T3", "1029", typ="2") + op("T4", "1029", n=2)
                     + op("T5", "0"))
    keys = FR.locked_test_operation_keys(R)
    assert keys == {"fr:T1:2024-05-02:13", "fr:T5:2024-05-02:13"}
    G3 = _load("bioassess_f_g3_a17", "scripts/eval/bioassess_f_g3.py")
    lock = {f"fr:T{i}:2024-05-02:13": "test" for i in range(1, 6)}
    monkeypatch.setattr(F, "read_lock", lambda *a, **k: lock)
    monkeypatch.setattr(G3.FF, "locked_test_operation_keys", lambda *a, **k: keys)
    st = pd.DataFrame({"code_station_hydrobio": [f"T{i}" for i in range(1, 6)], "latitude": 48.0,
                       "longitude": [2.0 + i for i in range(5)], "code_departement": "77", "code_commune": "77001"})
    (tmp_path / "stations_hydrobio").mkdir()
    st.to_parquet(tmp_path / "stations_hydrobio" / "p.parquet")
    monkeypatch.setattr(F, "unlocked_dir", lambda: tmp_path)
    ops = G3.test_operations()
    assert set(ops["key"]) == keys
    src = (EV / "bioassess_f_g3.py").read_text()
    assert 'ap.add_argument("--codepin-sha", required=True' in src and "F.assert_codepin(a.codepin_sha)" in src


def test_a17_fits_refuse_a_design_from_another_codes_file(monkeypatch):
    from sentinel.models.bioassess import ftrack as F

    monkeypatch.setattr(F, "assert_g4", lambda *a, **k: {"id": "g4"})
    with pytest.raises(F.StampError, match="rebuild the design"):
        F.assert_design_codes({"codes_sha256": "0" * 64})
    with pytest.raises(F.StampError):
        F.assert_design_codes({})                                   # a design without provenance (built before)
    assert F.assert_design_codes({"codes_sha256": F.codes_sha256()}) == {"id": "g4"}
    src = (EV / "bioassess_f_fdev.py").read_text()
    body = src[src.index("def load_design("):src.index("def stage_design(")]
    assert "F.assert_design_codes(D.info)" in body
    d = src[src.index("def stage_design("):src.index("def units_of(")]
    assert 'design_path("labelled").unlink()' in d                  # a rebuild of the inputs removes the stale one
    fd = (ROOT / "sentinel/models/bioassess/fdesign.py").read_text()
    assert "F.assert_design_codes(D_inputs.info)" in fd and "codes_sha256=" in fd


def test_a17_power_records_the_family_size():
    src = (EV / "bioassess_f_g4.py").read_text()
    body = src[src.index("def cmd_power("):src.index("def cmd_codes(")]
    assert 'doc["family_size_m"] = 2 * doc["n_confirmatory_cells"]' in body and '"family_rule"' in body


# ------------------------------------------------------------------------------------------------------------ A2
def test_a17_diatom_trained_variant_keeps_diatom_only_rows():
    import test_bioassess_f as T

    from sentinel.models.bioassess import fdev as FV

    D = T._toy()
    S = D.samples
    t = "ph__pm30d"
    pool = S.index[S["source"].isin(["uk", "ukd"]).to_numpy()]          # UK rows and UK diatom-only rows
    te = S.index[((S["source"] == "fr") & S["has_inv"]).to_numpy()][:10]
    lab = pool[np.isfinite(D.Y.loc[pool, t].to_numpy(float))]
    dia_rows = lab[S.loc[lab, "diatom_key"].notna().to_numpy()]
    dia_only = dia_rows[~S.loc[dia_rows, "has_inv"].to_numpy(bool)]
    assert len(dia_only) > 0                                          # the toy has labelled diatom-only rows
    TB = FV.TaxonBlocks(D)
    for name, want in (("wapls2_dia", len(dia_rows)),
                       ("knn_mat_2a", int((S.loc[dia_rows, "has_inv"]).sum()))):
        info = {}
        FV.fit_predict(name, t, D, TB, pool, te, seed=0, n_jobs=1, device="cpu", info=info)
        assert info["parity"]["n_fit_rows"] == want, name


# ------------------------------------------------------------------------------------------------------------ A3
def test_a17_aux_block_is_fitted_on_the_variants_own_pool(monkeypatch, tmp_path):
    R = _load("bioassess_f_fdev_a17", "scripts/eval/bioassess_f_fdev.py")
    import test_bioassess_f as T

    from sentinel.models.bioassess import fdev as FV

    monkeypatch.setattr(R, "OUT", tmp_path)
    D = T._toy()
    S = D.samples
    tr = S.index[(S["source"] != "fr").to_numpy() | (pd.to_datetime(S["date"]) < "2018-01-01").to_numpy()]
    te = S.index.difference(tr)[:5]
    seen = []

    def fake(base, D_, TB_, pool_ids, test_ids, **k):
        seen.append((base, pd.Index(pool_ids)))
        idx = pd.Index(pool_ids).append(pd.Index(test_ids))
        return pd.DataFrame({"aux_x": np.zeros(len(idx))}, index=idx)

    monkeypatch.setattr(FV, "aux_oof_features", fake)
    a = types.SimpleNamespace(track="F-A", threads=1)
    R.aux_features(a, D, None, "rf__cctx+aux", tr, te, "G1")
    R.aux_features(a, D, None, "rf__cctx+aux@fr", tr, te, "G1")
    R.aux_features(a, D, None, "rf__cctx+aux", tr, te, "G1")            # cached: same rows, no new fit
    assert [b for b, _ in seen] == ["rf__cctx", "rf__cctx"]
    assert (S.loc[seen[1][1], "source"] == "fr").all() and len(seen[1][1]) < len(seen[0][1])


# ------------------------------------------------------------------------------------------------------------ A4
def test_a17_nrsa_non_detects_take_the_detection_limit_then_the_floor():
    from sentinel.models.bioassess import fdesign as FS

    class N:
        samples = pd.DataFrame({"site_id": ["a", "b"], "lat": [40.0, 41.0], "lon": [-100.0, -101.0],
                                "elevation_m": [300.0, 200.0], "ag_eco9": ["X", "Y"], "location_id": [1, 2]},
                               index=["nrsa0809-1", "nrsa1314-2"])
        tokens = pd.DataFrame({"visit_id": ["nrsa0809-1", "nrsa1314-2"], "name": ["BAETIS", "BAETIS"],
                               "phylum": "A", "class": "I", "order": "E", "family": "BAETIDAE", "genus": "BAETIS",
                               "identification_rank": "genus", "count": [10.0, 20.0]})
    chem = pd.DataFrame({"ph_lab_su": [7.1, 7.0], "cond_us_cm": [250.0, 300.0], "chloride_mg_l": [10.0, 3.0],
                         "no3_n_mg_l": [np.nan, 0.5], "nh4_n_mg_l": [0.02, np.nan]}, index=list(N.samples.index))
    long = pd.DataFrame({"visit_id": ["nrsa0809-1", "nrsa1314-2", "nrsa1314-2"],
                         "analyte": ["no3_n", "nh4_n", "nh4_n"], "censored": [True, True, True],
                         "detection_limit_canonical": [0.004, 0.003, 0.002]})
    dates = pd.Series(["2009-07-01", "2013-08-01"], index=list(N.samples.index))
    D = FS.nrsa_rows(N, chem, dates, genus_families={"BAETIDAE"}, chemistry_long=long)
    Y = D.Y
    assert Y.loc["nrsa:nrsa0809-1", "log10_no3n_mg_l__pm30d"] == pytest.approx(-2.0)        # DL 0.004 -> floor 0.01
    assert Y.loc["nrsa:nrsa1314-2", "log10_nh4n_mg_l__pm30d"] == pytest.approx(np.log10(0.002))  # smallest DL
    assert D.info["nrsa_censored_filled"]["log10_no3n_mg_l__pm30d"] == 1


# ------------------------------------------------------------------------------------------------------------ A5
def test_a17_the_best_pair_is_a_distinct_model():
    R = _load("bioassess_f_fdev_a17", "scripts/eval/bioassess_f_fdev.py")
    b, t = "rf__community", "ph__pm30d"
    rows = [(b, 0.10), (b + "+dionly", 0.20), (b + "+dia", 0.19), (b + "+prev", 0.15), (b + "+aux", 0.11),
            (b + "@fr", 0.10)]
    T = pd.DataFrame({"model": [m for m, _ in rows], "target": t, "selection_component": [v for _, v in rows]})
    plan = R.variant_plan(T, "F-A", [t], "combos")
    assert list(plan["runs"]) == [b + "+prev+dionly"] or list(plan["runs"]) == [R.combine(b, ["+dionly", "+prev"])]
    assert R.combine(b, ["+dionly", "+dia"]) not in plan["runs"]


# ------------------------------------------------------------------------------------------------------------ A6
def test_a17_memlm_units_are_atomic_and_a_leftover_output_is_redone(monkeypatch, tmp_path):
    from sentinel.core import paths

    monkeypatch.setattr(paths, "REGISTRY_PATH", tmp_path / "registry.jsonl")   # a test sandbox (R18-1, addendum_18a)
    M = _load("bioassess_f_memlm_fdev_a17", "scripts/eval/bioassess_f_memlm_fdev.py")
    runner = tmp_path / "runner.py"
    runner.write_text("import sys, numpy as np\nout = sys.argv[sys.argv.index('--out') + 1]\n"
                      "np.savez(out, p3=np.zeros((3, 4)), y_te=np.zeros(4))\n")
    monkeypatch.setitem(M.RUNNERS, "memlm", runner)
    d = tmp_path / "cell"
    d.mkdir()
    np.savez(d / "in.npz", x=np.arange(3))
    np.savez(d / "authors__k0.npz", p3=np.ones((3, 4)), y_te=np.ones(4))      # a killed unit's output, no cost
    rec = M.run_unit(d, "memlm", "k0", "f" * 64)
    assert (d / "authors__k0.cost.json").exists() and not (d / "authors__k0.partial.npz").exists()
    assert float(np.load(d / "authors__k0.npz")["p3"].sum()) == 0.0 and rec["unit"] == "k0"
    assert M.longest_unit_seconds(d, "memlm") == pytest.approx(rec["wall_seconds"])
    assert M.longest_unit_seconds(tmp_path, "memlm") == M.DEFAULT_UNIT_S
    src = (EV / "bioassess_f_memlm_fdev.py").read_text()
    assert "deadline = T_START + 60.0 * a.max_minutes" in src
    assert "time.monotonic() + longest_unit_seconds(d, a.method) > deadline" in src
    lanes = (EV / "bioassess_r3_memlm_lanes_17.sh").read_text()
    assert '[ "$rc" -ne 3 ] && [ "$rc" -ne 124 ]' in lanes and "--max-minutes 90" in lanes


def test_a17_memlm_store_is_locked_and_atomic(tmp_path):
    """B4, done early: two lanes adding different targets to one unit file both survive."""
    M = _load("bioassess_f_memlm_fdev_a17", "scripts/eval/bioassess_f_memlm_fdev.py")
    R = types.SimpleNamespace(pred_file=lambda track, nm, g: tmp_path / f"{nm}_{g}.parquet")
    te = ["a", "b", "c"]
    M.store(R, "F-A", "G1", "t1", ["memlm_authors"], np.array([1.0, 2.0, 3.0]), te)
    M.store(R, "F-A", "G1", "t2", ["memlm_authors"], np.array([4.0, 5.0, 6.0]), te)
    P = pd.read_parquet(tmp_path / "memlm_authors_G1.parquet")
    assert list(P.columns) == ["t1", "t2"] and not list(tmp_path.glob("*.tmp.parquet"))
    assert (tmp_path / "memlm_authors_G1.lock").exists()


# ------------------------------------------------------------------------------------------------------------ A7
def test_a17_registrar_pins_the_reused_artefacts():
    reg = _load("bioassess_r3_register_codepin_17", "scripts/eval/bioassess_r3_register_codepin_17.py")
    R = reg.R
    assert "sentinel/core/gpu.py" in R.EXTRA_CODE
    for m in ("ma_zs", "ma_zs_inv"):
        assert f"$RUNS/bioassess/f_track/fdev_r3/ckpt/F-Z/{m}/seed0/all.pt" in R.DATA
    assert sum(k.endswith(".json") and "/reference_docs/sandre_met_" in k for k in R.DATA) == 23
    assert "docs/preregistration/bioassess_f_codes.json" in R.GOVERNANCE or "docs/preregistration/bioassess_f_codes.json" in R.DATA


def test_a17_launchers_parse_and_stop_before_the_b_stage():
    for f in ("bioassess_r3_rebuild_17.sh", "bioassess_r3_postg4_17.sh", "bioassess_r3_memlm_lanes_17.sh"):
        assert subprocess.run(["bash", "-n", str(EV / f)]).returncode == 0, f
    p = (EV / "bioassess_r3_postg4_17.sh").read_text()
    assert "variant-plan" not in p.replace("variant-plan|", "") and "region-offset --track" not in p
    assert p.count("report to the lead\" >> \"$FL\"; exit 1; }") >= 3          # B5: a failed worker stops it
    r = (EV / "bioassess_r3_rebuild_17.sh").read_text()
    assert r.index("design --form inputs") < r.index("bioassess_f_g3.py") < r.index("g4.py split") < r.index("power")
