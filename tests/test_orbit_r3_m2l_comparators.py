# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Synthetic tests of the M2L comparator bundle (O41 Q2): scripts/adhoc/orbit/orbit_r3_m2l_comparators.py and
sentinel/models/orbit_v3/cmp_bundle_l.py. No real row is read except K2's selection metadata (no label, no spectrum).

Covered: the bundle save / load round trip with SHA256SUMS verification (GBM model strings, MDN state dicts); the
refusal of Test-L ids and of test-role rows; the GBM parity's exact-match semantics; the MDN tolerance semantics;
the K2 re-check on synthetic units; the registerable rows; the K2 selection check; the output-directory rules and the
code-pin refusal of --write.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sentinel.models.orbit_v3 import cmp_bundle_l as BL  # noqa: E402

SCRIPT = REPO / "scripts" / "adhoc" / "orbit" / "orbit_r3_m2l_comparators.py"


@pytest.fixture(scope="module")
def S():
    spec = importlib.util.spec_from_file_location("_m2l_cmp_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def SEL(S):
    return S.load_selection_module()


def _tree_state(d: Path) -> list:
    """(relative path, size, mtime_ns) of every file under ``d`` ([] if absent)."""
    if not d.exists():
        return []
    return sorted((str(f.relative_to(d)), f.stat().st_size, f.stat().st_mtime_ns) for f in d.rglob("*") if f.is_file())


@pytest.fixture(autouse=True)
def _isolate(S, monkeypatch, tmp_path):
    """Incident I-1 (2026-12-14): no test may reach a real output path or the real registry, even with a guard of the
    script mutated off. ``paths.RUNS_ROOT`` and the script's output directory point into tmp; ``log_result`` raises;
    the real bundle directory and the registry must be unchanged after every test. Reads of K2's fixed inputs (the
    selection files, the K2 script) still go to their real, sha-checked paths."""
    from sentinel.core import paths
    import sentinel.core.registry as R

    real_out = Path(S.OUT_REAL)
    before = _tree_state(real_out)
    runs = tmp_path / "isolated_runs"
    runs.mkdir()
    monkeypatch.setattr(paths, "RUNS_ROOT", runs)
    monkeypatch.setattr(S, "OUT_REAL", runs / "orbit" / "v3" / "comparators_L")

    def no_registry_write(**kw):
        raise AssertionError("a test tried to write a registry row")
    monkeypatch.setattr(R, "log_result", no_registry_write)
    yield
    assert _tree_state(real_out) == before, "a test changed the real comparator bundle directory"


def _gbm_bag(seed=0, n=400):
    from sentinel.models.orbit_v2 import comparators as CMP

    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    X[rng.random(X.shape) < 0.05] = np.nan
    y = X[:, 0] * 0.7 - np.nan_to_num(X[:, 1]) * 0.3 + rng.normal(scale=0.1, size=n)
    fit, inner = np.arange(n) < 300, np.arange(n) >= 300
    params = {"num_leaves": 7, "min_child_samples": 10, "objective": "l1", "learning_rate": 0.2,
              "bagging_fraction": 0.8, "bagging_freq": 1}
    f = CMP.fit_gbm_bag(X[fit], y[fit], X[inner], y[inner], params, seeds=(0, 1, 2), n_threads=1, max_rounds=60,
                        patience=5)
    import inspect

    bag = inspect.getclosurevars(f).nonlocals["bag"]
    # lgb.train (keep_training_booster=False) returns the booster already cut at best_iteration
    assert all(b.num_trees() == b.best_iteration > 0 for b in bag)
    return X, f, bag


def _mdn(n=200, t=1, seed=0):
    from sentinel.models.orbit_v2 import comparators as CMP

    rng = np.random.default_rng(seed)
    X = np.abs(rng.normal(size=(n, 4))) * 0.01 + 1e-3
    Y = np.stack([np.log10(1 + 100 * X[:, 0]) + 0.01 * k for k in range(t)], 1)
    m = CMP.JointMDN(t, n_ens=3, n_iter=15, batch=32, x_log=True, device="cpu").fit(X, Y, np.ones_like(Y, np.int64))
    return X, m


# ------------------------------------------------------------------------------------------------ round trip
def test_gbm_roundtrip_exact_and_sums(tmp_path):
    X, f, bag = _gbm_bag()
    rec = BL.save_gbm(tmp_path, "chla__gbm_pooled", bag, [0, 1, 2], [f"c{i}" for i in range(5)])
    BL.write_sha256sums(tmp_path)
    BL.verify_sha256sums(tmp_path)
    bs, its, cols = BL.load_gbm(tmp_path, rec)
    assert cols == [f"c{i}" for i in range(5)] and its == f.n_rounds
    assert BL.sha256_preds(BL.gbm_bag_predict(bs, its, X)) == BL.sha256_preds(f(X))
    # rows predicted alone give the same values as with the whole table
    assert np.array_equal(BL.gbm_bag_predict(bs, its, X[[7]]), f(X)[[7]])


def test_gbm_load_refuses_tree_count_mismatch(tmp_path):
    X, f, bag = _gbm_bag()
    rec = BL.save_gbm(tmp_path, "k", bag, [0, 1, 2], [f"c{i}" for i in range(5)])
    bad = dict(rec, best_iteration=[i + 1 for i in rec["best_iteration"]])
    with pytest.raises(BL.BundleError, match="trees"):
        BL.load_gbm(tmp_path, bad)
    with pytest.raises(BL.BundleError, match="no early-stopping"):
        b0 = bag[0]
        b0.best_iteration, keep = 0, b0.best_iteration
        try:
            BL.save_gbm(tmp_path, "k2", [b0], [0], ["c"])
        finally:
            b0.best_iteration = keep


def test_mdn_roundtrip_exact(tmp_path):
    X, m = _mdn(t=2)
    rec = BL.save_mdn(tmp_path, "fit", m, fill_median=[0.0] * 4, col_mask=np.ones(4, bool))
    rec.update({"n_iter": 15, "x_log": True, "readout": "published"})
    BL.write_sha256sums(tmp_path)
    BL.verify_sha256sums(tmp_path)
    mc, arr = BL.load_mdn(tmp_path, rec)
    for ro in ("published", "candidate"):
        assert np.array_equal(mc.predict(X, readout=ro), m.predict(X, readout=ro))
        assert np.array_equal(mc.predict(X[[3, 9]], readout=ro), m.predict(X, readout=ro)[[3, 9]])
    assert arr["col_mask"].dtype == bool and arr["fill_median"].tolist() == [0.0] * 4


def test_mdn_point_row_independent(monkeypatch):
    X, m = _mdn(n=300, t=2)
    monkeypatch.setattr(BL, "MDN_CHUNK", 64)                     # several chunks and a padded last one
    for ro in ("published", "candidate"):
        full = BL.mdn_point(m, X, ro)
        assert full.shape == (300, 2) and np.isfinite(full).all()
        perm = np.random.default_rng(1).permutation(300)
        assert np.array_equal(BL.mdn_point(m, X[perm], ro), full[perm])
        for i in (0, 63, 64, 299):
            assert np.array_equal(BL.mdn_point(m, X[[i]], ro), full[[i]])
        assert np.array_equal(BL.mdn_point(m, X[::-1], ro), full[::-1])
    assert BL.mdn_point(m, X[:0], "published").shape == (0, 2)


def test_load_mdn_leaves_rng_untouched(tmp_path):
    import torch

    X, m = _mdn()
    rec = BL.save_mdn(tmp_path, "fit", m, fill_median=[0.0] * 4, col_mask=np.ones(4, bool))
    rec.update({"n_iter": 15, "x_log": True, "readout": "published"})
    torch.manual_seed(5)
    a = torch.rand(3)
    torch.manual_seed(5)
    BL.load_mdn(tmp_path, rec)
    assert torch.equal(torch.rand(3), a)


def _bundle(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"format": BL.FORMAT}))
    (tmp_path / "gbm").mkdir()
    (tmp_path / "gbm" / "a.txt").write_text("model")
    BL.write_sha256sums(tmp_path)
    return tmp_path


def test_sums_verify_and_load(tmp_path):
    b = _bundle(tmp_path)
    assert BL.load(b)["manifest"]["format"] == BL.FORMAT
    assert set(BL.verify_sha256sums(b)) == {"manifest.json", "gbm/a.txt"}


@pytest.mark.parametrize("damage", ["edit", "extra", "missing", "no_sums", "dup"])
def test_sums_refuse_damage(tmp_path, damage):
    b = _bundle(tmp_path)
    if damage == "edit":
        (b / "gbm" / "a.txt").write_text("modeL")
    elif damage == "extra":
        (b / "gbm" / "b.txt").write_text("x")
    elif damage == "missing":
        (b / "gbm" / "a.txt").unlink()
    elif damage == "no_sums":
        (b / BL.SUMS).unlink()
    else:
        (b / BL.SUMS).write_text((b / BL.SUMS).read_text() * 2)
    with pytest.raises(BL.BundleError):
        BL.load(b)


def test_load_refuses_wrong_format(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "other/1"}))
    BL.write_sha256sums(tmp_path)
    with pytest.raises(BL.BundleError, match="format"):
        BL.load(tmp_path)


def test_predict_verifies_sums_before_anything(tmp_path):
    b = _bundle(tmp_path)
    (b / "manifest.json").write_text(json.dumps({"format": BL.FORMAT, "x": 1}))
    with pytest.raises(BL.BundleError, match="sha256"):
        BL.predict(b, tab=None)


def test_composite_and_fit_column():
    s = np.array(["L8", "L5", "S2A", "L9", "L7"])
    p89, p57 = np.arange(5.0), -np.arange(5.0)
    c = BL.per_sensor_composite(p89, p57, s)
    assert c[0] == 0 and c[1] == -1 and np.isnan(c[2]) and c[3] == 3 and c[4] == -4
    man = {"mdn": {"f": {"targets": ["chla", "secchi"]}}}
    fits = {"f": np.array([[1.0, 2.0]])}
    assert BL.fit_column(man, fits, "f", "secchi")[0] == 2.0
    with pytest.raises(BL.BundleError):
        BL.fit_column(man, fits, "f", "tss")


# ------------------------------------------------------------------------------------------------ refusals
def _tab(aq_keys, store_ids, roles=None):
    n = len(aq_keys) + 1
    df = pd.DataFrame({"kind": ["dev"] + ["aq"] * len(aq_keys), "key": ["r0"] + [str(k) for k in aq_keys],
                       "role": roles or ["train"] * n, "tblock": ["train"] * n})
    return SimpleNamespace(df=df, store=SimpleNamespace(matchup_id=np.asarray(store_ids, np.int64)))


def test_testl_refused_row(S):
    with pytest.raises(S.M2LCmpError, match="Test-L"):
        S.refuse_testl(_tab([11, 12], [11, 12]), np.array([12]))


def test_testl_refused_row_key_only(S):
    # the Test-L id is a row key but not in the store: the row check alone must refuse it
    with pytest.raises(S.M2LCmpError, match="1 row"):
        S.refuse_testl(_tab([11, 12], [11]), np.array([12]))


def test_testl_refused_store_member(S):
    with pytest.raises(S.M2LCmpError, match="Test-L"):
        S.refuse_testl(_tab([11], [11, 99]), np.array([99]))


def test_testl_clear_passes(S):
    S.refuse_testl(_tab([11, 12], [11, 12, 13]), np.array([14, 15]))
    with pytest.raises(BL.BundleError):
        BL.refuse_table_ids(_tab([11], [11]), [11])


@pytest.mark.parametrize("col,val", [("role", "test"), ("role", "Test"), ("role", "test_lake"), ("tblock", "test")])
def test_test_role_refused(S, col, val):
    t = _tab([11, 12], [11, 12])
    t.df.loc[2, col] = val
    with pytest.raises(S.M2LCmpError, match="test"):
        S.refuse_test_rows(t.df)
    with pytest.raises(S.M2LCmpError):
        S.guard_table(t, np.array([999]))


def test_train_val_roles_pass_and_missing_column_refused(S):
    t = _tab([11], [11], roles=["train", "val"])
    S.refuse_test_rows(t.df)
    assert S.guard_table(t, np.array([999]))["roles"] == ["train", "val"]
    with pytest.raises(S.M2LCmpError, match="no 'role'"):
        S.refuse_test_rows(t.df.drop(columns="role"))


# ------------------------------------------------------------------------------------------------ GBM parity
def test_gbm_parity_exact(S):
    p = np.random.default_rng(0).normal(size=50)
    sha = BL.sha256_preds(p)
    assert S.gbm_parity(p.copy(), sha)["match"]
    assert S.gbm_parity(p.astype(np.float64).tolist(), sha)["match"]          # dtype/layout normalised as K2


def test_gbm_parity_one_ulp_fails(S):
    p = np.random.default_rng(0).normal(size=50)
    sha = BL.sha256_preds(p)
    q = p.copy()
    q[17] = np.nextafter(q[17], np.inf)
    assert not S.gbm_parity(q, sha)["match"]
    assert not S.gbm_parity(p[::-1], sha)["match"]                          # order is part of the hash
    assert not S.gbm_parity(p[:-1], sha)["match"]                           # so is every row
    r = S.gbm_parity(p, sha[:-1] + ("0" if sha[-1] != "0" else "1"))
    assert not r["match"]


def test_gbm_parity_needs_a_hash(S):
    with pytest.raises(S.M2LCmpError):
        S.gbm_parity(np.zeros(3), "")
    with pytest.raises(S.M2LCmpError):
        S.gbm_parity(np.zeros(3), None)


def test_gbm_parity_matches_k2_hash_procedure():
    import hashlib

    p = np.random.default_rng(1).normal(size=20).astype(np.float32)
    k2 = hashlib.sha256(np.ascontiguousarray(p, np.float64).tobytes()).hexdigest()   # k2_stage, verbatim
    assert BL.sha256_preds(p) == k2


# ------------------------------------------------------------------------------------------------ MDN tolerance
def _mdn_case(delta, n=10):
    refit = np.linspace(0, 1, n)
    stored = refit[::-1].copy()
    pos = np.arange(n)[::-1].copy()                 # stored row i is table row n-1-i
    stored = stored + delta
    return refit, stored, pos


def test_mdn_tol_within_passes(S):
    r = S.mdn_parity(*_mdn_case(0.5e-4))
    assert r["passed"] and r["max_abs_log10"] == pytest.approx(0.5e-4) and r["n_compared"] == 10


def test_mdn_tol_at_boundary_passes_and_over_fails(S):
    refit = np.zeros(4)
    assert S.mdn_parity(refit, np.full(4, 1e-4), np.arange(4))["passed"]
    assert not S.mdn_parity(refit, np.full(4, np.nextafter(1e-4, 1)), np.arange(4))["passed"]


def test_mdn_tol_one_row_over_fails(S):
    refit, stored, pos = _mdn_case(0.0)
    stored[3] += 2e-4
    r = S.mdn_parity(refit, stored, pos)
    assert not r["passed"] and r["max_abs_log10"] == pytest.approx(2e-4)


def test_mdn_nan_mismatch_and_missing_fail(S):
    refit, stored, pos = _mdn_case(0.0)
    s2 = stored.copy()
    s2[0] = np.nan
    r = S.mdn_parity(refit, s2, pos)
    assert not r["passed"] and r["n_nan_mismatch"] == 1
    p2 = pos.copy()
    p2[0] = -1
    r = S.mdn_parity(refit, stored, p2)
    assert not r["passed"] and r["n_missing"] == 1
    both_nan = S.mdn_parity(np.full(3, np.nan), np.full(3, np.nan), np.arange(3))
    assert not both_nan["passed"] and both_nan["n_compared"] == 0
    refit[2] = np.nan                                # NaN where stored is NaN: allowed
    s3 = stored.copy()
    s3[np.flatnonzero(pos == 2)] = np.nan
    assert S.mdn_parity(refit, s3, pos)["passed"]


def test_stored_positions_alignment(S, SEL):
    pos = S.stored_positions(SEL, ["aq", "aq", "dev"], ["5", "6", "5"], ["dev", "aq", "aq"], ["5", "6", "9"])
    assert pos.tolist() == [2, 1, -1]


# ------------------------------------------------------------------------------------------------ K2 re-check
def _k2_case(n=40, seed=0):
    rng = np.random.default_rng(seed)
    y = {"chla": rng.normal(size=n), "secchi": rng.normal(size=n)}
    cell = np.ones(n, bool)
    units = {t: {f"unit{u}": y[t] + rng.normal(scale=0.01, size=n) for u in range(3)} for t in y}
    comps = {t: {c: y[t] + rng.normal(scale=0.2, size=n) for c in ("gbm_pooled", "gbm_viewA", "gbm_hist",
                                                                 "mdn_b_acolite", "mdn_b_hist")} for t in y}
    for t in y:
        comps[t]["r10"] = 0.5 * (comps[t]["mdn_b_hist"] + comps[t]["gbm_hist"])
    return units, comps, y, cell


def test_k2_recheck_refit_beaten(S, SEL):
    units, comps, y, cell = _k2_case()
    refit = {"chla": {"mdn_b_acolite": y["chla"] + 0.3}}
    r = S.k2_recheck(SEL, units, comps, refit, y, cell)
    assert r["passed"] and r["refit_beaten"]["chla"] == {"mdn_b_acolite": True}


def test_k2_recheck_refit_not_beaten_fails(S, SEL):
    units, comps, y, cell = _k2_case()
    # better than every unit (a perfect predictor): the re-check must fail
    refit = {"secchi": {"mdn_b_acolite": y["secchi"].copy()}}
    r = S.k2_recheck(SEL, units, comps, refit, y, cell)
    assert not r["passed"] and r["refit_beaten"]["secchi"] == {"mdn_b_acolite": False}
    assert r["targets"]["chla"]["passed"]


def test_k2_recheck_one_unit_tied_fails(S, SEL):
    units, comps, y, cell = _k2_case()
    refit = {"chla": {"mdn_b_hist": units["chla"]["unit1"].copy()}}    # equal MdSA to unit1: not strictly better
    r = S.k2_recheck(SEL, units, comps, refit, y, cell)
    assert not r["refit_beaten"]["chla"]["mdn_b_hist"] and not r["passed"]


def test_k2_recheck_recomputes_r10(S, SEL):
    units, comps, y, cell = _k2_case()
    new_hist = y["chla"] + 0.25
    refit = {"chla": {"mdn_b_hist": new_hist}}
    seen = {}
    orig = SEL.k2_rule

    def spy(u, c, yy, cc, targets):
        seen.update(c)
        return orig(u, c, yy, cc, targets)

    SEL.k2_rule = spy
    try:
        S.k2_recheck(SEL, units, comps, refit, y, cell)
    finally:
        SEL.k2_rule = orig
    assert np.array_equal(seen["chla"]["r10"], 0.5 * (new_hist + comps["chla"]["gbm_hist"]))
    assert np.array_equal(seen["secchi"]["r10"], comps["secchi"]["r10"])


def test_k2_recheck_all_rows_required(S, SEL):
    units, comps, y, cell = _k2_case()
    p = y["chla"] + 0.3
    p[4] = np.nan                                   # O26 / L-2: every labelled row of the cell
    with pytest.raises(Exception, match="lack a unit or comparator"):
        S.k2_recheck(SEL, units, comps, {"chla": {"mdn_b_acolite": p}}, y, cell)


# ------------------------------------------------------------------------------------------------ registerable rows
def test_plan_refit_rows_never_registers(S, monkeypatch):
    import sentinel.core.registry as R

    monkeypatch.setattr(R, "log_result", lambda **kw: (_ for _ in ()).throw(AssertionError("registered")))
    units, comps, y, cell = _k2_case()
    rows = S.plan_refit_rows({"chla": comps["chla"]}, y, cell, {("chla", "mdn_b_acolite"): {"max_abs_log10": 0.1}},
                             extra={"bundle": "x"})
    assert len(rows) == 1 and rows[0]["metric"] == "m2l_refit_val_mdsa" and np.isfinite(rows[0]["value"])
    assert rows[0]["extra"]["pred_sha256"] == BL.sha256_preds(comps["chla"]["mdn_b_acolite"])
    bad = dict(comps["chla"])
    bad["mdn_b_acolite"] = np.full(len(y["chla"]), np.nan)
    with pytest.raises(S.M2LCmpError, match="not finite"):
        S.plan_refit_rows({"chla": bad}, y, cell, {("chla", "mdn_b_acolite"): {}}, extra={})


# ------------------------------------------------------------------------------------------------ K2 selection
def test_selection_matches_ruling(S):
    sel = S.load_k2_selection()
    assert sel["chla"]["gbm_hist"]["member"] == "v3gbm[pooled+hist|g08]"
    assert sel["secchi"]["mdn_b_acolite"]["member"] == "v3mdn_b[acolite_L89+L57|20k|lin|single|candidate]"
    assert all(len(sel[t][f]["bag_sha256"]) == 64 for t in S.TARGETS for f in BL.GBM_FAMILIES)
    fits = S.mdn_fits(sel)
    assert len(fits) == 6
    assert fits["chla__acolite_L89_5k_lin_single_published"]["member"] == "v3mdn_b[acolite_L89|5k|lin|single|published]"
    assert fits["chla__acolite_pooled+hist_20k_log_joint_published"]["head"] == "joint"
    assert {f["half"] for f in fits.values() if f["family"] == "mdn_b_acolite"} == {"L89", "L57"}


def test_selection_refuses_changed_files(S, tmp_path):
    for f in ("k2_selection.csv", "k2.json"):
        shutil.copy(S.K2_DIR / f, tmp_path / f)
    with open(tmp_path / "k2_selection.csv", "a") as fh:
        fh.write("\n")
    with pytest.raises(S.M2LCmpError, match="sha256"):
        S.load_k2_selection(tmp_path)


def test_selection_refuses_other_member(S):
    exp = json.loads(json.dumps(S.EXPECTED))
    exp["chla"]["gbm_pooled"] = "v3gbm[pooled|g13]"
    with pytest.raises(S.M2LCmpError, match="ruling names"):
        S.load_k2_selection(expected=exp)


def test_selection_module_sha_checked(S, tmp_path):
    p = tmp_path / "sel.py"
    p.write_text(S.K2_SCRIPT.read_text() + "\n")
    with pytest.raises(S.M2LCmpError, match="sha256"):
        S.load_selection_module(p)


def test_name_parsers(S):
    assert S.gbm_key("v3gbm[pooled+hist|g08]") == ("pooled+hist", 8)
    assert S.mdn_spec("v3mdn_b[acolite_pooled+hist|20k|log|joint|published]") == {
        "input": "acolite_pooled+hist", "n_iter": 20000, "x_log": True, "head": "joint", "readout": "published"}
    with pytest.raises(S.M2LCmpError):
        S.mdn_spec("v3gbm[pooled|g01]")


# ------------------------------------------------------------------------------------------------ modes
def test_dry_run_never_under_runs(S, tmp_path):
    from sentinel.core import paths

    with pytest.raises(S.M2LCmpError):
        S.check_out(S.OUT_REAL, "dry-run", "all")
    with pytest.raises(S.M2LCmpError):
        S.check_out(paths.RUNS_ROOT / "orbit" / "x", "dry-run", "all")
    S.check_out(tmp_path / "dry", "dry-run", "all")
    with pytest.raises(S.M2LCmpError):
        S.check_out(tmp_path / "dry", "write", "all")


def test_write_requires_code_pin_first(S, tmp_path, monkeypatch):
    from sentinel.models.orbit_v3 import codepin as CP

    calls = []

    def refuse(entries, *, what, registry_path=None):
        calls.append((tuple(entries), what))
        raise CP.CodePinError("no pin")

    monkeypatch.setattr(CP, "require_code_pin", refuse)
    monkeypatch.setattr(S, "load_k2_selection", lambda *a, **k: (_ for _ in ()).throw(AssertionError("read")))
    with pytest.raises(CP.CodePinError):
        S.main(["--write", "--expect-dry-run", str(tmp_path)])
    assert calls == [((S.SCRIPT_REL,), "orbit_r3_m2l_comparators --write --part all")]
    assert not S.OUT_REAL.exists()


def test_write_needs_passed_dry_run(S, tmp_path, monkeypatch):
    from sentinel.models.orbit_v3 import codepin as CP

    monkeypatch.setattr(CP, "require_code_pin", lambda *a, **k: {})
    with pytest.raises(S.M2LCmpError, match="expect-dry-run"):
        S.main(["--write"])
    (tmp_path / "parity.json").write_text(json.dumps({"passed": False, "mode": "dry-run"}))
    with pytest.raises(S.M2LCmpError, match="did not pass"):
        S.main(["--write", "--expect-dry-run", str(tmp_path)])
    with pytest.raises(S.M2LCmpError, match="only"):
        S.main(["--write", "--out", str(tmp_path), "--expect-dry-run", str(tmp_path)])
    assert not S.OUT_REAL.exists()


def test_dry_run_requires_out(S):
    with pytest.raises(S.M2LCmpError, match="--out"):
        S.main(["--dry-run"])


# ------------------------------------------------------------------------------------------------ O44
O44_SHA = "bd4d90b099c0883c1697a97b9754a0999cc758726fe7c1b8ba9bdb39d6448ab2"


def test_o44_rule_only_for_chla_gbm_hist(S):
    from sentinel.models.orbit import baselines as BLN

    r = S.gbm_rule("chla", "gbm_hist", "k" * 64)
    assert r["rule"] == "o44_deterministic" and r["expected_sha256"] == O44_SHA and r["k2_bag_sha256"] == "k" * 64
    assert r["n_threads"] == 1 and r["extra_params"] == {"deterministic": True, "force_row_wise": True}
    for t, f in [("chla", "gbm_pooled"), ("chla", "gbm_viewA"), ("secchi", "gbm_pooled"), ("secchi", "gbm_viewA"),
                 ("secchi", "gbm_hist")]:
        r = S.gbm_rule(t, f, "k" * 64)
        assert r["rule"] == "o41_k2_exact" and r["expected_sha256"] == "k" * 64
        assert r["n_threads"] == BLN.N_THREADS and r["extra_params"] == {}


def test_refit_passes_rule_settings(S, monkeypatch):
    from sentinel.models.orbit_v2 import comparators as CMP

    calls = []

    def fake(Xf, yf, Xi, yi, params, seeds=None, **kw):
        calls.append((dict(params), dict(kw), tuple(seeds)))
        bag = [object()] * len(seeds)

        def predict(X):
            return bag
        return predict

    monkeypatch.setattr(CMP, "fit_gbm_bag", fake)
    X, y = np.zeros((10, 2)), np.zeros(10)
    fit, inner = np.arange(10) < 6, np.arange(10) >= 6
    base = {"num_leaves": 7, "objective": "l2"}
    S.refit_gbm_bag(X, y, fit, inner, base, S.gbm_rule("chla", "gbm_hist", "k" * 64))
    S.refit_gbm_bag(X, y, fit, inner, base, S.gbm_rule("chla", "gbm_pooled", "k" * 64))
    S.refit_gbm_bag(X, y, fit, inner, base)
    assert calls[0] == ({"num_leaves": 7, "objective": "l2", "deterministic": True, "force_row_wise": True},
                        {"n_threads": 1}, tuple(CMP.GBM_SELECTED_SEEDS))
    assert calls[1] == (base, {}, tuple(CMP.GBM_SELECTED_SEEDS))           # K2's call, unchanged
    assert calls[2] == calls[1]
    with pytest.raises(S.M2LCmpError, match="unknown GBM rule"):
        S.refit_gbm_bag(X, y, fit, inner, base, {"rule": "other"})


def test_o44_deterministic_bag_reproduces_itself(S):
    """The O44 settings on a synthetic l2 bag: two fits give the same bag sha, which is then its own parity target."""
    rng = np.random.default_rng(3)
    n = 600
    X = rng.normal(size=(n, 6))
    y = X[:, 0] - 0.5 * X[:, 1] + rng.normal(scale=0.3, size=n)
    fit, inner = np.arange(n) < 450, np.arange(n) >= 450
    params = {"num_leaves": 15, "min_child_samples": 10, "objective": "l2", "learning_rate": 0.1,
              "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1}
    rule = S.gbm_rule("chla", "gbm_hist", "k" * 64)
    f1, _ = S.refit_gbm_bag(X, y, fit, inner, params, rule)
    f2, _ = S.refit_gbm_bag(X, y, fit, inner, params, rule)
    own = BL.sha256_preds(f1(X))
    assert S.gbm_parity(f2(X), own)["match"]
    assert not S.gbm_parity(f2(X), "k" * 64)["match"]
    assert S.gbm_parity(f2(X), own)["expected_sha256"] == own


def _fake_gbm_ctx(S, n_fit=259119):
    """A ctx whose fit mask has the member.json fit count; frames are tiny stand-ins (the parity is monkeypatched)."""
    n = n_fit + 10
    tab = SimpleNamespace(y_log=np.zeros((n, 4)), targets=("chla", "secchi", "tss", "turbidity"),
                          df=pd.DataFrame({"kind": ["aq"] * n}))
    fit = np.zeros(n, bool)
    fit[:n_fit] = True
    sel = S.load_k2_selection()
    return {"tab": tab, "dev": None, "pix": None, "selection": sel, "cells": {"fit": fit, "inner": ~fit}}


def test_run_gbm_part_uses_o44_rule(S, monkeypatch, tmp_path):
    from sentinel.models.orbit_v3 import comparators as PC

    frame = pd.DataFrame({"a": np.zeros(3)})
    for fn in ("view_a_frame", "history_frame"):
        monkeypatch.setattr(PC, fn, lambda tab: frame)
    monkeypatch.setattr(PC, "view_s_frame", lambda tab, dev, pix, rw3_only=False: frame)
    monkeypatch.setattr(PC, "gbm_frame", lambda *a: frame)
    seen = {}

    def fake_refit(X, y, fit, inner, params, rule=None):
        f = lambda X: np.zeros(len(X))  # noqa: E731
        f.n_rounds = [1] * 9
        seen.setdefault("rules", []).append(rule)
        return f, [object()] * 9

    def fake_parity(p, expected):
        seen.setdefault("expected", []).append(expected)
        return {"refit_sha256": "0" * 64, "expected_sha256": expected, "match": False}

    monkeypatch.setattr(S, "refit_gbm_bag", fake_refit)
    monkeypatch.setattr(S, "gbm_parity", fake_parity)
    ctx = _fake_gbm_ctx(S)
    for t in ("chla", "secchi"):
        with pytest.raises(S.ParityStop):
            S.run_gbm_part(t, ctx, tmp_path)
        rec = json.loads((tmp_path / "parts" / f"gbm_{t}.FAILED.json").read_text())["objects"]
        for fam in BL.GBM_FAMILIES:
            r = rec[f"{t}__{fam}"]
            k2 = ctx["selection"][t][fam]["bag_sha256"]
            if (t, fam) == ("chla", "gbm_hist"):
                assert r["rule"] == "o44_deterministic" and r["expected_sha256"] == O44_SHA and r["n_threads"] == 1
            else:
                assert r["rule"] == "o41_k2_exact" and r["expected_sha256"] == k2
            assert r["k2_bag_sha256"] == k2
    assert seen["expected"][2] == O44_SHA and seen["rules"][2]["rule"] == "o44_deterministic"
    assert not any((tmp_path / "gbm").glob("*")) if (tmp_path / "gbm").exists() else True   # nothing saved


def _o44_case(beat_gbm=True, beat_r10=True, n=40):
    units, comps, y, cell = _k2_case(n=n)
    t = "chla"
    noise = np.random.default_rng(7).normal(scale=0.3, size=n)
    comps[t]["mdn_b_hist"] = y[t] + noise
    g = y[t] - noise + (0.3 if beat_gbm else 0.0) * np.sign(noise)
    if not beat_gbm:
        g = y[t].copy()                                  # a perfect gbm_hist: no unit beats it
    if not beat_r10 and beat_gbm:
        g = y[t] - noise                                 # R-10 = y exactly: perfect, unit cannot beat it
    comps[t]["gbm_hist"] = g
    comps[t]["r10"] = 0.5 * (comps[t]["mdn_b_hist"] + g)
    return units, comps, y, cell


def test_o44_recheck_passes_and_reforms_r10(S, SEL):
    units, comps, y, cell = _o44_case()
    seen = {}
    orig = SEL.k2_rule

    def spy(u, c, yy, cc, targets):
        seen.update({k: dict(v) for k, v in c.items()})
        return orig(u, c, yy, cc, targets)

    SEL.k2_rule = spy
    try:
        r = S.o44_recheck(SEL, units, comps, y, cell, expect_gbm_hist_sha=None)
    finally:
        SEL.k2_rule = orig
    assert r["o44"]["passed"] and r["passed"] and "r10" in r["refit_replaced"]["chla"]
    assert np.array_equal(seen["chla"]["r10"], 0.5 * (comps["chla"]["mdn_b_hist"] + comps["chla"]["gbm_hist"]))
    assert r["o44"]["disclosure"].startswith("LightGBM l2 training at 6 threads is not bit-reproducible.")


def test_o44_recheck_fails_on_gbm_hist(S, SEL):
    units, comps, y, cell = _o44_case(beat_gbm=False)
    r = S.o44_recheck(SEL, units, comps, y, cell, expect_gbm_hist_sha=None)
    assert not r["o44"]["gbm_hist_beaten"] and not r["o44"]["passed"] and not r["passed"]


def test_o44_recheck_fails_on_reformed_r10_only(S, SEL):
    units, comps, y, cell = _o44_case(beat_r10=False)
    r = S.o44_recheck(SEL, units, comps, y, cell, expect_gbm_hist_sha=None)
    assert r["o44"]["gbm_hist_beaten"] and not r["o44"]["r10_beaten"] and not r["o44"]["passed"]
    assert not r["passed"]


def test_o44_recheck_refuses_stale_r10_and_wrong_bag(S, SEL):
    units, comps, y, cell = _o44_case()
    stale = json.loads(json.dumps({k: v.tolist() for k, v in comps["chla"].items()}))
    comps2 = {"chla": {k: np.asarray(v) for k, v in stale.items()}, "secchi": comps["secchi"]}
    comps2["chla"]["r10"] = comps2["chla"]["r10"] + 1e-9
    with pytest.raises(S.M2LCmpError, match="re-formed"):
        S.o44_recheck(SEL, units, comps2, y, cell, expect_gbm_hist_sha=None)
    with pytest.raises(S.M2LCmpError, match="deterministic bag"):
        S.o44_recheck(SEL, units, comps, y, cell)                    # default: the pinned O44 sha256


# ------------------------------------------------------------------------------------------------ O42 exclusion
def _keys(n):
    kind = np.array(["aq"] * n)
    kind[0] = "dev"
    key = np.array([str(1000 + i) for i in range(n)])
    key[0] = "1005"                                       # a dev row whose key equals an aq matchup id
    return kind, key


def test_exclusion_masks(S):
    kind, key = _keys(10)
    ex = S.exclusion_masks(kind, key, [("1005", "chla"), ("1007", "secchi"), ("1003", "tss"), (1001, "chla")],
                           ("chla", "secchi"))
    assert np.flatnonzero(ex["chla"]).tolist() == [1, 5]          # the dev row with key 1005 is not excluded
    assert np.flatnonzero(ex["secchi"]).tolist() == [7]


def test_recheck_exclusion_drops_rows_per_target(S, SEL):
    units, comps, y, cell = _k2_case(n=40)
    kind, key = _keys(40)
    comps["chla"]["gbm_pooled"] = comps["chla"]["gbm_pooled"].copy()
    comps["chla"]["gbm_pooled"][9] = np.nan                       # unscorable unless the row is excluded
    with pytest.raises(Exception, match="lack a unit or comparator"):
        S.k2_recheck(SEL, units, comps, {}, y, cell)
    r = S.k2_recheck(SEL, units, comps, {}, y, cell, kind=kind, key=key, exclude=[(key[9], "chla")])
    assert r["targets"]["chla"]["n"] == 39 and r["targets"]["secchi"]["n"] == 40
    assert r["excluded"] == {"chla": {"n_cell_rows": 1, "n_scored_rows": 1},
                             "secchi": {"n_cell_rows": 0, "n_scored_rows": 0}}
    full = S.k2_recheck(SEL, units, {t: {n: np.where(np.isfinite(v), v, 0.0) for n, v in c.items()}
                                     for t, c in comps.items()}, {}, y, cell)
    assert r["targets"]["chla"]["units"] != full["targets"]["chla"]["units"]       # the point estimates moved
    assert r["targets"]["secchi"]["units"] == full["targets"]["secchi"]["units"]
    with pytest.raises(S.M2LCmpError, match="kind and key"):
        S.k2_recheck(SEL, units, comps, {}, y, cell, exclude=[("1", "chla")])


def test_o44_recheck_with_exclusion(S, SEL):
    units, comps, y, cell = _o44_case()
    kind, key = _keys(40)
    r = S.o44_recheck(SEL, units, comps, y, cell, kind=kind, key=key, exclude=[(key[3], "chla"), (key[4], "tss")],
                      expect_gbm_hist_sha=None)
    assert r["targets"]["chla"]["n"] == 39 and r["excluded"]["chla"]["n_scored_rows"] == 1 and r["o44"]["passed"]


def test_load_o42_exclusions(S, tmp_path):
    rows = S.load_o42_exclusions()
    assert len(rows) == 2607 and all(isinstance(m, str) and t in ("chla", "secchi", "tss", "turbidity")
                                      for m, t in rows)
    p = tmp_path / "o42.csv"
    p.write_text(S.O42_TOUCHED.read_text() + "1,chla,V1_changed,fit,train,trainxtrain\n")
    with pytest.raises(S.M2LCmpError, match="sha256"):
        S.load_o42_exclusions(p)


# ------------------------------------------------------------------------------------------------ O44 rows / record
def test_plan_o44_rows(S, monkeypatch):
    import sentinel.core.registry as R
    from sentinel.models.orbit import evaluate as E

    monkeypatch.setattr(R, "log_result", lambda **kw: (_ for _ in ()).throw(AssertionError("registered")))
    rng = np.random.default_rng(2)
    n = 50
    y = rng.normal(size=n)
    y[3] = np.nan                                                 # an unlabelled cell row
    cell = np.ones(n, bool)
    cell[-5:] = False
    val = {"gbm_hist": y + rng.normal(scale=0.2, size=n), "r10": y + rng.normal(scale=0.1, size=n)}
    val["gbm_hist"][3] = np.nan                                   # no prediction on the unlabelled row: allowed
    k2 = {"k2": {"targets": {"chla": {"n": 44, "comparators": {"gbm_hist": 87.99216804599655,
                                                              "r10": 85.47566269835983}}}}}
    rows = S.plan_o44_rows(val, y, cell, k2, extra={"x": 1})
    m = cell & np.isfinite(y)
    assert [r["model"] for r in rows] == ["v3gbm[pooled+hist|g08]#9seed#o44det", "r10#o44"]
    assert rows[0]["value"] == float(E.mdsa_log10(val["gbm_hist"][m] - y[m])) and rows[0]["n"] == 44
    assert rows[0]["extra"]["k2_value"] == 87.99216804599655 and rows[1]["extra"]["k2_value"] == 85.47566269835983
    assert rows[0]["extra"]["pred_sha256_labelled_rows"] == BL.sha256_preds(val["gbm_hist"][m])
    assert rows[0]["extra"]["gbm_hist_bag_sha256"] == O44_SHA and "disclosure" in rows[1]["extra"]
    k2["k2"]["targets"]["chla"]["n"] = 45
    with pytest.raises(S.M2LCmpError, match="scored 45"):
        S.plan_o44_rows(val, y, cell, k2, extra={})
    k2["k2"]["targets"]["chla"]["n"] = 44
    val["r10"][0] = np.nan
    with pytest.raises(S.M2LCmpError, match="no prediction"):
        S.plan_o44_rows(val, y, cell, k2, extra={})


def test_load_k2_json_sha(S, tmp_path):
    assert S.load_k2_json()["k2"]["targets"]["chla"]["comparators"]["gbm_hist"] == 87.99216804599655
    (tmp_path / "k2.json").write_text("{}")
    with pytest.raises(S.M2LCmpError, match="sha256"):
        S.load_k2_json(tmp_path)


def _parts(S):
    gbm = {}
    for t in S.TARGETS:
        for f in BL.GBM_FAMILIES:
            r = S.gbm_rule(t, f, "k" * 64)
            gbm[f"{t}__{f}"] = {**r, "n_rounds": [1] * 9, "member_n_rounds": [1] * 3}
    mdn = {}
    for t in S.TARGETS:
        mdn[f"{t}_a"] = {"target": t, "family": "mdn_b_acolite", "half": "L89"}
        mdn[f"{t}_b"] = {"target": t, "family": "mdn_b_acolite", "half": "L57"}
        mdn[f"{t}_h"] = {"target": t, "family": "mdn_b_hist", "half": None}
    cols = {"view_s_columns": ["v"], "view_s_rw3_columns": ["r"]}
    return {"gbm_chla": {"objects": {k: v for k, v in gbm.items() if k.startswith("chla")}, **cols},
            "gbm_secchi": {"objects": {k: v for k, v in gbm.items() if k.startswith("secchi")}, **cols},
            "mdn": {"objects": mdn, "gpu": 3, "deterministic": {}}}


def test_manifest_carries_o44(S):
    sel = S.load_k2_selection()
    man = S.build_manifest(_parts(S), sel, {})
    assert man["disclosures"] == [S.O44_DISCLOSURE]
    assert S.O44_DISCLOSURE == ("LightGBM l2 training at 6 threads is not bit-reproducible. K2's chl-a history-GBM "
                                "bag was replaced by a deterministic single-thread refit (num_threads 1, "
                                "deterministic=True, force_row_wise=True; force_row_wise accepted by the lead as part "
                                "of O44's setting) with identical inputs and early-stopping rounds, and K2 was "
                                "re-checked against it.")
    assert man["comparators"]["chla"]["r10"] == {"average_log10": ["mdn_b_hist", "gbm_hist"], "o44_reformed": True}
    assert man["comparators"]["secchi"]["r10"] == {"average_log10": ["mdn_b_hist", "gbm_hist"]}
    assert list(man["o44"]) == ["chla__gbm_hist"] and man["o44"]["chla__gbm_hist"]["expected_sha256"] == O44_SHA
    assert any("O44" in r for r in man["rulings"])
