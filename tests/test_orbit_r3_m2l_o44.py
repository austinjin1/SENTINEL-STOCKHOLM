"""Tests of scripts/adhoc/orbit/orbit_r3_m2l_o44.py: modes, refusals, once-only registration and the wiring to the
pinned comparator functions. Synthetic only. Every output path and the registry are redirected to tmp by an autouse
fixture, and log_result writes only to a tmp registry (incident I-1: no guard is the last line of defence)."""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
spec = importlib.util.spec_from_file_location("orbit_r3_m2l_o44", REPO / "scripts/adhoc/orbit/orbit_r3_m2l_o44.py")
O = importlib.util.module_from_spec(spec)
spec.loader.exec_module(O)


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    from sentinel.core import paths
    import sentinel.core.registry as R

    runs = tmp_path / "runs"
    runs.mkdir()
    monkeypatch.setattr(paths, "RUNS_ROOT", runs)
    monkeypatch.setattr(O.paths, "RUNS_ROOT", runs)
    monkeypatch.setattr(O, "RECORD", runs / "orbit" / "round3" / "m2l_o44_recheck_20261214.json")
    reg = tmp_path / "registry.jsonl"
    reg.write_text("")
    real_log, real_read = R.log_result, R.read_registry

    def log_tmp(**kw):
        kw["registry_path"] = reg
        return real_log(**kw)

    def read_tmp(path=None, *a, **k):
        return real_read(reg, *a, **k)

    monkeypatch.setattr(R, "log_result", log_tmp)
    monkeypatch.setattr(R, "read_registry", read_tmp)
    return {"runs": runs, "reg": reg}


# ------------------------------------------------------------------ a fake pinned module
class FakeC(types.SimpleNamespace):
    pass


def fake_c(calls: list, *, rc_pass=True, rx_pass=True, bundle_dir=None):
    N = 6
    cell = np.array([1, 1, 1, 1, 0, 0], bool)
    y = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    g = np.linspace(0, 1, N)
    r10 = g + 0.01

    class Tab:
        targets = ["chla", "secchi"]
        y_log = np.c_[y, y]

        class df:
            kind = types.SimpleNamespace(to_numpy=lambda *_: np.array(["aq"] * N))
            key = types.SimpleNamespace(to_numpy=lambda *_: np.array([f"m{i}" for i in range(N)]))

    SEL = types.SimpleNamespace(landsat_cell=lambda df: cell)

    def plan(val, yy, c, k2, *, extra):
        calls.append(("plan", val, yy, c, extra))
        return [dict(model="v3gbm#o44det", target="chla", metric=O.O44_METRIC, value=50.0, n=4,
                     workstream="M2-orbit", experiment="orbit_round3/m2l_comparators", split="landsat_val_le2023",
                     extra={**extra, "k2_value": 87.99, "pred_sha256_labelled_rows": "aa"}),
                dict(model="r10#o44", target="chla", metric=O.O44_METRIC, value=60.0, n=4,
                     workstream="M2-orbit", experiment="orbit_round3/m2l_comparators", split="landsat_val_le2023",
                     extra={**extra, "k2_value": 70.0, "pred_sha256_labelled_rows": "bb"})]

    def recheck(SEL_, units, comps, yy, c, *, kind=None, key=None, exclude=None):
        calls.append(("recheck", kind, key, exclude, np.asarray(c).copy()))
        return {"passed": rx_pass if exclude is not None else rc_pass, "targets": {}}

    return FakeC(
        BL=types.SimpleNamespace(SUMS="SHA256SUMS", verify_sha256sums=lambda d: {"a": "x"},
                                 predict=lambda *a, **k: calls.append(("predict", k.get("refuse_ids"))) or {"gbm_bags": {}}),
        TARGETS=("chla", "secchi"), OUT_REAL=bundle_dir, O42_TOUCHED_SHA256="f8b6",
        O44_DISCLOSURE="disc", _jsonable=str,
        load_k2_selection=lambda: {}, load_selection_module=lambda: SEL, load_testl_ids=lambda: np.array(["T1"]),
        load_k2_json=lambda: {}, load_table=lambda: (None, None, None, Tab),
        guard_table=lambda tab, ids: {"n_rows": N, "roles": ["train", "val"]},
        k2_comparators_verified=lambda SEL_, tab, res, sel, k2: {"chla": {"gbm_hist": g, "r10": r10}, "secchi": {}},
        k2_units_verified=lambda SEL_, tab, k2: {"chla": {}, "secchi": {}},
        plan_o44_rows=plan, o44_recheck=recheck, load_o42_exclusions=lambda: [("m1", "chla")])


@pytest.fixture
def bundle(tmp_path):
    d = tmp_path / "bundle"
    d.mkdir()
    (d / "SHA256SUMS").write_text("x  a\n")
    (d / "parity.json").write_text(json.dumps({"passed": True, "mode": "write"}))
    (d / "val_preds.npz").write_bytes(b"synthetic val preds")
    return d


@pytest.fixture
def wired(monkeypatch, bundle):
    calls = []
    C = fake_c(calls, bundle_dir=bundle)
    monkeypatch.setattr(O, "load_cmp", lambda *a, **k: C)
    monkeypatch.setattr(O, "EXPECT_SUMS", O.sha256_file(bundle / "SHA256SUMS"))
    monkeypatch.setattr(O, "EXPECT_VAL_PREDS", O.sha256_file(bundle / "val_preds.npz"))
    import sentinel.models.orbit_v3.stamp as ST3

    monkeypatch.setattr(ST3, "require_round3_stamp", lambda what: calls.append(("stamp", what)))
    return calls, C


def pin_ok(monkeypatch):
    import sentinel.models.orbit_v3.codepin as CP

    monkeypatch.setattr(CP, "require_code_pin", lambda entries, **k: {"id": "pin0"})


# ------------------------------------------------------------------ modes and refusals
def test_plan_needs_out():
    with pytest.raises(O.O44Error, match="--plan needs --out"):
        O.main(["--plan"])


def test_plan_refuses_runs_root_and_repo(_isolate):
    # review N-1: match the guard's own message, not a word a later failure could contain
    with pytest.raises(O.O44Error, match="--plan writes only to scratch, never under"):
        O.main(["--plan", "--out", str(_isolate["runs"] / "x")])
    with pytest.raises(O.O44Error, match="--plan writes only to scratch, never under"):
        O.main(["--plan", "--out", str(REPO / "tmp_o44")])
    assert not (REPO / "tmp_o44").exists()


def test_register_needs_a_code_pin():
    import sentinel.models.orbit_v3.codepin as CP

    with pytest.raises(CP.CodePinError):
        O.main(["--register"])


def test_register_pins_the_driver_and_the_comparator_closure(monkeypatch):
    import sentinel.models.orbit_v3.codepin as CP

    seen = []

    def stop(entries, **k):
        seen.append(tuple(entries))
        raise CP.CodePinError("stop")
    monkeypatch.setattr(CP, "require_code_pin", stop)
    with pytest.raises(CP.CodePinError):
        O.main(["--register"])
    assert seen == [("scripts/adhoc/orbit/orbit_r3_m2l_o44.py", "scripts/adhoc/orbit/orbit_r3_m2l_comparators.py")]
    pinw = (REPO / "scripts/adhoc/orbit/orbit_r3_code_pin.py").read_text()
    assert ('"m2l_o44": ("scripts/adhoc/orbit/orbit_r3_m2l_o44.py", '
            '"scripts/adhoc/orbit/orbit_r3_m2l_comparators.py")') in pinw


def test_register_refuses_out(monkeypatch):
    pin_ok(monkeypatch)
    with pytest.raises(O.O44Error, match="fixed record"):
        O.main(["--register", "--out", "/nonexistent_o44"])


def test_register_refuses_an_existing_record(monkeypatch):
    pin_ok(monkeypatch)
    O.RECORD.parent.mkdir(parents=True)
    O.RECORD.write_text("{}")
    with pytest.raises(O.O44Error, match="exists"):
        O.main(["--register"])


def test_register_refuses_an_existing_o44_row(monkeypatch, _isolate):
    pin_ok(monkeypatch)
    _isolate["reg"].write_text(json.dumps({"id": "r0", "metric": O.O44_METRIC}) + "\n")
    with pytest.raises(O.O44Error, match="registered once"):
        O.main(["--register"])


def test_load_cmp_refuses_another_sha(tmp_path):
    p = tmp_path / "c.py"
    p.write_text("X = 1\n")
    with pytest.raises(O.O44Error, match="pinned script"):
        O.load_cmp(p, "0" * 64)
    assert O.load_cmp(p, O.sha256_file(p)).X == 1


def test_the_pinned_script_is_at_its_pin():
    assert O.sha256_file(O.CMP_SCRIPT) == O.CMP_SCRIPT_SHA256


def test_o45_constants():
    assert O.EXPECT_SUMS == "8a817e6b97e9266de5d1fd93c37a517a99fc713aa6b080452003e7b815668601"
    assert O.EXPECT_VAL_PREDS == "f394936764ab48b36f468cbe601661a4de05249e4a6e7abb3f5cb40efe2cdebc"


def test_check_bundle_uses_the_o45_defaults(bundle):
    C = fake_c([], bundle_dir=bundle)
    with pytest.raises(O.O44Error, match="accepted bundle's"):
        O.check_bundle(C, bundle)


# ------------------------------------------------------------------ the bundle check
def test_check_bundle(bundle):
    C = fake_c([], bundle_dir=bundle)
    good = O.sha256_file(bundle / "SHA256SUMS")
    vp = O.sha256_file(bundle / "val_preds.npz")
    assert O.check_bundle(C, bundle, good, vp)["parity_passed"] is True
    with pytest.raises(O.O44Error, match="accepted bundle's"):
        O.check_bundle(C, bundle, "0" * 64, vp)
    with pytest.raises(O.O44Error, match="val_preds.npz"):
        O.check_bundle(C, bundle, good, "0" * 64)
    (bundle / "val_preds.npz").unlink()
    with pytest.raises(O.O44Error, match="val_preds.npz"):
        O.check_bundle(C, bundle, good, vp)
    (bundle / "val_preds.npz").write_bytes(b"synthetic val preds")
    (bundle / "parity.json").write_text(json.dumps({"passed": True, "mode": "dry-run"}))
    with pytest.raises(O.O44Error, match="did not pass"):
        O.check_bundle(C, bundle, good, vp)
    (bundle / "parity.json").write_text(json.dumps({"passed": False, "mode": "write"}))
    with pytest.raises(O.O44Error, match="did not pass"):
        O.check_bundle(C, bundle, good, vp)
    (bundle / "SHA256SUMS").unlink()
    with pytest.raises(O.O44Error, match="not finished"):
        O.check_bundle(C, bundle, good, vp)


def test_check_bundle_propagates_a_verify_failure(bundle):
    C = fake_c([], bundle_dir=bundle)

    def bad(d):
        raise RuntimeError("sha differs")
    C.BL.verify_sha256sums = bad
    with pytest.raises(RuntimeError, match="sha differs"):
        O.check_bundle(C, bundle, O.sha256_file(bundle / "SHA256SUMS"), O.sha256_file(bundle / "val_preds.npz"))


# ------------------------------------------------------------------ wiring
def test_compute_wiring(wired, bundle):
    calls, C = wired
    rec, rows = O.compute(C, bundle)
    kinds = [c[0] for c in calls]
    assert kinds[0] == "stamp"
    assert ("predict", C.load_testl_ids().tolist()) != ("predict", None)
    pr = [c for c in calls if c[0] == "predict"]
    assert len(pr) == 1 and pr[0][1] is not None and list(pr[0][1]) == ["T1"]     # Test-L ids refused
    pl = [c for c in calls if c[0] == "plan"][0]
    comps = C.k2_comparators_verified(None, None, None, None, None)
    assert np.array_equal(pl[1]["gbm_hist"], comps["chla"]["gbm_hist"])
    assert np.array_equal(pl[1]["r10"], comps["chla"]["r10"])
    assert np.array_equal(pl[2], np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]))          # chl-a labels
    assert pl[4]["cmp_code_pin_row"] == "592a91580e16"
    assert np.array_equal(pl[3], np.array([1, 1, 1, 1, 0, 0], bool))                  # review N-2: K2's landsat_cell
    rcs = [c for c in calls if c[0] == "recheck"]
    assert len(rcs) == 2
    assert all(np.array_equal(r[4], np.array([1, 1, 1, 1, 0, 0], bool)) for r in rcs)    # review N-2
    assert rcs[0][3] is None                                                            # O44 item 3
    assert rcs[1][3] == [("m1", "chla")] and rcs[1][1] is not None and rcs[1][2] is not None   # O42 re-exam
    assert rec["passed"] is True and len(rows) == 2
    assert rec["o42_reexam"]["n_exclusions_listed"] == 1
    assert [r["value"] for r in rec["o44_rows"]] == [50.0, 60.0]


@pytest.mark.parametrize("rc,rx", [(False, True), (True, False)])
def test_passed_needs_both(monkeypatch, bundle, rc, rx):
    calls = []
    C = fake_c(calls, rc_pass=rc, rx_pass=rx, bundle_dir=bundle)
    monkeypatch.setattr(O, "EXPECT_SUMS", O.sha256_file(bundle / "SHA256SUMS"))
    monkeypatch.setattr(O, "EXPECT_VAL_PREDS", O.sha256_file(bundle / "val_preds.npz"))
    import sentinel.models.orbit_v3.stamp as ST3

    monkeypatch.setattr(ST3, "require_round3_stamp", lambda what: None)
    rec, _ = O.compute(C, bundle)
    assert rec["passed"] is False


def test_compute_needs_the_stamp(monkeypatch, bundle):
    import sentinel.models.orbit_v3.stamp as ST3

    def no(what):
        raise RuntimeError("no stamp")
    monkeypatch.setattr(ST3, "require_round3_stamp", no)
    calls = []
    with pytest.raises(RuntimeError, match="no stamp"):
        O.compute(fake_c(calls, bundle_dir=bundle), bundle)
    assert calls == []


def test_plan_writes_scratch_only_and_no_row(wired, tmp_path, _isolate):
    out = tmp_path / "scratch"
    assert O.main(["--plan", "--out", str(out)]) == 0
    rec = json.loads((out / "o44.json").read_text())
    assert rec["mode"] == "plan"
    assert _isolate["reg"].read_text() == ""
    assert not O.RECORD.exists()


def test_register_once(wired, monkeypatch, _isolate):
    pin_ok(monkeypatch)
    assert O.main(["--register"]) == 0
    rows = [json.loads(l) for l in _isolate["reg"].read_text().splitlines()]
    assert [r["metric"] for r in rows] == [O.O44_METRIC] * 2
    assert {r["model"] for r in rows} == {"v3gbm#o44det", "r10#o44"}
    assert stat.S_IMODE(os.stat(O.RECORD).st_mode) == 0o444
    assert json.loads(O.RECORD.read_text())["mode"] == "register"
    with pytest.raises(O.O44Error):
        O.main(["--register"])
    assert len(_isolate["reg"].read_text().splitlines()) == 2
