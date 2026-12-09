# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""TF25 look script: the order of predict and score, end to end on synthetic data with stubs (review F1–F4, F6,
F9, F10, F15). No TF25 file is read; registry writes go to a temporary file; no GPU is used."""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sentinel.core import paths

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "eval" / "lite_tf25_look.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("lite_tf25_look_script_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S = _load_script()
TL = S.TL
TARGETS = ("secchi", "turbidity", "turb_fnu", "tss", "ssc", "chla")
MODELS = ("r3dec_cf", "r3dec_cf_mt", "anchor_lite", "r3dec_cf_int8_seed0", "r3dec_cf_int8graph_seed0", "S6_anchor",
          "S8nested_anchor", "S11_gbm_stacked", "S8_gbm_parity_mt", "S5_gbm_ctx", "P3a_densenet_lr3e-4",
          "P3b_densenet_parity_lr1e-4", "S1_train_median",
          *[f"{a}_seed{s}" for a in ("r3dec_cf", "r3dec_cf_mt") for s in range(3)])


@pytest.fixture(autouse=True)
def _isolation(monkeypatch):
    """Restore signal handlers after each test, and never write the real training log."""
    import contextlib

    saved = {sg: signal.getsignal(sg) for sg in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}

    @contextlib.contextmanager
    def fake_run(*a, **k):
        yield SimpleNamespace(note=lambda *x, **y: None, metric=lambda *x, **y: None)

    monkeypatch.setattr(S.R, "training_run", fake_run)
    yield
    for sg, h in saved.items():
        signal.signal(sg, h)


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    reg = tmp_path / "results" / "registry.jsonl"
    reg.parent.mkdir(parents=True)
    reg.write_text("")
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    look = tmp_path / "look"
    look.mkdir()
    monkeypatch.setattr(TL, "look_dir", lambda: look)
    monkeypatch.setattr(TL, "FREEZE_FILE", tmp_path / "docs" / "preregistration" / "FREEZE_lite_tf25.json")

    def fake_log(**kw):
        rec = {"id": f"x{len(reg.read_text().splitlines())}", **kw}
        with reg.open("a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        return rec

    import sentinel.core.registry as REG
    monkeypatch.setattr(REG, "log_result", fake_log)
    monkeypatch.setattr(S, "log_result", fake_log)
    monkeypatch.setattr(S, "N_BOOT_COMPARE", 200)
    monkeypatch.setattr(S, "N_BOOT_SCORE", 200)
    for name in ("require_authorisation", "verify_environment", "verify_pins"):
        monkeypatch.setattr(TL, name, lambda *a, **k: {})
    monkeypatch.setattr(S, "check_closure", lambda fr: None)
    return tmp_path, reg


def _registry(reg):
    return [json.loads(x) for x in reg.read_text().splitlines()]


def _freeze(tmp):
    f = tmp / "docs" / "preregistration" / "FREEZE_lite_tf25.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"status": "FROZEN", "candidate": False, "candidate_sha256": "c", "code_sha256": "k",
                             "files_sha256": {"p": "0"}, "environment": {"x": 1}, "code_pin": "pin.json",
                             "code_pin_sha256": "pinsha",
                             "selection_entry23_s23_9": {"counted_arms": ["r3dec_cf", "r3dec_cf_mt"]},
                             "carrier": {"name": "r3dec_cf_int8_seed0"}}))
    return TL.load_frozen()


def _rows(n_units=12, per=2):
    g = np.repeat([f"wb{i}" for i in range(n_units)], per)
    n = g.size
    return pd.DataFrame({"uid": [f"tf25:c{i}" for i in range(n)], "naip_chip_id": [f"c{i}" for i in range(n)],
                         "site_id": [f"s{i}" for i in range(n)], "naip_date": "2025-06-01", "water_body": g,
                         "site_class": np.where(np.arange(n) % 2 == 0, "lake_reservoir", "river_stream"),
                         "role": "test_tf25", "request_key": [f"s{i}|i" for i in range(n)]})


def _sealed_look(tmp):
    fr = _freeze(tmp)
    TL.claim(fr)
    d = TL.pred_dir()
    d.mkdir(parents=True)
    rows = _rows()
    rows.to_parquet(d / "rows.parquet", index=False)
    rng = np.random.default_rng(0)
    for k, m in enumerate(MODELS):
        df = pd.DataFrame({"uid": rows["uid"]})
        for t in TARGETS:
            df[f"p_{t}"] = rng.normal(0.4, 0.3, len(rows)) + 0.01 * k
        df.to_parquet(d / f"{m}.parquet", index=False)
    TL.seal(fr)
    return fr, d, rows


def _labels(rows):
    rng = np.random.default_rng(1)
    lab = pd.DataFrame({"uid": rows["uid"]})
    for c in TL.RW.Y_COLS:
        lab[c] = rng.normal(0.4, 0.3, len(rows))
    return lab, {"counts": True}


# --------------------------------------------------------------------------- score (F1, F2, F3, F14)
def test_score_end_to_end_scores_fnu_and_ssc_as_validation(sandbox, monkeypatch):
    tmp, reg = sandbox
    fr, d, rows = _sealed_look(tmp)
    seen = {}

    def labels(rows_, pairs):
        seen["sealed"] = TL.sealed_row() is not None
        return _labels(rows_)

    monkeypatch.setattr(S, "load_labels", labels)
    monkeypatch.setattr(TL, "look_pairs", lambda r: pd.DataFrame())
    S.cmd_score(SimpleNamespace(), None, None)
    regs = _registry(reg)
    sc = [r for r in regs if r["experiment"] == TL.SCORE_EXP]
    fnu = [r for r in sc if r["target"] == "turb_fnu"]
    assert fnu and all(r["metric"] == "mdsa" and r["extra"]["population"] == "all" for r in fnu)
    assert any(r["target"] == "ssc" and r["metric"] == "mdsa" for r in sc)
    cmp_rows = [r for r in regs if r["experiment"] == TL.COMPARE_EXP]
    assert {r["metric"] for r in cmp_rows} >= {"a2_diff", "row_weighted_diff"}          # equal prominence (F12)
    assert any(r["experiment"] == TL.SEED_EXP for r in regs)                             # every-seed rule (F12)
    assert any(r["experiment"] == TL.SCORE_STARTED_EXP for r in regs)                    # lock row (F3)
    sj = json.loads((TL.look_dir() / "SCORED.json").read_text())
    assert set(sj["artefacts_sha256"]) == {"labels.parquet", "label_report.json", "results.json"}   # F14
    assert all(r["extra"]["code_pin"] == "pin.json" for r in sc)                         # the FREEZE's pin (F2)
    assert all("n_groups" in r["extra"] for r in sc)                                     # F13
    assert seen["sealed"]
    assert not any("S10" in r["model"] or "X8" in r["model"] for r in regs)              # no TabPFN
    secchi = [r for r in sc if r["target"] == "secchi"]
    assert secchi and all(r["extra"]["sentence"] == TL.SECCHI_SENTENCE for r in secchi)
    fixed = [r for r in cmp_rows if r["extra"]["role"] == "carrier_fixed" and r["metric"] == "a2_diff"]
    assert len(fixed) == 6 and all("holm" in r["extra"] for r in fixed)                # Holm-6 (R8)


def test_score_checks_pins_before_reading_labels(sandbox, monkeypatch):
    tmp, reg = sandbox
    fr, d, rows = _sealed_look(tmp)
    called = []

    def bad_pins(fr_):
        raise TL.LookError("pin changed")

    monkeypatch.setattr(TL, "verify_pins", bad_pins)
    monkeypatch.setattr(S, "load_labels", lambda *a: called.append(1))
    with pytest.raises(TL.LookError):
        S.cmd_score(SimpleNamespace(), None, None)
    assert not called and not (TL.look_dir() / "SCORING.lock").exists()


def test_score_refuses_a_broken_seal_before_labels(sandbox, monkeypatch):
    """check_sealed runs before the lock and the labels: a prediction changed after the seal stops `score` (M2a)."""
    tmp, reg = sandbox
    fr, d, rows = _sealed_look(tmp)
    f = d / "r3dec_cf.parquet"
    os.chmod(f, 0o644)
    pd.read_parquet(f).assign(p_secchi=0.0).to_parquet(f, index=False)
    called = []
    monkeypatch.setattr(S, "load_labels", lambda *a: called.append(1))
    with pytest.raises(TL.LookError):
        S.cmd_score(SimpleNamespace(), None, None)
    assert not called and not (TL.look_dir() / "SCORING.lock").exists()


def test_score_failure_after_lock_is_recorded_and_not_retryable(sandbox, monkeypatch):
    tmp, reg = sandbox
    fr, d, rows = _sealed_look(tmp)

    def boom(*a):
        raise ValueError("label guard")

    monkeypatch.setattr(S, "load_labels", boom)
    monkeypatch.setattr(TL, "look_pairs", lambda r: pd.DataFrame())
    with pytest.raises(ValueError):
        S.cmd_score(SimpleNamespace(), None, None)
    assert (TL.look_dir() / "SCORE_FAILED.json").exists()
    assert any(r["experiment"] == TL.SCORE_FAILED_EXP for r in _registry(reg))
    with pytest.raises(TL.LookError):
        S.cmd_score(SimpleNamespace(), None, None)                     # no silent retry


def test_planned_rows_skip_non_finite_values():
    res = {"scores": {"s": {"m": {"secchi": {"primary": "mdsa", "value": float("nan"), "n": 3, "n_groups": 3,
                                             "n2": {}, "population": "lake"}}}},
           "comparisons": {}, "every_seed": {}, "sentences": {}}
    rows, skipped = S.plan_rows(res, freeze_sha="f", code_pin="p", code_pin_sha="s", anchors={}, artifact="a")
    assert rows == [] and skipped and skipped[0]["reason"] == "non-finite"
    with pytest.raises(TL.LookError):
        S.validate_rows([{"experiment": "other", "model": "m", "value": 1.0, "target": "secchi"}])


def test_labels_refused_before_the_seal(sandbox):
    with pytest.raises(TL.LookError):
        S.load_labels(_rows(), pd.DataFrame())                          # M2a / M2b


# --------------------------------------------------------------------------- predict (F4, F6, M1)
def _predict_stubs(monkeypatch, tmp, *, rep_pass=True, after_claim=None):
    fr = _freeze(tmp)
    monkeypatch.setattr(TL, "load_frozen", lambda: fr)
    monkeypatch.setattr(TL, "precheck", lambda rows: {})
    monkeypatch.setattr(TL, "look_rows", lambda: _rows())
    monkeypatch.setattr(S, "frozen_scripts", lambda: SimpleNamespace())
    monkeypatch.setattr(S, "base_inputs", lambda fs: {})
    monkeypatch.setattr(S, "refit_pass", lambda fs, base, extra, log: {})
    monkeypatch.setattr(S, "reproduction", lambda base, pre, reg: {"check": {"pass": rep_pass, "problems": ["x"]}})
    monkeypatch.setattr(S, "read_registry", lambda: [])
    monkeypatch.setattr(S, "load_look_inputs", after_claim or (lambda fr_: (_ for _ in ()).throw(RuntimeError("x"))))
    return fr


def test_reproduction_failure_refuses_before_the_claim(sandbox, monkeypatch):
    tmp, reg = sandbox
    _predict_stubs(monkeypatch, tmp, rep_pass=False)
    with pytest.raises(SystemExit):
        S.cmd_predict(SimpleNamespace(), None, None)
    assert not TL.marker().exists() and not _registry(reg)              # TF25 unspent (M6b)


def test_claim_comes_before_any_tf25_load_and_failures_abort(sandbox, monkeypatch):
    tmp, reg = sandbox
    seen = {}

    def after(fr):
        seen["claimed"] = TL.marker().exists()
        TL.require_open_claim(fr)
        raise KeyboardInterrupt

    _predict_stubs(monkeypatch, tmp, after_claim=after)
    with pytest.raises(KeyboardInterrupt):
        S.cmd_predict(SimpleNamespace(), None, None)
    assert seen["claimed"]                                              # M1a / M1b
    assert (TL.look_dir() / "ABORTED.json").exists()                    # BaseException recorded (F4)
    assert any(r["experiment"] == TL.ABORT_EXP for r in _registry(reg))


def test_load_look_inputs_needs_an_open_claim(sandbox):
    tmp, reg = sandbox
    fr = _freeze(tmp)
    with pytest.raises(TL.LookError):
        S.load_look_inputs(fr)


CHILD = r"""
import contextlib, json, sys, time
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, {repo!r})
import importlib.util
spec = importlib.util.spec_from_file_location("s", {script!r}); S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
TL = S.TL
from sentinel.core import paths
import sentinel.core.registry as REG
tmp = Path({tmp!r}); reg = tmp / "results" / "registry.jsonl"
paths.REPO_ROOT = tmp
TL.look_dir = lambda: tmp / "look"
TL.FREEZE_FILE = tmp / "docs" / "preregistration" / "FREEZE_lite_tf25.json"
def fake_log(**kw):
    with reg.open("a") as fh:
        fh.write(json.dumps({{"id": "c", **kw}}, default=str) + "\n")
    return {{"id": "c"}}
REG.log_result = fake_log
for n in ("require_authorisation", "verify_environment", "verify_pins", "precheck"):
    setattr(TL, n, lambda *a, **k: {{}})
TL.look_rows = lambda: None
S.check_closure = lambda fr: None
S.frozen_scripts = lambda: None
S.base_inputs = lambda fs: {{}}
S.refit_pass = lambda *a: {{}}
S.reproduction = lambda *a: {{"check": {{"pass": True}}}}
S.read_registry = lambda: []
def after(fr):
    print("CLAIMED", flush=True)
    time.sleep(60)
S.load_look_inputs = after
@contextlib.contextmanager
def fake_run(*a, **k):
    yield SimpleNamespace(note=lambda *x, **y: None, metric=lambda *x, **y: None)
S.R.training_run = fake_run
S.cmd_predict(SimpleNamespace(), None, None)
"""


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_signal_after_the_claim_leaves_an_abort_record(tmp_path, sig):
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "registry.jsonl").write_text("")
    (tmp_path / "look").mkdir()
    f = tmp_path / "docs" / "preregistration" / "FREEZE_lite_tf25.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps({"status": "FROZEN", "candidate": False, "candidate_sha256": "c", "code_sha256": "k",
                             "files_sha256": {"p": "0"}, "environment": {"x": 1}, "code_pin": "pin.json"}))
    child = tmp_path / "child.py"
    child.write_text(CHILD.format(repo=str(REPO), script=str(SCRIPT), tmp=str(tmp_path)))
    env = {**os.environ, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
           "NUMEXPR_NUM_THREADS": "4", "CUDA_VISIBLE_DEVICES": ""}
    p = subprocess.Popen([sys.executable, "-B", str(child)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, env=env, cwd=str(tmp_path))
    t0 = time.time()
    line = ""
    while time.time() - t0 < 240:
        line = p.stdout.readline()
        if "CLAIMED" in line or p.poll() is not None:
            break
    assert "CLAIMED" in line, p.stderr.read()[-2000:]
    p.send_signal(sig)
    p.wait(timeout=120)
    assert (tmp_path / "look" / "ABORTED.json").exists()
    rows = [json.loads(x) for x in (tmp_path / "results" / "registry.jsonl").read_text().splitlines()]
    assert any(r["experiment"] == TL.ABORT_EXP for r in rows)


# --------------------------------------------------------------------------- freeze (F10, F15) and TabPFN
def test_freeze_binds_the_reviewed_candidate_and_read_only_pins(sandbox, monkeypatch, tmp_path):
    tmp, reg = sandbox
    cand = tmp / "cand.json"
    pinned = tmp / "pinned.bin"
    pinned.write_bytes(b"x")
    cand.write_text(json.dumps({"files_sha256": {str(pinned): TL.sha_file(pinned)}}))
    monkeypatch.setattr(TL, "CANDIDATE_FILE", cand)
    monkeypatch.setattr(TL, "verify_pins", lambda c: {})
    with pytest.raises(SystemExit, match="reviewed candidate"):
        S.cmd_freeze(SimpleNamespace(expect_candidate="0" * 64, review="r"), "pin", "sha")
    with pytest.raises(SystemExit, match="writable"):
        S.cmd_freeze(SimpleNamespace(expect_candidate=TL.sha_file(cand), review="r"), "pin", "sha")
    os.chmod(pinned, 0o444)
    TL.FREEZE_FILE.parent.mkdir(parents=True, exist_ok=True)
    S.cmd_freeze(SimpleNamespace(expect_candidate=TL.sha_file(cand), review="r"), "pin", "sha")
    assert json.loads(TL.FREEZE_FILE.read_text())["candidate_sha256"] == TL.sha_file(cand)


def test_no_authorise_subcommand_and_no_tabpfn():
    with pytest.raises(SystemExit):
        S.main(["authorise", "--by", "M7"])
    S.no_tabpfn()
    sys.modules["tabpfn"] = SimpleNamespace()
    try:
        with pytest.raises(TL.LookError):
            S.no_tabpfn()
    finally:
        del sys.modules["tabpfn"]


def test_teacher_reads_are_training_rows_only():
    with pytest.raises(TL.LookError):
        S.training_teacher(pd.DataFrame({"role": ["train", "test_tf25"]}))


# --------------------------------------------------------------------------- R2: one killing test per guard
def _refused_before_claim(monkeypatch, tmp, reg, target, name):
    _predict_stubs(monkeypatch, tmp)

    def boom(*a, **k):
        raise TL.LookError(f"{name} refused")

    monkeypatch.setattr(target, name, boom)
    with pytest.raises((TL.LookError, SystemExit)):
        S.cmd_predict(SimpleNamespace(), None, None)
    assert not TL.marker().exists() and not _registry(reg)


@pytest.mark.parametrize("name", ["verify_pins", "verify_environment", "precheck", "require_authorisation"])
def test_predict_refuses_before_the_claim_when_a_check_fails(sandbox, monkeypatch, name):
    tmp, reg = sandbox
    _refused_before_claim(monkeypatch, tmp, reg, TL, name)               # M10c, N16, N14


def test_predict_refuses_before_the_claim_when_the_closure_differs(sandbox, monkeypatch):
    tmp, reg = sandbox
    _refused_before_claim(monkeypatch, tmp, reg, S, "check_closure")     # M11


@pytest.mark.parametrize("target,name", [("TL", "verify_environment"), ("S", "check_closure"), ("TL", "verify_pins")])
def test_score_refuses_before_the_lock_when_a_check_fails(sandbox, monkeypatch, target, name):
    tmp, reg = sandbox
    fr, d, rows = _sealed_look(tmp)
    called = []
    monkeypatch.setattr(S, "load_labels", lambda *a: called.append(1))

    def boom(*a, **k):
        raise TL.LookError("refused")

    monkeypatch.setattr(TL if target == "TL" else S, name, boom)
    with pytest.raises(TL.LookError):
        S.cmd_score(SimpleNamespace(), None, None)                     # N16b, M11b, M10b
    assert not called and not (TL.look_dir() / "SCORING.lock").exists()


def test_check_closure_compares_the_hash(monkeypatch):
    monkeypatch.setattr(S, "code_closure", lambda: {"a.py": "1"})
    S.check_closure({"code_sha256": S.closure_sha({"a.py": "1"})})
    with pytest.raises(TL.LookError):
        S.check_closure({"code_sha256": S.closure_sha({"a.py": "2"})})


def test_code_closure_holds_every_runtime_module():
    """M11c: the modules the look imports at run time are in the closure (real repository, no sandbox)."""
    import importlib

    code = S.code_closure()
    for m in S.RUNTIME_MODULES:
        f = Path(importlib.import_module(m).__file__).resolve().relative_to(REPO.resolve())
        assert str(f) in code, m


def test_main_verifies_the_freezes_own_pin(monkeypatch):
    """N13: predict and score verify the FREEZE's code-pin entry, not the newest pin."""
    monkeypatch.setattr(S.stamp, "require_stamp", lambda *a, **k: None)
    monkeypatch.setattr(TL, "load_frozen", lambda: {"code_pin": "pin.json", "code_pin_sha256": "x"})

    class Seen(Exception):
        pass

    def seen(fr):
        raise Seen

    monkeypatch.setattr(S, "check_frozen_pin", seen)
    for cmd in ("predict", "score"):
        with pytest.raises(Seen):
            S.main([cmd])


def test_check_frozen_pin_refuses_a_changed_entry(tmp_path, monkeypatch):
    pin = tmp_path / "docs" / "preregistration" / "pin.json"
    pin.parent.mkdir(parents=True)
    pin.write_text("{}")
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    with pytest.raises(TL.LookError):
        S.check_frozen_pin({"code_pin": "pin.json", "code_pin_sha256": "0" * 64})


def test_post_claim_validation_identity(monkeypatch, tmp_path):
    """M6f: after the claim, the refits' validation share is checked bit for bit; if it is not identical, the stamped
    tolerance decides, and a failure stops the look (the post-claim models then differ from the validated ones)."""
    nest = {"national_val": pd.DataFrame({"secchi": [1.0, 2.0]}), "val_p2": pd.DataFrame({"secchi": [3.0]}),
            "look": pd.DataFrame({t: [0.0] for t in S.L.TARGETS})}
    pre = {"tab": {"S1": {"secchi": np.array([1.0, 2.0, 3.0])}}, "nest": nest, "n_val": {"national_val": 2, "val_p2": 1}}
    same = {"tab": {"S1": {"secchi": np.array([1.0, 2.0, 3.0, 9.0])}}, "nest": nest, "n_val": pre["n_val"]}
    diff = {"tab": {"S1": {"secchi": np.array([1.0, 2.5, 3.0, 9.0])}}, "nest": nest, "n_val": pre["n_val"]}
    assert S.validation_identity(pre, same) == [] and S.validation_identity(pre, diff) == ["S1/secchi"]
    monkeypatch.setattr(S.AS, "load_model", lambda: (None, "sha"))
    monkeypatch.setattr(S.T, "predict_parity", lambda m, X: pd.DataFrame({t: np.zeros(len(X)) for t in S.L.TARGETS}))
    monkeypatch.setattr(S.FT, "build_tensors", lambda *a, **k: None)
    monkeypatch.setattr(S, "network_pass", lambda *a, **k: {})
    monkeypatch.setattr(S, "read_registry", lambda: [])
    rows = pd.DataFrame({"uid": ["u1"]}).assign(**{c: np.nan for c in S.RW.Y_COLS})
    feats = {"X": pd.DataFrame({"a": [0.0]}), "cyfi": None, "sc": None}
    monkeypatch.setattr(S, "refit_pass", lambda *a, **k: diff)
    monkeypatch.setattr(S, "reproduction", lambda base, fit, reg: {"check": {"pass": False, "problems": ["S1"]}})
    with pytest.raises(TL.LookError, match="tolerance"):
        S.predict_rows(None, {}, pre, rows, None, feats, tmp_path / "a", "cpu", print)
    monkeypatch.setattr(S, "reproduction", lambda base, fit, reg: {"check": {"pass": True, "problems": []}})
    info = S.predict_rows(None, {}, pre, rows, None, feats, tmp_path / "b", "cpu", print)
    assert info["post_claim"]["identical"] is False and info["post_claim"]["non_identical_cells"] == ["S1/secchi"]
    monkeypatch.setattr(S, "refit_pass", lambda *a, **k: same)
    info = S.predict_rows(None, {}, pre, rows, None, feats, tmp_path / "c", "cpu", print)
    assert info["post_claim"]["identical"] is True


def test_one_lightgbm_fit_per_model():
    """Pin 21: inside the look's process a second fit of the same LightGBM model on the same data is the first fit."""
    import lightgbm as lgb

    cache = S.memoize_lightgbm()
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(200, 4)), rng.normal(size=200)
    n0 = len(cache)
    m1 = lgb.LGBMRegressor(n_estimators=20, random_state=0, verbose=-1).fit(X, y)
    m2 = lgb.LGBMRegressor(n_estimators=20, random_state=0, verbose=-1).fit(X, y)
    assert len(cache) == n0 + 1 and m2.booster_ is m1.booster_
    assert np.array_equal(m1.predict(X), m2.predict(X))
    lgb.LGBMRegressor(n_estimators=20, random_state=1, verbose=-1).fit(X, y)
    assert len(cache) == n0 + 2                                          # other parameters: a new fit


def test_s9_target_list_is_checked(monkeypatch):
    """N17: the S9 target list must equal the registered one."""
    tr = pd.DataFrame({"role": ["train"], "uid": ["u"]})
    monkeypatch.setattr(S.RW, "train_rows", lambda: tr)
    monkeypatch.setattr(S.H, "feature_store", lambda *a, **k: {})
    monkeypatch.setattr(S, "training_teacher", lambda t: (None, {}))
    monkeypatch.setattr(S.T, "aft_targets", lambda t: {"secchi": 50, "tss": 50})
    with pytest.raises(TL.LookError, match="S9"):
        S.base_inputs(SimpleNamespace(RT=SimpleNamespace(RUN_DIR=None)))


def test_paired_comparisons_use_the_lake_population_for_secchi_and_chla():
    """M20c: a river row cannot move a Secchi or chl-a comparison."""
    rows = _rows().assign(role="test_tf25")
    lake = (rows["site_class"] == "lake_reservoir").to_numpy()
    y = np.full(len(rows), 0.5)
    rows = rows.assign(**{c: y for c in S.RW.Y_COLS})
    base = pd.DataFrame({"uid": rows["uid"], **{f"p_{t}": y for t in TARGETS}})
    worse = base.copy()
    worse.loc[~lake, [f"p_{t}" for t in TARGETS]] = 3.0                    # river rows only
    preds = {"r3dec_cf_int8_seed0": worse, "S5_gbm_ctx": base}
    out = S.comparisons(rows, preds, "test_tf25", [], "r3dec_cf_int8_seed0")
    sec = out["carrier_fixed|r3dec_cf_int8_seed0|S5_gbm_ctx|secchi"]
    assert sec["n2"]["n"] == int(lake.sum()) and sec["a2"]["diff"] == 0.0


def test_every_seed_direction_for_chla():
    """N20: balanced accuracy is better when higher."""
    per = {s: {"metric_target": "chla", "row_weighted": {"diff": 0.05}} for s in range(3)}
    from sentinel.models.litev2 import tf25_stats as ST
    assert ST.every_seed(per, "row_weighted")["every_seed_better"] is True
    per_bad = {s: {"metric_target": "chla", "row_weighted": {"diff": -0.05}} for s in range(3)}
    assert ST.every_seed(per_bad, "row_weighted")["every_seed_better"] is False


def test_score_records_a_keyboard_interrupt_after_the_lock(sandbox, monkeypatch):
    """N6b: scoring catches BaseException, not only Exception."""
    tmp, reg = sandbox
    fr, d, rows = _sealed_look(tmp)

    def interrupt(*a):
        raise KeyboardInterrupt

    monkeypatch.setattr(S, "load_labels", interrupt)
    monkeypatch.setattr(TL, "look_pairs", lambda r: pd.DataFrame())
    with pytest.raises(KeyboardInterrupt):
        S.cmd_score(SimpleNamespace(), None, None)
    assert (TL.look_dir() / "SCORE_FAILED.json").exists()


# --------------------------------------------------------------------------- R1: signals during protected writes
CHILD2 = r"""
import contextlib, json, sys, time
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, {repo!r})
import importlib.util
spec = importlib.util.spec_from_file_location("s", {script!r}); S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
TL = S.TL
import numpy as np, pandas as pd
from sentinel.core import paths
import sentinel.core.registry as REG
mode = {mode!r}
tmp = Path({tmp!r}); reg = tmp / "results" / "registry.jsonl"
paths.REPO_ROOT = tmp
TL.look_dir = lambda: tmp / "look"
TL.FREEZE_FILE = tmp / "docs" / "preregistration" / "FREEZE_lite_tf25.json"
SLOW = {{"claim": TL.CLAIM_EXP, "seal": TL.SEALED_EXP, "lock": TL.SCORE_STARTED_EXP, "register": TL.SCORE_EXP}}[mode]
state = {{"slowed": False}}
def slow_log(**kw):
    if kw.get("experiment") == SLOW and not state["slowed"] and Path(tmp / "go").exists():
        state["slowed"] = True
        print("WRITING", flush=True)
        time.sleep(4)
    with reg.open("a") as fh:
        fh.write(json.dumps({{"id": "c", **kw}}, default=str) + "\n")
    return {{"id": "c"}}
REG.log_result = slow_log
S.log_result = slow_log
for n in ("require_authorisation", "verify_environment", "verify_pins", "precheck"):
    setattr(TL, n, lambda *a, **k: {{}})
TL.look_rows = lambda: None
S.check_closure = lambda fr: None
S.frozen_scripts = lambda: None
S.base_inputs = lambda fs: {{}}
S.refit_pass = lambda *a: {{}}
S.reproduction = lambda *a: {{"check": {{"pass": True}}}}
S.read_registry = lambda: []
@contextlib.contextmanager
def fake_run(*a, **k):
    yield SimpleNamespace(note=lambda *x, **y: None, metric=lambda *x, **y: None)
S.R.training_run = fake_run
cols = list(S.RW.Y_COLS) + list(S.RW.CENS_COLS) + list(S.RW.LIM_COLS)
rows = pd.DataFrame({{"uid": ["u1"], **{{c: [np.nan] for c in cols}}}})
def inputs(fr):
    return rows, None, {{"table": pd.DataFrame({{"uid": ["u1"]}})}}
def predict_rows(fs, base, pre, rows_, chips, feats, out, device, log):
    pd.DataFrame({{"uid": ["u1"], "p_secchi": [0.1]}}).to_parquet(out / "m.parquet", index=False)
    return {{}}
S.load_look_inputs = inputs
S.predict_rows = predict_rows
if mode in ("claim", "seal"):
    (tmp / "go").write_text("1")
    S.cmd_predict(SimpleNamespace(), None, None)
else:
    S.cmd_predict(SimpleNamespace(), None, None)                    # a sealed look, written fast
    planned = [dict(workstream="lite", experiment=TL.SCORE_EXP, model=f"m{{i}}", metric="mdsa", value=1.0,
                    split="tf25:test_tf25", n=1, target="secchi", extra={{}}) for i in range(5)]
    S.score_core = lambda *a, **k: {{"planned": planned, "n_rows": 5, "skipped": [], "artefacts_sha256": {{}}}}
    (tmp / "go").write_text("1")
    print("SCORING", flush=True)
    S.cmd_score(SimpleNamespace(), None, None)
"""


def _child(tmp_path, mode):
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "registry.jsonl").write_text("")
    (tmp_path / "look").mkdir()
    f = tmp_path / "docs" / "preregistration" / "FREEZE_lite_tf25.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps({"status": "FROZEN", "candidate": False, "candidate_sha256": "c", "code_sha256": "k",
                             "files_sha256": {"p": "0"}, "environment": {"x": 1}, "code_pin": "pin.json",
                             "code_pin_sha256": "s", "selection_entry23_s23_9": {"counted_arms": []},
                             "carrier": {"name": "c"}}))
    child = tmp_path / "child.py"
    child.write_text(CHILD2.format(repo=str(REPO), script=str(SCRIPT), tmp=str(tmp_path), mode=mode))
    env = {**os.environ, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
           "NUMEXPR_NUM_THREADS": "4", "CUDA_VISIBLE_DEVICES": ""}
    p = subprocess.Popen([sys.executable, "-B", str(child)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, env=env, cwd=str(tmp_path))
    t0, line = time.time(), ""
    while time.time() - t0 < 240:
        line = p.stdout.readline()
        if "WRITING" in line or p.poll() is not None:
            break
    assert "WRITING" in line, p.stderr.read()[-3000:]
    p.send_signal(signal.SIGTERM)
    p.wait(timeout=120)
    return [json.loads(x) for x in (tmp_path / "results" / "registry.jsonl").read_text().splitlines()]


def test_sigterm_during_the_claim_row_still_leaves_claim_and_abort_records(tmp_path):
    """R1 (fails on pin 18): the claim row completes, and the abort record follows."""
    rows = _child(tmp_path, "claim")
    exps = [r["experiment"] for r in rows]
    assert TL.CLAIM_EXP in exps and TL.ABORT_EXP in exps and (tmp_path / "look" / "ABORTED.json").exists()


def test_sigterm_during_the_seal_row_completes_the_seal(tmp_path):
    """N22: the seal completes; no abort record contradicts it."""
    rows = _child(tmp_path, "seal")
    exps = [r["experiment"] for r in rows]
    assert TL.SEALED_EXP in exps and TL.ABORT_EXP not in exps and not (tmp_path / "look" / "ABORTED.json").exists()


def test_sigterm_during_the_score_started_row_leaves_a_failure_record(tmp_path):
    """R1: the lock is taken inside the recording try."""
    rows = _child(tmp_path, "lock")
    exps = [r["experiment"] for r in rows]
    assert TL.SCORE_STARTED_EXP in exps and TL.SCORE_FAILED_EXP in exps
    assert (tmp_path / "look" / "SCORE_FAILED.json").exists()


def test_sigterm_during_registration_writes_every_row_and_scored(tmp_path):
    """N23: registration and SCORED.json are one protected section."""
    rows = _child(tmp_path, "register")
    assert sum(r["experiment"] == TL.SCORE_EXP for r in rows) == 5
    assert (tmp_path / "look" / "SCORED.json").exists() and TL.SCORE_FAILED_EXP not in [r["experiment"] for r in rows]


def test_a_refused_claim_writes_no_abort_record(sandbox, monkeypatch):
    """R1: the abort record is written only if THIS process wrote the claim marker."""
    tmp, reg = sandbox
    _predict_stubs(monkeypatch, tmp)
    with reg.open("a") as fh:
        fh.write(json.dumps({"id": "z", "experiment": TL.CLAIM_EXP, "extra": {}}) + "\n")    # claimed elsewhere
    with pytest.raises(TL.LookError):
        S.cmd_predict(SimpleNamespace(), None, None)
    assert not (TL.look_dir() / "ABORTED.json").exists()
    assert not any(r["experiment"] == TL.ABORT_EXP for r in _registry(reg))


def test_another_processes_scoring_lock_is_not_marked_failed_by_us(sandbox, monkeypatch):
    """R1: a scoring failure is recorded only if THIS process holds the lock."""
    tmp, reg = sandbox
    fr, d, rows = _sealed_look(tmp)
    monkeypatch.setattr(TL, "check_sealed", lambda fr_: d)
    (TL.look_dir() / "SCORING.lock").write_text(json.dumps({"pid": os.getpid() + 1, "host": "elsewhere",
                                                            "freeze_sha256": fr["_sha256"]}))
    with pytest.raises(TL.LookError):
        S.cmd_score(SimpleNamespace(), None, None)
    assert not (TL.look_dir() / "SCORE_FAILED.json").exists()


def test_predict_makes_one_fit_per_model_before_the_refits(sandbox, monkeypatch):
    """Pin 21: the fit cache is installed before the pre-claim refits, so the post-claim refits reuse them."""
    tmp, reg = sandbox
    order = []
    _predict_stubs(monkeypatch, tmp, rep_pass=False)
    monkeypatch.setattr(S, "memoize_lightgbm", lambda: order.append("memo"))
    monkeypatch.setattr(S, "refit_pass", lambda *a, **k: order.append("refit") or {})
    with pytest.raises(SystemExit):
        S.cmd_predict(SimpleNamespace(), None, None)
    assert order[:2] == ["memo", "refit"]
