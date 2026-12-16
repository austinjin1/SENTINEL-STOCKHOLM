# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Addendum_25 (M5-F round 3): the four defects the lead ruled on at the GPU boundary (row `932b1be59c03` and its
erratum `4b04d6abeb86`) — D-ARITY, D-TABLE-SEED, D-PLANREF and D-CKSTUB.

Every test here fails on the addendum_24 bytes of `scripts/eval/bioassess_f_fdev.py`
(`ece1f538b74ad8d1542664ea26c34d47069358e9c6059203481cf9d3b7316fdc`) and of
`tests/test_bioassess_r3_a22.py` (`b11d42fefdd9904600de95864733d90f8b739e5d7907893ced9a9f0f98f70954`).

Two rules from the backlog are applied deliberately:

* rule 4, "a test that executes a line is not a test that checks it": the `_fit_unit` stub below declares the real
  fifteen parameters instead of `*a, **k`, because a `*a` stub accepts the fourteen-argument call that IS the defect
  and the test would pass over it;
* rule 8, "patch where the value is built": the table test asserts on the kwargs the runner hands `log_result`, which
  is where the row's seed is built, not on a re-implementation of the row.

Synthetic data only; the runner fixture sandboxes the registry and the run log."""
from __future__ import annotations

import ast
import inspect
import json
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "scripts/eval"
sys.path.insert(0, str(ROOT / "tests"))

from test_bioassess_f_fdev_runner import R, _designs, _label, _split  # noqa: E402,F401

T1, T2 = "ph__pm30d", "log10_cond25_us_cm__pm30d"
UNITS8 = ("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8")
FIT_UNIT_PARAMS = ("a", "run", "D", "cfg", "name", "g", "guard_track", "guard_g", "primary", "cols", "ck", "device",
                   "sha", "seed", "deadline")


def _ns(**kw):
    base = dict(track="F-A", models="", targets="", units="", threads=1, max_minutes=60.0, codepin_sha="f" * 64,
                seed=0, candidates=False, log_registry=False, recipe="", time_only=0, cpu=True, chunk_epochs=1,
                phase="combos", form="inputs")
    return types.SimpleNamespace(**{**base, **kw})


def _labelled(R, tmp_path):
    _, D = _designs(R)
    return _label(R, D, _split(tmp_path / "split.json", units=UNITS8))


def _recorder(seen):
    """A `_fit_unit` stub with the REAL parameter list, so a call of the wrong arity raises instead of being absorbed."""

    def _fit_unit(a, run, D, cfg, name, g, guard_track, guard_g, primary, cols, ck, device, sha, seed, deadline):
        seen.append(dict(name=name, g=g, ck=ck, device=device, sha=sha, seed=seed, deadline=deadline,
                         guard_track=guard_track, guard_g=guard_g))
        return 0

    return _fit_unit


# ------------------------------------------------------------------------------------------------ D-ARITY
def test_a25_d_arity_the_time_only_branch_calls_fit_unit_with_a_seed_and_a_deadline(R, monkeypatch, tmp_path):
    """Ruling item 1. a22 added `seed` to `_fit_unit` and updated the fit call site but not the timing one, so the
    `--time-only` branch passed fourteen positional arguments to a fifteen-parameter function: `deadline` landed in
    the `seed` slot and `deadline` was absent. It is masked in production by the `already logged` continue, and
    would raise TypeError on the first newly timed configuration. This test takes the branch."""
    from sentinel.models.bioassess import bioset_ma as MA

    seen: list = []
    monkeypatch.setattr(R, "load_design", lambda k: (types.SimpleNamespace(samples=pd.DataFrame()), "labelled"))
    monkeypatch.setattr(R, "ma_primary", lambda name, track: [T1])
    monkeypatch.setattr(R, "paths_split", lambda: tmp_path / "nope.json")
    monkeypatch.setattr(MA, "recipe", lambda name, **over: {"modalities": ("invertebrate",), "inner_val_frac": 0.15,
                                                            "inner_block_km": 50.0, **over})
    monkeypatch.setattr(R, "_predict_unit", lambda *a, **k: None)
    monkeypatch.setattr(R, "TrainingRun", _TrainingRunStub)
    monkeypatch.setattr(R, "_fit_unit", _recorder(seen))

    assert R.stage_ma(_ns(track="F-Z", recipe="ma_zs", time_only=3, seed=0)) == 0

    assert len(seen) == 1, seen
    call = seen[0]
    assert call["g"] == "uk_timing"                       # §9.1: the timing run is on the UK rows
    assert call["seed"] == 0, "a --time-only run is a seed-0 timing run (§9.1)"
    assert isinstance(call["deadline"], float), "deadline must reach the deadline slot, not the seed slot"
    assert call["ck"] is None and call["device"] == "cpu"
    assert call["guard_track"] == "F-Z" and call["guard_g"] is None


def test_a25_d_arity_every_fit_unit_call_site_binds_to_the_signature(R):
    """The defect was ONE call site of two going stale. This binds EVERY `_fit_unit(...)` call in the runner against
    the real signature, so a later parameter addition cannot leave another site behind (the a22 fault's own shape)."""
    sig = inspect.signature(R._fit_unit)
    assert tuple(sig.parameters) == FIT_UNIT_PARAMS, sig

    tree = ast.parse((EV / "bioassess_f_fdev.py").read_text())
    calls = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_fit_unit"]
    assert len(calls) >= 2, "expected the fit call site and the timing call site"
    for c in calls:
        assert not any(isinstance(x, ast.Starred) for x in c.args), f"line {c.lineno}: star-args defeat this check"
        kw = {k.arg for k in c.keywords if k.arg}
        sig.bind(*["_"] * len(c.args), **dict.fromkeys(kw, "_"))   # raises TypeError on a wrong-arity call site


# ------------------------------------------------------------------------------------------------ D-TABLE-SEED
def test_a25_d_table_seed_the_row_carries_the_seed_that_was_read_and_the_note_states_none(R, tmp_path):
    """Ruling item 2, the HARD GATE. The row's `config.seed` was the literal 0 while `--seed` is a global argument.
    It asserts the row's seed equals `--seed` and that the note carries no seed literal, so the seed is stated in
    exactly one place — the field that means it."""
    Dl = _labelled(R, tmp_path)
    S = Dl.samples
    te = R.scored_rows(S)
    for g in R.units_of(S):
        te_g = R.F.test_ids(S, g, "dev")
        for m in ("pool_mean", "wapls2"):
            pd.DataFrame({T1: 0.1, T2: 0.2}, index=te_g).to_parquet(R.pred_file("F-A", m, g))
    assert len(te) > 0

    R._rows.clear()
    assert R.stage_table(_ns(track="F-A", log_registry=True, seed=0)) == 0
    rows = [r for r in R._rows if r.get("metric") in ("r2", "r2_anomaly")]
    assert rows, "the --log-registry branch wrote no row"
    for r in rows:
        assert r["config"]["seed"] == 0, r["config"]
        assert r["config"]["track"] == "F-A", r["config"]
        # The note must not restate the seed: D-PLANREF is exactly what a seed-in-prose does.
        assert "seed" not in r["notes"].lower(), r["notes"]


def test_a25_d_table_seed_a_replicate_seed_is_refused_because_table_reads_seed0_only(R, tmp_path):
    """`table` has no seed-aware read path: `load_references` -> `stored_targets` -> `_unit_frames` take the default
    `seed=0`, so the stage scores `pred/<track>/<model>/seed0` whatever `--seed` says. The hardcoded 0 was therefore
    TRUE of the data and `--seed` was silently inert. A non-zero seed must be refused loudly rather than attached as
    a label to seed-0 scores (the a22 `predict_unit` remedy, applied here)."""
    _labelled(R, tmp_path)
    for seed in (1, 2):
        with pytest.raises(SystemExit, match="seed-0 predictions only"):
            R.stage_table(_ns(track="F-A", log_registry=True, seed=seed))


def test_a25_d_table_seed_the_read_path_really_defaults_to_seed_zero(R, tmp_path):
    """The premise of the refusal above, asserted by execution rather than by reading: predictions stored under
    seed 1 are NOT picked up by the table's loader, and those under seed 0 are."""
    Dl = _labelled(R, tmp_path)
    S = Dl.samples
    units, targets = R.units_of(S), [T1, T2]
    for g in units:                                       # store ONLY at seed 1
        te_g = R.F.test_ids(S, g, "dev")
        pd.DataFrame({T1: 0.1, T2: 0.2}, index=te_g).to_parquet(R.pred_file("F-A", "pool_mean", g, 1))
    assert R.stored("F-A", "pool_mean", units, targets, 1) is not None
    assert R.stored("F-A", "pool_mean", units, targets) is None, "seed 0 must be the default of the read path"
    assert R.stored_targets("F-A", "pool_mean", units, targets) is None


# ------------------------------------------------------------------------------------------------ D-PLANREF
def test_a25_d_planref_the_plan_string_states_no_seed(R):
    """Ruling item 3 with erratum 4b04d6abeb86. `PLAN` is passed as `plan_ref` by every `TrainingRun` in the runner,
    so a seed literal inside it is attached to every replicate row whatever that row's seed. The rows already
    written are disclosed, not rewritten; this pins the string for rows written from now on."""
    assert "seed" not in R.PLAN.lower(), R.PLAN
    assert "French development design" in R.PLAN             # the pointer itself is unchanged

    tree = ast.parse((EV / "bioassess_f_fdev.py").read_text())
    refs = [k.value for n in ast.walk(tree) if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name) and n.func.id == "TrainingRun"
            for k in n.keywords if k.arg == "plan_ref"]
    assert refs, "no TrainingRun passes plan_ref"
    for v in refs:                                           # every one is the PLAN constant, never a literal
        assert isinstance(v, ast.Name) and v.id == "PLAN", ast.dump(v)


# ------------------------------------------------------------------------------------------------ D-CKSTUB
def test_a25_d_ckstub_the_checkpoint_is_argument_ten_and_a_stub_writes_it_not_cpu(R, monkeypatch, tmp_path):
    """Ruling item 4. The a22 stub wrote `Path(a[11])`, which is `device` — the string "cpu" — so it created a file
    named `cpu` in the cwd and never touched the checkpoint. This pins the index the stub depends on AND shows, by
    execution, that writing a[10] lands inside the seed's checkpoint tree and leaves no `cpu` behind."""
    from sentinel.models.bioassess import bioset_ma as MA

    assert FIT_UNIT_PARAMS.index("ck") == 10 and FIT_UNIT_PARAMS.index("device") == 11
    assert tuple(inspect.signature(R._fit_unit).parameters) == FIT_UNIT_PARAMS

    monkeypatch.chdir(tmp_path)                           # so stray cwd debris is visible and harmless
    monkeypatch.setattr(R, "load_design", lambda k: (types.SimpleNamespace(samples=pd.DataFrame()), "labelled"))
    monkeypatch.setattr(R, "units_of", lambda S: ["G1"])
    monkeypatch.setattr(R, "ma_primary", lambda name, track: [T1])
    monkeypatch.setattr(R, "paths_split", lambda: tmp_path / "nope.json")
    monkeypatch.setattr(MA, "recipe", lambda name, **over: {"modalities": ("invertebrate",), "inner_val_frac": 0.15,
                                                            "inner_block_km": 50.0})
    monkeypatch.setattr(R, "_predict_unit", lambda *a, **k: None)
    monkeypatch.setattr(R, "TrainingRun", _TrainingRunStub)
    monkeypatch.setattr(R, "_fit_unit", lambda *a, **k: Path(a[10]).write_text("ck") and 0 or 0)

    assert R.stage_ma(_ns(track="F-A", recipe="ma_full", seed=1, chunk_epochs=1)) == 0

    ck = R.OUT / "ckpt" / "F-A" / "ma_full" / "seed1" / "G1.pt"
    assert ck.is_file() and ck.read_text() == "ck", "a[10] must be the checkpoint path"
    assert not (tmp_path / "cpu").exists(), "a[11] is `device` == 'cpu'; writing it creates cwd debris"


def test_a25_d_ckstub_the_a22_suite_leaves_no_cpu_file_in_the_cwd(tmp_path):
    """The DISCRIMINATING test for D-CKSTUB: the test above pins the mechanism and passes on both trees, so it
    proves nothing about the a22 stub (backlog rule 9). This runs the a22 test that holds the stub, in a clean cwd,
    and asserts the observable consequence: with `a[11]` a file named `cpu` is created beside the runner; with
    `a[10]` the checkpoint is written inside tmp_path and the cwd stays clean."""
    import subprocess

    target = f"{ROOT / 'tests/test_bioassess_r3_a22.py'}::test_a22_a_replicate_ma_registry_row_reports_its_own_seed"
    p = subprocess.run([sys.executable, "-B", "-m", "pytest", target, "-p", "no:cacheprovider", "-q", "-W", "ignore"],
                       cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-2000:]
    stray = sorted(q.name for q in tmp_path.iterdir() if q.is_file())
    assert "cpu" not in stray, (f"the a22 stub wrote Path(a[11]) == Path('cpu') into the cwd instead of the "
                                f"checkpoint a[10]; files left behind: {stray}")


class _TrainingRunStub:
    """Records the config and plan_ref the runner hands TrainingRun."""

    seen: list = []

    def __init__(self, *a, **kw):
        type(self).seen.append({"experiment": a[1] if len(a) > 1 else kw.get("experiment"),
                                "config": kw.get("config"), "plan_ref": kw.get("plan_ref")})

    def __enter__(self):
        return types.SimpleNamespace(metric=lambda *a, **k: None, note=lambda *a, **k: None)

    def __exit__(self, *a):
        return False
