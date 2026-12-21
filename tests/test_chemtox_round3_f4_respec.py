"""F4 re-specified: the parity gate, tested against what the program DOES.

Lead determination ``docs/preregistration/chemtox_round3_lead_determination_f4_parity_20261216.md``
(stamp row ``aa9f4ebced91``) re-opened F4 and ruled, clause 16:

    *The proof test is replaced by a behavioural one — the gate's call recorded against an
    instrumented fit, or an AST walk of the production loop. **No further textual proof of wiring
    is accepted in this project**, in any workstream.*

So there is no ``src.index(...)`` in this file, and no ``"PAR.parity_gate(" in src``. Wiring is
established two ways: an **AST walk** of each runner's production loop, which knows the difference
between the loop and the ``--smoke`` block, and an **instrumented run of ``main()``** whose fits
are stubbed recorders, which knows the difference between the source and the execution.

Every test here fails on the pre-determination code. The mutant the determination names —
``MUT-F4-E2``, the production gate moved after the fit *and* the score, which survived all 59
tests — is killed by :func:`test_the_gate_precedes_every_fit_in_the_production_loop_by_AST` and by
:func:`test_an_instrumented_run_of_main_gates_EVERY_fold_before_fitting_it`. Deleting the realised-usage
grouping is killed by
:func:`test_the_realised_usage_key_puts_A2_A3_A4_in_one_bound_group_unforced`.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentinel.models.chemtox import arch_v2_arms as ARMS
from sentinel.models.chemtox import ladder_data as LD
from sentinel.models.chemtox import parity as PAR
from sentinel.models.chemtox.arch_v2_harness import ParityBlock

REPO = Path(__file__).resolve().parents[1]
P1X = REPO / "scripts/train/chemtox_round3_p1x.py"
MMOE2 = REPO / "scripts/train/chemtox_mmoe2.py"

#: the production arm list and the published-form set, as the runner declares them
ARM_LIST = ("p1_ladder_A3", "p1_ladder_A0", "p1_ladder_A1", "p1_ladder_A2", "p1_ladder_A4",
            "trident2_reimpl")
PUBLISHED_FORM = {"trident2_reimpl"}

#: every call that consumes a fold's training rows for real. The gate must precede all of them.
FIT_CALLS = {"L.fit_ladder", "L.prepare_ladder", "T2.fit_trident2", "M2.fit_mmoe2",
             "L.predict_ladder", "T2.predict_trident2", "M2.predict_mmoe2", "score_exact_only"}
GATE_CALLS = {"PAR.parity_gate"}


# ============================================================ a frame the whole ladder accepts

def _frame(n: int = 120, seed: int = 0, *, ids=None) -> pd.DataFrame:
    """Rows that produce exact observations, bound-only observations and collapsing brackets."""
    rng = np.random.default_rng(seed)
    ep = rng.choice(["LC50", "NOEC", "LOEC", "EC10"], size=n, p=[0.3, 0.3, 0.3, 0.1])
    cens = rng.random(n) < 0.1
    return pd.DataFrame({
        "result_id": [str(i) for i in (ids if ids is not None else range(n))],
        "test_cas": ["c"] * n, "latin_name": ["a"] * n, "duration_h": [96.0] * n,
        "endpoint_norm": ep, "effect_norm": ["MOR"] * n, "measurement_norm": ["m"] * n,
        "conc1_type_norm": ["A"] * n, "test_id": [f"T{i // 2}" for i in range(n)],
        "censored": cens, "censor_kind": np.where(cens, "right", None),
        "log10_conc_mol_L": rng.normal(-5.0, 1.0, n),
        "genus": ["g"] * n, "class": ["k"] * n, "family": ["f"] * n,
        "reference_number": ["r"] * n, "chem_smiles": ["CCO"] * n, "chem_inchikey": ["K"] * n,
        "holdout_unit": list(range(n))})


def _plans(frame: pd.DataFrame, arms=ARM_LIST) -> list:
    blk = ParityBlock().fit(frame)
    return [PAR.plan_arm(a, frame, blk, emb_columns=[], row_cap=None,
                         published_form=(a in PUBLISHED_FORM)) for a in arms]


# ============================================================ the AST walk of the production loop

def _dotted(node: ast.AST) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def _function(path: Path, name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{path.name} has no function {name}()")


def _loop_over(fn: ast.FunctionDef, iterable: str) -> ast.For:
    """The production cell loop: ``for <x> in <iterable>:``. Not the ``--smoke`` block."""
    for node in ast.walk(fn):
        if isinstance(node, ast.For) and _dotted(node.iter) == iterable:
            return node
    raise AssertionError(f"no production loop `for ... in {iterable}:` found")


def _statement_indices(body: list[ast.stmt], wanted: set[str]) -> dict[str, list[int]]:
    """Map each wanted call to the index of the **top-level loop statement** that contains it.

    Statement index inside one loop body is execution order: statement *i* runs before statement
    *j > i* on every iteration that reaches *j* at all. That is a control-flow fact, which a string
    offset into the file is not — the point of determination §5.
    """
    found: dict[str, list[int]] = {}
    for i, stmt in enumerate(body):
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Call):
                name = _dotted(sub.func)
                if name in wanted:
                    found.setdefault(name, []).append(i)
    return found


@pytest.mark.parametrize("path,loop_iter", [(P1X, "cells"), (MMOE2, "cells")])
def test_the_gate_precedes_every_fit_in_the_production_loop_by_AST(path, loop_iter):
    """**Kills MUT-F4-E2.** FAILS on the pre-determination code *in the mutated form the
    determination names*: the old proof test compared ``src.index("PAR.parity_gate(")`` with
    ``src.index("fit_ladder(")``, and both first occurrences sat inside ``if args.smoke:``, so it
    passed however the production loop was ordered. This walks the AST, finds the loop over
    ``cells`` — which the smoke block is not in, because it returns before ``cells`` exists — and
    compares the *statement positions* of the gate and of every call that consumes training rows.
    """
    loop = _loop_over(_function(path, "main"), loop_iter)
    gate = _statement_indices(loop.body, GATE_CALLS)
    fits = _statement_indices(loop.body, FIT_CALLS)
    assert gate, f"{path.name}: the production loop over `{loop_iter}` does not call the gate"
    assert fits, f"{path.name}: no fit found in the production loop — the markers are stale"
    first_gate = min(min(v) for v in gate.values())
    for name, idx in sorted(fits.items()):
        assert first_gate < min(idx), (
            f"{path.name}: the parity gate is statement {first_gate} of the production loop and "
            f"{name} is statement {min(idx)} — the gate does not precede it")


def test_the_production_gate_is_not_the_smoke_paths_gate():
    """The old proof was satisfied by the ``--smoke`` call alone. Assert both exist and are
    distinct statements, so deleting the production one cannot be masked by the smoke one."""
    fn = _function(P1X, "main")
    smoke_lines: set[int] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.If) and "smoke" in ast.dump(node.test):
            for sub in node.body:
                for inner in ast.walk(sub):
                    if hasattr(inner, "lineno"):
                        smoke_lines.add(inner.lineno)
    gate_lines = {n.lineno for n in ast.walk(fn)
                  if isinstance(n, ast.Call) and _dotted(n.func) in GATE_CALLS}
    assert gate_lines & smoke_lines, "the smoke path no longer runs the gate"
    assert gate_lines - smoke_lines, (
        "every parity_gate call in main() is inside the `if args.smoke:` block — the production "
        "loop does not run the gate (determination §5)")


# ============================================================ the instrumented run of main()

class _Recorder:
    def __init__(self):
        self.events: list[tuple] = []

    def add(self, *ev):
        self.events.append(ev)


class _FakeRun:
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def note(self, *a, **k):
        pass

    def metric(self, *a, **k):
        pass


def _load_runner():
    spec = importlib.util.spec_from_file_location("p1x_under_test", P1X)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_an_instrumented_run_of_main_gates_EVERY_fold_before_fitting_it(monkeypatch, tmp_path):
    """**Kills MUT-F4-E2 and MUT-F4-E3 behaviourally.** Runs the production loop of ``main()`` with
    every fit replaced by a recorder and asserts, **per fold**, that nothing consumed that fold's
    rows before that fold's own gate call. No fit runs, no registry row is written: ``registry`` is
    replaced wholesale so no code path in the runner can reach the real file.

    **Rewritten for review finding N1** (``chemtox_addendum07_f4_respec_review_20261221.md``). The
    first version named per-fold ordering and then asserted only ``assert gated`` — true once *any*
    fold had been gated. The reviewer planted a mutant that gates only the first fold; it SURVIVED
    86 of 86, at a cost of 1 gate, 18 fits and 12 development rows written for never-gated folds
    with the suite green. **That is the defect class of the textual test this file replaced**: a
    check that passes on an instance when the claim is about every instance. The recorder now
    carries the fold on fit and score events — recovered from the frame each stub is handed, so the
    runner is not asked to declare it — and every one of them must name an already-gated fold.
    """
    mod = _load_runner()
    rec = _Recorder()
    frame = _frame(150)

    # Which fold a stub was handed, recovered from the rows themselves. The runner never tells a
    # fit which fold it is on, so the test must not take its word for it either.
    folds = mod.folds_for(frame, "T7x")
    by_train = {frozenset(frame[f["train"]]["result_id"].astype(str)): f["name"] for f in folds}
    by_val = {frozenset(frame[f["val"]]["result_id"].astype(str)): f["name"] for f in folds}
    assert len(by_train) == len(by_val) == 3, "the fixture must give three distinguishable folds"

    def fold_of(fr, table):
        return table.get(frozenset(fr["result_id"].astype(str)), "UNKNOWN")

    monkeypatch.setattr(mod, "RUN_ROOT", tmp_path / "runs")
    monkeypatch.setattr(mod, "validate_codepin", lambda sha: {"row_id": "stub", "addendum": "07"})
    monkeypatch.setattr(mod, "load_track", lambda track: (
        frame, frame.iloc[:0], set(), {"track": track, "training_rows": len(frame),
                                       "units_drawn": 0, "excluded_by": "holdout_unit",
                                       "universe": {}}))
    monkeypatch.setattr(mod.LD, "assert_track_isolation", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(mod, "registry", types.SimpleNamespace(
        log_result=lambda **kw: (rec.add("registry", kw.get("model"),
                                         (kw.get("config") or {}).get("fold")),
                                 {"id": "0" * 12})[1]))
    monkeypatch.setattr(mod, "TrainingRun", _FakeRun)

    real_gate = PAR.parity_gate

    def gate(fold_name, plans, *, candidate, say=None):
        rec.add("gate", fold_name)
        return real_gate(fold_name, plans, candidate=candidate, say=say)

    monkeypatch.setattr(mod.PAR, "parity_gate", gate)

    def fitted(n_rows):
        return types.SimpleNamespace(
            epochs_run=1, n_obs=n_rows, n_rows=n_rows, rows=n_rows, rows_by_task={},
            censored_fraction=0.0, interval_report={}, columns=[], fit_seconds=0.0, device="cpu")

    art = (tmp_path / "runs") / "parity_realised_usage_T7x.json"

    def artefact_folds() -> set:
        if not art.is_file():
            return set()
        return set((json.loads(art.read_text()).get("folds") or {}))

    def fit_ladder(train, block, **kw):
        rec.add("fit", f"ladder_{kw.get('mode')}", fold_of(train, by_train), artefact_folds())
        return fitted(len(train))

    def fit_trident2(train, block, **kw):
        rec.add("fit", "trident2", fold_of(train, by_train), artefact_folds())
        return fitted(len(train))

    monkeypatch.setattr(mod.L, "fit_ladder", fit_ladder)
    monkeypatch.setattr(mod.L, "prepare_ladder", lambda *a, **k: object())
    monkeypatch.setattr(mod.L, "predict_ladder",
                        lambda f, va, blk: np.zeros(len(va), dtype=float))
    monkeypatch.setattr(mod.L, "grid", lambda n: [{}])
    monkeypatch.setattr(mod.T2, "fit_trident2", fit_trident2)
    monkeypatch.setattr(mod.T2, "predict_trident2",
                        lambda f, va, blk: np.zeros(len(va), dtype=float))
    monkeypatch.setattr(mod.T2, "grid", lambda n: [{}])

    def score(frame_, pred):
        rec.add("score", None, fold_of(frame_, by_val), artefact_folds())
        return {"micro_rmse_exact": 1.0, "n_exact_scored": 2, "n_rows_in_fold": len(frame_),
                "exact_share": 1.0, "censored_coverage": {}}

    monkeypatch.setattr(mod, "score_exact_only", score)
    monkeypatch.setattr(sys, "argv", ["p1x", "--track", "T7x", "--codepin-sha", "0" * 64,
                                      "--n-configs", "1"])

    assert mod.main() == 0
    kinds = [e[0] for e in rec.events]
    assert "gate" in kinds, "the production loop never called the parity gate"
    assert "fit" in kinds, "the instrumented run fitted nothing — the stubs are not wired"
    assert "registry" in kinds, "no row was written — the run did not reach the end of a cell"

    # ---- N1: EVERY fold, not merely one. Each fit and each score must name a fold that had
    # already been gated when it ran.
    gated: set[str] = set()
    touched: set[str] = set()
    for ev in rec.events:
        if ev[0] == "gate":
            gated.add(ev[1])
        elif ev[0] in ("fit", "score"):
            fold = ev[2]
            assert fold != "UNKNOWN", f"{ev[0]} was handed rows from no known fold: {ev}"
            touched.add(fold)
            assert fold in gated, (
                f"{ev[0]} consumed fold {fold} which had NOT been gated; gated so far "
                f"{sorted(gated)}. Gating one fold does not gate the others (review N1).")
    assert touched == {"F0", "F1", "F2"}, (
        f"the run only touched {sorted(touched)}; a per-fold claim needs every fold exercised")
    assert gated == touched, f"gated {sorted(gated)} but touched {sorted(touched)}"

    # ---- N2: the derived-usage artefact exists and already listed each fold before it was fitted.
    for ev in rec.events:
        if ev[0] in ("fit", "score"):
            assert ev[2] in ev[3], (
                f"{ev[0]} on {ev[2]} ran before the gate's derived-usage artefact listed that "
                f"fold (artefact held {sorted(ev[3])})")
    doc = json.loads(art.read_text())
    assert sorted(doc["folds"]) == ["F0", "F1", "F2"], doc["folds"].keys()
    assert "production run" in doc["provenance"]
    for fname, fold_doc in doc["folds"].items():
        assert sorted(fold_doc["arms"]) == sorted(ARM_LIST), (fname, sorted(fold_doc["arms"]))
        assert fold_doc["assert_parity_checked"], fname
        for arm, a in fold_doc["arms"].items():
            assert a["realised_rows"] > 0 and len(a["realised_row_sha256"]) == 16
            assert a["registry_detail_key"] == (
                "detail.rows" if arm == "trident2_reimpl" else "detail.observations")


# ============================================================ clause 15: realised row usage

def test_plan_arm_derives_each_arms_realised_row_usage_not_a_placeholder():
    """FAILS on the pre-determination ``plan_arm``, which recorded only the offered frame: every
    arm carried the same row ids, so A0's tenth-of-the-rows construction was invisible to it."""
    f = _frame(120)
    plans = {p.arm: p for p in _plans(f)}
    offered = {p.n_rows for p in plans.values()}
    assert offered == {120}, "every arm is OFFERED the same rows — that is what parity binds"
    used = {a: p.n_used for a, p in plans.items()}
    assert used["p1_ladder_A0"] < used["p1_ladder_A3"] < used["p1_ladder_A1"] == 120, used
    assert used["p1_ladder_A2"] == used["p1_ladder_A3"] == used["p1_ladder_A4"], used
    assert used["trident2_reimpl"] not in (used["p1_ladder_A3"], 0), used
    # the usage is a SET of real ids, not a count
    assert plans["p1_ladder_A0"].used_row_ids < plans["p1_ladder_A1"].used_row_ids
    assert plans["p1_ladder_A3"].used_row_ids != plans["p1_ladder_A3"].row_ids


def test_realised_usage_comes_from_the_arms_own_construction_code(monkeypatch):
    """The gate must *call* the construction, not restate it. Break the shared definition and the
    gate's answer must change with it — which is what proves it is reading the same thing."""
    f = _frame(120)
    before = _plans(f, arms=("p1_ladder_A3",))[0].n_used
    monkeypatch.setitem(LD.MODE_SWITCHES, "A3", {"collapse_cells": True, "exact_only": True})
    after = _plans(f, arms=("p1_ladder_A3",))[0].n_used
    assert after < before, (
        "plan_arm did not follow LD.MODE_SWITCHES, so it is restating the construction instead of "
        "calling it (determination clause 15)")


def test_each_arms_realised_columns_are_its_own_not_one_shared_literal():
    """FAILS on the pre-determination code, where every arm's columns came from one
    ``H.feature_columns_for("xgboost_emb", ...)`` call with a LITERAL, so a column diff could not
    populate. A1 carries endpoint one-hots and trident2 carries log10 duration, as their fits do."""
    f = _frame(120)
    plans = {p.arm: p for p in _plans(f)}
    base = plans["p1_ladder_A3"].realised_columns
    assert plans["p1_ladder_A2"].realised_columns == base
    a1 = plans["p1_ladder_A1"].realised_columns
    assert len(a1) > len(base) and any(c.startswith("endpoint") for c in a1), a1[-5:]
    t2 = plans["trident2_reimpl"].realised_columns
    assert "log10_duration_h" in t2, t2[-3:]


def test_a_fold_the_gate_cannot_even_plan_is_refused_not_crashed(monkeypatch, tmp_path):
    """``plan_arm`` now runs each arm's own construction, so it can raise. The production loop must
    turn that into a recorded fold refusal, not an unhandled exception that ends a 1.9 h job."""
    mod = _load_runner()
    rec = _Recorder()
    frame = _frame(150)
    monkeypatch.setattr(mod, "RUN_ROOT", tmp_path / "runs")
    monkeypatch.setattr(mod, "validate_codepin", lambda sha: {"row_id": "stub", "addendum": "07"})
    monkeypatch.setattr(mod, "load_track", lambda track: (
        frame, frame.iloc[:0], set(), {"track": track, "training_rows": len(frame),
                                       "units_drawn": 0, "excluded_by": "holdout_unit",
                                       "universe": {}}))
    monkeypatch.setattr(mod.LD, "assert_track_isolation", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(mod, "registry", types.SimpleNamespace(
        log_result=lambda **kw: (rec.add(kw.get("metric")), {"id": "0" * 12})[1]))
    monkeypatch.setattr(mod, "TrainingRun", _FakeRun)
    monkeypatch.setattr(mod.T2, "grid", lambda n: [{}])
    monkeypatch.setattr(mod.L, "grid", lambda n: [{}])

    def boom(*a, **k):
        raise LD.LadderDataError("the construction refuses this frame")

    monkeypatch.setattr(mod.PAR, "plan_arm", boom)
    monkeypatch.setattr(sys, "argv", ["p1x", "--track", "T7x", "--codepin-sha", "0" * 64,
                                      "--n-configs", "1"])
    assert mod.main() == 0, "an unplannable fold must not end the job"
    assert rec.events and all(e == ("parity_failed",) for e in rec.events), rec.events


def test_the_mmoe_runners_frame_still_plans_without_the_ladder_cell_keys():
    """``chemtox_mmoe2.py`` is unchanged by this work and hands the gate an arch_v2 pool frame that
    carries no ``test_id`` / ``measurement_norm`` / ``conc1_type_norm``. Its realised usage must
    derive from *its own* construction (every offered row), not from the LADDER one, or the gate
    would start raising ``LadderDataError`` in a runner it is only meant to record."""
    lean = _frame(30).drop(columns=["test_id", "measurement_norm", "conc1_type_norm"])
    blk = ParityBlock().fit(lean)
    p = PAR.plan_arm("mmoe", lean, blk, emb_columns=[], published_form=True)
    assert p.n_used == p.n_rows == 30
    assert p.aux_targets == ("chronic",)
    with pytest.raises(LD.LadderDataError):          # the LADDER derivation would have refused it
        PAR.plan_arm("p1_ladder_A3", lean, blk, emb_columns=[])


def test_an_arm_with_no_declared_derivation_is_refused_not_given_a_placeholder():
    f = _frame(40)
    blk = ParityBlock().fit(f)
    with pytest.raises(PAR.ParityError, match="no realised-usage derivation"):
        PAR.plan_arm("some_new_arm", f, blk, emb_columns=[])


# ============================================================ clause 15: the construction key

def test_the_realised_usage_key_puts_A2_A3_A4_in_one_bound_group_unforced():
    """**Kills the mutant that deletes the realised-usage grouping.** The determination's §4
    finding: A2, A3 and A4 fit on identical observation counts in all six folds yet sat in three
    singleton groups, because the key was the declared construction *string*. Nothing in this test
    forces a group — the three arms are planned as the runner plans them.

    FAILS on the pre-determination code: ``target_construction_groups`` held six groups of one and
    ``assert_parity_checked`` was ``[]``, exactly as all 286 live reports recorded.
    """
    rep = PAR.parity_gate("F0", _plans(_frame(120)), candidate="p1_ladder_A3")
    groups = {k: sorted(v) for k, v in rep["realised_usage_groups"].items()}
    big = [v for v in groups.values() if len(v) >= 2]
    assert big == [["p1_ladder_A2", "p1_ladder_A3", "p1_ladder_A4"]], groups
    # the DECLARED construction strings are still three, and are still recorded
    assert len(rep["target_construction_groups"]) == len(ARM_LIST)
    assert rep["declared_usage_groups_present"] == [
        ["p1_ladder_A2", "p1_ladder_A3", "p1_ladder_A4"]]


def test_the_pinned_assert_parity_runs_on_the_production_arm_list_without_being_forced(monkeypatch):
    """The determination's §1 finding: the old test had to execute
    ``plans[1].target_construction = plans[0].target_construction`` to manufacture a two-member
    group before the call it then asserted. **Nothing is manufactured here.**

    FAILS on the pre-determination code, where ``len(bound) >= 2`` was never satisfied.
    """
    calls: list[list[str]] = []
    real = ARMS.assert_parity
    monkeypatch.setattr(ARMS, "assert_parity",
                        lambda recs: (calls.append(sorted(recs)), real(recs))[1])
    rep = PAR.parity_gate("F0", _plans(_frame(120)), candidate="p1_ladder_A3")
    assert calls == [["p1_ladder_A2", "p1_ladder_A3", "p1_ladder_A4"]], calls
    assert rep["assert_parity_checked"], "assert_parity_checked is empty, as it was on 286 folds"
    checked = list(rep["assert_parity_results"].values())
    assert checked[0]["entries_checked"] == ["p1_ladder_A2", "p1_ladder_A3", "p1_ladder_A4"]


def test_a_declared_group_member_whose_realised_usage_drifts_refuses_the_fold(monkeypatch):
    """A drift must REFUSE, not dissolve the group into silent singletons. This is the failure the
    old key could not express at all."""
    f = _frame(120)
    plans = _plans(f)
    victim = next(p for p in plans if p.arm == "p1_ladder_A2")
    victim.used_row_ids = frozenset(list(sorted(victim.used_row_ids))[:-7])
    with pytest.raises(PAR.ParityError, match="declared to consume the SAME realised rows"):
        PAR.parity_gate("F0", plans, candidate="p1_ladder_A3")


def test_declaring_a_bound_arm_published_form_cannot_silence_the_pinned_check():
    """The post-condition the 286 vacuous certifications lacked. ``published_form`` exempts an arm
    from the pinned check, so mis-declaring A2 and A4 would empty their group and reproduce
    ``assert_parity_checked: []`` exactly. The gate must **refuse the fold** instead of certifying
    one it has not checked."""
    plans = _plans(_frame(120))
    for p in plans:
        if p.arm in ("p1_ladder_A2", "p1_ladder_A4"):
            p.published_form = True
    with pytest.raises(PAR.ParityError, match="was not called over them"):
        PAR.parity_gate("F0", plans, candidate="p1_ladder_A3")


# ============================================================ determination §3: A0 is NOT a breach

def test_A0s_smaller_realised_usage_is_not_a_parity_violation():
    """Determination §3 ¶6 corrects the third review: *"A0 using a tenth of the rows is the
    ablation, not a breach. The gate exists to refuse a different row-id SET, column set or cap —
    not different USE of the same set."* A0 must pass, and its usage must be recorded."""
    f = _frame(120)
    plans = _plans(f)
    rep = PAR.parity_gate("F0", plans, candidate="p1_ladder_A3")
    a0 = next(a for a in rep["arms"] if a["arm"] == "p1_ladder_A0")
    assert a0["realised_rows"] < a0["n_rows"]
    assert 0.0 < a0["realised_row_share"] < 1.0
    assert ["p1_ladder_A0"] in [sorted(v) for v in rep["realised_usage_groups"].values()]


def test_a_single_arm_report_says_in_words_that_nothing_was_compared():
    """286 live rows carried ``assert_parity_checked: []`` and nothing on the row said why. A gate
    report with no pinned check must now state that it is not evidence that parity held."""
    f = _frame(60)
    rep = PAR.parity_gate("F0", _plans(f, arms=("mmoe",)), candidate="mmoe")
    assert rep["assert_parity_checked"] == []
    why = rep["assert_parity_not_run_because"]
    assert why and "not evidence that parity held" in why, why
    full = PAR.parity_gate("F0", _plans(f), candidate="p1_ladder_A3")
    assert full["assert_parity_not_run_because"] is None


def test_a_genuinely_different_offered_row_set_is_still_refused():
    """The checks the determination credits as working must keep working."""
    cand, comp = _frame(50), _frame(40, ids=range(40))
    blk = ParityBlock().fit(cand)
    a = PAR.plan_arm("p1_ladder_A3", cand, blk, emb_columns=[])
    b = PAR.plan_arm("trident2_reimpl", comp, blk, emb_columns=[], published_form=True)
    with pytest.raises(PAR.ParityError, match="row-id set differs"):
        PAR.parity_gate("F0", [a, b], candidate="p1_ladder_A3")


# ============================================================ the single definitions

@pytest.mark.parametrize("mode", ["A0", "A1", "A2", "A3", "A4"])
def test_intervals_for_mode_is_exactly_the_switches_prepare_ladder_used(mode):
    """The extraction must be behaviour-preserving: one definition, same answer."""
    f = _frame(120)
    want = LD.build_intervals(f, collapse_cells=(mode != "A1"), exact_only=(mode == "A0"))
    got = LD.intervals_for_mode(f, mode=mode)
    assert len(got) == len(want)
    assert list(got.frame["result_id"]) == list(want.frame["result_id"])
    assert got.report["observations"] == want.report["observations"]


def test_an_undeclared_mode_is_refused_rather_than_treated_as_the_candidate():
    with pytest.raises(LD.LadderDataError, match="no interval construction is declared"):
        LD.intervals_for_mode(_frame(10), mode="A9")


def test_training_row_mask_selects_exactly_what_fit_trident2_selected():
    """The extracted predicate must equal the inline one it replaced."""
    from sentinel.models.chemtox import trident2_reimpl as T2
    f = _frame(200, seed=3)
    ep = f["endpoint_norm"].astype("string").fillna("")
    inline = ep.map(T2._ENDPOINT_TO_TASK).notna().to_numpy() & ~f["censored"].astype(bool).to_numpy()
    assert list(T2.training_row_mask(f)) == list(inline)
    assert 0 < int(inline.sum()) < len(f), "the fixture does not exercise the filter"


# ============================================================ erratum 02 §4: the MDE constant

def _declared() -> dict:
    return json.loads((Path("/home/bcheng/STOCKHOLM/sentinel_data/processed/chemtox_round3")
                       / "BLOCKS_X_DECLARED.json").read_text())


@pytest.mark.parametrize("track,withdrawn,realised", [("T7x", 0.0479, 0.0480),
                                                      ("T8x", 0.0489, 0.0491)])
def test_the_block_mde_is_read_from_the_declaration_and_is_the_realised_one(track, withdrawn,
                                                                           realised):
    """FAILS on the pre-erratum code, which hard-coded ``0.0479 if track == "T7x" else 0.0489``
    under the key ``block_mde_icc1_realised`` — **the equal-k pair re-issue 03 withdrew**. The
    value must now come from the file and must be the realised figure, with the withdrawn pair
    recorded beside it under a name that says what it is (erratum 02 §4, row 0f1da0221289)."""
    mod = _load_runner()
    got = mod.declared_block_mdes(track)
    decl = _declared()[track]
    assert got["mde_icc1_realised"] == decl["mde_icc1_realised"] == pytest.approx(realised)
    assert got["mde_icc1_as_stamped_equal_k"] == pytest.approx(withdrawn)
    assert got["mde_icc1_realised"] != pytest.approx(withdrawn), (
        "the key named 'realised' still carries the withdrawn equal-k figure")
    assert got["equal_k_claim"] == "WITHDRAWN"
    assert got["source_sha256"] and len(got["source_sha256"]) == 64


def test_a_missing_declaration_stops_the_job_instead_of_falling_back_to_a_constant(tmp_path,
                                                                                   monkeypatch):
    mod = _load_runner()
    monkeypatch.setattr(mod, "BLOCK_DIR", tmp_path)
    with pytest.raises(SystemExit, match="never hard-coded"):
        mod.declared_block_mdes("T7x")
    (tmp_path / "BLOCKS_X_DECLARED.json").write_text(json.dumps({"T7x": {"rows": 1}}))
    with pytest.raises(SystemExit, match="refusing to substitute a constant"):
        mod.declared_block_mdes("T7x")


def test_no_block_mde_is_written_as_a_literal_in_the_runner():
    """The withdrawn figures must not reappear as constants anywhere in the runner. This is an AST
    walk for numeric literals, not a text search: a comment quoting 0.0479 is legitimate and a
    constant in the code is not."""
    tree = ast.parse(P1X.read_text())
    bad = [n.value for n in ast.walk(tree)
           if isinstance(n, ast.Constant) and isinstance(n.value, float)
           and 0.03 < n.value < 0.06]
    assert not bad, f"the runner still carries MDE-shaped float constants: {bad}"
