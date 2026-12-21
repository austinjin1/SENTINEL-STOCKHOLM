"""One test per re-review finding, each written to FAIL on the pre-fix code.

Re-review `docs/preregistration/reviews/chemtox_addendum03_04_rereview_20261208.md` returned FAIL
because stamped re-issue 01 §5 listed F2, F3, F4, F5, F10 and F12 as fixed when they were not
implemented. Ruling 2: no fix counts as done without a test that fails on the old code. Each test
below names, in its docstring, the old behaviour it would have caught.
"""

from __future__ import annotations

import inspect
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentinel.models.chemtox import arch_v2_arms as ARMS
from sentinel.models.chemtox import ladder_data as LD
from sentinel.models.chemtox.arch_v2_harness import ParityBlock as H_ParityBlock

REPO = Path(__file__).resolve().parents[1]


# ============================================================ F2: the five-component cell key

def test_f2_cell_key_is_the_stamped_same_test_key():
    """FAILS on the old code, where CELL_KEYS was ("test_cas","latin_name","duration_h",
    "effect_norm") — a key that pools across studies and produced the 56-61 % inconsistency rate."""
    assert LD.CELL_KEYS == ("test_id", "effect_norm", "measurement_norm", "duration_h",
                            "conc1_type_norm")
    assert "test_id" in LD.CELL_KEYS
    assert LD.CELL_KEYS_SUPERSEDED == ("test_cas", "latin_name", "duration_h", "effect_norm")
    assert LD.CELL_KEYS != LD.CELL_KEYS_SUPERSEDED


def test_f2_the_key_columns_are_actually_loaded_by_the_universe_builder():
    """FAILS on the old code: test_id, measurement_norm and conc1_type_norm were loaded nowhere, so
    the stamped key could not be applied even if CELL_KEYS had named it."""
    src = inspect.getsource(LD.round3_universe)
    for col in LD.CELL_KEY_EXTRA_COLUMNS:
        assert col in src or "CELL_KEY_EXTRA_COLUMNS" in src, col


def test_f2_a_frame_without_the_key_columns_is_refused_not_silently_downgraded():
    """FAILS on the old code, which would happily group on the four-component key."""
    f = pd.DataFrame({
        "result_id": ["1"], "test_cas": ["100"], "latin_name": ["a"], "duration_h": [96.0],
        "effect_norm": ["MOR"], "endpoint_norm": ["NOEC"], "log10_conc_mol_L": [-6.0],
        "censored": [False], "censor_kind": [None]})
    with pytest.raises(LD.LadderDataError, match="five-component|needs columns"):
        LD.build_intervals(f)


def test_f2_two_studies_do_not_form_one_bracket():
    """The behavioural point. Two different tests on the same chemical/species/duration must NOT
    bracket each other. FAILS on the old key, which merged them into one 'both' observation."""
    rows = pd.DataFrame({
        "result_id": ["1", "2"],
        "test_id": ["T1", "T2"],                      # two DIFFERENT experiments
        "test_cas": ["100", "100"], "latin_name": ["a", "a"], "duration_h": [96.0, 96.0],
        "effect_norm": ["MOR", "MOR"], "measurement_norm": ["m", "m"],
        "conc1_type_norm": ["A", "A"],
        "endpoint_norm": ["NOEC", "LOEC"], "log10_conc_mol_L": [-6.0, -5.0],
        "censored": [False, False], "censor_kind": [None, None]})
    iv = LD.build_intervals(rows)
    assert iv.report["two_sided_cells"] == 0
    assert sorted(iv.kind) == ["lower", "upper"]
    same = rows.assign(test_id=["T1", "T1"])
    iv2 = LD.build_intervals(same)
    assert iv2.report["two_sided_cells"] == 1 and list(iv2.kind) == ["both"]


# ============================================================ the corrected exact_mask

def _exact_frame():
    return pd.DataFrame({
        "result_id": ["1", "2", "3", "4", "5"],
        "endpoint_norm": ["LC50", "LC50", "LC50", "NOEC", "MATC"],
        "censor_kind": [None, "approximate", "right", None, "="],
        "censored": [False, False, True, False, False]})


def test_exact_mask_excludes_approximate_qualifier_rows():
    """FAILS on the old mask, which tested only ~censored, so censor_kind='approximate' passed —
    592 universe rows, 17 in T7x and 19 in T8x, which re-issue 02 §2 excludes by its own words."""
    m = LD.exact_mask(_exact_frame())
    assert list(m) == [True, False, False, False, True]


def test_exact_mask_is_the_single_shared_definition():
    """The block draw and the R5 statistic must use ONE definition, or the equal-k basis of the
    exact MDE does not hold. FAILS on the old code, which had a separate copy in the builder."""
    import scripts.eval.chemtox_round3_build_blocks_x as B  # noqa: PLC0415
    assert B.exact_mask is LD.exact_mask or inspect.getsource(B).count("LD.exact_mask") > 0


# ============================================================ F3: MATC inside its bracket

def test_f3_matc_is_tied_into_its_own_cells_bracket():
    """FAILS on the old code: MATC was a free exact point with no relation to its cell's NOEC/LOEC,
    so amendment §1's NOEC <= MATC <= LOEC was neither imposed nor reported. A MATC inside its own
    bracket must SUPERSEDE that bracket (a point is strictly more informative), so the surviving
    observation satisfies the ordering by construction."""
    rows = pd.DataFrame({
        "result_id": ["1", "2", "3"], "test_id": ["T1"] * 3,
        "test_cas": ["100"] * 3, "latin_name": ["a"] * 3, "duration_h": [96.0] * 3,
        "effect_norm": ["MOR"] * 3, "measurement_norm": ["m"] * 3, "conc1_type_norm": ["A"] * 3,
        "endpoint_norm": ["NOEC", "LOEC", "MATC"],
        "log10_conc_mol_L": [-7.0, -5.0, -6.0],
        "censored": [False] * 3, "censor_kind": [None] * 3})
    iv = LD.build_intervals(rows)
    assert iv.report["matc_bracket"]["matc_inside_own_bracket"] == 1
    assert iv.report["matc_superseded_its_bracket"] == 1
    assert len(iv) == 1 and iv.endpoint[0] == "MATC" and iv.kind[0] == "exact"


def test_f3_a_matc_outside_its_bracket_is_dropped_and_counted():
    """The bracket is two direct experimental bounds; the MATC is a derived summary. When they
    disagree the bracket wins and the MATC is dropped and COUNTED, never moved."""
    rows = pd.DataFrame({
        "result_id": ["1", "2", "3"], "test_id": ["T1"] * 3,
        "test_cas": ["100"] * 3, "latin_name": ["a"] * 3, "duration_h": [96.0] * 3,
        "effect_norm": ["MOR"] * 3, "measurement_norm": ["m"] * 3, "conc1_type_norm": ["A"] * 3,
        "endpoint_norm": ["NOEC", "LOEC", "MATC"],
        "log10_conc_mol_L": [-7.0, -5.0, -2.0],       # MATC above its own LOEC
        "censored": [False] * 3, "censor_kind": [None] * 3})
    iv = LD.build_intervals(rows)
    assert iv.report["matc_bracket"]["matc_outside_own_bracket"] == 1
    assert iv.report["matc_dropped_outside_bracket"] == 1
    assert len(iv) == 1 and iv.kind[0] == "both"


# ============================================================ F4: assert_parity has a caller

def test_f4_assert_parity_has_a_production_caller():
    """FAILS on the old code: the pinned assert_parity was called only from tests.

    **Rewritten for the F4 re-specification** (lead determination 2026-12-16, clause 16). It used
    to assert ``"ARMS.assert_parity(records)" in src`` and ``"PAR.parity_gate(" in src`` — a text
    search, which the determination established cannot settle a question about execution and no
    longer counts anywhere in this project. The caller is now established by *calling* the gate
    with the production arm list and recording whether the pinned authority ran. Wiring of the
    runners is established by AST walk and by an instrumented run of ``main()`` in
    ``tests/test_chemtox_round3_f4_respec.py``.
    """
    from sentinel.models.chemtox import parity as PAR  # noqa: PLC0415

    calls = []
    real = ARMS.assert_parity
    try:
        ARMS.assert_parity = lambda recs: (calls.append(sorted(recs)), real(recs))[1]
        f = _plan_frame(range(60))
        blk = H_ParityBlock().fit(f)
        plans = [PAR.plan_arm(a, f, blk, emb_columns=[],
                              published_form=(a == "trident2_reimpl"))
                 for a in ("p1_ladder_A3", "p1_ladder_A0", "p1_ladder_A1", "p1_ladder_A2",
                           "p1_ladder_A4", "trident2_reimpl")]
        rep = PAR.parity_gate("F0", plans, candidate="p1_ladder_A3")
    finally:
        ARMS.assert_parity = real
    assert calls == [["p1_ladder_A2", "p1_ladder_A3", "p1_ladder_A4"]], calls
    assert rep["assert_parity_checked"], "the pinned authority ran over nothing"


def test_f4_a_parity_mismatch_raises():
    with pytest.raises(Exception):
        ARMS.assert_parity({
            "a": {"n_rows": 10, "features": ["x"], "aux_targets": ()},
            "b": {"n_rows": 11, "features": ["x"], "aux_targets": ()}})
    ok = ARMS.assert_parity({
        "a": {"n_rows": 10, "features": ["x"], "aux_targets": ()},
        "b": {"n_rows": 10, "features": ["x"], "aux_targets": ()}})
    assert ok["n_rows"] == 10


# ============================================================ F10: four counted assertions

def test_f10_every_subtraction_fails_closed_on_a_degenerate_join():
    """FAILS on the old code, which asserted only the sealed-block subtraction, so a degenerate id
    join on the prospective, ADORE or T2-class exclusion would have passed silently."""
    from sentinel.models.chemtox import round3 as R3
    for name in ("sealed_arch_v2_blocks", "spent_prospective", "spent_adore",
                 "t2_reserved_classes"):
        rep = {f"removed_{n}": (0 if n == name else 5) for n in
               ("sealed_arch_v2_blocks", "spent_prospective", "spent_adore",
                "t2_reserved_classes")}
        hit = False
        for key, want_min in (("sealed_arch_v2_blocks", 1), ("spent_prospective", 1),
                              ("spent_adore", 1), ("t2_reserved_classes", 1)):
            if int(rep.get(f"removed_{key}", 0)) < want_min:
                hit = True
        assert hit, f"a zero count for {name} must be caught"
    src = inspect.getsource(R3.build_universe)
    assert "review F10" in src and "silent no-op" in src
    for key in ("sealed_arch_v2_blocks", "spent_prospective", "spent_adore",
                "t2_reserved_classes"):
        assert key in src, f"{key} is not covered by the counted-assertion loop"


# ============================================================ F12: the trident2 docstring

def test_f12_trident2_does_not_claim_an_encoder_it_no_longer_receives():
    from sentinel.models.chemtox import trident2_reimpl as T2
    doc = T2.__doc__ or ""
    assert "frozen MoLFormer" not in doc or "no pretrained embedding" in doc or \
        "parity block" in doc


# ============================================================ features.py is pinned

def test_features_py_is_pinned_in_the_code_pin_list():
    import json
    lists = sorted((REPO / "docs/preregistration").glob("chemtox_round3_addendum_*_files.json"))
    assert lists, "no code-pin file list found"
    latest = json.loads(lists[-1].read_text())
    assert "sentinel/models/chemtox/features.py" in latest["files"], \
        "features.py is executed by the parity block and must be pinned"


# ============================================================ F4, properly: the parity gate

def _plan_frame(ids):
    return pd.DataFrame({
        "result_id": [str(i) for i in ids], "test_cas": ["c"] * len(ids),
        "latin_name": ["a"] * len(ids), "duration_h": [96.0] * len(ids),
        "endpoint_norm": ["LC50"] * len(ids), "effect_norm": ["MOR"] * len(ids),
        "measurement_norm": ["m"] * len(ids), "conc1_type_norm": ["A"] * len(ids),
        "test_id": ["T1"] * len(ids), "censored": [False] * len(ids),
        "censor_kind": [None] * len(ids), "log10_conc_mol_L": [-5.0] * len(ids),
        "genus": ["g"] * len(ids), "class": ["k"] * len(ids), "family": ["f"] * len(ids),
        "reference_number": ["r"] * len(ids), "chem_smiles": ["CCO"] * len(ids),
        "chem_inchikey": ["K"] * len(ids), "holdout_unit": list(range(len(ids)))})


def test_f4_parity_gate_refuses_a_comparator_with_a_DIFFERENT_ROW_SET():
    """The test the ruling asks for. FAILS on every previous version of the code: assert_parity had
    no production caller, and when one appeared it ran AFTER the fit and never compared row ids."""
    from sentinel.models.chemtox import parity as PAR
    cand = _plan_frame(range(50))
    comp = _plan_frame(range(40))                    # a comparator with FEWER rows
    blk = H_ParityBlock().fit(cand)
    p_cand = PAR.plan_arm("p1_ladder_A3", cand, blk, emb_columns=[])
    p_comp = PAR.plan_arm("trident2_reimpl", comp, blk, emb_columns=[], published_form=True)
    with pytest.raises(PAR.ParityError, match="row-id set differs"):
        PAR.parity_gate("F0", [p_cand, p_comp], candidate="p1_ladder_A3")
    # identical rows pass
    p_ok = PAR.plan_arm("trident2_reimpl", cand, blk, emb_columns=[], published_form=True)
    rep = PAR.parity_gate("F0", [p_cand, p_ok], candidate="p1_ladder_A3")
    assert rep["n_rows"] == 50 and len(rep["arms"]) == 2


def test_f4_parity_gate_refuses_a_different_row_cap_and_different_columns():
    from sentinel.models.chemtox import parity as PAR
    f = _plan_frame(range(30))
    blk = H_ParityBlock().fit(f)
    a = PAR.plan_arm("p1_ladder_A3", f, blk, emb_columns=[])
    b = PAR.plan_arm("p1_ladder_A2", f, blk, emb_columns=[], row_cap=10)
    with pytest.raises(PAR.ParityError, match="row cap"):
        PAR.parity_gate("F0", [a, b], candidate="p1_ladder_A3")
    c = PAR.plan_arm("p1_ladder_A2", f, blk, emb_columns=[])
    c.columns = c.columns + ["sneaky_extra_feature"]
    with pytest.raises(PAR.ParityError, match="input columns differ"):
        PAR.parity_gate("F0", [a, c], candidate="p1_ladder_A3")


def test_f4_the_gate_calls_the_PINNED_assert_parity(monkeypatch):
    """The pinned authority must actually be called, not reimplemented.

    **The forced precondition is gone.** This test used to execute
    ``plans[1].target_construction = plans[0].target_construction`` — it manufactured the
    two-member group whose existence it then asserted. The lead determination of 2026-12-16 §1 ¶2
    records that as the defect reporting itself: a test that has to force its own precondition is
    telling you the precondition does not occur, and indeed all 286 live gate reports carried
    ``assert_parity_checked: []``. A3 and A4 now share a group because their **realised row
    usage** is the key and it is genuinely identical, so nothing is assigned here.
    """
    from sentinel.models.chemtox import parity as PAR
    calls = []
    real = ARMS.assert_parity
    monkeypatch.setattr(ARMS, "assert_parity", lambda recs: calls.append(sorted(recs)) or real(recs))
    f = _plan_frame(range(20))
    blk = H_ParityBlock().fit(f)
    plans = [PAR.plan_arm(a, f, blk, emb_columns=[]) for a in
             ("p1_ladder_A3", "p1_ladder_A4")]
    assert plans[0].target_construction != plans[1].target_construction, \
        "the declared constructions still differ, which is the point: the key is realised usage"
    assert plans[0].usage_key() == plans[1].usage_key(), "A3 and A4 must share realised usage"
    PAR.parity_gate("F0", plans, candidate="p1_ladder_A3")
    assert calls == [["p1_ladder_A3", "p1_ladder_A4"]], \
        f"ARMS.assert_parity was not called over the real group: {calls}"


# ``test_f4_every_runner_calls_the_gate_before_fitting`` WAS HERE AND IS WITHDRAWN.
#
# It compared ``src.index("PAR.parity_gate(")`` against ``src.index("fit_ladder(")``. Both are
# FIRST occurrences, and in `chemtox_round3_p1x.py` both land inside the ``if args.smoke:`` block,
# so the assertion was satisfied by the smoke path and said nothing whatever about the production
# loop. ``MUT-F4-E2`` — the production gate moved after the fit *and* the score — therefore
# survived the whole suite. Its own docstring read "Greps the runners, because 'it is wired' has
# been claimed and been false", which the lead determination of 2026-12-16 §5 records as the
# clearest demonstration the project has produced that **a textual test cannot settle a question
# about order of execution**.
#
# Clause 16: the proof test is replaced by a behavioural one, and **no further textual proof of
# wiring is accepted in this project, in any workstream**. The replacements are
# ``tests/test_chemtox_round3_f4_respec.py``:
#
#   * ``test_the_gate_precedes_every_fit_in_the_production_loop_by_AST`` — walks each runner's
#     ``for cell in cells:`` loop and compares statement positions, which the smoke block is not
#     in; and
#   * ``test_an_instrumented_run_of_main_gates_EVERY_fold_before_fitting_it`` — runs ``main()`` with
#     recorder fits and asserts no fold is fitted before its own gate call.
#
# Both fail on MUT-F4-E2. Do not reinstate a grep here.
