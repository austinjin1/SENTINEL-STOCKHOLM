"""The test that would have caught C2, on synthetic frames only (no project row read).

Review `REVIEW_REPORT_CODEBASE_2026-11-24` C2: the auxiliary rows carried each validation fold's
held-out chemistry, and only ``r3_multitask_stack_gbm`` consumed them. The v2 suite had
``test_r3_stacks_chronic_rows_with_an_endpoint_indicator``, which asserts that stacking *happened*
and never that it was *admissible* — that is the gap these tests close.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sentinel.models.chemtox import arch_v3_aux as AUX


def _aux_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "test_cas": ["100", "100", "200", "200", "300", "400"],
        "latin_name": ["a", "b", "a", "c", "a", "d"],
        "duration_h": [48.0, 80.0, 48.0, 500.0, 48.0, 48.0],
        "log10_conc_mol_L": [-4.0, -5.0, -6.0, -3.0, -2.0, -1.0],
    })


CAS_UNIT = {"100": 1, "200": 2, "300": 3, "400": 4}


def test_validation_fold_chemistry_is_removed():
    aux = _aux_frame()
    excl = AUX.FoldExclusion("T1", "G0", units=[1], cells=[], band=None)
    out, rep = AUX.apply_fold_exclusion(aux, excl, cas_unit=CAS_UNIT)
    assert rep["removed_validation_fold_chemistry"] == 2
    assert set(out["test_cas"]) == {"200", "300", "400"}


def test_validation_fold_cell_is_removed_even_when_the_unit_is_retained():
    aux = _aux_frame()
    excl = AUX.FoldExclusion("T1", "G0", units=[], cells=[("300", "a", "48.0")], band=None)
    out, rep = AUX.apply_fold_exclusion(aux, excl, cas_unit=CAS_UNIT)
    assert rep["removed_validation_fold_cell"] == 1
    assert "300" not in set(out["test_cas"])


def test_t6_validation_band_is_removed():
    aux = _aux_frame()
    excl = AUX.FoldExclusion("T6", "S1", units=[], cells=[], band=(72.0, False, 96.0, True))
    out, rep = AUX.apply_fold_exclusion(aux, excl, cas_unit=CAS_UNIT)
    assert rep["removed_validation_fold_band"] == 1          # the 80 h row
    assert 80.0 not in set(out["duration_h"])


def test_the_filter_fails_closed_if_an_excluded_row_survives():
    """A frame that still carries the fold's chemistry must raise, not pass silently."""
    aux = _aux_frame()
    excl = AUX.FoldExclusion("T1", "G0", units=[1], cells=[], band=None)
    clean, _ = AUX.apply_fold_exclusion(aux, excl, cas_unit=CAS_UNIT)
    AUX.assert_clean(clean, excl, CAS_UNIT)                 # must not raise
    bad = pd.concat([clean, aux[aux.test_cas == "100"]], ignore_index=True)
    with pytest.raises(AUX.FoldLeakError, match="chemistry survived"):
        AUX.assert_clean(bad, excl, CAS_UNIT)


def test_a_degenerate_cas_map_cuts_nothing_and_the_assertion_still_catches_it():
    """The dtype-mismatch failure mode the pinned module guards with a coverage floor: if the
    join is degenerate nothing is removed, so the post-filter assertion must be what fails."""
    aux = _aux_frame()
    excl = AUX.FoldExclusion("T1", "G0", units=[1], cells=[], band=None)
    out, rep = AUX.apply_fold_exclusion(aux, excl, cas_unit={})
    assert rep["removed_validation_fold_chemistry"] == 0
    with pytest.raises(AUX.FoldLeakError):
        AUX.assert_clean(out, excl, CAS_UNIT)               # the real map exposes the survivors


def test_identical_counters_across_folds_are_refused():
    """The registry-level signature of C2: four T1 folds with byte-identical counters."""
    same = {f"G{k}": {"admissible_rows_fold_clean": 121678} for k in range(4)}
    with pytest.raises(AUX.FoldLeakError):
        AUX.counters_differ_across_folds(same)
    differing = {f"G{k}": {"admissible_rows_fold_clean": 121678 - 1000 * k} for k in range(4)}
    AUX.counters_differ_across_folds(differing)          # must not raise


def test_a_fold_exclusion_is_never_empty_by_accident():
    """An empty unit set is legal only if the caller says so explicitly; an empty validation
    side is not, because that is how a fold filter silently becomes a no-op."""
    pool = pd.DataFrame({
        "holdout_unit": np.repeat([1, 2, 3, 4], 5),
        "test_cas": np.repeat(["100", "200", "300", "400"], 5),
        "latin_name": ["a"] * 20,
        "duration_h": [48.0] * 20,
        "result_id": [str(i) for i in range(20)],
    })
    with pytest.raises(AUX.FoldLeakError):
        AUX.fold_exclusion(pool, "T1", "NOT_A_FOLD")
