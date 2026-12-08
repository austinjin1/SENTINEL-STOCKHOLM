# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""K1 enforcement (review of v2, F3; re-review of v3, R-A and L1; lead K1 ruling R1–R3): a dropped or non-candidate arm
is refused; a candidate fits only with a K1 pass in the final attempt's record; C1-B also needs the two-batch GPU
equivalence record. ``verify=False`` skips the registry and pinned-script checks, which the runners always make."""

import json

import pytest

from sentinel.hydromet_sota.r3 import gates as GT


def _record(tmp_path, c1_pass=True, fh_pass=True, row=GT.RULING_ROW, attempt=3, sps=0.08):
    p = tmp_path / "k1.json"
    p.write_text(json.dumps({"attempt": attempt, "ruling": {"row": row}, "arms": {
        "c1_B": {"k1_pass": c1_pass, "grads_finite": True, "s_per_step_median": sps},
        "free_head_B": {"k1_pass": fh_pass, "grads_finite": True, "s_per_step_median": 0.03}}}))
    return p


def _eq(tmp_path, ok=True, n_batches=2, params_equal=True, inputs_differ=True, outputs_differ=True):
    p = tmp_path / "eq.json"
    p.write_text(json.dumps({"pass": ok, "params_equal_after_adam_step": params_equal,
                             "inputs_differ_between_batches": inputs_differ,
                             "eager_outputs_differ_between_batches": outputs_differ,
                             "batches": {f"b{i}": {} for i in range(n_batches)}}))
    return p


def test_dropped_c1_A_is_always_refused(tmp_path):
    with pytest.raises(GT.K1Refused, match="dropped"):
        GT.assert_k1_pass("c1", "A", _record(tmp_path), verify=False)


@pytest.mark.parametrize("arm,config", [("free_head", "A"), ("c1", "C"), ("gru", "B")])
def test_non_candidates_are_refused(tmp_path, arm, config):
    with pytest.raises(GT.K1Refused, match="not a K1 candidate"):
        GT.assert_k1_pass(arm, config, _record(tmp_path), verify=False)


def test_candidates_need_a_pass_in_the_final_record(tmp_path):
    assert GT.assert_k1_pass("free_head", "B", _record(tmp_path), verify=False)["k1_pass"]
    assert GT.assert_k1_pass("c1", "B", _record(tmp_path), eq_record=_eq(tmp_path), verify=False)["k1_pass"]
    with pytest.raises(GT.K1Refused, match="no K1 pass"):
        GT.assert_k1_pass("c1", "B", _record(tmp_path, c1_pass=False), eq_record=_eq(tmp_path), verify=False)
    with pytest.raises(GT.K1Refused, match="no K1 record"):
        GT.assert_k1_pass("c1", "B", tmp_path / "missing.json", verify=False)
    with pytest.raises(GT.K1Refused, match="ruling row"):
        GT.assert_k1_pass("c1", "B", _record(tmp_path, row="000000000000"), eq_record=_eq(tmp_path), verify=False)
    with pytest.raises(GT.K1Refused, match="attempt 3"):
        GT.assert_k1_pass("c1", "B", _record(tmp_path, attempt=2), eq_record=_eq(tmp_path), verify=False)
    with pytest.raises(GT.K1Refused, match="s/step"):
        GT.assert_k1_pass("c1", "B", _record(tmp_path, sps=0.31), eq_record=_eq(tmp_path), verify=False)


def test_c1_B_needs_the_two_batch_equivalence_record(tmp_path):
    rec = _record(tmp_path)
    with pytest.raises(GT.K1Refused, match="no GPU equivalence record"):
        GT.assert_k1_pass("c1", "B", rec, eq_record=tmp_path / "none.json", verify=False)
    for bad in (_eq(tmp_path, ok=False), _eq(tmp_path, n_batches=1), _eq(tmp_path, params_equal=False)):
        with pytest.raises(GT.K1Refused, match="does not pass on two batches"):
            GT.assert_k1_pass("c1", "B", rec, eq_record=bad, verify=False)
    assert GT.assert_k1_pass("free_head", "B", rec, eq_record=tmp_path / "none.json", verify=False)


@pytest.mark.parametrize("field", ["inputs_differ", "outputs_differ"])
def test_c1_B_refuses_a_vacuous_equivalence_record(tmp_path, field):
    """Lead ruling D3-5 (a): batch 2's inputs and the eager outputs on it must differ from batch 1's."""
    with pytest.raises(GT.K1Refused, match="must not pass vacuously"):
        GT.assert_k1_pass("c1", "B", _record(tmp_path), eq_record=_eq(tmp_path, **{field: False}), verify=False)


def test_the_real_k1_record_is_checked_against_its_producer():
    """The runners' path (verify=True) on the record on disk: attempt 3 under a registered entry that pins the
    attempt-3 script as it is now."""
    if not GT.K1_RECORD.exists():
        pytest.skip("no K1 record on this machine")
    assert GT._producer_error(json.loads(GT.K1_RECORD.read_text()), GT.K1_SCRIPT) is None
