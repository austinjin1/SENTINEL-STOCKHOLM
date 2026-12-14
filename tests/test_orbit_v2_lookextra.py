# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Tests of sentinel/models/orbit_v2/lookextra.py (R-6 last clause, R-18b, E1 registration). Synthetic only."""

import math

import pytest

from sentinel.models.orbit_v2 import lookextra as LX


def _ep(diffs, evaluable=True):
    return {"comparators": list(diffs), "evaluable": evaluable,
            "pairs": {c: {"diff": d, "p_value": 0.001} for c, d in diffs.items()}}


def _fams(labels, eps):
    return {"H1-S": {"labels": labels, "endpoints": eps}}


PRIMARY = _fams([("chla", "v2"), ("chla", "v1")],
                {("chla", "v2"): _ep({"mdn_b": -3.0, "gbm": -2.0, "knn": -9.0}),
                 ("chla", "v1"): _ep({"mdn_b": -1.0, "gbm": -1.0, "knn": -1.0})})


def test_r6_scene_disjoint_primary_keeps_labels_unchanged():
    kept, removed = LX.r6_labels(PRIMARY, {}, "scene_disjoint")
    assert kept == {"H1-S": [("chla", "v2"), ("chla", "v1")]} and removed == []


def test_r6_all_rows_needs_every_scene_disjoint_difference_negative():
    sd = _fams([], {("chla", "v2"): _ep({"mdn_b": -0.5, "gbm": -0.1, "knn": -2.0}),
                    ("chla", "v1"): _ep({"mdn_b": -0.5, "gbm": 0.0, "knn": -2.0})})
    kept, removed = LX.r6_labels(PRIMARY, sd, "all_rows")
    assert kept == {"H1-S": [("chla", "v2")]}
    assert [(r["target"], r["arm"]) for r in removed] == [("chla", "v1")]
    assert "gbm" in removed[0]["reason"]


@pytest.mark.parametrize("sd", [{}, _fams([], {}), _fams([], {("chla", "v2"): _ep({"mdn_b": -1.0}, evaluable=False),
                                                               ("chla", "v1"): _ep({"mdn_b": -1.0})})])
def test_r6_all_rows_missing_or_partial_scene_disjoint_endpoint_removes_label(sd):
    kept, removed = LX.r6_labels(PRIMARY, sd, "all_rows")
    assert ("chla", "v2") not in kept["H1-S"]
    assert any(r["arm"] == "v2" for r in removed)


def test_r6_refuses_unknown_primary_cell():
    with pytest.raises(LX.LookRuleError):
        LX.r6_labels(PRIMARY, {}, "scene-disjoint")


def _up(flag, mde, gain, arm="v2"):
    return {"under_powered": {"H2-S": {"tss": {arm: {"under_powered": flag, "mde80": mde, "val_gain": gain}}}}}


def test_r18b_under_powered_when_mde_exceeds_the_arms_gain_for_any_comparator():
    assert LX.under_powered(_up(True, {"a": 5, "b": 20}, {"a": 10, "b": 10})) == {"H2-S": [["tss", "v2"]]}
    assert LX.under_powered(_up(False, {"a": 5, "b": 10}, {"a": 10, "b": 10})) == {"H2-S": []}


def test_r18b_is_per_endpoint_target_and_arm():
    fz = {"under_powered": {"H1-S": {"chla": {
        "v1": {"under_powered": True, "mde80": {"mdn_b": 8.0}, "val_gain": {"mdn_b": 2.0}},
        "v2": {"under_powered": False, "mde80": {"mdn_b": 8.0}, "val_gain": {"mdn_b": 12.0}}}}}}
    assert LX.under_powered(fz) == {"H1-S": [["chla", "v1"]]}


@pytest.mark.parametrize("freeze", [{}, {"under_powered": {}}, _up(False, {"a": 20}, {"a": 10}),
                                    _up(True, {"a": 5}, {"a": 10}), _up(True, {"a": 20}, {"b": 10}),
                                    {"under_powered": {"H2-S": {"tss": {"under_powered": True, "mde80": {"a": 20},
                                                                        "val_gain": {"a": 10}}}}}])
def test_r18b_refuses_missing_inconsistent_or_per_target_entries(freeze):
    with pytest.raises(LX.LookRuleError):
        LX.under_powered(freeze)


def _log():
    calls = []
    return calls, (lambda **k: calls.append(k) or {"id": str(len(calls))})


def test_e1_non_finite_rows_become_skips_and_one_skip_row_is_written_last():
    reg = LX.Registration({"experiment": "x"})
    assert reg.add("endpoint", "c", model="v2", metric="mdsa", value=12.0, ci_low=1.0, ci_high=20.0)
    assert not reg.add("endpoint", "c", model="v1", metric="mdsa", value=float("nan"))
    assert not reg.add("diff", "c", model="v1", metric="d", value=1.0, ci_low=float("inf"), ci_high=2.0)
    assert not reg.add("diff", "c", model="v1", metric="d", value=None)
    reg.skip("cell_empty", "testxarchive_nonlake", "no row")
    calls, log = _log()
    n = reg.write(log, model="orbit_v2_test_look", split="M2S/test")
    assert n == 2 and len(calls) == 2
    assert calls[0]["value"] == 12.0 and calls[0]["experiment"] == "x"
    last = calls[-1]
    assert last["metric"] == LX.SKIP_METRIC and last["value"] == 4.0
    assert [s["kind"] for s in last["extra"]["skipped"]] == ["endpoint", "diff", "diff", "cell_empty"]
    assert all(math.isfinite(c["value"]) for c in calls)


def test_e1_no_skip_still_writes_exactly_one_zero_count_row_and_refuses_a_second_write():
    reg = LX.Registration({})
    reg.add("endpoint", "c", model="v2", metric="mdsa", value=3)
    calls, log = _log()
    reg.write(log, model="m", split="s")
    assert sum(c["metric"] == LX.SKIP_METRIC for c in calls) == 1 and calls[-1]["value"] == 0.0
    with pytest.raises(LX.LookRuleError):
        reg.write(log, model="m", split="s")
    with pytest.raises(LX.LookRuleError):
        reg.add("endpoint", "c", model="v2", metric="mdsa", value=3)


def test_e1_nothing_is_written_before_write_is_called():
    calls, log = _log()
    reg = LX.Registration({})
    reg.add("endpoint", "c", model="v2", metric="mdsa", value=3)
    assert calls == []


def test_r18b_completeness_against_the_expected_endpoints():
    z = {"under_powered": False, "mde80": {"mdn_b": 1.0}, "val_gain": {"mdn_b": 2.0}}
    fz = {"under_powered": {"H1-S": {"chla": {"v1": dict(z), "v2": dict(z)}}}}
    assert LX.under_powered(fz, {"H1-S": {"chla": ["v1", "v2"]}}) == {"H1-S": []}
    del fz["under_powered"]["H1-S"]["chla"]["v2"]
    with pytest.raises(LX.LookRuleError, match="missing"):
        LX.under_powered(fz, {"H1-S": {"chla": ["v1", "v2"]}})
    fz = {"under_powered": {"H1-S": {"chla": {"v1": dict(z), "v2": dict(z), "track_n": dict(z)}}}}
    with pytest.raises(LX.LookRuleError, match="unknown"):
        LX.under_powered(fz, {"H1-S": {"chla": ["v1", "v2"]}})
