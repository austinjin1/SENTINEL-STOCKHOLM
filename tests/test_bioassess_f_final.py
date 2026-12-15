# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Unit tests of the M5-F decision core ``scripts/eval/bioassess_f_final.py`` (round-3 amendment §1.2–§1.3, route
file §2, rulings §2.2). Fixtures only: no data, no prediction and no registry row is read."""
from __future__ import annotations

import dataclasses
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("bioassess_f_final", ROOT / "scripts/eval/bioassess_f_final.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod                  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


FF = _load()
LISTED = ("lgbm_full_tuned", "lgbm_full_tuned_2a", "memlm", "wapls2", "knn_mat", "tabpfn_v2")


def _good(track="F-A", candidate="single", **over):
    """A cell that meets every condition of row 1 when Holm-rejected."""
    c = FF.Cell(track=track, target="ph__pm30d", metric="pooled_r2", candidate=candidate, confirmatory=True,
                delta=0.05, ci_low=0.03, ci_high=0.07, p_two_sided=1e-4, seed_deltas={0: 0.05, 1: 0.04, 2: 0.06},
                region_ci_low=0.01, n_region_units=8, listed={n: (0.01, 0.09) for n in LISTED},
                controls={"fxr_noset": (0.01, 0.05), "fxr_swap": (0.005, 0.04)},   # every cell (amendment §3.6)
                own_ci_low=0.2, switch_ci_low=0.01, switch_name=FF.SWITCH[track])
    return dataclasses.replace(c, **over)


# ------------------------------------------------------------------------------------------------ sign rule
def test_one_sided_p_is_one_unless_delta_is_positive():
    assert FF.one_sided_p(0.01, 0.003) == 0.003
    for d in (0.0, -0.01, -1e-12, math.nan, math.inf * -1):
        assert FF.one_sided_p(d, 0.0) == 1.0
    assert FF.one_sided_p(0.01, math.nan) == 1.0 and FF.one_sided_p(0.01, -0.2) == 0.0
    assert FF.one_sided_p(0.01, 1.7) == 1.0


def test_a_cell_with_nonpositive_delta_is_never_rejected_nor_labelled_above():
    """Review W8 check (amendment §1.2): random families where every non-sign condition favours a positive label."""
    rng = np.random.default_rng(20261207)
    n_pos = 0
    for _ in range(300):
        cells = []
        for j in range(int(rng.integers(1, 40))):
            d = float(rng.uniform(-0.05, 0.05)) if rng.random() < 0.9 else 0.0
            p = float(rng.choice([0.0, 1e-6, 1e-3, rng.uniform(0, 1)]))
            lo, hi = (d - 0.01, d + 0.01) if rng.random() < 0.5 else (0.001, 0.002)   # CIs may even contradict Δ
            cells.append(_good(track=str(rng.choice(["F-A", "F-T", "F-Z"])), candidate=str(rng.choice(["single", "ens"])),
                               target=f"t{j}", delta=d, ci_low=lo, ci_high=hi, p_two_sided=p,
                               seed_deltas={s: abs(d) + 0.01 for s in FF.SEEDS}))
        padj = FF.family_pvalues(cells, len(cells))
        for row, c, i in zip(FF.label_all(cells, len(cells)), cells, range(len(cells))):
            if c.delta <= 0:
                assert padj[i] == 1.0 and row["p_one_sided"] == 1.0
                assert row["label"] not in FF.POSITIVE, (c, row)
            n_pos += row["label"] in FF.POSITIVE
    assert n_pos > 0                                     # the fixture does produce positive labels when Δ > 0


def test_holm_is_the_step_down_procedure():
    p = {"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5}
    adj = FF.holm(p)
    assert adj == pytest.approx({"a": 0.04, "c": 0.09, "b": 0.09, "d": 0.5})
    rng = np.random.default_rng(1)
    for _ in range(50):
        q = {i: float(x) for i, x in enumerate(rng.uniform(0, 0.2, size=int(rng.integers(1, 30))))}
        a = FF.holm(q)
        order = sorted(q, key=lambda k: (q[k], str(k)))
        assert all(a[order[i]] <= a[order[i + 1]] for i in range(len(order) - 1))       # monotone
        assert all(q[k] <= a[k] <= 1.0 for k in q)
        try:
            from statsmodels.stats.multitest import multipletests
        except ImportError:
            continue
        ref = multipletests([q[k] for k in q], method="holm")[1]
        np.testing.assert_allclose([a[k] for k in q], ref, atol=1e-12)


def test_holm_worst_multiplier_matches_the_stamped_values():
    for m, v in ((12, 3.707), (18, 3.833), (36, 4.039), (72, 4.233)):
        assert round(FF.holm_worst_multiplier(m), 3) == v


# ------------------------------------------------------------------------------------------------ decision table
def test_row1_first_in_class_single_and_ensemble():
    lab, why = FF.label_cell(_good(), 0.001, 72)
    assert lab == "First-in-class" and "SENTINEL-Biota (arm BioSet-MA), single model" in why
    assert why.endswith("; " + FF.claim_suffix()) and f"; {FF.SIGNATURE_YES}; " in why     # C4 (addendum_21)
    lab, why = FF.label_cell(_good(candidate="ens"), 0.001, 72)
    assert lab == "First-in-class as ensemble" and why.startswith("First-in-class as ensemble (M5-F, F-A, pooled_r2)")


@pytest.mark.parametrize("over, named", [
    ({"seed_deltas": {0: 0.05, 1: -0.01, 2: 0.06}}, "per-seed Δ > 0"),
    ({"seed_deltas": {0: 0.05, 1: 0.04}}, "seeds 0, 1 and 2"),
    ({"region_ci_low": -0.001}, "region-unit CI lower bound > 0"),
    ({"n_region_units": 5}, "not evaluable"),
    ({"listed": {**{n: (0.01, 0.09) for n in LISTED}, "memlm": (-0.002, 0.03)}}, "not beaten: memlm"),
    ({"listed": {}}, "no listed comparator"),
])
def test_row1_fails_on_each_condition_and_names_it(over, named):
    lab, why = FF.label_cell(_good(**over), 0.001, 72)
    assert lab == "Above, not robust" and named in why


def test_ensemble_needs_both_matched_controls():
    for k in FF.CONTROLS:
        ctrl = {"fxr_noset": (0.01, 0.05), "fxr_swap": (0.005, 0.04)}
        ctrl[k] = (-0.001, 0.02)
        lab, why = FF.label_cell(_good(candidate="ens", controls=ctrl), 0.001, 72)
        assert lab == "Above, not robust" and f"not beaten: {k}" in why
    lab, why = FF.label_cell(_good(candidate="ens", controls={"fxr_noset": (0.01, 0.05)}), 0.001, 72)
    assert lab == "Above, not robust" and "fxr_swap" in why


def test_single_cells_must_beat_the_matched_controls_too():
    """Amendment §3.6; review of addendum_01, F4: C-single cells must beat fxr_noset / fxr_swap as well."""
    lab, why = FF.label_cell(_good(candidate="single", controls={"fxr_noset": (-0.5, -0.1),
                                                                 "fxr_swap": (0.01, 0.02)}), 0.001, 72)
    assert lab == "Below" and "fxr_noset" in why
    lab, why = FF.label_cell(_good(candidate="single", controls={"fxr_noset": (-0.01, 0.03),
                                                                 "fxr_swap": (0.01, 0.02)}), 0.001, 72)
    assert lab == "Above, not robust" and "not beaten: fxr_noset" in why
    lab, why = FF.label_cell(_good(candidate="single", controls={}), 0.001, 72)
    assert lab == "Above, not robust" and "fxr_noset, fxr_swap" in why


def test_fz_needs_the_transfer_condition():
    assert FF.label_cell(_good(track="F-Z"), 0.001, 72)[0] == "First-in-class"
    lab, why = FF.label_cell(_good(track="F-Z", own_ci_low=-0.05), 0.001, 72)
    assert lab == "Above, not robust" and "transfer condition" in why
    assert FF.label_cell(_good(track="F-A", own_ci_low=-0.05), 0.001, 72)[0] == "First-in-class"


def test_below_is_checked_first_and_names_every_comparator():
    c = _good(listed={**{n: (0.01, 0.09) for n in LISTED}, "lgbm_full_tuned_2a": (-0.04, -0.01),
                      "memlm": (-0.03, -0.001)})
    lab, why = FF.label_cell(c, 0.001, 72)                 # Holm-rejected against the per-target comparator
    assert lab == "Below" and "lgbm_full_tuned_2a" in why and "memlm" in why
    lab, why = FF.label_cell(_good(delta=-0.03, ci_low=-0.05, ci_high=-0.01, p_two_sided=0.001), 1.0, 72)
    assert lab == "Below" and "the per-target comparator" in why
    ens = _good(candidate="ens", controls={"fxr_noset": (-0.02, -0.005), "fxr_swap": (0.0, 0.01)})
    lab, why = FF.label_cell(ens, 0.001, 72)
    assert lab == "Below" and "fxr_noset" in why


def test_signature_sentence_needs_the_switch_beaten():
    for v, want in ((0.004, FF.SIGNATURE_YES), (0.0, FF.SIGNATURE_NO), (-0.01, FF.SIGNATURE_NO),
                    (math.nan, FF.SIGNATURE_NO)):
        for cand in ("single", "ens"):
            lab, why = FF.label_cell(_good(candidate=cand, switch_ci_low=v), 0.001, 72)
            assert lab.startswith("First-in-class") and f"; {want}; " in why      # C4: the claim texts follow


def test_rows_4_and_5_and_not_estimable():
    wide = _good(delta=0.004, ci_low=-0.03, ci_high=0.04, p_two_sided=0.6)
    lab, why = FF.label_cell(wide, 0.9, 72)
    assert lab == "Inconclusive (underpowered)" and "m = 72" in why
    narrow = _good(delta=0.001, ci_low=-0.004, ci_high=0.006, p_two_sided=0.7)
    assert FF.realised_mde(narrow, 72) < FF.SESOI
    assert FF.label_cell(narrow, 0.9, 72)[0] == "Competitive"
    assert FF.label_cell(_good(delta=math.nan), 0.9, 72)[0] == "Not estimable"
    assert FF.label_cell(_good(confirmatory=False), None, 72)[0] == "Descriptive"


def test_descriptive_cells_are_outside_the_family():
    conf = [_good(target=f"t{i}", p_two_sided=p) for i, p in enumerate((0.001, 0.01, 0.02))]
    desc = [_good(target=f"d{i}", confirmatory=False, p_two_sided=1e-9) for i in range(5)]
    a, b = FF.label_all(conf, 3), FF.label_all(conf + desc, 3)
    assert [r["p_holm"] for r in a] == [r["p_holm"] for r in b[:3]]
    assert all(r["family_size_fixed"] == 3 for r in b) and all(r["p_holm"] is None for r in b[3:])
    assert all(r["label"] == "Descriptive" for r in b[3:])


def test_holm_uses_the_g4_fixed_family_and_absent_cells_count_with_p_one():
    """Rulings §2.2 / review F5: membership is fixed at G4; a family cell missing at the look still counts."""
    conf = [_good(target=f"t{i}", p_two_sided=p) for i, p in enumerate((0.001, 0.01, 0.02))]
    small, fixed = FF.family_pvalues(conf, 3), FF.family_pvalues(conf, 10)
    assert all(fixed[i] >= small[i] for i in small) and fixed[0] == pytest.approx(0.01)       # 10 × 0.001
    with pytest.raises(ValueError):
        FF.family_pvalues(conf, 2)
    rows = FF.label_all(conf + [_good(target="x", delta=math.nan)], 10)
    assert {r["family_size_fixed"] for r in rows} == {10} and {r["family_size_realised"] for r in rows} == {3}


def test_r3_row4_multiplier_uses_the_g4_fixed_family():
    """Re-check R3 (amendment §1.2): the row-4 MDE multiplier is M(m_fixed), not M(realised)."""
    wide = _good(delta=0.004, ci_low=-0.0060, ci_high=0.0140, p_two_sided=0.6)    # width 0.020
    assert FF.realised_mde(wide, 1) < FF.SESOI < FF.realised_mde(wide, 72)
    rows = FF.label_all([wide], 72)                                               # one realised cell, m fixed at 72
    assert rows[0]["label"] == "Inconclusive (underpowered)" and "m = 72" in rows[0]["reason"]


def test_r8_switch_copy_equals_ftrack():
    from sentinel.models.bioassess import ftrack as F

    assert FF.SWITCH == dict(F.SWITCHES["signature"])


def test_switch_identity_and_the_sota_route():
    """Review F11: the switch CI must come from #1 (F-A / F-T) or #10 (F-Z); B4: a voided route reads SOTA."""
    with pytest.raises(ValueError, match="signature switch"):
        FF.label_cell(_good(track="F-Z", switch_name="ma_inv"), 0.001, 72)
    with pytest.raises(ValueError):
        FF.label_cell(_good(switch_name=""), 0.001, 72)
    assert FF.label_cell(_good(track="F-Z"), 0.001, 72)[0] == "First-in-class"
    lab, why = FF.label_cell(_good(route="sota"), 0.001, 72)
    assert lab == "SOTA" and why == "SOTA (M5-F, F-A, pooled_r2); " + FF.claim_suffix() and FF.SIGNATURE_YES not in why


def test_target_level_needs_row1_on_one_metric_and_not_below_on_the_other():
    def rows(l1, l2):
        return [{"track": "F-A", "target": "ph", "candidate": "single", "metric": "pooled_r2", "label": l1},
                {"track": "F-A", "target": "ph", "candidate": "single", "metric": "r2_anomaly", "label": l2}]
    assert FF.target_level(rows("First-in-class", "Competitive"))[("F-A", "ph", "single")]
    assert not FF.target_level(rows("First-in-class", "Below"))[("F-A", "ph", "single")]
    assert not FF.target_level(rows("Above, not robust", "Competitive"))[("F-A", "ph", "single")]
    assert FF.target_level(rows("Below", "First-in-class"))[("F-A", "ph", "single")] is False
    one = rows("First-in-class", "Competitive")[:1]                    # the other metric's row is missing
    assert FF.target_level(one)[("F-A", "ph", "single")] is False


def test_main_refuses_until_the_look_orchestration_is_pinned(capsys):
    assert FF.main() == 2 and "Refusing to run" in capsys.readouterr().err
