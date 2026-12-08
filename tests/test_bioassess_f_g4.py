# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M5-F G4 materials: the §4 merge rule and the A3 power formula (amendment §4.3). Fixtures only."""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _g4():
    spec = importlib.util.spec_from_file_location("bioassess_f_g4", ROOT / "scripts/eval/bioassess_f_g4.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["bioassess_f_g4"] = m
    spec.loader.exec_module(m)
    return m


def _groups(counts: dict) -> dict:
    """group -> set of distinct cluster ids, ``counts[g]`` of them (no sharing across groups)."""
    return {g: {f"{g}_{i}" for i in range(n)} for g, n in counts.items()}


def test_no_merge_when_every_group_is_large_enough():
    G = _g4()
    unit, merges = G.merge_units(_groups({f"G{i}": 150 for i in range(1, 9)}))
    assert merges == [] and len(set(unit.values())) == 8


def test_smallest_merges_with_its_level1_partner_first_and_ties_take_the_lower_group():
    G = _g4()
    c = {f"G{i}": 300 for i in range(1, 9)}
    c.update(G3=40, G6=40)
    unit, merges = G.merge_units(_groups(c))
    assert merges[0]["unit"] == ["G3"] and merges[0]["result"] == ["G3", "G4"]     # tie 40/40: lower group first
    assert unit["G6"] == "G5+G6" and len(set(unit.values())) == 6


def test_a_still_small_merged_unit_goes_to_the_next_level_and_counts_are_distinct_clusters():
    G = _g4()
    c = _groups({"G1": 30, "G2": 30, "G3": 200, "G4": 200, "G5": 200, "G6": 200, "G7": 200, "G8": 200})
    c["G2"] = c["G2"] | {"G1_0", "G1_1"}                     # two clusters straddle G1 / G2: counted once
    unit, merges = G.merge_units(c)
    assert merges[0]["result"] == ["G1", "G2"] and merges[0]["result_clusters"] == 60
    assert merges[1]["result"] == ["G1", "G2", "G3", "G4"]
    assert len(set(unit.values())) == 5 and unit["G4"] == "G1+G2+G3+G4"


def test_power_formula_matches_amendment_4_3():
    G = _g4()
    se = {"ph": 0.010, "cond": 0.008, "chloride": 0.015, "no3n": 0.007, "nh4n": 0.006, "po4p": 0.006}
    n_cl = {("F-A", "ph"): 2149, ("F-A", "log10_tp"): 800, ("F-T", "log10_nh4n"): 500}
    n_op = {("F-A", "ph"): 4298, ("F-A", "log10_tp"): 1600, ("F-T", "log10_nh4n"): 900}
    rows = {(r["track"], r["target"], r["metric"]): r for r in G.power_table(n_cl, n_op, se)}
    ph = rows[("F-A", "ph", "pooled_r2")]
    assert ph["mde_icc1"] == pytest.approx(4.233 * 0.010) and ph["confirmatory"] is False      # 0.0423 > 0.02
    tp = rows[("F-A", "log10_tp", "r2_anomaly")]
    assert tp["anchor"] == "largest of the six" and tp["se_anchor"] == 0.015
    assert tp["mde_icc1"] == pytest.approx(4.233 * 0.015 * math.sqrt(2149 / 800))
    assert tp["mde_sensitivity"] == pytest.approx(tp["mde_icc1"] * math.sqrt(3.78 / 2.0))
    nh4 = rows[("F-T", "log10_nh4n", "pooled_r2")]
    assert nh4["confirmatory"] is False                      # below the 650-cluster gate whatever the MDE
    assert rows[("F-A", "ph", "r2_anomaly")]["mde_icc1"] == ph["mde_icc1"]          # one anchor, both metrics
    assert G.anchor_key("log10_cond") == "cond" and G.anchor_key("do_sat") is None
