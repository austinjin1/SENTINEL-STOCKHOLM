# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Round-3 amendment (``docs/preregistration/hydromet_round3_amendment.md`` §3): the G-D1b "no reading" boundary.

The protocol text says a cell **at or below** half the power minimum (G_eff <= 4.0) decides nothing, not even
direction; the lead ruled on 2026-12-07 that the text governs. Synthetic group counts only; no EA value."""

from sentinel.hydromet_sota import ea_split as ES


def _cell(n_by_group):
    return ES.min_groups(n_by_group)


def test_no_reading_constant_is_half_the_minimum():
    assert ES.G_EFF_NO_READING == ES.G_EFF_MIN / 2.0 == 4.0


def test_cell_exactly_at_half_the_minimum_decides_nothing():
    cell = _cell({"a": 1, "b": 1, "c": 1, "d": 1})            # G_eff = 16 / 4 = 4.0 exactly
    assert cell["G_eff"] == 4.0
    for better in (True, False):
        g = ES.gate_g_d1b(cell, better)
        assert g["outcome"] == "no_reading", g["outcome"]
        assert "decides nothing at all" in g["disclosure"]


def test_cell_just_above_half_the_minimum_is_read_for_direction_only():
    cell = _cell({"a": 1, "b": 1, "c": 1, "d": 1, "e": 1})    # G_eff = 5.0
    assert cell["G_eff"] > ES.G_EFF_NO_READING and cell["below_power_minimum"]
    assert ES.gate_g_d1b(cell, True)["outcome"] == "proceed"
    assert ES.gate_g_d1b(cell, False)["outcome"] == "blocked"
    assert ES.gate_g_d1b(cell, True)["direction_only"] is True


def test_cell_just_below_half_the_minimum_decides_nothing():
    cell = _cell({"a": 3, "b": 1, "c": 1, "d": 1})            # G_eff = 36 / 12 = 3.0
    assert ES.gate_g_d1b(cell, True)["outcome"] == "no_reading"
