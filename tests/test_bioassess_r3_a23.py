# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Addendum_23 (M5-F round 3): the French freeze-candidate writer. Every test fails on addendum_22 (the writer does
not exist there). Synthetic records only; nothing is fitted and no registry row is written."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WRITER = ROOT / "scripts/eval/bioassess_f_freeze_candidate.py"


def _mod(monkeypatch, tmp_path):
    from sentinel.core import paths

    spec = importlib.util.spec_from_file_location("bioassess_f_freeze_candidate", WRITER)
    M = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = M                     # the a21a lesson: a spec-loaded module is registered
    spec.loader.exec_module(M)
    monkeypatch.setattr(M, "FDEV", tmp_path / "fdev")
    monkeypatch.setattr(M, "UKDEV", tmp_path / "ukdev")
    (tmp_path / "fdev").mkdir(exist_ok=True)
    (tmp_path / "ukdev").mkdir(exist_ok=True)
    return M


def _inputs(M, tmp_path, power_cells=None):
    (M.FDEV / "dev_decisions.json").write_text(json.dumps({
        "c_single": {"F-A": "ma_full", "F-T": "ma_full"}, "ens_f_member": "ma_full",
        "g7": {"F-A": {"pass": False}, "F-T": {"pass": False}},
        "g6": {"fires": False, "disclosure": "the best of the comparators actually run"},
        "switches": {"F-A": {"K-DIA": False}}, "switches_not_evaluable": [],
        "family": {"m": 20, "n_confirmatory_cells": 10}}))
    (M.UKDEV / "fz_switch_rule.json").write_text(json.dumps({"rule": "K-DIA on the UK-design score",
                                                            "selection_score": {"ma_zs": 0.36, "ma_zs_inv": 0.34}}))
    (M.UKDEV / "fz_kill_rule.json").write_text(json.dumps({"fires": False}))
    for k in ("F-A", "F-T", "F-Z"):
        (M.FDEV / f"look_comparators_{k}.json").write_text(json.dumps({
            "variant": {"t": {"wapls2": "wapls2"}}, "listed": {"t": ["wapls2"]},
            "per_target": {"t": {"pooled_r2": {"comparator": "wapls2", "variant": "wapls2", "dev_value": 0.3,
                                               "tied_within_0.002": ["wapls2"]}}},
            "families": {"wapls2": ["wapls2"]}}))
        (M.FDEV / f"not_compared_{k}.json").write_text(json.dumps({
            "not_compared": {"memlmc_authors": "cost"}, "label": "best among the published methods for this task",
            "comparator_set": "Comparator set: ...", "claim_texts": ["a", "b"], "d4_disclosure": "D-4 ..."}))
    for k in ("F-A", "F-T", "F-Z"):
        (M.FDEV / f"replicates_{k}.json").write_text(json.dumps({
            "complete": {"ma_full": {"0": True, "1": True, "2": True}}, "missing": [], "seeds": [0, 1, 2],
            "ensemble_rule": "an ensemble's seed s is the mean of its members at seed s (protocol §7)"}))
    cells = power_cells if power_cells is not None else [
        {"track": "F-Z", "target": "log10_no3n_mg_l__pm30d", "metric": "pooled_r2", "confirmatory": True,
         "descriptive_reason": None},
        {"track": "F-Z", "target": "log10_nh4n_mg_l__pm30d", "metric": "pooled_r2", "confirmatory": True,
         "descriptive_reason": None},
        {"track": "F-A", "target": "ph__pm30d", "metric": "pooled_r2", "confirmatory": False,
         "descriptive_reason": "underpowered"}]
    return {"cells": cells}


def _build(M, tmp_path, monkeypatch, power=None):
    monkeypatch.setattr(M, "artifacts_block", lambda extra=(): {"x": "y"})
    monkeypatch.setattr(M.TL, "verify_artifacts", lambda rec: None)
    monkeypatch.setattr(M.TL, "make_data_pins", lambda: {"uk": {"manifest": "m"}})
    monkeypatch.setattr(M.TL, "make_snapshot", lambda rel: {"dir": "d", "tree_sha256": "t", "files": {}})
    monkeypatch.setattr(M.TL, "scoring_code_sha256", lambda: "s" * 64)
    monkeypatch.setattr(M.FS, "split_units", lambda *a, **k: {"units": ["G1"]})
    monkeypatch.setattr(M, "look_budget", lambda: {"development_job_hours_spent": 1.0, "cap_job_hours": 1100.0})
    p = power if power is not None else _inputs(M, tmp_path)
    monkeypatch.setattr(M, "_read", lambda path: (p if str(path).endswith("power_f_v1.json")
                                                  else json.loads(Path(path).read_text())))
    return M.build("f" * 64)


# ------------------------------------------------------------------------------------- the key set and the guard
def test_a23_the_record_keys_are_exactly_freeze_keys_with_no_removable_marker(monkeypatch, tmp_path):
    M = _mod(monkeypatch, tmp_path)
    rec = _build(M, tmp_path, monkeypatch)
    assert set(rec) == set(M.TL.FREEZE_KEYS) | {"artifacts"}
    for banned in ("NOT_A_FREEZE", "pending", "candidate", "partial_rehearsal_only", "governing_sha256"):
        assert banned not in rec                       # the guard compares key for key; nothing may be removed later
    assert rec["status"] == "candidate"                # lowercase: the guard tests != "frozen"
    assert rec["seeds"] == [0, 1, 2] and rec["alpha"] == 0.05
    assert rec["n_boot_confirmatory"] == 10000 and rec["n_boot"] == 2000


def test_a23_holm_family_is_the_stamped_maximum_and_m_rides_separately(monkeypatch, tmp_path):
    from sentinel.models.bioassess import ftrack as F

    M = _mod(monkeypatch, tmp_path)
    rec = _build(M, tmp_path, monkeypatch)
    assert rec["holm_family"] == int(F.HOLM_FAMILY) == 72       # what the look's guard compares
    fam = rec["candidates"]["family"]
    assert fam["realised_m"] == 20 and fam["n_confirmatory_cells"] == 10
    assert fam["stamped_maximum_holm_family"] == 72 and rec["holm_family"] != fam["realised_m"]
    assert "never substituted" in fam["note"] and FAMILY_FRAGMENT in fam["rule"]


FAMILY_FRAGMENT = "fixed from the masks at G4 and does not change if the realised count is lower"


# ------------------------------------------------------------- the lead's ruling on the addendum_13 interaction
def test_a23_an_fz_cell_of_the_four_analytes_is_label_ineligible_and_stays_in_the_family(monkeypatch, tmp_path):
    M = _mod(monkeypatch, tmp_path)
    rec = _build(M, tmp_path, monkeypatch)
    cells = {(c["track"], c["target"], c["metric"]): c for c in rec["candidates"]["cells"]}
    no3n = cells[("F-Z", "log10_no3n_mg_l__pm30d", "pooled_r2")]
    assert no3n["confirmatory"] is True                      # it stays in the family: m never shrinks
    assert no3n["label_eligible"] is False
    assert no3n["reason"] == M.NO_LABEL_QUOTE and "carry no label this round" in no3n["reason"]
    assert no3n["source"] == M.NO_LABEL_SOURCE and "addendum_13" in no3n["source"]
    assert no3n["ruling_row"] == "9cf322dbc3da" and no3n["ruling"].endswith("fz_no3n_interaction_20261215.md")
    for frag in ("both records are kept and neither overrides the other", "row 9cf322dbc3da",
                 "addendum_13 governs the label", "the power file governs the family", "holm_family 72",
                 "the realised m 20", "fixed at G4", "never a SOTA or first-in-class phrase"):
        assert frag in no3n["interaction"], frag
    assert "awaits" not in no3n["interaction"]
    assert no3n["confirmatory_source"].endswith("(stamped with the G4 row)")
    nh4n = cells[("F-Z", "log10_nh4n_mg_l__pm30d", "pooled_r2")]
    assert nh4n["confirmatory"] is True and nh4n["label_eligible"] is True   # ammonium: explicitly unaffected
    assert "interaction" not in nh4n
    assert rec["candidates"]["label_ineligible_cells"] == ["F-Z/log10_no3n_mg_l__pm30d/pooled_r2"]
    for a in ("ph", "log10_cond", "log10_no3n", "log10_po4p"):
        assert M.label_eligibility("F-Z", a + "__pm30d")["label_eligible"] is False
        assert M.label_eligibility("F-A", a + "__pm30d")["label_eligible"] is True       # F-A/F-T unaffected
    assert M.label_eligibility("F-Z", "log10_chloride_mg_l__pm30d")["label_eligible"] is True


# ------------------------------------------------------------------------------------------------ the contents
def test_a23_the_record_carries_the_comparators_the_claims_and_the_ea_sentence(monkeypatch, tmp_path):
    M = _mod(monkeypatch, tmp_path)
    rec = _build(M, tmp_path, monkeypatch)
    c = rec["comparators"]
    for k in ("F-A", "F-T", "F-Z"):
        assert c[k]["per_target"]["t"]["pooled_r2"]["tied_within_0.002"] == ["wapls2"]
        assert c[k]["label"] == "best among the published methods for this task"
        assert c[k]["d4_disclosure"].startswith("D-4")
        assert c[k]["not_compared"] == {"memlmc_authors": "cost"}
    assert c["F-Z"]["controls"] == ["fzr_noset", "fzr_swap"] and c["F-A"]["controls"] == ["fxr_noset", "fxr_swap"]
    assert c["ea_sentence"] == "M5-F reads no EA Hydrology-API sonde row (`ea_england_allocation.md`)"
    assert "no comparator and no variant is chosen at test" in c["rule"]
    cand = rec["candidates"]
    assert cand["F-A"]["c_single"] == "ma_full" and cand["F-A"]["g7_pass"] is False
    assert cand["F-Z"]["c_ens"] == "ens_zs" and cand["F-Z"]["ens_member"] == "ma_zs"
    assert cand["F-A"]["switch"] == "ma_inv" and cand["F-Z"]["switch"] == "ma_zs_inv"
    assert "dev_decisions.json" in cand["selection_source"]
    assert "seeds 0, 1, 2" in cand["seeds_rule"]
    # the recorded members VALUE, per track, not merely non-emptiness: a wrong-but-non-empty list used to pass
    from sentinel.models.bioassess import fdev as FV

    assert cand["F-A"]["members"] == list(FV.MEMBERS_F) == ["f_rf_member", "f_lgbm_member"]
    assert cand["F-T"]["members"] == list(FV.MEMBERS_F)
    assert cand["F-Z"]["members"] == list(FV.MEMBERS_B2) == ["b2_rf_zs", "b2_lgbm_zs"]
    assert cand["F-A"]["members"] != cand["F-Z"]["members"]         # the tracks' lists are not interchangeable
    assert cand["F-Z"]["ens_member"] not in cand["F-Z"]["members"]  # the BioSet-MA member is not a B1 member


def test_a23_a_missing_input_or_artifact_refuses(monkeypatch, tmp_path):
    M = _mod(monkeypatch, tmp_path)
    with pytest.raises(SystemExit, match="missing input"):
        M._read(M.FDEV / "dev_decisions.json")
    _inputs(M, tmp_path)
    monkeypatch.setattr(M.TL, "make_data_pins", lambda: {})
    monkeypatch.setattr(M.TL, "make_snapshot", lambda rel: {})
    monkeypatch.setattr(M.TL, "scoring_code_sha256", lambda: "s" * 64)
    monkeypatch.setattr(M.FS, "split_units", lambda *a, **k: {"units": ["G1"]})
    monkeypatch.setattr(M, "look_budget", lambda: {})
    monkeypatch.setattr(M, "artifacts_block", lambda extra=(): {})
    with pytest.raises(M.TL.SingleLookError, match="record lists no artifacts"):
        M.TL.verify_artifacts({"artifacts": {}})     # ftestlook refuses an empty map
    with pytest.raises(M.TL.SingleLookError, match="artifacts changed or missing"):
        M.TL.verify_artifacts({"artifacts": {str(tmp_path / "nope.json"): "0" * 64}})


# ------------------------------------------------------- the look refuses a label there even if its gates pass
def _final():
    spec = importlib.util.spec_from_file_location("bioassess_f_final_a23", ROOT / "scripts/eval/bioassess_f_final.py")
    FF = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = FF
    spec.loader.exec_module(FF)
    return FF


def _good(FF, **kw):
    base = dict(track="F-Z", target="log10_no3n_mg_l__pm30d", metric="pooled_r2", candidate="single",
                confirmatory=True, delta=0.05, ci_low=0.01, ci_high=0.09, p_two_sided=0.001,
                seed_deltas={0: 0.05, 1: 0.04, 2: 0.06}, n_region_units=8, region_ci_low=0.01,
                listed={"wapls2": (0.01, 0.1)}, controls={"fxr_noset": (0.01, 0.1), "fxr_swap": (0.01, 0.1)},
                switch_ci_low=0.01, switch_name="ma_zs_inv", own_ci_low=0.01)     # F-Z transfer condition
    return FF.Cell(**{**base, **kw})


def test_a23_the_look_refuses_a_label_on_an_ineligible_cell_even_when_its_gates_pass():
    """Lead ruling of 2026-12-15, row 9cf322dbc3da: F-Z nitrate-N carries no label on either metric, whatever the
    look shows. The cell is still reported, with its numbers, under Competitive wording."""
    FF = _final()
    reason = "the F-Z cells of those four analytes carry no label this round"
    for metric in ("pooled_r2", "r2_anomaly"):
        for route, would in (("first-in-class", "First-in-class"), ("sota", "SOTA")):
            ok = _good(FF, metric=metric, route=route)
            assert FF.label_cell(ok, 0.001, 20)[0] == would                  # eligible: the gates decide
            no = _good(FF, metric=metric, route=route, label_eligible=False, label_ineligible_reason=reason)
            held = [None]
            lab, why = FF.label_cell(no, 0.001, 20, withheld=held)
            assert lab == "Competitive" and lab not in FF.POSITIVE
            assert "carries no label this round" in why and reason in why
            assert held[0] == would                      # the NAME is recorded for the record, not in the reason
            for banned in ("First-in-class", "SOTA", "State of the art", "First in class",
                           "best among the published methods", "Comparator set:"):
                assert banned not in why, (banned, why)  # no claim text and no positive wording leaks (ruling)
    ens = _good(FF, candidate="ens", label_eligible=False, label_ineligible_reason=reason)
    assert FF.label_cell(ens, 0.001, 20)[0] == "Competitive"
    # the cell stays in the family: Holm still adjusts it, and a loss is still reported as a loss
    below = _good(FF, delta=-0.05, ci_low=-0.09, ci_high=-0.01, label_eligible=False,
                  label_ineligible_reason=reason)
    assert FF.label_cell(below, 1.0, 20)[0] == "Below"
    cells = [_good(FF, label_eligible=False, label_ineligible_reason=reason), _good(FF, metric="r2_anomaly")]
    rows = FF.label_all(cells, 20)
    assert [r["label"] for r in rows] == ["Competitive", "First-in-class"]
    assert all(r["p_holm"] is not None for r in rows)                        # both carry a Holm-adjusted p-value


def test_a23_no_row_of_an_ineligible_cell_carries_a_positive_phrase_anywhere(monkeypatch, tmp_path):
    """Lead ruling 9cf322dbc3da and the reviewer's finding 2: the row `label_all` writes for an ineligible cell must
    carry no SOTA or First-in-class sentence ANYWHERE, the reason included. The withheld name lives in its own field,
    which no report renders."""
    FF = _final()
    reason = "the F-Z cells of those four analytes carry no label this round"
    cells = [_good(FF, metric=m, label_eligible=False, label_ineligible_reason=reason)
             for m in ("pooled_r2", "r2_anomaly")] + [_good(FF, track="F-A", metric="pooled_r2",
                                                              switch_name="ma_inv")]
    rows = FF.label_all(cells, 20)
    for r in rows[:2]:
        assert r["label"] == "Competitive" and r["label_eligible"] is False
        assert r["withheld_label"] == "First-in-class"             # recorded, in its own field
        rendered = " ".join(str(v) for k, v in r.items() if k != "withheld_label")
        for banned in ("First-in-class", "First in class", "SOTA", "State of the art",
                       "best among the published methods", "Comparator set:", "TabPFN"):
            assert banned not in rendered, (banned, r)
        assert r["p_holm"] is not None                             # still in the family, still Holm-adjusted
    assert rows[2]["label"] == "First-in-class" and rows[2]["withheld_label"] is None
    assert rows[2]["label_eligible"] is True


def test_a23_an_ineligible_underpowered_cell_is_not_relabelled(monkeypatch, tmp_path):
    """Mutation X1: rewriting every label of an ineligible cell, not only the positive ones. An underpowered cell
    keeps its own wording, since 'Inconclusive (underpowered)' is not a positive label."""
    FF = _final()
    reason = "the F-Z cells of those four analytes carry no label this round"
    kw = dict(delta=0.001, ci_low=-0.05, ci_high=0.05, p_two_sided=0.9, region_ci_low=float("nan"))
    held = [None]
    lab, why = FF.label_cell(_good(FF, label_eligible=False, label_ineligible_reason=reason, **kw), 0.9, 20, withheld=held)
    assert lab == "Inconclusive (underpowered)" and held[0] is None and "realised Holm-worst MDE" in why
    assert "carries no label this round" not in why
    lab2, _ = FF.label_cell(_good(FF, **kw), 0.9, 20)
    assert lab2 == lab                                             # identical to the eligible cell's own label
    # and a loss keeps "Below" (the lead confirmed: only the POSITIVE labels are blocked)
    below = dict(delta=-0.05, ci_low=-0.09, ci_high=-0.01)
    assert FF.label_cell(_good(FF, label_eligible=False, label_ineligible_reason=reason, **below), 1.0, 20)[0] == "Below"


def test_a23_the_key_set_guard_refuses_a_missing_or_an_extra_freeze_key(monkeypatch, tmp_path):
    """The WRITER's own guard is exercised, both ways, by moving the goalposts: `TL.FREEZE_KEYS` is monkeypatched so
    the record the writer builds is missing a required key, or carries one too many. The earlier version of this test
    reimplemented the check and asserted its own copy, which left the writer's guard revertible with the suite green
    (the reviewer's finding; the same shape as the checkpoint sidecar in addendum_22)."""
    M = _mod(monkeypatch, tmp_path)
    _build(M, tmp_path, monkeypatch)                     # the happy path first, with the real FREEZE_KEYS
    for extra_key in ("a_key_the_writer_never_builds", "pending"):     # the writer is missing a required key
        monkeypatch.setattr(M.TL, "FREEZE_KEYS", tuple(M.TL.FREEZE_KEYS) + (extra_key,))
        with pytest.raises(SystemExit, match=f"missing \\['{extra_key}'\\]"):
            _build(M, tmp_path, monkeypatch)
        monkeypatch.undo()
        M = _mod(monkeypatch, tmp_path)
    for dropped in ("seeds", "holm_family", "comparators", "alpha"):   # the writer carries one too many
        monkeypatch.setattr(M.TL, "FREEZE_KEYS", tuple(k for k in M.TL.FREEZE_KEYS if k != dropped))
        with pytest.raises(SystemExit, match=f"extra \\['{dropped}'\\]"):
            _build(M, tmp_path, monkeypatch)
        monkeypatch.undo()
        M = _mod(monkeypatch, tmp_path)


def test_a23_the_replicate_manifests_are_required_and_the_dry_run_writes_nothing(monkeypatch, tmp_path):
    """The lead: the manifests are a REQUIREMENT, and --dry-run must not write, not even the code snapshot."""
    M = _mod(monkeypatch, tmp_path)
    _inputs(M, tmp_path)
    (M.FDEV / "replicates_F-T.json").unlink()
    with pytest.raises(SystemExit, match="missing input"):
        M.replicates_block()
    (M.FDEV / "replicates_F-T.json").write_text(json.dumps({
        "complete": {"ma_full": {"0": True, "1": False, "2": False}}, "missing": ["ma_full:seed1"],
        "seeds": [0, 1, 2], "ensemble_rule": "..."}))
    with pytest.raises(SystemExit, match=r"replicate seeds are not complete"):
        M.replicates_block()
    rec = _build(M, tmp_path, monkeypatch)               # the fixture's manifests are complete
    assert rec["candidates"]["replicates"]["F-A"]["missing"] == []
    taken = {}
    monkeypatch.setattr(M.TL, "make_snapshot", lambda rel: taken.setdefault("called", True) or {"dir": "d"})
    monkeypatch.setattr(M, "_read", lambda path: (_inputs(M, tmp_path) if str(path).endswith("power_f_v1.json")
                                                  else json.loads(Path(path).read_text())))
    monkeypatch.setattr(M, "artifacts_block", lambda extra=(): {"x": "y"})
    monkeypatch.setattr(M.TL, "verify_artifacts", lambda rec: None)
    monkeypatch.setattr(M.TL, "make_data_pins", lambda: {})
    monkeypatch.setattr(M.TL, "scoring_code_sha256", lambda: "s" * 64)
    monkeypatch.setattr(M.FS, "split_units", lambda *a, **k: {"units": ["G1"]})
    monkeypatch.setattr(M, "look_budget", lambda: {})
    dry = M.build("f" * 64, snapshot=False)
    assert "called" not in taken and dry["code_snapshot"] == {"dry_run": "not taken; --dry-run writes nothing"}
    # and the WIRING: main() must pass snapshot=False and write no file (the reviewer: the call went to build only)
    from sentinel.models.bioassess import ftrack as F

    monkeypatch.setattr(F, "assert_codepin", lambda sha: None)
    monkeypatch.setattr(F, "assert_g4", lambda *a, **k: {"ok": True})
    seen = {}
    def _fake_build(sha, snapshot=True):
        seen["snapshot"] = snapshot                      # the fields main() prints, so the wiring is what is tested
        return {"status": "candidate", "holm_family": 72, "artifacts": {"x": "y"},
                "candidates": {"family": {"realised_m": 20}, "label_ineligible_cells": []}}

    monkeypatch.setattr(M, "build", _fake_build)
    out = tmp_path / "candidate.json"
    monkeypatch.setattr(sys, "argv", ["w", "--codepin-sha", "f" * 64, "--out", str(out), "--dry-run"])
    assert M.main() == 0
    assert seen["snapshot"] is False and not out.exists()          # nothing written at all
    seen.clear()
    monkeypatch.setattr(sys, "argv", ["w", "--codepin-sha", "f" * 64, "--out", str(out)])
    assert M.main() == 0
    assert seen["snapshot"] is True and out.is_file()              # a real run writes, and takes the snapshot
