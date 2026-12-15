# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Addendum_24 (M5-F round 3): the lead's novelty pass of 2026-12-15 (row 5aca0a17e7da) and its ruling on the
signature clause under T-1 (row 123a88bd5ed9). Wording only: no gate, threshold, family, estimand or committed
effect moves, and the stamped route and amendment files are not edited. Each test fails on addendum_23. Synthetic
records only."""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

RULING = ROOT / "docs/preregistration/bioassess_round3_lead_ruling_signature_clause_20261215.md"
PASS = ROOT / "docs/novelty_checks/bioassess_round3_lead_pass_20261215.md"


def _final():
    spec = importlib.util.spec_from_file_location("bioassess_f_final_a24", ROOT / "scripts/eval/bioassess_f_final.py")
    FF = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = FF
    spec.loader.exec_module(FF)
    return FF


def _cell(FF, **kw):
    base = dict(track="F-A", target="t", metric="pooled_r2", candidate="single", confirmatory=True, delta=0.05,
                ci_low=0.01, ci_high=0.09, p_two_sided=0.001, seed_deltas={0: 0.05, 1: 0.04, 2: 0.06},
                n_region_units=8, region_ci_low=0.01, listed={"wapls2": (0.01, 0.1)},
                controls={"fxr_noset": (0.01, 0.1), "fxr_swap": (0.01, 0.1)}, switch_ci_low=0.01,
                switch_name="ma_inv", own_ci_low=0.01)
    return FF.Cell(**{**base, **kw})


# ------------------------------------------------------------------------------- T-1: the clause's new wording
def test_a24_the_signature_clause_names_assemblage_composition_and_records_the_stamped_original():
    FF = _final()
    assert FF.SIGNATURE_YES == "from the joint invertebrate + diatom assemblage composition."
    assert FF.SIGNATURE_NO == "the contribution of the second assemblage's composition was not shown."
    assert FF.SIGNATURE_STAMPED_ORIGINAL == "using the joint invertebrate + diatom signature"
    assert "composition" in FF.SIGNATURE_YES and "signature" not in FF.SIGNATURE_YES
    ruling = RULING.read_text()                       # the wording is the ruling's, verbatim
    flat = " ".join(ruling.replace("*", "").split())
    assert FF.SIGNATURE_YES.rstrip(".") in flat and FF.SIGNATURE_NO.rstrip(".") in flat
    assert FF.SIGNATURE_STAMPED_ORIGINAL in ruling


def test_a24_the_stamped_route_and_amendment_files_are_not_edited():
    """Ruling item 1: the stamped files stay 0444 and byte-identical, and still carry the original clause."""
    import stat

    for rel in ("docs/preregistration/bioassess_round3_route.md",
                "docs/preregistration/bioassess_round3_amendment.md"):
        f = ROOT / rel
        assert f.is_file() and not (f.stat().st_mode & stat.S_IWUSR), rel        # 0444
        # the clause is line-wrapped in both stamped files, so compare on collapsed whitespace
        assert "using the joint invertebrate + diatom signature" in " ".join(f.read_text().split()), rel
    for f in (RULING, PASS):
        assert f.is_file() and not (f.stat().st_mode & stat.S_IWUSR), f


# ---------------------------------------------- T-1: the prior-art sentence is mandatory on FIC and SOTA labels
def test_a24_every_first_in_class_and_sota_label_carries_the_prior_art_sentence():
    FF = _final()
    for frag in ("Dorado Guerra et al. 2022", "10.1088/2515-7620/acabb7", "biotic index values from both assemblages",
                 "assemblage composition itself", "leave-region-out \u00d7 time-out"):
        assert frag in FF.PRIOR_ART_SENTENCE, frag
    ruling_flat = " ".join(RULING.read_text().replace("`", "").replace("> ", "").split())
    assert FF.PRIOR_ART_SENTENCE in ruling_flat          # the sentence is the ruling's, verbatim
    for route, want in (("first-in-class", "First-in-class"), ("sota", "SOTA")):
        for cand in ("single", "ens"):
            lab, why = FF.label_cell(_cell(FF, route=route, candidate=cand), 0.001, 20)
            assert lab.startswith(want) or lab == want, (lab, route, cand)
            assert FF.PRIOR_ART_SENTENCE in why, (lab, route, cand)       # adjacent and mandatory
            assert why.index(FF.PRIOR_ART_SENTENCE) < why.index(FF.claim_suffix())
    # it rides whether or not the signature clause is earned
    lab, why = FF.label_cell(_cell(FF, switch_ci_low=-0.5), 0.001, 20)
    assert lab == "First-in-class" and FF.SIGNATURE_NO in why and FF.PRIOR_ART_SENTENCE in why
    lab, why = FF.label_cell(_cell(FF, switch_ci_low=float("nan")), 0.001, 20)
    assert FF.SIGNATURE_NO in why and FF.PRIOR_ART_SENTENCE in why


def test_a24_the_clause_trigger_is_unchanged():
    """Ruling item 3: wording only. The clause is still added only when the candidate beats its signature switch."""
    FF = _final()
    for v, want in ((0.004, FF.SIGNATURE_YES), (0.0, FF.SIGNATURE_NO), (-0.01, FF.SIGNATURE_NO),
                    (float("nan"), FF.SIGNATURE_NO)):
        lab, why = FF.label_cell(_cell(FF, switch_ci_low=v), 0.001, 20)
        assert lab == "First-in-class" and f"; {want} " in why, (v, why)
    with pytest.raises(ValueError, match="signature switch"):             # F11 switch identity still enforced
        FF.label_cell(_cell(FF, switch_name="ma_zs_inv"), 0.001, 20)
    assert FF.SESOI == 0.02 and FF.ALPHA == 0.05 and FF.SEEDS == (0, 1, 2)   # nothing else moved
    assert FF.MIN_REGION_UNITS == 6


# ------------------------------------------------------------------------------------------- T-2: barred wording
def test_a24_barred_wording_is_refused_in_every_claim_and_label_string():
    FF = _final()
    assert [b.lower() for b in FF.BARRED_WORDING] == list(FF.BARRED_WORDING)      # the list is lowercase
    for b in ("novel model", "novel architecture", "novel method", "new architecture", "first to use",
              "first to infer", "first to combine", "first to predict", "first model to", "novel deep learning",
              "first to exploit", "first application of"):
        assert b in FF.BARRED_WORDING, b
    assert FF.barred_hits("a NOVEL Architecture and the FIRST TO USE both") == ["first to use", "novel architecture"]
    assert FF.barred_hits("nothing here") == []
    texts = {"claim_suffix": FF.claim_suffix(), "prior_art": FF.PRIOR_ART_SENTENCE,
             "signature_yes": FF.SIGNATURE_YES, "signature_no": FF.SIGNATURE_NO}
    for route in ("first-in-class", "sota"):
        for cand in ("single", "ens"):
            texts[f"label_{route}_{cand}"] = FF.label_cell(_cell(FF, route=route, candidate=cand), 0.001, 20)[1]
    for name, text in texts.items():
        assert FF.barred_hits(text) == [], (name, FF.barred_hits(text))
    for lab in FF.LABELS:                                                 # no label NAME is barred wording either
        assert FF.barred_hits(lab) == [], lab


# --------------------------------------------------------------------------------- the candidate's novelty block
def test_a24_the_candidate_records_the_novelty_pass_the_prior_art_and_the_withdrawal_condition(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("bioassess_f_freeze_candidate_a24",
                                                  ROOT / "scripts/eval/bioassess_f_freeze_candidate.py")
    M = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = M
    spec.loader.exec_module(M)
    nb = M.novelty_block()                              # it hash-checks both records against the stamped values
    assert set(nb["records"]) == {
        "docs/novelty_checks/bioassess_round3_lead_pass_20261215.md",
        "docs/preregistration/bioassess_round3_lead_ruling_signature_clause_20261215.md",
        "docs/preregistration/bioassess_round3_lead_ruling_signature_clause_20261215_erratum.md"}
    assert nb["stamp_rows"]["signature_clause_erratum"] == "1eab9fdf3377"      # the authority for the exemption
    assert nb["t2_scan_exemption"]["fields"] == ["t2_no_novel_architecture", "t2_barred_wording"]
    assert "1eab9fdf3377" in nb["t2_scan_exemption"]["authority"]
    assert "removed from the scanned copy, not masked" in nb["t2_scan_exemption"]["rule"]
    ref = nb["t2_stamped_descriptors"]                   # the lead's ruling 7c9dac30a036 on the referral
    assert "7c9dac30a036" in ref["ruling"] and "item 8" in ref["ruling"]
    assert any("amendment.md:69" in f for f in ref["found"]) and any("comparators.md:117" in f for f in ref["found"])
    assert "40338044" in ref["files_not_edited"] and "d65724d0" in ref["files_not_edited"]
    assert "neither is touched" in ref["files_not_edited"]
    assert "SUPERSEDED as a description" in ref["amendment_header"]
    assert "predates the pass and is not a novelty claim" in ref["amendment_header"]
    assert "names a TRACK, not a claim" in ref["amendment_header"]
    assert '"C-single (single model)"' in ref["amendment_header"]            # the admissible gloss
    assert "describes it rather than reproducing it" in ref["amendment_header"]
    for v in ref.values():                      # the record names the location; it never reproduces the parenthetical
        assert "novel model" not in str(v).lower(), v
    assert "parenthetical is never" in ref["amendment_header"]
    assert "NOT altered" in ref["comparators_quotation"]
    assert "NOT extended to stamped governing files" in ref["scan_scope"]
    assert "27 hits, none an emitted claim" in ref["lead_sweep"]
    assert nb["records"]["docs/novelty_checks/bioassess_round3_lead_pass_20261215.md"].startswith("35c78366")
    assert nb["stamp_rows"]["novelty_pass"] == "5aca0a17e7da"
    assert nb["stamp_rows"]["signature_clause_ruling"] == "123a88bd5ed9"
    assert "10.1088/2515-7620/acabb7" in nb["t1_prior_art"]["citation"]
    assert nb["t1_prior_art"]["status"] == "PRIOR ART, not a baseline"
    assert "stamped input sets" in nb["t1_prior_art"]["why_not_a_baseline"]
    assert "Nothing is removed from the comparator table" in nb["t1_prior_art"]["why_not_a_baseline"]
    assert "two scalar index values, not taxon composition" in nb["t1_prior_art"]["why_it_does_not_displace_the_claim"]
    assert nb["withdrawal_condition"] == ("a published method that infers chemistry from assemblage composition "
                                          "under a spatially blocked design withdraws the first-in-class wording, "
                                          "whatever the look showed")
    assert "Scopus, Web of Science and Google Scholar are unreached" in nb["unreached_sources"]
    assert "NOT claimed as novel architectures" in nb["t2_no_novel_architecture"]
    assert nb["t1_signature_clause"]["stamped_original"] == "using the joint invertebrate + diatom signature"
    assert nb["t1_signature_clause"]["label_text"].endswith("assemblage composition.")
    assert "paired CI lower bound > 0" in nb["t1_signature_clause"]["trigger_unchanged"]
    for path, want in nb["records"].items():            # a changed record refuses
        monkeypatch.setattr(M, "NOVELTY_RECORDS", {path: "0" * 64})
        with pytest.raises(SystemExit, match="is not the stamped"):
            M.novelty_block()
        monkeypatch.undo()


def test_a24_the_t2_scan_covers_every_field_except_the_two_pinned_ones(monkeypatch, tmp_path):
    """The guard as first written could not tell STATING the prohibition from MAKING the claim: the record's own
    T-2 sentence contains "novel architectures", so the scan refused a correct record. Exactly two fields are now
    exempt and are pinned by EQUALITY to the constants; every other field is scanned, the rest of the novelty block
    included. A barred phrase planted anywhere else must still refuse."""
    spec = importlib.util.spec_from_file_location("bioassess_f_freeze_candidate_a24b",
                                                  ROOT / "scripts/eval/bioassess_f_freeze_candidate.py")
    M = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = M
    spec.loader.exec_module(M)
    FF = _final()
    assert M.T2_EXEMPT_FIELDS == ("t2_no_novel_architecture", "t2_barred_wording")     # enumerated, and only these
    assert FF.barred_hits(M.T2_PROHIBITION) == ["novel architecture"]                  # it names what it forbids
    assert "NOT claimed as novel architectures" in M.T2_PROHIBITION
    nb = M.novelty_block()
    assert nb["t2_no_novel_architecture"] == M.T2_PROHIBITION                           # pinned by equality
    assert list(nb["t2_barred_wording"]) == list(FF.BARRED_WORDING)
    scanned = {k: v for k, v in nb.items() if k not in M.T2_EXEMPT_FIELDS}
    assert FF.barred_hits(json.dumps(scanned, default=str)) == []    # the rest of the block is clean and scanned
    for field in ("fic4_s1_finding", "withdrawal_condition", "unreached_sources", "t1_mandatory_sentence"):
        poisoned = {**scanned, field: str(scanned[field]) + " a novel architecture"}
        assert FF.barred_hits(json.dumps(poisoned, default=str)) == ["novel architecture"], field


def test_a24_the_build_level_record_scan_refuses_a_barred_phrase(monkeypatch, tmp_path):
    """The reviewer's finding 3: the earlier test reimplemented the scan instead of calling `build`, the same shape
    as the a23 key-set test this entry cites. The WRITER's own guard is exercised here, through `build`."""
    sys.path.insert(0, str(ROOT / "tests"))
    spec = importlib.util.spec_from_file_location("bioassess_f_freeze_candidate_a24c",
                                                  ROOT / "scripts/eval/bioassess_f_freeze_candidate.py")
    M = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = M
    spec.loader.exec_module(M)
    monkeypatch.setattr(M, "FDEV", tmp_path / "fdev")
    monkeypatch.setattr(M, "UKDEV", tmp_path / "ukdev")
    (tmp_path / "fdev").mkdir()
    (tmp_path / "ukdev").mkdir()
    monkeypatch.setattr(M, "artifacts_block", lambda extra=(): {"x": "y"})
    monkeypatch.setattr(M.TL, "verify_artifacts", lambda rec: None)
    monkeypatch.setattr(M.TL, "make_data_pins", lambda: {})
    monkeypatch.setattr(M.TL, "scoring_code_sha256", lambda: "s" * 64)
    monkeypatch.setattr(M.FS, "split_units", lambda *a, **k: {"units": ["G1"]})
    monkeypatch.setattr(M, "look_budget", lambda: {})
    monkeypatch.setattr(M, "comparators_block", lambda: {"F-A": {}})
    monkeypatch.setattr(M, "replicates_block", lambda: {"F-A": {"missing": []}})
    monkeypatch.setattr(M, "candidates_block", lambda dec, uk, power: {"family": {"realised_m": 20},
                                                                       "label_ineligible_cells": []})
    real_novelty = M.novelty_block                    # build sets cands["novelty"] itself, so poison it there
    monkeypatch.setattr(M, "_read", lambda path: {"cells": []})
    rec = M.build("f" * 64, snapshot=False)                      # the clean record builds
    assert rec["candidates"]["novelty"]["t2_no_novel_architecture"] == M.T2_PROHIBITION
    # C5: the docstring's "and in artifacts" half. `artifacts_block` must list all three novelty records with their
    # stamped hashes, so a changed record fails verify_artifacts as well as novelty_block's own check. The real
    # function is read with only its file list stubbed down to the novelty records, so the hashing is the real one.
    src = (ROOT / "scripts/eval/bioassess_f_freeze_candidate.py").read_text()
    assert "*(paths.REPO_ROOT / p for p in NOVELTY_RECORDS)," in src        # they are IN the artifact list
    for rel, want in M.NOVELTY_RECORDS.items():
        f = M.paths.REPO_ROOT / rel
        assert f.is_file() and M.TL.sha_file(f) == want, rel               # and each hashes to its stamped value
    # a barred phrase anywhere else in the record refuses, through the writer's own guard
    for field in ("fic4_s1_finding", "withdrawal_condition", "t1_mandatory_sentence"):
        def poisoned(_f=field):
            nb = real_novelty()
            nb[_f] = str(nb[_f]) + " the first application of a novel method"
            return nb

        monkeypatch.setattr(M, "novelty_block", poisoned)
        with pytest.raises(SystemExit, match="carries barred wording"):
            M.build("f" * 64, snapshot=False)
        monkeypatch.setattr(M, "novelty_block", real_novelty)
    # and an exempt field that no longer equals its constant refuses, rather than being silently trusted
    def tampered():
        nb = real_novelty()
        nb["t2_no_novel_architecture"] = "BioSet-MA is a novel architecture"
        return nb

    monkeypatch.setattr(M, "novelty_block", tampered)
    with pytest.raises(SystemExit, match="does not match the stamped constants"):
        M.build("f" * 64, snapshot=False)
    def dropped():
        nb = real_novelty()
        nb["t2_barred_wording"] = list(nb["t2_barred_wording"])[:-1]      # a narrowed list is not the constant
        return nb

    monkeypatch.setattr(M, "novelty_block", dropped)
    with pytest.raises(SystemExit, match="does not match the stamped constants"):
        M.build("f" * 64, snapshot=False)


def test_a24_nothing_m5f_emits_quotes_the_superseded_descriptor(monkeypatch, tmp_path):
    """Lead ruling 7c9dac30a036: the stamped header's parenthetical is never quoted. The track is "C-single", or
    "C-single (single model)" where a gloss is needed. The stamped files themselves are NOT edited and are NOT
    scanned, for the erratum's reason: a governing file must be able to state the prohibition and to quote the user
    verbatim."""
    import stat

    FF = _final()
    spec = importlib.util.spec_from_file_location("bioassess_f_freeze_candidate_a24d",
                                                  ROOT / "scripts/eval/bioassess_f_freeze_candidate.py")
    M = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = M
    spec.loader.exec_module(M)
    nb = M.novelty_block()
    emitted = json.dumps({k: v for k, v in nb.items() if k not in M.T2_EXEMPT_FIELDS and k != "t2_stamped_descriptors"},
                         default=str)
    emitted += FF.claim_suffix() + " ".join(FF.LABELS)
    assert "C-single (novel model)" not in emitted and "novel model" not in emitted.lower()
    for rel, pin in (("docs/preregistration/bioassess_round3_amendment.md", "40338044"),
                     ("docs/preregistration/bioassess_f_comparators.md", "d65724d0")):
        f = ROOT / rel
        assert f.is_file(), rel                       # present and unedited by this entry; the PIN is the enforcement
        assert pin in nb["t2_stamped_descriptors"]["files_not_edited"]
    assert not (( ROOT / "docs/preregistration/bioassess_round3_amendment.md").stat().st_mode & stat.S_IWUSR)


def test_a24_the_scan_cannot_be_narrowed_outside_the_enumerated_list(monkeypatch, tmp_path):
    """The reviewer's surviving mutation: pinning T2_EXEMPT_FIELDS catches a WIDENED tuple, but an inline pop of a
    third field bypasses the list altogether — the exact property the erratum's design turns on. `build` now compares
    the scanned copy with the real record and refuses unless exactly the enumerated fields are absent."""
    spec = importlib.util.spec_from_file_location("bioassess_f_freeze_candidate_a24e",
                                                  ROOT / "scripts/eval/bioassess_f_freeze_candidate.py")
    M = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = M
    spec.loader.exec_module(M)
    src = (ROOT / "scripts/eval/bioassess_f_freeze_candidate.py").read_text()
    assert 'dropped = set(rec["candidates"]["novelty"]) - set(scanned["candidates"]["novelty"])' in src
    assert "if dropped != set(T2_EXEMPT_FIELDS):" in src
    monkeypatch.setattr(M, "FDEV", tmp_path / "fdev")
    monkeypatch.setattr(M, "UKDEV", tmp_path / "ukdev")
    (tmp_path / "fdev").mkdir()
    (tmp_path / "ukdev").mkdir()
    monkeypatch.setattr(M, "artifacts_block", lambda extra=(): {"x": "y"})
    monkeypatch.setattr(M.TL, "verify_artifacts", lambda rec: None)
    monkeypatch.setattr(M.TL, "make_data_pins", lambda: {})
    monkeypatch.setattr(M.TL, "scoring_code_sha256", lambda: "s" * 64)
    monkeypatch.setattr(M.FS, "split_units", lambda *a, **k: {"units": ["G1"]})
    monkeypatch.setattr(M, "look_budget", lambda: {})
    monkeypatch.setattr(M, "comparators_block", lambda: {"F-A": {}})
    monkeypatch.setattr(M, "replicates_block", lambda: {"F-A": {"missing": []}})
    monkeypatch.setattr(M, "candidates_block", lambda dec, uk, power: {"family": {"realised_m": 20},
                                                                       "label_ineligible_cells": []})
    monkeypatch.setattr(M, "_read", lambda path: {"cells": []})
    assert M.build("f" * 64, snapshot=False)["status"] == "candidate"        # the honest path still builds
    # Narrowing the list the other way: an exempt field left IN the scan reaches it and refuses, so the list cannot
    # be quietly shortened either. (The inline-pop direction is a source edit; it is killed by the `dropped` check
    # above, verified by mutation in a scratch copy and reported with this entry.)
    monkeypatch.setattr(M, "T2_EXEMPT_FIELDS", ("t2_barred_wording",))
    with pytest.raises(SystemExit, match="carries barred wording"):
        M.build("f" * 64, snapshot=False)


def test_a24_artifacts_block_really_lists_the_novelty_records(monkeypatch):
    """The reviewer's second note: the earlier assertion was a source grep plus a hash check, not a behavioural one.
    This EXECUTES `artifacts_block` against the real tree and asserts the records are in what it returns."""
    spec = importlib.util.spec_from_file_location("bioassess_f_freeze_candidate_a24f",
                                                  ROOT / "scripts/eval/bioassess_f_freeze_candidate.py")
    M = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = M
    spec.loader.exec_module(M)
    arts = M.artifacts_block()                         # the real FDEV / UKDEV: every artefact must exist
    assert arts, "artifacts_block returned nothing"
    for rel, want in M.NOVELTY_RECORDS.items():
        key = str(M.paths.REPO_ROOT / rel)
        assert key in arts, rel
        assert arts[key] == want, (rel, arts[key], want)
    assert all(len(v) == 64 for v in arts.values())
