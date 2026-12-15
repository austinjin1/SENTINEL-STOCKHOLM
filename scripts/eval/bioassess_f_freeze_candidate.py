#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M5-F French **freeze candidate** writer (code-pin entry addendum_23; protocol §12 and G11, amendment §8 step 7).

It writes `docs/preregistration/bioassess_f_freeze_candidate.json`, the path `ftestlook` fixes, from the stamped
records only. It fits nothing, scores nothing, reads no test-block label and writes no registry row of the look's
experiment (`bioassess_f_test`): one such row would spend the single look.

**The record is regenerated, never edited.** Its keys are exactly `ftestlook.FREEZE_KEYS`, because the look compares
the candidate with the lead's freeze key by key and allows only `ftestlook.FREEZE_ONLY_KEYS` to differ
(`ftestlook.py` "the candidate record is never accepted; the lead writes bioassess_f_freeze.json"). So the record
carries **no removable marker key**: no `NOT_A_FREEZE`, no `pending`. Open items belong to the entry document.

**`holm_family` is the stamped maximum** `ftrack.HOLM_FAMILY` (72 = 3 tracks x 6 targets x 2 metrics x 2 candidates,
amendment §1.2), which is what the look's guard compares. The **realised** family size *m* is a different number and
rides in `candidates.family`. The comment beside `HOLM_FAMILY` in the pinned `ftestlook.py` still reads 36; the code
is the stamped definition (lead ruling C7, row 03fb2d163abd) and that file is not changed here.

Usage:  python -B scripts/eval/bioassess_f_freeze_candidate.py --codepin-sha <sha256> [--out PATH] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sentinel.core import paths                                              # noqa: E402
from sentinel.models.bioassess import fdesign as FS                          # noqa: E402
from sentinel.models.bioassess import fdev as FV                            # noqa: E402
from sentinel.models.bioassess import ftestlook as TL                        # noqa: E402
from sentinel.models.bioassess import ftrack as F                            # noqa: E402

FDEV = paths.RUNS_ROOT / "bioassess" / "f_track" / "fdev_r3"
UKDEV = paths.RUNS_ROOT / "bioassess" / "f_track" / "ukdev"
TRACKS = ("F-A", "F-T", "F-Z")
N_BOOT, N_BOOT_CONFIRMATORY, ALPHA = 2000, 10000, 0.05
SEEDS = (0, 1, 2)

# Lead ruling of 2026-12-15 on the addendum_13 / power-file interaction: both facts are recorded for the cell, the
# look may award it no label, and it stays in the Holm family so that m does not shrink. The quotes are verbatim.
NO_LABEL_ANALYTES = ("ph", "log10_cond", "log10_no3n", "log10_po4p")          # pH, conductivity, nitrate-N, PO4-P
NO_LABEL_QUOTE = ("Accepted by the lead: **the F-Z cells of those four analytes carry no label this round**, and "
                  "their results carry the ruling's sentence (comparator-table line). F-Z chloride and ammonium, "
                  "F-A and F-T are unaffected.")
NO_LABEL_SOURCE = "docs/preregistration/bioassess_round3_addendum_13.md:20 (row 2, 'The safeguard')"
NO_LABEL_RULING_ROW = "9cf322dbc3da"            # the lead's ruling on the interaction, 2026-12-15
NO_LABEL_RULING = "docs/preregistration/bioassess_round3_lead_ruling_fz_no3n_interaction_20261215.md"
FAMILY_QUOTE = ("Family membership is fixed from the masks at G4 and does not change if the realised count is lower; "
                "the realised count is reported and row 4 applies.")
FAMILY_SOURCE = "docs/preregistration/bioassess_f_lead_rulings.md:84-85 (§2.2)"
EA_SENTENCE = "M5-F reads no EA Hydrology-API sonde row (`ea_england_allocation.md`)"
EA_SOURCE = "docs/preregistration/bioassess_f_lead_rulings.md:164-165 (§2.6, Data)"

# The lead's novelty pass of 2026-12-15 (stamp row 5aca0a17e7da) and its ruling on the signature clause under T-1
# (row 123a88bd5ed9). Both findings BIND the candidate's wording; addendum_24 records them here.
NOVELTY_RECORDS = {
    "docs/novelty_checks/bioassess_round3_lead_pass_20261215.md":
        "35c783661ba2048d95523d8f4d3adb3bf4a4af264fa9a718df13609f6e987a95",
    "docs/preregistration/bioassess_round3_lead_ruling_signature_clause_20261215.md":
        "f361e3d1b7510aae3fcd29bdcd893c7c5bb1af4e3d8aedc30947b12993d6e5c5",
    # The erratum is the authority for the T-2 exemption below (stamp row 1eab9fdf3377). Without it the ruling's
    # item-5 scan refuses a correct record, so the candidate pins the correction beside the ruling it corrects.
    "docs/preregistration/bioassess_round3_lead_ruling_signature_clause_20261215_erratum.md":
        "8d325480e2d768d33d8097ceaa95264b9d764c834a7384ce175264ad66add6dc",
}
# Ruling item 5, the prohibition itself. It names the barred claim in order to forbid it, so the T-2 scan pins this
# field by equality rather than scanning it; see `build`. The two exempt fields are enumerated here and nowhere else.
T2_PROHIBITION = ("BioSet-MA and the hybrid are NOT claimed as novel architectures. Attention over species within a "
                  "site, shared species embeddings, taxonomy/lineage-conditioned networks and multi-target decoders "
                  "over incomplete labels are each published separately (STEM-LM bioRxiv 2026; Deep Multi-Species "
                  "Embedding IJCAI 2017; MIOSTONE Microbiome 2025; MTEC; CISO). First-in-class wording is admissible "
                  "only on the task + signature + evaluation axis (amendment \u00a71.3)")
T2_EXEMPT_FIELDS = ("t2_no_novel_architecture", "t2_barred_wording")
WITHDRAWAL_CONDITION = ("a published method that infers chemistry from assemblage composition under a spatially "
                        "blocked design withdraws the first-in-class wording, whatever the look showed")
PRIOR_ART = {
    "citation": ("Dorado Guerra, Corzo, Paredes-Arquiola & Perez-Martin 2022, Environ. Res. Commun., "
                 "doi 10.1088/2515-7620/acabb7"),
    "what_it_does": ("predicts continuous nitrate at 159 Jucar-basin stations with RF / XGBoost from 19 inputs that "
                     "include BOTH the IPS diatom index AND the IBMWP macroinvertebrate index (r = 0.93 / 0.92)"),
    "why_it_does_not_displace_the_claim": ("it reads two scalar index values, not taxon composition; its inputs also "
                                           "include N, P, DRS, pH and groundwater nitrate; the split is random "
                                           "70/30, not leave-region-out \u00d7 time-out; and location alone accounts for "
                                           "87% of the nitrate variability"),
    "status": "PRIOR ART, not a baseline",
    "why_not_a_baseline": ("it needs IPS / IBMWP index values and chemistry predictors that the stamped input sets "
                           "do not contain; adding them now would change a stamped design after development results "
                           "are known. Nothing is removed from the comparator table"),
}


def _read(p: Path) -> dict:
    if not p.is_file():
        raise SystemExit(f"missing input: {p}")
    return json.loads(p.read_text())


def short(target: str) -> str:
    """The power file's short target name ('log10_no3n') from a window column ('log10_no3n_mg_l__pm30d')."""
    return target.split("__")[0].replace("_mg_l", "").replace("_us_cm", "").replace("25", "")


def label_eligibility(track: str, target: str) -> dict:
    """The lead's ruling: an F-Z cell of the four analytes carries no label, whatever the numbers, and still enters
    the family if the power file makes it confirmatory."""
    if track == "F-Z" and short(target) in NO_LABEL_ANALYTES:
        return {"label_eligible": False, "reason": NO_LABEL_QUOTE, "source": NO_LABEL_SOURCE,
                "ruling_row": NO_LABEL_RULING_ROW, "ruling": NO_LABEL_RULING}
    return {"label_eligible": True, "reason": None, "source": None}


def cells_block(power: dict) -> list:
    """Every (track, target, metric) cell: its confirmatory status from the stamped power file, and its label
    eligibility. Both facts are recorded; neither is resolved here."""
    out = []
    for c in power["cells"]:
        tgt = c["target"]
        row = {"track": c["track"], "target": tgt, "metric": c["metric"],
               "confirmatory": bool(c["confirmatory"]), "descriptive_reason": c.get("descriptive_reason"),
               "confirmatory_source": "docs/preregistration/power_f_v1.json (stamped with the G4 row)",
               **label_eligibility(c["track"], tgt)}
        if row["confirmatory"] and not row["label_eligible"]:
            row["interaction"] = ("both records are kept and neither overrides the other (lead ruling of 2026-12-15, "
                                  f"row {NO_LABEL_RULING_ROW}): addendum_13 governs the label, so this cell carries "
                                  "none on either metric whatever the look shows; the power file governs the family, "
                                  "so it stays confirmatory with holm_family 72 and the realised m 20, membership "
                                  "fixed at G4; it is reported with its numbers and Holm-adjusted p-value under "
                                  "Competitive or Descriptive wording, never a SOTA or first-in-class phrase")
        out.append(row)
    return out


def candidates_block(dec: dict, uk: dict, power: dict) -> dict:
    """The confirmatory candidates per track, cited from the stamped decision records, never re-derived."""
    cells = cells_block(power)
    members_f = list(FV.MEMBERS_F)                 # #6 ens_f's B1 members, from the stamped spec (never null)
    members_b2 = list(FV.MEMBERS_B2)               # #8 ens_zs's B1 members
    if not members_f or not members_b2:
        raise SystemExit("the ensemble members are empty (fdev.MEMBERS_F / MEMBERS_B2); refusing")
    return {
        "F-A": {"c_single": dec["c_single"]["F-A"], "c_ens": "ens_f", "ens_member": dec["ens_f_member"],
                "members": members_f, "g7_pass": bool(dec["g7"]["F-A"]["pass"]), "switch": "ma_inv"},
        "F-T": {"c_single": dec["c_single"]["F-T"], "c_ens": "ens_f", "ens_member": dec["ens_f_member"],
                "members": members_f, "g7_pass": bool(dec["g7"]["F-T"]["pass"]), "switch": "ma_inv"},
        "F-Z": {"c_single": "ma_zs", "c_ens": "ens_zs", "ens_member": "ma_zs", "switch": "ma_zs_inv",
                "members": members_b2,
                "chosen_by": uk["rule"], "selection_score": uk["selection_score"]},
        "selection_source": "sentinel_runs/bioassess/f_track/fdev_r3/dev_decisions.json (pre-review development row)",
        "family": {"realised_m": int(dec["family"]["m"]), "n_confirmatory_cells": int(dec["family"]["n_confirmatory_cells"]),
                   "stamped_maximum_holm_family": int(TL.HOLM_FAMILY), "rule": FAMILY_QUOTE, "rule_source": FAMILY_SOURCE,
                   "note": "holm_family carries the stamped maximum, which the look's guard compares; realised_m is "
                           "the number of entering cells and is never substituted for it"},
        "cells": cells,
        "label_ineligible_cells": [f"{c['track']}/{c['target']}/{c['metric']}" for c in cells if not c["label_eligible"]],
        "switches": dec["switches"], "switches_not_evaluable": dec["switches_not_evaluable"],
        "g6": {"fires": bool(dec["g6"]["fires"]), "disclosure": dec["g6"]["disclosure"]},
        "seeds_rule": "the confirmatory candidate of each track and its members run seeds 0, 1, 2 before the freeze "
                      "candidate is written (protocol §9.3)",
        "replicates": replicates_block(),
    }


def replicates_block() -> dict:
    """Protocol §9.3 requires seeds 0, 1 and 2 of the confirmatory candidate and its members BEFORE the freeze
    candidate is written, so the replicate manifest of every track is a REQUIREMENT, like the other inputs: a missing
    manifest, or a seed that is not complete, refuses. `_read` raises on a missing file."""
    out = {}
    for k in TRACKS:
        doc = _read(FDEV / f"replicates_{k}.json")
        out[k] = {"complete": doc["complete"], "missing": doc["missing"], "seeds": doc["seeds"],
                  "ensemble_rule": doc["ensemble_rule"]}
        if doc["missing"]:
            raise SystemExit(f"{k}: the replicate seeds are not complete ({doc['missing']}); protocol §9.3 requires "
                             f"seeds 0, 1 and 2 of the confirmatory candidate and its members before the freeze "
                             f"candidate is written (run `replicates --track {k}` after the seed fits)")
    return out


def comparators_block() -> dict:
    """Per track: the chosen variant per target, the per-target comparator per metric with its tied set, the listed
    comparators, the matched controls, and the not-compared list. All from the stamped development records."""
    out = {}
    for k in TRACKS:
        lc = _read(FDEV / f"look_comparators_{k}.json")
        nc = _read(FDEV / f"not_compared_{k}.json")
        out[k] = {"variant": lc["variant"], "per_target": lc["per_target"], "listed": lc["listed"],
                  "families": lc["families"], "controls": ["fzr_noset", "fzr_swap"] if k == "F-Z" else
                  ["fxr_noset", "fxr_swap"], "not_compared": nc["not_compared"], "label": nc["label"],
                  "comparator_set": nc["comparator_set"], "claim_texts": nc["claim_texts"],
                  "d4_disclosure": nc["d4_disclosure"]}
    out["rule"] = ("no comparator and no variant is chosen at test (protocol §8); within 0.002 is a tie, won by the "
                   "earlier item of the §8 list (lead rulings §2.3)")
    out["ea_sentence"] = EA_SENTENCE
    out["ea_sentence_source"] = EA_SOURCE
    out["fz_kill_rule"] = _read(UKDEV / "fz_kill_rule.json")
    out["fz_switch_rule"] = _read(UKDEV / "fz_switch_rule.json")
    return out


def novelty_block() -> dict:
    """Addendum_24: the lead's novelty pass and the T-1 / T-2 findings that bind this record's wording. The record
    files are hash-pinned here and in `artifacts`, so a changed novelty record fails `verify_artifacts`."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("bioassess_f_final_for_candidate",
                                                  Path(__file__).with_name("bioassess_f_final.py"))
    FN = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = FN                      # the a21a lesson: a spec-loaded module is registered
    spec.loader.exec_module(FN)
    for path, want in NOVELTY_RECORDS.items():
        got = TL.sha_file(paths.REPO_ROOT / path)
        if got != want:
            raise SystemExit(f"{path}: sha256 {got} is not the stamped {want}")
    return {
        "records": dict(NOVELTY_RECORDS),
        "stamp_rows": {"novelty_pass": "5aca0a17e7da", "signature_clause_ruling": "123a88bd5ed9",
                       "signature_clause_erratum": "1eab9fdf3377",
                       "earlier_check": "be554ffd00639d20 (2026-12-07, stamped with the pass)"},
        "fic4_s1_finding": ("no published method infers continuous river chemistry from the joint macroinvertebrate "
                            "+ diatom assemblage composition, and none is evaluated leave-region-out \u00d7 time-out"),
        "t1_prior_art": PRIOR_ART,
        "t1_mandatory_sentence": FN.PRIOR_ART_SENTENCE,
        "t1_signature_clause": {"label_text": FN.SIGNATURE_YES, "negative_form": FN.SIGNATURE_NO,
                                "stamped_original": FN.SIGNATURE_STAMPED_ORIGINAL,
                                "note": ("the stamped original stays byte-identical in bioassess_round3_route.md and "
                                         "bioassess_round3_amendment.md (both 0444, not edited); the ruling "
                                         "supersedes the wording in the label text only and records it verbatim"),
                                "trigger_unchanged": ("added only when the candidate beats its signature switch at "
                                                      "the look (#1, or #10 for F-Z; paired CI lower bound > 0)")},
        "t2_no_novel_architecture": T2_PROHIBITION,
        "t2_barred_wording": list(FN.BARRED_WORDING),
        "t2_scan_exemption": {"fields": list(T2_EXEMPT_FIELDS), "authority": "erratum, stamp row 1eab9fdf3377",
                              "rule": ("exactly these two fields are exempt from the barred-phrase scan and are "
                                       "pinned by equality to the constants; they are removed from the scanned copy, "
                                       "not masked, so nothing else can hide behind them")},
        "t2_stamped_descriptors": {
            # The ruling says the header's parenthetical is NEVER quoted, so this record names its location and
            # describes it instead of reproducing it. Nothing here needs a scan exemption.
            "found": ["docs/preregistration/bioassess_round3_amendment.md:69, the table header's parenthetical "
                      "descriptor of the C-single track",
                      "docs/preregistration/bioassess_f_comparators.md:117, the user's decision of 2026-12-08, "
                      "quoted verbatim in that stamped file"],
            "ruling": "referred up by M5 under ruling item 8 and ruled by the lead, row 7c9dac30a036",
            "files_not_edited": ("both files are pinned (amendment 40338044, comparators d65724d0, code-pin row "
                                 "f0e8bffb9171, verified against disk); editing either breaks the pin and everything "
                                 "downstream, so neither is touched"),
            "amendment_header": ("the descriptor is SUPERSEDED as a description. It was written 2026-12-07, eighteen "
                                 "days before the novelty pass that produced T-2, and it names a TRACK, not a claim. "
                                 "It predates the pass and is not a novelty claim. From now the track is \"C-single\", "
                                 "or \"C-single (single model)\" where a gloss is needed, in this record, the "
                                 "entries, the report and any paper section; the header's parenthetical is never "
                                 "quoted, which is why this record describes it rather than reproducing it"),
            "comparators_quotation": ("the user's instruction is quoted verbatim and is NOT altered: rewriting a "
                                      "quotation of the user's own words to satisfy a wording guard would be worse "
                                      "than the hit"),
            "scan_scope": ("the scan is NOT extended to stamped governing files. It would refuse them for the "
                           "erratum's own reason: a governing file must be able to state the prohibition and to "
                           "quote the user verbatim. Scope stays claim_suffix, the rendered label texts, the label "
                           "names and this record"),
            "lead_sweep": ("the lead ran all twelve terms over all 96 M5-F preregistration, review and novelty files: "
                           "27 hits, none an emitted claim (governance stating the prohibition, the amendment "
                           "header, the review quoting both, and the user's quotation)")},
        "withdrawal_condition": WITHDRAWAL_CONDITION,
        "unreached_sources": ("Scopus, Web of Science and Google Scholar are unreached (no institutional "
                              "credentials); §5 of the novelty record carries the six queries for that pass. It is "
                              "the lead's, and it remains owed"),
    }


def artifacts_block(extra=()) -> dict:
    """path -> sha256 for every artefact the look depends on. `ftestlook.verify_artifacts` refuses an empty map and
    re-checks every hash at each command."""
    files = [*(paths.REPO_ROOT / p for p in NOVELTY_RECORDS),
             paths.REPO_ROOT / "docs/preregistration/power_f_v1.json",
             paths.REPO_ROOT / "docs/preregistration/bioassess_f_split.json",
             paths.REPO_ROOT / "docs/preregistration/bioassess_f_codes.json",
             paths.REPO_ROOT / "docs/preregistration/bioassess_f_lock.json",
             FDEV / "dev_decisions.json", UKDEV / "fz_kill_rule.json", UKDEV / "fz_switch_rule.json",
             FDEV / "memlm" / "chosen_form_memlm.json", *(Path(p) for p in extra)]
    files += [FDEV / f"look_comparators_{k}.json" for k in TRACKS]
    files += [FDEV / f"not_compared_{k}.json" for k in TRACKS]
    files += sorted((FDEV / "ckpt").rglob("*.pt"))
    files += sorted(p for k in TRACKS for p in (FDEV / "pred" / k).rglob("*.parquet"))
    out = {}
    for f in files:
        if not Path(f).is_file():
            raise SystemExit(f"artifact missing: {f}")
        out[str(f)] = TL.sha_file(f)
    return out


def look_budget() -> dict:
    """G10: the look's budget from measured development timings; 1.5x it is the stop-and-report threshold."""
    led = paths.RUNS_ROOT / "bioassess" / "round3" / "ledger" / "comparator_ledger.jsonl"
    spent = 0.0
    if led.is_file():
        for line in led.read_text().splitlines():
            try:
                spent = max(spent, float(json.loads(line).get("total_job_hours", 0.0)))
            except Exception:                                    # a malformed tail line never breaks the record
                continue
    return {"development_job_hours_spent": round(spent, 3), "cap_job_hours": 1100.0,
            "source": "sentinel_runs/bioassess/round3/ledger/comparator_ledger.jsonl (measured)",
            "rule": "the one-time look refits every listed comparator; its budget is written in the freeze candidate "
                    "from measured development timings; stop and report at 1.5 x it (protocol §10 G10)"}


def build(codepin_sha: str, snapshot: bool = True) -> dict:
    dec = _read(FDEV / "dev_decisions.json")
    uk = _read(UKDEV / "fz_switch_rule.json")
    power = _read(paths.REPO_ROOT / "docs/preregistration/power_f_v1.json")
    cands = candidates_block(dec, uk, power)
    cands["look_budget"] = look_budget()
    cands["codepin_sha256"] = codepin_sha
    cands["novelty"] = novelty_block()
    cands["split_units"] = FS.split_units()["units"]
    rec = {"status": "candidate",
           "candidate_sha256": "",                               # the lead's freeze carries it (FREEZE_ONLY_KEYS)
           "scoring_code_sha256": TL.scoring_code_sha256(),
           "data_snapshots": TL.make_data_pins(),
           "candidates": cands,
           "comparators": comparators_block(),
           "seeds": list(SEEDS),
           "n_boot": N_BOOT,
           "n_boot_confirmatory": N_BOOT_CONFIRMATORY,
           "alpha": ALPHA,
           "code_snapshot": (TL.make_snapshot(TL.SCORING_ENTRY + TL.SCORING_EXTRA) if snapshot else
                             {"dry_run": "not taken; --dry-run writes nothing"}),
           "holm_family": int(TL.HOLM_FAMILY),
           "artifacts": artifacts_block()}
    missing = sorted(set(TL.FREEZE_KEYS) - set(rec))
    extra = sorted(set(rec) - set(TL.FREEZE_KEYS) - {"artifacts"})
    if missing or extra:
        raise SystemExit(f"the record's keys must be exactly FREEZE_KEYS (+artifacts): missing {missing}, extra {extra}")
    TL.verify_artifacts(rec)
    import importlib.util

    spec = importlib.util.spec_from_file_location("bioassess_f_final_for_scan",
                                                  Path(__file__).with_name("bioassess_f_final.py"))
    FN = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = FN
    spec.loader.exec_module(FN)
    # T-2 (ruling 123a88bd5ed9, item 5). The record must be able to STATE the prohibition while being barred from
    # MAKING the claim, and a substring scan cannot tell "NOT claimed as novel architectures" from "a novel
    # architecture". So exactly two fields are exempt, and they are pinned by EQUALITY to the constants instead of
    # scanned: the prohibition sentence and the barred list itself. Every other field, including the rest of the
    # novelty block, is scanned; a barred phrase anywhere else refuses.
    nov = rec["candidates"]["novelty"]
    if nov["t2_no_novel_architecture"] != T2_PROHIBITION or list(nov["t2_barred_wording"]) != list(FN.BARRED_WORDING):
        raise SystemExit("T-2: the prohibition sentence or the barred list does not match the stamped constants")
    scanned = json.loads(json.dumps(rec, default=str))
    for k in T2_EXEMPT_FIELDS:                                 # removed, not masked: nothing else is exempt
        scanned["candidates"]["novelty"].pop(k)
    # The exemption is the one permission this guard introduces, so the scanned copy is compared with the REAL record:
    # exactly the enumerated fields may be absent. An inline pop of a third field bypasses the list, which pinning the
    # tuple alone does not catch (the reviewer's surviving mutation).
    dropped = set(rec["candidates"]["novelty"]) - set(scanned["candidates"]["novelty"])
    if dropped != set(T2_EXEMPT_FIELDS):
        raise SystemExit(f"T-2: the scanned copy drops {sorted(dropped)}, not exactly {sorted(T2_EXEMPT_FIELDS)}; "
                         f"the exemption is enumerated and nothing else may be withheld from the scan")
    hits = FN.barred_hits(json.dumps(scanned))
    if hits:
        raise SystemExit(f"T-2 (lead ruling 123a88bd5ed9, item 5): the candidate record carries barred wording "
                         f"{hits}; BioSet-MA and the hybrid are never described as novel methods")
    for text in (FN.claim_suffix(), FN.PRIOR_ART_SENTENCE, FN.SIGNATURE_YES, FN.SIGNATURE_NO):
        bad = FN.barred_hits(text)
        if bad:
            raise SystemExit(f"T-2: barred wording {bad} in a claim or label string")
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--codepin-sha", required=True)
    ap.add_argument("--out", default=str(TL.CANDIDATE_FILE))
    ap.add_argument("--dry-run", action="store_true",
                    help="check and summarise only: no file is written, not even the code snapshot")
    a = ap.parse_args()
    F.assert_codepin(a.codepin_sha)
    F.assert_g4()
    rec = build(a.codepin_sha, snapshot=not a.dry_run)      # --dry-run writes nothing at all
    text = json.dumps(rec, indent=1, sort_keys=True, default=str)
    if a.dry_run:
        print(json.dumps({k: (v if k in ("status", "seeds", "n_boot", "n_boot_confirmatory", "alpha", "holm_family",
                                         "scoring_code_sha256") else f"<{len(json.dumps(v, default=str))} bytes>")
                          for k, v in rec.items()}, indent=1))
        return 0
    out = Path(a.out)
    out.write_text(text)
    print(f"wrote {out} ({len(text)} bytes); holm_family {rec['holm_family']}, realised m "
          f"{rec['candidates']['family']['realised_m']}, artifacts {len(rec['artifacts'])}, "
          f"label-ineligible cells {rec['candidates']['label_ineligible_cells']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
