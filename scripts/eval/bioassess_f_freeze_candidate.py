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


def artifacts_block(extra=()) -> dict:
    """path -> sha256 for every artefact the look depends on. `ftestlook.verify_artifacts` refuses an empty map and
    re-checks every hash at each command."""
    files = [paths.REPO_ROOT / "docs/preregistration/power_f_v1.json",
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
