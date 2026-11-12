#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""D7 TroutRefuge test path — both tracks, one look, one seal.

    python -B scripts/train/downstream_troutrefuge_test.py --dry-run-on-val   # identical pipeline, validation rows
    python -B scripts/train/downstream_troutrefuge_test.py --allow-test       # the single authorised look

``--allow-test`` needs the lead's ``FREEZE_downstream_troutrefuge.json``; the guard
(``troutrefuge_guard``) writes the marker and the claim row first, so an interrupted look is spent and cannot be
quietly re-run (lead ruling 2026-11-12). Agents never run ``--allow-test``: the lead authorises and runs it.

**There is no ``--rescore-from-saved``** (lead ruling D7-1, 2026-11-12). Scoring again from saved predictions is the
capability a single-look protocol exists to prevent; if a run dies between the seal and the result, the recovery is
a lead ruling naming the spent look. The flag is rejected if anyone types it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sentinel.models.downstream import common as C  # noqa: E402
from sentinel.models.downstream import troutrefuge as TT  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--allow-test", action="store_true", help="the single authorised test look (lead only)")
    ap.add_argument("--dry-run-on-val", action="store_true",
                    help="identical pipeline with validation rows in the evaluation role")
    a, unknown = ap.parse_known_args(argv)
    if any(u.startswith("--rescore") for u in unknown):
        raise SystemExit("there is no rescore path for D7 (lead ruling D7-1, 2026-11-12): a run that dies between "
                         "the seal and the result is recovered by a lead ruling naming the spent look, not by a flag")
    if unknown:
        raise SystemExit(f"unknown arguments: {unknown}")
    if a.allow_test == a.dry_run_on_val:
        raise SystemExit("choose exactly one of --allow-test, --dry-run-on-val")
    mode = "test" if a.allow_test else "dryrun"
    split, sha = C.load_split(TT.APP, expect_sha=TT.SPLIT_SHA)

    from sentinel.models.downstream import troutrefuge_test as TE

    C.limit_threads(TE.PINNED_THREADS)      # the run pins it again; this is belt and braces
    with C.cpu_slot(f"troutrefuge_{mode}"):
        res = TE.run(mode, split, sha)
    brief = {"mode": res["mode"], "label": res["label"], "track_labels": res["track_labels"],
             "claim_met": res["claim_met"], "threads": res["threads"],
             "main": {s: {"n": r["n"], "n_pos": r["n_pos"], "power_met": r["power"]["met"],
                          "auroc": {k: round(v["point"], 4) for k, v in r["scores"].items()},
                          "paired": {k: [round(v["diff"], 4), round(v["ci_low"], 4), round(v["ci_high"], 4),
                                         v["p_value"], v["holm_reject"]] for k, v in r["paired"].items()},
                          "decision": {k: r["decision"][k] for k in ("holm_ok", "all_ci_exclude_zero", "seed_rule_ok",
                                                                     "claim_met", "comparators_significantly_better", "label")}}
                      for s, r in res["main"]["sets"].items()},
             "transfer": {"power_met": res["transfer"]["power"]["met"],
                          "within_eco_auroc": {k: round(v["point"], 4) for k, v in res["transfer"]["scores"]["within_eco_auroc"].items()},
                          "pooled_auroc": {k: round(v["point"], 4) for k, v in res["transfer"]["scores"]["pooled_auroc"].items()},
                          "paired_within_eco": {k: [round(v["diff"], 4), round(v["ci_low"], 4), round(v["ci_high"], 4),
                                                    v["p_value"], v["holm_reject"]] for k, v in res["transfer"]["paired"]["within_eco_auroc"].items()},
                          "decision": {k: res["transfer"]["decision"][k] for k in ("holm_ok", "all_ci_exclude_zero", "seed_rule_ok",
                                                                                  "claim_met", "comparators_significantly_better", "label")}},
             "numeric": {"n": res["numeric"]["n"], "cqr_margin_c": round(res["numeric"]["cqr_margin_c"], 3),
                         "rmse": {k: round(v["rmse"], 3) for k, v in res["numeric"]["models"].items()},
                         "pi90": {t: round(v["coverage"], 3) for t, v in res["numeric"]["pi90"].items()}},
             "wall_seconds": res["wall_seconds"]}
    print(json.dumps(brief, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
