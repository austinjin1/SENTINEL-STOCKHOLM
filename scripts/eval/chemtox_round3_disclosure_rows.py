#!/usr/bin/env python
"""F5 + ruling 1: the C2-provenance disclosure row, and supersede the T7x/T8x P1 rows.

**F5.** The 192 `chemtox_arch_v3_select` rows ran under the D6 closure authority **before part 3
existed**, so they carry no `pre_review` marking. The lead ruled they STAND, with one disclosure
row recording that fact. That row did not exist; this writes it.

**Ruling 1.** Every T7x/T8x P1 row written so far is superseded: the re-review found the running
code did not implement the stamped design (F2's cell key was the superseded four-component one,
F3/F4 absent, and `exact_mask` admitted `~` rows that re-issue 02 §2 excludes).
"""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sentinel.core import paths, registry
from sentinel.core.runlog import TrainingRun

DISCLOSURE = (
    "PROVENANCE DISCLOSURE (review F5): the 192 chemtox_arch_v3_select rows of the C2 re-run were "
    "written on 2026-12-07 under the D6 closure authority, BEFORE ruling P3-1 existed, so they "
    "carry no extra.pre_review marking and no code-pin sha256. The lead ruled they STAND and are "
    "NOT superseded. They were produced by the fold-clean auxiliary loader, each row carries its "
    "per-fold aux_leak_counters and a supersedes pointer to the leaky chemtox_arch_v2_select cell "
    "it replaces, and their outcome is recorded in docs/records/chemtox_c2_result_2026-12-07.md.")

SUPERSEDE_REASON = (
    "superseded: the running code did not implement the stamped design. The re-review "
    "(chemtox_addendum03_04_rereview_20261208.md) found CELL_KEYS was still the superseded "
    "four-component key, so these rows record the OLD key's 54-61 % inconsistent-bracket rate; "
    "the F3 MATC constraint and the F4 parity gate did not exist; and exact_mask admitted "
    "censor_kind='approximate' rows that re-issue 02 §2 excludes, breaking the equal-k basis of "
    "the exact MDE. Re-runs after the re-drawn blocks and a new code-pin.")
EXPS = ("chemtox_round3_t7x_select", "chemtox_round3_t8x_select")


def main() -> int:
    rows = [json.loads(l) for l in Path(paths.REGISTRY_PATH).read_text().splitlines() if l.strip()]
    out = {}
    with TrainingRun(workstream="chemtox", experiment="chemtox_round3_disclosures",
                     config={"findings": ["F5", "ruling_1"]},
                     plan_ref="docs/preregistration/reviews/"
                              "chemtox_addendum03_04_rereview_20261208.md") as run:
        if not any(r.get("metric") == "c2_provenance_disclosure" for r in rows):
            n = sum(1 for r in rows if r.get("experiment") == "chemtox_arch_v3_select")
            d = registry.log_result(
                workstream="chemtox", experiment="chemtox_arch_v3_select",
                model="r3_multitask_stack_gbm", metric="c2_provenance_disclosure",
                value=float(n), split="T1/pool_val/G0", n=n, notes=DISCLOSURE,
                extra={"finding": "F5", "rows_covered": n, "pre_review": False,
                       "ruled": "the rows stand and are not superseded",
                       "authority": "D6 closure, before P3-1 existed"})
            out["disclosure_row"] = d["id"]
            run.note(f"F5 disclosure row {d['id']} covering {n} rows")
        else:
            out["disclosure_row"] = "already present"

        targets = [r for r in rows if r.get("experiment") in EXPS
                   and r.get("metric") not in ("superseded_rereview_fail",)]
        already = {str((r.get("extra") or {}).get("supersedes_row")) for r in rows
                   if r.get("metric") == "superseded_rereview_fail"}
        todo = [r for r in targets if r["id"] not in already]
        for r in todo:
            registry.log_result(
                workstream="chemtox", experiment=r["experiment"], model=r["model"],
                metric="superseded_rereview_fail", value=1.0, split=r.get("split"),
                n=r.get("n"), is_baseline=True, supersedes=r["id"], notes=SUPERSEDE_REASON,
                extra={"supersedes_row": r["id"], "superseded_metric": r.get("metric"),
                       "superseded_value": r.get("value"), "pre_review": True,
                       "reason": "stamped_design_not_implemented",
                       "findings": ["F2", "F3", "F4", "exact_mask"]})
        out["p1x_rows_superseded"] = len(todo)
        run.note(f"superseded {len(todo)} T7x/T8x rows")
        run.metric("rows_superseded", float(len(todo)))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
