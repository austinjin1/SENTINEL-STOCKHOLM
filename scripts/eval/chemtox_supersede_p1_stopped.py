#!/usr/bin/env python
"""Supersede the 28 P1 rows from the stopped queue (lead ruling; P3-1 step 4).

Append-only. The rows ran under code the independent review found did not implement the stamped
design (F1 A1 shared A3's likelihood; F2's bracket cell did not identify one latent; F3's chain was
absent; F4's parity gate had no caller; F9 scored censored rows as points), and on the T7/T8 blocks
that re-issue 02 supersedes. They stay on the record with a reason.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sentinel.core import paths, registry
from sentinel.core.runlog import TrainingRun

REASON = ("superseded: ran under pre-review code that the independent review "
          "(chemtox_addendum01_review_20261207.md) found did not implement the stamped design "
          "(F1, F2, F3, F4, F9), and on the T7/T8 blocks superseded by amendment re-issue 02 "
          "(stamped row cdc329f62051). Re-runs as T7x/T8x under addendum 04.")
EXPS = ("chemtox_round3_t7_select", "chemtox_round3_t8_select")

def main() -> int:
    rows = [json.loads(l) for l in Path(paths.REGISTRY_PATH).read_text().splitlines() if l.strip()]
    targets = [r for r in rows if r.get("experiment") in EXPS
               and r.get("metric") != "superseded_pre_review_code"]
    already = {str((r.get("extra") or {}).get("supersedes_row")) for r in rows
               if r.get("metric") == "superseded_pre_review_code"}
    todo = [r for r in targets if r["id"] not in already]
    print(f"P1 rows {len(targets)}, to supersede {len(todo)}")
    if not todo:
        return 0
    with TrainingRun(workstream="chemtox", experiment="chemtox_round3_p1_superseded",
                     config={"n_rows": len(todo)},
                     plan_ref="docs/preregistration/chemtox_round3_amendment_reissue_02.md#7") as run:
        for r in todo:
            registry.log_result(
                workstream="chemtox", experiment=r["experiment"], model=r["model"],
                metric="superseded_pre_review_code", value=1.0, split=r.get("split"),
                n=r.get("n"), is_baseline=True, supersedes=r["id"], notes=REASON,
                extra={"supersedes_row": r["id"], "superseded_metric": r.get("metric"),
                       "superseded_value": r.get("value"), "pre_review": True,
                       "reason": "stamped_design_not_implemented_and_block_superseded",
                       "rerun_as": "T7x/T8x under addendum 04"})
        run.note(f"superseded {len(todo)} P1 rows")
        run.metric("rows_superseded", float(len(todo)))
    print(json.dumps({"superseded": len(todo)}))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
