#!/usr/bin/env python
"""Supersede the 21 under-trained MMoE rows (lead ruling 1, P3-1 step 4).

Append-only: the rows stay and each gets a superseding marker row carrying the reason. The MMoE
comparator was budget-bound, not converged — every complete T1 configuration ran to the 60-epoch
cap without early stopping — so its scores are a handicapped lower bound on the arm that ruling F2
reads claim condition (a) against. Re-run under addendum 03 with real early stopping.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sentinel.core import paths, registry
from sentinel.core.runlog import TrainingRun

REASON = ("under-trained comparator: every complete T1 configuration reached the 60-epoch cap "
          "without early stopping, so the epoch budget bound rather than convergence (best T1 "
          "fold-mean 1.4192 against lightgbm_noemb 1.2080). F2 reads condition (a) against this "
          "arm, so a budget-bound MMoE would flatter the candidate. Stopped by the workstream and "
          "approved by the lead; re-runs under addendum 03 with real early stopping and a fair "
          "epoch budget.")

def main() -> int:
    rows = [json.loads(l) for l in Path(paths.REGISTRY_PATH).read_text().splitlines() if l.strip()]
    targets = [r for r in rows if r.get("experiment") == "chemtox_arch_v3_mmoe"]
    already = {str((r.get("extra") or {}).get("supersedes_row")) for r in rows
               if r.get("metric") == "superseded_under_trained"}
    todo = [r for r in targets if r["id"] not in already]
    print(f"mmoe rows {len(targets)}, already superseded {len(targets) - len(todo)}, to do {len(todo)}")
    if not todo:
        return 0
    with TrainingRun(workstream="chemtox", experiment="chemtox_arch_v3_mmoe",
                     config={"action": "supersede_under_trained", "n_rows": len(todo)},
                     plan_ref="docs/preregistration/chemtox_round3_addendum_02.md#5") as run:
        for r in todo:
            registry.log_result(
                workstream="chemtox", experiment="chemtox_arch_v3_mmoe", model=r["model"],
                metric="superseded_under_trained", value=1.0, split=r.get("split"),
                n=r.get("n"), is_baseline=True, supersedes=r["id"], notes=REASON,
                extra={"supersedes_row": r["id"], "superseded_metric": r.get("metric"),
                       "superseded_value": r.get("value"), "pre_review": True,
                       "reason": "budget_bound_not_converged",
                       "rerun_under": "addendum 03"})
        run.note(f"superseded {len(todo)} under-trained MMoE rows")
        run.metric("rows_superseded", float(len(todo)))
    print(json.dumps({"superseded": len(todo)}))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
