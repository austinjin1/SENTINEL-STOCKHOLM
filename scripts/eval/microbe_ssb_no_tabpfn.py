#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The strongest non-TabPFN simple baseline of every NEON target (lead ruling NO_TABPFN rev1, N-2; deviations 06).

**The stamped rule, unchanged.** Amendment §6 and deviations 02 §1: the best development-LODO model of the parity
list that is not the candidate, per target and family. This is `microbe_freeze_candidate_v2.stronger` over
`PARITY`, on the same registered development rows (`registry_table`).

**The only change.** The TabPFN entries (`tabpfn_clr`, `tabpfn_v4clr`) leave the parity list.

**No test label is read.** It reads the registry's development rows and the freeze candidate's model names only.

**Record.** One registry row, experiment `microbe_round3/ssb_no_tabpfn`. For every target it records the strongest
baseline with and without TabPFN, with their R² and registry row ids, and marks every target whose baseline
changes.

    PYTHONPATH=. python -B scripts/eval/microbe_ssb_no_tabpfn.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

CANDIDATE = REPO / "docs" / "preregistration" / "FREEZE_microbe_candidate.json"


def _writer():
    spec = importlib.util.spec_from_file_location("microbe_freeze_candidate_v2",
                                                  REPO / "scripts" / "eval" / "microbe_freeze_candidate_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def is_tabpfn(name: str) -> bool:
    return "tabpfn" in str(name)


def main(argv=None) -> int:
    from sentinel.core.registry import log_result

    W = _writer()
    tab = W.registry_table()
    cand = json.loads(CANDIDATE.read_text())
    out, changed = {}, []
    for fam, blk, targets in (("P", "model", W.PRIMARY), ("G", "model_geo", W.GEO)):
        name = cand[blk]["name"]
        for t in targets:
            cands = [n for n in W.PARITY if n != name and t in tab.get(("lodo", fam, n), {})]
            with_t = W.stronger(tab, fam, cands, t)
            without = W.stronger(tab, fam, [n for n in cands if not is_tabpfn(n)], t)
            out[f"{fam}:{t}"] = {"with_tabpfn": with_t, "without_tabpfn": without,
                                 "changes": bool(with_t and without and with_t["model"] != without["model"])}
            if out[f"{fam}:{t}"]["changes"]:
                changed.append(f"{fam}:{t}")
    extra = {"rule": "amendment §6 / deviations 02 §1: best development-LODO parity model that is not the candidate; "
                     "TabPFN entries removed (NO_TABPFN rev1 N-2)",
             "candidate_file_sha256": W.sha_file(CANDIDATE) if hasattr(W, "sha_file") else None,
             "baselines": out, "changed": changed}
    row = log_result(workstream="M3-microbe", experiment="microbe_round3/ssb_no_tabpfn", model="ssb_selection",
                     metric="n_targets_changed", value=float(len(changed)), split="neon_dev/lodo",
                     data_manifests=["microbe_wq"], extra=extra,
                     notes="strongest non-TabPFN simple baseline per target, from the registered development rows")
    print(json.dumps({"row": row["id"], "changed": {k: out[k] for k in changed}}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
