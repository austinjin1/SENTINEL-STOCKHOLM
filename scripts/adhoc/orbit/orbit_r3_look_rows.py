#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Print a v1 look's registered rows exactly as written (read-only; for the report to the lead).

Prints, from ``results/registry.jsonl``, for the look's experiment (and its ``_wbsens`` sensitivity experiment):
the control rows, the ``n_skipped_cells`` row with its skip kinds, every ``mdsa_diff_vs_*`` row of stratum ``all``
(value, CI, p, n), every per-seed ``n_seeds_better_vs_*`` row (with ``all_seeds_better``) and every row of the
sensitivity run. Numbers are printed with ``repr`` so nothing is rounded.

    python -B scripts/adhoc/orbit/orbit_r3_look_rows.py --look M2/test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from sentinel.models.orbit import testlook as TL  # noqa: E402


def rows_of(experiment: str) -> list[dict]:
    out = []
    with (REPO / "results" / "registry.jsonl").open() as fh:
        for line in fh:
            if experiment in line:
                r = json.loads(line)
                if r.get("experiment") == experiment:
                    out.append(r)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--look", required=True, choices=list(TL.LOOKS))
    ap.add_argument("--version", default="dev_v5")
    a = ap.parse_args()
    exp = TL.experiment(a.look, a.version)
    rows = rows_of(exp)
    print(f"experiment {exp}: {len(rows)} rows")
    for r in rows:
        if r["metric"] in TL.CONTROL_METRICS:
            print(f"CONTROL {r['id']} {r['timestamp']} {r['metric']} value={r['value']!r} split={r['split']}")
    for r in rows:
        if r["metric"] == "n_skipped_cells":
            ex = r.get("extra") or {}
            print(f"SKIPS {r['id']} n_skipped_cells value={r['value']!r} by_kind={ex.get('skip_counts_by_kind')}")
            for s in ex.get("skipped_cells", []):
                print("  skip", json.dumps(s, default=str))
    for r in rows:
        if r["metric"].startswith("mdsa_diff_vs_") and str(r["split"]).endswith(":all") and r["model"] == "SENTINEL":
            ex = r.get("extra") or {}
            print(f"PAIR {r['id']} {r['split']} {r['target']} {r['metric']} value={r['value']!r} "
                  f"ci=[{r['ci_low']!r}, {r['ci_high']!r}] p={ex.get('p_value')!r} n={r['n']}")
    for r in rows:
        if r["metric"].startswith("n_seeds_better_vs_"):
            ex = r.get("extra") or {}
            print(f"SEEDS {r['id']} {r['split']} {r['target']} {r['metric']} value={r['value']!r} n_seeds={r['n']} "
                  f"all_seeds_better={ex.get('all_seeds_better')}")
    for r in rows:
        if r["model"].startswith("SENTINEL:seed") and str(r["split"]).endswith(":all"):
            print(f"SEED {r['id']} {r['split']} {r['target']} {r['model']} {r['metric']} value={r['value']!r} n={r['n']}")
    sens = rows_of(f"{exp}_wbsens")
    print(f"experiment {exp}_wbsens: {len(sens)} rows")
    for r in sens:
        ex = r.get("extra") or {}
        ci = f" ci=[{r.get('ci_low')!r}, {r.get('ci_high')!r}]" if r.get("ci_low") is not None else ""
        keep = {k: ex[k] for k in ("p_value", "n_waterbodies", "roleblock", "all_diffs_negative", "all_ci_exclude0",
                                   "iut_p", "h2_pass", "in_family", "n_frozen", "n_seeds_scored", "n_seeds_better",
                                   "all_seeds_better_frozen_code", "skip_counts_by_kind") if k in ex}
        print(f"SENS {r['id']} {r['split']} {r.get('target')} {r['model']} {r['metric']} value={r['value']!r}{ci} "
              f"n={r.get('n')} {json.dumps(keep, default=str)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
