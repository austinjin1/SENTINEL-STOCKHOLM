#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Plan D-5 (review W4 / O8): retroactive run-log entries for three M1 step-1 runs that were never wrapped in
`TrainingRun`.

The runs:
- the SONDE-HF C1 step-1 fit of 2026-11-12, from `sentinel_runs/sonde/v2_step1/hf_c1/{info,history,DONE}`;
- the two step-1 GBM-NWP processes of 2026-11-13 and 2026-11-14, from their GPU-hour registry rows
  (`sonde_arch_v2/gbm_gpu_hours`, ids `aa2eae6f2a99` and `f7a55e43727a`).

How the entries are written:
- They are appended to `logs/training_runs.jsonl` and `TRAINING_LOG.md` with the record schema of
  `sentinel.core.runlog.TrainingRun`, through its own locked append.
- Each is marked RETROACTIVE in `status`, `iteration` and `notes`.
- Start times and durations are reconstructed from the files named in each entry. Code state was not recorded at
  run time, and is not invented.
- Existing entries are never edited. A second run of this script refuses, so entries are never duplicated.

    python -B scripts/eval/sonde_d5_retro_runlog_20261208.py
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sentinel.core import paths  # noqa: E402
from sentinel.core import runlog as RL  # noqa: E402

MARK = "RETROACTIVE (plan D-5)"
HF = paths.RUNS_ROOT / "sonde" / "v2_step1" / "hf_c1"
GBM_ROWS = ("aa2eae6f2a99", "f7a55e43727a")


def _registry_rows(ids) -> dict:
    out = {}
    with open(REPO / "results" / "registry.jsonl") as fh:
        for line in fh:
            if any(f'"id": "{i}"' in line for i in ids):
                r = json.loads(line)
                out[r["id"]] = r
    return out


def _append(rec: dict) -> None:
    RL._locked_append(RL.TRAINING_LOG_JSONL, json.dumps(rec, default=str) + "\n")
    cfg = "\n".join(f"  - {k}: {v}" for k, v in sorted(rec["config"].items())) or "  - (none)"
    met = "\n".join(f"  - {k}: {v:.6g}" for k, v in sorted(rec["metrics"].items())) or "  - (none)"
    md = (f"\n## {rec['workstream']} / {rec['experiment']} — {rec['start']} — {MARK}\n"
          f"- **Plan ref**: {rec['plan_ref']} | **Iteration**: {rec['iteration']}\n"
          f"- **Status**: {rec['status']} | **Duration**: {rec['duration_min']:.1f} min | **Hardware**: "
          f"{rec['hardware']}\n- **Code**: not recorded at run time\n- **Data**: {', '.join(rec['data']) or '—'}\n"
          f"- **Config**:\n{cfg}\n- **Final metrics**:\n{met}\n- **Notes**: {' / '.join(rec['notes'])}\n"
          f"- **Artifacts**: {rec['artifacts_dir'] or '—'}\n")
    RL._locked_append(RL.TRAINING_LOG_MD, md)


def main() -> int:
    if MARK in RL.TRAINING_LOG_JSONL.read_text():
        raise SystemExit("D-5 entries already exist; never duplicated")
    written = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    base = {"workstream": "M1-sonde", "plan_ref": "docs/plans/round3/M1_round3_plan.md D-5",
            "iteration": "retroactive", "host": "(not recorded)", "code": {"recorded": False}}
    hist = json.loads((HF / "history.json").read_text())
    done = json.loads((HF / "DONE").read_text())
    info = json.loads((HF / "info.json").read_text())
    minutes = sum(h["minutes"] for h in hist["history"])
    end = dt.datetime.fromtimestamp((HF / "DONE").stat().st_mtime)
    recs = [{**base, "experiment": "sonde_arch_v2/step1 hf_c1 fit", "start": (end - dt.timedelta(minutes=minutes))
             .strftime("%Y-%m-%d %H:%M"), "duration_min": round(minutes, 2), "status": f"✅ Completed — {MARK}",
             "config": {"arm": "sonde_hf", "config": "C1", **done.get("optimizer", {})},
             "config_hash": None, "data": [f"use={info.get('use')}", f"product={info.get('product')}"],
             "metrics": {"epochs": float(done["epochs"]), "best_es_loss": float(done["best"])},
             "notes": [MARK, f"written {written} by scripts/eval/sonde_d5_retro_runlog_20261208.py",
                       f"start = DONE mtime minus the sum of epoch minutes in history.json ({minutes:.1f} min; the "
                       "CPU build before the first epoch is not included)",
                       "the original run was not wrapped in TrainingRun"],
             "hardware": "(not recorded)", "artifacts_dir": str(HF)}]
    rows = _registry_rows(GBM_ROWS)
    for rid in GBM_ROWS:
        r = rows[rid]
        t1 = dt.datetime.fromisoformat(r["timestamp"]).astimezone()
        mins = float(r["value"]) * 60
        recs.append({**base, "experiment": f"sonde_arch_v2/step1 gbm process ({r['model']})",
                     "start": (t1 - dt.timedelta(minutes=mins)).strftime("%Y-%m-%d %H:%M"),
                     "duration_min": round(mins, 2), "status": f"✅ Process ended — {MARK}",
                     "config": {"registry_row": rid, "split": r.get("split")}, "config_hash": None,
                     "data": ["use=step1"], "metrics": {"gpu_hours": float(r["value"]), "boosters": float(r.get("n") or 0)},
                     "notes": [MARK, f"written {written} by scripts/eval/sonde_d5_retro_runlog_20261208.py",
                               f"from GPU-hour registry row {rid} (timestamp = process end; duration = GPU wall time "
                               "from lock to end)", "the original process was not wrapped in TrainingRun"],
                     "hardware": "(not recorded)", "artifacts_dir": str(paths.RUNS_ROOT / "sonde" / "v2_step1" /
                                                                       "gbm_boosters")})
    for rec in recs:
        _append(rec)
        print(json.dumps({k: rec[k] for k in ("experiment", "start", "duration_min", "status")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
