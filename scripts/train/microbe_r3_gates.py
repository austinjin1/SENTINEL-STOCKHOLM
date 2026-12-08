#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""R3-A gates G-A1 and G-A2 (round-3 amendment §3.4), computed once, label-free. The single run IS the logged
run: there is no print-only mode, so the kill-gate values are never peeked at before they are recorded (R3-A review F7).

**When.** After the England read stream (dev02 §5.2) and before the ids freeze (dev02 §5.3; ruling M7). No England
label exists.

**Refusals:**
- without the round-3 stamp;
- without a `microbe_round3/code_pin_r3a` row matching the current files;
- without R3-A budget headroom;
- once a gate row exists;
- before the EA-3 loss report exists (row `ea_150bp_loss_median`). G-A1/G-A2 are defined at the 150-bp view, which
  ruling EA-3 may replace by a re-stream.
- **If that report's median exceeds 5 %,** the gates wait for the lead.

**Inputs:**
- the NEON development vocabulary at 150 bp: DP1.20141.002 before 2024, on M\*'s track `lodo`;
- the England runs that pass M3E §2.3: at least 1,000 retained reads, in the 22 letter groups of `ea_partition.json`,
  with the titles in neither partition excluded.

**Rows.** Two registry rows:
- experiment `microbe_round3_gates`;
- split `m3r3/label_free`;
- metrics `oov_share_median` (G-A1) and `oov_far_share` (G-A2).

The EA guard does not recognise them, by design. Every job is charged to the R3-A budget line (`budget.Charge`).

    PYTHONPATH=. nice -n 10 python -B scripts/train/microbe_r3_gates.py
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"          # host CPU rule of 2026-12-08

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "train"))

from sentinel.core import paths  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402

EXPERIMENT = "microbe_round3_gates"
SPLIT = "m3r3/label_free"
PARTITION = REPO / "docs" / "preregistration" / "microbe_arch_v2_evidence" / "ea_partition.json"


def existing_rows(registry_path: Path | None = None) -> list:
    out = []
    reg = Path(registry_path) if registry_path else paths.REGISTRY_PATH
    if Path(reg).is_file():
        with open(reg) as fh:
            for line in fh:
                if EXPERIMENT in line:
                    r = json.loads(line)
                    if r.get("experiment") == EXPERIMENT and r.get("workstream") == "M3-microbe":
                        out.append(r)
    return out


def england_runs(samples: pd.DataFrame) -> list:
    part = json.loads(PARTITION.read_text())
    s = samples.assign(title=samples["sample_title"].astype(str), sid=samples["sample_id"].astype(str))
    ok = (~s["title"].isin(set(part["titles_in_neither_partition"])) & (s["n_reads"].astype(int) >= 1000)
          & s["title"].str[0].isin(set(part["groups"])))
    return sorted(s.loc[ok, "sid"])


def loss_report(registry_path: Path | None = None) -> dict:
    """The EA-3 label-free 150-bp loss row (``scripts/data/microbe_ea_150_loss.py --log``), or refuse (F7)."""
    rows = []
    reg = Path(registry_path) if registry_path else paths.REGISTRY_PATH
    if Path(reg).is_file():
        with open(reg) as fh:
            rows = [json.loads(x) for x in fh if "ea_150bp_loss_median" in x]
    rows = [r for r in rows if r.get("metric") == "ea_150bp_loss_median" and r.get("workstream") == "M3-microbe"
            and r.get("experiment") == "microbe_round3/ea_stream_qc"]
    if not rows:
        raise SystemExit("no EA-3 150-bp loss report yet: the gates wait for it (R3-A review F7)")
    if (rows[-1].get("extra") or {}).get("flag_over_5pct"):
        raise SystemExit("the EA-3 median loss exceeds 5 %: the gates wait for the lead (re-stream is the default)")
    return rows[-1]


def main(argv=None) -> int:
    import microbe_r3_code_pin as CP

    from sentinel.models.microbe.design import load_design
    from sentinel.models.microbe_ea import design as ED
    from sentinel.models.microbe_r3 import budget as BU
    from sentinel.models.microbe_r3 import gates as GT
    from sentinel.models.microbe_r3.guard import require_round3_stamp

    ap = argparse.ArgumentParser()
    ap.parse_args(argv)
    require_round3_stamp("R3-A gates G-A1/G-A2")
    pin = CP.latest_row()
    if pin is None or not CP.current_matches(pin):
        raise SystemExit("no microbe_round3/code_pin_r3a row matches the current files (P3-1; F7)")
    BU.require_headroom()                 # DG-2 / MB-1: the R3-A line's cap
    if existing_rows():
        raise SystemExit(f"{EXPERIMENT} rows exist already: the gates are computed once")
    loss = loss_report()
    with TrainingRun("M3-microbe", "microbe_round3:r3a_gates", config={"code_pin_row": pin["id"],
                     "ea3_loss_row": loss["id"]}, data=["microbe_wq", "ea_biofilm"], iteration="round3",
                     plan_ref="microbe_round3_amendment.md §3.4") as run, \
            BU.Charge("microbe_round3:r3a_gates", threads=4, timeout_s=6900, run=run):
        d = load_design()
        S = d.samples
        dev = ((S["source_product"].astype(str) == "DP1.20141.002")
               & (pd.to_datetime(S["collect_date"]) < pd.Timestamp("2024-01-01")))
        vocab = GT.neon_vocabulary(d, S.index[dev.to_numpy()])
        ea_dir = paths.PROCESSED / "ea_biofilm"
        smp = pd.read_parquet(ea_dir / "samples.parquet")
        runs = england_runs(smp)
        ea = ED.build(ea_dir, pd.DataFrame(columns=["genus", "family", "order"]))
        ea = type(ea)(ea.samples.loc[runs], ea.tokens[ea.tokens["sample_id"].isin(set(runs))], ea.sequences,
                      ea.holdout_rule, False)
        g = GT.gate_values(ea, vocab)
        g["n_runs"] = len(runs)
        g["code_pin_row"], g["ea3_loss_row"] = pin["id"], loss["id"]
        # The single computation is the logged one (F7): nothing is printed before the rows exist.
        from sentinel.core.registry import log_result

        common = {"workstream": "M3-microbe", "experiment": EXPERIMENT, "model": "r3a_gates", "split": SPLIT,
                  "data_manifests": ["microbe_wq", "ea_biofilm"], "n": g["n_samples"],
                  "extra": {k: v for k, v in g.items() if not isinstance(v, float) or np.isfinite(v)}}
        r1 = log_result(metric="oov_share_median", value=g["oov_share_median"], **common,
                        notes=f"G-A1 (>= {GT.G_A1}): {'pass' if g['g_a1_pass'] else 'fail'}")
        r2 = log_result(metric="oov_far_share", value=g["oov_far_share"], **common,
                        notes=f"G-A2 (>= {GT.G_A2}): {'pass' if g['g_a2_pass'] else 'fail'}")
        run.note(f"rows {r1['id']} {r2['id']}")
    print("rows", r1["id"], r2["id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
