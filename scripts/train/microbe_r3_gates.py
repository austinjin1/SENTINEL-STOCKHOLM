#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""R3-A gates G-A1 and G-A2 (round-3 amendment §3.4), once, label-free.

**When.** After the England read stream (dev02 §5.2) and before the ids freeze (dev02 §5.3; ruling M7). No England
label exists.

**Inputs:**
- the NEON development vocabulary at 150 bp: DP1.20141.002 before 2024, on M\\*'s track `lodo`;
- the England runs that pass M3E §2.3: at least 1,000 retained reads, in the 22 letter groups of `ea_partition.json`,
  with the titles in neither partition excluded.

**Rows.** Two registry rows:
- experiment `microbe_round3_gates`;
- split `m3r3/label_free`;
- metrics `oov_share_median` (G-A1) and `oov_far_share` (G-A2).

The EA guard does not recognise them, by design (§3.4). The script refuses if either row already exists. Every R3-A
entry point first requires the lead's stamp of the round-3 files (`microbe_r3.guard`).

    PYTHONPATH=. nice -n 10 python -B scripts/train/microbe_r3_gates.py            # print only
    PYTHONPATH=. nice -n 10 python -B scripts/train/microbe_r3_gates.py --log      # write the two rows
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

from sentinel.core import paths  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402

EXPERIMENT = "microbe_round3_gates"
SPLIT = "m3r3/label_free"
PARTITION = REPO / "docs" / "preregistration" / "microbe_arch_v2_evidence" / "ea_partition.json"


def existing_rows() -> list:
    out = []
    reg = paths.REGISTRY_PATH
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


def main(argv=None) -> int:
    from sentinel.models.microbe.design import load_design
    from sentinel.models.microbe_ea import design as ED
    from sentinel.models.microbe_r3 import budget as BU
    from sentinel.models.microbe_r3 import gates as GT
    from sentinel.models.microbe_r3.guard import require_round3_stamp

    ap = argparse.ArgumentParser()
    ap.add_argument("--log", action="store_true", help="write the two gate rows (once)")
    a = ap.parse_args(argv)
    require_round3_stamp("R3-A gates G-A1/G-A2")
    BU.require_headroom()                 # DG-2: the 35 six-thread job-hour cap of amendment §3.8
    t0 = BU.snapshot()
    if a.log and existing_rows():
        raise SystemExit(f"{EXPERIMENT} rows exist already: the gates are computed once")
    with TrainingRun("M3-microbe", "microbe_round3:r3a_gates", config={"log": a.log}, data=["microbe_wq", "ea_biofilm"],
                     iteration="round3", plan_ref="microbe_round3_amendment.md §3.4") as run:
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
        g["budget"] = BU.record(run, t0, threads=4)
        run.metric("oov_share_median", g["oov_share_median"])
        run.metric("oov_far_share", g["oov_far_share"])
        print(json.dumps(g, indent=1))
        if a.log:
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
