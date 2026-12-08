#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The England ids freeze, ``docs/preregistration/microbe_ea_ids.json`` (deviations 02 §5.3; M3E §2.5; deviations 03
§2.1; lead ruling M7). **Label-free. It runs before any England label file exists.**

**Preconditions, checked in this order:**
- the lead-written NEON freeze;
- no ids file yet (it is written once);
- the R3-A gate rows G-A1 and G-A2 in the registry (ruling M7: read stream → G-A1/G-A2 → ids freeze);
- the read stream's outputs;
- the NEON window taxonomy and every core England state of the fixed plan (``scripts/eval/microbe_ea_prefit.py``).

**Contents:**
- **The runs.** The runs passing M3E §2.3 (at least 1,000 retained reads), in the 22 letter groups of
  ``ea_partition.json``, with the titles in neither partition excluded. Given per group, with n per group and in
  total, plus the §10.2 partition copied and the statement "H4 not run …; design A with 22 groups scored".
- **The ICC bound** (dev02 §0). The between-group share of variance of each SENTINEL model's England predictions
  (``microbe_ea.power.icc1``). A head's bound is the largest over its family's SENTINEL models. Then design effect,
  n_eff, SE(ρ), MDE(Δρ) at r = 0.8, and the confirmatory heads (MDE ≤ 0.20).
- **The fixed column mapping** of dev02 §4.2, checked against ``ea_water_chem_header.json``.
- **The EA model list** (at most 5) and the comparator lists, from the fixed England plan.
- The sha256 of every input, and of the label-free predictions used for the bound (written beside the plan).

**Records.**
- The file is written with O_EXCL and set to mode 0444.
- Two pre-look registry rows: ``ids_frozen`` and ``power_bounded`` (workstream ``M3-microbe``, experiment
  ``microbe_ea_test``, split ``ea_england/ids_freeze``).

    PYTHONPATH=. python -B scripts/eval/microbe_ea_ids.py            # print the record; write nothing
    PYTHONPATH=. python -B scripts/eval/microbe_ea_ids.py --write
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"          # host CPU rule of 2026-12-08: every python process at 4 threads

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "eval"))

import microbe_ea_prefit as EP  # noqa: E402
from sentinel.core import paths  # noqa: E402

EVID = REPO / "docs" / "preregistration" / "microbe_arch_v2_evidence"
PARTITION = EVID / "ea_partition.json"
HEADER = EVID / "ea_water_chem_header.json"
MIN_READS = 1000
GATE_EXPERIMENT = "microbe_round3_gates"
GATE_METRICS = ("oov_share_median", "oov_far_share")
STATEMENT = "H4 not run (ruling A2/OQ6: no site key in the header, E8); design A with 22 groups scored"


def gate_rows() -> dict:
    out = {}
    reg = paths.REGISTRY_PATH
    if Path(reg).is_file():
        with open(reg) as fh:
            for line in fh:
                if GATE_EXPERIMENT in line:
                    r = json.loads(line)
                    if (r.get("workstream") == "M3-microbe" and r.get("experiment") == GATE_EXPERIMENT
                            and r.get("metric") in GATE_METRICS):
                        out[r["metric"]] = r["id"]
    return out


def frozen_runs(samples: pd.DataFrame, part: dict) -> tuple[dict, dict]:
    """{group: [runs]} of the runs passing M3E §2.3 in the 22 partition groups, and the exclusion counts."""
    s = samples.assign(sample_id=samples["sample_id"].astype(str), title=samples["sample_title"].astype(str))
    groups = set(part["groups"])
    excl_title = s["title"].isin(set(part["titles_in_neither_partition"]))
    low = s["n_reads"].astype(int) < MIN_READS
    grp = s["title"].str[0]
    ok = ~excl_title & ~low & grp.isin(groups)
    by = {g: sorted(s.loc[ok & (grp == g), "sample_id"]) for g in sorted(groups)}
    rep = {"n_runs_stream": int(len(s)), "n_excluded_titles": int(excl_title.sum()),
           "n_below_min_reads": int((low & ~excl_title).sum()), "n_outside_groups": int((~grp.isin(groups) & ~excl_title
                                                                                          & ~low).sum()),
           "n_frozen": int(ok.sum())}
    return by, rep


def block_now() -> dict:
    """A pins block over the current core manifests and the NEON window taxonomy (each file hashed now)."""
    rec = EP.inputs_record()["inputs"]
    if "neon_window_taxonomy" not in rec:
        raise SystemExit("the NEON window taxonomy is not written: run microbe_ea_prefit.py --stage inputs")
    mans = {}
    for fam in ("P", "G"):
        mp = EP.manifest_path("core", fam)
        if not mp.is_file():
            raise SystemExit(f"{mp} is missing: run microbe_ea_prefit.py --stage core --family {fam}")
        mans[f"core:{fam}"] = {"path": mp.name, "sha256": EP.sha(mp)}
    return {"dir": str(EP.OUT.relative_to(paths.RUNS_ROOT)), "manifests": mans,
            "inputs": {"neon_window_taxonomy": {"path": rec["neon_window_taxonomy"]["path"],
                                                "sha256": rec["neon_window_taxonomy"]["sha256"]}}}


def build(write: bool) -> dict:
    from sentinel.models.microbe_ea import look as LK
    from sentinel.models.microbe_ea import plan as PL
    from sentinel.models.microbe_ea import power as PW

    fr, fsha = EP.neon_freeze()
    target = EP.IDS
    if target.exists():
        raise SystemExit(f"{target} exists: the ids freeze is written once")
    gates = gate_rows()
    if write and set(gates) != set(GATE_METRICS):
        raise SystemExit(f"the G-A1/G-A2 gate rows are not all in the registry ({gates}); ruling M7 order")
    fp = EP.fixed_plan()
    if fp["neon_freeze_sha256"] != fsha:
        raise SystemExit("the fixed England plan was written from another NEON freeze")
    done = {k for fam in ("P", "G") for k in EP.load_manifest("core", fam)["units"]}
    missing = [EP.unit_key(u) for u in fp["core_units"] if EP.unit_key(u) not in done]
    if missing:
        raise SystemExit(f"{len(missing)} core England states are not written, e.g. {missing[:3]}")
    ea_dir = paths.PROCESSED / "ea_biofilm"
    part = json.loads(PARTITION.read_text())
    by, rep = frozen_runs(LK.ea_samples(ea_dir), part)
    n_by = {g: len(r) for g, r in by.items()}
    realised = sum(1 for v in n_by.values() if v > 0)
    if realised != 22:
        raise SystemExit(f"{realised} letter groups hold frozen runs, not 22: report to the lead before any freeze")
    runs = sorted(r for v in by.values() for r in v)
    group_of = pd.Series({r: g for g, v in by.items() for r in v}).reindex(runs)
    block = block_now()
    design = LK.ea_design(block, ea_dir)
    lst = fp["lists"]
    out_dir = EP.OUT / "ids_freeze"
    icc, pred_files = {}, {}
    for fam in ("P", "G"):
        names = [lst[fam]["candidate"], *lst[fam]["secondary"]]
        res = LK.predict(block, fam, names, design, runs)
        for nm, (mean, _) in res.items():
            for h in lst[fam]["heads"]:
                icc.setdefault(h, {})[nm] = PW.icc1(mean[h].to_numpy(float), group_of.to_numpy())
            if write:
                f = out_dir / f"{fam}__{nm}.parquet"
                f.parent.mkdir(parents=True, exist_ok=True)
                mean.to_parquet(f)
                pred_files[f.name] = EP.sha(f)
    m_bar = PW.mbar(n_by.values())
    mdes = {h: {**PW.mde(max(v.values()), len(runs), m_bar), "icc_by_model": v} for h, v in icc.items()}
    conf = PW.confirmatory({h: mdes[h] for h in PL.ADDED})
    header = json.loads(HEADER.read_text())["columns"]
    cmap = {**PL.COLUMN_MAP, **PL.SENSITIVITY}
    absent = sorted(c for c in cmap.values() if c not in header)
    if absent:
        raise SystemExit(f"mapped label columns absent from the header file: {absent}")
    sm = sorted({lst["P"]["candidate"], lst["G"]["candidate"], *lst["P"]["secondary"], *lst["G"]["secondary"]})
    rec = {
        "created": EP.now(), "design": "A", "h4": "not_run", "groups_scored": 22, "statement": STATEMENT,
        "confirmatory_determinands": conf,
        "descriptive_determinands": sorted(h for h in PL.ADDED if h not in conf),
        "tabpfn_ruling": {"rule": "no TabPFN anywhere; no target loses label eligibility because of TabPFN "
                                  "(LEAD_RULING_NO_TABPFN_20261208_rev1.md, row 646092e919b2; deviations 06)"},
        "registered_head": PL.REGISTERED_HEAD, "runs": runs, "runs_by_group": by, "n_by_group": n_by,
        "n_total": len(runs), "exclusions": rep, "min_retained_reads": MIN_READS,
        "partition_10_2": {k: part[k] for k in ("ea_test_groups", "ea_dev_groups", "n_test_runs", "n_dev_runs",
                                                "titles_in_neither_partition", "rule", "draws")},
        "power": {"rule": "dev02 §0: MDE(Δρ) at r = 0.8 > 0.20 → descriptive; < 2 confirmatory → no comparative claim",
                  "rho0": PW.RHO0, "r": PW.R_PAIRED, "power": PW.POWER, "holm_k": PW.K_HOLM, "m_bar": m_bar,
                  "icc_estimator": "one-way ANOVA ICC(1), unequal groups, on each model's England predictions",
                  "bound": "per head, the largest ICC over its family's SENTINEL models", "by_head": mdes},
        "column_map": PL.COLUMN_MAP, "sensitivity": PL.SENSITIVITY, "column_map_checked_against": {
            "file": str(HEADER.relative_to(REPO)), "sha256": EP.sha(HEADER), "all_present": True},
        "ea_models": {"list": sm, "n": len(sm), "by_family": {f: {k: lst[f][k] for k in ("candidate", "secondary")}
                                                              for f in ("P", "G")}, "runner_up": lst["P"]["runner_up"]},
        "comparators": {h: c for f in ("P", "G") for h, c in lst[f]["comparators"].items()},
        "inputs": {"neon_freeze_sha256": fsha, "ea_prefit_plan_sha256": EP.sha(EP.PLAN), "pins_block": block,
                   "ea_partition_sha256": EP.sha(PARTITION), "gate_rows": gates,
                   "stream_files": {f.name: EP.sha(f) for f in sorted(ea_dir.glob("*.parquet"))},
                   "bound_predictions": pred_files},
    }
    if len(sm) > 5:
        raise SystemExit(f"{len(sm)} SENTINEL models in the EA list; the cap is 5 (B8)")
    if write:
        fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        with os.fdopen(fd, "w") as fh:
            fh.write(json.dumps(rec, indent=1, default=str))
        os.chmod(target, 0o444)
        log_rows(rec, EP.sha(target))
    return rec


def log_rows(rec: dict, sha256: str) -> None:
    from sentinel.core.registry import log_result

    common = {"workstream": "M3-microbe", "experiment": "microbe_ea_test", "model": "microbe_ea_ids_freeze",
              "split": "ea_england/ids_freeze", "data_manifests": ["ea_biofilm"]}
    a = log_result(**common, metric="ids_frozen", value=float(rec["n_total"]), n=rec["n_total"],
                   extra={"ids_sha256": sha256, "n_by_group": rec["n_by_group"], "exclusions": rec["exclusions"],
                          "statement": rec["statement"]},
                   notes="deviations 02 §5.3 ids freeze (label-free); deviations 03 §2.1 pre-look row")
    b = log_result(**common, metric="power_bounded", value=float(len(rec["confirmatory_determinands"])),
                   extra={"ids_sha256": sha256, "confirmatory": rec["confirmatory_determinands"],
                          "mde_by_head": {h: v["mde_delta_rho"] for h, v in rec["power"]["by_head"].items()},
                          "icc_bound_by_head": {h: v["icc"] for h, v in rec["power"]["by_head"].items()}},
                   notes="deviations 02 §0 label-free ICC bound and MDE(Δρ); deviations 03 §2.1 pre-look row")
    print("rows", a["id"], b["id"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write the ids file (once, 0444) and its two pre-look rows")
    a = ap.parse_args(argv)
    rec = build(a.write)
    show = {k: v for k, v in rec.items() if k not in ("runs", "runs_by_group")}
    print(json.dumps(show, indent=1, default=str)[:6000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
