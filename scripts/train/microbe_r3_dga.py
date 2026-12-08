#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""DG-A, R3-A's NEON-only development gate (round-3 amendment §3.4; deviations 03 and its rulings DG-1 to DG-3).
**DG-A is a kill gate. It runs only after R3-A's independent code review** (rulings M6 and 2026-12-08).

**Units.**
- Part `a`: (outer domain g, draw d) for the 19 `lodo` domains and draws 0–2. A random 30 % of clusters is removed
  from the training samples.
- Part `b`: (g, no removal). The outer anchors are the NEON pre-fit's pinned M\\* states of domain g on the
  `timeout` route.

Each unit runs ``microbe_r3.dga.run_unit``:
- the nested 5-fold anchor cross-fit;
- the outer anchor;
- R3-A at seeds 0–2;
- V4-XGB-nn.

Its predictions are written once, with their sha256, in the part's manifest. A stop resumes on the next call.
`--score` computes the deviations-03 §3 statistics once every unit of the part exists. They go to the registry:
experiment `microbe_round3/r3a_dga`, split `neon_dev/lodo`.

**Guards.**
- The round-3 stamp; the lead's stamp of deviations 03.
- A matching `microbe_round3/code_pin_r3a` row; headroom on the R3-A budget line (MB-1).
- `--review` must name the review of the R3-A code, `docs/preregistration/reviews/microbe_r3a_*review*.md`, whose
  verdict line reads PASS.
- user + sys, threads and wall are recorded per job (DG-2).

    PYTHONPATH=. nice -n 10 python -B scripts/train/microbe_r3_dga.py --part a --review <review.md> --max-hours 1.75
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"          # host CPU rule of 2026-12-08

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "train"))

from sentinel.core import paths  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402

OUT = paths.RUNS_ROOT / "microbe" / "r3a" / "dga"
DEV03 = "docs/preregistration/microbe_round3_deviations_03.md"
N_JOBS = 4


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def require_review(path: str) -> str:
    p = Path(path)
    if not p.is_file() or p.parent.resolve() != (REPO / "docs" / "preregistration" / "reviews").resolve() \
            or not re.match(r"microbe_r3a_.*review.*\.md$", p.name):
        raise SystemExit("DG-A runs only after the R3-A code review: --review must name it")
    head = p.read_text()[:4000]
    if not re.search(r"Verdict[^\n]*PASS", head, re.IGNORECASE):
        raise SystemExit(f"{p} does not record a PASS verdict")
    return sha(p)


def require_dev03_stamp() -> str:
    from sentinel.models.microbe_r3.guard import stamped_shas

    cur = sha(REPO / DEV03)
    rows = stamped_shas().get(DEV03, {})
    if cur not in rows:
        raise SystemExit(f"{DEV03} has no lead stamp at its current sha256")
    return rows[cur][0]


def manifest_path(part: str) -> Path:
    return OUT / f"dga_manifest_{part}.json"


def units(part: str, doms: list) -> list:
    from sentinel.models.microbe_r3 import dga as DG

    return [(g, d) for g in doms for d in DG.DRAWS] if part == "a" else [(g, None) for g in doms]


def outer_from_prefit(g: str) -> dict:
    """The NEON pre-fit's pinned M\\* member states of domain g (`timeout`): ridge seed 0, XGB seeds 0–2."""
    from sentinel.models.microbe import prefit as PF

    base = paths.RUNS_ROOT / "microbe" / "prefit"
    man = json.loads((base / "prefit_manifest_P_timeout.json").read_text())["units"]
    out = {"ridge": None, "xgb": {}}
    for e in man.values():
        if e["domain"] != g:
            continue
        if e["model"] == "ridge_v4clr":
            out["ridge"] = PF.load_state(base / e["path"], e["sha256"], name="ridge_v4clr", seed=0)
        elif e["model"] == "xgb_v4clr":
            out["xgb"][int(e["seed"])] = PF.load_state(base / e["path"], e["sha256"], name="xgb_v4clr",
                                                       seed=int(e["seed"]))
    if out["ridge"] is None or sorted(out["xgb"]) != [0, 1, 2]:
        raise SystemExit(f"the NEON pre-fit lacks M* states of domain {g} (DG-A (b) needs them)")
    return out


def main(argv=None) -> int:
    import microbe_r3_code_pin as CP
    import microbe_r3_prep as PR

    from sentinel.models.microbe.design import TARGET_NAMES, load_design
    from sentinel.models.microbe.prefit_look import domains
    from sentinel.models.microbe_r3 import budget as BU
    from sentinel.models.microbe_r3 import dga as DG
    from sentinel.models.microbe_r3 import gates as GT
    from sentinel.models.microbe_r3.guard import require_round3_stamp

    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("a", "b"))
    ap.add_argument("--review", required=True, help="the PASS review of the R3-A code")
    ap.add_argument("--max-hours", type=float, default=1.75)
    ap.add_argument("--score", action="store_true", help="compute and log the gate once every unit exists")
    a = ap.parse_args(argv)
    t_start = time.time()
    require_round3_stamp("R3-A DG-A")
    stamp = require_dev03_stamp()
    review_sha = require_review(a.review)
    BU.require_headroom()
    pin = CP.latest_row()
    if pin is None or not CP.current_matches(pin):
        raise SystemExit("no microbe_round3/code_pin_r3a row matches the current files (P3-1)")
    doms = domains()
    todo = units(a.part, doms)
    mp = manifest_path(a.part)
    man = json.loads(mp.read_text()) if mp.is_file() else {"part": a.part, "units": {}}
    t0 = BU.snapshot()
    cfg = {"part": a.part, "code_pin_row": pin["id"], "deviations_03_stamp": stamp, "review_sha256": review_sha,
           "score": a.score}
    with TrainingRun("M3-microbe", f"microbe_round3:r3a_dga:{a.part}", config=cfg, data=["microbe_wq"],
                     iteration="round3", artifacts_dir=str(OUT), plan_ref="amendment §3.4; deviations 03") as run:
        d = load_design()
        dev = PR.dev_ids(d)
        S = d.samples
        targets = list(TARGET_NAMES)
        if a.score:
            missing = [f"{g}|{dd}" for g, dd in todo if f"{g}|{dd}" not in man["units"]]
            if missing:
                raise SystemExit(f"{len(missing)} DG-A units are not written; no score")
            res = {}
            for g, dd in todo:
                e = man["units"][f"{g}|{dd}"]
                u = {}
                for kind in ("r3a", "xgb_nn", "anchor"):
                    u[kind] = {}
                    for s in DG.SEEDS:
                        f = OUT / e["files"][f"{kind}_s{s}"]["path"]
                        if sha(f) != e["files"][f"{kind}_s{s}"]["sha256"]:
                            raise SystemExit(f"{f} differs from its manifest")
                        u[kind][s] = pd.read_parquet(f)
                res[(g, dd)] = u
            y = S.loc[dev, targets].astype(float)
            gate = DG.gate_a(y, res) if a.part == "a" else DG.gate_b(y, res)
            from sentinel.core.registry import log_result

            row = log_result(workstream="M3-microbe", experiment="microbe_round3/r3a_dga", model="r3a_seqshare_x",
                             metric=f"dga_{a.part}_mean_diff", value=gate["mean_diff"], split="neon_dev/lodo",
                             data_manifests=["microbe_wq"], extra={**gate, "code_pin_row": pin["id"],
                                                                   "manifest_sha256": sha(mp), "rule": "deviations 03 §3"},
                             notes=f"DG-A ({a.part}) {'pass' if gate['pass'] else 'fail'}")
            run.note(f"row {row['id']}")
            BU.record(run, t0, threads=N_JOBS)
            print(json.dumps(gate, indent=1, default=str), "row", row["id"])
            return 0
        prep = PR.load_prep()
        w = prep["windows"]
        cluster_of = dict(zip(w["w150"], w["cluster"].astype(int)))
        phi_of = dict(zip(w["w150"], prep["phi"]))
        t150 = GT.view150(d)
        t150 = t150[t150["sample_id"].isin(set(map(str, dev)))]
        seq_cluster = t150.drop_duplicates("seq_id").set_index("seq_id")["w150"].map(cluster_of)
        n_new = 0
        for g, dd in todo:
            key = f"{g}|{dd}"
            if key in man["units"]:
                continue
            if (time.time() - t_start) / 3600 > a.max_hours * 0.75:     # a unit takes several minutes
                run.note("stopped at the budget; rerun to continue")
                break
            BU.require_headroom()
            dom = S.loc[dev, "domain_id"].astype(str)
            tr, te = dev[(dom != g).to_numpy()], dev[(dom == g).to_numpy()]
            outer = outer_from_prefit(g) if dd is None else None
            out = DG.run_unit(d, g, dd, tokens150=t150, seq_cluster=seq_cluster, cluster_of=cluster_of,
                              phi_of=phi_of, targets=targets, train_ids=tr, test_ids=te, outer_anchor=outer,
                              n_jobs=N_JOBS)
            files = {}
            udir = OUT / a.part / f"{g}_{dd}"
            udir.mkdir(parents=True, exist_ok=True)
            for kind in ("r3a", "xgb_nn", "anchor"):
                for s, f in out[kind].items():
                    p = udir / f"{kind}_s{s}.parquet"
                    f.to_parquet(p)
                    files[f"{kind}_s{s}"] = {"path": str(p.relative_to(OUT)), "sha256": sha(p)}
            man["units"][key] = {"files": files, "s": out["s"], "criterion": out["criterion"],
                                 "removed": out["removed"], "nn": out["nn"],
                                 "inner_sets_sha256": [hashlib.sha256("|".join(sorted(map(str, x))).encode()).hexdigest()
                                                       for x in out["inner_sets"]],
                                 "written": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
            tmp = mp.with_suffix(".tmp")
            tmp.write_text(json.dumps(man, indent=1, default=str))
            tmp.replace(mp)
            n_new += 1
        run.metric("units_written", n_new)
        run.metric("units_total", len(man["units"]))
        BU.record(run, t0, threads=N_JOBS)
    print(f"DG-A {a.part}: {len(man['units'])}/{len(todo)} units; {n_new} new")
    return 0


if __name__ == "__main__":
    sys.exit(main())
