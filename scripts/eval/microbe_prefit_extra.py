#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Pre-fit the strongest simple baselines of the NEON look (round-3 deviations 02, option 2), before the claim.

**Units.** ``prefit_extra.extra_units`` gives (family, route, model, seed, targets) from the freeze candidate. They are
expanded over the 19 development domains. The plan is written once (``prefit_plan_extra.json``) and re-used by every
later call. The 3 targets of deviations 02 §4.2 have no unit.

**Rows.** The same training rows as every other state (``prefit_look.train_ids``: by domain, route and track). No
test row is read.

**Records and limits.**
- Each state is written once, under ``sentinel_runs/microbe/prefit/extra/``. The per-part manifest
  ``prefit_manifest_extra_<F>_<route>.json`` is rewritten atomically after every unit.
- One process per part (flock).
- The script refuses:
  - once the FREEZE or the closed pre-fit record exists, or the manifest is read-only (review R6);
  - before deviations 02 is stamped by the lead;
  - unless the latest ``microbe_round3/code_pin`` row matches the current files (P3-1).
- One ``TrainingRun`` per call; ``--max-hours`` keeps a job under the 2-h rule.

    PYTHONPATH=. nice -n 10 python -B scripts/eval/microbe_prefit_extra.py --part P:timeout --dry-run
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"          # host CPU rule of 2026-12-08: every python process at 4 threads

import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "eval"))

import microbe_prefit as MP  # noqa: E402
from sentinel.core import paths  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402

PLAN = MP.OUT / "prefit_plan_extra.json"
DEV02 = "docs/preregistration/microbe_round3_deviations_02.md"
N_JOBS = 4


def manifest_path(part: str) -> Path:
    f, r = part.split(":")
    return MP.OUT / f"prefit_manifest_extra_{f}_{r}.json"


def unit_key(u: dict, domain: str) -> str:
    return f"extra|{u['family']}|{u['route']}|{domain}|{u['model']}|{u['seed']}"


def fixed_plan() -> dict:
    from sentinel.models.microbe import prefit_extra as PX

    if PLAN.is_file():
        return json.loads(PLAN.read_text())
    cand = json.loads(MP.CANDIDATE.read_text())
    rec = {"candidate_sha256": hashlib.sha256(MP.CANDIDATE.read_bytes()).hexdigest(), "units": PX.extra_units(cand),
           "track_p": cand["model"]["track"], "track_g": cand["model_geo"]["track"],
           "descriptive_targets": list(PX.DESCRIPTIVE), "deviations": DEV02}
    MP.OUT.mkdir(parents=True, exist_ok=True)
    tmp = PLAN.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(PLAN)
    return rec


def require_dev02_stamp() -> str:
    from sentinel.models.microbe_r3.guard import stamped_shas

    cur = hashlib.sha256((REPO / DEV02).read_bytes()).hexdigest()
    rows = stamped_shas().get(DEV02, {})
    if cur not in rows:
        raise SystemExit(f"{DEV02} ({cur[:12]}…) has no lead stamp row: its units are fitted only after the stamp")
    return rows[cur][0]


def refuse_if_closed(part: str) -> None:
    from sentinel.models.microbe.prefit_look import CLOSED_NAME

    if MP.FREEZE.exists() or (MP.OUT / CLOSED_NAME).exists():
        raise SystemExit("the FREEZE or the closed pre-fit record exists: the pre-fit is closed (review R6)")
    mp = manifest_path(part)
    if mp.exists() and not os.access(mp, os.W_OK):
        raise SystemExit(f"{mp} is read-only: the pre-fit is closed (review R6)")


def part_lock(part: str):
    import fcntl

    MP.OUT.mkdir(parents=True, exist_ok=True)
    fam, route = part.split(":")
    fh = open(MP.OUT / f".lock_extra_{fam}_{route}", "a")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        raise SystemExit(f"another extra pre-fit process holds the {part} lock") from None
    return fh


def main(argv=None) -> int:
    import microbe_code_pin as CP

    from sentinel.models.microbe import prefit as PF
    from sentinel.models.microbe import prefit_extra as PX
    from sentinel.models.microbe import prefit_look as PLK

    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=PX.EXTRA_PARTS)
    ap.add_argument("--max-hours", type=float, default=1.75)
    ap.add_argument("--dry-run", action="store_true", help="print the units from the candidate; write nothing")
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.dry_run:
        units = [u for u in PX.extra_units(json.loads(MP.CANDIDATE.read_text()))
                 if f"{u['family']}:{u['route']}" == a.part]
        for u in units:
            print(u["family"], u["route"], u["model"], u["seed"], u["targets"])
        print(f"{a.part}: {len(units)} model-seed units x 19 domains")
        return 0
    refuse_if_closed(a.part)
    stamp_row = require_dev02_stamp()
    lock = part_lock(a.part)  # noqa: F841 — held until the process ends
    fp = fixed_plan()
    units = [u for u in fp["units"] if f"{u['family']}:{u['route']}" == a.part]
    D = MP.designs(fp["track_p"], fp["track_g"])
    doms = PLK.domains()
    todo = [(u, g) for g in doms for u in units]
    pin = CP.latest_row()
    if pin is None or not CP.current_matches(pin):
        raise SystemExit("no microbe_round3/code_pin row matches the current files: register one first (P3-1)")
    mp = manifest_path(a.part)
    man = json.loads(mp.read_text()) if mp.is_file() else {"created": None, "part": a.part, "units": {}}
    man["created"] = man["created"] or dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    man.update(code_pin_row=pin["id"], plan_sha256=hashlib.sha256(PLAN.read_bytes()).hexdigest(),
               candidate_sha256=fp["candidate_sha256"], deviations_02_stamp_row=stamp_row)
    libs = PLK.library_versions()
    longest: dict = {}
    n_new = 0
    cfg = {"part": a.part, "n_states": len(todo), "max_hours": a.max_hours, "code_pin_row": pin["id"],
           "pre_review": True, "deviations_02_stamp_row": stamp_row}
    with TrainingRun("M3-microbe", f"microbe_round3:prefit_extra:{a.part}", config=cfg,
                     data=["microbe_wq", "microbe_wq_geo"], iteration="round3", artifacts_dir=str(MP.OUT / "extra"),
                     plan_ref="microbe_round3_deviations_02.md (option 2); review F16") as run:
        for u, g in todo:
            key = unit_key(u, g)
            if key in man["units"]:
                continue
            if (time.time() - t0 + longest.get(u["model"], 0.0)) / 3600 > a.max_hours:
                run.note(f"stopped at the {a.max_hours} h budget; {len(todo) - len(man['units'])} states remain")
                break
            d = D[u["family"]]
            tr = PLK.train_ids(d, g, u["route"], u["track"])
            t1 = time.time()
            st = PX.fit_extra(u["model"], d, tr, targets=u["targets"], seed=u["seed"], n_jobs=N_JOBS,
                              params=u["params"])
            rel = Path("extra") / u["family"] / u["route"] / f"domain={g}" / f"{u['model']}__seed{u['seed']}.pkl"
            path = MP.OUT / rel
            if path.exists():
                raise SystemExit(f"{path} exists without a manifest entry; inspect before resuming")
            sha = PF.save_state(st, path)
            man["units"][key] = {"path": str(rel), "sha256": sha, "family": u["family"], "route": u["route"],
                                 "domain": g, "model": u["model"], "seed": u["seed"], "targets": u["targets"],
                                 "params": u["params"], "n_train": st.meta["n_train"],
                                 "train_ids_sha256": st.meta["train_ids_sha256"], "code_pin_row": pin["id"],
                                 "pre_review": True, "fit_seconds": round(time.time() - t1, 1), "libraries": libs,
                                 "written": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
            tmp = mp.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(man, indent=1, sort_keys=True))
            tmp.replace(mp)
            longest[u["model"]] = max(longest.get(u["model"], 0.0), time.time() - t1)
            n_new += 1
        run.metric("states_written", n_new)
        run.metric("states_total", len(man["units"]))
        run.metric("states_planned", len(todo))
    n_this = sum(1 for u, g in todo if unit_key(u, g) in man["units"])
    print(f"{a.part} states: {n_this} now, {len(todo)} planned; {n_new} new; {mp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
