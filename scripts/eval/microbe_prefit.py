#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Pre-fit every per-domain final model and reference of the NEON look, BEFORE the claim
(``docs/preregistration/microbe_round3_deviations_01.md``; lead ruling of 2026-12-07, option 2).

**Units.** One unit is (family, route, domain g, model, seed):
- family P on the routes ``timeout`` and ``reserve`` (sample descriptors off on ``reserve``), with the targets of
  H-M3. The models are the members of M\\* and every H-M3 reference of the freeze candidate, ensembles expanded to
  their members;
- family G on the route ``timeout``, with the GEO-8 targets. The models are M\\*_GEO and its references, with
  ``tier0_best`` expanded through the family-G choice file;
- seeds 0–2 for stochastic models, 0 otherwise.

**Training rows.** The development design only (``load_design()`` without holdout), events outside g. The
.001 2017–18 rows join only on the ``lodo_x001`` track. Family G gets its development targets through
``archv2.attach_master``, which refuses every protected id. **No test row is read.**

**Records and limits.**
- Each state is written once (``prefit.save_state``) under ``sentinel_runs/microbe/prefit/``, and the manifest
  (``prefit_manifest.json``) is rewritten atomically after every unit.
- The run refuses unless the latest ``microbe_round3/code_pin`` row matches the current files (P3-1).
- One ``TrainingRun``. It stops cleanly before ``--max-hours`` (2-h rule) and resumes on the next call, skipping every
  unit already in the manifest.

    PYTHONPATH=. python -B scripts/eval/microbe_prefit.py --max-hours 1.75
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"          # host CPU rule of 2026-12-08: every python process at 4 threads

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "eval"))

from sentinel.core import paths  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402

OUT = paths.RUNS_ROOT / "microbe" / "prefit"
PLAN = OUT / "prefit_plan.json"
PARTS = ("P:timeout", "P:reserve", "G:timeout")


def manifest_path(part: str) -> Path:
    f, r = part.split(":")
    return OUT / f"prefit_manifest_{f}_{r}.json"
CANDIDATE = REPO / "docs" / "preregistration" / "FREEZE_microbe_candidate.json"
N_JOBS = 4                     # host CPU rule of 2026-12-08 (thread cap 4); n_jobs does not change a fitted state


def members(name: str) -> list[str]:
    return name[4:].split("+") if name.startswith("ens_") else [name]


def unit_key(family, route, domain, model, seed) -> str:
    return f"{family}|{route}|{domain}|{model}|{seed}"


def plan(cand: dict) -> list[dict]:
    """The ordered unit list (cheap models first within each fold, so that a stop leaves whole folds)."""
    from sentinel.data.microbe_geo import GEO_TARGETS
    from sentinel.models.microbe import archv2 as AV
    from sentinel.models.microbe import geo_look as GEO
    from sentinel.models.microbe.design import TARGET_NAMES

    m = cand["model"]
    p_models = []
    for nm in [m["name"]] + list(m["comparators"]):
        for x in members(nm):
            if x not in p_models:
                p_models.append(x)
    mg = cand["model_geo"]
    g_models = GEO.model_names(mg, GEO.tier0_choice(mg["track"]))
    units = []
    for family, routes, models, targets, track in (("P", ("timeout", "reserve"), p_models, list(TARGET_NAMES), m["track"]),
                                                   ("G", ("timeout",), g_models, list(GEO_TARGETS), mg["track"])):
        for route in routes:
            for x in models:
                seeds = (0, 1, 2) if AV.stochastic(x) else (0,)
                for s in seeds:
                    units.append({"family": family, "route": route, "model": x, "seed": s, "targets": targets,
                                  "track": track, "params": {"descriptors": False} if route == "reserve" else {}})
    return units


def designs(track_p: str, track_g: str):
    from sentinel.models.microbe import archv2 as AV
    from sentinel.models.microbe.design import load_design

    dp = load_design(with_release_v1=(track_p == "lodo_x001"))
    dg = AV.attach_master(load_design(with_release_v1=(track_g == "lodo_x001")))
    return {"P": dp, "G": dg}


def train_ids(design, domain: str, track: str, route: str = "timeout") -> np.ndarray:
    """The training ids of a unit: ``prefit_look.train_ids`` (route-aware, review F5: the reserve route never adds
    .001 rows). On the ruled track ``lodo`` both routes give the same ids as before."""
    from sentinel.models.microbe.prefit_look import train_ids as _train_ids

    return _train_ids(design, domain, route, track)


FREEZE = REPO / "docs" / "preregistration" / "FREEZE_microbe.json"


def refuse_if_closed(part: str) -> None:
    """Review R6: no pre-fit call once the FREEZE exists, once the pre-fit is closed, or on a read-only manifest."""
    from sentinel.models.microbe.prefit_look import CLOSED_NAME

    if FREEZE.exists():
        raise SystemExit(f"{FREEZE} exists: the pre-fit is closed (review R6)")
    if (OUT / CLOSED_NAME).exists():
        raise SystemExit(f"{OUT / CLOSED_NAME} exists: the pre-fit is closed (review R6)")
    mp = manifest_path(part)
    if mp.exists() and not os.access(mp, os.W_OK):
        raise SystemExit(f"{mp} is read-only: the pre-fit is closed (review R6)")


def part_lock(part: str):
    """One process per part (review R6). An flock, released by the kernel when the process ends, so a job stopped by
    the outer ``timeout`` leaves no stale lock."""
    import fcntl

    OUT.mkdir(parents=True, exist_ok=True)
    fam, route = part.split(":")
    fh = open(OUT / f".lock_{fam}_{route}", "a")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        raise SystemExit(f"another pre-fit process holds the {part} lock") from None
    return fh


def load_manifest(part: str) -> dict:
    mp = manifest_path(part)
    return json.loads(mp.read_text()) if mp.is_file() else {"created": None, "part": part, "units": {}}


def write_manifest(part: str, man: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    mp = manifest_path(part)
    tmp = mp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(man, indent=1, sort_keys=True))
    tmp.replace(mp)


def fixed_plan() -> dict:
    """The unit plan, written once from the freeze candidate and re-used by every later call, so that a regenerated
    candidate can never change the units of a running pre-fit."""
    import hashlib

    if PLAN.is_file():
        return json.loads(PLAN.read_text())
    cand = json.loads(CANDIDATE.read_text())
    rec = {"candidate_sha256": hashlib.sha256(CANDIDATE.read_bytes()).hexdigest(),
           "track_p": cand["model"]["track"], "track_g": cand["model_geo"]["track"], "units": plan(cand)}
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = PLAN.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(PLAN)
    return rec


def main(argv=None) -> int:
    import microbe_code_pin as CP

    from sentinel.models.microbe import prefit as PF

    ap = argparse.ArgumentParser()
    ap.add_argument("--max-hours", type=float, default=1.75)
    ap.add_argument("--dry-run", action="store_true", help="print the plan only (writes nothing)")
    ap.add_argument("--part", required=True, choices=PARTS, help="one family:route part per process")
    ap.add_argument("--skip-models", nargs="*", default=[],
                    help="models left for a later call (their units stay planned and pending; e.g. forests that wait "
                         "for a disk-cap ruling)")
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.dry_run:
        cand = json.loads(CANDIDATE.read_text())
        units = [u for u in plan(cand) if f"{u['family']}:{u['route']}" == a.part]
        print(f"{a.part}: {len(units)} model-seed units x 19 domains")
        for u in units:
            print(u["family"], u["route"], u["model"], u["seed"])
        return 0
    refuse_if_closed(a.part)
    lock = part_lock(a.part)  # noqa: F841 — held until the process ends
    fp = fixed_plan()
    units = [u for u in fp["units"] if f"{u['family']}:{u['route']}" == a.part]
    D = designs(fp["track_p"], fp["track_g"])
    doms = sorted(D["P"].samples["domain_id"].astype(str).unique())
    todo = [(u, g) for g in doms for u in units]
    pending_skip = [(u, g) for u, g in todo if u["model"] in a.skip_models]
    todo = [(u, g) for u, g in todo if u["model"] not in a.skip_models]
    print(f"{a.part}: {len(units)} model-seed units x {len(doms)} domains = {len(todo)} states")
    pin = CP.latest_row()
    if pin is None or not CP.current_matches(pin):
        raise SystemExit("no microbe_round3/code_pin row matches the current files: register one first (P3-1)")
    man = load_manifest(a.part)
    man["created"] = man["created"] or dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    man["code_pin_row"] = pin["id"]
    man["plan_sha256"] = PF.hashlib.sha256(PLAN.read_bytes()).hexdigest()
    man["candidate_sha256"] = fp["candidate_sha256"]
    done0 = len(man["units"])
    from sentinel.models.microbe.prefit_look import library_versions

    libs = library_versions()
    longest: dict = {}
    for e in man["units"].values():
        if e.get("fit_seconds") is not None:
            longest[e["model"]] = max(longest.get(e["model"], 0.0), float(e["fit_seconds"]))
    cfg = {"part": a.part, "n_states": len(todo), "max_hours": a.max_hours, "code_pin_row": pin["id"],
           "pre_review": True}
    with TrainingRun("M3-microbe", f"microbe_round3:prefit:{a.part}", config=cfg, data=["microbe_wq", "microbe_wq_geo"],
                     plan_ref="microbe_round3_deviations_01.md; lead ruling 2026-12-07 option 2", iteration="round3",
                     artifacts_dir=str(OUT)) as run:
        n_new = 0
        for u, g in todo:
            key = unit_key(u["family"], u["route"], g, u["model"], u["seed"])
            if key in man["units"]:
                continue
            est = longest.get(u["model"], 0.0)            # review F13: never start a unit that cannot finish
            if (time.time() - t0 + est) / 3600 > a.max_hours:
                run.note(f"stopped at the {a.max_hours} h budget; {len(todo) - len(man['units'])} states remain")
                break
            d = D[u["family"]]
            tr = train_ids(d, g, u["track"], u["route"])
            t1 = time.time()
            st = PF.fit_state(u["model"], d, tr, targets=u["targets"], seed=u["seed"], n_jobs=N_JOBS, params=u["params"])
            rel = Path(u["family"]) / u["route"] / f"domain={g}" / f"{u['model']}__seed{u['seed']}.pkl"
            path = OUT / rel
            if path.exists():                       # a state file without a manifest entry: never overwritten
                raise SystemExit(f"{path} exists without a manifest entry; inspect before resuming")
            sha = PF.save_state(st, path)
            man["units"][key] = {"path": str(rel), "sha256": sha, "family": u["family"], "route": u["route"],
                                 "domain": g, "model": u["model"], "seed": u["seed"], "targets": u["targets"],
                                 "params": u["params"], "n_train": st.meta["n_train"],
                                 "train_ids_sha256": st.meta["train_ids_sha256"], "code_pin_row": pin["id"],
                                 "pre_review": True,
                                 "fit_seconds": round(time.time() - t1, 1), "libraries": libs,
                                 "written": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
            longest[u["model"]] = max(longest.get(u["model"], 0.0), time.time() - t1)
            write_manifest(a.part, man)
            n_new += 1
        run.metric("states_written", n_new)
        run.metric("states_total", len(man["units"]))
        run.metric("states_planned", len(todo) + len(pending_skip))
        run.metric("states_skipped_this_call", len(pending_skip))
    n_this = len([1 for u, g in todo if unit_key(u["family"], u["route"], g, u["model"], u["seed"]) in man["units"]])
    print(f"{a.part} states: {done0} before, {n_this} now, {len(todo)} planned; {len(pending_skip)} skipped for later; "
          f"{manifest_path(a.part)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
