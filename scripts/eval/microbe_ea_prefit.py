#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Fit every England model state on NEON, BEFORE the England look (deviations 02 §4.3: "fitted once on all NEON
development events of their track ... after the NEON freeze"; option 2 of 2026-12-07 applied to M3E: the claim only
loads, predicts, seals and scores).

**Stages, in this order** (one process per family for ``core``, ``search`` and ``warren``):
1. ``inputs`` (after the NEON freeze): writes the label-free NEON window taxonomy (genus, family, order per 230-bp
   window, by read-weighted majority over the development design; M3E §3). The England design maps its windows to
   it by exact match.
2. ``core`` (after the NEON freeze): every SENTINEL model and every non-Warren comparator of ``plan.lists``.
3. ``search`` (after the ids freeze, which fixes the confirmatory heads; and after
   ``scripts/eval/microbe_ea_rdp.py --dataset neon``): the authors' randomized search per (family, Warren model,
   confirmatory head), on NEON development rows. One search per job, resumable; the first one is timed (amendment
   §4.4 cost rule).
4. ``warren``: the Warren states, seeds 0–2, with published values for TON (and nitrate-N for the sensitivity), the
   search result for a confirmatory head, and the TON values ("not re-tuned") for a descriptive head.

**Rows and records.**
- Training rows: every NEON development event of the family's track (DP1.20141.002 before 2024; plus .001 2017–18 on
  ``lodo_x001``). **No England row and no NEON test row is read.**
- Each state is written once (``microbe_ea.store``), under ``sentinel_runs/microbe/ea_prefit/``. Its sha256 goes in
  the stage manifest, which is rewritten atomically after every unit; a stop resumes on the next call.
- The run refuses unless the latest ``microbe_round3/code_pin_ea`` row matches the current files (P3-1). One
  ``TrainingRun`` per call; ``--max-hours`` keeps each job under the 2-h rule.

    PYTHONPATH=. python -B scripts/eval/microbe_ea_prefit.py --stage core --family P --dry-run
    PYTHONPATH=. python -B scripts/eval/microbe_ea_prefit.py --stage core --family P --max-hours 1.75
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

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "eval"))

from sentinel.core import paths  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402

OUT = paths.RUNS_ROOT / "microbe" / "ea_prefit"
PLAN = OUT / "ea_prefit_plan.json"
PLAN_W = OUT / "ea_prefit_plan_warren.json"
INPUTS = OUT / "ea_prefit_inputs.json"
SEARCH_DIR = OUT / "search"
CANDIDATE = REPO / "docs" / "preregistration" / "FREEZE_microbe_candidate.json"
IDS = REPO / "docs" / "preregistration" / "microbe_ea_ids.json"
N_JOBS = 4                     # host CPU rule of 2026-12-08 (thread cap 4); n_jobs does not change a fitted state
STAGES = ("inputs", "core", "search", "warren", "close")
EA_FREEZE = REPO / "docs" / "preregistration" / "FREEZE_microbe_ea.json"


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def atomic_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str))
    tmp.replace(p)


def manifest_path(stage: str, fam: str) -> Path:
    return OUT / f"ea_prefit_manifest_{stage}_{fam}.json"


def neon_freeze() -> tuple[dict, str]:
    """The lead-written NEON freeze (status FROZEN). The NEON scoring-code hash is not checked here: this stage
    reads only the frozen model choice."""
    from sentinel.models.microbe import testlook as TL

    fr = TL.load_freeze(check_code=False)
    return fr, fr["_sha256"]


def fixed_plan() -> dict:
    """The England lists and core units, written once from the NEON freeze and re-used by every later call."""
    from sentinel.models.microbe_ea import plan as PL

    if PLAN.is_file():
        return json.loads(PLAN.read_text())
    fr, fsha = neon_freeze()
    lst = PL.lists(fr)
    rec = {"created": now(), "neon_freeze_sha256": fsha, "lists": lst, "core_units": PL.core_units(lst)}
    atomic_json(PLAN, rec)
    return rec


def warren_plan(fp: dict) -> dict:
    """Warren searches and units, written once from the frozen ids file (its confirmatory heads)."""
    from sentinel.models.microbe.testlook_ea import load_ids
    from sentinel.models.microbe_ea import plan as PL

    if PLAN_W.is_file():
        return json.loads(PLAN_W.read_text())
    ids = load_ids()                                  # exists, mode 0444
    conf = list(ids["confirmatory_determinands"])
    rec = {"created": now(), "ids_sha256": sha(IDS), "confirmatory": conf,
           "searches": PL.search_units(fp["lists"], conf), "units": PL.warren_units(fp["lists"], conf)}
    atomic_json(PLAN_W, rec)
    return rec


_DESIGNS: dict = {}


def design_for(track: str, rdp: bool = False):
    from sentinel.models.microbe import archv2 as AV
    from sentinel.models.microbe.design import load_design

    key = (track, rdp)
    if key not in _DESIGNS:
        d = AV.attach_master(load_design(with_release_v1=(track == "lodo_x001")))
        if rdp:
            from sentinel.models.microbe_ea import rdp as R

            g = pd.read_parquet(input_file("genus_rdp_neon"))
            d = R.with_genus_rdp(d, g.set_index("window")["genus_rdp"])
        _DESIGNS[key] = d
    return _DESIGNS[key]


def train_ids(design, track: str) -> np.ndarray:
    """All NEON development events of the track (no domain is left out: England is the test)."""
    S = design.samples
    src = S["source_product"].astype(str)
    date = pd.to_datetime(S["collect_date"])
    ok = (src == "DP1.20141.002") & (date < pd.Timestamp("2024-01-01"))
    if track == "lodo_x001":
        ok = ok | ((src == "DP1.20141.001") & (date >= pd.Timestamp("2017-01-01")))
    return S.index[ok.to_numpy()].to_numpy()


def inputs_record() -> dict:
    return json.loads(INPUTS.read_text()) if INPUTS.is_file() else {"created": None, "inputs": {}}


def input_file(name: str) -> Path:
    rec = inputs_record()["inputs"].get(name)
    if not rec:
        raise SystemExit(f"input {name} is not recorded in {INPUTS}: run its stage first")
    p = OUT / rec["path"]
    if sha(p) != rec["sha256"]:
        raise SystemExit(f"input {name} ({p}) differs from its recorded sha256")
    return p


def record_input(name: str, rel: str, extra: dict) -> None:
    rec = inputs_record()
    rec["created"] = rec["created"] or now()
    rec["inputs"][name] = {"path": rel, "sha256": sha(OUT / rel), "written": now(), **extra}
    atomic_json(INPUTS, rec)


def refuse_if_closed(stage: str, fam: str | None) -> None:
    """England review E6: no pre-fit call once the EA freeze or the closed record exists, or on a read-only manifest."""
    from sentinel.models.microbe_ea.look import CLOSED_NAME

    if EA_FREEZE.exists() or (OUT / CLOSED_NAME).exists():
        raise SystemExit("the EA freeze or the closed England pre-fit record exists: the pre-fit is closed (E6)")
    if fam and stage in ("core", "warren"):
        mp = manifest_path(stage, fam)
        if mp.exists() and not os.access(mp, os.W_OK):
            raise SystemExit(f"{mp} is read-only: the pre-fit is closed (E6)")


def stage_lock(stage: str, fam: str | None):
    """One process per (stage, family) (E6); the kernel releases the flock when the process ends."""
    import fcntl

    OUT.mkdir(parents=True, exist_ok=True)
    fh = open(OUT / f".lock_{stage}_{fam or 'all'}", "a")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        raise SystemExit(f"another England pre-fit process holds the {stage}:{fam} lock") from None
    return fh


def stage_close(a, pin) -> int:
    """Close the England pre-fit (E6): every planned core and Warren unit present; states and manifests set to 0444;
    ``EA_PREFIT_CLOSED.json`` written once (0444) with the manifest sha256s. The EA freeze pins it."""
    from sentinel.models.microbe_ea.look import CLOSED_NAME

    fp = fixed_plan()
    wp = warren_plan(fp)
    locks = [stage_lock(st, f) for st in ("core", "warren") for f in ("P", "G")]  # noqa: F841
    mans, missing = {}, []
    for stage, units in (("core", fp["core_units"]), ("warren", wp["units"])):
        for fam in ("P", "G"):
            man = load_manifest(stage, fam)
            want = {unit_key(u) for u in units if u["family"] == fam}
            missing += sorted(want - set(man["units"]))
            mans[f"{stage}:{fam}"] = man
    if missing:
        raise SystemExit(f"{len(missing)} planned England units are missing, e.g. {missing[:3]}")
    for key, man in mans.items():
        for e in man["units"].values():
            os.chmod(OUT / e["path"], 0o444)
        os.chmod(manifest_path(*key.split(":")), 0o444)
    rec = {"created": now(), "code_pin_row": pin["id"],
           "manifests": {k: sha(manifest_path(*k.split(":"))) for k in mans},
           "n_states": sum(len(m["units"]) for m in mans.values())}
    f = OUT / CLOSED_NAME
    fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps(rec, indent=1))
    os.chmod(f, 0o444)
    print("closed", f, sha(f))
    return 0


def code_pin() -> dict:
    import microbe_ea_code_pin as CP

    pin = CP.latest_row()
    if pin is None or not CP.current_matches(pin):
        raise SystemExit("no microbe_round3/code_pin_ea row matches the current files: register one first (P3-1)")
    return pin


def stage_inputs(a, pin) -> int:
    from sentinel.models.microbe.design import load_design
    from sentinel.models.microbe_ea import design as ED

    if "neon_window_taxonomy" in inputs_record()["inputs"]:
        print("neon_window_taxonomy already written")
        return 0
    fp = fixed_plan()
    tracks = sorted({fp["lists"][f]["track"] for f in ("P", "G")})
    d = load_design(with_release_v1=("lodo_x001" in tracks))
    ids = np.unique(np.concatenate([train_ids(d, t) for t in tracks]))
    tok = d.tokens[d.tokens["sample_id"].isin(set(ids))]
    with TrainingRun("M3-microbe", "microbe_round3:ea_prefit:inputs", config={"tracks": tracks, "n_events": len(ids),
                     "code_pin_row": pin["id"], "pre_review": True}, data=["microbe_wq"], iteration="round3",
                     plan_ref="microbe_ea_protocol.md §3; deviations 02 §4.3", artifacts_dir=str(OUT)) as run:
        tax = ED.neon_window_taxonomy(tok, d.sequences, d.samples.loc[ids])
        tax = tax.reset_index().rename(columns={"index": "window"})
        rel = "neon_window_taxonomy.parquet"
        OUT.mkdir(parents=True, exist_ok=True)
        if (OUT / rel).exists():
            raise SystemExit(f"{OUT / rel} exists without a record; inspect before rerunning")
        tax.to_parquet(OUT / rel, index=False)
        record_input("neon_window_taxonomy", rel, {"n_windows": int(len(tax)), "n_events": int(len(ids)),
                                                    "tracks": tracks, "code_pin_row": pin["id"]})
        run.metric("n_windows", len(tax))
        from sentinel.models.microbe_ea import rdp as R           # every NEON-dev 230-bp window with its reads
        wm = R.window_mass(d, ids)                                # (the OOV share of ruling EA-1 needs all of them)
        rel2 = "neon_windows230.parquet"
        pd.DataFrame({"window": wm.index.astype(str), "mass": wm.to_numpy()}).to_parquet(OUT / rel2, index=False)
        record_input("neon_windows230", rel2, {"n_windows": int(len(wm)), "n_events": int(len(ids)),
                                               "tracks": tracks, "code_pin_row": pin["id"]})
    print(f"neon_window_taxonomy: {len(tax)} windows; neon_windows230: {len(wm)} windows; {len(ids)} events")
    return 0


def load_manifest(stage: str, fam: str) -> dict:
    mp = manifest_path(stage, fam)
    return json.loads(mp.read_text()) if mp.is_file() else {"stage": stage, "family": fam, "created": None,
                                                             "units": {}}


def unit_key(u: dict) -> str:
    return f"{u['family']}|{u['model']}|seed{u['seed']}"


def run_units(a, pin, stage: str, units: list, fit, t0: float) -> int:
    from sentinel.models.microbe_ea import store

    man = load_manifest(stage, a.family)
    man["created"] = man["created"] or now()
    man["code_pin_row"] = pin["id"]
    todo = [u for u in units if u["family"] == a.family]
    cfg = {"stage": stage, "family": a.family, "n_units": len(todo), "max_hours": a.max_hours,
           "code_pin_row": pin["id"], "pre_review": True}
    n_new = 0
    with TrainingRun("M3-microbe", f"microbe_round3:ea_prefit:{stage}:{a.family}", config=cfg,
                     data=["microbe_wq", "microbe_wq_geo"], iteration="round3", artifacts_dir=str(OUT),
                     plan_ref="deviations 02 §4.3; round-3 amendment §4; route file §2") as run:
        for u in todo:
            key = unit_key(u)
            if key in man["units"]:
                continue
            if (time.time() - t0) / 3600 > a.max_hours:
                run.note(f"stopped at the {a.max_hours} h budget; {len(todo) - len(man['units'])} units remain")
                break
            d = design_for(u["track"], rdp=(stage == "warren"))
            tr = train_ids(d, u["track"])
            t1 = time.time()
            st = fit(u, d, tr)
            rel = f"{stage}/{u['family']}/{u['model']}__seed{u['seed']}.pkl.gz"
            if (OUT / rel).exists():
                raise SystemExit(f"{OUT / rel} exists without a manifest entry; inspect before resuming")
            h = store.save(st, OUT / rel, model=u["model"], seed=u["seed"], family=u["family"])
            man["units"][key] = {"path": rel, "sha256": h, "family": u["family"], "model": u["model"],
                                 "seed": u["seed"], "track": u["track"], "n_train": int(len(tr)),
                                 "train_ids_sha256": hashlib.sha256("\n".join(sorted(map(str, tr))).encode()).hexdigest(),
                                 "fit_seconds": round(time.time() - t1, 1), "code_pin_row": pin["id"],
                                 "pre_review": True, "written": now(), **({"heads": u["heads"]} if "heads" in u else {})}
            atomic_json(manifest_path(stage, a.family), man)
            n_new += 1
        run.metric("units_written", n_new)
        run.metric("units_total", len(man["units"]))
        run.metric("units_planned", len(todo))
    print(f"{stage}:{a.family}: {len(man['units'])}/{len(todo)} units; {n_new} new; {manifest_path(stage, a.family)}")
    return 0


def stage_core(a, pin, t0) -> int:
    from sentinel.models.microbe_ea import models as M

    fp = fixed_plan()

    def fit(u, d, tr):
        return M.fit_any(u["model"], d, tr, targets=u["targets"], seed=u["seed"], n_jobs=N_JOBS)

    return run_units(a, pin, "core", fp["core_units"], fit, t0)


def search_path(s: dict) -> Path:
    return SEARCH_DIR / f"{s['family']}__{s['model']}__{s['key'].replace(':', '_')}.json"


def stage_search(a, pin, t0) -> int:
    from sentinel.models.microbe_ea import warren as WR

    fp = fixed_plan()
    wp = warren_plan(fp)
    todo = [s for s in wp["searches"] if s["family"] == a.family and not search_path(s).is_file()]
    print(f"search:{a.family}: {len(todo)} searches to run")
    for s in todo:
        if (time.time() - t0) / 3600 > a.max_hours:
            print("stopped at the budget")
            break
        cfg = {"stage": "search", **s, "n_iter": WR.SEARCH["n_iter"], "cv": WR.SEARCH["cv"],
               "random_state": WR.SEARCH["random_state"], "code_pin_row": pin["id"], "pre_review": True}
        with TrainingRun("M3-microbe", f"microbe_round3:ea_prefit:search:{a.family}", config=cfg,
                         data=["microbe_wq", "microbe_wq_geo"], iteration="round3", artifacts_dir=str(SEARCH_DIR),
                         plan_ref="round-3 amendment §4.4 (published procedure; leaky random 10-fold CV disclosed)") as run:
            d = design_for(s["track"], rdp=True)
            tr = train_ids(d, s["track"])
            rel = WR.genus_relab(d, tr, s["genus_col"])
            genera = WR.fit_filter(rel)
            X = rel.reindex(columns=genera, fill_value=0.0).to_numpy(float)
            y = d.samples.loc[tr, s["key"].split(":")[0]].to_numpy(float)
            ok = np.isfinite(y)
            t1 = time.time()
            best = WR.search(s["learner"], X[ok], y[ok], N_JOBS)
            secs = time.time() - t1
            atomic_json(search_path(s), {**s, "best_params": best, "seconds": round(secs, 1), "n_rows": int(ok.sum()),
                                         "n_genera": len(genera), "code_pin_row": pin["id"], "pre_review": True,
                                         "written": now()})
            run.metric("search_seconds", secs)
        print(f"search {s['model']} {s['key']}: {secs / 60:.1f} min")
    return 0


def stage_warren(a, pin, t0) -> int:
    from sentinel.models.microbe_ea import models as M

    fp = fixed_plan()
    wp = warren_plan(fp)
    missing = [s for s in wp["searches"] if s["family"] == a.family and not search_path(s).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} searches of family {a.family} are not done: run --stage search first")
    tuned: dict = {}
    for s in wp["searches"]:
        if s["family"] == a.family:
            tuned.setdefault(s["model"], {})[s["key"]] = json.loads(search_path(s).read_text())["best_params"]

    def fit(u, d, tr):
        return M.fit_any(u["model"], d, tr, targets=[], seed=u["seed"], n_jobs=N_JOBS, warren_heads=u["heads"],
                         warren_tuned=tuned.get(u["model"]))

    return run_units(a, pin, "warren", wp["units"], fit, t0)


def main(argv=None) -> int:
    from sentinel.models.microbe_ea import plan as PL

    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=STAGES)
    ap.add_argument("--family", choices=("P", "G"), help="required for core, search and warren")
    ap.add_argument("--max-hours", type=float, default=1.75)
    ap.add_argument("--dry-run", action="store_true", help="print the plan from the NEON freeze candidate; write nothing")
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.dry_run:
        cand = json.loads(CANDIDATE.read_text())
        lst = PL.lists(cand)
        units = PL.core_units(lst)
        print(json.dumps({f: {k: v for k, v in lst[f].items() if k != "comparators"} for f in lst}, indent=1))
        for f in ("P", "G"):
            for h, c in lst[f]["comparators"].items():
                print(f, h, c)
        print(f"core units: P {sum(u['family'] == 'P' for u in units)}, G {sum(u['family'] == 'G' for u in units)}")
        print(f"searches if every added head is confirmatory: {len(PL.search_units(lst, PL.ADDED))}")
        return 0
    if a.stage not in ("inputs", "close") and not a.family:
        ap.error("--family is required for this stage")
    refuse_if_closed(a.stage, a.family)
    pin = code_pin()
    if a.stage == "close":
        return stage_close(a, pin)
    lock = stage_lock(a.stage, a.family)  # noqa: F841 — held until the process ends (E6)
    if a.stage == "inputs":
        return stage_inputs(a, pin)
    if a.stage == "core":
        return stage_core(a, pin, t0)
    if a.stage == "search":
        return stage_search(a, pin, t0)
    return stage_warren(a, pin, t0)


if __name__ == "__main__":
    sys.exit(main())
