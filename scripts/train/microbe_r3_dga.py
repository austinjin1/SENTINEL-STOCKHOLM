#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""DG-A, R3-A's NEON-only development gate (round-3 amendment §3.4; deviations 03 and 04; R3-A review F2–F4, F9,
F11, F16). **DG-A is a kill gate. It runs only after a PASS review that names the current R3-A code pin, and only
once deviations 03 and 04 both carry the lead's stamp.**

**Units.**
- Part `a`: (outer domain g, draw d) for the 19 `lodo` domains and draws 0–2.
- Part `b`: (g, no removal). The outer anchors are the NEON pre-fit's pinned M\\* states of domain g (`timeout`
  route, track `lodo`). Each state's recorded training rows must equal DG-A's outer training rows, by hash and count
  (F9). A domain whose states the pre-fit has not written yet is skipped until they exist.

**Resumable inside a unit (F2).**
- A unit is a preparation step followed by three seed steps.
- The preparation (the nested out-of-fold targets, the inner training sets and, in part a, the outer anchor) is
  pickled once with its sha256. The reduced design, the bags and the reassigned design are rebuilt from it
  deterministically.
- Each seed step is written once.
- A job never starts a step that the slowest step so far could not finish before `--max-hours`. The cap is at most
  1.9 (F11).

**Ties (F9).**
- The manifest and every unit record the tie: the code-pin row, the prep record's sha256, the review's sha256 and
  the stamp rows of deviations 03 and 04. Part b also records the pre-fit state hashes.
- A resume or a score refuses on any mismatch, and a second score row is refused.

**Review gate (F3).** `--review` must name a file in `docs/preregistration/reviews/` that:
- has the exact heading `## Verdict: **PASS**`;
- names the current `microbe_round3/code_pin_r3a` row id.

**Charging (F4).** Every job runs inside `budget.Charge`: a start row, SIGTERM → SystemExit, and the end row in
`finally`. The score row carries the budget-ledger lines of the DG-A jobs (F16).

    PYTHONPATH=. nice -n 10 timeout --signal=TERM 6900 python -B scripts/train/microbe_r3_dga.py --part a \\
        --review docs/preregistration/reviews/<review>.md --max-hours 1.75
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"          # host CPU rule of 2026-12-08

import argparse
import datetime as dt
import gzip
import hashlib
import json
import pickle
import re
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "train"))

from sentinel.core import paths  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402

OUT = paths.RUNS_ROOT / "microbe" / "r3a" / "dga"
PREFIT = paths.RUNS_ROOT / "microbe" / "prefit"
STAMPED = ("docs/preregistration/microbe_round3_deviations_03.md",
           "docs/preregistration/microbe_round3_deviations_04.md")
REVIEWS = REPO / "docs" / "preregistration" / "reviews"
N_JOBS = 4
MAX_HOURS_CAP = 1.9
PASS_HEADING = "## Verdict: **PASS**"
SCORE_EXPERIMENT = "microbe_round3/r3a_dga"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ refusals
def require_review(path: str, pin_row: str, reviews: Path = REVIEWS) -> str:
    """F3: an exact PASS heading, in a review that names the current code-pin row."""
    p = Path(path)
    if not p.is_file() or p.parent.resolve() != Path(reviews).resolve() or not re.fullmatch(
            r"microbe_r3a_[A-Za-z0-9_]*review[A-Za-z0-9_]*\.md", p.name):
        raise SystemExit("DG-A runs only after the R3-A code review: --review must name it")
    text = p.read_text()
    if PASS_HEADING not in [ln.rstrip() for ln in text.splitlines()]:
        raise SystemExit(f"{p.name} has no exact '{PASS_HEADING}' heading")
    if pin_row not in text:
        raise SystemExit(f"{p.name} does not name the current R3-A code-pin row {pin_row}")
    return sha(p)


def require_stamps(registry_path: Path | None = None) -> dict:
    """Deviations 03 and 04 must each carry a lead stamp at their current sha256 (04 is stamped before DG-A runs)."""
    from sentinel.models.microbe_r3.guard import stamped_shas

    rows = stamped_shas(registry_path)
    out = {}
    for rel in STAMPED:
        cur = sha(REPO / rel)
        got = rows.get(rel, {})
        if cur not in got:
            raise SystemExit(f"{rel} has no lead stamp at its current sha256")
        out[rel] = got[cur][0]
    return out


def check_tie(man: dict, tie: dict) -> None:
    """F9: a manifest is resumed or scored only under the tie it was written with."""
    old = man.get("tie") or {}
    if old != tie:
        diff = sorted(k for k in set(tie) | set(old) if old.get(k) != tie.get(k))
        raise SystemExit(f"the DG-A manifest was written under another tie ({diff}): no resume, no score (F9)")


def prior_score(part: str, registry_path: Path | None = None) -> list:
    reg = Path(registry_path) if registry_path else paths.REGISTRY_PATH
    rows = []
    if reg.is_file():
        with reg.open() as fh:
            rows = [json.loads(x) for x in fh if SCORE_EXPERIMENT in x]
    return [r for r in rows if r.get("experiment") == SCORE_EXPERIMENT and r.get("metric") == f"dga_{part}_mean_diff"]


def collect(man: dict, todo: list, tie: dict, seeds, out_dir: Path) -> dict:
    """F9: every unit complete, tied to the current code and prep, and every file equal to its manifest hash."""
    res = {}
    for g, dd in todo:
        e = man["units"].get(f"{g}|{dd}")
        if not e or sorted(e["seeds"]) != sorted(map(str, seeds)) or e.get("tie") != tie:
            raise SystemExit(f"unit {g}|{dd} is incomplete or tied to other code or prep: no score (F9)")
        u = {"r3a": {}, "anchor": {}, "xgb_nn": {}, "s": {}}
        for s in seeds:
            es = e["seeds"][str(s)]
            for kind, f in es["files"].items():
                p = Path(out_dir) / f["path"]
                if not p.is_file() or sha(p) != f["sha256"]:
                    raise SystemExit(f"{p} is missing or differs from its manifest (F9)")
                u[kind][s] = pd.read_parquet(p)
            u["s"][s] = es["s"]
        res[(g, dd)] = u
    return res


def ledger_lines(ledger_file: Path) -> list:
    """F16: the budget-ledger lines of every DG-A job."""
    if not Path(ledger_file).is_file():
        return []
    return [json.loads(x) for x in Path(ledger_file).read_text().splitlines()
            if "microbe_round3:r3a_dga" in x]


def score_extra(gate: dict, tie: dict, manifest_sha: str, ledger_file: Path) -> dict:
    return {**gate, **tie, "manifest_sha256": manifest_sha, "rule": "deviations 03 §3; deviations 04",
            "ledger": ledger_lines(ledger_file)}


# ------------------------------------------------------------------------------------------------ inputs
def manifest_path(part: str) -> Path:
    return OUT / f"dga_manifest_{part}.json"


def units(part: str, doms: list) -> list:
    from sentinel.models.microbe_r3 import dga as DG

    return [(g, d) for g in doms for d in DG.DRAWS] if part == "a" else [(g, None) for g in doms]


def outer_from_prefit(g: str, train_ids, base: Path | None = None) -> tuple[dict, dict] | None:
    """The NEON pre-fit's pinned M\\* member states of domain g (`timeout`) and their hashes. Each state's training
    rows must equal ``train_ids`` by order hash and count (F9). Returns None while the pre-fit lacks them."""
    from sentinel.models.microbe import prefit as PF
    from sentinel.models.microbe_r3 import dga as DG

    base = Path(base) if base else PREFIT
    man = json.loads((base / "prefit_manifest_P_timeout.json").read_text())["units"]
    want = DG.ids_order_hash(train_ids)
    out, hashes = {"ridge": None, "xgb": {}}, {}
    for key, e in man.items():
        if e["domain"] != g or e["model"] not in DG.ANCHOR or e.get("route") != "timeout":
            continue
        if e["train_ids_sha256"] != want or int(e["n_train"]) != len(train_ids):
            raise SystemExit(f"pre-fit state {key}: its training rows differ from DG-A's outer training rows (F9)")
        st = PF.load_state(base / e["path"], e["sha256"], name=e["model"], seed=int(e["seed"]))
        hashes[key] = e["sha256"]
        if e["model"] == DG.ANCHOR[0]:
            if int(e["seed"]) == 0:
                out["ridge"] = st
        else:
            out["xgb"][int(e["seed"])] = st
    if out["ridge"] is None or sorted(out["xgb"]) != sorted(DG.SEEDS):
        return None
    return out, hashes


def write_once(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    os.chmod(path, 0o444)
    return sha(path)


def _save(mp: Path, man: dict) -> None:
    tmp = mp.with_suffix(".tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(man, indent=1, default=str))
    tmp.replace(mp)


# ------------------------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("a", "b"))
    ap.add_argument("--review", required=True, help="the PASS review naming the current R3-A code pin")
    ap.add_argument("--max-hours", type=float, default=1.75)
    ap.add_argument("--score", action="store_true", help="compute and log the gate once every unit exists")
    a = ap.parse_args(argv)
    if not 0 < a.max_hours <= MAX_HOURS_CAP:
        raise SystemExit(f"--max-hours must be in (0, {MAX_HOURS_CAP}] (2-h job rule; F11)")
    t_start = time.time()

    import microbe_r3_code_pin as CP
    import microbe_r3_prep as PR

    from sentinel.models.microbe.design import TARGET_NAMES, load_design
    from sentinel.models.microbe_r3 import budget as BU
    from sentinel.models.microbe_r3 import dga as DG
    from sentinel.models.microbe_r3 import gates as GT
    from sentinel.models.microbe_r3.guard import require_round3_stamp

    require_round3_stamp("R3-A DG-A")
    stamps = require_stamps()
    pin = CP.latest_row()
    if pin is None or not CP.current_matches(pin):
        raise SystemExit("no microbe_round3/code_pin_r3a row matches the current files (P3-1)")
    review_sha = require_review(a.review, pin["id"])
    BU.require_headroom()
    tie = {"code_pin_row": pin["id"], "prep_record_sha256": sha(PR.record_path()), "review_sha256": review_sha,
           "stamps": stamps}
    if a.score and prior_score(a.part):
        raise SystemExit("a DG-A score row for this part exists: scored once (F9)")
    todo = units(a.part, DG.lodo_domains())
    mp = manifest_path(a.part)
    man = json.loads(mp.read_text()) if mp.is_file() else {"part": a.part, "tie": tie, "units": {}}
    check_tie(man, tie)
    cfg = {"part": a.part, **tie, "score": a.score, "max_hours": a.max_hours}
    exp = f"microbe_round3:r3a_dga:{a.part}"
    with TrainingRun("M3-microbe", exp, config=cfg, data=["microbe_wq"], iteration="round3", artifacts_dir=str(OUT),
                     plan_ref="amendment §3.4; deviations 03/04") as run, \
            BU.Charge(exp, threads=N_JOBS, timeout_s=6900, run=run):
        d = load_design()
        dev = PR.dev_ids(d)
        S = d.samples
        targets = list(TARGET_NAMES)
        if a.score:
            from sentinel.core.registry import log_result

            res = collect(man, todo, tie, DG.SEEDS, OUT)
            y = S.loc[dev, targets].astype(float)
            gate = DG.gate_a(y, res, targets) if a.part == "a" else DG.gate_b(y, res, targets)
            row = log_result(workstream="M3-microbe", experiment=SCORE_EXPERIMENT, model="r3a_seqshare_x",
                             metric=f"dga_{a.part}_mean_diff", value=gate["mean_diff"], split="neon_dev/lodo",
                             data_manifests=["microbe_wq"], extra=score_extra(gate, tie, sha(mp), BU.ledger_path()),
                             notes=f"DG-A ({a.part}) {'pass' if gate['pass'] else 'fail'}")
            run.note(f"row {row['id']}")
            print(json.dumps(gate, indent=1, default=str), "row", row["id"])
            return 0
        prep = PR.load_prep()
        w = prep["windows"]
        cluster_of = dict(zip(w["w150"], w["cluster"].astype(int)))
        phi_of = dict(zip(w["w150"], prep["phi"]))
        t150 = GT.view150(d)
        t150 = t150[t150["sample_id"].isin(set(map(str, dev)))]
        seq_cluster = t150.drop_duplicates("seq_id").set_index("seq_id")["w150"].map(cluster_of)
        dom = S.loc[dev, "domain_id"].astype(str).to_numpy()
        slowest, n_steps, stop = 0.0, 0, False
        for g, dd in todo:
            key = f"{g}|{dd}"
            if len(man["units"].get(key, {}).get("seeds", {})) == len(DG.SEEDS):
                continue
            tr, te = dev[dom != g], dev[dom == g]
            outer, outer_h = None, {}
            if dd is None:
                got = outer_from_prefit(g, tr)
                if got is None:
                    run.note(f"{key}: the pre-fit has not written the M* states yet; skipped")
                    continue
                outer, outer_h = got
            if (time.time() - t_start + slowest) / 3600 > a.max_hours:          # F2: never overrun a job
                run.note("stopped before a step the slowest step so far could not finish")
                break
            BU.require_headroom()
            ent = man["units"].setdefault(key, {"seeds": {}, "tie": tie})
            udir = OUT / a.part / f"{g}_{dd}"
            pk = udir / "prep.pkl.gz"
            kw = dict(tokens150=t150, seq_cluster=seq_cluster, cluster_of=cluster_of, phi_of=phi_of, targets=targets,
                      train_ids=tr, test_ids=te, n_jobs=N_JOBS)
            t1 = time.time()
            if "prep" in ent:                                       # resume inside the unit (F2)
                if not pk.is_file() or sha(pk) != ent["prep"]["sha256"]:
                    raise SystemExit(f"{pk} is missing or differs from its manifest")
                if ent["prep"].get("outer_prefit_sha256", {}) != outer_h:
                    raise SystemExit(f"{key}: the pre-fit states changed since the unit started (F9)")
                saved = pickle.loads(gzip.decompress(pk.read_bytes()))
                unit = DG.prepare_unit(d, g, dd, outer_anchor=outer if dd is None else saved["outer"],
                                       oof=saved["oof"], inner_sets=saved["inner_sets"], **kw)
            else:
                unit = DG.prepare_unit(d, g, dd, outer_anchor=outer, **kw)
                blob = gzip.compress(pickle.dumps({"outer": unit["outer"] if dd is not None else None,
                                                   "oof": unit["oof"], "inner_sets": unit["inner_sets"]}), mtime=0)
                ent["prep"] = {"path": str(pk.relative_to(OUT)), "sha256": write_once(pk, blob),
                               "removed": unit["removed"], "nn": unit["nn"], "outer_prefit_sha256": outer_h,
                               "inner_sets_sha256": [hashlib.sha256("|".join(sorted(map(str, x))).encode())
                                                     .hexdigest() for x in unit["inner_sets"]]}
                _save(mp, man)
            slowest = max(slowest, time.time() - t1)
            for s in DG.SEEDS:
                if str(s) in ent["seeds"]:
                    continue
                if (time.time() - t_start + slowest) / 3600 > a.max_hours:
                    run.note("stopped inside a unit; the next job resumes its remaining seeds")
                    stop = True
                    break
                t2 = time.time()
                o = DG.run_seed(unit, S, tr, te, targets, s)
                files = {}
                for kind in ("r3a", "anchor", "xgb_nn"):
                    if kind in o:
                        p = udir / f"{kind}_s{s}.parquet"
                        files[kind] = {"path": str(p.relative_to(OUT)), "sha256": write_once(p, o[kind].to_parquet())}
                ent["seeds"][str(s)] = {"files": files, "s": o["s"], "criterion": o["criterion"],
                                        "written": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
                _save(mp, man)
                slowest = max(slowest, time.time() - t2)
                n_steps += 1
            if stop:
                break
        run.metric("seed_steps_written", n_steps)
    done = sum(len(e["seeds"]) == len(DG.SEEDS) for e in man["units"].values())
    print(f"DG-A {a.part}: {done}/{len(todo)} units complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
