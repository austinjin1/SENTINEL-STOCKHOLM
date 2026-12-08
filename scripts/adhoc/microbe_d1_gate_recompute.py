#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Provenance for the M3 D1 gate rows ``0dd1bce4203f`` / ``f24d408cb4fe`` (review 2026-11-24 W2: they were written
from stdin, so their code is not preserved). This script recomputes both gate conditions from the registry rows that
existed when the gate was evaluated, and compares them with the values recorded in the gate row.

The gate (amendment ``microbe_arch_v2_amendment.md`` §2.6, rulings B6 and "gate condition 2"):

* condition 1: mean development-LODO R² of NicheInvert-S (``niche_s``) over the 8 primary targets ≥ V4-XGB − 0.02;
* condition 2: on ≥ 2 primary targets, ``niche_s`` beats the strongest simple baseline by ≥ +0.03.

The pool is every model with a full 8-target ``neon_dev/lodo_cv`` table on family P at the gate time, other than
the candidate. Following the gate row, A0 and ``xgb_nichez_context`` are excluded as NicheInvert-derived. The pool
is also computed with ``xgb_nichez_context`` included, as the rulings text reads, and with and without
``xgb_clr_stack``. All variants are printed.

Read-only by default. With ``--register`` it appends ONE provenance row. That is the lead's action, and the row
carries ``extra.written_by`` as passed. The row goes to experiment ``microbe/d1_gate_provenance``, never to
``microbe/d1_gate_evaluation``, so ``archv2.require_d1_gate_row`` is unaffected.

    PYTHONPATH=. python -B scripts/adhoc/microbe_d1_gate_recompute.py                 # print only
    PYTHONPATH=. python -B scripts/adhoc/microbe_d1_gate_recompute.py --register --written-by lead
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sentinel.core import paths  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402

GATE_ROWS = ("0dd1bce4203f", "f24d408cb4fe")
GATE_TIME = "2026-11-13T19:13:29"
TARGETS = ("log_tn", "log_tp", "log_doc", "log_no3", "log_sc", "log_turb", "do", "log_chla")
CANDIDATE = "niche_s"
REFERENCE = "xgb_v4clr"          # V4-XGB; threshold = its mean - 0.02
EXCLUDED = ("niche_s_a0", "xgb_nichez_context")


def load():
    rows, sup, gate = [], set(), None
    with open(paths.REGISTRY_PATH) as fh:
        for line in fh:
            if "microbe" not in line:
                continue
            r = json.loads(line)
            if r.get("workstream") not in ("M3-microbe", "microbe"):
                continue
            if r.get("id") == GATE_ROWS[1]:
                gate = r
            if str(r.get("timestamp", "")) > GATE_TIME + "+00:00":
                continue
            s = r.get("supersedes")
            if s:
                sup.update(s if isinstance(s, list) else [s])
            rows.append(r)
    tab = defaultdict(dict)
    for r in rows:
        if r["id"] in sup or r.get("metric") != "r2" or r.get("split") != "neon_dev/lodo_cv":
            continue
        if r.get("experiment") not in ("microbe_phase1_cv", "microbe_arch_v2_cv"):
            continue
        cfg = r.get("config") if isinstance(r.get("config"), dict) else {}
        if cfg.get("family", "P") != "P" or not cfg.get("model"):
            continue
        tab[cfg["model"]][r["target"]] = (float(r["value"]), r.get("model"), r["id"])
    return {m: v for m, v in tab.items() if all(t in v for t in TARGETS)}, gate


def evaluate(tab, excluded) -> dict:
    cand = {t: tab[CANDIDATE][t][0] for t in TARGETS}
    mean = sum(cand.values()) / len(TARGETS)
    ref = sum(tab[REFERENCE][t][0] for t in TARGETS) / len(TARGETS)
    pool = [m for m in tab if m != CANDIDATE and m not in excluded]
    best, delta = {}, {}
    for t in TARGETS:
        v, m = max((tab[m][t][0], m) for m in pool)
        best[t] = {"model": tab[m][t][1], "r2": round(v, 4), "row": tab[m][t][2]}
        delta[t] = round(cand[t] - v, 4)
    return {"mean_r2": round(mean, 4), "threshold": round(ref - 0.02, 4), "pass_1": mean >= ref - 0.02,
            "n_plus_0.03": sum(d >= 0.03 for d in delta.values()), "pass_2": sum(d >= 0.03 for d in delta.values()) >= 2,
            "candidate_r2": {t: round(v, 4) for t, v in cand.items()}, "best": best, "delta": delta,
            "pool_size": len(pool)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--written-by", default="")
    a = ap.parse_args(argv)
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with TrainingRun("M3-microbe", "microbe/d1_gate_provenance", config={"gate_rows": GATE_ROWS,
                     "gate_time": GATE_TIME, "script_sha256": script_sha}, data=["registry"],
                     plan_ref="review 2026-11-24 W2; LEAD_RULINGS_ROUND3_20261207 §B M3", iteration="round3") as run:
        tab, gate = load()
        variants = {
            "as_gate_row (exclude A0, xgb_nichez_context; incl. xgb_clr_stack)": EXCLUDED,
            "without xgb_clr_stack": EXCLUDED + ("xgb_clr_stack",),
            "rulings text (xgb_nichez_context in the pool)": ("niche_s_a0",),
        }
        res = {k: evaluate(tab, ex) for k, ex in variants.items()}
        rec = gate["extra"]
        main_v = res["as_gate_row (exclude A0, xgb_nichez_context; incl. xgb_clr_stack)"]
        match = (abs(main_v["mean_r2"] - rec["condition_1"]["mean_r2"]) < 5e-4      # the row rounds to 4 dp
                 and abs(main_v["threshold"] - rec["condition_1"]["threshold"]) < 5e-4  # the row rounds to 3 dp
                 and all(abs(main_v["delta"][t] - rec["delta_by_target"][t]) < 5e-4 for t in TARGETS)
                 and main_v["n_plus_0.03"] == rec["condition_2"]["targets_meeting_plus_0.03"]
                 and main_v["pass_1"] == rec["condition_1"]["pass"])
        same = all(v["n_plus_0.03"] == main_v["n_plus_0.03"] and v["pass_1"] == main_v["pass_1"]
                   and v["delta"] == main_v["delta"] for v in res.values())
        out = {"reproduces_gate_row": bool(match), "all_variants_identical": bool(same), "variants": res,
               "script_sha256": script_sha}
        print(json.dumps(out, indent=1))
        run.metric("reproduces", float(match))
        if a.register:
            from sentinel.core.registry import log_result
            log_result(workstream="M3-microbe", experiment="microbe/d1_gate_provenance", model=a.written_by or "unset",
                       metric="d1_gate_recomputed", value=float(main_v["n_plus_0.03"]), split="neon_dev/lodo_cv",
                       extra={"written_by": a.written_by, "recomputes": list(GATE_ROWS), "script_sha256": script_sha,
                              "reproduces_gate_row": bool(match), "all_variants_identical": bool(same),
                              "mean_r2": main_v["mean_r2"], "threshold": main_v["threshold"],
                              "delta_by_target": main_v["delta"]},
                       notes="Provenance of the D1 gate rows (written from stdin): recomputed from the registry rows "
                             "that existed at the gate time by this saved script. Not a re-evaluation of the gate.")
    return 0 if match else 1


if __name__ == "__main__":
    sys.exit(main())
