# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""WaterMAE gate 2 (entry 23 §23.5): the decision, computed from registered rows only.

    nice -n 10 python -B scripts/train/lite_r3dec_wmae_gate2.py      # CPU only; reads the registry; seconds

**Rule (§23.5).** After fine-tuning, the per-seed mean of the WaterMAE arm (`r3dec_wmae_cf`) must be lower than
`r3dec_cf`'s on at least 2 of 3 targets on national validation. Otherwise the arm is reported and not carried to the
look.

- The targets are Secchi, turbidity and TSS. The metric is the primary metric, MdSA (lower is better).
- `r3dec_cf` is the `context_free` arm, scored per seed under code pin 01: experiment
  `lite_r3dec/val_national_per_seed`, models `litev2_context_free_seed{0,1,2}`.
- WaterMAE uses the same experiment, models `r3dec_wmae_cf_seed{0,1,2}`.
- A per-seed mean is the arithmetic mean of three registered rows, one per seed (the newest row for each seed).
- Checks:
  - both arms were scored on the same number of rows for each target;
  - the WaterMAE mean equals `extra.per_seed_mean` of its ensemble row.
- Nothing is refitted or rescored. The rows carry `extra.pre_review = true` and the code-pin sha256 (P3-1).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"                         # lead CPU rule of 2026-12-07

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sentinel.models.lite import runner as R  # noqa: E402

R.cpu_threads(4)

from sentinel.core import paths  # noqa: E402
from sentinel.core.registry import log_result, read_registry  # noqa: E402
from sentinel.models.litev2 import r3dec as X  # noqa: E402
from sentinel.models.litev2 import stamp  # noqa: E402

TARGETS = ("secchi", "turbidity", "tss")
BLOCK = "national_val"
ARMS = {"r3dec_cf": "litev2_context_free_seed{s}", "r3dec_wmae_cf": "r3dec_wmae_cf_seed{s}"}
SEEDS = (0, 1, 2)
NEED = 2
CROSSCHECK_TOL = 1e-9
NOTES = ("WaterMAE gate 2 (entry 23 §23.5): per-seed mean MdSA of r3dec_wmae_cf minus r3dec_cf on national "
         "validation, from registered per-seed rows only; nothing refitted. Descriptive arm (L1).")


def newest(rows: list, experiment: str, model: str, target: str) -> tuple[dict, int]:
    hits = sorted((r for r in rows if r.get("experiment") == experiment and r.get("model") == model
                   and r.get("target") == target), key=lambda r: r["timestamp"])
    if not hits:
        raise SystemExit(f"no registered row for {experiment} / {model} / {target}")
    return hits[-1], len(hits)


def arm_record(rows: list, experiment: str, pattern: str, target: str) -> dict:
    vals, ids, ns, counts = [], [], set(), {}
    for s in SEEDS:
        r, k = newest(rows, experiment, pattern.format(s=s), target)
        if r.get("metric") != "mdsa":
            raise SystemExit(f"row {r['id']}: metric {r.get('metric')!r}, expected 'mdsa'")
        vals.append(float(r["value"]))
        ids.append(r["id"])
        ns.add(r.get("n"))
        counts[str(s)] = k
    if len(ns) != 1:
        raise SystemExit(f"{pattern} / {target}: seeds scored on different row counts {sorted(ns)}")
    return {"per_seed": vals, "rows": ids, "n": ns.pop(), "per_seed_mean": sum(vals) / len(vals),
            "n_registered_rows_per_seed": counts}


def main() -> int:
    stamp.require_stamp("lite_r3dec wmae gate 2 (registered validation rows only)")
    pin, pin_sha = X.current_codepin()
    X.verify_codepin(pin)
    rows = read_registry()
    exp = X.PER_SEED_EXPERIMENT[BLOCK]
    run_dir = paths.run_dir("lite", "r3dec_wmae_gate2")
    cfg = {"rule": "entry 23 §23.5 gate 2", "targets": list(TARGETS), "block": BLOCK, "need": NEED,
           "arms": ARMS, "seeds": list(SEEDS), "code_pin_sha256": pin_sha}
    with R.training_run("lite_r3dec/wmae_gate2", cfg, run_dir) as run:
        table = {}
        for t in TARGETS:
            rec = {arm: arm_record(rows, exp, pat, t) for arm, pat in ARMS.items()}
            if rec["r3dec_cf"]["n"] != rec["r3dec_wmae_cf"]["n"]:
                raise SystemExit(f"{t}: arms scored on different row counts "
                                 f"{rec['r3dec_cf']['n']} vs {rec['r3dec_wmae_cf']['n']}")
            ens, _ = newest(rows, X.EXPERIMENT[BLOCK], "r3dec_wmae_cf", t)
            psm = (ens.get("extra") or {}).get("per_seed_mean", {}).get(t)
            if psm is None or abs(float(psm) - rec["r3dec_wmae_cf"]["per_seed_mean"]) > CROSSCHECK_TOL:
                raise SystemExit(f"{t}: per-seed mean {rec['r3dec_wmae_cf']['per_seed_mean']} differs from "
                                 f"extra.per_seed_mean {psm} of row {ens['id']}")
            d = rec["r3dec_wmae_cf"]["per_seed_mean"] - rec["r3dec_cf"]["per_seed_mean"]
            rec.update({"diff_wmae_minus_cf": d, "wmae_lower": bool(d < 0), "wmae_ensemble_row": ens["id"]})
            table[t] = rec
        k = sum(v["wmae_lower"] for v in table.values())
        passed = k >= NEED
        out = {"gate": "entry 23 §23.5 gate 2", "pass": passed, "targets_lower": k, "need": NEED,
               "block": BLOCK, "table": table, "code_pin": Path(pin).name, "code_pin_sha256": pin_sha,
               "consequence": ("carried forward under §23.5" if passed else
                               "reported and not carried to the look (§23.5); the no-2024-25 ablation is not "
                               "triggered")}
        f = run_dir / "gate2.json"
        f.write_text(json.dumps(out, indent=1))
        ids = []
        for t, rec in table.items():
            ids.append(log_result(
                workstream=X.WS, experiment="lite_r3dec/wmae_gate2", model="r3dec_wmae_cf_vs_r3dec_cf",
                metric="per_seed_mean_mdsa_diff", value=float(rec["diff_wmae_minus_cf"]), split="val",
                n=int(rec["r3dec_cf"]["n"]), target=t, artifacts=[str(f)], notes=NOTES,
                extra={**X.pre_review_extra(pin, pin_sha), "block": BLOCK,
                       "per_seed_mean_r3dec_wmae_cf": rec["r3dec_wmae_cf"]["per_seed_mean"],
                       "per_seed_mean_r3dec_cf": rec["r3dec_cf"]["per_seed_mean"],
                       "rows_r3dec_wmae_cf": rec["r3dec_wmae_cf"]["rows"], "rows_r3dec_cf": rec["r3dec_cf"]["rows"],
                       "wmae_ensemble_row": rec["wmae_ensemble_row"], "wmae_lower": rec["wmae_lower"],
                       "ci": "none (difference of two 3-seed means)"})["id"])
            run.metric(f"{t}/per_seed_mean_diff", rec["diff_wmae_minus_cf"])
        row = log_result(
            workstream=X.WS, experiment="lite_r3dec/wmae_gate2", model="r3dec_wmae_cf_vs_r3dec_cf",
            metric="targets_lower_of_3", value=float(k), split="val", n=len(TARGETS), artifacts=[str(f)],
            notes=NOTES, extra={**X.pre_review_extra(pin, pin_sha), "block": BLOCK, "gate_pass": passed,
                                "need": NEED, "target_rows": ids, "consequence": out["consequence"]})
        out["registry_rows"] = [*ids, row["id"]]
        f.write_text(json.dumps(out, indent=1))
        run.metric("targets_lower", k)
        for t, rec in table.items():
            print(f"{t}: r3dec_wmae_cf {rec['r3dec_wmae_cf']['per_seed_mean']:.3f} vs r3dec_cf "
                  f"{rec['r3dec_cf']['per_seed_mean']:.3f} (diff {rec['diff_wmae_minus_cf']:+.3f}, "
                  f"n {rec['r3dec_cf']['n']})", flush=True)
        print(f"gate 2: {k} of {len(TARGETS)} lower (need {NEED}) -> pass={passed}; rows {out['registry_rows']}",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
