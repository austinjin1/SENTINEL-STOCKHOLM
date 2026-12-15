#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""England (H3) pre-claim case: the binding MDE of the stamped design against the committed effect, label-free.

The lead holds the England look ``M3E/test`` and asked, before any England value is read, for the binding minimum
detectable effect on the stamped design, next to the committed effect, per determinand and per comparator ROLE.

INPUTS, all label-free and already on disk or in the registry:
* ``docs/preregistration/microbe_arch_v2_deviations_02.md`` §0 (stamped 2026-11-14, row 3df99e7999f8): the design
  counts (1,643 grouped runs in 22 letter groups of 14–135, size-weighted mean group 86, about 1,620 linked by id),
  the estimator SE(rho) = (1 - rho^2)/sqrt(n_eff - 3), the paired SE(d_rho) = SE(rho)*sqrt(2(1-r)), Holm over the 8
  determinands of the added family (two-sided alpha = 0.00625) at power 0.8, and the pre-declared rule that a
  determinand whose MDE(d_rho) exceeds 0.20 is descriptive for every comparison.
* §4.2's determinand-to-head map and §4.3's comparator roles.
* NEON development rows (``microbe_arch_v2_cv`` for the GEO heads and ``microbe_phase1_cv`` for the primary heads,
  split ``neon_dev/lodo_cv``, metric ``spearman``): the committed
  effect is the development margin of the head's SENTINEL model over the STRONGEST comparator in each role, and the
  binding margin is the smallest of those, because a claim needs d_rho > 0 against EVERY comparator (§4.4).
* The spent NEON look ``M3/test`` rows, for the development-to-test comparison.

It reads NO England label, no England prediction and no England count. It never touches the look.

OUTPUT: one registry row per determinand (``ea_dev_binding_margin``) and one summary row
(``ea_mde_case``), under experiment ``microbe_round3/ea_precase``, split ``neon_dev/ea_mde``, which is outside
``testlook_ea.TEST_EXPERIMENTS`` and ``SPLIT_PREFIXES``, so no England look row is created.
``--dry-run`` prints and logs nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sentinel.core.registry import log_result, read_registry      # noqa: E402
from sentinel.core.runlog import TrainingRun                      # noqa: E402

WORKSTREAM = "M3-microbe"
EXPERIMENT = "microbe_round3/ea_precase"
SPLIT = "neon_dev/ea_mde"
DEV_EXPERIMENTS = ("microbe_arch_v2_cv", "microbe_phase1_cv")   # GEO heads in the first, primary heads in the second
DEV_SPLIT = "neon_dev/lodo_cv"
DEVIATIONS = "docs/preregistration/microbe_arch_v2_deviations_02.md"
DEVIATIONS_SHA = "dc25373c1f51424fc7f1"          # prefix of the stamped sha256 (row 3df99e7999f8)
STAMP_ROW = "3df99e7999f8"

# §0, stamped: the label-free design counts
N_GROUPED, N_GROUPS, N_LINKED = 1643, 22, 1620
GROUP_MIN, GROUP_MAX, GROUP_MEAN = 14, 135, 86
ALPHA_HOLM = 0.00625                              # two-sided, Holm over the 8 determinands of the added family
POWER = 0.8
RHO_AT = 0.2                                      # the rho the stamped SE is evaluated at
ICC_GRID = (0.02, 0.05, 0.10, 0.20)
R_GRID = (0.8, 0.5)
DESCRIPTIVE_ABOVE = 0.20                          # §0's pre-declared rule

# §4.2: EA determinand -> NEON head; §4.3: the head's SENTINEL model on NEON development
HEADS = {"TP": "log_tp", "DOC": "log_doc", "Conductivity": "log_sc", "DO": "do",
         "pH": "ph", "Chloride": "log_cl", "DO_sat": "do_sat", "Ammoniacal_N": "log_nh4"}
TON = {"TN_oxidised": "log_no3"}                  # the separately registered M3E analysis
PRIMARY = ("log_tp", "log_doc", "log_sc", "do", "log_no3")
SENTINEL_DEV = {"primary": "Ens[V4-Ridge[harmonised-ESV-CLR]+V4-XGB[harmonised-ESV-CLR]]",
                "geo": "Ens[V4-Ridge[harmonised-ESV-CLR]+V4-XGB[harmonised-ESV-CLR]]"}
# §4.3 comparator roles; within a role the STRONGEST development model is taken (the published recipe's stronger
# of tuned and untuned, as frozen for NEON)
COMPARATOR_ROLES = {"rf_genus": ("RF[genus-CLR]", "RF[genus-CLR]-tuned"),
                    "xgb_genus": ("XGB[genus-CLR]", "XGB[genus-CLR]-tuned"),
                    "tier0_globalmean": ("GlobalMean",),
                    "tier0_ridge_doy": ("Ridge[DOY+location]",)}


def z(p: float) -> float:
    """The standard normal quantile, by bisection on erf (no scipy import inside the look's import closure)."""
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def mde_table(n_linked: int = N_LINKED, groups: int = N_GROUPS, mean_group: float = GROUP_MEAN,
              alpha: float = ALPHA_HOLM, power: float = POWER, rho: float = RHO_AT) -> list:
    """§0's table, recomputed from its own formulas. Returns one record per ICC."""
    za, zb = z(1 - alpha / 2), z(power)
    out = []
    for icc in ICC_GRID:
        deff = 1 + (mean_group - 1) * icc
        n_eff = n_linked / deff
        se = (1 - rho ** 2) / math.sqrt(n_eff - 3)
        rec = {"icc": icc, "design_effect": round(deff, 1), "n_eff": int(round(n_eff)), "se_rho": round(se, 3),
               "rho_vs_zero": round((za + zb) * se, 2)}
        for r in R_GRID:
            rec[f"mde_drho_r{r}"] = round((za + zb) * se * math.sqrt(2 * (1 - r)), 2)
        rec["descriptive_at_r0.8"] = rec["mde_drho_r0.8"] > DESCRIPTIVE_ABOVE
        out.append(rec)
    return out


def dev_margins(rows: list) -> dict:
    """{target: {role: margin}} on NEON development Spearman, plus the binding (smallest) margin."""
    dev, src = {}, {}
    for r in rows:
        if r.get("experiment") in DEV_EXPERIMENTS and r.get("split") == DEV_SPLIT and r.get("metric") == "spearman":
            dev.setdefault(r["target"], {})[r["model"]] = float(r["value"])
            src.setdefault(r["target"], set()).add(r["experiment"])
    out = {}
    for det, t in list(HEADS.items()) + list(TON.items()):
        d = dev.get(t) or {}
        model = SENTINEL_DEV["primary" if t in PRIMARY else "geo"]
        if model not in d:
            out[det] = {"target": t, "status": f"no development spearman for {model}"}
            continue
        roles, missing = {}, []
        for role, names in COMPARATOR_ROLES.items():
            vals = {n: d[n] for n in names if n in d}
            if not vals:
                missing.append(role)
                continue
            best = max(vals, key=vals.get)
            roles[role] = {"comparator": best, "rho": round(vals[best], 4),
                           "margin": round(d[model] - vals[best], 4)}
        rec = {"target": t, "family": "primary" if t in PRIMARY else "GEO", "sentinel_model": model,
               "dev_source": sorted(src.get(t, [])),
               "rho_sentinel": round(d[model], 4), "roles": roles, "roles_missing": missing}
        if roles:
            worst = min(roles, key=lambda k: roles[k]["margin"])
            rec["binding_role"] = worst
            rec["binding_margin"] = roles[worst]["margin"]
        out[det] = rec
    return out


def neon_test(rows: list) -> dict:
    """The spent NEON look's position for the same heads: R², whether every role passed, and the B4 pass."""
    out = {}
    for r in rows:
        if r.get("experiment") == "M3/test" and r.get("metric") == "r2" and "sens" not in str(r.get("split")):
            e = r.get("extra") or {}
            out.setdefault(r["target"], {})[str(r["split"]).rsplit("/", 1)[1]] = {
                "r2": round(float(r["value"]), 4), "roles_rejecting": sum(1 for v in e.get("vs", {}).values()
                                                                         if v.get("holm_both")),
                "roles": len(e.get("vs", {})), "passes_all_refs": bool(e.get("passes_all_refs")),
                "b4_pass": bool((e.get("b4_seeds") or {}).get("pass")), "row": r["id"]}
    return out


def verdict(margins: dict, table: list) -> dict:
    """Attainability per determinand: the binding development margin against the MDE at each ICC."""
    out = {}
    for det, rec in margins.items():
        m = rec.get("binding_margin")
        if m is None:
            out[det] = {"attainable": None, "why": rec.get("status", "no binding margin")}
            continue
        per_icc = {str(t["icc"]): {"mde_r0.8": t["mde_drho_r0.8"], "mde_r0.5": t["mde_drho_r0.5"],
                                   "margin_exceeds_mde_r0.8": m > t["mde_drho_r0.8"],
                                   "margin_exceeds_mde_r0.5": m > t["mde_drho_r0.5"],
                                   "descriptive_by_rule": t["descriptive_at_r0.8"]} for t in table}
        best = min(t["mde_drho_r0.8"] for t in table)
        out[det] = {"binding_margin": m, "binding_role": rec["binding_role"], "per_icc": per_icc,
                    "attainable_at_best_case_icc": m > best,
                    "attainable_at_any_icc": any(v["margin_exceeds_mde_r0.8"] for v in per_icc.values())}
    return out


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    dev_sha = sha_file(ROOT / DEVIATIONS)
    if not dev_sha.startswith(DEVIATIONS_SHA):
        raise SystemExit(f"{DEVIATIONS} is not the stamped file ({dev_sha[:20]} != {DEVIATIONS_SHA})")
    rows = read_registry()
    table = mde_table()
    margins = dev_margins(rows)
    tests = neon_test(rows)
    vd = verdict(margins, table)
    attainable = sorted(d for d, v in vd.items() if v.get("attainable_at_any_icc"))
    res = {"design": {"n_grouped": N_GROUPED, "n_groups": N_GROUPS, "n_linked": N_LINKED,
                      "group_sizes": [GROUP_MIN, GROUP_MAX], "size_weighted_mean_group": GROUP_MEAN,
                      "alpha_holm_two_sided": ALPHA_HOLM, "power": POWER, "rho_at": RHO_AT,
                      "deviations_02_sha256": dev_sha, "stamp_row": STAMP_ROW},
           "mde_table": table, "dev_margins": margins, "neon_test_position": tests, "verdict": vd,
           "attainable_determinands": attainable,
           "rule": "a claim needs d_rho > 0 against EVERY comparator role (deviations 02 §4.4), Holm over the "
                   "confirmatory determinands, and per ruling B4 each of seeds 0-2; §0 makes a determinand "
                   f"descriptive when its MDE(d_rho) exceeds {DESCRIPTIVE_ABOVE}"}
    print(json.dumps({"mde_table": table, "binding_margins": {d: r.get("binding_margin") for d, r in margins.items()},
                      "binding_role": {d: r.get("binding_role") for d, r in margins.items()},
                      "attainable_determinands": attainable}, indent=1))
    if a.dry_run:
        print("dry run: nothing logged")
        return 0
    cfg = {"script_sha256": sha_file(__file__), "deviations_02_sha256": dev_sha, "stamp_row": STAMP_ROW,
           "dev_experiments": list(DEV_EXPERIMENTS), "dev_split": DEV_SPLIT}
    with TrainingRun(WORKSTREAM, "microbe_round3:ea_precase", config=cfg, iteration="round3",
                     plan_ref="lead 2026-12-15: England pre-claim case (deviations 02 §0, §4.2-4.4)") as run:
        ids = []
        for det, rec in sorted(margins.items()):
            m = rec.get("binding_margin")
            if m is None:
                continue
            row = log_result(workstream=WORKSTREAM, experiment=EXPERIMENT, model=rec["sentinel_model"],
                             metric="ea_dev_binding_margin", value=float(m), split=SPLIT, target=rec["target"],
                             config=cfg,
                             notes=f"NEON development Spearman margin of the head's SENTINEL model over the "
                                   f"strongest comparator in its binding role ({rec['binding_role']}); England "
                                   f"determinand {det}; label-free",
                             extra={"determinand": det, **rec, "verdict": vd[det],
                                    "neon_test_position": tests.get(rec["target"], {})})
            ids.append(row["id"])
        summary = log_result(workstream=WORKSTREAM, experiment=EXPERIMENT, model="ea_precase",
                             metric="ea_mde_case", value=float(len(attainable)), split=SPLIT, config=cfg,
                             notes="England pre-claim case: determinands whose binding development margin exceeds "
                                   "the stamped MDE at any ICC in the §0 grid",
                             extra={**res, "margin_rows": ids})
        run.metric("attainable_determinands", float(len(attainable)))
    print("logged", summary["id"], "margins", len(ids))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
