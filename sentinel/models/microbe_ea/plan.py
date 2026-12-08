# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The England model and comparator lists, and the pre-fit units, derived from the NEON freeze (deviations 02 §4.2–
§4.3; round-3 amendment §4.1–§4.4; route file §2; lead rulings ``microbe_round3_lead_rulings.md`` M1–M2).

**SENTINEL models** (dev02 §4.3, at most 5 in the EA list):
- the primary model of a head is its family's NEON-frozen model: M\\* for the primary heads and TON, M\\*_GEO for the
  GEO heads;
- the secondary models are:
  - the 150-bp view of V4-XGB (``xgb_v4clr_150``);
  - ``xgb_v4mr``, only where it is not already M\\*_GEO;
  - the §11.1 runner-up only if it is of a different family than M\\*. M\\*'s runner-up is the same ensemble on
    ``lodo_x001`` (0.3245 against 0.3250, the confirmed tie of ruling M5), which is of the same family, so the slot
    stays empty (:data:`RUNNER_UP`).

**Comparators of every head** (route file §2, items 1–7). All are trained on NEON only, on the rows of the head's
family track:
1. the Warren et al. recipe, RF and XGB, in two genus versions: the exact-window mapping, and the RDP classifier;
2. RF[genus-CLR] and XGB[genus-CLR] (M3E §3; dev02 §4.3; route item 2):
   - for a primary head, the RF and XGB roles as frozen for NEON (``pass_refs``);
   - for a GEO head, all four of ``rf_clr``, ``rf_clr_tuned``, ``xgb_clr`` and ``xgb_clr_tuned``. The H-GEO freeze
     records a single genus role per head, so the stronger of tuned and untuned is always among these four. This is
     a tightening, declared in the EA freeze (England review E2);
3. tier-0: ``global_mean`` and ``ridge_doy`` (Ridge[DOY]);
4. ``wa_pls`` (WA-PLS[V4]);
5. the head's strongest simple baseline frozen at the NEON freeze, in its England form. It is never a TabPFN model
   (no TabPFN anywhere: lead ruling ``LEAD_RULING_NO_TABPFN_20261208_rev1.md``, row ``646092e919b2``; deviations 06).
   Where the stamped rule had chosen TabPFN, the NEON freeze carries the strongest non-TabPFN baseline instead (rev1
   N-2), and every head stays label-eligible (rev1 N-1). A TabPFN baseline in the freeze is refused;
6. the tuned twin on the candidate's signal: ``xgb_v4clr_tuned`` for M\\* heads, ``xgb_v4mr_tuned`` for M\\*_GEO heads;
7. ``ens_ridge_clr+xgb_clr``, the matched baseline-only ensemble, wherever the candidate is an ensemble.

Duplicates and the candidate itself are dropped from a head's list.
"""

from __future__ import annotations

import json

from sentinel.models.microbe_ea import models as M

P_HEADS = ("log_no3", "log_tp", "log_doc", "log_sc", "do")
G_HEADS = ("ph", "log_cl", "do_sat", "log_nh4")
REGISTERED_HEAD = "log_no3"
ADDED = ("log_tp", "log_doc", "log_sc", "do", "ph", "log_cl", "do_sat", "log_nh4")
# dev02 §4.2: the fixed column mapping (checked against ea_water_chem_header.json at the ids freeze)
COLUMN_MAP = {"log_no3": "TN_oxidised", "log_tp": "TP", "log_doc": "DOC", "log_sc": "Conductivity", "do": "DO",
              "ph": "pH", "log_cl": "Chloride", "do_sat": "DO_sat", "log_nh4": "Ammoniacal_N"}
# M3E §2.4: the registered sensitivity. Descriptive only; Warren's nitrate-N values are used for it.
SENSITIVITY = {"log_no3:nitrate": "Nitrate_N"}
GENUS_CLR = ("rf_clr", "rf_clr_tuned", "xgb_clr", "xgb_clr_tuned")
TIER0 = ("global_mean", "ridge_doy")
TWIN = {"P": "xgb_v4clr_tuned", "G": "xgb_v4mr_tuned"}
MATCHED = "ens_ridge_clr+xgb_clr"
RUNNER_UP = {"slot": "empty", "reason": "M*'s §11.1 runner-up is the same ensemble on lodo_x001 (0.3245 vs 0.3250; "
                                        "ruling M5), i.e. the same family as M*"}


class PlanError(ValueError):
    """The NEON freeze does not give a fittable England list."""


def _d(x):
    return json.loads(x) if isinstance(x, str) else x


def is_tabpfn(name: str) -> bool:
    """A TabPFN model, or an ensemble with a TabPFN member (no TabPFN anywhere; rev1, deviations 06)."""
    return any(m in M.TABPFN or "tabpfn" in m for m in M.members(name))


def _fittable(name: str) -> bool:
    """A model with an England form. No TabPFN model is fittable (rev1; deviations 06)."""
    return not is_tabpfn(name) and all(m in M.PREFIT_NAMES or m in M.SIMPLE or m in M.TWINS or m in M.WARREN
                                       or m == "wa_pls" for m in M.members(name))


def lists(fr: dict) -> dict:
    """{family: {candidate, track, heads, secondary, comparators: {head: [...]}}} from the NEON freeze ``fr``. A
    frozen strongest simple baseline that is a TabPFN model is refused: the freeze must carry its non-TabPFN
    replacement (rev1 N-2; deviations 06)."""
    m, mg = fr["model"], fr["model_geo"]
    out = {}
    for fam, blk, heads in (("P", m, P_HEADS), ("G", mg, G_HEADS)):
        pr, ssb = _d(blk["pass_refs"]), _d(blk["strongest_simple_baseline"])
        cand = blk["name"]
        secondary = [M.V150] + (["xgb_v4mr"] if mg["name"] != "xgb_v4mr" else [])
        comps = {}
        for h in heads:
            roles = [r for r in pr.get(h, []) if r in GENUS_CLR] if fam == "P" else list(GENUS_CLR)   # E2
            if not roles:
                raise PlanError(f"{fam}:{h}: the NEON freeze gives no genus-CLR role")
            if h not in ssb:
                raise PlanError(f"{fam}:{h}: the NEON freeze gives no strongest simple baseline")
            if is_tabpfn(ssb[h]["model"]):              # rev1 N-2: the freeze carries the non-TabPFN replacement
                raise PlanError(f"{fam}:{h}: the frozen strongest simple baseline {ssb[h]['model']} is TabPFN; the "
                                "NEON freeze must carry its strongest non-TabPFN replacement (deviations 06)")
            c = [*M.WARREN, *roles, *TIER0, "wa_pls", ssb[h]["model"], TWIN[fam]]
            if cand.startswith("ens_"):
                c.append(MATCHED)
            c = [x for i, x in enumerate(c) if x not in c[:i] and x != cand]
            bad = [x for x in c if not _fittable(x)]
            if bad:
                raise PlanError(f"{fam}:{h}: no England form for {bad}")
            comps[h] = c
        if not _fittable(cand):
            raise PlanError(f"{fam}: no England form for the candidate {cand}")
        out[fam] = {"candidate": cand, "track": blk["track"], "heads": list(heads), "secondary": secondary,
                    "comparators": comps, "runner_up": RUNNER_UP if fam == "P" else None}
    return out


def predicted(lst: dict, fam: str) -> list:
    """Every model name predicted for a family: candidate, secondary models, comparators (ensembles unexpanded)."""
    f = lst[fam]
    names = [f["candidate"], *f["secondary"]]
    for c in f["comparators"].values():
        names += [x for x in c if x not in names]
    return names


def core_units(lst: dict) -> list:
    """Every non-Warren (family, model, seed) unit, ensembles expanded to their members. Cheap models first."""
    units = []
    for fam in ("P", "G"):
        f = lst[fam]
        base = []
        for nm in predicted(lst, fam):
            for x in M.members(nm):
                if x not in base and x not in M.WARREN:
                    base.append(x)
        base.sort(key=lambda x: (x in ("rf_clr", "rf_clr_tuned", "rf_clr_context"), x in M.TWINS, x))
        for x in base:
            for s in ((0, 1, 2) if M.stochastic(x) else (0,)):
                units.append({"family": fam, "model": x, "seed": s, "targets": list(f["heads"]), "track": f["track"]})
    return units


def warren_heads(fam: str, heads, confirmatory) -> dict:
    """{key: hyperparameter source} of a family's Warren state (amendment §4.4 and its cost rule)."""
    out = {}
    for h in heads:
        if h == REGISTERED_HEAD:
            out[h] = "ton"
        else:
            out[h] = "search" if h in set(confirmatory) else "ton_untuned"
    if fam == "P":
        out.update({k: "nitrate" for k in SENSITIVITY})
    return out


def search_units(lst: dict, confirmatory) -> list:
    """One randomized search per (family, Warren model, confirmatory head); seed-independent (random_state 42)."""
    out = []
    for fam in ("P", "G"):
        for w, (learner, col) in M.WARREN.items():
            for key, how in warren_heads(fam, lst[fam]["heads"], confirmatory).items():
                if how == "search":
                    out.append({"family": fam, "model": w, "key": key, "learner": learner, "genus_col": col,
                                "track": lst[fam]["track"]})
    return out


def warren_units(lst: dict, confirmatory) -> list:
    out = []
    for fam in ("P", "G"):
        heads = warren_heads(fam, lst[fam]["heads"], confirmatory)
        for w in M.WARREN:
            for s in (0, 1, 2):
                out.append({"family": fam, "model": w, "seed": s, "heads": heads, "track": lst[fam]["track"]})
    return out
