# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Scoring rules of the look ``M2L/test``: pure functions over the sealed long table (no file, no registry, no row
loader, no protected-row access).

Sources: ``docs/preregistration/orbit_round3_amendment.md`` §6.3–§6.5; lead rulings O24–O26 (rulings 06), O39 (the
draw), O41 (Q1 claim set, Q5 binding MDE, Q6 label rule, Q7 v1 zero-shot, Q10 unlabelled drawn rows), O42 item 2
(the V-1 / V-2 descriptive sensitivity), O44 (the deterministic chl-a gbm_hist enters the comparator set through the
bundle). The statistics are the stamped ones of ``orbit_v2.claims`` (imported, not copied): ``paired`` (the
role-block cluster bootstrap with the +1-corrected two-sided p of R-17a), ``holm`` (step-down Holm over a family of
FIXED size) and ``endpoint`` (MdSA of the arm, its 3 seed units and 9 networks and every claim comparator on the common
rows; the intersection–union p = the largest p over the claim comparators, counted only if every primary point
difference favours the arm; the per-seed rule R-17 through ``units.per_seed_rule``).

**Family (§6.3):** {chl-a, Secchi}; Holm divisor 2, fixed whatever §6.5 declares descriptive; α = 0.05.

**Claim comparators (O41 Q1):** chl-a = gbm_pooled, gbm_viewA, gbm_hist (O44), mdn_b_acolite, mdn_b_hist, R-10
(``r10``, the log10 average of mdn_b_hist and gbm_hist) and the RF after Hanly 2025 (``hanly``); Secchi = the same
plus the RF after Rubin 2021 (``rubin``).

**Estimands (§6.4).**
- *Primary (unit-balanced):* the rows of the O39 draw (≤ 10 per role block, no replacement) of the target that end
  with a label (O41 Q10: a drawn row without a label is not replaced; it is counted).
- *Natural:* every labelled locked row of the target.

**Label (O41 Q6):** a target gets a label only if ALL of these hold:
1. the endpoint is confirmatory under the binding MDE of §6.5 (O41 Q5), as frozen;
2. the primary intersection–union test is rejected under Holm with divisor 2 (adjusted p < 0.05);
3. the per-seed rule (R-17) holds on the primary estimand: each of the 3 seed units alone has a lower MdSA than every
   claim comparator;
4. the natural row-weighted point difference (Atlas − comparator) is < 0 against EVERY claim comparator;
5. (strictest reading, as ``orbit_v2.claims.family``) no labelled row of either estimand was dropped for a non-finite
   prediction of the arm, a member or a claim comparator.

**Descriptive (§6.3, O41 Q7, O42):** TSS and turbidity; the sensor strata L5 / 7 and L8 / 9; the source stratum
(WQP site-date vs other); frozen v1 applied zero-shot (columns ``v1zs`` and ``v1zs@s<i>``, never a claim comparator,
never in the family); the O42 sensitivity (both estimands with the V-1 / V-2 touched rows excluded). None of them
changes a label.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..orbit import evaluate as E
from ..orbit_v2 import claims as CL
from ..orbit_v2 import train as TR

N_BOOT, SEED, ALPHA, DIVISOR = 10_000, 0, 0.05, 2          # §6.4 (B = 10,000), R-17a seed, §6.3 Holm 2
FAMILY = ("chla", "secchi")
DESCRIPTIVE_TARGETS = ("tss", "turbidity")
TARGETS = FAMILY + DESCRIPTIVE_TARGETS
ARM = "atlas"
BUNDLE_COMPARATORS = ("gbm_pooled", "gbm_viewA", "gbm_hist", "mdn_b_acolite", "mdn_b_hist", "r10")
D3_COMPARATORS = {"chla": ("hanly",), "secchi": ("hanly", "rubin")}
CLAIM_COMPARATORS = {t: BUNDLE_COMPARATORS + D3_COMPARATORS[t] for t in FAMILY}             # O41 Q1
ALL_COMPARATORS = tuple(dict.fromkeys(c for t in FAMILY for c in CLAIM_COMPARATORS[t]))
V1ZS = "v1zs"                                     # O41 Q7: frozen v1 zero-shot, descriptive only
EFFECTS = {"chla": 5.0, "secchi": 3.5}            # §6.5 committed effects (MdSA points)
B_TEST = {"chla": 245, "secchi": 229}             # O41 Q5(c): locked role blocks
Z_ALPHA, Z_POWER = 2.241402727604947, 0.8416      # z_0.9875 (two-sided 0.025 = 0.05 / Holm 2); z_0.80 as §6.5
MDE_RTOL = 1e-9
K_CAP = 10                                        # §6.4: at most 10 drawn rows per role block
ESTIMANDS = ("primary", "natural")
SENSOR_GROUPS = {"L5/7": ("L5", "L7"), "L8/9": ("L8", "L9")}
SOURCE_STRATA = ("wqp_site_date", "other")
DESC_MIN_ROWS, DESC_MIN_BLOCKS = 20, 5            # the floor orbit_v2.claims.descriptive uses
TABLE_COLS = ("target", "row_id", "block", "waterbody", "sensor", "sensor_group", "source_stratum", "drawn",
              "o42_touched", "y")
SCOPE = "unseen lakes, Landsat 5/7/8/9, archive years to 2023 (Test-L)"
PER_SEED_SENTENCE = "the per-seed rule was applied to 3-network seed units on the primary estimand"
# look review 2026-12-14 F-4, wording decided by the lead: carried beside every Test-L result and in every label
HISTORY_DISCLOSURE = ("History inputs may include the satellite spectra of other acquisitions of the same water body "
                      "from the test period, earlier or later by at least 3 days (dev_v6a's rule); no in-situ label "
                      "enters any input. The Test-L claim is therefore for archive (retrospective) retrieval, not "
                      "real-time estimation.")


class ClaimError(RuntimeError):
    pass


def cmp_col(name: str) -> str:
    return CL.cmp_col(name)


def member_columns() -> list[str]:
    """R-17: the reported model, its 3 seed units and its 9 single networks."""
    return ([ARM] + [f"{ARM}@unit{u}" for u in TR.UNITS] + [f"{ARM}@u{u}i{i}" for u in TR.UNITS for i in TR.INITS])


def v1zs_columns(n: int) -> list[str]:
    return [V1ZS] + [f"{V1ZS}@s{i}" for i in range(int(n))]


def sealed_columns(sealed_models: dict) -> list[str]:
    """Columns every sealed table must hold, from the freeze entry ``sealed_models`` =
    ``{"atlas": true, "comparators": {"chla": [...], "secchi": [...]}, "v1_zero_shot_networks": n}``. The comparator
    lists must be exactly O41 Q1's."""
    comps = sealed_models.get("comparators") or {}
    if not sealed_models.get(ARM) or {t: list(v) for t, v in comps.items()} != \
            {t: list(v) for t, v in CLAIM_COMPARATORS.items()}:
        raise ClaimError(f"sealed_models must name Atlas and exactly the O41 Q1 claim comparators {CLAIM_COMPARATORS}")
    n1 = int(sealed_models.get("v1_zero_shot_networks", 0))
    if n1 < 1:
        raise ClaimError("sealed_models must name the frozen v1 networks of the zero-shot descriptive (O41 Q7)")
    return list(TABLE_COLS) + member_columns() + [cmp_col(c) for c in ALL_COMPARATORS] + v1zs_columns(n1)


# ------------------------------------------------------------------------------------------------ binding MDE
def mde80(se: float, n_blocks_val: int, b_test: int) -> float:
    """O41 Q5(b): SD_block = SE × √B_val; MDE80 = (z_0.9875 + 0.8416) × SD_block / √B_test."""
    return (Z_ALPHA + Z_POWER) * float(se) * math.sqrt(int(n_blocks_val)) / math.sqrt(int(b_test))


def binding_status(freeze: dict, expected=None) -> dict:
    """The §6.5 status of each family endpoint as frozen: ``freeze["binding_mde"]`` =
    ``{target: {"se": {cmp: x}, "n_blocks_val": n, "b_test": n, "mde80": {cmp: x}, "committed_effect": e,
    "confirmatory": bool}}``. Each entry is re-derived from its own inputs (a hand-edited flag or number is refused)
    and must name exactly the claim comparators of O41 Q1 (``expected``). Returns ``{target: {"status", ...}}``."""
    expected = CLAIM_COMPARATORS if expected is None else expected
    b = freeze.get("binding_mde")
    if not isinstance(b, dict) or set(b) != set(FAMILY):
        raise ClaimError(f"the freeze's binding_mde must hold exactly {FAMILY} (§6.5, O41 Q5)")
    out = {}
    for t in FAMILY:
        r = b[t]
        se, m = r.get("se") or {}, r.get("mde80") or {}
        if set(se) != set(expected[t]) or set(m) != set(expected[t]):
            raise ClaimError(f"binding_mde {t}: it must name exactly the claim comparators {expected[t]} (O41 Q5)")
        if int(r.get("b_test", -1)) != B_TEST[t] or float(r.get("committed_effect", -1)) != EFFECTS[t]:
            raise ClaimError(f"binding_mde {t}: B_test {B_TEST[t]} and the committed effect {EFFECTS[t]} are fixed")
        nv = int(r.get("n_blocks_val", 0))
        if nv < 1:
            raise ClaimError(f"binding_mde {t}: no validation block count")
        for c in expected[t]:
            want = mde80(se[c], nv, B_TEST[t])
            if not (np.isfinite(float(m[c])) and math.isclose(float(m[c]), want, rel_tol=MDE_RTOL)):
                raise ClaimError(f"binding_mde {t}/{c}: MDE80 {m[c]} does not follow from its SE ({want})")
        worst = max(float(m[c]) for c in expected[t])
        conf = worst <= EFFECTS[t]
        if bool(r.get("confirmatory")) != conf:
            raise ClaimError(f"binding_mde {t}: confirmatory={r.get('confirmatory')} but max MDE80 {worst:.4g} "
                             f"<= {EFFECTS[t]} is {conf}")
        out[t] = {"status": "confirmatory" if conf else "descriptive", "max_mde80": worst, "effect": EFFECTS[t],
                  "driving_comparator": max(expected[t], key=lambda c: float(m[c]))}
    return out


# ------------------------------------------------------------------------------------------------ rows
def endpoint_rows(tab: pd.DataFrame, target: str, estimand: str, *, exclude_touched: bool = False) -> pd.DataFrame:
    """Labelled rows of one target: every one (natural) or the drawn ones (primary). ``exclude_touched``: the O42
    sensitivity (descriptive only)."""
    if estimand not in ESTIMANDS:
        raise ClaimError(f"estimand must be one of {ESTIMANDS}")
    m = (tab["target"].to_numpy() == target) & np.isfinite(tab["y"].to_numpy(float))
    if estimand == "primary":
        if target not in FAMILY:
            raise ClaimError(f"{target}: the §6.4 draw exists for {FAMILY} only")
        m &= tab["drawn"].to_numpy(bool)
    if exclude_touched:
        m &= ~tab["o42_touched"].to_numpy(bool)
    return tab[m].reset_index(drop=True)


def check_primary_cap(g: pd.DataFrame, k: int = K_CAP) -> int:
    """§6.4: at most k rows per role block in the primary estimand, each row once."""
    if g["row_id"].astype(str).duplicated().any():
        raise ClaimError("a primary row appears twice (the draw is without replacement)")
    n = g.groupby("block").size()
    if len(n) and int(n.max()) > k:
        raise ClaimError(f"a role block holds {int(n.max())} primary rows > k = {k}")
    return int(len(n))


def endpoint(g: pd.DataFrame, target: str, *, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    if target not in FAMILY:
        raise ClaimError(f"{target} is not a family endpoint")
    e = CL.endpoint(g, ARM, CLAIM_COMPARATORS[target], 0, n_boot=n_boot, seed=seed)
    e["target"] = target
    return e


def natural_all_negative(e_nat: dict, comparators) -> bool:
    """O41 Q6: the natural point difference is < 0 against EVERY claim comparator (a missing pair fails)."""
    pairs = e_nat.get("pairs") or {}
    return bool(e_nat.get("evaluable")) and all(c in pairs and pairs[c]["diff"] < 0 for c in comparators)


def label_rule(*, confirmatory: bool, holm_rejected: bool, per_seed_passed: bool, natural_negative: bool,
               n_dropped: int) -> bool:
    """O41 Q6 (and the no-dropped-row reading of ``orbit_v2.claims.family``)."""
    return bool(confirmatory and holm_rejected and per_seed_passed and natural_negative and int(n_dropped) == 0)


def family(tab: pd.DataFrame, status: dict, *, n_boot: int = N_BOOT, seed: int = SEED,
           exclude_touched: bool = False, k_cap: int | None = K_CAP) -> dict:
    """The {chl-a, Secchi} family on the sealed table: both estimands of both endpoints are scored and reported;
    Holm (divisor 2) runs over the confirmatory primary hypotheses; ``labels`` lists the targets that meet O41 Q6.
    With ``exclude_touched`` (the O42 sensitivity) nothing is labelled. ``k_cap``: the §6.4 per-block cap of the
    primary rows (None only for the dry run, whose validation rows carry no draw)."""
    ends, pvals = {}, {}
    for t in FAMILY:
        st = (status.get(t) or {}).get("status")
        if st not in ("confirmatory", "descriptive"):
            raise ClaimError(f"no §6.5 status for {t}")
        gp = endpoint_rows(tab, t, "primary", exclude_touched=exclude_touched)
        n_pb = check_primary_cap(gp, k_cap) if k_cap is not None else int(gp["block"].nunique())
        ep = endpoint(gp, t, n_boot=n_boot, seed=seed)
        en = endpoint(endpoint_rows(tab, t, "natural", exclude_touched=exclude_touched), t, n_boot=n_boot, seed=seed)
        ends[t] = {"status": st, "confirmatory": st == "confirmatory", "primary": ep, "natural": en,
                   "n_primary_blocks": n_pb}
        if st == "confirmatory" and not exclude_touched:
            pvals[t] = ep["p_counted"]
    hm = CL.holm(pvals, DIVISOR, ALPHA) if pvals else {}
    labels = []
    for t, e in ends.items():
        e["holm"] = hm.get(t)
        e["natural_all_negative"] = natural_all_negative(e["natural"], CLAIM_COMPARATORS[t])
        e["label"] = (not exclude_touched) and label_rule(
            confirmatory=e["confirmatory"], holm_rejected=bool(hm.get(t, {}).get("rejected")),
            per_seed_passed=bool(e["primary"]["per_seed"].get("passed")), natural_negative=e["natural_all_negative"],
            n_dropped=e["primary"]["n_dropped_nonfinite"] + e["natural"]["n_dropped_nonfinite"])
        if e["label"]:
            labels.append(t)
    return {"divisor": DIVISOR, "alpha": ALPHA, "n_boot": int(n_boot), "n_hypotheses": len(pvals), "endpoints": ends,
            "labels": labels, "sensitivity_o42": bool(exclude_touched)}


def counts_sentence(fam: dict) -> str:
    conf = [t for t, e in fam["endpoints"].items() if e["confirmatory"]]
    return (f"confirmatory family M2L/test {{chl-a, Secchi}}, Holm divisor {DIVISOR}; confirmatory hypotheses: "
            f"{len(conf)} ({', '.join(conf) or 'none'})")


# ------------------------------------------------------------------------------------------------ descriptive
def _floor(g: pd.DataFrame) -> tuple[bool, int]:
    nb = int(pd.Series(g["block"]).nunique()) if len(g) else 0
    return len(g) >= DESC_MIN_ROWS and nb >= DESC_MIN_BLOCKS, nb


def point_table(g: pd.DataFrame, target: str, models) -> dict:
    """Point MdSA of each model on the common rows of the arm and the claim comparators present (descriptive strata:
    no bootstrap). Below the floor: counts only."""
    ok_floor, nb = _floor(g)
    out = {"n": int(len(g)), "n_blocks": nb}
    if not ok_floor:
        return {**out, "note": "counts only (too few rows or blocks)"}
    cols = [m for m in models if m in g.columns]
    P = g[cols].to_numpy(float)
    claim = [c for c in cols if c == ARM or c.startswith(CL.cmp_col(""))]
    ok = np.isfinite(g["y"].to_numpy(float)) & np.isfinite(g[claim].to_numpy(float)).all(1)
    if ok.sum() < DESC_MIN_ROWS:
        return {**out, "note": "counts only (too few common rows)"}
    y = g["y"].to_numpy(float)[ok]
    sc = {}
    for j, c in enumerate(cols):
        v = P[ok, j]
        sc[c] = E.mdsa_log10(v - y) if np.isfinite(v).all() else None
    diffs = {c[len(CL.cmp_col("")):]: sc[ARM] - sc[c] for c in cols if c.startswith(CL.cmp_col("")) and
             sc.get(c) is not None and sc.get(ARM) is not None}
    return {**out, "n_common": int(ok.sum()), "mdsa": sc, "diff_vs": diffs}


def strata_masks(g: pd.DataFrame) -> dict:
    s = g["sensor"].astype(str).to_numpy()
    src = g["source_stratum"].astype(str).to_numpy()
    out = {f"sensor={k}": np.isin(s, v) for k, v in SENSOR_GROUPS.items()}
    out.update({f"source={k}": src == k for k in SOURCE_STRATA})
    return out


def strata(tab: pd.DataFrame, n_v1: int) -> list[dict]:
    """§6.3 descriptive strata (sensor group, source stratum) of both estimands of chl-a and Secchi."""
    rows = []
    for t in FAMILY:
        models = member_columns() + [cmp_col(c) for c in CLAIM_COMPARATORS[t]] + v1zs_columns(n_v1)
        for est in ESTIMANDS:
            g = endpoint_rows(tab, t, est)
            for name, m in strata_masks(g).items():
                rows.append({"target": t, "estimand": est, "stratum": name,
                             **point_table(g[m].reset_index(drop=True), t, models)})
    return rows


def descriptive_scores(tab: pd.DataFrame, n_v1: int, *, n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """MdSA with a role-block interval of Atlas, its members and the v1 zero-shot columns on every target's natural
    rows (each model on the rows it predicts; ``score_models(compare=())``). TSS and turbidity have no claim comparator
    in the Landsat bundle; for chl-a and Secchi this table only adds v1 zero-shot beside the family."""
    out = []
    for t in TARGETS:
        g = tab[(tab["target"].to_numpy() == t) & np.isfinite(tab["y"].to_numpy(float))].reset_index(drop=True)
        ok_floor, nb = _floor(g)
        models = [c for c in member_columns() + v1zs_columns(n_v1) if c in g.columns
                  and np.isfinite(g[c].to_numpy(float)).any()]
        if not ok_floor or not models:
            out.append(pd.DataFrame([{"target": t, "model": None, "n": int(len(g)), "n_blocks": nb,
                                      "note": "counts only (too few rows or blocks)"}]))
            continue
        sc, _ = E.score_models(g["y"].to_numpy(float), {c: g[c].to_numpy(float) for c in models},
                               g["block"].to_numpy(), compare=(), n_boot=n_boot, seed=seed)
        out.append(sc.assign(target=t, n_blocks=nb, block="descriptive",
                             claim_comparator=False, in_holm_family=False))
    return pd.concat(out, ignore_index=True)


def o42_sensitivity(tab: pd.DataFrame, status: dict, *, n_boot: int = N_BOOT, seed: int = SEED,
                    k_cap: int | None = None) -> dict:
    """O42 item 2: both estimands with the V-1 / V-2 touched rows excluded; descriptive, never a label."""
    res = family(tab, status, n_boot=n_boot, seed=seed, exclude_touched=True, k_cap=k_cap)
    res["n_touched_scored"] = {t: {est: int((endpoint_rows(tab, t, est)["o42_touched"].astype(bool)).sum())
                                   for est in ESTIMANDS} for t in FAMILY}
    return res
