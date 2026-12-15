#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M5-F scorer: the decision core (``ftestlook.SCORING_ENTRY``).

Sources:
* protocol `bioassess_f_protocol.md` §10, as replaced by lead rulings §2.2 (`bioassess_f_lead_rulings.md`);
* round-3 amendment §1.2–§1.3 and §3.4, and the route file §2 (stamp row d4b69570d340), with stamp rulings B1–B8 and
  rulings part 3.

This file holds the pure decision logic of the single look. Every rule below is unit-tested on fixtures in
`tests/test_bioassess_f_final.py`. The look orchestration (sealed predictions → paired bootstraps → registry rows,
inside `ftestlook`) is added by a later code-pin entry, before the freeze. Until then `main()` refuses to run.

**Sign rule** (review W8; amendment §1.2). A cell's one-sided p is the two-sided paired bootstrap p if Δ > 0, else 1.
* A cell with Δ ≤ 0 is never Holm-rejected.
* No "First-in-class" or "Above" label is ever issued with Δ ≤ 0. `label_cell` asserts this.
* Shared `sentinel/eval` Holm code is not used: it is frozen for M2 and has no sign rule (SHARED_CODE_FREEZE_M2).

**Decision table**, per cell (track × target × metric × candidate), first matching row:
* **Descriptive.** The cell is not in the confirmatory family fixed at G4 (A3 per cell, or the cluster floor). It is
  never labelled and is not in the Holm family.
* **Not estimable.** No finite paired estimate against the per-target comparator.
* **Row 3, "Below", checked first** (rulings §2.2). The paired CI upper bound is < 0 against the per-target
  comparator or against any listed comparator that applies. The matched controls are listed comparators of every
  cell. Every such comparator is named.
* **Row 1, "First-in-class"** (route file; amendment §1.3). All of:
  * Holm-rejected (adjusted p ≤ α, sign rule);
  * per-seed Δ > 0 for seeds 0, 1 and 2;
  * region-unit CI lower bound > 0 (≥ 6 region units, otherwise "not evaluable" and row 1 fails);
  * a paired CI lower bound > 0 against every listed comparator that applies. The caller lists the stamped baseline
    ensembles there (amendment §3.6);
  * a paired CI lower bound > 0 against both matched controls `fxr_noset` / `fxr_swap` (`fzr_*` for F-Z), for C-single
    **and** C-ens cells (amendment §3.6; review of addendum_01, F4);
  * for F-Z, the candidate's own 95 % CI above 0 (transfer condition).
* **Row 2, "Above, not robust".** Holm-rejected, but row 1 fails. Each failed condition and each comparator not
  beaten is named.
* **Row 4, "Inconclusive (underpowered)".** The CI includes 0 and the realised Holm-worst MDE > 0.02. The MDE is
  M(m) × CI width / 3.92, with m the realised family size and M(m) = z(1 − 0.05/(2m)) + z(0.80).
* **Row 5, "Competitive".** Otherwise.

**Family size** (rulings §2.2; review F5; re-check R3).
* Holm runs over the family fixed at G4 (``m_fixed``). A family cell with no finite estimate at the look still
  counts, with p = 1.
* The row-4 MDE multiplier also uses ``m_fixed`` (amendment §1.2).
* The realised count (cells with a finite estimate) is reported.

**Route** (stamp ruling B4). A cell whose first-in-class route was voided by the human novelty pass carries
``route="sota"``. Its row-1 label then reads "SOTA (M5-F, track, metric)", without the signature sentence.

**Switch identity** (review F11). The switch CI must come from the configured signature switch: `ftrack.SWITCHES`,
#1 `ma_inv` for F-A / F-T and #10 `ma_zs_inv` for F-Z, for both candidate types. Any other name is refused.

**Signature sentence** (route file §2). A first-in-class label adds "using the joint invertebrate + diatom
signature" only if the BioSet-MA model beats its signature switch at the look with a paired CI lower bound > 0 on that
cell:
* switch = #1 `ma_inv`, or #10 `ma_zs_inv` for F-Z;
* for C-ens, the comparison is the ensemble's BioSet-MA member against its switch.

Otherwise the label says that the contribution of the second assemblage was not shown.

**Target level.** "First-in-class on target t in track k" needs row 1 on at least one co-primary metric, and not
"Below" on the other.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field

SESOI = 0.02                       # committed effect (A3; stamp ruling B6)
ALPHA = 0.05
POWER = 0.80
SEEDS = (0, 1, 2)
MIN_REGION_UNITS = 6               # protocol §10
# Lead ruling of 2026-12-15 on the signature clause under T-1 (row 123a88bd5ed9,
# `bioassess_round3_lead_ruling_signature_clause_20261215.md`): the clause's wording in the LABEL TEXT becomes the
# wording below. The stamped original, "using the joint invertebrate + diatom signature", stays byte-identical in
# `bioassess_round3_route.md` and `bioassess_round3_amendment.md` (both 0444, not edited); the ruling records it
# verbatim. Eligibility is untouched: the clause is still added only when the candidate beats its signature switch
# at the look. The new wording is strictly narrower, so it cannot make a label easier to earn.
SIGNATURE_YES = "from the joint invertebrate + diatom assemblage composition."
SIGNATURE_NO = "the contribution of the second assemblage's composition was not shown."
SIGNATURE_STAMPED_ORIGINAL = "using the joint invertebrate + diatom signature"   # superseded in the label text only
# Ruling item 4: the clause alone does not discharge T-1. This sentence is adjacent and mandatory on EVERY
# first-in-class and EVERY state-of-the-art label, earned signature clause or not.
PRIOR_ART_SENTENCE = ("Published work has used biotic index values from both assemblages as predictors of a single "
                      "analyte (Dorado Guerra et al. 2022, 10.1088/2515-7620/acabb7); the claim here is about "
                      "inference from the assemblage composition itself, under leave-region-out \u00d7 time-out "
                      "evaluation.")
# Ruling item 5 (T-2): BioSet-MA and the hybrid are never described as novel methods anywhere M5-F writes. The
# barred list is scanned case-insensitively over `claim_suffix`, every rendered label text and the whole candidate
# record; any hit fails.
BARRED_WORDING = ("novel model", "novel architecture", "novel method", "new architecture", "first to use",
                  "first to infer", "first to combine", "first to predict", "first model to", "novel deep learning",
                  "first to exploit", "first application of")


def barred_hits(text: str) -> list:
    """Every barred phrase present in ``text`` (T-2; lead ruling 123a88bd5ed9, item 5), case-insensitively."""
    low = str(text).lower()
    return sorted(b for b in BARRED_WORDING if b in low)
CONTROLS = ("fxr_noset", "fxr_swap")        # F-Z names them fzr_noset / fzr_swap; stored here under these keys
POSITIVE = ("First-in-class", "First-in-class as ensemble", "SOTA", "Above, not robust")
LABELS = ("Descriptive", "Not estimable", "Below") + POSITIVE + ("Inconclusive (underpowered)", "Competitive")


def _finite(*xs) -> bool:
    return all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in xs)


def one_sided_p(delta: float, p_two_sided: float) -> float:
    """Sign rule: the two-sided paired bootstrap p if Δ > 0, else 1 (clipped to [0, 1]; a non-finite p gives 1)."""
    if not _finite(delta) or delta <= 0:
        return 1.0
    return min(1.0, max(0.0, float(p_two_sided))) if _finite(p_two_sided) else 1.0


def holm(pvals: dict) -> dict:
    """Holm step-down adjusted p-values (monotone, capped at 1) over the keys of ``pvals``: the realised family."""
    keys = sorted(pvals, key=lambda k: (pvals[k], str(k)))
    m, run, out = len(keys), 0.0, {}
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * float(pvals[k])))
        out[k] = run
    return out


def holm_worst_multiplier(m: int, alpha: float = ALPHA, power: float = POWER) -> float:
    """M(m) = z(1 − α/(2m)) + z(power): 4.039 for m = 36, 4.233 for m = 72 (amendment §4)."""
    from statistics import NormalDist

    z = NormalDist().inv_cdf
    return z(1 - alpha / (2 * int(m))) + z(power)


@dataclass
class Cell:
    """One scored cell. CIs are 95 % percentile paired location-cluster bootstrap CIs (B = 10,000, the same draws for
    every comparator) on the seed-mean statistic; Δ = candidate minus comparator."""
    track: str                      # F-A, F-T, F-Z
    target: str
    metric: str                     # pooled_r2 or r2_anomaly
    candidate: str                  # "single" or "ens"
    confirmatory: bool              # family membership, fixed from the masks at G4
    delta: float                    # seed-mean Δ against the per-target comparator
    ci_low: float
    ci_high: float
    p_two_sided: float
    seed_deltas: dict = field(default_factory=dict)     # seed -> Δ against the per-target comparator
    region_ci_low: float = float("nan")
    n_region_units: int = 0
    listed: dict = field(default_factory=dict)          # listed comparator that applies -> (ci_low, ci_high)
    controls: dict = field(default_factory=dict)        # C-ens: fxr_noset / fxr_swap -> (ci_low, ci_high)
    own_ci_low: float = float("nan")                    # F-Z transfer condition: the candidate's own metric CI
    switch_ci_low: float = float("nan")                 # model (C-ens: its member) minus #1 / #10, paired CI low
    switch_name: str = ""                               # must be ftrack.SWITCHES["signature"][track]
    route: str = "first-in-class"                       # "sota" if the B4 novelty pass voided the route
    label_eligible: bool = True                         # addendum_23: False for a cell the freeze candidate marks
    label_ineligible_reason: str = ""                   # label-ineligible (lead ruling of 2026-12-15, row 9cf322dbc3da)


SWITCH = {"F-A": "ma_inv", "F-T": "ma_inv", "F-Z": "ma_zs_inv"}        # = ftrack.SWITCHES["signature"]


def family_pvalues(cells: list[Cell], m_fixed: int | None = None) -> dict:
    """Holm-adjusted one-sided p over the confirmatory cells (amendment §1.2). Keys are cell indices.

    ``m_fixed``: the family size fixed at G4. Family cells absent from ``cells`` enter with p = 1, which can only raise
    the adjusted p of the others. Default: the confirmatory cells given."""
    raw = {i: one_sided_p(c.delta, c.p_two_sided) for i, c in enumerate(cells) if c.confirmatory}
    m = len(raw) if m_fixed is None else int(m_fixed)
    if m < len(raw):
        raise ValueError(f"{len(raw)} confirmatory cells exceed the G4 family size {m}")
    pad = {("absent", k): 1.0 for k in range(m - len(raw))}
    adj = holm({**raw, **pad})
    return {i: adj[i] for i in raw}


def realised_mde(c: Cell, m: int) -> float:
    return holm_worst_multiplier(m) * (c.ci_high - c.ci_low) / 3.92 if _finite(c.ci_low, c.ci_high) else math.nan


# Review C4 (addendum_21): the ruled sentences reach every positive label. They are read from the runner, where they
# are stamped verbatim (`CLAIM_TEXTS`, `LABEL`, `comparator_set_text`): the published-only label of lead ruling
# cd0b3e328877 (4), the comparator set in full, N-3 (rev1), M-1 and "Non-published baselines were not compared".
MEMLM_DESCRIPTIVE = "MEMLM was not compared on this cell, reason: cost (MEMLM runs on the cells confirmatory at G4)."
_RUNNER = None


def _runner():
    global _RUNNER
    if _RUNNER is None:
        import importlib.util
        from pathlib import Path

        spec = importlib.util.spec_from_file_location("bioassess_f_fdev_for_final",
                                                      Path(__file__).with_name("bioassess_f_fdev.py"))
        _RUNNER = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_RUNNER)
    return _RUNNER


def claim_suffix() -> str:
    """The text every positive M5-F label carries after its own words (review C4)."""
    R = _runner()
    return f"{R.LABEL}. {R.comparator_set_text()} " + " ".join(R.CLAIM_TEXTS) + " " + R.D4_DISCLOSURE   # C7 ruling


# The look-stage comparators (addendum_21; protocol §8 "Per-target comparator" and "Every listed comparator", under
# the published-only rulings cd0b3e328877 / da4d6bb7c3a4). Equal to the runner's published set (tested). The key
# order is the §8 order that breaks per-target comparator ties (lead rulings §2.3).
PUBLISHED_FAMILIES = {"wapls2": ("wapls2", "wapls2_dia", "wapls2_2a"), "knn_mat": ("knn_mat", "knn_mat_dia", "knn_mat_2a"),
                      "memlm": ("memlm_authors", "memlm_authors_dia", "memlm_authors_2a"), "bioinfer": ("bioinfer",)}
METRIC_COLUMN = {"pooled_r2": "r2", "r2_anomaly": "r2_anomaly"}
COMPARATOR_TIE = 0.002                      # lead rulings §2.3: per-target comparator values within 0.002 are a tie


def look_comparators(dev, targets) -> dict:
    """From the development references table (columns model, target, r2, r2_anomaly, selection_component; seed 0):
    * the variant of each published comparator per target: the highest development selection score, a tie going to
      the first in its family's order (WA-PLS2 / kNN-MAT / MEMLM: invertebrate, diatom-trained, two-assemblage);
    * the per-target comparator per co-primary metric: the strongest chosen published comparator on development for
      that metric (protocol §8). Lead rulings §2.3 ("Per-target comparator"): values within 0.002 are a tie, won by
      the earlier item of the §8 list, within an item in the order the protocol names them: WA-PLS2, kNN-MAT,
      MEMLM (item 2), then bio.infer (item 3) = the order of ``PUBLISHED_FAMILIES``. It enters the Holm family;
    * the listed comparators: every chosen published comparator holding the target (the matched controls are added
      by the look). No comparator and no variant is chosen at test.
    A comparator without a finite development score on a target is not run there (e.g. MEMLM on descriptive cells:
    not compared, reason: cost); the per-target choice is "the best of the comparators actually run"."""
    import math

    rows = {(str(r["model"]), str(r["target"])): r for r in dev.to_dict("records")}
    out = {"per_target": {}, "variant": {}, "listed": {}, "families": {k: list(v) for k, v in PUBLISHED_FAMILIES.items()}}

    def fin(x):
        return x is not None and isinstance(x, (int, float)) and math.isfinite(float(x))

    for t in targets:
        chosen = {}
        for fam, members in PUBLISHED_FAMILIES.items():
            have = [v for v in members if (v, t) in rows and fin(rows[(v, t)]["selection_component"])]
            if have:
                chosen[fam] = max(have, key=lambda v: (float(rows[(v, t)]["selection_component"]), -members.index(v)))
        out["variant"][t] = chosen
        out["listed"][t] = sorted(chosen)
        out["per_target"][t] = {}
        for metric, col in METRIC_COLUMN.items():
            cand = [(float(rows[(v, t)][col]), fam) for fam, v in chosen.items() if fin(rows[(v, t)].get(col))]
            if not cand:
                out["per_target"][t][metric] = None
                continue
            best = max(x for x, _ in cand)
            tied = {f for x, f in cand if x >= best - COMPARATOR_TIE}
            fam = next(f for f in PUBLISHED_FAMILIES if f in tied)        # §8 order wins a tie (rulings §2.3)
            val = next(x for x, f in cand if f == fam)
            out["per_target"][t][metric] = {"comparator": fam, "variant": chosen[fam], "dev_value": val,
                                            "tied_within_0.002": sorted(tied, key=list(PUBLISHED_FAMILIES).index)}
    return out


def label_cell(c: Cell, p_holm: float | None, m: int, alpha: float = ALPHA, withheld=None) -> tuple[str, str]:
    """(label, reason) for one cell; see the module docstring. ``p_holm`` is None for a non-confirmatory cell and
    ``m`` is the realised family size. ``withheld``: a one-element list that receives the label NAME withheld from a
    label-ineligible cell (addendum_23). The reason never carries a claim text or a positive label's wording."""
    withheld = withheld if withheld is not None else [None]
    if not c.confirmatory:
        return "Descriptive", "not in the confirmatory family fixed at G4; " + MEMLM_DESCRIPTIVE
    if not _finite(c.delta, c.ci_low, c.ci_high):
        return "Not estimable", "no finite paired estimate against the per-target comparator"
    comps = {**c.listed, **c.controls}                  # controls are listed comparators of every cell (F4)
    below = sorted(n for n, ci in comps.items() if ci is not None and _finite(ci[1]) and ci[1] < 0)
    if c.ci_high < 0:
        below = ["the per-target comparator"] + below
    if below:
        return "Below", "paired CI upper bound < 0 against: " + ", ".join(below)
    rejected = p_holm is not None and c.delta > 0 and p_holm <= alpha
    if rejected:
        fails = []
        if set(c.seed_deltas) != set(SEEDS):
            fails.append("per-seed Δ not available for seeds 0, 1 and 2")
        elif not all(_finite(v) and v > 0 for v in c.seed_deltas.values()):
            fails.append("per-seed Δ > 0 for seeds 0, 1 and 2")
        if c.n_region_units < MIN_REGION_UNITS:
            fails.append(f"region-unit CI not evaluable (fewer than {MIN_REGION_UNITS} region units)")
        elif not (_finite(c.region_ci_low) and c.region_ci_low > 0):
            fails.append("region-unit CI lower bound > 0")
        if not c.listed:
            fails.append("no listed comparator supplied")
        not_beaten = sorted(n for n, ci in c.listed.items() if not (ci is not None and _finite(ci[0]) and ci[0] > 0))
        if not_beaten:
            fails.append("paired CI lower bound > 0 against every listed comparator (not beaten: "
                         + ", ".join(not_beaten) + ")")
        bad = sorted(k for k in CONTROLS
                     if not (c.controls.get(k) is not None and _finite(c.controls[k][0]) and c.controls[k][0] > 0))
        if bad:                                         # C-single and C-ens alike (amendment §3.6; F4)
            fails.append("both matched controls beaten (not beaten: " + ", ".join(bad) + ")")
        if c.track == "F-Z" and not (_finite(c.own_ci_low) and c.own_ci_low > 0):
            fails.append("F-Z transfer condition (the candidate's own CI above 0)")
        if not fails and c.route == "sota":             # B4: route voided by the novelty pass
            out = ("SOTA", f"SOTA (M5-F, {c.track}, {c.metric}); {PRIOR_ART_SENTENCE} {claim_suffix()}")
        elif not fails:
            if c.switch_name != SWITCH[c.track]:
                raise ValueError(f"switch CI from {c.switch_name!r}; the signature switch of {c.track} is "
                                 f"{SWITCH[c.track]!r} (review F11)")
            sig = SIGNATURE_YES if (_finite(c.switch_ci_low) and c.switch_ci_low > 0) else SIGNATURE_NO
            if c.candidate == "single":
                name = "First-in-class"
                text = f"First-in-class (M5-F, {c.track}, {c.metric}), SENTINEL-Biota (arm BioSet-MA), single model"
            else:
                name = "First-in-class as ensemble"
                text = f"First-in-class as ensemble (M5-F, {c.track}, {c.metric})"
            out = (name, f"{text}; {sig} {PRIOR_ART_SENTENCE} {claim_suffix()}")
        else:
            out = ("Above, not robust", "; ".join(fails) + "; " + claim_suffix())
    elif c.ci_low <= 0 <= c.ci_high and realised_mde(c, m) > SESOI:
        out = ("Inconclusive (underpowered)", f"CI includes 0; realised Holm-worst MDE {realised_mde(c, m):.4f} "
                                              f"> {SESOI} (m = {m})")
    else:
        out = ("Competitive", "not Holm-rejected")
    if out[0] in POSITIVE and not c.delta > 0:          # never an assert: it must hold under python -O (F11). The
        raise RuntimeError("sign rule violated: a positive label with Δ <= 0")   # sign rule is evaluated FIRST, so an
    if out[0] in POSITIVE and not c.label_eligible:     # unreachable state still raises before any rewrite.
        # addendum_23 (lead ruling of 2026-12-15, row 9cf322dbc3da): a cell the freeze candidate marks
        # label-ineligible carries no label this round, whatever its gates show. The reason carries the ruling's
        # sentence ONLY: no gate findings and no claim text, so no "State of the art" or "First in class" wording,
        # which is exactly what the ruling forbids. The would-be label NAME goes to `withheld_label`, a field no
        # report renders; `target_level` reads `label` only, so it cannot resurface there.
        withheld[0] = out[0]
        out = ("Competitive", "the cell carries no label this round, whatever its gates show: "
                              + (c.label_ineligible_reason or "label-ineligible in the freeze candidate"))
    return out


def label_all(cells: list[Cell], m_fixed: int, alpha: float = ALPHA) -> list[dict]:
    """Labels for every cell. Holm and the row-4 multiplier both use the family fixed at G4 (``m_fixed``). The
    realised count (confirmatory cells with a finite estimate) is reported."""
    padj = family_pvalues(cells, m_fixed)
    m_real = sum(1 for c in cells if c.confirmatory and _finite(c.delta, c.ci_low, c.ci_high))
    out = []
    for i, c in enumerate(cells):
        withheld = [None]
        lab, why = label_cell(c, padj.get(i), int(m_fixed), alpha, withheld)   # R3: the G4-fixed m (amendment §1.2)
        out.append({"track": c.track, "target": c.target, "metric": c.metric, "candidate": c.candidate,
                    "label": lab, "reason": why, "p_one_sided": one_sided_p(c.delta, c.p_two_sided),
                    "p_holm": padj.get(i), "family_size_fixed": int(m_fixed), "family_size_realised": m_real,
                    "label_eligible": bool(c.label_eligible),
                    "withheld_label": withheld[0]})       # addendum_23: the name only, for the record; not rendered
    return out


METRICS = ("pooled_r2", "r2_anomaly")


def target_level(rows: list[dict]) -> dict:
    """(track, target, candidate) -> True if row 1 holds on at least one co-primary metric and the other metric is not
    "Below". Both metrics must be present: a missing row is never a pass (review F5)."""
    by: dict = {}
    for r in rows:
        by.setdefault((r["track"], r["target"], r["candidate"]), {})[r["metric"]] = r["label"]
    out = {}
    for k, labs in by.items():
        if set(labs) != set(METRICS):
            out[k] = False
            continue
        first = [mt for mt in METRICS if labs[mt].startswith("First-in-class") or labs[mt] == "SOTA"]
        out[k] = any(labs[o] != "Below" for mt in first for o in METRICS if o != mt)
    return out


def main() -> int:
    print("bioassess_f_final: the look orchestration is not implemented yet. It arrives in a later code-pin entry, "
          "before the freeze (rulings part 3, P3-1). Refusing to run.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
