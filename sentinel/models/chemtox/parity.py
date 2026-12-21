"""The mechanical parity gate — **F4**, RE-SPECIFIED after the lead determination of 2026-12-16.

Amendment §3: *"Parity is checked in code, not promised. Per fold, the runner logs the row-count
diff and the column-name diff between the candidate's design and each comparator's, and refuses to
score if any comparator sees fewer rows, a different target construction or a different row cap."*

Why this module was re-specified rather than re-wired
-----------------------------------------------------
Lead determination ``docs/preregistration/chemtox_round3_lead_determination_f4_parity_20261216.md``
(stamp row ``aa9f4ebced91``) re-opened F4 on evidence measured from the live registry, not from the
source:

1. **286 of 286 live gate reports carried ``assert_parity_checked: []``** and six
   target-construction groups of one arm each, so ``len(bound) >= 2`` was never satisfied and the
   pinned authority never ran in production. The test that asserted the call had to execute
   ``plans[1].target_construction = plans[0].target_construction`` to manufacture its own
   precondition.
2. **``plan_arm`` was arm-independent in everything the gate compared.** It called
   ``H.feature_columns_for("xgboost_emb", ...)`` with a *literal*, took ``row_ids`` from whatever
   frame it was handed and ``row_cap`` from its caller, and the production call site handed every
   arm the same frame, block, embedding columns and ``row_cap=None``. The three diffs could not
   populate: the 286 certifications were **vacuous, not false**.
3. **A2, A3 and A4 fit on identical observation counts in all six folds** (61,496 / 50,507 /
   57,743 / 80,125 / 74,392 / 46,595, each three times) **and sat in three singleton groups**,
   because the key was the declared construction *string*. The grouping key was finer than the
   thing it grouped, so the one check that would compare the candidate against its two nearest
   ablations was the one that never fired.

What changed, against clause 15
-------------------------------
* :func:`plan_arm` derives each arm's **realised** row usage — the observations that arm will
  actually consume — by calling **the arm's own construction code** (``LD.intervals_for_mode`` for
  the LADDER modes, ``T2.training_row_mask`` for the comparator). Nothing is restated here, and an
  arm with no declared derivation is **refused**, never given a placeholder.
* The grouping key is that realised usage, so **A2/A3/A4 form one bound group** and the pinned
  ``ARMS.assert_parity`` has something to authorise: their realised observation counts and their
  realised feature columns, derived separately and required to agree.
* :data:`EXPECTED_USAGE_GROUPS` declares which arms *must* share realised usage. If a declared
  co-member drifts, the group no longer dissolves quietly into singletons — **the fold is
  refused**, and the gate asserts afterwards that the pinned authority really did run over every
  declared group present. "Never called" is now a crash, not an empty field.

What parity does and does not bind
----------------------------------
Parity binds the **inputs every arm receives**: the same training rows, the same columns, the same
cap. It does **not** bind the target construction to be identical, because the ablations A0–A4
exist precisely to vary it — A0 drops bound-only observations by design, A1 declines to collapse
cells. Determination §3 ¶6 corrects the third review on exactly this point: *"A0 using a tenth of
the rows is the ablation, not a breach. The gate exists to refuse a different row-id SET, column
set or cap — not different USE of the same set."* So the gate:

* **refuses** if any arm would be *offered* a different row-id set, a different column set or a
  different row cap — that is the failure mode the ruling names;
* **refuses** if two arms declared to share a realised construction do not;
* **records** every arm's realised usage, groups on it, and calls the pinned ``assert_parity``
  over the arms that share one, so a drift inside a group is caught by the pinned authority;
* exempts ``published_form`` arms from the column check only, as ruling §4.3 allows.

The pinned ``assert_parity`` is still the authority for its three fields and is **called**, never
reimplemented — and from the re-specification onwards that sentence is true of the runs as well as
of the code, which is what the determination found it had never been.
"""

from __future__ import annotations

import hashlib
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from sentinel.models.chemtox import arch_v2_arms as ARMS
from sentinel.models.chemtox import arch_v2_harness as H
from sentinel.models.chemtox import ladder_data as LD

__all__ = ["ParityError", "ArmPlan", "ArmUsage", "plan_arm", "parity_gate",
           "TARGET_CONSTRUCTIONS", "EXPECTED_USAGE_GROUPS", "ARM_USAGE", "FEATURE_ENTRY"]


class ParityError(RuntimeError):
    """An arm would receive different inputs from the candidate. The fold is refused."""


#: The harness feature-list entry every parity-bound arm's inputs are drawn from. Every arm's fit
#: calls ``H.feature_columns_for("xgboost_emb", ...)``; the gate asks for the same list **per arm**
#: so that an arm silently given another list is a populated diff rather than an impossibility.
FEATURE_ENTRY = "xgboost_emb"

#: What each arm does to the target. **Declarative and recorded — no longer the grouping key.**
#: Three distinct strings described three arms that demonstrably consume the same rows, which is
#: why the pinned check never had a two-member group to run over (determination §4).
TARGET_CONSTRUCTIONS = {
    "p1_ladder_A3": "interval_tobit",
    "p1_ladder_A2": "interval_hinge",
    "p1_ladder_A4": "interval_tobit_ordering_penalty",
    "p1_ladder_A0": "exact_only_point",
    "p1_ladder_A1": "all_rows_as_points",
    "trident2_reimpl": "uncensored_points_four_heads",
    "mmoe": "acute_point_plus_chronic_point",
}

#: **Arms declared to consume the same realised rows.** A2, A3 and A4 differ only in their loss, so
#: they see the same observations; if two members of a group present on a fold do not agree, the
#: fold is refused and the pinned authority is not asked to bless it.
#:
#: A0 and A1 are deliberately **absent**: their realised usage differs from the candidate's *by
#: design* (A0 drops bound-only observations, A1 does not collapse cells) and parity does not bind
#: target construction. ``trident2_reimpl`` and ``mmoe`` are published-form comparators with their
#: own constructions and are likewise absent.
EXPECTED_USAGE_GROUPS: tuple[tuple[str, ...], ...] = (
    ("p1_ladder_A2", "p1_ladder_A3", "p1_ladder_A4"),
)


def declared_bound_label(arm: str) -> str:
    """Which arms the declaration binds ``arm`` to, as a label.

    Two arms are handed to the pinned authority when they consume the same realised rows **and**
    the declaration binds them to each other. An arm that happens to share another's row usage on
    one fold is not thereby its parity peer: on a fold with no brackets to collapse, A1 ("every row
    as a point") and A3 ("collapse the cells") consume the same observations while A1's design
    still carries the endpoint one-hots its construction adds. Comparing their feature lists would
    refuse a legitimate fold, so the declaration decides who is compared and the realised usage
    decides what they are compared on.
    """
    for group in EXPECTED_USAGE_GROUPS:
        if arm in group:
            return "+".join(group)
    return f"solo:{arm}"


class ArmUsage:
    """What one arm's own construction will consume, derived **without fitting it**.

    ``n_expected`` is the count the arm's own construction reports. The row ids are a *set*, so a
    duplicated ``result_id`` would make the realised count and its fingerprint disagree with the
    construction; that is refused rather than hashed, because the whole gate is an identity claim
    about rows.
    """

    __slots__ = ("row_ids", "columns", "aux_targets", "detail")

    def __init__(self, row_ids: Iterable[str], columns: Sequence[str],
                 aux_targets: Sequence[str] = (), detail: Mapping | None = None,
                 *, n_expected: int | None = None, arm: str = ""):
        self.row_ids = frozenset(map(str, row_ids))
        self.columns = list(columns)
        self.aux_targets = tuple(sorted(str(a) for a in aux_targets))
        self.detail = dict(detail or {})
        if n_expected is not None and len(self.row_ids) != int(n_expected):
            raise ParityError(
                f"{arm or 'arm'}: its construction reports {int(n_expected)} observations but they "
                f"carry {len(self.row_ids)} distinct result_ids. The realised-usage fingerprint "
                f"identifies observations by result_id, so a duplicate makes it unsound and the "
                f"fold is refused rather than certified.")


# ----------------------------------------------------------------- realised-usage derivations
# Each one CALLS the arm's own code. Nothing below restates a construction; a restated predicate is
# how the old gate came to certify a construction no arm actually used.

def _ladder_usage(mode: str) -> Callable[..., ArmUsage]:
    def derive(train: pd.DataFrame, block, *, emb_columns: Sequence[str]) -> ArmUsage:
        iv = LD.intervals_for_mode(train, mode=mode)          # the fit's own construction
        cols = H.feature_columns_for(FEATURE_ENTRY, block, emb_columns=emb_columns)
        if mode == "A1":
            # A1's design carries endpoint one-hots, exactly as prepare_ladder builds them.
            cols = list(cols) + list(H._endpoint_columns([iv.frame]))
        return ArmUsage(
            row_ids=iv.frame["result_id"].astype(str).to_numpy(), columns=cols,
            detail={"mode": mode, "construction": dict(LD.MODE_SWITCHES[mode]),
                    "observations": int(len(iv)),
                    "input_rows": int(iv.report.get("input_rows", len(train))),
                    "censored_fraction": iv.censored_fraction()},
            n_expected=int(len(iv)), arm=f"p1_ladder_{mode}")
    return derive


def _trident2_usage(train: pd.DataFrame, block, *, emb_columns: Sequence[str]) -> ArmUsage:
    from sentinel.models.chemtox import trident2_reimpl as T2   # noqa: PLC0415  (torch is heavy)
    mask = np.asarray(T2.training_row_mask(train), dtype=bool)  # the fit's own row selection
    cols = list(H.feature_columns_for(FEATURE_ENTRY, block, emb_columns=emb_columns))
    return ArmUsage(
        row_ids=train["result_id"].astype(str).to_numpy()[mask],
        columns=cols + list(T2.EXTRA_FEATURES),
        detail={"rows": int(mask.sum()), "input_rows": int(len(train)),
                "selection": "uncensored rows mapping to one of its four heads"},
        n_expected=int(mask.sum()), arm="trident2_reimpl")


def _mmoe_usage(train: pd.DataFrame, block, *, emb_columns: Sequence[str]) -> ArmUsage:
    # fit_mmoe2 designs EVERY offered row and adds an auxiliary chronic frame beside them.
    cols = H.feature_columns_for(FEATURE_ENTRY, block, emb_columns=emb_columns)
    return ArmUsage(row_ids=train["result_id"].astype(str).to_numpy(), columns=cols,
                    aux_targets=("chronic",),
                    detail={"rows": int(len(train)), "input_rows": int(len(train)),
                            "selection": "every offered row"},
                    n_expected=int(len(train)), arm="mmoe")


#: How each arm's **realised** row usage is derived. An arm absent from this table is refused: a
#: default would be the arm-independent placeholder the determination re-opened F4 over.
ARM_USAGE: dict[str, Callable[..., ArmUsage]] = {
    "p1_ladder_A0": _ladder_usage("A0"),
    "p1_ladder_A1": _ladder_usage("A1"),
    "p1_ladder_A2": _ladder_usage("A2"),
    "p1_ladder_A3": _ladder_usage("A3"),
    "p1_ladder_A4": _ladder_usage("A4"),
    "trident2_reimpl": _trident2_usage,
    "mmoe": _mmoe_usage,
}


class ArmPlan:
    """What one arm *will* receive on this fold, and what it will actually use, without fitting.

    ``row_ids`` / ``columns`` / ``row_cap`` are what the runner **offers** the arm and are what the
    refusal checks compare. ``used_row_ids`` / ``realised_columns`` / ``aux_targets`` are what the
    arm's own construction will **consume** and are what the grouping and the pinned authority use.
    """

    __slots__ = ("arm", "row_ids", "columns", "target_construction", "row_cap", "published_form",
                 "n_rows", "used_row_ids", "realised_columns", "aux_targets", "usage_detail")

    def __init__(self, arm: str, row_ids: Iterable[str], columns: Sequence[str],
                 target_construction: str, row_cap: int | None, published_form: bool,
                 usage: ArmUsage | None = None):
        self.arm = str(arm)
        self.row_ids = frozenset(map(str, row_ids))
        self.columns = list(columns)
        self.target_construction = str(target_construction)
        self.row_cap = row_cap
        self.published_form = bool(published_form)
        self.n_rows = len(self.row_ids)
        if usage is None:
            raise ParityError(
                f"{self.arm}: no realised row usage was derived. An ArmPlan without realised usage "
                f"cannot be grouped or parity-checked (determination 2026-12-16, clause 15).")
        self.used_row_ids = usage.row_ids
        self.realised_columns = list(usage.columns)
        self.aux_targets = usage.aux_targets
        self.usage_detail = dict(usage.detail)

    # -- fingerprints -------------------------------------------------------------------
    def row_id_sha256(self) -> str:
        return hashlib.sha256("\n".join(sorted(self.row_ids)).encode()).hexdigest()

    def usage_sha256(self) -> str:
        return hashlib.sha256("\n".join(sorted(self.used_row_ids)).encode()).hexdigest()

    @property
    def n_used(self) -> int:
        return len(self.used_row_ids)

    def usage_key(self) -> str:
        """**The construction key: the arm's realised row usage.**

        Replaces the declared construction *string*, which split A2/A3/A4 into three singleton
        groups although all three provably consume the same observations (determination §4 ¶9-10).
        """
        return f"obs{self.n_used}:{self.usage_sha256()[:16]}"

    def group_key(self) -> str:
        """The key the pinned authority is grouped by: realised usage, within what is declared
        parity-bound. See :func:`declared_bound_label` for why the label is there."""
        return f"{self.usage_key()}@{declared_bound_label(self.arm)}"

    # -- records ------------------------------------------------------------------------
    def as_record(self) -> dict:
        """The record the PINNED ``ARMS.assert_parity`` reads, on **realised** quantities.

        ``n_rows`` used to be the offered row count, identical across arms by construction; it is
        now what the arm will actually fit on, and ``features`` are the arm's own realised columns
        rather than one shared literal list.
        """
        return {"n_rows": self.n_used, "features": self.realised_columns,
                "aux_targets": self.aux_targets, "published_form": self.published_form}

    def summary(self) -> dict:
        return {"arm": self.arm, "n_rows": self.n_rows,
                "row_id_sha256": self.row_id_sha256()[:16],
                "n_columns": len(self.columns),
                "column_sha256": ARMS.feature_fingerprint(self.columns)["feature_sha256"][:16],
                "target_construction": self.target_construction, "row_cap": self.row_cap,
                "realised_rows": self.n_used,
                "realised_row_share": (round(self.n_used / self.n_rows, 4) if self.n_rows else None),
                "realised_row_sha256": self.usage_sha256()[:16],
                "realised_n_columns": len(self.realised_columns),
                "realised_column_sha256":
                    ARMS.feature_fingerprint(self.realised_columns)["feature_sha256"][:16],
                "usage_key": self.usage_key(), "usage_detail": self.usage_detail}


def plan_arm(arm: str, train: pd.DataFrame, block, *, emb_columns: Sequence[str],
             row_cap: int | None = None, published_form: bool = False) -> ArmPlan:
    """Derive an arm's inputs **and its realised row usage**, without fitting it.

    The realised usage comes from the arm's own construction code (clause 15); an arm with no
    declared derivation raises rather than receiving an arm-independent placeholder.
    """
    name = str(arm)
    derive = ARM_USAGE.get(name)
    if derive is None:
        raise ParityError(
            f"{name}: no realised-usage derivation is declared for this arm. The gate refuses to "
            f"certify an arm whose row usage it cannot derive before the fit; add it to "
            f"parity.ARM_USAGE (declared arms: {sorted(ARM_USAGE)}).")
    usage = derive(train, block, emb_columns=emb_columns)
    cols = H.feature_columns_for(FEATURE_ENTRY, block, emb_columns=emb_columns)
    return ArmPlan(arm=name, row_ids=train["result_id"].astype(str).to_numpy(), columns=cols,
                   target_construction=TARGET_CONSTRUCTIONS.get(name, "unknown"),
                   row_cap=row_cap, published_form=published_form, usage=usage)


def parity_gate(fold_name: str, plans: Sequence[ArmPlan], *, candidate: str,
                say=None) -> dict:
    """**Run this before any arm of the fold is fitted.** Raises :class:`ParityError` on mismatch.

    Compares every arm against the candidate on the three things the ruling names — offered row-id
    set, offered input columns, row cap — then checks that every declared
    :data:`EXPECTED_USAGE_GROUPS` member present agrees on its **realised** usage, groups the arms
    by that realised usage, and calls the pinned ``assert_parity`` over each group with at least
    two parity-bound members.
    """
    if not plans:
        raise ParityError(f"{fold_name}: parity gate called with no arms")
    by_arm = {p.arm: p for p in plans}
    if candidate not in by_arm:
        raise ParityError(f"{fold_name}: the candidate {candidate!r} is not among the arms")
    ref = by_arm[candidate]

    diffs: list[str] = []
    for p in plans:
        if p.arm == candidate:
            continue
        if p.row_ids != ref.row_ids:
            missing = len(ref.row_ids - p.row_ids)
            extra = len(p.row_ids - ref.row_ids)
            diffs.append(
                f"{p.arm}: row-id set differs from the candidate — {missing} rows the candidate "
                f"has and it does not, {extra} the other way ({p.n_rows} vs {ref.n_rows})")
        if p.row_cap != ref.row_cap:
            diffs.append(f"{p.arm}: row cap {p.row_cap} against the candidate's {ref.row_cap}")
        if not p.published_form and p.columns != ref.columns:
            a = ARMS.feature_fingerprint(p.columns)["feature_sha256"][:12]
            b = ARMS.feature_fingerprint(ref.columns)["feature_sha256"][:12]
            diffs.append(f"{p.arm}: input columns differ ({a} against the candidate's {b})")

    # ---- the declared realised-usage groups must hold. A member that drifts must REFUSE the fold
    # rather than drop out into a singleton, which would silence the pinned check instead of
    # tripping it (determination §4 ¶10).
    declared_groups: list[tuple[str, ...]] = []
    for group in EXPECTED_USAGE_GROUPS:
        present = tuple(a for a in group if a in by_arm)
        if len(present) < 2:
            continue
        declared_groups.append(present)
        keys = {a: by_arm[a].usage_key() for a in present}
        if len(set(keys.values())) != 1:
            counts = {a: by_arm[a].n_used for a in present}
            diffs.append(
                f"{'/'.join(present)}: declared to consume the SAME realised rows and do not — "
                f"realised observations {counts}, usage keys "
                f"{ {a: k.split(':')[-1] for a, k in keys.items()} }")
    if diffs:
        raise ParityError(
            f"{fold_name}: REFUSING to score — parity violated (A4, amendment §3):\n  "
            + "\n  ".join(diffs))

    # ---- group on REALISED usage, not on the declared construction string, and call the PINNED
    # authority over every group with two or more parity-bound members.
    groups: dict[str, dict] = {}
    for p in plans:
        groups.setdefault(p.group_key(), {})[p.arm] = p.as_record()
    checked = {}
    for key, records in groups.items():
        bound = {n: r for n, r in records.items() if not r["published_form"]}
        if len(bound) >= 2:
            checked[key] = ARMS.assert_parity(records)      # the PINNED authority, called

    # ---- the post-condition the 286 vacuous certifications lacked: every declared group present
    # on this fold must have been handed to the pinned authority. An empty
    # ``assert_parity_checked`` beside a declared group is a defect in THIS module, not a quiet
    # pass, so it raises here instead of being written to the registry.
    for present in declared_groups:
        key = by_arm[present[0]].group_key()
        if key not in checked:
            raise ParityError(
                f"{fold_name}: {'/'.join(present)} are declared parity-bound and share realised "
                f"usage {key}, but the pinned ARMS.assert_parity was not called over them. The "
                f"gate refuses to certify a fold it has not actually checked.")

    out = {"fold": fold_name, "candidate": candidate,
           "arms": [p.summary() for p in plans],
           "row_id_sha256": ref.row_id_sha256(),
           "n_rows": ref.n_rows, "n_columns": len(ref.columns),
           "candidate_realised_rows": ref.n_used,
           "realised_usage_groups": _groups_by(plans, lambda p: p.usage_key()),
           "assert_parity_groups": {k: sorted(v) for k, v in groups.items()},
           "declared_usage_groups_present": [list(g) for g in declared_groups],
           "target_construction_groups": _declared_construction_groups(plans),
           "assert_parity_checked": sorted(checked),
           "assert_parity_results": {k: {kk: vv for kk, vv in v.items() if kk != "features"}
                                     for k, v in checked.items()},
           # An empty ``assert_parity_checked`` must never again be readable as a quiet pass: 286
           # live rows carried one and nothing on the row said why. When the pinned authority runs
           # over nothing, the report says in words that it did and what the reader may conclude.
           "assert_parity_not_run_because": None if checked else (
               f"no realised-usage group on this fold has two parity-bound arms "
               f"({len(plans)} arm(s): {sorted(by_arm)}; published-form: "
               f"{sorted(a for a, p in by_arm.items() if p.published_form)}). The offered row-id "
               f"set, column set and row cap were still compared. **This report is not evidence "
               f"that parity held between arms**, only that this arm's inputs are as recorded."),
           "gate_spec": ("F4 re-specified per the lead determination of 2026-12-16 (stamp "
                         "aa9f4ebced91): the construction key is REALISED row usage; the earlier "
                         "286 reports grouped on the declared construction string and so never "
                         "called the pinned assert_parity")}
    if say is not None:
        say(f"parity OK on {fold_name}: {len(plans)} arms, {ref.n_rows} offered rows, "
            f"row-ids {ref.row_id_sha256()[:12]}, realised-usage groups "
            f"{out['realised_usage_groups']}, pinned assert_parity ran over "
            f"{[sorted(groups[k]) for k in sorted(checked)] or 'no group with 2+ bound arms'}")
    return out


def _groups_by(plans: Sequence[ArmPlan], key) -> dict:
    out: dict[str, list] = {}
    for p in plans:
        out.setdefault(key(p), []).append(p.arm)
    return {k: sorted(v) for k, v in out.items()}


def _declared_construction_groups(plans: Sequence[ArmPlan]) -> dict:
    """The declared target constructions, recorded for the reader. **Not** the grouping key."""
    return _groups_by(plans, lambda p: p.target_construction)
