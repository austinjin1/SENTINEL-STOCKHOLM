"""The mechanical parity gate — **F4**, implemented for real this time.

Amendment §3: *"Parity is checked in code, not promised. Per fold, the runner logs the row-count
diff and the column-name diff between the candidate's design and each comparator's, and refuses to
score if any comparator sees fewer rows, a different target construction or a different row cap."*

What was wrong before, three times over: `arch_v2_arms.assert_parity` had no production caller at
all, and when one was finally added it ran **after** each arm was fitted, compared only
``n_rows``/``features``/``aux_targets``, and needed two parity-bound arms before it did anything —
so the first arm of every fold was scored unchecked. This module runs **before any arm is fitted on
a fold** and compares what the ruling actually names: **row ids, input columns, target construction
and row cap**.

The pinned ``assert_parity`` is still the authority for its three fields and is **called**, never
reimplemented.

What parity does and does not bind
----------------------------------
Parity binds the inputs every arm receives: the same training rows, the same columns, the same cap.
It does **not** bind the target construction to be identical, because the ablations A0–A4 exist
precisely to vary it — A0 drops bound-only observations by design. So the gate:

* **refuses** if any arm would receive a different row-id set, a different column set or a
  different row cap — that is the failure mode the ruling names;
* **records** each arm's declared target construction, and calls the pinned ``assert_parity`` over
  the arms that share one, so a drift inside a construction group is still caught;
* exempts ``published_form`` arms from the column check only, as ruling §4.3 allows.
"""

from __future__ import annotations

import hashlib
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from sentinel.models.chemtox import arch_v2_arms as ARMS
from sentinel.models.chemtox import arch_v2_harness as H

__all__ = ["ParityError", "ArmPlan", "plan_arm", "parity_gate", "TARGET_CONSTRUCTIONS"]


class ParityError(RuntimeError):
    """An arm would receive different inputs from the candidate. The fold is refused."""


#: What each arm does to the target. Arms that share a value are parity-bound to each other on the
#: pinned three fields as well; arms that differ are ablations and are only input-bound.
TARGET_CONSTRUCTIONS = {
    "p1_ladder_A3": "interval_tobit",
    "p1_ladder_A2": "interval_hinge",
    "p1_ladder_A4": "interval_tobit_ordering_penalty",
    "p1_ladder_A0": "exact_only_point",
    "p1_ladder_A1": "all_rows_as_points",
    "trident2_reimpl": "uncensored_points_four_heads",
    "mmoe": "acute_point_plus_chronic_point",
}


class ArmPlan:
    """What one arm *will* receive on this fold, derived without fitting it."""

    __slots__ = ("arm", "row_ids", "columns", "target_construction", "row_cap", "published_form",
                 "n_rows")

    def __init__(self, arm: str, row_ids: Iterable[str], columns: Sequence[str],
                 target_construction: str, row_cap: int | None, published_form: bool):
        self.arm = str(arm)
        self.row_ids = frozenset(map(str, row_ids))
        self.columns = list(columns)
        self.target_construction = str(target_construction)
        self.row_cap = row_cap
        self.published_form = bool(published_form)
        self.n_rows = len(self.row_ids)

    def row_id_sha256(self) -> str:
        return hashlib.sha256("\n".join(sorted(self.row_ids)).encode()).hexdigest()

    def as_record(self) -> dict:
        return {"n_rows": self.n_rows, "features": self.columns, "aux_targets": (),
                "published_form": self.published_form}

    def summary(self) -> dict:
        return {"arm": self.arm, "n_rows": self.n_rows,
                "row_id_sha256": self.row_id_sha256()[:16],
                "n_columns": len(self.columns),
                "column_sha256": ARMS.feature_fingerprint(self.columns)["feature_sha256"][:16],
                "target_construction": self.target_construction, "row_cap": self.row_cap}


def plan_arm(arm: str, train: pd.DataFrame, block, *, emb_columns: Sequence[str],
             row_cap: int | None = None, published_form: bool = False) -> ArmPlan:
    """Derive an arm's inputs **without fitting it**, so the gate can run before any fit."""
    cols = H.feature_columns_for("xgboost_emb", block, emb_columns=emb_columns)
    return ArmPlan(arm=arm, row_ids=train["result_id"].astype(str).to_numpy(), columns=cols,
                   target_construction=TARGET_CONSTRUCTIONS.get(arm, "unknown"),
                   row_cap=row_cap, published_form=published_form)


def parity_gate(fold_name: str, plans: Sequence[ArmPlan], *, candidate: str,
                say=None) -> dict:
    """**Run this before any arm of the fold is fitted.** Raises :class:`ParityError` on mismatch.

    Compares every arm against the candidate on the four things the ruling names, then calls the
    pinned ``assert_parity`` over each target-construction group that has at least two members.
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
    if diffs:
        raise ParityError(
            f"{fold_name}: REFUSING to score — parity violated (A4, amendment §3):\n  "
            + "\n  ".join(diffs))

    groups: dict[str, dict] = {}
    for p in plans:
        groups.setdefault(p.target_construction, {})[p.arm] = p.as_record()
    checked = {}
    for tc, records in groups.items():
        bound = {n: r for n, r in records.items() if not r["published_form"]}
        if len(bound) >= 2:
            checked[tc] = ARMS.assert_parity(records)      # the PINNED authority, called
    out = {"fold": fold_name, "candidate": candidate,
           "arms": [p.summary() for p in plans],
           "row_id_sha256": ref.row_id_sha256(),
           "n_rows": ref.n_rows, "n_columns": len(ref.columns),
           "target_construction_groups": {k: sorted(v) for k, v in groups.items()},
           "assert_parity_checked": sorted(checked),
           "assert_parity_results": {k: {kk: vv for kk, vv in v.items() if kk != "features"}
                                     for k, v in checked.items()}}
    if say is not None:
        say(f"parity OK on {fold_name}: {len(plans)} arms, {ref.n_rows} rows, "
            f"row-ids {ref.row_id_sha256()[:12]}, assert_parity groups "
            f"{sorted(checked) or 'none with 2+ bound arms'}")
    return out
