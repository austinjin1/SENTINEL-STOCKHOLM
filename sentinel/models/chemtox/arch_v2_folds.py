"""Selection folds for the M4 arch-v2 tracks T1 and T6 (amendment §7.1), built from STRUCTURE only.

New module, no project row read. Every function takes a frame the caller already obtained through
``arch_v2_guard.load_training_pool()`` (or a synthetic frame in the tests) and uses only the
label-free split columns ``holdout_unit`` and ``duration_h``. No target column is ever touched.

Governing text in precedence order: ``chemtox_arch_v2_lead_rulings.md`` (sha256 ``553be413…``),
the guard rulings, addendum 01 rev 1, the stamped amendment §7.1 and §3.5.

The declared structure, which the tests assert
---------------------------------------------
* **T1 — 4 folds, leave-one-unit-group-out.** The pool's hold-out units are partitioned into
  :data:`T1_GROUPS` groups of near-equal row count by **greedy largest-first** assignment: units
  are sorted by row count, largest first, and each unit goes to the group with the smallest running
  row total. The split seed :data:`SEED` (``20261110``, amendment §2.3) breaks every tie — the
  order among units of equal size and the order among groups of equal total — by a seeded
  permutation, so the partition is deterministic under the seed and changes under another seed.
  Fold *k* validates on group *k* and trains on the other three.
* **T6 — 3 duration-band hold-out folds inside the pool** (:data:`T6_FOLDS`): S1 trains 24–72 h
  and validates > 72–96 h; S2 trains 48–96 h and validates 24–< 36 h; S3 trains 24–48 h and
  validates > 48–96 h. Every bound is applied exactly as written: closed where the amendment says
  "24–72", open where it says "> 72" or "< 36". Rows in neither range of a fold (S2's 36–< 48 h)
  belong to neither side of that fold; the counts are reported.
* **T6b — one combined fold**: validation rows are those in **one** T1 unit group **and** in the
  pool's top band (> 72–96 h); training rows are those in **no** such group **and** at 24–72 h, so
  neither the chemistry nor the duration of a validation row is seen in training, which mirrors
  how ``T6b_test`` is built. The group is :data:`T6B_GROUP` (``SEED % T1_GROUPS`` = 2), fixed here
  before any fold score exists; a different choice is a change to this file. **Lead ruling
  2026-11-14 (the protocol was silent; ruled before any number existed): the combined fold does
  NOT enter the T6 selection mean; it is scored and reported separately as an interaction cell.**

Nothing here is tuned to a label: every input is a unit id or a duration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from sentinel.models.chemtox import arch_v2 as A

__all__ = ["FoldError", "SEED", "T1_GROUPS", "T6_FOLDS", "T6B_GROUP", "Fold", "unit_groups",
           "t1_folds", "t6_folds", "t6b_fold", "folds_for", "fold_report"]


class FoldError(ValueError):
    """A declared fold structure was violated by the frame or by the builder."""


SEED = A.SPLIT_SEED                      #: 20261110, unchanged from the split
T1_GROUPS = 4
T6B_GROUP = SEED % T1_GROUPS            #: = 2; the T1 group held out together with the top band

#: (name, train_lo, train_lo_closed, train_hi, train_hi_closed, val_lo, val_lo_closed, val_hi,
#:  val_hi_closed) — bounds in hours, exactly as amendment §7.1 writes them.
T6_FOLDS = (
    ("S1", (24.0, True, 72.0, True), (72.0, False, 96.0, True)),     # train 24-72, val >72-96
    ("S2", (48.0, True, 96.0, True), (24.0, True, 36.0, False)),     # train 48-96, val 24-<36
    ("S3", (24.0, True, 48.0, True), (48.0, False, 96.0, True)),     # train 24-48, val >48-96
)

_TOP_BAND = (72.0, False, 96.0, True)      #: the pool's top band, > 72-96 h (S1's validation band)
_LOW_RANGE = (24.0, True, 72.0, True)      #: 24-72 h (S1's training range)


@dataclass(frozen=True)
class Fold:
    """One selection fold: boolean masks over the frame's rows, plus its declared definition."""

    track: str
    name: str
    train: np.ndarray
    val: np.ndarray
    definition: str

    def counts(self, frame: pd.DataFrame) -> dict:
        tr, va = frame[self.train], frame[self.val]
        return {"track": self.track, "fold": self.name, "definition": self.definition,
                "train_rows": int(len(tr)), "val_rows": int(len(va)),
                "neither_rows": int(len(frame) - len(tr) - len(va)),
                "train_units": int(tr["holdout_unit"].nunique()),
                "val_units": int(va["holdout_unit"].nunique()),
                "train_duration_h": [float(tr["duration_h"].min()), float(tr["duration_h"].max())]
                if len(tr) else None,
                "val_duration_h": [float(va["duration_h"].min()), float(va["duration_h"].max())]
                if len(va) else None}


# ------------------------------------------------------------------------------------ helpers

def _require(frame: pd.DataFrame, cols: Sequence[str]) -> None:
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise FoldError(f"the frame lacks the split column(s) {missing}; folds are built from "
                        f"structure only and need them")
    if len(frame) == 0:
        raise FoldError("empty frame")
    if "log10_conc_mol_L" in cols:                                   # pragma: no cover
        raise FoldError("a fold builder must never be given the target")


def _in_range(d: np.ndarray, rng: tuple[float, bool, float, bool]) -> np.ndarray:
    lo, lo_closed, hi, hi_closed = rng
    left = (d >= lo) if lo_closed else (d > lo)
    right = (d <= hi) if hi_closed else (d < hi)
    return left & right


def _range_text(rng: tuple[float, bool, float, bool]) -> str:
    lo, lo_closed, hi, hi_closed = rng
    return f"{'[' if lo_closed else '('}{lo:g}, {hi:g}{']' if hi_closed else ')'} h"


def _check_fold(frame: pd.DataFrame, fold: Fold) -> Fold:
    n = len(frame)
    if fold.train.shape != (n,) or fold.val.shape != (n,):
        raise FoldError(f"{fold.track}/{fold.name}: mask length differs from the frame")
    if (fold.train & fold.val).any():
        raise FoldError(f"{fold.track}/{fold.name}: a row is in both train and validation")
    if not fold.train.any() or not fold.val.any():
        raise FoldError(f"{fold.track}/{fold.name}: an empty side")
    return fold


# ------------------------------------------------------------------------------- T1 groups

def unit_groups(frame: pd.DataFrame, *, n_groups: int = T1_GROUPS, seed: int = SEED) -> pd.Series:
    """Greedy largest-first partition of the hold-out units into ``n_groups`` of near-equal rows.

    Returns a Series ``holdout_unit -> group`` (0-based). Deterministic under ``seed``; the seed
    only breaks ties (equal unit sizes, equal running totals), so the greedy property — every unit
    went to a group whose running total was minimal at that moment — holds whatever the seed.
    """
    _require(frame, ["holdout_unit"])
    if n_groups < 2:
        raise FoldError("n_groups must be at least 2")
    sizes = frame.groupby("holdout_unit").size()
    if len(sizes) < n_groups:
        raise FoldError(f"only {len(sizes)} units for {n_groups} groups")
    rng = np.random.default_rng(seed)
    units = sizes.index.to_numpy()
    counts = sizes.to_numpy()
    perm = rng.permutation(len(units))                       # seeded tie order among equal sizes
    order = perm[np.argsort(-counts[perm], kind="stable")]    # largest first; ties keep perm order
    totals = np.zeros(n_groups, dtype=np.int64)
    group_tiebreak = rng.permutation(n_groups)               # seeded order among equal totals
    assignment: dict = {}
    for i in order:
        m = totals.min()
        candidates = np.flatnonzero(totals == m)
        # lowest seeded rank among the groups tied at the minimum
        g = int(candidates[np.argmin(group_tiebreak[candidates])])
        assignment[units[i]] = g
        totals[g] += int(counts[i])
    out = pd.Series(assignment, name="group").sort_index()
    out.index.name = "holdout_unit"
    out.attrs["group_rows"] = totals.tolist()
    out.attrs["seed"] = seed
    out.attrs["processing_order"] = [units[i] for i in order]   # so a test can replay the rule
    return out


def t1_folds(frame: pd.DataFrame, *, groups: pd.Series | None = None) -> list[Fold]:
    """The four T1 leave-one-unit-group-out folds. Fold *k* validates on group *k*."""
    _require(frame, ["holdout_unit"])
    g = groups if groups is not None else unit_groups(frame)
    row_group = frame["holdout_unit"].map(g)
    if row_group.isna().any():
        raise FoldError("a pool row's hold-out unit has no group")
    row_group = row_group.to_numpy()
    n_groups = int(g.max()) + 1
    out = []
    for k in range(n_groups):
        val = row_group == k
        out.append(_check_fold(frame, Fold(
            "T1", f"G{k}", ~val, val,
            f"leave-one-unit-group-out: validate on unit group {k} of {n_groups} "
            f"(greedy largest-first, seed {SEED})")))
    # every row validates exactly once
    if int(np.sum([f.val for f in out], axis=0).max()) != 1 or \
            int(np.sum([f.val for f in out], axis=0).min()) != 1:
        raise FoldError("T1: a row validates zero or more than one time")
    return out


# --------------------------------------------------------------------------------- T6 folds

def t6_folds(frame: pd.DataFrame) -> list[Fold]:
    """The three duration-band hold-out folds of §7.1, with the bounds applied exactly as written."""
    _require(frame, ["duration_h"])
    d = pd.to_numeric(frame["duration_h"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(d).all():
        raise FoldError("T6: a pool row has no duration")
    lo, hi = A.DURATION_WINDOW
    if (d < lo).any() or (d > hi).any():
        raise FoldError(f"T6: a pool row lies outside the {lo:g}-{hi:g} h window")
    out = []
    for name, tr, va in T6_FOLDS:
        out.append(_check_fold(frame, Fold(
            "T6", name, _in_range(d, tr), _in_range(d, va),
            f"train {_range_text(tr)}, validate {_range_text(va)}")))
    return out


def t6b_fold(frame: pd.DataFrame, *, groups: pd.Series | None = None,
             group: int = T6B_GROUP) -> Fold:
    """The combined T6b fold: validate on (unit group ``group``) AND (top band); train on
    (any other group) AND (24-72 h)."""
    _require(frame, ["holdout_unit", "duration_h"])
    g = groups if groups is not None else unit_groups(frame)
    row_group = frame["holdout_unit"].map(g)
    if row_group.isna().any():
        raise FoldError("a pool row's hold-out unit has no group")
    in_group = row_group.to_numpy() == group
    d = pd.to_numeric(frame["duration_h"], errors="coerce").to_numpy(dtype=float)
    top = _in_range(d, _TOP_BAND)
    low = _in_range(d, _LOW_RANGE)
    return _check_fold(frame, Fold(
        "T6b", f"G{group}xTOP", (~in_group) & low, in_group & top,
        f"validate on unit group {group} AND {_range_text(_TOP_BAND)}; train on the other groups "
        f"AND {_range_text(_LOW_RANGE)}"))


def folds_for(track: str, frame: pd.DataFrame) -> list[Fold]:
    """Every selection fold of one track: ``T1`` (4), ``T6`` (3 + the combined T6b fold)."""
    if track == "T1":
        return t1_folds(frame)
    if track == "T6":
        g = unit_groups(frame)
        return [*t6_folds(frame), t6b_fold(frame, groups=g)]
    raise FoldError(f"track must be 'T1' or 'T6', got {track!r}")


def fold_report(frame: pd.DataFrame) -> dict:
    """Counts only — rows, units and duration ranges per fold — for the run log and the write-up."""
    g = unit_groups(frame)
    return {"seed": SEED, "t1_groups": T1_GROUPS, "t6b_group": T6B_GROUP,
            "pool_rows": int(len(frame)), "pool_units": int(frame["holdout_unit"].nunique()),
            "group_rows": list(g.attrs["group_rows"]),
            "group_units": g.value_counts().sort_index().tolist(),
            "T1": [f.counts(frame) for f in t1_folds(frame, groups=g)],
            "T6": [f.counts(frame) for f in t6_folds(frame)],
            "T6b": t6b_fold(frame, groups=g).counts(frame)}
