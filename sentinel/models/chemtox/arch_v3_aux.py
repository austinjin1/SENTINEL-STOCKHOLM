"""Fold-clean auxiliary rows for the M4 arch-v2 selection — the fix for review finding **C2**.

New module. **Nothing pinned is edited.** ``arch_v2.auxiliary_rows`` (sha256 ``39ecc9cc…`` inside
``arch_v2.py``) and ``arch_v2_guard.load_auxiliary_rows`` (``a19cdadb…``) are both pinned by
``docs/preregistration/chemtox_arch_v2_pins.json`` and are **called**, never modified. This module
adds a further, per-fold subtraction on top of what the guard returns.

What C2 was
-----------
``arch_v2.auxiliary_rows`` builds its hold-out set from the **sealed test blocks only**::

    held_units = set(split.loc[split["block"].isin(("T1_test", "T6b_test")), "holdout_unit"])

and it takes **no fold argument at all**. ``arch_v2_driver.Context.aux`` therefore caches on
``(target, track)`` and reuses one auxiliary set for every selection fold, and
``arch_v2_harness.fit_entry`` concatenates it into ``r3_multitask_stack_gbm``'s design matrix. The
pool-validation folds hold out **train_pool** units, which are not in ``held_units``, so each fold's
held-out chemistry was present in the auxiliary rows of the model being scored on it.

The registry proves it without reading the code: every one of the 32 cells of each T1 fold carries a
byte-identical ``aux_leak_counters`` signature (``admissible_rows`` 121,678 on T1, 45,661 on T6). If
the set had been rebuilt per fold it could not be identical across folds that hold out different
chemistry. :func:`counters_differ_across_folds` turns that into a standing guard.

What this module adds, per fold
-------------------------------
1. every row whose chemistry sits in a unit the fold **genuinely holds out**, derived as
   ``validation units − training units`` rather than asserted (see below);
2. every row sharing a ``(test_cas, latin_name, duration_h)`` cell with a validation row;
3. every row inside the fold's **validation duration band**, where the fold declares one.

**Why the unit cut is derived, not applied blanketly.** The two fold families hold out different
things. T1's four folds are leave-one-unit-group-out: the validation chemistry is unseen, so an
auxiliary row carrying it is a leak. T6's S1/S2/S3 hold out a *duration band* with the chemistry
deliberately **seen** — the pool's own training rows contain those chemicals — so cutting their
chemistry from the auxiliary set would not remove a leak, it would simply starve the arm (measured:
45,661 → 980 rows on S3) and make the re-run a different, handicapped model rather than the same
model on clean data. What leaks on a duration fold is an auxiliary row *in the held-out band*, and
that is cut by rule 3. ``G2xTOP`` holds out both and is cut by both — and it is cut that way because
its validation units really are disjoint from its training units, not because of its name.

Each is counted, and the post-filter assertions re-check all three, so the filter cannot become a
silent no-op the way the original did.

Only ``r3_multitask_stack_gbm`` consumed auxiliary rows in the v2 round. ``r2_aft_gbm`` asks for
``"H2"`` and the guarded H2 reader returns no ``censor_kind``, so the driver handed it ``None`` —
its registry rows record exactly that, and R2 is **not** affected by C2.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from sentinel.models.chemtox import arch_v2 as A
from sentinel.models.chemtox import arch_v2_folds as F

__all__ = ["FoldLeakError", "FoldExclusion", "fold_exclusion", "load_fold_clean_auxiliary",
           "counters_differ_across_folds", "apply_fold_exclusion", "assert_clean", "REPORT_DIR"]

#: Per-fold exclusion reports land here, beside the v2 per-track ones.
REPORT_DIR = Path("/home/bcheng/STOCKHOLM/sentinel_runs/chemtox/arch_v2/aux_exclusions")

_CELL_COLUMNS = ("test_cas", "latin_name", "duration_h")


class FoldLeakError(RuntimeError):
    """A validation fold's chemistry, cell or duration band survived the auxiliary filter."""


class FoldExclusion:
    """What one selection fold must additionally remove from the auxiliary rows.

    ``units`` are ``holdout_unit`` ids of the fold's validation rows; ``cells`` are their
    ``(test_cas, latin_name, duration_h)`` keys as strings; ``band`` is ``(lo, lo_closed, hi,
    hi_closed)`` for a T6 duration fold, or ``None`` on T1 where no duration is held out.
    """

    __slots__ = ("track", "fold", "units", "cells", "band", "n_val_units",
                 "n_units_also_in_training")

    def __init__(self, track: str, fold: str, units: Iterable[int],
                 cells: Iterable[tuple], band: tuple | None):
        self.track = str(track)
        self.fold = str(fold)
        self.units = frozenset(int(u) for u in units)
        self.cells = frozenset(tuple(map(str, c)) for c in cells)
        self.band = band
        self.n_val_units = len(self.units)
        self.n_units_also_in_training = 0

    def __repr__(self) -> str:  # pragma: no cover - diagnostic only
        return (f"FoldExclusion({self.track}/{self.fold}: {len(self.units)} units, "
                f"{len(self.cells)} cells, band={self.band})")

    def as_record(self) -> dict:
        return {"track": self.track, "fold": self.fold,
                "n_units_held_out": len(self.units),
                "n_validation_units": self.n_val_units,
                "n_units_also_in_training": self.n_units_also_in_training,
                "holds_out_chemistry": bool(self.units),
                "n_cells": len(self.cells),
                "band": list(self.band) if self.band else None}


def _in_band(duration: pd.Series, band: tuple) -> np.ndarray:
    lo, lo_closed, hi, hi_closed = band
    d = pd.to_numeric(duration, errors="coerce")
    low = d >= lo if lo_closed else d > lo
    high = d <= hi if hi_closed else d < hi
    return (low & high).fillna(False).to_numpy(dtype=bool)


def fold_exclusion(pool: pd.DataFrame, track: str, fold_name: str) -> FoldExclusion:
    """Derive one fold's exclusion set from the **pool** frame and the pinned fold definitions.

    Label-free: it reads ``holdout_unit``, ``test_cas``, ``latin_name`` and ``duration_h`` only.
    ``arch_v2_folds`` is not pinned but is the module the v2 round ran, so the fold boundaries are
    exactly the ones whose scores are being superseded.
    """
    folds = {f.name: f for f in F.folds_for(track, pool)}
    if fold_name not in folds:
        raise FoldLeakError(f"{track}: unknown fold {fold_name!r}; have {sorted(folds)}")
    fold = folds[fold_name]
    val, train = pool[fold.val], pool[fold.train]
    if not len(val):
        raise FoldLeakError(f"{track}/{fold_name}: the validation side is empty")
    val_units = set(pd.to_numeric(val["holdout_unit"], errors="raise").astype(int))
    train_units = set(pd.to_numeric(train["holdout_unit"], errors="raise").astype(int))
    # Derived, not asserted: only units the fold GENUINELY holds out. On a duration fold the
    # chemistry is seen on both sides, so this is (near) empty and rule 3 does the work.
    units = val_units - train_units
    cells = set(map(tuple, val.loc[:, list(_CELL_COLUMNS)].astype(str).to_numpy()))
    band = None
    if track == "T6":
        if fold_name == f"G{F.T6B_GROUP}xTOP":
            band = F._TOP_BAND          # the combined fold validates on > 72-96 h
        else:
            band = {name: val_band for name, _train, val_band in F.T6_FOLDS}.get(fold_name)
        if band is None:
            raise FoldLeakError(f"T6: no validation band declared for fold {fold_name!r}")
    excl = FoldExclusion(track, fold_name, units, cells, band)
    excl.n_val_units = len(val_units)
    excl.n_units_also_in_training = len(val_units & train_units)
    return excl


def apply_fold_exclusion(aux: pd.DataFrame, excl: FoldExclusion, *,
                         cas_unit: Mapping[str, int]) -> tuple[pd.DataFrame, dict]:
    """Subtract one fold's chemistry, cells and band from ``aux``. Counted and asserted."""
    rep: dict = {"fold_exclusion": excl.as_record()}
    before = len(aux)

    mapped = aux["test_cas"].astype(str).map(cas_unit)
    in_fold_unit = mapped.isin(excl.units).fillna(False).to_numpy(dtype=bool)
    rep["removed_validation_fold_chemistry"] = int(in_fold_unit.sum())
    aux = aux[~in_fold_unit].copy()

    if len(aux):
        key = list(map(tuple, aux.loc[:, list(_CELL_COLUMNS)].astype(str).to_numpy()))
        in_fold_cell = np.fromiter((k in excl.cells for k in key), dtype=bool, count=len(key))
    else:
        in_fold_cell = np.zeros(0, dtype=bool)
    rep["removed_validation_fold_cell"] = int(in_fold_cell.sum())
    aux = aux[~in_fold_cell].copy()

    rep["removed_validation_fold_band"] = 0
    if excl.band is not None and len(aux):
        in_band = _in_band(aux["duration_h"], excl.band)
        rep["removed_validation_fold_band"] = int(in_band.sum())
        aux = aux[~in_band].copy()

    rep["rows_before_fold_filter"] = int(before)
    rep["admissible_rows_fold_clean"] = int(len(aux))
    rep["admissible_chemicals_fold_clean"] = int(aux["test_cas"].nunique()) if len(aux) else 0

    assert_clean(aux, excl, cas_unit)
    return aux, rep


def assert_clean(aux: pd.DataFrame, excl: FoldExclusion, cas_unit: Mapping[str, int]) -> None:
    """Re-check all three exclusions in separate code. Fails closed, so the filter cannot
    silently become a no-op the way the pinned v2 one did."""
    if not len(aux):
        return
    u = aux["test_cas"].astype(str).map(cas_unit)
    if bool(u.isin(excl.units).any()):
        raise FoldLeakError(
            f"{excl.track}/{excl.fold}: validation-fold chemistry survived the filter (C2)")
    k = list(map(tuple, aux.loc[:, list(_CELL_COLUMNS)].astype(str).to_numpy()))
    if any(x in excl.cells for x in k):
        raise FoldLeakError(
            f"{excl.track}/{excl.fold}: a validation-fold cell survived the filter (C2)")
    if excl.band is not None and bool(_in_band(aux["duration_h"], excl.band).any()):
        raise FoldLeakError(
            f"{excl.track}/{excl.fold}: a validation-band row survived the filter (C2)")


def load_fold_clean_auxiliary(target: str, track: str, fold_name: str, pool: pd.DataFrame, *,
                              write_report: bool = True) -> tuple[pd.DataFrame, dict]:
    """The only sanctioned route to **fold-clean** auxiliary rows.

    Calls the pinned guard for the track-level set — so every one of the seven stamped exclusions
    and the guard's own re-checks still apply, unchanged — then subtracts this fold's chemistry,
    cells and duration band on top.
    """
    from sentinel.models.chemtox import arch_v2_guard as G

    aux, rep = G.load_auxiliary_rows(target, track)
    rep = dict(rep)
    rep["fold_clean_by"] = "arch_v3_aux.load_fold_clean_auxiliary"
    rep["c2_fix"] = ("per-fold rebuild; the pinned track-level reader is unchanged and its "
                     "exclusions still apply")

    cluster = pd.read_csv(A.CLUSTER_PATH, dtype={"test_cas": str})
    cas_unit = (cluster.drop_duplicates("test_cas")
                .assign(_k=lambda d: d["test_cas"].astype(str))
                .set_index("_k")["holdout_unit"].astype(int).to_dict())

    excl = fold_exclusion(pool, track, fold_name)
    aux, fold_rep = apply_fold_exclusion(aux, excl, cas_unit=cas_unit)
    rep.update(fold_rep)

    if write_report:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        path = REPORT_DIR / f"aux_{target}_{track}_{fold_name}_foldclean.json"
        path.write_text(json.dumps(rep, indent=1, sort_keys=True, default=str) + "\n")
        rep["fold_report_path"] = str(path)
    return aux, rep


def counters_differ_across_folds(reports: Mapping[str, Mapping]) -> None:
    """The one-line guard that would have failed on cell 2 of the v2 queue.

    ``reports`` maps a fold name to its auxiliary report. Two folds of the same track that hold out
    different chemistry cannot leave the same number of admissible auxiliary rows; if they do, the
    set was built once per track and C2 is back.
    """
    if len(reports) < 2:
        return
    sig = {}
    for fold, rep in reports.items():
        sig.setdefault(int(rep["admissible_rows_fold_clean"]), []).append(fold)
    collisions = {k: v for k, v in sig.items() if len(v) > 1}
    if collisions:
        raise FoldLeakError(
            f"identical fold-clean auxiliary row counts across folds {collisions}: the auxiliary "
            f"set is not being rebuilt per fold (C2 regression)")
