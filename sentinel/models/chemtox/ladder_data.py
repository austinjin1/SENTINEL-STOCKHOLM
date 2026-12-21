"""P1 ChemTox-LADDER: the interval target construction, the training sides, and S3 isolation.

New module. Nothing pinned is edited: ``round3.py`` is pinned by addendum 01 and is **imported**
for the universe, the unit assignment and the constants.

The construction (amendment §1) — what the endpoints actually mean
-----------------------------------------------------------------
ECOTOX's chronic endpoints are not point measurements of one quantity. Read literally:

* ``NOEC``/``NOEL`` — the highest concentration at which **no** effect was observed, so the latent
  effect threshold ``theta`` lies **above** it: a **lower** bound.
* ``LOEC``/``LOEL`` — the lowest concentration at which an effect **was** observed, so ``theta``
  lies **at or below** it: an **upper** bound.
* ``MATC`` — the geometric mean of a NOEC and a LOEC, i.e. a point estimate of ``theta`` itself.
* ``EC10`` — a fitted 10 % effect concentration. It is *not* ordered against LOEC by definition, so
  it gets its own free offset and is never forced into the chain (amendment §1).
* ``LC50``/``EC50`` — acute. Related to ``theta`` through a **non-negative** acute-to-chronic
  offset, which is what makes chronic <= acute hold by construction.

So a cell that carries both a NOEC and a LOEC gives **one two-sided interval** ``(lo, hi]`` on one
latent, not two point targets. :func:`build_intervals` collapses such a cell into a single
observation. That is the whole of P1's novelty, and it is why the censoring rate is ~68 % of rows
rather than the 6.1 % the explicit ``>``/``<`` qualifiers give.

Censoring codes
---------------
``kind`` is one of:

==========  ===========================================================================
``exact``   ``lo == hi``; a Gaussian density term
``lower``   ``theta > lo``, ``hi = +inf``; a log-survival term
``upper``   ``theta <= hi``, ``lo = -inf``; a log-CDF term
``both``    ``lo < theta <= hi``; a log difference of CDFs
==========  ===========================================================================

Ablation A0 keeps only ``exact`` rows, which is what every published ECOTOX-derived model does.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from sentinel.models.chemtox import round3 as R3

__all__ = ["LadderDataError", "TARGET", "LOWER_BOUND_ENDPOINTS", "UPPER_BOUND_ENDPOINTS",
           "EXACT_CHRONIC_ENDPOINTS", "ACUTE_ENDPOINTS", "CELL_KEYS", "Intervals",
           "build_intervals", "as_point_targets", "training_side", "assert_track_isolation",
           "block_ids", "round3_universe", "drop_block_rows", "BLOCK_PATHS",
           "exact_mask", "POINT_ENDPOINTS", "CELL_KEYS_SUPERSEDED", "matc_bracket_report",
           "MODE_SWITCHES", "intervals_for_mode"]

TARGET = "log10_conc_mol_L"

LOWER_BOUND_ENDPOINTS = ("NOEC", "NOEL")        # theta is ABOVE the reported value
UPPER_BOUND_ENDPOINTS = ("LOEC", "LOEL")        # theta is AT OR BELOW it
EXACT_CHRONIC_ENDPOINTS = ("MATC", "EC10")      # point estimates of theta (EC10 with a free offset)
ACUTE_ENDPOINTS = ("LC50", "EC50")

#: **One latent per ONE MEASURED RESPONSE IN ONE EXPERIMENT** (re-issue 01 §2, stamped).
#:
#: A NOEC and a LOEC bracket one latent threshold only if they come from one dose-response series.
#: ``test_id`` is ECOTOX's identifier for a single test - one chemical, one species, one
#: laboratory, one setup - and it is the component that matters: the old four-component key below
#: pooled ACROSS STUDIES, taking the largest NOEC from any laboratory and the smallest LOEC from
#: any other, which made study-to-study disagreement look like an inconsistent bracket and put
#: 56-61 % of nominal brackets in that bin. ``effect_norm`` and ``measurement_norm`` keep the
#: response the same quantity, ``duration_h`` matters because the threshold is duration-dependent
#: (that is what the duration law models), and ``conc1_type_norm`` keeps both numbers on one
#: concentration basis.
CELL_KEYS = ("test_id", "effect_norm", "measurement_norm", "duration_h", "conc1_type_norm")

#: The superseded key, kept only so the regression test can show the rates it produced.
CELL_KEYS_SUPERSEDED = ("test_cas", "latin_name", "duration_h", "effect_norm")

#: Columns the cell key needs that ``round3.build_universe`` (pinned) does not load.
CELL_KEY_EXTRA_COLUMNS = ("test_id", "measurement_norm", "conc1_type_norm")


class LadderDataError(ValueError):
    """A declared rule about the interval construction or track isolation was violated."""


@dataclass
class Intervals:
    """One row per latent observation, after cells are collapsed."""

    frame: pd.DataFrame          # the representative row of each observation (features live here)
    lo: np.ndarray               # -inf where there is no lower bound
    hi: np.ndarray               # +inf where there is no upper bound
    kind: np.ndarray             # exact | lower | upper | both
    family: np.ndarray           # "acute" | "chronic"
    endpoint: np.ndarray         # the endpoint that produced an exact value, else ""
    report: dict

    def __len__(self) -> int:
        return len(self.frame)

    def censored_fraction(self) -> float:
        return float(np.mean(self.kind != "exact")) if len(self.kind) else 0.0


#: The endpoint types that are POINT estimates of the latent threshold (re-issue 02 §2).
POINT_ENDPOINTS = ("LC50", "EC50", "EC10", "MATC")


def exact_mask(frame: pd.DataFrame) -> np.ndarray:
    """**The single definition of "exact"**, used by the block draw and the R5 statistic alike.

    Exact iff **both**:

    1. the concentration qualifier is **``=``** — not ``>``, not ``<`` and **not ``~``**; and
    2. the endpoint type is a point estimate: :data:`POINT_ENDPOINTS`.

    The earlier version tested only ``~censored``, which let ``censor_kind == "approximate"`` rows
    through: 592 universe rows, 17 of them in T7x and 19 in T8x, which re-issue 02 §2 excludes by
    its own words. Those rows broke the equal-k basis of the exact MDE, so the mask is now exactly
    the stamped definition and both callers share it (re-review).
    """
    ep = frame["endpoint_norm"].astype(str)
    kind = frame["censor_kind"].astype("string").fillna("").str.strip().str.lower()
    qualifier_is_equals = kind.isin(["", "=", "eq", "equals"]).to_numpy()
    cens = frame["censored"].astype(bool).to_numpy()
    return ep.isin(POINT_ENDPOINTS).to_numpy() & qualifier_is_equals & ~cens


def _numeric(s: pd.Series) -> np.ndarray:
    return pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)


def build_intervals(frame: pd.DataFrame, *, collapse_cells: bool = True,
                    exact_only: bool = False) -> Intervals:
    """Turn ECOTOX rows into interval observations of one latent per cell.

    ``collapse_cells=False`` and ``exact_only=True`` are the ablation switches:

    * **A3 (the candidate)**: ``collapse_cells=True, exact_only=False``.
    * **A0 drop-censored**: ``exact_only=True`` — bound-only observations are discarded, the status
      quo of every published ECOTOX model.
    * **A1 point targets**: ``collapse_cells=False, exact_only=False`` with the caller then reading
      every reported value as exact; see :func:`as_point_targets`.
    """
    need = set(CELL_KEYS) | {TARGET, "endpoint_norm", "censored", "censor_kind"}
    missing = need - set(frame.columns)
    if missing:
        raise LadderDataError(
            f"build_intervals needs columns {sorted(missing)}. The cell key is the stamped "
            f"five-component one ({', '.join(CELL_KEYS)}); a frame without test_id, "
            f"measurement_norm or conc1_type_norm cannot form a same-test bracket and is refused "
            f"rather than silently falling back to the superseded key (re-review F2).")

    f = frame.copy()
    f["_v"] = _numeric(f[TARGET])
    if not np.isfinite(f["_v"]).all():
        raise LadderDataError(f"{int((~np.isfinite(f['_v'])).sum())} rows have no finite target")
    ep = f["endpoint_norm"].astype("string").fillna("")
    f["_family"] = np.where(ep.isin(ACUTE_ENDPOINTS), "acute", "chronic")

    ck = f["censor_kind"].astype("string").fillna("").str.lower()
    is_cens = f["censored"].astype(bool).to_numpy()
    qual_lower = is_cens & ck.isin(["right", "gt", ">"]).to_numpy()   # value is a LOWER bound
    qual_upper = is_cens & ck.isin(["left", "lt", "<"]).to_numpy()    # value is an UPPER bound
    if int((is_cens & ~(qual_lower | qual_upper)).sum()):
        n = int((is_cens & ~(qual_lower | qual_upper)).sum())
        raise LadderDataError(f"{n} censored rows have an unknown censor_kind; refusing to guess")

    # per-row semantics before any collapsing
    lo = np.full(len(f), -np.inf)
    hi = np.full(len(f), np.inf)
    kind = np.array(["exact"] * len(f), dtype=object)
    v = f["_v"].to_numpy()
    is_lower_ep = ep.isin(LOWER_BOUND_ENDPOINTS).to_numpy()
    is_upper_ep = ep.isin(UPPER_BOUND_ENDPOINTS).to_numpy()

    exact_mask = ~(is_lower_ep | is_upper_ep | qual_lower | qual_upper)
    lo[exact_mask] = v[exact_mask]
    hi[exact_mask] = v[exact_mask]
    # endpoint semantics
    m = is_lower_ep & ~qual_upper
    lo[m], kind[m] = v[m], "lower"
    m = is_upper_ep & ~qual_lower
    hi[m], kind[m] = v[m], "upper"
    # explicit qualifiers override/compose with the endpoint semantics
    m = qual_lower
    lo[m], kind[m] = np.maximum(lo[m], v[m]), "lower"
    hi[qual_lower] = np.inf
    m = qual_upper
    hi[m], kind[m] = np.minimum(hi[m], v[m]), "upper"
    lo[qual_upper] = -np.inf

    f["_lo"], f["_hi"], f["_kind"] = lo, hi, kind
    f["_endpoint_exact"] = np.where(kind == "exact", ep.to_numpy(), "")

    rep: dict = {"input_rows": int(len(f)),
                 "rows_by_kind": {k: int((kind == k).sum()) for k in
                                  ("exact", "lower", "upper")},
                 "explicit_qualifier_rows": int(is_cens.sum())}

    if not collapse_cells:
        out = f
        rep["collapsed"] = False
    else:
        out = _collapse(f, rep)
        rep["collapsed"] = True
        # ---- F3: tie MATC to its own cell's bracket (amendment §1's within-cell ordering).
        # A MATC is BY DEFINITION the geometric mean of that cell's NOEC and LOEC, so it is not
        # independent information: it is a function of the bracket. Intersecting a point with an
        # interval is trivially the point, so the constraint has to decide WHICH observation
        # survives, and that is what makes NOEC <= MATC <= LOEC hold by construction:
        #   * MATC inside its bracket  -> keep the MATC (a point is strictly more informative) and
        #     drop the bracket row as redundant, so the surviving observation satisfies the
        #     ordering;
        #   * MATC outside its bracket -> the bracket wins, because it is two direct experimental
        #     bounds while the MATC is a derived summary. The MATC is dropped and COUNTED, never
        #     moved.
        mr = matc_bracket_report(frame)
        rep["matc_bracket"] = {k: v for k, v in mr.items()
                               if k not in ("lo_by_cell", "hi_by_cell")}
        if mr["matc_rows"]:
            key = [out[c].astype(str) for c in CELL_KEYS]
            cells = key[0].str.cat([k for k in key[1:]], sep="|").to_numpy()
            ep_out = out["endpoint_norm"].astype(str).to_numpy()
            kinds = out["_kind"].to_numpy(dtype=object)
            drop = np.zeros(len(out), dtype=bool)
            n_sup, n_dropped = 0, 0
            for i in np.flatnonzero(ep_out == "MATC"):
                c = cells[i]
                a = float(mr["lo_by_cell"].get(c, np.nan))
                b = float(mr["hi_by_cell"].get(c, np.nan))
                if not (np.isfinite(a) and np.isfinite(b) and a < b):
                    continue                                  # no usable bracket in this cell
                inside = a < out["_lo"].to_numpy(dtype=float)[i] <= b
                bracket_rows = np.flatnonzero((cells == c) & (kinds == "both"))
                if inside:
                    drop[bracket_rows] = True                 # redundant, weaker than the point
                    n_sup += 1
                else:
                    drop[i] = True                            # inconsistent derived summary
                    n_dropped += 1
            if drop.any():
                out = out[~drop].copy()
            rep["matc_superseded_its_bracket"] = n_sup
            rep["matc_dropped_outside_bracket"] = n_dropped
            # the invariant, asserted: every surviving MATC lies inside its cell's bracket
            key = [out[c].astype(str) for c in CELL_KEYS]
            cells2 = key[0].str.cat([k for k in key[1:]], sep="|").to_numpy()
            ep2 = out["endpoint_norm"].astype(str).to_numpy()
            lo2 = out["_lo"].to_numpy(dtype=float)
            for i in np.flatnonzero(ep2 == "MATC"):
                a = float(mr["lo_by_cell"].get(cells2[i], np.nan))
                b = float(mr["hi_by_cell"].get(cells2[i], np.nan))
                if np.isfinite(a) and np.isfinite(b) and a < b and not (a < lo2[i] <= b):
                    raise LadderDataError(
                        f"a surviving MATC at {lo2[i]} lies outside its cell's bracket ({a}, {b}]")

    if exact_only:
        before = len(out)
        out = out[out["_kind"] == "exact"].copy()
        rep["dropped_as_bound_only_A0"] = int(before - len(out))

    rep["observations"] = int(len(out))
    rep["observations_by_kind"] = {k: int((out["_kind"] == k).sum())
                                   for k in ("exact", "lower", "upper", "both")}
    rep["censored_fraction"] = (round(float((out["_kind"] != "exact").mean()), 4)
                                if len(out) else 0.0)
    return Intervals(frame=out.drop(columns=["_v"], errors="ignore"),
                     lo=out["_lo"].to_numpy(dtype=float), hi=out["_hi"].to_numpy(dtype=float),
                     kind=out["_kind"].to_numpy(dtype=object),
                     family=out["_family"].to_numpy(dtype=object),
                     endpoint=out["_endpoint_exact"].to_numpy(dtype=object), report=rep)


def _collapse(f: pd.DataFrame, rep: dict) -> pd.DataFrame:
    """Collapse each cell's bound-only rows into ONE interval observation of its latent.

    Exact observations are kept as their own rows (a MATC and an EC10 in the same cell are two
    estimates of two different quantities). The bound-only rows of a cell are merged: the tightest
    lower bound (the largest NOEC) and the tightest upper bound (the smallest LOEC).
    """
    key = [f[c].astype(str) for c in CELL_KEYS]
    f = f.assign(_cell=key[0].str.cat([k for k in key[1:]], sep="|"))
    exact = f[f["_kind"] == "exact"].copy()
    bounds = f[f["_kind"] != "exact"].copy()
    rep["cells_with_bounds"] = int(bounds["_cell"].nunique()) if len(bounds) else 0
    rep["bound_rows_merged"] = int(len(bounds))

    if not len(bounds):
        rep["two_sided_cells"] = 0
        exact["_n_rows_merged"] = 1
        return exact

    # Vectorised merge. The previous implementation looped over every cell group in Python and
    # copied a Series per group, which dominated a cell's wall time (see the code-pin note). This
    # computes the same thing with three groupby aggregations; the equivalence is asserted by
    # tests/test_chemtox_ladder.py::test_vectorised_collapse_matches_the_reference_loop on real
    # bound patterns, because a "speed only" change has to be proved to be speed only.
    lo_s = bounds.loc[bounds["_kind"] == "lower"].groupby("_cell", sort=True)["_lo"].max()
    hi_s = bounds.loc[bounds["_kind"] == "upper"].groupby("_cell", sort=True)["_hi"].min()
    n_s = bounds.groupby("_cell", sort=True).size()
    # the representative row of each cell is its FIRST row, exactly as g.iloc[0] took it
    first = bounds.groupby("_cell", sort=True).head(1).set_index("_cell")

    cells = n_s.index
    lo = lo_s.reindex(cells).to_numpy(dtype=float)
    hi = hi_s.reindex(cells).to_numpy(dtype=float)
    lo = np.where(np.isnan(lo), -np.inf, lo)
    hi = np.where(np.isnan(hi), np.inf, hi)
    both = np.isfinite(lo) & np.isfinite(hi)
    bad = both & (lo >= hi)
    # an inconsistent bracket (NOEC >= LOEC) is not silently "fixed": the upper bound is dropped,
    # the lower bound is kept unchanged, and the cell is counted.
    hi = np.where(bad, np.inf, hi)
    both = both & ~bad
    kind = np.where(both, "both", np.where(np.isfinite(lo), "lower", "upper"))
    rep["inconsistent_brackets"] = int(bad.sum())
    rep["two_sided_cells"] = int(both.sum())

    merged = first.loc[cells].copy()
    merged["_lo"], merged["_hi"], merged["_kind"] = lo, hi, kind
    merged["_n_rows_merged"] = n_s.to_numpy(dtype=int)
    merged = merged.reset_index()
    exact["_n_rows_merged"] = 1
    return pd.concat([exact, merged], ignore_index=True)


#: **The interval construction each LADDER ablation uses — the single definition of it.**
#:
#: F4 re-specification (lead determination 2026-12-16, stamp ``aa9f4ebced91``, clause 15). The
#: switches used to be written inline in :func:`ladder.prepare_ladder`, so the parity gate had no
#: way to ask what rows a mode would actually consume and derived an **arm-independent**
#: placeholder instead. Both the fit (``prepare_ladder``) and the gate
#: (:func:`sentinel.models.chemtox.parity.plan_arm`, which runs **before** any fit) now read the
#: mode through :func:`intervals_for_mode`, so the realised row usage the gate certifies is
#: produced by the same code the fit will run, never a restatement of it.
MODE_SWITCHES = {
    "A0": {"collapse_cells": True, "exact_only": True},     # drop-censored
    "A1": {"collapse_cells": False, "exact_only": False},    # every row as a point
    "A2": {"collapse_cells": True, "exact_only": False},     # the interval, hinge loss
    "A3": {"collapse_cells": True, "exact_only": False},     # the candidate, Tobit
    "A4": {"collapse_cells": True, "exact_only": False},     # intervals + ordering penalty
}


def intervals_for_mode(frame: pd.DataFrame, *, mode: str) -> Intervals:
    """The observations LADDER ``mode`` consumes on ``frame``: **the fit's own construction**.

    An undeclared mode raises rather than silently falling back to the candidate's construction,
    which is what made the old inline ``collapse_cells=(mode != "A1")`` expression unable to tell
    a new ablation from A3.
    """
    key = str(mode)
    if key not in MODE_SWITCHES:
        raise LadderDataError(
            f"no interval construction is declared for mode {key!r}; declared modes are "
            f"{sorted(MODE_SWITCHES)}. A mode without a declared construction cannot be "
            f"parity-checked before it is fitted, so it is refused rather than guessed.")
    return build_intervals(frame, **MODE_SWITCHES[key])


def as_point_targets(iv: Intervals) -> np.ndarray:
    """**Ablation A1**: read every observation as an exact point — the published form.

    A bound is taken at its reported value, which is exactly what TRIDENT-2, Wu et al. and our own
    R3 do when they keep such a row at all.
    """
    y = np.where(np.isfinite(iv.lo), iv.lo, iv.hi)
    y = np.where(np.isfinite(y), y, 0.0)
    return y.astype(float)


def matc_bracket_report(frame: pd.DataFrame) -> dict:
    """**F3**: tie each ``MATC`` to its own cell's bracket, as amendment §1's ordering requires.

    ``MATC`` is by definition the geometric mean of a NOEC and a LOEC, so in log space it must lie
    inside that cell's ``(lo, hi]``. This is the one within-cell ordering available for free, and
    it was declared in the stamp but not implemented. :func:`build_intervals` uses the returned
    bounds to replace a MATC's degenerate ``lo == hi`` interval with the **intersection** of its
    point and its cell's bracket, so the ordering holds by construction rather than by penalty.
    """
    f = frame.copy()
    key = [f[c].astype(str) for c in CELL_KEYS]
    f = f.assign(_cell=key[0].str.cat([k for k in key[1:]], sep="|"))
    ep = f["endpoint_norm"].astype(str)
    v = _numeric(f[TARGET])
    lo = f.loc[ep.isin(LOWER_BOUND_ENDPOINTS)].assign(_v=v[ep.isin(LOWER_BOUND_ENDPOINTS)]) \
        .groupby("_cell")["_v"].max()
    hi = f.loc[ep.isin(UPPER_BOUND_ENDPOINTS)].assign(_v=v[ep.isin(UPPER_BOUND_ENDPOINTS)]) \
        .groupby("_cell")["_v"].min()
    is_matc = (ep == "MATC").to_numpy()
    cells = f["_cell"].to_numpy()
    n_in, n_out, n_nobracket = 0, 0, 0
    for i in np.flatnonzero(is_matc):
        c = cells[i]
        a, b = lo.get(c, np.nan), hi.get(c, np.nan)
        if not (np.isfinite(a) and np.isfinite(b)) or a >= b:
            n_nobracket += 1
        elif a < v[i] <= b:
            n_in += 1
        else:
            n_out += 1
    return {"matc_rows": int(is_matc.sum()), "matc_inside_own_bracket": n_in,
            "matc_outside_own_bracket": n_out, "matc_without_a_bracket": n_nobracket,
            "lo_by_cell": lo, "hi_by_cell": hi}


# ============================================================ training sides and S3 isolation

#: The **live** reserved blocks only. The superseded T7/T8 draws are deliberately absent:
#: re-issue 02 supersedes them and **no look was ever taken on them**, so their rows carry no
#: reservation and return to the universe — the same reading the v1 T1/T6 split got ("superseded
#: and is not a reservation"). Including them cost 56,481 training rows for nothing and
#: contradicted the 116,452-row training side the stamped entry states.
BLOCK_PATHS = (
    "/home/bcheng/STOCKHOLM/sentinel_data/processed/chemtox_round3/chemtox_round3_T7x.parquet",
    "/home/bcheng/STOCKHOLM/sentinel_data/processed/chemtox_round3/chemtox_round3_T8x.parquet",
)


def drop_block_rows(frame: pd.DataFrame,
                    paths: Sequence[str] | None = None) -> tuple[pd.DataFrame, dict]:
    """Remove the named frozen blocks' rows by ``result_id``. Label-free.

    ``paths`` defaults to every live block, which is the safe default for exploratory work. A
    per-track caller passes **its own block only**, because **S3** explicitly permits the other
    track's block rows to stay in this track's training side — each track is a separate experiment.
    Stripping both would contradict S3 and the stamped training-side counts.
    """
    ids: set[str] = set()
    present = []
    for p in (paths if paths is not None else BLOCK_PATHS):
        q = Path(p)
        if q.is_file():
            ids |= block_ids(q)["result_ids"]
            present.append(q.name)
    before = len(frame)
    out = frame[~frame["result_id"].astype(str).isin(ids)].copy()
    return out, {"blocks_seen": present, "block_ids": len(ids),
                 "rows_removed": int(before - len(out)), "rows_kept": int(len(out))}


def round3_universe(*, include_censored: bool = True, block_safe: bool = True,
                    purpose: str = "development",
                    blocks: Sequence[str] | None = None) -> tuple[pd.DataFrame, dict]:
    """The round-3 universe **in the block's own unit space**, with targets attached.

    Why this exists, and it is not cosmetic. ``round3.assign_units`` re-derives the ECFP4-Butina
    clustering over whatever chemical set it is given, and the hold-out unit ids are positional in
    that clustering. The frozen T7/T8 blocks were built from the **uncensored** universe, so adding
    the 14,559 censored rows first enlarges the chemical set, renumbers every unit, and the
    unit-based exclusion then removes the wrong units. The S3 assertion caught exactly that.

    So: cluster the uncensored universe, reproducing the block build bit for bit, take the
    ``test_cas -> holdout_unit`` map from it, and map the censored rows into that same space.
    Censored chemistry with no unit is dropped, which is the same conservative reading the pinned
    auxiliary loader uses for chemistry absent from the split.
    """
    from sentinel.models.chemtox import round3 as R3

    base, urep = R3.build_universe(include_censored=False)
    base, arep = R3.assign_units(base)
    cas_unit = (base.drop_duplicates("test_cas")
                .assign(_k=lambda d: d["test_cas"].astype(str))
                .set_index("_k")["holdout_unit"].astype(int))
    rep = {"universe": urep, "units": arep, "unit_space": "uncensored universe (block build)"}

    out = base
    if include_censored:
        full, _ = R3.build_universe(include_censored=True)
        cens = full[full["censored"].astype(bool)].copy()
        mapped = cens["test_cas"].astype(str).map(cas_unit)
        rep["censored_rows_available"] = int(len(cens))
        rep["censored_rows_without_unit_dropped"] = int(mapped.isna().sum())
        cens = cens[mapped.notna()].copy()
        cens["holdout_unit"] = mapped[mapped.notna()].astype(int).to_numpy()
        out = pd.concat([base, cens], ignore_index=True)
        rep["censored_rows_kept"] = int(len(cens))

    # F2: the cell key needs test_id, measurement_norm and conc1_type_norm, which the pinned
    # round3.build_universe does not load. Without them CELL_KEYS cannot be applied at all, which
    # is why the stamped key was not in force.
    tgt = pd.read_parquet(
        "/home/bcheng/STOCKHOLM/sentinel_data/processed/ecotox/ecotox_aquatic.parquet",
        columns=["result_id", TARGET, *CELL_KEY_EXTRA_COLUMNS])
    before = len(out)
    out = out.merge(tgt, on="result_id", how="left")
    if len(out) != before:
        raise LadderDataError(f"the target join changed the row count {before} -> {len(out)}")
    out = out[out[TARGET].notna()].copy()
    rep["rows_with_target"] = int(len(out))

    # ---- R1: the block_safe guard, mandatory.
    # The first bracket computation ran on this frame while it still contained the T7/T8 block
    # rows, and took per-cell max/min of their target values. A2 forbids reading block label
    # values before the look, even as an aggregate. Block rows are therefore removed by default,
    # and reaching them needs an explicit purpose="look".
    rep["block_safe"] = bool(block_safe)
    rep["purpose"] = purpose
    if block_safe:
        if purpose == "look":
            raise LadderDataError(
                "purpose='look' requires block_safe=False and is reserved for an authorised "
                "single look; it is never used in development (A2)")
        out, grep_ = drop_block_rows(out, blocks)
        rep["block_safe_removal"] = grep_
        rep["block_safe_scope"] = list(blocks) if blocks is not None else list(BLOCK_PATHS)
    elif purpose != "look":
        raise LadderDataError(
            "block_safe=False is refused unless purpose='look': block label values must not be "
            "read before the look (A2, ruling R1)")
    return out, rep


def block_ids(block_path: Path | str) -> dict:
    """Read a frozen block's **label-free** ids and keys. The target column is absent by design."""
    b = pd.read_parquet(block_path)
    if TARGET in b.columns:
        raise LadderDataError(
            f"{block_path} carries {TARGET}: a frozen block must be label-free (A2)")
    return {"result_ids": set(b["result_id"].astype(str)),
            "holdout_units": set(pd.to_numeric(b["holdout_unit"], errors="coerce")
                                 .dropna().astype(int)) if "holdout_unit" in b.columns else set(),
            "species": set(b["latin_name"].astype(str)),
            "rows": int(len(b))}


def training_side(universe: pd.DataFrame, track: str, *, natural_block: Path | str,
                  balanced_block: Path | str) -> tuple[pd.DataFrame, dict]:
    """The track's training side: the universe minus **every** row of that track's block.

    S3 is strict: T7 holds out whole hold-out units, T8 whole species, and the exclusion is by the
    structural key, not only by ``result_id`` — a different row of a held-out unit or species is
    still that unit's or species' data. The natural block is used for the exclusion because the
    balanced draw is a subset of it.
    """
    if track not in ("T7", "T8"):
        raise LadderDataError(f"track must be 'T7' or 'T8', got {track!r}")
    nat = block_ids(natural_block)
    bal = block_ids(balanced_block)
    if not bal["result_ids"] <= nat["result_ids"]:
        raise LadderDataError("the balanced draw is not a subset of the natural block")

    u = universe.copy()
    rep = {"track": track, "universe_rows": int(len(u)),
           "block_rows_natural": nat["rows"], "block_rows_balanced": bal["rows"]}
    if track == "T7":
        keep = ~pd.to_numeric(u["holdout_unit"], errors="coerce").astype("Int64") \
            .isin(nat["holdout_units"]).fillna(False).to_numpy()
        rep["excluded_by"] = "holdout_unit"
        rep["n_units_excluded"] = len(nat["holdout_units"])
    else:
        keep = ~u["latin_name"].astype(str).isin(nat["species"]).to_numpy()
        rep["excluded_by"] = "latin_name"
        rep["n_species_excluded"] = len(nat["species"])
    train = u[keep].copy()
    rep["training_rows"] = int(len(train))
    rep["removed_rows"] = int(len(u) - len(train))
    assert_track_isolation(train, track, natural_block=natural_block,
                           balanced_block=balanced_block)
    return train, rep


def assert_track_isolation(fit_rows: pd.DataFrame, track: str, *, natural_block: Path | str,
                           balanced_block: Path | str) -> None:
    """**S3**: the scored track's block ids are absent from every row used to fit or select.

    Called by the driver per fold, on the exact frame that will be fitted, so the assertion cannot
    drift away from what actually happens.
    """
    nat = block_ids(natural_block)
    bal = block_ids(balanced_block)
    ids = set(fit_rows["result_id"].astype(str))
    for name, want in (("natural", nat["result_ids"]), ("balanced", bal["result_ids"])):
        overlap = ids & want
        if overlap:
            raise LadderDataError(
                f"S3 violation on {track}: {len(overlap)} {name}-block result_ids appear in the "
                f"fit/selection rows, e.g. {sorted(overlap)[:5]}")
    if track == "T7" and "holdout_unit" in fit_rows.columns:
        units = set(pd.to_numeric(fit_rows["holdout_unit"], errors="coerce").dropna().astype(int))
        bad = units & nat["holdout_units"]
        if bad:
            raise LadderDataError(
                f"S3 violation on T7: {len(bad)} held-out units appear in the fit rows, "
                f"e.g. {sorted(bad)[:5]}")
    if track == "T8":
        sp = set(fit_rows["latin_name"].astype(str))
        bad = sp & nat["species"]
        if bad:
            raise LadderDataError(
                f"S3 violation on T8: {len(bad)} held-out species appear in the fit rows, "
                f"e.g. {sorted(bad)[:5]}")
