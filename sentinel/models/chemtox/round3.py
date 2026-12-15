"""Round-3 universe, hold-out units and the **balanced-by-design** blocks T7 and T8.

New module. Label-free by construction: every function here reads ``result_id``, ``test_cas``,
``latin_name``, ``duration_h``, ``endpoint_norm``, ``censored``, ``chem_smiles``,
``reference_number`` and taxonomy. **No target column is ever read**, so the whole block definition
and its power table exist before any label value is touched (ruling A2, "labels stay unread").

The universe (ruling B/M4, §6 of the round-3 plan)
-------------------------------------------------
Acute **and** chronic ECOTOX rows, after removing, each with a counted assertion:

1. the three sealed arch-v2 block ``result_id``s (``T1_test``, ``T6a_test``, ``T6b_test``);
2. the 28,265 spent ADORE ``result_id``s;
3. the 11,437 spent prospective ``result_id``s;
4. T2's six reserved classes **wholesale** — a strict superset of T2's reserved ids, so **no sealed
   file is read**.

Measured 2026-12-07: 223,352 uncensored usable rows over 3,793 chemicals, 1,887 species, 884
genera and 9,975 references, plus 14,559 censored rows.

The hold-out unit
-----------------
The L2 definition, unchanged: the connected component over (ECFP4-Butina cluster at Tanimoto 0.4,
``parent_key`` family), re-derived over the round-3 chemical set with the **pinned**
``arch_v2.cluster_chemicals`` and ``arch_v2.holdout_units``. Measured: 2,508 clusters → **2,369
units**, largest 15,343 rows (6.87 %), median 8.

Why the blocks are balanced
---------------------------
``arch_v2_power``'s exact formula is ``MDE = z·s·√(1−ρ²)·√(Σ nᵤ²)/N``. For equal unit sizes it
collapses to ``z·s·√(1−ρ²)/√U`` = **1.0253/√U** at s = 1.2, ρ = 0.9, α = 0.05 — independent of the
cap. ``T1_test`` has 546 units but a Kish effective n of 33.4, because one unit holds 9.8 % of its
rows; that is why ruling F1 made it descriptive. A block drawn balanced recovers the units it
already has. Both estimands are reported (A2): the balanced one is primary, the natural
row-weighted one must agree in sign.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from sentinel.models.chemtox import arch_v2 as A

__all__ = ["Round3Error", "SEED", "T2_RESERVED_CLASSES", "ACUTE_ENDPOINTS", "CHRONIC_ENDPOINTS",
           "T7_CAP", "T7_UNIT_SHARE", "T8_CAP", "T8_MIN_ROWS", "T8_SPECIES_SHARE",
           "COMMITTED_EFFECT", "build_universe", "assign_units", "balanced_draw",
           "block_power", "OUT_DIR"]


class Round3Error(ValueError):
    """A declared round-3 rule was violated."""


SEED = 20261207
OUT_DIR = Path("/home/bcheng/STOCKHOLM/sentinel_data/processed/chemtox_round3")

T2_RESERVED_CLASSES = ("Insecta", "Gastropoda", "Bivalvia", "Polyplacophora", "Cephalopoda",
                       "Amphibia")
ACUTE_ENDPOINTS = ("LC50", "EC50")
CHRONIC_ENDPOINTS = ("NOEC", "LOEC", "EC10", "MATC", "NOEL", "LOEL")

#: T7 — unseen chemistry. 30 % of the 2,369 units, balanced at <= 10 rows per unit.
T7_UNIT_SHARE = 0.30
T7_CAP = 10

#: T8 — unseen species (cold start). 40 % of species carrying >= 5 rows, balanced at 5 rows each.
#: Chosen from counts alone so the icc-1.0 MDE clears the committed effect: U = 490 gives 0.0463.
T8_SPECIES_SHARE = 0.40
T8_MIN_ROWS = 5
T8_CAP = 5

#: Ruling A3 / D1: written before the power table was computed, justified from the field.
COMMITTED_EFFECT = 0.05


def _spent_ids(repo: Path) -> tuple[set[str], set[str], set[str]]:
    data = Path("/home/bcheng/STOCKHOLM/sentinel_data")
    split = pd.read_parquet(data / "processed/chemtox_arch_v2/chemtox_t1t6_split_v2.parquet")
    sealed = set(split.loc[split["block"].isin(("T1_test", "T6a_test", "T6b_test")),
                           "result_id"].astype(str))
    prospective = set(pd.read_parquet(
        data / "processed/chemtox_prospective/prospective.parquet",
        columns=["result_id"])["result_id"].dropna().astype(str))
    adore = {str(x) for x in json.loads(
        (repo / "docs/preregistration/chemtox_arch_v2_spent_adore_ids_v2.json").read_text()
    )["result_ids"]}
    return sealed, prospective, adore


def build_universe(ecotox: Path | str | None = None, *, repo: Path | str | None = None,
                   include_censored: bool = False) -> tuple[pd.DataFrame, dict]:
    """The round-3 universe, with every subtraction counted. Reads no target column."""
    repo = Path(repo or "/home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM")
    cols = ["result_id", "test_cas", "latin_name", "class", "genus", "family", "duration_h",
            "endpoint_norm", "censored", "censor_kind", "chem_smiles", "chem_inchikey",
            "reference_number", "effect_norm"]
    frame = pd.read_parquet(Path(ecotox or A.ECOTOX), columns=cols + ["log10_conc_mol_L"])
    rep: dict = {"seed": SEED, "source_rows": int(len(frame))}

    # the target column is used ONLY as a usability mask; no value is read, and the sealed and
    # spent ids are removed first so not even a missingness rate is derived from a reserved row.
    sealed, prospective, adore = _spent_ids(repo)
    rid = frame["result_id"].astype(str)
    for name, ids in (("sealed_arch_v2_blocks", sealed), ("spent_prospective", prospective),
                      ("spent_adore", adore)):
        before = len(frame)
        frame = frame[~frame["result_id"].astype(str).isin(ids)].copy()
        rep[f"removed_{name}"] = int(before - len(frame))
        rid = frame["result_id"].astype(str)
    before = len(frame)
    frame = frame[~frame["class"].astype("string").isin(T2_RESERVED_CLASSES)].copy()
    rep["removed_t2_reserved_classes"] = int(before - len(frame))

    usable = (frame["chem_smiles"].notna() & frame["log10_conc_mol_L"].notna()
              & frame["endpoint_norm"].isin(list(ACUTE_ENDPOINTS) + list(CHRONIC_ENDPOINTS)))
    cens = frame["censored"].astype(bool)
    uncensored = frame[usable & ~cens].drop(columns=["log10_conc_mol_L"]).copy()
    censored = frame[usable & cens].drop(columns=["log10_conc_mol_L"]).copy()
    rep["uncensored_rows"] = int(len(uncensored))
    rep["censored_rows"] = int(len(censored))
    out = pd.concat([uncensored, censored], ignore_index=True) if include_censored else uncensored
    rep["universe_rows"] = int(len(out))
    rep["chemicals"] = int(out["test_cas"].nunique())
    rep["species"] = int(out["latin_name"].nunique())
    rep["genera"] = int(out["genus"].nunique())
    rep["references"] = int(out["reference_number"].nunique())
    rep["endpoints"] = {k: int(v) for k, v in out["endpoint_norm"].value_counts().items()}
    # F10: amendment §5 promises FOUR subtractions "each with a counted assertion". Only the
    # sealed-block one existed, so a degenerate id join on any of the other three would have passed
    # silently. All four now fail closed.
    for name, want_min in (("sealed_arch_v2_blocks", 1), ("spent_prospective", 1),
                           ("spent_adore", 1), ("t2_reserved_classes", 1)):
        got = int(rep.get(f"removed_{name}", 0))
        if got < want_min:
            raise Round3Error(
                f"subtraction {name!r} removed {got} rows; the join is degenerate and the "
                f"exclusion would be a silent no-op (amendment §5, review F10)")
    return out, rep


def assign_units(universe: pd.DataFrame, *, cutoff: float = 0.4) -> tuple[pd.DataFrame, dict]:
    """Hold-out units over the round-3 chemical set, via the **pinned** v2 clustering (L2)."""
    table = A.holdout_units(A.cluster_chemicals(universe, cutoff=cutoff))
    unit = (table.drop_duplicates("test_cas")
            .assign(_k=lambda d: d["test_cas"].astype(str))
            .set_index("_k")["holdout_unit"].astype(int))
    out = universe.copy()
    out["holdout_unit"] = out["test_cas"].astype(str).map(unit)
    missing = int(out["holdout_unit"].isna().sum())
    out = out[out["holdout_unit"].notna()].copy()
    out["holdout_unit"] = out["holdout_unit"].astype(int)
    sizes = out.groupby("holdout_unit").size()
    rep = {"butina_cutoff": cutoff, "n_clusters": int(table["t1_cluster"].nunique()),
           "n_units": int(len(sizes)), "rows_without_unit": missing,
           "largest_unit_rows": int(sizes.max()),
           "largest_unit_share": round(float(sizes.max() / len(out)), 4),
           "median_unit_rows": int(sizes.median()),
           "units_ge_5": int((sizes >= 5).sum()), "units_ge_10": int((sizes >= 10).sum()),
           "unparseable_cas": list(table.attrs.get("unparseable_cas", []))}
    return out, rep


def balanced_draw(frame: pd.DataFrame, *, unit_column: str, cap: int, seed: int = SEED,
                  min_rows: int | None = None) -> pd.DataFrame:
    """A seeded draw of at most ``cap`` rows per unit (ruling A2, form 1).

    Deterministic under ``seed``: units are taken in sorted order and rows are sampled without
    replacement from each unit's ``result_id``s sorted as strings. Label-free.
    """
    if cap < 1:
        raise Round3Error("cap must be >= 1")
    rng = np.random.default_rng(seed)
    keep: list[str] = []
    for unit, g in frame.groupby(unit_column, sort=True):
        ids = np.sort(g["result_id"].astype(str).to_numpy())
        if min_rows is not None and len(ids) < min_rows:
            continue
        take = ids if len(ids) <= cap else rng.choice(ids, size=cap, replace=False)
        keep.extend(map(str, take))
    return frame[frame["result_id"].astype(str).isin(set(keep))].copy()


def block_power(frame: pd.DataFrame, *, unit_column: str) -> dict:
    """The A2 power table for one block: both estimands, icc 0.0 / 0.5 / 1.0. Counts only."""
    from sentinel.models.chemtox import arch_v2_power as PW
    sizes = frame.groupby(unit_column).size().to_numpy()
    out = {"units": int(len(sizes)), "rows": int(sizes.sum()),
           "largest_unit_rows": int(sizes.max()) if len(sizes) else 0,
           "committed_effect": COMMITTED_EFFECT}
    for icc in (0.0, 0.5, 1.0):
        out[f"mde_icc{icc}"] = round(float(PW.mde_closed_form(sizes, icc=icc)), 4)
    out["clears_committed_effect_at_icc_1"] = bool(out["mde_icc1.0"] <= COMMITTED_EFFECT)
    return out


def sha256_frame(frame: pd.DataFrame, path: Path) -> str:
    """Write a block and return its sha256, so the draw is frozen with a hash (A2)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.sort_values("result_id").to_parquet(path, index=False)
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
