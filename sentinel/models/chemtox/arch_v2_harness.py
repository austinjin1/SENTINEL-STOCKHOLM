"""The selection harness for the M4 arch-v2 tracks: pool rows -> parity block -> fitted entry.

New module. It is the thing that *runs* the pinned arms: ``arch_v2_build.build`` constructs an
estimator and this module gives it rows, features and (for R2/R3) the guarded auxiliary rows.
Rows come only from the five sanctioned readers of ``arch_v2_guard`` (ruling N2 / G-10); the
embedding comes only from the keyed cache of ``arch_v2_embed`` (PRETRAINED-CACHE) and is never
built here.

Governing text in precedence order: ``chemtox_arch_v2_lead_rulings.md`` (sha256 ``553be413…``),
the guard rulings, addendum 01 rev 1, the stamped amendment (§4.1 parity, §4.2 R1-R3, §4.3 R4,
§7.1 selection, §10.2 auxiliary rows).

Design decisions fixed here, before any pool-validation number exists
---------------------------------------------------------------------
* **The parity block** (:class:`ParityBlock`) is the same for every parity-bound entry of a
  track: duration features (a linear rescaling of ``duration_h`` plus a log-duration hinge
  basis, all monotone non-decreasing in duration), one-hot exposure conditions, z-scored media
  conditions with missingness indicators, one-hot organism ``class`` and ``taxon_group`` (the
  taxonomy is in-distribution on T1/T6, amendment §4.6), and the MACCS + RDKit-descriptor
  chemistry block computed from ``chem_smiles``. Levels, means and SDs are learned on the fold's
  **training rows only**. The 768-d MolFormer block is appended (never substituted) for every R4
  arm; ``lightgbm_noemb`` is the same block without it.
* **F10**: a ``*_dur`` entry adds the raw ``duration_h`` column to its parent's block and nothing
  else (``arch_v2_arms.duration_variant``). On T1 the parity arms carry the rescaled duration
  features of the block but not the raw column, as the pinned ``rf_emb``/``xgboost_emb`` builders
  require.
* **R1** is built by the pinned ``monotone_duration_gbm`` and then has its monotone constraint
  **widened** to every duration-derived column of the block (``dur_*`` and, on T6, ``duration_h``),
  all in the same direction. Each basis column is non-decreasing in duration, so a prediction
  non-increasing in every one of them is non-increasing in duration; :func:`r1_constraints`
  is the single place that decides it and a test proves the fitted R1 monotone.
* **R2** fits ``survival:aft`` with ``label_lower_bound == label_upper_bound == y`` on pool rows.
  Interval-censored H2 rows need a censoring direction; the guarded H2 reader returns none
  (its columns are the frozen loader's, which carry no ``censor_kind``), so :func:`fit_entry`
  **refuses** H2 rows without one rather than guessing a direction. That gap is reported to the
  lead; until it is closed R2 is the uncensored-pool AFT, and is labelled so in its parity record.
* **R3** stacks the guarded H3 chronic rows under the pool rows with ``endpoint_kind`` (0 acute,
  1 chronic) and one-hot ``endpoint=<name>`` columns as its per-endpoint offsets; the chronic rows
  carry no exposure-condition columns through the guard and enter the block as missing.
* **Fit and predict are separate functions.** A fit-only run (the timing probe) imports
  :func:`fit_entry` and never :func:`predict_entry`, so no validation number can come into
  existence by accident.
* **Threads**: every estimator that takes a thread count is set to ``threads`` (default 6,
  campaign rule 5) in :func:`fit_entry`, whatever its builder's default.
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from sentinel.models.chemtox import arch_v2 as A
from sentinel.models.chemtox import arch_v2_arms as ARMS
from sentinel.models.chemtox import arch_v2_build as B
from sentinel.models.chemtox import arch_v2_embed as E
from sentinel.models.chemtox import features as FEAT

__all__ = ["HarnessError", "POOL_COLUMNS", "CONDITION_CATEGORICAL", "CONDITION_NUMERIC",
           "ORGANISM_CATEGORICAL", "DURATION_KNOTS_H", "TARGET", "ParityBlock", "design",
           "feature_columns_for", "r1_constraints", "build_entry", "fit_entry", "predict_entry",
           "parity_record", "load_pool_with_embedding", "attach_embedding",
           "CPU_ENTRIES", "needs_aux"]

TARGET = ARMS.TARGET
DURATION = ARMS.DURATION


class HarnessError(ValueError):
    """A pre-registered rule about running an entry was violated."""


#: Columns requested from the pinned frame through ``load_training_pool(columns=...)``.
CONDITION_CATEGORICAL = ("water_type", "media_type_norm", "exposure_type_norm",
                         "test_location_norm", "organism_lifestage_norm", "conc1_type_norm")
CONDITION_NUMERIC = ("media_ph_mean_value", "media_temperature_mean_value",
                     "media_hardness_mean_value", "dissolved_oxygen_mean_value",
                     "media_salinity_mean_value")
ORGANISM_CATEGORICAL = ("class", "taxon_group")
POOL_COLUMNS = ("result_id", "test_cas", "chem_smiles", DURATION, "latin_name", "reference_number",
                "endpoint_norm", "chem_structure_class", *CONDITION_CATEGORICAL,
                *CONDITION_NUMERIC, *ORGANISM_CATEGORICAL, TARGET)

#: Hinge knots of the log-duration basis, in hours: the three interior standard durations.
DURATION_KNOTS_H = (36.0, 48.0, 72.0)

#: Entries this harness fits on CPU, per track, with the role the config declares. GPU entries
#: (``ted``, ``timehead``, ``mmoe``, ``rx_chemprop``) and the NOT_BUILDABLE arms are not here.
CPU_ENTRIES = {
    "T1": ("r1_monotone_gbm", "r2_aft_gbm", "r3_multitask_stack_gbm", "rx_lightgbm",
           "rx_catboost", "xgboost_emb", "rf_emb", "lightgbm_noemb",
           "trivial_global_mean", "trivial_per_species_mean", "trivial_per_chemical_mean"),
    "T6": ("r1_monotone_gbm", "r2_aft_gbm", "r3_multitask_stack_gbm", "rx_lightgbm_dur",
           "xgboost_emb_dur", "rf_emb_dur", "trivial_global_mean", "trivial_per_species_mean",
           "trivial_per_chemical_mean", "trivial_per_species_x_band_mean", "haber_rule",
           "nearest_duration_carry_forward"),
}

_RAW_FRAME_ENTRIES = set(ARMS._FIXED_BUILDERS)      # fitted on the raw frame, not the block
_NO_EMBEDDING = {"lightgbm_noemb"}
_WITH_DURATION_COLUMN = {"rx_lightgbm_dur", "xgboost_emb_dur", "rf_emb_dur"}


def needs_aux(name: str) -> str | None:
    """Which guarded auxiliary row set an entry trains on: ``"H2"`` (R2), ``"H3"`` (R3), else None."""
    return {"r2_aft_gbm": "H2", "r3_multitask_stack_gbm": "H3"}.get(name)


# ======================================================================= the parity block

def _as_str(s: pd.Series) -> pd.Series:
    return s.astype("string").fillna("<NA>")


def _safe(level: str) -> str:
    """A level string LightGBM accepts in a feature name (no JSON-special characters)."""
    return re.sub(r"[^0-9A-Za-z_]+", "_", str(level))


def _col(df: pd.DataFrame, c: str) -> pd.Series:
    """A column, or an all-missing column of the right length when the frame lacks it (the
    guarded auxiliary rows carry no exposure-condition columns)."""
    if c in df.columns:
        return df[c]
    return pd.Series([pd.NA] * len(df), index=df.index, dtype="object")


@dataclass
class ParityBlock:
    """Fit-on-train / transform-many assembly of the parity feature block (named columns)."""

    maccs: bool = True
    descriptors: bool = True
    levels_: dict = field(default_factory=dict)
    num_mean_: dict = field(default_factory=dict)
    num_sd_: dict = field(default_factory=dict)
    keep_bits_: np.ndarray | None = None
    desc_mean_: np.ndarray | None = None
    desc_sd_: np.ndarray | None = None
    names_: list = field(default_factory=list)
    _chem_cache: dict = field(default_factory=dict, repr=False)
    fitted_: bool = False

    # ------------------------------------------------------------------- chemistry cache
    def _chem(self, smiles: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        uniq = sorted({str(s) for s in smiles.dropna().unique()})
        todo = [s for s in uniq if s not in self._chem_cache]
        for s in todo:
            self._chem_cache[s] = (FEAT.maccs_bits(s), FEAT.rdkit_descriptors(s))
        nan_m = np.full(167, np.nan, dtype=np.float32)
        nan_d = np.full(len(FEAT.RDKIT_DESCRIPTORS), np.nan, dtype=np.float32)
        key = smiles.astype("string").fillna("")
        M = np.vstack([self._chem_cache[s][0] if s in self._chem_cache else nan_m for s in key])
        D = np.vstack([self._chem_cache[s][1] if s in self._chem_cache else nan_d for s in key])
        return M, D

    # ------------------------------------------------------------------- fit / transform
    def fit(self, train: pd.DataFrame) -> "ParityBlock":
        if DURATION not in train.columns or "chem_smiles" not in train.columns:
            raise HarnessError("ParityBlock.fit needs duration_h and chem_smiles")
        self.levels_ = {}
        for c in (*CONDITION_CATEGORICAL, *ORGANISM_CATEGORICAL):
            lv = sorted(v for v in _as_str(_col(train, c)).unique() if v != "<NA>")
            self.levels_[c] = lv[1:] if len(lv) > 1 else lv          # drop_first
        for c in CONDITION_NUMERIC:
            v = pd.to_numeric(_col(train, c), errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(v)
            m = float(v[ok].mean()) if ok.any() else 0.0
            s = float(v[ok].std()) if ok.sum() > 1 else 0.0
            self.num_mean_[c], self.num_sd_[c] = m, (s if s > 0 else 1.0)
        M, D = self._chem(train["chem_smiles"])
        if self.maccs:
            finite = np.nan_to_num(M, nan=0.0)
            self.keep_bits_ = np.flatnonzero(finite.std(axis=0) > 0)     # drop constant bits
        if self.descriptors:
            mean = np.nanmean(D, axis=0)
            sd = np.nanstd(D, axis=0)
            self.desc_mean_ = np.nan_to_num(mean)
            self.desc_sd_ = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        self.names_ = self._names()
        self.fitted_ = True
        return self

    def _names(self) -> list[str]:
        names = ["dur_scaled", *[f"dur_hinge_{int(k)}" for k in DURATION_KNOTS_H]]
        for c in CONDITION_CATEGORICAL:
            names += [f"{c}__{_safe(lv)}" for lv in self.levels_[c]]
        for c in CONDITION_NUMERIC:
            names += [f"{c}_z", f"{c}_missing"]
        for c in ORGANISM_CATEGORICAL:
            names += [f"{c}__{_safe(lv)}" for lv in self.levels_[c]]
        if self.maccs:
            names += [f"maccs_{int(i)}" for i in self.keep_bits_]
        if self.descriptors:
            names += [f"desc__{n}" for n in FEAT.RDKIT_DESCRIPTORS]
        return names

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted_:
            raise HarnessError("ParityBlock.transform before fit")
        d = pd.to_numeric(df[DURATION], errors="coerce").to_numpy(dtype=float)
        lo, hi = A.DURATION_WINDOW
        blocks = [((d - lo) / (hi - lo)).reshape(-1, 1)]
        with np.errstate(divide="ignore", invalid="ignore"):
            logd = np.log10(np.where(d > 0, d, np.nan))
        for k in DURATION_KNOTS_H:
            blocks.append(np.maximum(0.0, logd - np.log10(k)).reshape(-1, 1))
        for c in CONDITION_CATEGORICAL:
            v = _as_str(_col(df, c)).to_numpy()
            lv = self.levels_[c]
            blocks.append(np.column_stack([(v == x).astype(np.float32) for x in lv])
                          if lv else np.zeros((len(df), 0), dtype=np.float32))
        for c in CONDITION_NUMERIC:
            v = pd.to_numeric(_col(df, c), errors="coerce").to_numpy(dtype=float)
            miss = ~np.isfinite(v)
            z = np.where(miss, 0.0, (v - self.num_mean_[c]) / self.num_sd_[c])
            blocks.append(np.column_stack([z, miss.astype(np.float32)]))
        for c in ORGANISM_CATEGORICAL:
            v = _as_str(_col(df, c)).to_numpy()
            lv = self.levels_[c]
            blocks.append(np.column_stack([(v == x).astype(np.float32) for x in lv])
                          if lv else np.zeros((len(df), 0), dtype=np.float32))
        M, D = self._chem(df["chem_smiles"])
        if self.maccs:
            blocks.append(M[:, self.keep_bits_])
        if self.descriptors:
            Z = (D - self.desc_mean_) / self.desc_sd_
            blocks.append(np.clip(np.nan_to_num(Z, nan=np.nan, posinf=1e6, neginf=-1e6),
                                  -1e6, 1e6))
        X = np.column_stack(blocks).astype(np.float32)
        X = np.where(np.isfinite(X), X, np.nan).astype(np.float32)   # NaN stays NaN for the trees
        if X.shape[1] != len(self.names_):
            raise HarnessError(f"{X.shape[1]} columns vs {len(self.names_)} names")
        return pd.DataFrame(X, columns=self.names_, index=df.index)

    @property
    def n_features(self) -> int:
        return len(self.names_)


# ============================================================== the embedding, from the cache

def attach_embedding(frame: pd.DataFrame, table: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Append the pool's cached embedding table to any frame (auxiliary rows included) by SMILES.

    Rows whose structure is not in the pool's cache get NaN embedding columns, which the trees
    treat as missing; the count is returned and reported. Nothing is embedded here.
    """
    out = E.concatenate(frame, table, on="chem_smiles")
    return out, int(out.attrs["embedding_unmatched_rows"])


def load_pool_with_embedding() -> tuple[pd.DataFrame, dict]:
    """Pool rows through the guard, with the split's structure columns and the cached embedding.

    ``embed_frame`` reproduces the cache key from the pool's own structures and the pinned split's
    sha256 (PRETRAINED-CACHE); ``allow_build=False`` so the harness can never build a cache.
    """
    from sentinel.models.chemtox import arch_v2_guard as G

    pool = G.load_training_pool(columns=list(POOL_COLUMNS))
    split_sha = A.sha256_file(A.SPLIT_PATH)
    pool, rep = E.embed_frame(pool, split_sha256=split_sha, allow_build=False)
    if rep["cache_built_now"]:                                        # pragma: no cover
        raise HarnessError("the harness must never build the embedding cache")
    if rep["unmatched_rows"]:
        raise HarnessError(f"{rep['unmatched_rows']} pool rows have no cached embedding")
    rep["pool_rows"] = int(len(pool))
    rep["pool_units"] = int(pool["holdout_unit"].nunique())
    rep["pins_sha256"] = pool.attrs.get("pins_sha256")
    pool.attrs["split_sha256"] = split_sha
    pool.attrs["embedding_cache_key"] = rep["cache_key"]
    assert_attrs_are_plain(pool, where="the pool loader")
    return pool, rep


def assert_attrs_are_plain(frame: pd.DataFrame, *, where: str) -> None:
    """No pandas object may sit in ``frame.attrs``.

    pandas propagates ``attrs`` through every derived object and, inside ``__finalize__`` after a
    ``concat``, compares two attrs dicts with ``==``. A DataFrame or Series value makes that
    comparison return an array, whose truth value raises *inside pandas*, far from the caller:
    this is exactly how the probe's ``nearest_duration_carry_forward`` fit died with "the truth
    value of a DataFrame is ambiguous" while the baseline's own code was correct. The attached
    embedding table is passed as an argument instead (:func:`embedding_table`).
    """
    bad = sorted(k for k, v in frame.attrs.items() if isinstance(v, (pd.DataFrame, pd.Series,
                                                                    pd.Index)))
    if bad:
        raise HarnessError(
            f"{where}: attrs {bad} hold a pandas object. attrs propagate into every derived frame "
            f"and are compared with == inside pandas' __finalize__, which raises there rather "
            f"than here. Pass the table as an argument.")


def embedding_table(cache_key: str) -> pd.DataFrame:
    """The pool's cached embedding table by key, for attaching to auxiliary rows."""
    return E.EmbeddingCache(key=cache_key).read()


# ================================================================ feature sets per entry

def feature_columns_for(name: str, block: ParityBlock, *, emb_columns: Sequence[str],
                        aux_columns: Sequence[str] = ()) -> list[str]:
    """The named feature list an entry receives. Parity arms: block + embedding; ``*_dur``: + the
    raw duration column (F10); ``lightgbm_noemb``: block only; R3: + its endpoint columns."""
    cols = list(block.names_)
    if name not in _NO_EMBEDDING:
        cols += list(emb_columns)
    if name in _WITH_DURATION_COLUMN:
        cols = ARMS.duration_variant(cols)
    if name == "r3_multitask_stack_gbm":
        cols += list(aux_columns)
    return cols


def design(frame: pd.DataFrame, block: ParityBlock, columns: Sequence[str]) -> pd.DataFrame:
    """The design matrix for one entry: block columns, embedding columns and raw columns by name."""
    X = block.transform(frame)
    extra = [c for c in columns if c not in X.columns]
    add: dict[str, np.ndarray] = {}
    for c in extra:
        if c == DURATION:
            add[c] = pd.to_numeric(frame[DURATION], errors="coerce").to_numpy(dtype=np.float32)
        elif c.startswith(E.EMB_PREFIX) or c.startswith("endpoint"):
            if c not in frame.columns:
                raise HarnessError(f"design: the frame lacks {c!r}")
            add[c] = frame[c].to_numpy(dtype=np.float32)
        else:
            raise HarnessError(f"design: unknown feature column {c!r}")
    if add:   # one concat, not one insert per embedding column
        X = pd.concat([X, pd.DataFrame(add, index=X.index)], axis=1)
    return X[list(columns)]


def r1_constraints(columns: Sequence[str], *, direction: int = -1) -> list[int]:
    """R1's monotone constraint vector: every duration-derived column gets ``direction``."""
    return [direction if (c == DURATION or c.startswith("dur_")) else 0 for c in columns]


def _endpoint_columns(frames: Sequence[pd.DataFrame]) -> list[str]:
    names = sorted({str(v) for f in frames for v in f["endpoint_norm"].dropna().unique()})
    return ["endpoint_kind", *[f"endpoint__{_safe(n)}" for n in names]]


def _add_endpoint_columns(frame: pd.DataFrame, columns: Sequence[str], *, chronic: bool) -> pd.DataFrame:
    out = frame.copy()
    out["endpoint_kind"] = np.float32(1.0 if chronic else 0.0)
    ep = out["endpoint_norm"].astype("string").fillna("<NA>").map(_safe)
    for c in columns:
        if c.startswith("endpoint__"):
            out[c] = (ep == c.split("__", 1)[1]).to_numpy(dtype=np.float32)
    return out


# ================================================================ build / fit / predict

@dataclass
class Fitted:
    """A fitted entry with everything the parity log and the predictor need."""

    name: str
    track: str
    model: object
    columns: list
    n_rows: int
    aux_target: str | None
    aux_rows: int
    fit_seconds: float
    note: str = ""


def build_entry(name: str, track: str, columns: Sequence[str], *, seed: int = 0, **params):
    """Construct a declared entry for its feature list; R1 gets the widened constraint."""
    if name in _RAW_FRAME_ENTRIES:
        return B.build(name)
    if name == "r2_aft_gbm":
        return B.build(name, **params)
    if name == "r1_monotone_gbm":
        # the pinned builder constrains ONE named column; on T1 no raw duration column exists, so
        # it is pointed at the block's rescaled duration, then the constraint is widened below
        params.setdefault("duration_column", DURATION if DURATION in columns else "dur_scaled")
    model = B.build(name, feature_columns=list(columns), **params)
    if name == "r1_monotone_gbm":
        cons = r1_constraints(columns)
        model.set_params(monotone_constraints=cons)
        model._sentinel_monotone = dict(zip(columns, cons))
    _set_seed(model, seed)
    return model


def _is_catboost(model) -> bool:
    return type(model).__name__.startswith("CatBoost")


def _set_seed(model, seed: int) -> None:
    if _is_catboost(model):
        model.set_params(random_seed=int(seed))
    elif hasattr(model, "get_params") and "random_state" in model.get_params():
        model.set_params(random_state=int(seed))


def _set_threads(model, threads: int) -> None:
    if _is_catboost(model):
        model.set_params(thread_count=int(threads))
    elif hasattr(model, "get_params") and "n_jobs" in model.get_params():
        model.set_params(n_jobs=int(threads))


def fit_entry(name: str, track: str, train: pd.DataFrame, block: ParityBlock, *,
              emb_columns: Sequence[str], aux: pd.DataFrame | None = None, seed: int = 0,
              threads: int = 6, params: Mapping | None = None) -> Fitted:
    """Fit one entry on the fold's training rows (plus its guarded auxiliary rows). No prediction."""
    params = dict(params or {})
    aux_target = needs_aux(name)
    if aux is not None and aux_target is None:
        raise HarnessError(f"{name} takes no auxiliary rows; {len(aux)} were supplied")
    y = pd.to_numeric(train[TARGET], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(y).all():
        raise HarnessError("a training row has no finite target")
    t0 = time.perf_counter()

    if name in _RAW_FRAME_ENTRIES:
        model = build_entry(name, track, [])
        model.fit(train, y)
        return Fitted(name, track, model, [], int(len(train)), None, 0, time.perf_counter() - t0)

    if name == "r2_aft_gbm":
        import xgboost as xgb
        cols = feature_columns_for(name, block, emb_columns=emb_columns)
        X = design(train, block, cols)
        lower, upper = y.copy(), y.copy()
        note = "uncensored pool rows only: lower == upper == y"
        n_aux = 0
        if aux is not None and len(aux):
            if "censor_kind" not in aux.columns:
                raise HarnessError(
                    "R2 needs a censoring direction (censor_kind) for every H2 row; the guarded "
                    "H2 reader returns none, so the interval bounds cannot be set. Refusing to "
                    "guess a direction (reported to the lead as a guard gap).")
            Xa = design(aux, block, cols)
            ya = pd.to_numeric(aux[TARGET], errors="coerce").to_numpy(dtype=float)
            kind = aux["censor_kind"].astype(str).str.lower().to_numpy()
            lo = np.where(np.isin(kind, ("right", "gt", ">")), ya, -np.inf)
            hi = np.where(np.isin(kind, ("left", "lt", "<")), ya, np.inf)
            both = np.isin(kind, ("right", "gt", ">", "left", "lt", "<"))
            if not both.all():
                raise HarnessError(f"R2: {int((~both).sum())} H2 rows have an unknown censor_kind")
            X = pd.concat([X, Xa], ignore_index=True)
            lower, upper = np.concatenate([lower, lo]), np.concatenate([upper, hi])
            n_aux, note = int(len(aux)), "pool rows + interval-censored H2 rows"
        p, rounds = build_entry(name, track, cols, **params)
        p["nthread"] = int(threads)
        p["seed"] = int(seed)
        # survival:aft models log(label) and needs a positive label scale: the log10 target is
        # centred on the training mean and exponentiated, so the AFT's log-scale is exactly our
        # target minus a constant; predictions come back through the inverse in predict_entry
        centre = float(np.mean(y))
        dm = xgb.DMatrix(X.to_numpy(dtype=np.float32), feature_names=list(X.columns))
        dm.set_float_info("label_lower_bound", np.exp(lower - centre))
        dm.set_float_info("label_upper_bound", np.exp(upper - centre))
        booster = xgb.train(p, dm, num_boost_round=rounds)
        booster._sentinel_feature_columns = cols
        booster._sentinel_aft_centre = centre
        return Fitted(name, track, booster, cols, int(len(X)), "H2", n_aux,
                      time.perf_counter() - t0, note + f"; AFT label = exp(y - {centre:.4f})")

    if name == "r3_multitask_stack_gbm":
        frames = [train] + ([aux] if aux is not None and len(aux) else [])
        ep_cols = _endpoint_columns(frames)
        cols = feature_columns_for(name, block, emb_columns=emb_columns, aux_columns=ep_cols)
        parts = [design(_add_endpoint_columns(train, ep_cols, chronic=False), block, cols)]
        ys = [y]
        n_aux = 0
        if aux is not None and len(aux):
            parts.append(design(_add_endpoint_columns(aux, ep_cols, chronic=True), block, cols))
            ya = pd.to_numeric(aux[TARGET], errors="coerce").to_numpy(dtype=float)
            if not np.isfinite(ya).all():
                raise HarnessError("an H3 row has no finite target")
            ys.append(ya)
            n_aux = int(len(aux))
        X = pd.concat(parts, ignore_index=True)
        yy = np.concatenate(ys)
        model = build_entry(name, track, cols, seed=seed, **params)
        _set_threads(model, threads)
        model.fit(X, yy)
        return Fitted(name, track, model, cols, int(len(X)), "H3", n_aux,
                      time.perf_counter() - t0, "pool rows + chronic H3 rows, endpoint indicator")

    cols = feature_columns_for(name, block, emb_columns=emb_columns)
    X = design(train, block, cols)
    model = build_entry(name, track, cols, seed=seed, **params)
    _set_threads(model, threads)
    model.fit(X, y)
    return Fitted(name, track, model, cols, int(len(X)), None, 0, time.perf_counter() - t0)


def predict_entry(fitted: Fitted, frame: pd.DataFrame, block: ParityBlock) -> np.ndarray:
    """Predictions for the fold's validation rows. Never called by a fit-only run."""
    name = fitted.name
    if name in _RAW_FRAME_ENTRIES:
        return np.asarray(fitted.model.predict(frame), dtype=float)
    if name == "r3_multitask_stack_gbm":
        frame = _add_endpoint_columns(frame, fitted.columns, chronic=False)
    X = design(frame, block, fitted.columns)
    if name == "r2_aft_gbm":
        import xgboost as xgb
        dm = xgb.DMatrix(X.to_numpy(dtype=np.float32), feature_names=list(X.columns))
        with np.errstate(divide="ignore"):
            return np.log(np.asarray(fitted.model.predict(dm), dtype=float)) + fitted.model._sentinel_aft_centre
    return np.asarray(fitted.model.predict(X), dtype=float)


# ====================================================================== the parity record

def parity_record(fitted: Fitted) -> dict:
    """The §4.1 record: row count, sorted feature names + hash, auxiliary targets."""
    fp = ARMS.feature_fingerprint(fitted.columns)
    return {"entry": fitted.name, "track": fitted.track, "n_rows": fitted.n_rows,
            "n_pool_rows": fitted.n_rows - fitted.aux_rows, "aux_rows": fitted.aux_rows,
            "aux_targets": [fitted.aux_target] if fitted.aux_target else [],
            "n_features": fp["n_features"], "feature_sha256": fp["feature_sha256"],
            "features": fitted.columns, "fit_seconds": round(fitted.fit_seconds, 3),
            "note": fitted.note,
            "published_form": False}


def block_sha256(block: ParityBlock) -> str:
    return hashlib.sha256("\n".join(block.names_).encode()).hexdigest()
