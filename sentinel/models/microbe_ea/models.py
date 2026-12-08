# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""England-form model states for the transfer look ``M3E/test`` (deviations 02 §4.3; round-3 amendment §4; route file
§2; lead rulings ``microbe_round3_lead_rulings.md`` M2).

**Common rules.**
- Every state is fitted on NEON development rows only, and predicts England samples.
- Sample descriptors are off for every model, because depth and platform differ (M3E §3).
- A +context model keeps only its day-of-year columns, because England has no coordinates (dev02 §4.3; amendment
  §4.1).
- A NEON label (unit, genus, family, order) that is absent from England contributes a zero count.
- An England read whose window is absent from the NEON vocabulary (OOV) gets no column of its own. Its reads go
  where the frozen NEON featurisation sends every read outside the kept vocabulary: the "other" column of each CLR
  table, or "unassigned" for genus. This is lead ruling EA-1 (England review E8). :func:`vm_features` is the
  absent-tolerant form of ``prefit._vm_features``; the genus-CLR tables already reindex with zeros.

**Models fitted by** :func:`fit_any`, beyond the ``prefit`` states (``global_mean``, ridge, forest and XGB
genus/V4-CLR tables, V4-MR blocks):

| Name | What it is |
|---|---|
| ``xgb_v4clr_tuned``, ``xgb_v4mr_tuned`` | The tuned GBM twins (FIC.3; ruling M2): the W6 grid of ``baselines.TUNE_GRIDS["xgb_clr_tuned"]`` on the features of ``xgb_v4clr`` or ``xgb_v4mr``, chosen by site-grouped inner CV. |
| ``xgb_clr_context``, ``rf_clr_context``, ``xgb_v4clr_context`` | England forms: the CLR table plus the two day-of-year columns of ``features.context_features`` (sin, cos). |
| ``ridge_doy`` | Tier-0 Ridge[DOY] (M3E §3): ``baselines._doy_harm`` only; ridge with site-grouped alpha. |
| ``xgb_v4clr_150`` | The 150-bp view of V4-XGB (dev02 §4.3, secondary): ``xgb_v4clr`` on units keyed by the first 150 bp of the window. |
| ``wa_pls`` | WA-PLS[V4] as ``wa.py`` fits it, with the unit vocabulary stored by key. |
| ``tabpfn_clr``, ``tabpfn_v4clr`` | TabPFN v2 in-context models. The state holds the training matrix; prediction runs the network. |
| ``warren_{rf,xgb}_{exact,rdp}`` | The Warren et al. recipe (``warren.py``); genus from the exact-window mapping or from the RDP classifier. |
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from sentinel.models.microbe import baselines as B
from sentinel.models.microbe import features as F
from sentinel.models.microbe import prefit as PF

TWINS = {"xgb_v4clr_tuned": ("xgb_v4clr", "B"), "xgb_v4mr_tuned": ("xgb_v4mr", "VM")}
DOY_FORMS = {"xgb_clr_context": ("genus", "xgb"), "rf_clr_context": ("genus", "rf"), "xgb_v4clr_context": ("v4", "xgb")}
V150 = "xgb_v4clr_150"
SIMPLE = (*DOY_FORMS, "ridge_doy", V150)
TABPFN = ("tabpfn_clr", "tabpfn_v4clr")
WARREN = {"warren_rf_exact": ("rf", "genus"), "warren_xgb_exact": ("xgb", "genus"),
          "warren_rf_rdp": ("rf", "genus_rdp"), "warren_xgb_rdp": ("xgb", "genus_rdp")}
PREFIT_NAMES = tuple(n for n in (*PF.B_SUPPORTED, *PF.VM_SUPPORTED) if n not in DOY_FORMS
                     and n not in ("context_ridge", "context_rf"))
OFF = {"descriptors": False}


def stochastic(name: str) -> bool:
    """Seeds 0–2 for a stochastic model, seed 0 otherwise (the project's seed rule)."""
    from sentinel.models.microbe import archv2 as AV

    if name in TWINS or name in WARREN or name in TABPFN or name == V150 or name in DOY_FORMS:
        return True
    if name in ("ridge_doy", "wa_pls", "global_mean"):
        return False
    return AV.stochastic(name)


# ------------------------------------------------------------------------------------------------ features
def doy_context(samples: pd.DataFrame, ids) -> np.ndarray:
    """The two day-of-year columns of ``features.context_features`` (sin, cos of the annual angle)."""
    s = samples.loc[pd.Index(np.asarray(ids))]
    doy = pd.to_datetime(s["collect_date"]).dt.dayofyear.to_numpy(float)
    ang = 2 * np.pi * (doy - 1) / 365.25
    return np.column_stack([np.sin(ang), np.cos(ang)]).astype(np.float32)


_V150: dict = {}


def tokens_for(design, col: str) -> pd.DataFrame:
    """Tokens carrying the unit column ``col``: ``genus`` (as stored), ``v4`` (230 bp) or ``v4_150`` (150 bp)."""
    if col == "genus":
        return design.tokens
    if col == "v4":
        return B.v4_tokens(design)
    if col == "v4_150":
        from sentinel.models.microbe.dna import add_v4_units

        key = (id(design.tokens), len(design.tokens), id(design.sequences))
        if _V150.get("key") != key:
            _V150.clear()
            _V150.update(key=key, tok=add_v4_units(design.tokens, design.sequences, design.samples, L=150,
                                                   col="v4_150"))
        return _V150["tok"]
    raise ValueError(col)


def vm_features(st, design, ids) -> np.ndarray:
    """Absent-tolerant ``prefit._vm_features`` for prediction. A kept label that the design does not hold is a zero
    column, so the 'other' column carries all of the sample's reads that are outside the kept labels. On a design
    that holds every kept label, the result equals ``prefit._vm_features(..., fit=False)``."""
    from sentinel.models.microbe import v4mr as VM

    spec = VM.ALL[st.name]
    if spec["context"]:
        raise ValueError(f"{st.name}: no England form for a V4-MR model with context")
    p = dict(B.DEFAULTS)
    rows = VM._rows(design, ids)
    blocks = []
    for rank, _cap in spec["blocks"]:
        rc = VM.rank_counts(design, rank)
        labels = list(st.feat["labels"][rank])
        pos = pd.Index(rc.labels).get_indexer(labels)
        kept = np.zeros((len(rows), len(labels)))
        have = np.flatnonzero(pos >= 0)
        if have.size:
            kept[:, have] = rc.counts[rows][:, pos[have]].toarray()
        other = rc.total[rows] - kept.sum(1)
        blocks.append(F.clr(np.column_stack([kept, other]), float(p["clr"]["pseudo"])).astype(np.float32))
    if spec["descriptors"]:
        blocks.append(F.sample_descriptors(design.samples, ids, primer_onehot=True, enabled=st.descriptors))
    return np.column_stack(blocks).astype(np.float32)


# ------------------------------------------------------------------------------------------------ twins
def fit_twin(name: str, design, train_ids, *, targets, seed: int = 0, n_jobs: int = 6, params: dict | None = None):
    base, kind = TWINS[name]
    p = {**B.DEFAULTS, **(params or {})}
    desc = bool(p.get("descriptors", True))
    train_ids = np.asarray(train_ids)
    S = design.samples
    if kind == "B":
        X, feat = PF._b_features({}, base, design, train_ids, True, p, desc)
    else:
        X, feat = PF._vm_features({}, base, design, train_ids, True, p, desc)
    st = PF.State(base, kind, list(targets), int(seed), desc, feat)
    groups = S.loc[train_ids, "site_id"].astype(str).to_numpy()
    for t in targets:
        y = S.loc[train_ids, t].to_numpy(float)
        ok = np.isfinite(y)
        if ok.sum() < 10:
            continue
        st.models[t] = PF._tuned_fit("xgb_clr_tuned", X[ok], y[ok], groups[ok], seed, n_jobs, p)
    st.meta = {"twin": name, "n_train": int(len(train_ids)), "train_ids_sha256": _ids_sha(train_ids)}
    return st


def _ids_sha(ids) -> str:
    import hashlib

    return hashlib.sha256("\n".join(sorted(map(str, ids))).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ simple tables
@dataclass
class SimpleState:
    name: str
    targets: list
    seed: int
    feat: dict = field(default_factory=dict)
    models: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


def _simple_X(st: SimpleState, design, ids) -> np.ndarray:
    S = design.samples
    if st.name == "ridge_doy":
        return B._doy_harm(S.loc[pd.Index(np.asarray(ids)), "collect_date"])
    col = st.feat["col"]
    X = st.feat["clr"].transform(tokens_for(design, col), np.asarray(ids), "clr")
    if st.name in DOY_FORMS:
        X = np.column_stack([X, doy_context(S, ids)])
    return X


def fit_simple(name: str, design, train_ids, *, targets, seed: int = 0, n_jobs: int = 6) -> SimpleState:
    p = dict(B.DEFAULTS)
    train_ids = np.asarray(train_ids)
    S = design.samples
    st = SimpleState(name, list(targets), int(seed), meta={"n_train": int(len(train_ids)),
                                                            "train_ids_sha256": _ids_sha(train_ids)})
    if name in DOY_FORMS or name == V150:
        col, learner = DOY_FORMS.get(name, ("v4_150", "xgb"))
        clr_p = {**p["clr"], "rank": col}
        st.feat = {"col": col, "clr": F.GenusCLR(**clr_p).fit(tokens_for(design, col), train_ids)}
    elif name == "ridge_doy":
        learner = "ridge"
    else:
        raise ValueError(f"{name} is not an England simple table")
    X = _simple_X(st, design, train_ids)
    groups = S.loc[train_ids, "site_id"].astype(str).to_numpy()
    for t in targets:
        y = S.loc[train_ids, t].to_numpy(float)
        ok = np.isfinite(y)
        if ok.sum() < 10:
            continue
        if learner == "ridge":
            st.models[t] = PF._ridge_fit(X[ok], y[ok], groups[ok], p["ridge_alphas"])
        elif learner == "rf":
            st.models[t] = ("est", B._rf(seed, n_jobs, p["rf"]).fit(X[ok], y[ok]))
        else:
            st.models[t] = ("est", PF._xgb(p, seed, n_jobs).fit(X[ok], y[ok]))
    return st


def predict_simple(st: SimpleState, design, ids) -> pd.DataFrame:
    X = _simple_X(st, design, ids)
    out = pd.DataFrame(np.nan, index=pd.Index(np.asarray(ids), name="sample_id"), columns=list(st.targets))
    for t, m in st.models.items():
        out[t] = PF._predict_one(m, X)
    return out


# ------------------------------------------------------------------------------------------------ WA-PLS
@dataclass
class WAPLSState:
    units: np.ndarray                  # unit keys of the NEON vocabulary
    fits: dict = field(default_factory=dict)       # target -> (wapls fit dict, n components)
    meta: dict = field(default_factory=dict)


def fit_wapls(design, train_ids, *, targets) -> WAPLSState:
    from sentinel.models.microbe import wa as WA
    from sentinel.models.microbe.niche import unit_table

    p = dict(WA.DEFAULTS)
    train_ids = np.asarray(train_ids)
    ut = unit_table(design)
    Ctr = ut.counts[ut.rows(train_ids)]
    vocab = np.flatnonzero(np.asarray((Ctr > 0).sum(0)).ravel() >= p["min_events"])
    Ytr = WA.sqrt_abundance(Ctr, vocab)
    dom = design.samples.loc[train_ids, "domain_id"].astype(str).to_numpy()
    st = WAPLSState(ut.units[vocab], meta={"n_train": int(len(train_ids)), "train_ids_sha256": _ids_sha(train_ids)})
    for t in targets:
        x = design.samples.loc[train_ids, t].to_numpy(float)
        ok = np.isfinite(x)
        if ok.sum() < p["min_rows"]:
            continue
        m, _ = WA.wapls_select(Ytr[ok], x[ok], dom[ok], p)
        st.fits[t] = (WA.wapls_fit(Ytr[ok], x[ok], p["max_components"]), int(m))
    return st


def predict_wapls(st: WAPLSState, design, ids) -> pd.DataFrame:
    from scipy import sparse

    from sentinel.models.microbe import wa as WA
    from sentinel.models.microbe.niche import unit_table

    ut = unit_table(design)
    pos = pd.Index(ut.units).get_indexer(st.units)
    C = ut.counts[ut.rows(np.asarray(ids))]
    C = sparse.hstack([C, sparse.csr_matrix((C.shape[0], 1))]).tocsr()   # a zero column for absent NEON units
    cols = np.where(pos >= 0, pos, C.shape[1] - 1)
    Y = WA.sqrt_abundance(C, cols)
    out = pd.DataFrame(np.nan, index=pd.Index(np.asarray(ids), name="sample_id"), columns=list(st.fits))
    for t, (fit, m) in st.fits.items():
        out[t] = WA.wapls_predict(fit, Y, m)
    return out


# ------------------------------------------------------------------------------------------------ TabPFN
@dataclass
class TabPFNState:
    name: str
    feat_state: object                 # {"clr": GenusCLR} or the V4-MR feature record
    seed: int
    train: dict = field(default_factory=dict)      # target -> (X, y) after the row cap
    meta: dict = field(default_factory=dict)


def _tabpfn_X(name: str, fs, design, ids, fit: bool):
    p = {**B.DEFAULTS, **OFF}
    ids = np.asarray(ids)
    if name == "tabpfn_clr":
        if fit:
            fs = {"clr": F.GenusCLR(**{**p["clr"], "max_features": int(p["tabpfn"]["max_features"])}).fit(
                design.tokens, ids)}
        X = np.column_stack([fs["clr"].transform(design.tokens, ids, "clr"),
                             F.sample_descriptors(design.samples, ids, primer_onehot=True, enabled=False)])
        return X.astype(np.float32), fs
    if fit:
        return PF._vm_features({}, name, design, ids, True, p, False)
    return vm_features(PF.State(name, "VM", [], 0, False, fs), design, ids), fs


def fit_tabpfn(name: str, design, train_ids, *, targets, seed: int = 0) -> TabPFNState:
    """``tabpfn_clr`` (genus CLR, 300 genera) or ``tabpfn_v4clr`` (300 V4 units), descriptors off."""
    if name not in TABPFN:
        raise ValueError(name)
    p = dict(B.DEFAULTS)
    train_ids = np.asarray(train_ids)
    X, fs = _tabpfn_X(name, None, design, train_ids, True)
    st = TabPFNState(name, fs, int(seed), meta={"n_train": int(len(train_ids)),
                                                "train_ids_sha256": _ids_sha(train_ids)})
    for t in targets:
        y = design.samples.loc[train_ids, t].to_numpy(float)
        idx = np.flatnonzero(np.isfinite(y))
        mx = int(p["tabpfn"]["max_train_rows"])
        if idx.size > mx:
            idx = np.random.default_rng(seed).choice(idx, mx, replace=False)
        if idx.size >= 10:
            st.train[t] = (X[idx].astype(np.float32), y[idx])
    return st


def tabpfn_features(st: TabPFNState, design, ids) -> np.ndarray:
    return _tabpfn_X(st.name, st.feat_state, design, ids, False)[0]


def predict_tabpfn(st: TabPFNState, design, ids, device: str = "cuda") -> pd.DataFrame:
    """TabPFN's in-context fit and prediction, from the pinned package, checkpoint and shim (England review E3)."""
    from sentinel.models.microbe_ea import tabpfn_pin

    p = dict(B.DEFAULTS)
    TabPFNRegressor, ckpt = tabpfn_pin.load()
    Xte = tabpfn_features(st, design, ids).astype(np.float32)
    out = pd.DataFrame(np.nan, index=pd.Index(np.asarray(ids), name="sample_id"), columns=list(st.train))
    for t, (X, y) in st.train.items():
        m = TabPFNRegressor(n_estimators=int(p["tabpfn"]["n_estimators"]), random_state=st.seed, device=device,
                            ignore_pretraining_limits=True, model_path=ckpt)
        m.fit(X, y)
        out[t] = np.concatenate([m.predict(Xte[s:s + 2000]) for s in range(0, len(Xte), 2000)])
    return out


# ------------------------------------------------------------------------------------------------ dispatch
def fit_any(name: str, design, train_ids, *, targets, seed: int = 0, n_jobs: int = 6, warren_heads: dict | None = None,
            warren_tuned: dict | None = None):
    """Fit the England form of ``name`` on ``train_ids`` (NEON development rows)."""
    from sentinel.models.microbe_ea import warren as WR

    if name in WARREN:
        learner, col = WARREN[name]
        if not warren_heads:
            raise ValueError(f"{name}: the Warren heads and their hyperparameter source are required")
        return WR.fit_state(learner, design, train_ids, warren_heads, genus_col=col, seed=seed, n_jobs=n_jobs,
                            tuned=warren_tuned)
    if name in TWINS:
        return fit_twin(name, design, train_ids, targets=targets, seed=seed, n_jobs=n_jobs, params=OFF)
    if name in SIMPLE:
        return fit_simple(name, design, train_ids, targets=targets, seed=seed, n_jobs=n_jobs)
    if name == "wa_pls":
        return fit_wapls(design, train_ids, targets=targets)
    if name in TABPFN:                   # no TabPFN anywhere (deviations 05/06)
        raise ValueError(f"{name}: TabPFN is used nowhere in round 3 (deviations 05/06)")
    if name in PREFIT_NAMES:
        return PF.fit_state(name, design, train_ids, targets=targets, seed=seed, n_jobs=n_jobs, params=OFF)
    raise ValueError(f"{name}: no England form")


def predict_any(st, design, ids, *, device: str = "cpu") -> pd.DataFrame:
    """England predictions of a fitted state (``ids`` index the rows; one column per fitted head)."""
    from sentinel.models.microbe_ea import warren as WR

    ids = np.asarray(ids)
    if isinstance(st, PF.State):
        if st.kind == "B":
            return PF.predict_state(st, design, ids, params=OFF)
        X = vm_features(st, design, ids)
        out = pd.DataFrame(np.nan, index=pd.Index(ids, name="sample_id"), columns=list(st.targets))
        for t, m in st.models.items():
            out[t] = PF._predict_one(m, X)
        return out
    if isinstance(st, SimpleState):
        return predict_simple(st, design, ids)
    if isinstance(st, WAPLSState):
        return predict_wapls(st, design, ids)
    if isinstance(st, TabPFNState):      # no TabPFN anywhere (deviations 05/06)
        raise ValueError(f"{st.name}: TabPFN is used nowhere in round 3 (deviations 05/06)")
    if isinstance(st, WR.WarrenState):
        return WR.predict_state(st, design, ids)
    raise TypeError(f"unknown state type {type(st).__name__}")


def members(name: str) -> list:
    return name[4:].split("+") if name.startswith("ens_") else [name]


def combine(name: str, frames: dict) -> tuple[pd.DataFrame, dict]:
    """(seed-mean prediction, {seed: prediction}) of ``name`` from ``frames`` = {member: {seed: frame}}.

    - A single model: the seed mean, and its seeds.
    - An ensemble ``ens_a+b``: the mean of its members' seed means. Seed s of the ensemble is the mean of each
      member's seed s (a deterministic member enters with its only seed)."""
    ms = members(name)
    for m in ms:
        if not frames.get(m):
            raise KeyError(f"{name}: no prediction for member {m}")
    means = [sum(frames[m].values()) / len(frames[m]) for m in ms]
    mean = sum(means) / len(means)
    seeds = sorted({s for m in ms for s in frames[m]})
    per = {}
    for s in seeds:
        parts = [frames[m][s] if s in frames[m] else frames[m][min(frames[m])] for m in ms]
        if any(len(frames[m]) > 1 and s not in frames[m] for m in ms):
            raise KeyError(f"{name}: member seeds do not match (seed {s})")
        per[s] = sum(parts) / len(parts)
    return mean, per
