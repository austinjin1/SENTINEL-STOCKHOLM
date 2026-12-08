# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Pre-fitted per-domain final models for the NEON single look (lead ruling of 2026-12-07, option 2; deviations file
``docs/preregistration/microbe_round3_deviations_01.md``).

The look must fit inside the 2-hour job rule, so every per-domain final model and every reference is **fitted before
the claim**, on the development rows that the stamped protocol defines for that fold, and never on a test row. The
fitted state is saved, and its sha256 is pinned in the freeze. Inside the claim, the scorer only loads the pinned
state, checks its hash and predicts.

This module splits the existing ``baselines.fit_predict`` and ``v4mr.fit_predict`` into ``fit_state`` (training rows
only) and ``predict_state`` (any rows). The arithmetic is the same:
- the same feature builders (``features.GenusCLR``, ``context_features``, ``sample_descriptors``, ``v4_tokens``,
  ``v4mr.rank_counts`` / ``block_fit`` / ``block_transform``);
- the same estimators and seeds;
- the same inner-CV selection for ridge and the tuned grids.

``tests/test_microbe_prefit.py`` checks it against the registered development out-of-fold predictions of the same
fold and seed.

Feature selections are stored by **identity**: genus or unit labels, never column positions. A design that also
holds test rows (inside the claim) therefore rebuilds exactly the columns of the training-time design.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.models.microbe import baselines as B
from sentinel.models.microbe import features as F

B_SUPPORTED = ("global_mean", "context_ridge", "context_rf", "ridge_clr", "rf_clr", "xgb_clr", "rf_clr_tuned",
               "xgb_clr_tuned", "ridge_v4clr", "xgb_v4clr", "rf_clr_context", "xgb_clr_context", "xgb_v4clr_context")
VM_SUPPORTED = ("xgb_v4mr", "xgb_gfo", "xgb_v4clr_3000")
RIDGE = ("context_ridge", "ridge_clr", "ridge_v4clr")
RF = ("context_rf", "rf_clr", "rf_clr_context")
XGB = ("xgb_clr", "xgb_v4clr", "xgb_clr_context", "xgb_v4clr_context")


class PrefitError(RuntimeError):
    """A pinned state is missing, changed, or does not match the requested model."""


@dataclass
class State:
    name: str
    kind: str                      # "B" (baselines.fit_predict) or "VM" (v4mr.fit_predict)
    targets: list
    seed: int
    descriptors: bool
    feat: dict
    models: dict = field(default_factory=dict)     # target -> ("const", v) | ("ridge", scaler, model) | ("est", m)
    meta: dict = field(default_factory=dict)


# ------------------------------------------------------------------------------------------- estimators

def _ridge_fit(X, y, groups, alphas):
    """``baselines._ridge_grouped`` with the fitted objects returned instead of a closure (same steps)."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    k = min(5, len(np.unique(groups)))
    best_a, best = alphas[0], np.inf
    if k >= 2:
        for a in alphas:
            err = 0.0
            for tr, va in GroupKFold(k).split(Xs, y, groups):
                m = Ridge(alpha=a).fit(Xs[tr], y[tr])
                err += float(np.sum((m.predict(Xs[va]) - y[va]) ** 2))
            if err < best:
                best, best_a = err, a
    return ("ridge", sc, Ridge(alpha=best_a).fit(Xs, y))


def _tuned_fit(name, X, y, groups, seed, n_jobs, p):
    """``baselines._tuned_fit_predict`` without the prediction (same grid, inner CV and refit)."""
    from sklearn.model_selection import GroupKFold

    k = min(3, len(np.unique(groups)))
    best, best_cfg = np.inf, B.TUNE_GRIDS[name][0]
    if k >= 2:
        for cfg in B.TUNE_GRIDS[name]:
            err = 0.0
            for tr, va in GroupKFold(k).split(X, y, groups):
                small = {"n_estimators": 200 if name == "rf_clr_tuned" else 300}
                m = B._make(name, {**cfg, **small}, seed, n_jobs, p).fit(X[tr], y[tr])
                err += float(np.sum((m.predict(X[va]) - y[va]) ** 2))
            if err < best:
                best, best_cfg = err, cfg
    return ("est", B._make(name, best_cfg, seed, n_jobs, p).fit(X, y), best_cfg)


def _xgb(p, seed, n_jobs):
    import xgboost as xgb

    return xgb.XGBRegressor(**p["xgb"], random_state=seed, n_jobs=n_jobs, tree_method="hist")


def _predict_one(model, X):
    kind = model[0]
    if kind == "const":
        return np.full(len(X), model[1])
    if kind == "ridge":
        return model[2].predict(model[1].transform(X))
    return model[1].predict(X)


# ------------------------------------------------------------------------------------------- B models

def _b_features(st_feat: dict, name: str, design, ids, fit: bool, p: dict, desc_on: bool):
    S = design.samples
    if name in ("context_ridge", "context_rf"):
        X, fill = F.context_features(S, ids, None if fit else st_feat["fill"])
        return X, {"fill": fill}
    toks = design.tokens
    if name in B.V4MODELS:
        toks = B.v4_tokens(design)
    if fit:
        clr_p = dict(p["clr"])
        if name in B.V4MODELS:
            clr_p["rank"] = "v4"
        clr = F.GenusCLR(**clr_p).fit(toks, ids)
    else:
        clr = st_feat["clr"]
    X = clr.transform(toks, ids, "clr")
    fill = None
    if name in B.CONTEXT_TABLES:
        C, fill = F.context_features(S, ids, None if fit else st_feat["fill"])
        X = np.column_stack([X, C])
    D = F.sample_descriptors(S, ids, primer_onehot=True, enabled=desc_on)
    return np.column_stack([X, D]), {"clr": clr, "fill": fill}


def _fit_b(name, design, train_ids, targets, seed, n_jobs, p, desc_on) -> State:
    S = design.samples
    Ytr = S.loc[train_ids, list(targets)].astype(float)
    st = State(name, "B", list(targets), int(seed), bool(desc_on), {})
    if name == "global_mean":
        st.models = {t: ("const", float(Ytr[t].mean())) for t in targets}
        return st
    Xtr, feat = _b_features({}, name, design, train_ids, True, p, desc_on)
    st.feat = feat
    groups = S.loc[train_ids, "site_id"].astype(str).to_numpy()
    for t in targets:
        y = Ytr[t].to_numpy()
        ok = np.isfinite(y)
        if ok.sum() < 10:
            continue
        if name in RIDGE:
            st.models[t] = _ridge_fit(Xtr[ok], y[ok], groups[ok], p["ridge_alphas"])
        elif name in RF:
            st.models[t] = ("est", B._rf(seed, n_jobs, p["rf"]).fit(Xtr[ok], y[ok]))
        elif name in B.TUNE_GRIDS:
            st.models[t] = _tuned_fit(name, Xtr[ok], y[ok], groups[ok], seed, n_jobs, p)
        elif name in XGB:
            st.models[t] = ("est", _xgb(p, seed, n_jobs).fit(Xtr[ok], y[ok]))
        else:
            raise PrefitError(f"{name}: no pre-fit learner")
    return st


# ------------------------------------------------------------------------------------------- V4-MR models

def _vm_features(st_feat: dict, name: str, design, ids, fit: bool, p: dict, desc_on: bool):
    from sentinel.models.microbe import v4mr as VM

    spec = VM.ALL[name]
    S = design.samples
    rows = VM._rows(design, ids)
    blocks, out = [], {"labels": {}, "fill": None}
    for rank, cap in spec["blocks"]:
        rc = VM.rank_counts(design, rank)
        if fit:
            keep = VM.block_fit(rc, rows, int(cap), float(p["clr"]["min_prev"]))
            labels = list(rc.labels[keep])
        else:
            labels = st_feat["labels"][rank]
            pos = pd.Index(rc.labels).get_indexer(labels)
            if (pos < 0).any():
                raise PrefitError(f"{name}: {int((pos < 0).sum())} kept {rank} labels are absent from this design")
            keep = pos
        out["labels"][rank] = labels
        blocks.append(VM.block_transform(rc, np.asarray(keep), rows, float(p["clr"]["pseudo"])))
    if spec["context"]:
        C, fill = F.context_features(S, ids, None if fit else st_feat["fill"])
        out["fill"] = fill
        blocks.append(C)
    if spec["descriptors"]:
        blocks.append(F.sample_descriptors(S, ids, primer_onehot=True, enabled=desc_on))
    return np.column_stack(blocks).astype(np.float32), out


def _fit_vm(name, design, train_ids, targets, seed, n_jobs, p, desc_on) -> State:
    from sentinel.models.microbe import v4mr as VM

    spec = VM.ALL[name]
    if spec["learner"] != "xgb" or spec["stack"] or spec["qmp"]:
        raise PrefitError(f"{name}: only plain XGB block models are pre-fitted")
    S = design.samples
    Ytr = S.loc[train_ids, list(targets)].astype(float)
    Xtr, feat = _vm_features({}, name, design, train_ids, True, p, desc_on)
    st = State(name, "VM", list(targets), int(seed), bool(desc_on), feat)
    for t in targets:
        y = Ytr[t].to_numpy()
        ok = np.isfinite(y)
        if ok.sum() < 10:
            continue
        st.models[t] = ("est", _xgb(p, seed, n_jobs).fit(Xtr[ok], y[ok]))
    return st


# ------------------------------------------------------------------------------------------- public API

def fit_state(name: str, design, train_ids, *, targets, seed: int = 0, n_jobs: int = 6,
              params: dict | None = None) -> State:
    """Fit ``name`` on ``train_ids`` only. ``params`` may carry ``descriptors`` (the reserve route turns them off)."""
    p = {**B.DEFAULTS, **(params or {})}
    desc_on = bool(p.get("descriptors", True))
    train_ids = np.asarray(train_ids)
    if name in B_SUPPORTED:
        st = _fit_b(name, design, train_ids, targets, seed, n_jobs, p, desc_on)
    elif name in VM_SUPPORTED:
        st = _fit_vm(name, design, train_ids, targets, seed, n_jobs, p, desc_on)
    else:
        raise PrefitError(f"{name} has no pre-fit path")
    st.meta = {"n_train": int(len(train_ids)),
               "train_ids_sha256": hashlib.sha256("|".join(map(str, train_ids)).encode()).hexdigest()}
    return st


def predict_state(st: State, design, test_ids, params: dict | None = None) -> pd.DataFrame:
    p = {**B.DEFAULTS, **(params or {})}
    test_ids = np.asarray(test_ids)
    out = pd.DataFrame(np.nan, index=pd.Index(test_ids, name="sample_id"), columns=list(st.targets))
    if st.kind == "B" and st.name == "global_mean":
        for t, m in st.models.items():
            out[t] = m[1]
        return out
    if st.kind == "B":
        X, _ = _b_features(st.feat, st.name, design, test_ids, False, p, st.descriptors)
    else:
        X, _ = _vm_features(st.feat, st.name, design, test_ids, False, p, st.descriptors)
    for t, m in st.models.items():
        out[t] = _predict_one(m, X)
    return out


def save_state(st: State, path: Path) -> str:
    """Write the state once (refuses to overwrite) and return its sha256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise PrefitError(f"{path} exists: a pre-fitted state is written once")
    import gzip

    tmp = path.with_suffix(path.suffix + ".tmp")
    # gzip level 6 with mtime 0: the same state always gives the same bytes; forests shrink about 3x (disk cap)
    tmp.write_bytes(gzip.compress(pickle.dumps(st, protocol=pickle.HIGHEST_PROTOCOL), compresslevel=6, mtime=0))
    tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_state(path: Path, sha256: str, *, name: str | None = None, seed: int | None = None) -> State:
    """Load a pinned state; refuses when the file's sha256 differs from the pin, or the name or seed differ.
    Only the project's own pinned artefacts are loaded."""
    path = Path(path)
    if not path.is_file():
        raise PrefitError(f"pinned state {path} is missing")
    raw = path.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != str(sha256).lower():
        raise PrefitError(f"pinned state {path}: sha256 {got[:12]}… differs from the pin {str(sha256)[:12]}…")
    import gzip

    st = pickle.loads(gzip.decompress(raw))
    if not isinstance(st, State) or (name is not None and st.name != name) or (seed is not None and st.seed != seed):
        raise PrefitError(f"pinned state {path} does not hold {name} seed {seed}")
    return st


# ------------------------------------------------------------------------------------------- the pinned path of the look

PARTS = ("P:timeout", "P:reserve", "G:timeout")


def _manifest_file(rel: str) -> Path:
    from sentinel.core import paths

    p = Path(rel)
    return p if p.is_absolute() else paths.RUNS_ROOT / p


def load_manifests(fr: dict) -> dict:
    """{part: manifest} from the freeze's ``prefit`` block; refuses a missing part or a manifest whose sha256 differs
    from its pin."""
    block = fr.get("prefit") or {}
    mans = {}
    for part in PARTS:
        pin = (block.get("manifests") or {}).get(part)
        if not pin:
            raise PrefitError(f"the freeze pins no pre-fit manifest for {part} (deviations 01: nothing is fitted in "
                              "the claim)")
        f = _manifest_file(pin["path"])
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != str(pin["sha256"]).lower():
            raise PrefitError(f"pre-fit manifest {f} is missing or differs from its pin")
        mans[part] = json.loads(f.read_text())
    return mans


def verify_pinned(fr: dict) -> int:
    """Before the claim: every state listed by every pinned manifest exists and hashes to its entry (no unpickling).
    Returns the number of states."""
    n = 0
    base = _manifest_file(fr["prefit"]["dir"])
    for part, man in load_manifests(fr).items():
        for key, e in man["units"].items():
            f = base / e["path"]
            if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != e["sha256"]:
                raise PrefitError(f"pre-fitted state {key} ({f}) is missing or differs from the manifest")
            n += 1
    return n


def _entries(man: dict, family: str, route: str, domain: str, name: str) -> list[dict]:
    out = [e for e in man["units"].values() if e["family"] == family and e["route"] == route and e["domain"] == domain
           and e["model"] == name]
    return sorted(out, key=lambda e: e["seed"])


def predict_pinned(fr: dict, family: str, route: str, name: str, design, folds, *, mans: dict | None = None,
                   per_seed: bool = False):
    """Predictions of ``name`` (an ensemble averages its members) on the test rows of ``folds``, from the pinned
    states only. Every fold of every member must have a state for every seed the manifest lists; nothing is fitted.
    With ``per_seed`` it also returns {seed: frame} for a single model."""
    mans = mans or load_manifests(fr)
    man = mans[f"{family}:{route}"]
    base = _manifest_file(fr["prefit"]["dir"])
    if name.startswith("ens_"):
        parts = [predict_pinned(fr, family, route, m, design, folds, mans=mans) for m in name[4:].split("+")]
        return sum(parts) / len(parts)
    by_seed: dict = {}
    for f in folds:
        domain = f.name.split("domain=")[1]
        ents = _entries(man, family, route, domain, name)
        if not ents:
            raise PrefitError(f"no pinned state for {family}:{route} {name} in domain {domain}")
        for e in ents:
            st = load_state(base / e["path"], e["sha256"], name=name, seed=int(e["seed"]))
            by_seed.setdefault(int(e["seed"]), []).append(predict_state(st, design, f.test))
    frames = {s: pd.concat(v) for s, v in by_seed.items()}
    seeds = sorted(frames)
    if any(len(frames[s]) != len(frames[seeds[0]]) for s in seeds):
        raise PrefitError(f"{name}: the seeds do not cover the same folds")
    mean = sum(frames[s] for s in seeds) / len(seeds)
    return (mean, frames) if per_seed else mean
