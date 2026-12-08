# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The Warren et al. 2026 recipe, re-run as the published comparator of the England look (round-3 amendment §4.3–§4.4;
lead rulings ``microbe_round3_lead_rulings.md`` M2). Source: the accepted manuscript (NORA eprint 541561), opened
2026-12-07, and the authors' scripts ``1 - RF modelling.py`` / ``2 - XGB modelling.py``, also opened 2026-12-07.

**Features.**
- Genus **relative abundance**: per sample, the reads of each genus divided by all of the sample's reads.
- Genera are then discarded with the authors' filter: an aggregate relative abundance below 0.001 % of the total
  across the training samples, or presence in fewer than 10 training samples.
- The filter is fitted on the NEON training rows only. There is no renormalisation after filtering, as written.
- Unassigned reads count in the sample total but are not a feature.
- The genus label comes from ``genus_col``: the stamped exact-window mapping (``genus``), or the classifier genus
  (amendment §4.3).

**Learners.**
- ``RandomForestRegressor`` and ``XGBRegressor``.
- For TON (head ``log_no3``) and its nitrate sensitivity: the **published optimal hyperparameters** (this closes
  OQ8).
- For every other head: the authors' ``RandomizedSearchCV`` (``n_iter`` 500, ``cv`` 10, ``random_state`` 42, default R²
  scoring), over the spaces in their scripts, on the NEON training rows. Their random 10-fold inner CV is leaky
  across sites, and that is disclosed.
- Under the amendment's cost rule, a descriptive head may instead use the TON values, labelled "published
  configuration, not re-tuned".
- Seeds 0–2 (the project's seed rule; the authors used 42).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

RF_PUBLISHED = {
    "nitrate": {"max_depth": None, "max_features": 0.5, "min_samples_leaf": 1, "min_samples_split": 5, "n_estimators": 300},
    "ton": {"max_depth": None, "max_features": 0.5, "min_samples_leaf": 1, "min_samples_split": 9, "n_estimators": 400},
}
XGB_PUBLISHED = {
    "nitrate": {"colsample_bytree": 0.7, "gamma": 0.148153724, "learning_rate": 0.1, "max_depth": 3,
                "min_child_weight": 6, "n_estimators": 300, "reg_alpha": 0.1, "reg_lambda": 0.809361155, "subsample": 0.8},
    "ton": {"colsample_bytree": 0.6, "gamma": 0.068356481, "learning_rate": 0.1, "max_depth": 3, "min_child_weight": 5,
            "n_estimators": 300, "reg_alpha": 0.0, "reg_lambda": 0.821926636, "subsample": 0.6},
}
SEARCH = {"n_iter": 500, "cv": 10, "random_state": 42}
MIN_AGG_SHARE = 1e-5          # 0.001 %
MIN_PREVALENCE = 10


def rf_space() -> dict:
    from scipy.stats import randint

    return {"n_estimators": [100, 200, 300, 400, 500], "max_depth": [10, 20, 30, 40, None],
            "min_samples_split": randint(2, 20), "min_samples_leaf": randint(1, 20),
            "max_features": ["sqrt", "log2", 0.5, None]}


def xgb_space() -> dict:
    from scipy.stats import randint, uniform

    return {"n_estimators": [20, 50, 100, 200, 300, 400], "max_depth": randint(3, 10),
            "learning_rate": [0.1, 0.2, 0.3, 0.4], "subsample": [0.6, 0.7, 0.8, 0.9, 1],
            "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0], "gamma": uniform(0, 0.2), "min_child_weight": randint(1, 10),
            "reg_alpha": [0, 0.1, 0.5], "reg_lambda": uniform(0, 1)}


def genus_relab(design, ids, genus_col: str = "genus") -> pd.DataFrame:
    """Samples × genera relative abundance (reads of the genus / all reads of the sample)."""
    t = design.tokens
    t = t[t["sample_id"].isin(set(map(str, ids)))]
    c = t["count"].astype(float)
    tot = c.groupby(t["sample_id"]).sum()
    g = t[genus_col].astype(object)
    ok = g.notna() & (g.astype(str) != "")
    m = pd.crosstab(t.loc[ok, "sample_id"], g[ok], values=c[ok], aggfunc="sum").fillna(0.0)
    m = m.reindex(pd.Index(list(map(str, ids)))).fillna(0.0)
    return m.div(tot.reindex(m.index).replace(0, np.nan), axis=0).fillna(0.0)


def fit_filter(relab: pd.DataFrame) -> list:
    agg = relab.sum(0) / max(len(relab), 1)                    # share of the total aggregate relative abundance
    prev = (relab > 0).sum(0)
    return sorted(relab.columns[(agg >= MIN_AGG_SHARE) & (prev >= MIN_PREVALENCE)].astype(str))


def make(learner: str, params: dict, seed: int, n_jobs: int):
    if learner == "rf":
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(**params, random_state=seed, n_jobs=n_jobs)
    import xgboost as xgb

    return xgb.XGBRegressor(**params, random_state=seed, n_jobs=n_jobs)


def search(learner: str, X, y, n_jobs: int) -> dict:
    """The authors' randomized search (their spaces and settings), on training rows only."""
    from sklearn.model_selection import RandomizedSearchCV

    est = make(learner, {}, SEARCH["random_state"], 1)
    rs = RandomizedSearchCV(est, rf_space() if learner == "rf" else xgb_space(), n_iter=SEARCH["n_iter"],
                            cv=SEARCH["cv"], n_jobs=n_jobs, random_state=SEARCH["random_state"])
    rs.fit(X, y)
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in rs.best_params_.items()}


@dataclass
class WarrenState:
    learner: str
    genus_col: str
    seed: int
    genera: list
    params: dict = field(default_factory=dict)          # head -> hyperparameters used
    source: dict = field(default_factory=dict)          # head -> "published:ton" | "search" | "published:ton (not re-tuned)"
    models: dict = field(default_factory=dict)


def fit_state(learner: str, design, train_ids, heads: dict, *, genus_col: str = "genus", seed: int = 0,
              n_jobs: int = 6, tuned: dict | None = None) -> WarrenState:
    """``heads``: {key: "ton" | "nitrate" | "search" | "ton_untuned"}. A key is a NEON head, or ``head:variant`` for a
    second model of the same head (``log_no3:nitrate``, the nitrate-N sensitivity with the published nitrate-N
    values). ``tuned`` may pass the result of an earlier :func:`search` per key, so that one search serves the three
    seeds."""
    rel = genus_relab(design, train_ids, genus_col)
    genera = fit_filter(rel)
    X = rel.reindex(columns=genera, fill_value=0.0).to_numpy(float)
    S = design.samples
    st = WarrenState(learner, genus_col, int(seed), genera)
    pub = RF_PUBLISHED if learner == "rf" else XGB_PUBLISHED
    for head, how in heads.items():
        y = S.loc[np.asarray(train_ids), head.split(":")[0]].to_numpy(float)
        ok = np.isfinite(y)
        if ok.sum() < 10:
            continue
        if how in ("ton", "nitrate"):
            params, src = dict(pub[how]), f"published:{how}"
        elif how == "ton_untuned":
            params, src = dict(pub["ton"]), "published:ton (not re-tuned)"
        elif how == "search":
            params = (tuned or {}).get(head) or search(learner, X[ok], y[ok], n_jobs)
            src = "search"
        else:
            raise ValueError(f"{head}: unknown hyperparameter source {how!r}")
        st.params[head], st.source[head] = params, src
        st.models[head] = make(learner, params, seed, n_jobs).fit(X[ok], y[ok])
    return st


def predict_state(st: WarrenState, design, ids) -> pd.DataFrame:
    rel = genus_relab(design, ids, st.genus_col)
    X = rel.reindex(columns=st.genera, fill_value=0.0).to_numpy(float)
    out = pd.DataFrame(np.nan, index=pd.Index(list(map(str, ids)), name="sample_id"), columns=list(st.models))
    for head, m in st.models.items():
        out[head] = m.predict(X)
    return out
