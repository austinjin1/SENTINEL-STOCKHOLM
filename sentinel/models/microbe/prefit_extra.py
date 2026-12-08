# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Pre-fitted strongest simple baselines of the NEON look (round-3 deviations 02, option 2; review F16).

Amendment §6 fixes a strongest simple baseline per target at the freeze. A SOTA or architecture label needs a win
over it on the test block. Under deviations 01 nothing is fitted inside the claim, so each baseline is pre-fitted here,
per (family, route, domain, model, seed), on the same training rows as every other state (``prefit_look.train_ids``).

**Which baselines get units.**
- The targets of :data:`DESCRIPTIVE` get none. Their baselines (TabPFN, the multi-output XGB) have no pre-fit path
  without new code and GPU time inside the claim, so those targets carry no label (deviations 02 §4.2).
- A baseline that the main pre-fit plan already fits on every target of its family (an M\\* member, a G comparator)
  needs no extra unit.
- Every other baseline is fitted on **its own target(s) only**. That is exact: XGB, ridge and WA-PLS fit each target
  independently, with the same features and the same seed (``tests/test_microbe_prefit_extra.py``).

**WA-PLS** (``wa.py``) is the one model ``prefit.py`` refuses. :class:`WAPLSState` fits and predicts exactly as
``wa.fit_predict``. Its unit vocabulary is stored by unit key.

**Files.** States are written by ``prefit.save_state``, which pickles any object once, gzip with mtime 0. They are
loaded by :func:`load_extra`, which refuses a sha256 other than the pin, and a name, seed or type other than the unit.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.models.microbe import prefit as PF

DESCRIPTIVE = ("log_tn", "log_doc", "log_no3")          # deviations 02 §4.2
EXTRA_PARTS = ("P:timeout", "P:reserve", "G:timeout")


class ExtraError(RuntimeError):
    """An extra (strongest-simple-baseline) state is missing, changed or not the requested unit."""


def _d(x):
    return json.loads(x) if isinstance(x, str) else x


def members(name: str) -> list:
    return name[4:].split("+") if name.startswith("ens_") else [name]


# ------------------------------------------------------------------------------------------------ WA-PLS state
@dataclass
class WAPLSState:
    name: str
    seed: int
    targets: list
    units: np.ndarray                                   # unit keys of the training vocabulary
    fits: dict = field(default_factory=dict)            # target -> (wapls fit dict, n components)
    meta: dict = field(default_factory=dict)


def fit_wapls(design, train_ids, *, targets) -> WAPLSState:
    """``wa.fit_predict("wa_pls", ...)`` up to the prediction: same vocabulary, transform, component choice and fit."""
    from sentinel.models.microbe import wa as WA
    from sentinel.models.microbe.niche import unit_table

    p = dict(WA.DEFAULTS)
    train_ids = np.asarray(train_ids)
    ut = unit_table(design)
    Ctr = ut.counts[ut.rows(train_ids)]
    vocab = np.flatnonzero(np.asarray((Ctr > 0).sum(0)).ravel() >= p["min_events"])
    Ytr = WA.sqrt_abundance(Ctr, vocab)
    dom = design.samples.loc[train_ids, "domain_id"].astype(str).to_numpy()
    st = WAPLSState("wa_pls", 0, list(targets), ut.units[vocab],
                    meta={"n_train": int(len(train_ids)),
                          "train_ids_sha256": hashlib.sha256("|".join(map(str, train_ids)).encode()).hexdigest()})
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
    C = sparse.hstack([C, sparse.csr_matrix((C.shape[0], 1))]).tocsr()   # a zero column for a unit the design lacks
    cols = np.where(pos >= 0, pos, C.shape[1] - 1)
    Y = WA.sqrt_abundance(C, cols)
    out = pd.DataFrame(np.nan, index=pd.Index(np.asarray(ids), name="sample_id"), columns=list(st.targets))
    for t, (fit, m) in st.fits.items():
        out[t] = WA.wapls_predict(fit, Y, m)
    return out


# ------------------------------------------------------------------------------------------------ fit / load / predict
def fit_extra(name: str, design, train_ids, *, targets, seed: int = 0, n_jobs: int = 4, params: dict | None = None):
    if name == "wa_pls":
        return fit_wapls(design, train_ids, targets=targets)
    return PF.fit_state(name, design, train_ids, targets=targets, seed=seed, n_jobs=n_jobs, params=params)


def load_extra(path, sha256: str, *, name: str, seed: int):
    path = Path(path)
    if not path.is_file():
        raise ExtraError(f"pinned extra state {path} is missing")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != str(sha256).lower():
        raise ExtraError(f"pinned extra state {path} differs from its pin")
    st = pickle.loads(gzip.decompress(raw))
    if not isinstance(st, (PF.State, WAPLSState)) or st.name != name or int(st.seed) != int(seed):
        raise ExtraError(f"pinned extra state {path} does not hold {name} seed {seed}")
    return st


def predict_extra(st, design, ids) -> pd.DataFrame:
    if isinstance(st, WAPLSState):
        return predict_wapls(st, design, ids)
    return PF.predict_state(st, design, ids)


# ------------------------------------------------------------------------------------------------ the unit plan
def main_models(fr: dict, family: str) -> list:
    """The models the main pre-fit plan fits on every target of a family."""
    from sentinel.models.microbe import geo_look as GEO

    if family == "P":
        names = [fr["model"]["name"], *fr["model"]["comparators"]]
    else:
        mg = fr["model_geo"]
        names = GEO.model_names(mg, GEO.tier0_choice(mg["track"]))
    out: list = []
    for n in names:
        out += [x for x in members(n) if x not in out]
    return out


def baselines(fr: dict, family: str) -> dict:
    """{target: strongest simple baseline} of a family, as frozen."""
    blk = fr["model"] if family == "P" else fr["model_geo"]
    return {t: v["model"] for t, v in _d(blk["strongest_simple_baseline"]).items()}


def extra_units(fr: dict) -> list:
    """The extra (family, route, model, seed, targets, params, track) units, before expansion over domains. Raises
    when a non-descriptive target's baseline is an ensemble or a model with no path here."""
    from sentinel.models.microbe import archv2 as AV

    out = []
    fams = (("P", ("timeout", "reserve")),) + ((("G", ("timeout",)),) if fr.get("model_geo") else ())
    for fam, routes in fams:
        track = fr["model"]["track"] if fam == "P" else fr["model_geo"]["track"]
        main = set(main_models(fr, fam))
        by_model: dict = {}
        for t, m in baselines(fr, fam).items():
            if t in DESCRIPTIVE or m in main:
                continue
            if m.startswith("ens_") or not (m == "wa_pls" or m in PF.B_SUPPORTED or m in PF.VM_SUPPORTED):
                raise ExtraError(f"{fam}:{t}: the baseline {m} has no pre-fit path (deviations 02 §4)")
            by_model.setdefault(m, []).append(t)
        for route in routes:
            params = {} if route == "timeout" else {"descriptors": False}
            for m in sorted(by_model):
                for s in ((0, 1, 2) if AV.stochastic(m) else (0,)):
                    out.append({"family": fam, "route": route, "model": m, "seed": s, "targets": by_model[m],
                                "params": params, "track": track})
    return out


def baseline_source(fr: dict, family: str) -> dict:
    """{target: ("main" | "extra" | "descriptive", model)} for every target of a family."""
    main = set(main_models(fr, family))
    out = {}
    for t, m in baselines(fr, family).items():
        out[t] = ("descriptive", m) if t in DESCRIPTIVE else (("main", m) if m in main else ("extra", m))
    return out


def predict_pinned_extra(fr: dict, family: str, route: str, name: str, design, folds, mans: dict):
    """(seed-mean frame, {seed: frame}) of an extra model on the test rows of ``folds``, from pinned states only.
    Every fold must hold the same seed set."""
    man = mans[f"{family}:{route}"]
    base = PF._manifest_file(fr["prefit"]["dir"])
    by_seed: dict = {}
    for f in folds:
        g = f.name.split("domain=")[1]
        ents = sorted((e for e in man["units"].values() if e["family"] == family and e["route"] == route
                       and e["domain"] == g and e["model"] == name), key=lambda e: int(e["seed"]))
        if not ents:
            raise ExtraError(f"no pinned extra state for {family}:{route} {name} in domain {g}")
        for e in ents:
            st = load_extra(base / e["path"], e["sha256"], name=name, seed=int(e["seed"]))
            by_seed.setdefault(int(e["seed"]), []).append(predict_extra(st, design, f.test))
    frames = {s: pd.concat(v) for s, v in by_seed.items()}
    seeds = sorted(frames)
    if any(not frames[s].index.equals(frames[seeds[0]].index) for s in seeds):
        raise ExtraError(f"{name}: the seeds do not cover the same rows")
    return sum(frames[s] for s in seeds) / len(seeds), frames


# ------------------------------------------------------------------------------------------------ scoring on the look
def ssb_compare(records: dict, n_boot: int = 2000) -> dict:
    """The candidate against its strongest simple baseline, as for every other reference of the look.

    ``records`` is {key: (y, candidate, baseline, domain, site)}, holding the non-descriptive hypotheses of one
    family. The comparison is paired, at the site and domain units. Holm runs across the keys, per unit.
    ``holm_both`` needs both rejections and a positive difference."""
    from sentinel.eval.bootstrap import holm_bonferroni
    from sentinel.models.microbe import evaluate as E

    out, pv = {}, {"site": {}, "domain": {}}
    for k, (y, pc, pb, dom, site) in records.items():
        a = E.paired_vs(y, pc, pb, dom, site, n_boot=n_boot)
        b = E.paired_vs(y, pc, pb, dom, dom, n_boot=n_boot)
        out[k] = {"diff": a["diff"], "ci_site": [a["ci_low"], a["ci_high"]], "p_site": a["p_value"],
                  "ci_domain": [b["ci_low"], b["ci_high"]], "p_domain": b["p_value"]}
        pv["site"][str(k)] = a["p_value"]
        pv["domain"][str(k)] = b["p_value"]
    rej = {u: holm_bonferroni({k: v for k, v in pv[u].items() if np.isfinite(v)}) for u in pv}
    for k, v in out.items():
        v["holm_both"] = bool(rej["site"].get(str(k)) and rej["domain"].get(str(k)) and v["diff"] > 0)
    return out


def predict_baselines(fr: dict, family: str, route: str, design, folds, mans: dict, xmans: dict):
    """The strongest simple baseline of every non-descriptive target, from its pinned states.

    A main model comes from the main manifests (``seed_rule.predict_pinned_seeds``); an extra one comes from the
    deviations-02 manifests (``xmans``, keyed like ``mans``: ``P:timeout``).

    Returns:
    - the seed-mean frame, one column per target;
    - {seed: frame}, where seed s holds each target's baseline at seed s, or at its only seed if the baseline is
      deterministic;
    - {target: seeds of its baseline}, the seeds ruling B4 pairs with."""
    from sentinel.models.microbe import seed_rule as SR

    means, per = {}, {}
    for t, (kind, m) in baseline_source(fr, family).items():
        if kind == "descriptive":
            continue
        if kind == "main":
            mean, fs = SR.predict_pinned_seeds(fr, family, route, m, design, folds, mans)
        else:
            mean, fs = predict_pinned_extra(fr, family, route, m, design, folds, xmans)
        means[t] = mean[t]
        per[t] = {s: f[t] for s, f in fs.items()}
    seeds = sorted({s for v in per.values() for s in v})
    by_seed = {s: pd.DataFrame({t: (v[s] if s in v else v[min(v)]) for t, v in per.items()}) for s in seeds}
    return pd.DataFrame(means), by_seed, {t: sorted(v) for t, v in per.items()}
