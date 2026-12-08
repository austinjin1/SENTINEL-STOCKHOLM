# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""G1c, G2c and G1c-Ta (round-3 amendment §6; ``round3_config.json`` ``comparators.simple``): the round-2 G1 / G2
recipe — the frozen ``gso_mt.gbm_ref.GBMRef``, its members, early stopping, refit and prediction — in the common
schema, fitted inside each LORO fold and SELECTED per target on pooled LORO-dev at seed 0.

**Inputs** (the T-E schema substitutes of ``configs/hydromet_sota/v2/schema_variant.yaml``):
* G1c — :func:`sentinel.hydromet_sota.r3.schema_gbm.schema_featureset`: the frozen causal features of the 11 site-cell
  forcing channels, the 40 schema statics, the frozen calendar harmonics and the 4 solar channels;
* G1c-Ta — the parsimony control: the same with only the air-temperature-derived dynamic features (``tmean_c``,
  ``tmax_c``, ``tmin_c`` and their causal trailing features, the trailing anomaly and the DO saturation at the trailing
  air temperature) + statics + calendar + solar;
* G2c — G1c + the frozen physics inputs (the prior-parameter equilibrium temperature from the site-cell forcing and its
  trailing means, DO saturation at it) + the frozen stacked inputs (log Q, T min, T max and DO max, cross-fitted by
  basin group inside the fold's fit sites; ``add_stacks``).

**Rows:** the fold's ``V2Train`` (``r3.rtd.fold_v2``, grab form): every pool row outside region k is offered, the
early-stopping groups stop every member (the frozen inner rows), and time-less grab rows enter with missing hour
features, as in round 2 (A4).

**Candidates** per primary target: form x grid point — derived at (max_rows_per_site, grab share) in :data:`GRID3`,
direct at max_rows_per_site in :data:`DIRECT_CAPS`. Lead ruling (a), 2026-12-08: :data:`GRID3` is the FULL product of
the round-2 grid's grab shares {0.5, 0.25} and the row caps {1000, 3000, all} (6 points, the round-2 points first), and
the direct form is tried at every cap: 9 candidates per target, all counted in ``configs_tried``. Each candidate is a
frozen ``GBMRef`` with that member fixed (early-stopped on the inner rows, refitted on fit + inner rows with its
iteration count); members are shared through the frozen ``MemberCache``.

**Selection** (:func:`select`): per target, the lowest pooled six-fold LORO-dev MSE / Var(observation) on the cells
every candidate of the variant predicts, with the 60-day rule after the intersection; ties go to the earlier
candidate (derived first, grid order), the round-2 tie rule.
"""

from __future__ import annotations

import numpy as np

from ...models.hydromet.features import FeatureSet
from ..gso_mt import data as VD
from ..gso_mt import gbm_ref as G
from ..gso_mt.solar import SOLAR_CHANNELS
from . import schema_gbm as SG

VARIANTS = ("g1c", "g2c", "g1c_ta")
GRID_R2 = ((3000, 0.5), (3000, 0.25), (1000, 0.5))                      # the round-2 grid (gso_mt.gbm_ref.GRID)
ROW_CAPS = (3000, 1000, None)                                            # {3000, 1000, all}
# lead ruling (a), 2026-12-08: the FULL product of the round-2 grid's shares and the row caps, round-2 points first
GRID3 = tuple(dict.fromkeys(GRID_R2 + tuple((c, s) for c in ROW_CAPS for s in (0.5, 0.25))))
DIRECT_CAPS = ROW_CAPS
CANDIDATES = tuple([("derived", c, s) for c, s in GRID3] + [("direct", c, None) for c in DIRECT_CAPS])
TARGETS = {"temp_c_mean": ("T_mean", "tw"), "temp_c_7dadm": ("T_7dadm", "d7"), "do_mgl_mean": ("DO_mean", "do_mean"),
           "do_mgl_min": ("DO_min", "do_min")}
TA_PREFIXES = ("f_tmean_c_", "f_tmax_c_", "f_tmin_c_", "f_solar_")
TA_NAMES = ("f_tmean_anom_m30_m365", "f_dosat_air_m7")


def cand_name(c) -> str:
    form, cap, share = c
    cap_s = "all" if cap is None else str(cap)
    return f"{form}_{cap_s}" + ("" if share is None else f"_{share:g}")


def restrict_ta(fs: FeatureSet) -> FeatureSet:
    keep = [k for k, n in enumerate(fs.dyn_names) if n.startswith(TA_PREFIXES) or n in TA_NAMES]
    return FeatureSet(fs.dyn[:, :, keep], [fs.dyn_names[k] for k in keep], fs.static, fs.cal, fs.lag)


def variant_featureset(variant: str, r, v2f, lcfg, seed: int, *, te_prior: dict, log=print, cache=None):
    """(FeatureSet, stack info). ``r``: :class:`r3.rtd.R3V2`; ``v2f``: the fold's V2Train (stacks are fold-internal)."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    fs = SG.schema_featureset(r.v2.data.forc, r.static, r.v2.solar, r.v2.data.dates)
    if variant == "g1c_ta":
        return restrict_ta(fs), {}
    if variant == "g1c":
        return fs, {}
    from ..thermox import physics as TP

    elev = r.static["elev_m"].to_numpy()
    te = TP.te_prior(r.v2.data.forc, elev, r.v2.solar[:, :, SOLAR_CHANNELS.index("cloud_ratio")], prior=te_prior)
    fs = G.physics_features(fs, te=te, elev_m=elev)
    fs, _stacks, sinfo = G.add_stacks(v2f, fs, lcfg, seed, log=log, n_folds=5, max_rows_per_site=1000, cache=cache)
    return fs, sinfo


def fixed_of(c) -> dict:
    form, cap, share = c
    if form == "derived":
        return {"selected": {v: ["derived", cap, share] for v in VD.PRIMARY},
                "selected_inst": {"T": [cap, share], "DO": [cap, share]}}
    return {"selected": {v: ["direct", cap, None] for v in VD.PRIMARY}, "selected_inst": {}}


def fit_candidate(variant: str, c, v2f, fs, scales, lcfg, seed: int, *, cache=None, log=print):
    ref = G.GBMRef(f"{variant}.{cand_name(c)}", lcfg, grid=GRID3, seed=seed, fixed=fixed_of(c))
    ref.fit(v2f, fs, scales, log=log, cache=cache)
    return ref


def predict_scored(ref, fs, idx, T: int) -> dict:
    """Raw-unit daily predictions of the four primary targets at ``idx`` over the whole frame."""
    need = np.ones((len(idx), T), bool)
    p = ref.predict_daily(fs, np.asarray(idx, int), need, need)
    j = VD.DAILY.index
    return {"tw": p[:, :, j("T_mean")], "d7": p[:, :, j("T_7dadm")], "dmax": p[:, :, j("T_max")],
            "do_mean": p[:, :, j("DO_mean")], "do_min": p[:, :, j("DO_min")]}


def select(folds: dict, min_days: int = 60) -> dict:
    """``folds``: fold -> {"obs": target -> (n, T), "cands": candidate name -> {pred key -> (n, T)}}. Returns, per
    target, the pooled LORO-dev MSE / Var of every candidate on the common cells and the selected candidate."""
    names = None
    out = {}
    for tgt, (_, key) in TARGETS.items():
        sq, obs_all = {}, []
        for fold, d in folds.items():
            ns = list(d["cands"])
            names = ns if names is None else names
            if ns != names:
                raise ValueError(f"fold {fold}: candidates {ns} differ from {names}")
            m = np.isfinite(d["obs"][tgt])
            for p in d["cands"].values():
                m &= np.isfinite(p[key])
            m &= (m.sum(1) >= min_days)[:, None]
            o = d["obs"][tgt][m].astype("float64")
            obs_all.append(o)
            for n, p in d["cands"].items():
                sq.setdefault(n, []).append((p[key][m].astype("float64") - o) ** 2)
        o = np.concatenate(obs_all)
        if o.size < 2:
            out[tgt] = {"selected": None, "scores": {}, "n_cells": int(o.size)}
            continue
        var = float(np.var(o))
        scores = {n: float(np.mean(np.concatenate(sq[n])) / var) for n in names}
        best = min(names, key=lambda n: (scores[n], names.index(n)))      # ties: the earlier candidate
        out[tgt] = {"selected": best, "scores": scores, "n_cells": int(o.size)}
    return out
