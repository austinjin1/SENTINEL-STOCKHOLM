# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Atlas parity comparators (orbit_round3_amendment.md §3 item 2; A4 parity; A5). Building blocks only: nothing here
reads a file, and every function takes the Atlas table (``atlas_data.AtlasTable``), so a comparator sees the same
rows, inputs and targets as the arm.

**Inputs.**
- *view A, harmonised* (:func:`view_a_frame`): the ACOLITE window medians, as stored (ρ scale), in 7 harmonised slots
  (coastal, blue, green, red, NIR, SWIR1, SWIR2). A slot the sensor lacks is NaN. The frame also carries the matching
  std and cv, the window pixel count, the sensor one-hot, cos SZA / VZA / RAA and DOY sin / cos.
- *view S* (:func:`view_s_frame`): v1's tabular features of the dev rows (``orbit.features.image_features`` +
  ``context_features``), NaN for AquaCorr rows.
- *history summaries* (:func:`history_frame`): per harmonised slot, the median, IQR, p10 and p90 of the history
  members' ρ. There is no count.

**Families.** Each family is fitted on the Atlas fit rows, stopped early on the Atlas inner rows (GBM) and selected
on validation by the stamped rule (``orbit_v2.comparators.select_member``).
- **GBM** (v1's 16-configuration grid; 3-seed bags; a 9-seed bag for the selected member, R-14):
  - ``pooled``: view A harmonised + view S rw3 bands + sensor one-hot + geometry + DOY. A missing band is NaN.
  - ``pooled+hist``: ``pooled`` plus the history summaries.
  - ``v1+viewA``: v1's GBM features (lat / lon included, as the stamped family) plus view A harmonised.
  - ``pooled_s2only`` (descriptive, for the (A-a) interaction of §8): ``pooled`` fitted on S2 rows only. It is
    never selectable.
- **MDN_B** (``orbit_v2.comparators.JointMDN``, 10 inits; iterations {5k, 10k, 20k} × {linear, log} input ×
  {single, joint} head × {published, candidate} read-out, as R-14). Inputs are Rrs (ρ / π):
  - ``acolite_S2``, ``acolite_L89``, ``acolite_L57``: one sensor group's own bands, fitted and predicted on that
    group's rows;
  - ``acolite_pooled``: the six common harmonised slots (blue … SWIR2);
  - ``acolite_pooled+hist``: ``acolite_pooled`` plus the history summaries.
- **R-10 average:** the validation-selected MDN_B and GBM members of these expanded families, equal weight in log10.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from ..orbit import features as F1
from ..orbit_v2 import comparators as CMP
from . import atlas as A
from . import atlas_data as AD

SLOTS = ("coastal", "blue", "green", "red", "nir", "swir1", "swir2")
COMMON = SLOTS[1:]
SLOT_RANGES = {"coastal": (425, 455), "blue": (455, 525), "green": (525, 600), "red": (620, 700),
               "nir": (750, 900), "swir1": (1500, 1750), "swir2": (2050, 2350)}
SENSOR_GROUPS = {"S2": ("S2A", "S2B"), "L89": ("L8", "L9"), "L57": ("L5", "L7")}
GBM_FEATURE_SETS = ("pooled", "pooled+hist", "v1+viewA")
GBM_DESCRIPTIVE = ("pooled_s2only",)
MDN_INPUTS = ("acolite_S2", "acolite_L89", "acolite_L57", "acolite_pooled", "acolite_pooled+hist")


class ParityError(RuntimeError):
    pass


def slot_of(lam_nm: float) -> str | None:
    for s, (lo, hi) in SLOT_RANGES.items():
        if lo <= lam_nm < hi:
            return s
    return None


def _slot_arrays(st: AD.Store, k: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ρ, std-side and cv-side in the 7 harmonised slots for store rows ``k`` (-1 = none) -> [N, 7] each."""
    n = len(k)
    rho = np.full((n, len(SLOTS)), np.nan, np.float32)
    sd = np.full((n, len(SLOTS)), np.nan, np.float32)
    cv = np.full((n, len(SLOTS)), np.nan, np.float32)
    ok = k >= 0
    kk = k[ok]
    lam, refl, side = st.lam[kk], st.refl[kk], st.side[kk]
    rows = np.flatnonzero(ok)
    for j in range(lam.shape[1]):
        for s_i, s in enumerate(SLOTS):
            lo, hi = SLOT_RANGES[s]
            m = np.isfinite(lam[:, j]) & (lam[:, j] >= lo) & (lam[:, j] < hi) & np.isfinite(refl[:, j])
            rho[rows[m], s_i] = refl[m, j]
            sd[rows[m], s_i] = side[m, j, 0]
            cv[rows[m], s_i] = side[m, j, 1]
    return rho, sd, cv


def view_a_frame(tab: AD.AtlasTable) -> pd.DataFrame:
    rho, sd, cv = _slot_arrays(tab.store, tab.a_idx)
    X = {f"a_{s}": rho[:, i] for i, s in enumerate(SLOTS)}
    X.update({f"a_{s}_sd": sd[:, i] for i, s in enumerate(SLOTS)})
    X.update({f"a_{s}_cv": cv[:, i] for i, s in enumerate(SLOTS)})
    wvp = np.full(len(tab.a_idx), np.nan, np.float32)
    wvp[tab.a_idx >= 0] = tab.store.wvp[tab.a_idx[tab.a_idx >= 0]]
    X["a_log_wvp"] = np.log1p(wvp)
    g = tab.meta["geo"]
    X.update({"cos_sza": g[:, 0], "cos_vza": g[:, 1], "cos_raa": g[:, 2]})
    X.update({f"sensor_{s}": g[:, 3 + i] for i, s in enumerate(A.SENSORS)})
    X["doy_sin"], X["doy_cos"] = tab.df.doy_s.to_numpy(float), tab.df.doy_c.to_numpy(float)
    return pd.DataFrame(X)


def view_s_frame(tab: AD.AtlasTable, dev: pd.DataFrame, pix: dict, *, rw3_only: bool = False) -> pd.DataFrame:
    """v1 tabular features of the dev rows (first ``n_dev`` table rows), NaN for AquaCorr rows."""
    nd = tab.meta["n_dev"]
    if len(dev) != nd:
        raise ParityError("the dev table differs from the one the Atlas table was built from")
    f = F1.image_features(dev, pix)
    if not rw3_only:
        f = pd.concat([f, F1.context_features(dev)], axis=1)
    else:
        f = f[[c for c in f.columns if c.startswith("rw3_")]]
    out = pd.DataFrame(np.nan, index=np.arange(len(tab.df)), columns=f.columns)
    out.iloc[:nd] = f.to_numpy(float)
    return out


def nanpercentile_axis1(a: np.ndarray, qs) -> np.ndarray:
    """``np.nanpercentile(a, qs, axis=1)`` (linear interpolation) for a [N, S, K] array, vectorised: NaN sorts last,
    so the k-th finite value of a row is at sorted position k. All-NaN rows give NaN. [len(qs), N, K]."""
    s = np.sort(a, axis=1)
    n = np.isfinite(a).sum(axis=1)                                         # [N, K]
    out = np.full((len(qs), a.shape[0], a.shape[2]), np.nan, np.float64)
    for i, q in enumerate(qs):
        pos = np.maximum(n - 1, 0) * (q / 100.0)
        lo = np.floor(pos).astype(np.int64)
        hi = np.minimum(lo + 1, np.maximum(n - 1, 0))
        vlo = np.take_along_axis(s, lo[:, None, :], axis=1)[:, 0, :].astype(np.float64)
        vhi = np.take_along_axis(s, hi[:, None, :], axis=1)[:, 0, :].astype(np.float64)
        v = vlo + (vhi - vlo) * (pos - lo)
        out[i] = np.where(n > 0, v, np.nan)
    return out


def history_frame(tab: AD.AtlasTable) -> pd.DataFrame:
    """Per harmonised slot: median, IQR, p10, p90 of the members' ρ (NaN without members). No count."""
    N, S = tab.h_idx.shape
    rho = np.full((N, S, len(SLOTS)), np.nan, np.float32)
    flat = tab.h_idx.reshape(-1)
    r, _, _ = _slot_arrays(tab.store, flat)
    rho[:] = r.reshape(N, S, len(SLOTS))
    q = nanpercentile_axis1(rho, (10, 25, 50, 75, 90))                   # [5, N, 7]
    X = {}
    for i, s in enumerate(SLOTS):
        X[f"h_{s}_med"] = q[2, :, i]
        X[f"h_{s}_iqr"] = q[3, :, i] - q[1, :, i]
        X[f"h_{s}_p10"] = q[0, :, i]
        X[f"h_{s}_p90"] = q[4, :, i]
    return pd.DataFrame(X)


def gbm_frame(name: str, va: pd.DataFrame, vs: pd.DataFrame, vs_rw3: pd.DataFrame, hist: pd.DataFrame) -> pd.DataFrame:
    if name in ("pooled", "pooled_s2only"):
        return pd.concat([va, vs_rw3], axis=1)
    if name == "pooled+hist":
        return pd.concat([va, vs_rw3, hist], axis=1)
    if name == "v1+viewA":
        return pd.concat([vs, va[[f"a_{s}" for s in SLOTS]]], axis=1)
    raise ParityError(f"unknown GBM feature set {name!r}")


def mdn_matrix(name: str, tab: AD.AtlasTable, hist: pd.DataFrame | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(Rrs inputs [N, F], rows the member predicts [N] bool)."""
    st, k = tab.store, tab.a_idx
    has = k >= 0
    sensor = tab.df.sensor.astype(str).to_numpy()
    if name.startswith("acolite_") and name[8:] in SENSOR_GROUPS:
        grp = SENSOR_GROUPS[name[8:]]
        rows = has & np.isin(sensor, list(grp))
        X = np.full((len(k), AD.N_SLOTS), np.nan)
        X[rows] = st.refl[k[rows]] / np.pi
        X = X[:, np.isfinite(X[rows]).mean(0) >= 0.5] if rows.any() else X[:, :0]
        return X, rows
    rho, _, _ = _slot_arrays(st, k)
    X = rho[:, [SLOTS.index(s) for s in COMMON]] / np.pi
    if name == "acolite_pooled":
        return X, has
    if name == "acolite_pooled+hist":
        if hist is None:
            raise ParityError("history summaries needed")
        return np.concatenate([X, hist.to_numpy(float)], 1), has
    raise ParityError(f"unknown MDN_B input {name!r}")


def gbm_members() -> list[tuple[str, int]]:
    return [(fs, j) for fs in GBM_FEATURE_SETS for j in range(len(CMP.GBM_GRID))]


def mdn_members() -> list[tuple[str, int, bool, str]]:
    return list(itertools.product(MDN_INPUTS, CMP.MDN_ITERS, CMP.MDN_XLOG, CMP.MDN_HEADS))


def gbm_name(fs: str, j: int) -> str:
    return f"v3gbm[{fs}|g{j:02d}]"


def mdn_name(inp: str, n_iter: int, x_log: bool, head: str, readout: str) -> str:
    return f"v3mdn_b[{inp}|{n_iter // 1000}k|{'log' if x_log else 'lin'}|{head}|{readout}]"


def fill_inputs(X: np.ndarray, fit_rows: np.ndarray, fill: dict | None = None) -> tuple[np.ndarray, dict]:
    """Missing inputs -> fit-row column medians (as orbit_v2.comparators.mdn_inputs)."""
    if fill is None:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fill = {"median": np.nan_to_num(np.nanmedian(X[fit_rows], axis=0)).tolist()}
    f = np.asarray(fill["median"], float)
    return np.where(np.isfinite(X), X, f[None, :]), fill
