# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Data of SatWQ-Atlas (orbit_round3_amendment.md §2.3, §4): one table of dev_v5m rows and dev_v6a AquaCorr rows.

**Rows.**
- **dev_v5m rows** keep their stamped labels and their view-S water pixels (v1's arrays). They take view A from the
  dev_v6a join (``view_a.parquet``) when one exists.
- **dev_v6a AquaCorr rows** (``rows.parquet``) have view A only.

**Shared columns.** Every row carries the frozen split columns (role, block, tblock, cell, buffer_excluded,
in_lake, waterbody), so v1's ``fit_and_inner`` applies unchanged.

**Store.** Every acquisition read is in one array set (``acq.parquet``): rows, history members and view-A sources.
- ρ is the AquaCorr window median **as stored**, with λ the SRF centroid (:mod:`.srf`). The ``rrs_*`` columns are on
  the reflectance (ρ) scale, not Rrs (sr⁻¹). On the 22,389 dev rows with a view-A join, the median ratio of AquaCorr
  to Sen2Cor ρ is 0.69 (B02), 0.85 (B03) and 0.81 (B04); π·value would give 2.2–2.7. Amendment §2.3's "ρ = π·Rrs"
  assumed the columns held Rrs; its intent, one ρ scale for both views, needs no factor (reported to the lead
  2026-12-08). The MDN_B comparators take Rrs = ρ / π.
- **Fill-value guard:** a band with |ρ| > :data:`RHO_MAX` (2.0) is missing. One S2A SWIR2 median is 9.97e36, and no
  other value exceeds 1.92. Without the guard, asinh(ρ / 0.01) overflows in float32 and the loss becomes NaN.
- side inputs: asinh(std / 0.01) and cv (clipped to [0, 10]), zero for a missing band.
- window pixels, geometry, sensor and date.

**Cells** (:func:`cells`; §2.3 items 6–7):
- **fit:** v1's fit cell over the whole table.
- **inner:** the dev_v5m inner rows only. Early stopping uses v1's inner cell. AquaCorr rows in inner blocks are
  neither fitted nor used for stopping.
- **sel:** ``valxval_lake`` dev_v5m rows (common rows with v1).
- **sel_landsat:** val-role Landsat AquaCorr rows dated 2022–2023, in-lake (the K2 analogue of Test-L).

**Ablation (A-a), S2 only.** It keeps S2 fit rows and S2 history members only.

Nothing here reads a protected row. dev_v5m is read through ``orbit_v2.devm.load``, which runs its guards, and
dev_v6a through :func:`load_v6a`, which checks its hashes and the gate rows.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ...core import paths
from ..orbit import data as D
from ..orbit import features as F1
from ..orbit import pipeline as PL
from ..orbit import satwq as V1
from . import atlas as A
from . import devv6a as V
from . import srf as SRF

TARGETS = ("chla", "secchi", "tss", "turbidity")
SELECT = ("chla", "secchi")
N_SLOTS = V.N_SLOTS
H_SLOTS = V.H_NEAR + V.H_FAR
RHO_MAX = 2.0                 # fill-value guard on the view-A / member reflectance (see the module docstring)
P_VIEW_DROP = 0.3
P_SET_DROP = 0.3
LANDSAT = ("L5", "L7", "L8", "L9")
SPLIT_COLS = ("role", "block", "tblock", "cell", "buffer_excluded", "in_lake", "waterbody")


class AtlasDataError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------- loading

def load_v6a(d: Path = V.OUT) -> dict:
    """dev_v6a artefacts after their recorded sha256 and the §4.5 audit fields are checked."""
    d = Path(d)
    info = json.loads((d / "info.json").read_text())
    for name, sha in info["sha256"].items():
        if V.sha_file(d / name) != sha:
            raise AtlasDataError(f"{d / name}: content differs from the hash recorded at the build")
    for name, rep in info["audit"].items():
        if any(v for k, v in rep.items() if k != "n_ids"):
            raise AtlasDataError(f"dev_v6a audit of {name} is not clean: {rep}")
    out = {k: pd.read_parquet(d / f"{k}.parquet") for k in ("rows", "acq", "targets", "history", "view_a")}
    if out["rows"].protected.astype(bool).any():
        raise AtlasDataError("dev_v6a rows hold a protected row")
    out["info"] = info
    return out


@dataclass
class Store:
    """Per-acquisition arrays (view A of rows, view-A sources and history members)."""
    matchup_id: np.ndarray
    refl: np.ndarray          # [M, N_SLOTS] ρ = π·Rrs (NaN = no band)
    lam: np.ndarray           # [M, N_SLOTS] SRF centroid
    side: np.ndarray          # [M, N_SLOTS, 2]
    wvp: np.ndarray           # [M]
    geo: np.ndarray           # [M, N_GEO]: cos SZA, cos VZA, cos RAA, sensor one-hot
    day: np.ndarray           # [M] days since epoch
    doy: np.ndarray           # [M, 2]
    sensor: np.ndarray        # [M] str
    bid: np.ndarray | None = None

    def index_of(self, ids) -> np.ndarray:
        pos = pd.Series(np.arange(len(self.matchup_id)), index=self.matchup_id)
        ids = np.asarray(ids, np.int64)
        out = np.full(len(ids), -1, np.int64)
        ok = np.isin(ids, self.matchup_id)
        out[ok] = pos.loc[ids[ok]].to_numpy()
        return out


def sensor_onehot(sensor) -> np.ndarray:
    s = np.asarray([SRF.S2_ALIAS.get(str(x), str(x)) for x in np.asarray(sensor)])
    return np.stack([(s == k) for k in A.SENSORS], 1).astype(np.float32)


def doy_sc(dates) -> np.ndarray:
    d = pd.to_datetime(pd.Series(np.asarray(dates)))
    s, c = F1.doy_harmonics(d.dt.dayofyear.to_numpy())
    return np.stack([s, c], 1).astype(np.float32)


def make_store(acq: pd.DataFrame, table: dict, voc: dict | None = None) -> Store:
    nm = np.stack([acq[f"nm_{k}"].to_numpy(float) for k in range(N_SLOTS)], 1)
    med = np.stack([acq[f"med_{k}"].to_numpy(float) for k in range(N_SLOTS)], 1)
    std = np.stack([acq[f"std_{k}"].to_numpy(float) for k in range(N_SLOTS)], 1)
    cv = np.stack([acq[f"cv_{k}"].to_numpy(float) for k in range(N_SLOTS)], 1)
    ok = np.isfinite(nm) & np.isfinite(med) & (np.abs(np.nan_to_num(med, nan=np.inf)) <= RHO_MAX)
    rho = np.where(ok, med, np.nan).astype(np.float32)          # the stored values are ρ (module docstring)
    side = np.stack([np.where(ok, np.arcsinh(np.clip(np.nan_to_num(std), -1e6, 1e6) / V1.REFL_SCALE), 0.0),
                     np.where(ok, np.clip(np.nan_to_num(cv), 0.0, 10.0), 0.0)], -1).astype(np.float32)
    lam = SRF.view_a_lambda(acq.sensor.to_numpy(), np.where(ok, nm, np.nan), table)
    geo = np.concatenate([np.stack([np.cos(np.radians(acq.sza.to_numpy(float))),
                                    np.cos(np.radians(acq.vza.to_numpy(float))),
                                    np.cos(np.radians(acq.raa.to_numpy(float)))], 1),
                          sensor_onehot(acq.sensor)], 1)
    day = V._day(acq.date)
    bid = None if voc is None else SRF.view_a_bids(acq.sensor.to_numpy(), np.where(ok, nm, np.nan), table, voc)
    return Store(acq.matchup_id.to_numpy(np.int64), rho, lam, side, acq.window_valid_pixels.to_numpy(np.float32),
                 np.nan_to_num(geo).astype(np.float32), day, doy_sc(acq.date), acq.sensor.astype(str).to_numpy(), bid)


@dataclass
class AtlasTable:
    df: pd.DataFrame          # one row per Atlas row: kind, key, split columns, date, sensor, geometry, targets
    y_log: np.ndarray         # [N, T] log10 (NaN = no value)
    s_idx: np.ndarray         # [N] row of the v1 pixel arrays (-1 = no view S)
    a_idx: np.ndarray         # [N] store row of view A (-1 = none)
    h_idx: np.ndarray         # [N, H_SLOTS] store rows of history members (-1 = empty slot)
    h_dt: np.ndarray          # [N, H_SLOTS] member date − row date (days)
    store: Store
    pix: dict                 # v1 pixel arrays of the dev rows (refl, n_pix, offsets) and their λ
    targets: tuple = TARGETS
    meta: dict = field(default_factory=dict)


def assemble(dev: pd.DataFrame, pix: dict, v6: dict, table: dict, *, targets=TARGETS, voc: dict | None = None
             ) -> AtlasTable:
    """The Atlas table from the dev_v5m table / pixels and the dev_v6a artefacts (``load_v6a``)."""
    rows, acq, tg, hist, va = v6["rows"], v6["acq"], v6["targets"], v6["history"], v6["view_a"]
    store = make_store(acq, table, voc)
    nd = len(dev)
    plat = dev.platform.astype(str).map(lambda p: SRF.S2_ALIAS.get(p, p)).to_numpy()
    gd = np.stack([np.cos(np.radians(dev.sun_zenith.to_numpy(float))),
                   np.cos(np.radians(dev.view_zenith.to_numpy(float))),
                   np.cos(np.radians(dev.sun_azimuth.to_numpy(float) - dev.view_azimuth.to_numpy(float)))], 1)
    a = pd.DataFrame({"kind": "dev", "key": dev.row_id.astype(str).to_numpy(), "sensor": plat,
                      "date": pd.to_datetime(dev.date).to_numpy(), **{c: dev[c].to_numpy() for c in SPLIT_COLS}})
    b = pd.DataFrame({"kind": "aq", "key": rows.matchup_id.astype(str).to_numpy(), "sensor": rows.sensor.astype(str),
                      "date": pd.to_datetime(rows.date).to_numpy(), **{c: rows[c].to_numpy() for c in SPLIT_COLS}})
    df = pd.concat([a, b], ignore_index=True)
    df["buffer_excluded"] = df.buffer_excluded.astype(bool)
    df["in_lake"] = df.in_lake.astype(bool)
    y = np.full((len(df), len(targets)), np.nan)
    for j, t in enumerate(targets):
        y[:nd, j] = np.log10(dev[t].to_numpy(float))
        y[nd:, j] = np.log10(rows[t].to_numpy(float))
    s_idx = np.concatenate([np.arange(nd), np.full(len(rows), -1)])
    a_idx = np.full(len(df), -1, np.int64)
    vmap = pd.Series(va.matchup_id.to_numpy(np.int64), index=va.row_id.astype(str))
    has = a.key.isin(vmap.index).to_numpy()
    a_idx[:nd][has] = store.index_of(vmap.loc[a.key[has]].to_numpy())
    a_idx[nd:] = store.index_of(rows.matchup_id.to_numpy(np.int64))
    if (a_idx[nd:] < 0).any():
        raise AtlasDataError("an AquaCorr row has no spectra in acq.parquet")
    pos = {(k, key): i for i, (k, key) in enumerate(zip(df.kind, df.key))}
    t2row = np.array([pos.get((k, str(key)), -1) for k, key in zip(tg.kind, tg.key)], np.int64)
    h_idx = np.full((len(df), H_SLOTS), -1, np.int64)
    h_dt = np.zeros((len(df), H_SLOTS), np.float32)
    if len(hist):
        r = t2row[hist.t.to_numpy(np.int64)]
        ok = r >= 0
        s = hist.slot.to_numpy(np.int64)[ok]
        h_idx[r[ok], s] = store.index_of(hist.member.to_numpy(np.int64)[ok])
        h_dt[r[ok], s] = hist.dt_days.to_numpy(np.float32)[ok]
    geo = np.zeros((len(df), A.N_GEO), np.float32)
    geo[:nd, :3] = np.nan_to_num(gd)
    geo[:nd, 3:] = sensor_onehot(plat)
    geo[nd:] = store.geo[a_idx[nd:]]
    df["doy_s"], df["doy_c"] = doy_sc(df.date).T
    vpix = {"refl": pix["refl"], "n_pix": pix["n_pix"], "offsets": pix["offsets"],
            "lam": PL.lam_matrix(dev.platform.to_numpy())}
    meta = {"n_dev": nd, "n_aq": int(len(rows)), "geo": geo,
            "s_bid": None if voc is None else SRF.view_s_bids(dev.platform.to_numpy(), voc)}
    return AtlasTable(df, y, s_idx, a_idx, h_idx, h_dt, store, vpix, tuple(targets), meta)


def cells(tab: AtlasTable, *, s2_only: bool = False) -> dict:
    """Fit, inner and selection masks over the Atlas table (see the module docstring)."""
    df = tab.df
    fit, inner = F1.fit_and_inner(df, "base")
    dev = (df.kind == "dev").to_numpy()
    anyy = np.isfinite(tab.y_log).any(1)
    fit = fit & anyy
    if s2_only:
        fit &= df.sensor.isin(V.S2).to_numpy()
    role, tb = df.role.astype(str).to_numpy(), df.tblock.astype(str).to_numpy()
    lake, ok = df.in_lake.to_numpy(bool), ~df.buffer_excluded.to_numpy(bool)
    return {"fit": fit, "inner": inner & dev, "sel": dev & (role == "val") & (tb == "val") & lake & ok,
            "sel_landsat": (~dev) & df.sensor.isin(LANDSAT).to_numpy() & (role == "val") & (tb == "val") & lake & ok}


# ------------------------------------------------------------------------------------------------ batching

class AtlasSet:
    """Batches of Atlas rows for ``orbit_v2.train.run_epochs_ema`` and ``orbit.satwq.predict_mixture``.

    ``rows``: indices into the table; ``y``: standardised log10 targets [len(rows), T].
    Inference switches are attributes, because predict_mixture passes no augmentation:
    - ``view_a_off``: ablation (A-d);
    - ``history_off``;
    - ``members_s2_only``: ablation (A-a).
    """

    def __init__(self, tab: AtlasTable, rows: np.ndarray, y_std: np.ndarray, *, view_a_off: bool = False,
                 history_off: bool = False, members_s2_only: bool = False, onehot: bool = False):
        self.tab, self.rows = tab, np.asarray(rows, np.int64)
        self.y = np.asarray(y_std, np.float32)
        if len(self.y) != len(self.rows):
            raise AtlasDataError("targets and rows differ in length")
        self.view_a_off, self.history_off, self.members_s2_only, self.onehot = (view_a_off, history_off,
                                                                                members_s2_only, onehot)
        p = tab.pix
        z = np.zeros((len(p["n_pix"]), 1), np.float32)
        self.vs = V1.Batchable(p["refl"], p["n_pix"], p["offsets"], p["lam"], z, z, np.zeros((len(z), 1), np.float32))
        self.s2_member = np.isin(tab.store.sensor, V.S2)

    def __len__(self):
        return len(self.rows)

    def batch(self, idx, device, *, train=False, rng=None, aug=None):
        aug = aug or {}
        idx = np.asarray(idx)
        r = self.rows[idx]
        tab = self.tab
        C = len(r)
        t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)  # noqa: E731
        has_s = tab.s_idx[r] >= 0
        has_a = (tab.a_idx[r] >= 0) & (not self.view_a_off)
        if train:
            both = has_s & has_a
            ds = rng.random(C) < aug.get("p_view_drop", P_VIEW_DROP)
            da = rng.random(C) < aug.get("p_view_drop", P_VIEW_DROP)
            clash = both & ds & da
            keep_s = rng.random(C) < 0.5
            ds = np.where(clash, ~keep_s, ds)
            da = np.where(clash, keep_s, da)
            has_s = has_s & ~(both & ds)
            has_a = has_a & ~(both & da)
        xb = {"geo": t(tab.meta["geo"][r]), "doy": t(tab.df[["doy_s", "doy_c"]].to_numpy(np.float32)[r])}
        si = np.flatnonzero(has_s)
        if si.size:
            v1aug = {k: v for k, v in aug.items() if k in ("p_pixel_subset", "mult_noise", "add_noise",
                                                          "band_add_noise", "p_rgbn", "p_band_drop")}
            sb, _, _ = self.vs.batch(tab.s_idx[r[si]], device, train=train, rng=rng, aug=v1aug)
            xb.update(s_rows=t(si, torch.long), s_refl=sb["refl"], s_lam=sb["lam"], s_band_mask=sb["band_mask"],
                      s_pix_mask=sb["pix_mask"], s_offsets=sb["offsets"])
            if self.onehot:
                xb["s_bid"] = t(tab.meta["s_bid"][tab.s_idx[r[si]]], torch.long)
        ai = np.flatnonzero(has_a)
        if ai.size:
            xb.update(self._acq(tab.a_idx[r[ai]], t, "a"))
            xb["a_rows"] = t(ai, torch.long)
        if not self.history_off:
            hi = tab.h_idx[r].copy()
            if self.members_s2_only:
                hi[(hi >= 0) & ~self.s2_member[np.maximum(hi, 0)]] = -1
            if train:
                hi[rng.random(C) < aug.get("p_set_drop", P_SET_DROP)] = -1
            owner, slot = np.nonzero(hi >= 0)
            if owner.size:
                mem = hi[owner, slot]
                xb.update(self._acq(mem, t, "m"))
                dt_y = tab.h_dt[r][owner, slot] / 365.25
                meta = np.concatenate([tab.store.geo[mem], dt_y[:, None], tab.store.doy[mem]], 1)
                xb.update(m_meta=t(meta), m_owner=t(owner, torch.long), m_slot=t(slot, torch.long),
                          n_slots=H_SLOTS)
        y = self.y[idx]
        return xb, t(np.nan_to_num(y)), t(np.isfinite(y))

    def _acq(self, k, t, p):
        st = self.tab.store
        refl, lam = st.refl[k], st.lam[k]
        mask = np.isfinite(refl) & np.isfinite(lam)
        out = {f"{p}_refl": t(np.nan_to_num(refl)), f"{p}_lam": t(np.nan_to_num(lam, nan=500.0)),
               f"{p}_mask": t(mask, torch.bool), f"{p}_side": t(st.side[k]), f"{p}_wvp": t(st.wvp[k])}
        if self.onehot:
            out[f"{p}_bid"] = t(st.bid[k], torch.long)
        return out
