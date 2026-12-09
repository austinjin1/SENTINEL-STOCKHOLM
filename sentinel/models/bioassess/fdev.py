# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M5-F UK development design (protocol ``bioassess_f_protocol.md`` §9.4) and the comparator features of the
comparator table (``docs/preregistration/bioassess_f_comparators.md``).

Design: the M5-X X-U development design restricted to the allowed UK rows. One fold per Environment Agency area
``g``. Pseudo-test of ``g``: invertebrate rows of ``pool_fit`` sites in ``g`` dated 2016-2020 with at least one F-Z
primary label. Training pool of ``g``: allowed UK rows (invertebrate and diatom-only) dated up to 2015-12-31, outside
``g``, farther than 1 km from every pseudo-test station of ``g`` and in no location cluster of one. No French row
exists in this design. Every fit passes ``UKDev.assert_fit_ids`` (which calls ``ftrack.assert_fit_ids`` first).

Nothing here reads a French file, a locked row or a label of a disallowed UK row: the design comes from
``fdata.load_uk_allowed`` only.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from sentinel.core import paths
from sentinel.models.bioassess import fdata as FD
from sentinel.models.bioassess import ftrack as F

UKDEV_TRAIN_TO = dt.date(2015, 12, 31)
UKDEV_TEST_FROM = dt.date(2016, 1, 1)
UKDEV_TEST_TO = dt.date(2020, 12, 31)
TRACK = "F-Z"
GUARD_DESIGN = "dev"            # ftrack design name; the F-Z pool of ftrack is the same in both designs
MIN_TAXON_ROWS = 10
RF_MAX_ROWS = 60000
TABPFN_MAX_ROWS = 6000
TABPFN_TAXA = {"invertebrate": 300, "diatom": 150}
TABPFN_MAX_COLS = 500
EPT = ("Ephemeroptera", "Plecoptera", "Trichoptera")
UKDEV_DIR = paths.RUNS_ROOT / "bioassess" / "f_track" / "ukdev"


def fold_tag(area: str) -> str:
    """Fold name written in checkpoint records of this design."""
    return f"ukdev:{area}"


def _uk_roles() -> pd.Series:
    """site_id -> role of the M5 UK split (metadata only), as in ``ftrack.uk_allowed``."""
    from sentinel.models.bioassess import uk as UK

    P = paths.processed("uk_ea_ecology")
    sites = pd.read_parquet(P / "sites.parquet", columns=["site_id", "assemblage", "waterbody_type", "lat", "lon"])
    sites = sites.assign(site_id=sites["site_id"].astype(str))
    inv = sites[(sites["assemblage"] == "invertebrate") & (sites["waterbody_type"] != "WBES")]
    return UK.uk_site_roles(inv)


@dataclass
class UKDev:
    """The UK development design over an ``fdata.MADesign`` of allowed UK rows."""

    D: FD.MADesign
    role: pd.Series                                   # row key -> site role (invertebrate rows), else None
    primary: tuple = FD.PRIMARY[TRACK]
    _cache: dict = field(default_factory=dict)

    @classmethod
    def build(cls, D: FD.MADesign | None = None, roles: pd.Series | None = None) -> "UKDev":
        D = D or FD.load_uk_allowed()
        S = D.samples
        if not S["source"].isin(["uk", "ukd"]).all() or not S["uk_allowed"].all():
            raise F.FitGuardError("the UK development design holds allowed UK rows only")
        roles = _uk_roles() if roles is None else roles
        role = S["station"].astype(str).map(roles).where(S["has_inv"].to_numpy(bool))
        return cls(D, role)

    # ---------------------------------------------------------------------------------------------- rows
    def _dates(self) -> np.ndarray:
        return pd.to_datetime(self.D.samples["date"]).dt.date.to_numpy()

    def _period(self) -> np.ndarray:
        d = self._dates()
        return (d >= UKDEV_TEST_FROM) & (d <= UKDEV_TEST_TO)

    def test_mask(self) -> np.ndarray:
        S = self.D.samples
        lab = self.D.Y[list(self.primary)].notna().any(axis=1).to_numpy()
        return (S["source"] == "uk").to_numpy() & S["has_inv"].to_numpy(bool) & self._period() \
            & (self.role == "pool_fit").to_numpy() & lab & S["region"].notna().to_numpy()

    @property
    def areas(self) -> list:
        S = self.D.samples
        return sorted(S.loc[self.test_mask(), "region"].astype(str).unique())

    def test_ids(self, area: str) -> pd.Index:
        S = self.D.samples
        return S.index[self.test_mask() & (S["region"].astype(str) == area).to_numpy()]

    def context_ids(self, area: str) -> pd.Index:
        """Region-context candidates of the mirror rule (§9.1): the allowed invertebrate rows of the held-out area
        in its pseudo-test period. Inputs only; no label of these rows is read by a model."""
        S = self.D.samples
        return S.index[(S["source"] == "uk").to_numpy() & S["has_inv"].to_numpy(bool) & self._period()
                       & (S["region"].astype(str) == area).to_numpy()]

    def training_ids(self, area: str) -> pd.Index:
        if area in self._cache:
            return self._cache[area]
        from sklearn.neighbors import BallTree

        from sentinel.eval.splits import EARTH_RADIUS_KM

        S = self.D.samples
        pool = S.index.isin(F.training_ids(S, TRACK, None, GUARD_DESIGN))
        ok = pool & (self._dates() <= UKDEV_TRAIN_TO) & ~(S["region"].astype(str) == area).to_numpy()
        te = self.test_ids(area)
        if len(te) == 0:
            raise ValueError(f"area {area!r} has no pseudo-test row")
        q = S.loc[te, ["lat", "lon"]].drop_duplicates().to_numpy(float)
        tree = BallTree(np.radians(q), metric="haversine")
        idx = np.flatnonzero(ok)
        dist, _ = tree.query(np.radians(S.iloc[idx][["lat", "lon"]].to_numpy(float)), k=1)
        ok[idx[dist[:, 0] * EARTH_RADIUS_KM <= F.BUFFER_KM]] = False
        ok &= ~S["location_id"].isin(set(S.loc[te, "location_id"])).to_numpy()
        out = S.index[ok]
        if len(out.intersection(te)):
            raise AssertionError("development training and pseudo-test rows overlap")
        self._cache[area] = out
        return out

    def assert_fit_ids(self, ids, area: str) -> None:
        """THE guard of this design: inside the F-Z pool of ``ftrack`` and inside the fold's development pool."""
        ids = pd.Index(ids)
        F.assert_fit_ids(ids, self.D.samples, TRACK, None, GUARD_DESIGN)
        bad = ids.difference(self.training_ids(area))
        if len(bad):
            raise F.FitGuardError(f"refusing to fit on {len(bad)} rows outside the UK development pool of {area!r} "
                                  f"(e.g. {list(bad[:3])})")

    def report(self) -> dict:
        S, Y = self.D.samples, self.D.Y
        out = {}
        for k, a in enumerate(self.areas):
            te, tr = self.test_ids(a), self.training_ids(a)
            out[a] = {"k": k, "n_test": int(len(te)), "n_test_clusters": int(S.loc[te, "location_id"].nunique()),
                      "n_context": int(len(self.context_ids(a))), "n_train": int(len(tr)),
                      "n_train_inv": int(S.loc[tr, "has_inv"].sum()),
                      "n_test_labelled": {c: int(Y.loc[te, c].notna().sum()) for c in self.primary},
                      "n_train_labelled": {c: int(Y.loc[tr, c].notna().sum()) for c in self.primary}}
        return out


# ------------------------------------------------------------------------------------------------ taxon blocks
class TaxonBlocks:
    """Sparse modality-sample x ``mixed_otu`` count matrices of a design (an index; taxa are chosen per fold)."""

    def __init__(self, D: FD.MADesign, key: str = "mixed_otu"):
        from scipy import sparse

        self.S = D.samples
        self.M, self.keys, self.cols, self.total, self.ntax, self.index = {}, {}, {}, {}, {}, {}
        for m in FD.MODALITIES:
            t = D.tokens[m].dropna(subset=[key])
            keys = pd.Index(sorted(t["key"].astype(str).unique()))
            cols = pd.Index(sorted(t[key].astype(str).unique()))
            M = sparse.csr_matrix((t["count"].to_numpy(float), (keys.get_indexer(t["key"].astype(str)),
                                                               cols.get_indexer(t[key].astype(str)))),
                                  shape=(len(keys), len(cols)))
            M.sum_duplicates()
            self.M[m], self.keys[m], self.cols[m] = M, keys, cols
            self.total[m] = np.asarray(M.sum(1)).ravel()
            self.ntax[m] = np.asarray((M > 0).sum(1)).ravel()
        kc = {"invertebrate": "inv_key", "diatom": "diatom_key"}
        for m in FD.MODALITIES:
            k = self.S[kc[m]]
            self.index[m] = pd.Series(self.keys[m].get_indexer(k.astype(object).where(k.notna(), "").astype(str)),
                                      index=self.S.index)
        self._idx = None
        self._tok = D.tokens["invertebrate"]

    def pos(self, m: str, ids) -> np.ndarray:
        """Row positions in the matrix of modality ``m`` (-1: the row has no sample of that modality)."""
        return self.index[m].reindex(pd.Index(ids)).to_numpy(np.int64)

    def prevalence(self, m: str, ids) -> pd.Series:
        r = self.pos(m, ids)
        A = self.M[m][r[r >= 0]]
        return pd.Series(np.asarray((A > 0).sum(0)).ravel(), index=self.cols[m])

    def raw_counts(self, m: str, ids, taxa, missing: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """(raw counts of ``taxa``, row-has-sample mask). The published MEMLM input form: no row-wise closure, so
        a taxon's value does not depend on the other taxa of its sample (comparator table §9, 2026-11-12T06:25Z)."""
        r = self.pos(m, ids)
        has = r >= 0
        out = np.full((len(r), len(taxa)), missing, float)
        if has.any() and len(taxa):
            out[has] = self.M[m][r[has]][:, self.cols[m].get_indexer(pd.Index(taxa))].toarray()
        return out, has

    def hellinger(self, m: str, ids, taxa, missing: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """(Hellinger values of ``taxa``: square root of the share of the sample total count, row-has-sample mask)."""
        r = self.pos(m, ids)
        has = r >= 0
        out = np.full((len(r), len(taxa)), missing, float)
        if has.any() and len(taxa):
            A = self.M[m][r[has]][:, self.cols[m].get_indexer(pd.Index(taxa))].toarray()
            tot = self.total[m][r[has]]
            with np.errstate(invalid="ignore", divide="ignore"):
                out[has] = np.sqrt(np.where(tot[:, None] > 0, A / tot[:, None], 0.0))
        return out, has

    def descriptors(self, m: str, ids, missing: float = np.nan) -> np.ndarray:
        """log10 total count and log10 number of taxa of the sample (M5-X count descriptors)."""
        r = self.pos(m, ids)
        has = r >= 0
        out = np.full((len(r), 2), missing, float)
        out[has, 0] = np.log10(np.maximum(self.total[m][r[has]], 1.0))
        out[has, 1] = np.log10(np.maximum(self.ntax[m][r[has]], 1.0))
        return out

    def indices(self, ids) -> np.ndarray:
        """Computed invertebrate indices (comparator table §5, F-Z): richness, EPT richness, EPT share (EPT taxa /
        all taxa), Shannon (natural log, on the relative abundance of the harmonised taxa). NaN without a sample."""
        if self._idx is None:
            t = self._tok.dropna(subset=["mixed_otu"])
            g = t.groupby(["key", "mixed_otu"], as_index=False).agg(count=("count", "sum"), order=("order", "first"))
            g["ept"] = g["order"].isin(EPT)
            tot = g.groupby("key")["count"].transform("sum")
            p = g["count"] / tot
            g["h"] = -(p * np.log(p.where(p > 0, 1.0)))
            a = g.groupby("key").agg(richness=("mixed_otu", "size"), ept_richness=("ept", "sum"), shannon=("h", "sum"))
            a["ept_share"] = a["ept_richness"] / a["richness"]
            self._idx = a[["richness", "ept_richness", "ept_share", "shannon"]].astype(float)
        k = self.S["inv_key"].reindex(pd.Index(ids))
        return self._idx.reindex(k.astype(object).where(k.notna(), "").astype(str)).to_numpy(float)


INDEX_COLS = ("richness", "ept_richness", "ept_share", "shannon")
# F-A / F-T index regressions (protocol §8 item 5; comparator table §5 and its addendum_11 line): the national indices
# delivered with the invertebrate operation (I2M2 7613 and its five component metrics 8054-8058, delivered as index
# results; IBGN 1000, the "equivalent" index 5910 and the large-river index 6951 where delivered) and with the
# attached diatom operation (IBD 5856, IPS 1022). Columns `didx_<code>` of the French design (`fdesign`).
DELIVERED_CODES = {"invertebrate": ("7613", "8054", "8055", "8056", "8057", "8058", "1000", "5910", "6951"),
                   "diatom": ("5856", "1022")}
DELIVERED_COLS = tuple(f"didx_{c}" for m in ("invertebrate", "diatom") for c in DELIVERED_CODES[m])
FRANCE_ONLY = ("idx_delivered_ols", "idx_delivered_ols_geo", "idx_delivered_rf", "idx_delivered_rf_geo")


def pool_prevalence_fit(TB: "TaxonBlocks", m: str, ids, taxa):
    """Pool prevalence of the feature ``taxa`` of modality ``m`` (protocol §9.1, lead ruling (f); §8 parity: "one extra
    column per feature taxon (the same grid, radius, leave-one-out and missing rule)").

    Built by the same code as BioSet-MA's token feature (`bioset_ma.PoolPrevalence`, `bioset_ma.DEFAULTS`). It uses the
    taxon lists and coordinates of the training rows ``ids`` only, one entry per distinct modality sample (first row's
    coordinates). Never a label, never a test input."""
    from sentinel.models.bioassess import bioset_ma as MA

    ids = pd.Index(ids)
    r = TB.pos(m, ids)
    ok = r >= 0
    pos, first = np.unique(r[ok], return_index=True)
    rows = ids[ok][first]
    S = TB.S.loc[rows]
    cols = TB.cols[m].get_indexer(pd.Index(taxa))
    P = (TB.M[m][pos][:, cols] > 0).toarray() if len(pos) and len(cols) else np.zeros((len(pos), len(cols)), bool)
    name_ids = np.where(P, np.arange(1, len(cols) + 1)[None, :], MA.PAD if hasattr(MA, "PAD") else 0)
    d = MA.DEFAULTS
    return MA.PoolPrevalence.fit(TB.keys[m][pos], S["lat"].to_numpy(float), S["lon"].to_numpy(float), name_ids, P,
                                 len(cols) + 1, cell_km=float(d["prevalence_cell_km"]),
                                 radius_km=float(d["prevalence_km"]), min_pool=int(d["prevalence_min_pool"]))


def pool_prevalence_columns(pp, TB: "TaxonBlocks", m: str, ids, taxa, missing: float = np.nan) -> np.ndarray:
    """[rows, taxa] prevalence of each feature taxon in the row's pool: the share of pool samples that list it.

    It uses the fitted `bioset_ma.PoolPrevalence` and BioSet-MA's own grid (`grid_cells`) and radius search. The
    leave-one-out is applied per taxon. A training row's own sample leaves the pool size (n − 1), and it leaves a
    taxon's count only if it lists that taxon. (`PoolPrevalence.lookup` subtracts the own sample from every queried
    name, because BioSet-MA queries only the names a sample lists. Here every feature taxon is queried.) A pool below
    the minimum, or a row without a sample of ``m``, gives ``missing``."""
    from sklearn.neighbors import BallTree

    from sentinel.eval.splits import EARTH_RADIUS_KM
    from sentinel.models.bioassess import bioset_ma as MA

    ids = pd.Index(ids)
    r = TB.pos(m, ids)
    out = np.full((len(ids), len(taxa)), missing, float)
    has = r >= 0
    if not has.any() or not len(taxa) or not len(pp.centres):
        return out
    S = TB.S.loc[ids[has]]
    row, col, clat, clon = MA.grid_cells(S["lat"].to_numpy(float), S["lon"].to_numpy(float), pp.cell_km)
    q, qidx = np.unique(np.column_stack([row, col]), axis=0, return_inverse=True)
    qidx = np.asarray(qidx).reshape(-1)
    qc = np.zeros((len(q), 2))
    qc[qidx, 0], qc[qidx, 1] = clat, clon
    nb = BallTree(np.radians(pp.centres), metric="haversine").query_radius(
        np.radians(qc), r=(pp.radius_km + 1e-6) / EARTH_RADIUS_KM)
    npool = np.array([float(pp.n[i].sum()) for i in nb])                       # [Q]
    counts = np.vstack([np.asarray(pp.counts[i].sum(0)).reshape(-1) for i in nb])[:, 1:len(taxa) + 1]   # [Q, T]
    keys = TB.keys[m][r[has]]
    own = np.fromiter((str(k) in pp.keys for k in keys), bool, len(keys)).astype(float)
    cols = TB.cols[m].get_indexer(pd.Index(taxa))
    present = (TB.M[m][r[has]][:, cols] > 0).toarray().astype(float)
    n_eff = npool[qidx] - own
    c = counts[qidx] - own[:, None] * present
    prev = np.clip(c / np.maximum(n_eff, 1.0)[:, None], 0.0, 1.0)
    out[has] = np.where((n_eff < pp.min_pool)[:, None], missing, prev)
    return out


@dataclass
class FFeaturizer:
    """Comparator features of the comparator table. Fitted on the labelled training rows of one fit; no label read.

    ``modalities``: taxon blocks used. ``descriptors``: count descriptors per used modality. ``numeric``: numeric
    context columns (missing = training median); an altitude column adds its missing flag. ``tokens``: source and
    field-protocol one-hots and the diatom offset. ``max_taxa``: per-modality cap (most prevalent). ``max_cols``:
    diatom taxa are dropped from the least prevalent until the column count fits. ``nan_blocks``: True = a missing
    assemblage block is NaN (TabPFN, LightGBM); False = 0 plus one indicator column per block that can be missing."""

    modalities: tuple = ("invertebrate",)
    descriptors: bool = True
    numeric: tuple = ()
    tokens: bool = False
    max_taxa: dict | None = None
    max_cols: int | None = None
    nan_blocks: bool = False
    taxon_form: str = "hellinger"              # "hellinger" (§1 shared rule) or "raw" (published MEMLM input form)
    prevalence: bool = False                   # one pool-prevalence column per feature taxon (§8 parity, §9.1)
    taxa_: dict = field(default_factory=dict)
    prev_: dict = field(default_factory=dict)
    fill_: dict = field(default_factory=dict)
    cats_: dict = field(default_factory=dict)
    flag_: dict = field(default_factory=dict)
    info_: dict = field(default_factory=dict)

    def _other_cols(self) -> int:
        n = 0
        for m in self.modalities:
            n += (2 if self.descriptors else 0) + (0 if self.nan_blocks else int(self.flag_.get(m, False)))
            n += len(self.taxa_.get(m, ())) if self.prevalence else 0
        n += len(self.numeric) + int("altitude_m" in self.numeric)
        if self.tokens:
            n += len(self.cats_["source"]) + sum(len(self.cats_["protocol_" + m]) for m in self.modalities)
            n += int("diatom" in self.modalities)
        return n

    def fit(self, TB: TaxonBlocks, ids, prevalence_ids=None) -> "FFeaturizer":
        """Fit on the labelled training rows ``ids``. ``prevalence_ids`` (review re-check R1): the rows the pool
        prevalence is built from, which must be the candidate's whole training pool of the fold
        (`bioset_ma.usable_ids` of the fold's training ids), not the rows labelled for one target. It is required
        when ``prevalence`` is set."""
        ids = pd.Index(ids)
        S = TB.S.loc[ids]
        for m in self.modalities:
            prev = TB.prevalence(m, ids)
            prev = prev[prev >= MIN_TAXON_ROWS].sort_values(ascending=False, kind="stable")
            cap = (self.max_taxa or {}).get(m)
            self.taxa_[m] = list(prev.index[:cap] if cap else prev.index)
            self.flag_[m] = bool((TB.pos(m, ids) < 0).any()) or m == "diatom"
        self.fill_ = {}
        for c in self.numeric + (("diatom_offset_days",) if self.tokens and "diatom" in self.modalities else ()):
            v = float(pd.to_numeric(S[c], errors="coerce").median())
            self.fill_[c] = v if np.isfinite(v) else 0.0
        if self.tokens:
            self.cats_ = {"source": sorted(S["source"].astype(str).unique())}
            for m in self.modalities:
                self.cats_["protocol_" + m] = sorted(S["protocol_" + m].dropna().astype(str).unique())
        self.info_ = {"n_taxa": {m: len(v) for m, v in self.taxa_.items()}, "diatom_taxa_dropped": 0}
        if self.prevalence:
            if prevalence_ids is None:
                raise ValueError("pool prevalence needs prevalence_ids: the candidate's whole training pool (R1)")
            self.prev_ = {m: pool_prevalence_fit(TB, m, prevalence_ids, self.taxa_[m]) for m in self.modalities}
            self.info_["prevalence_pool_rows"] = int(len(pd.Index(prevalence_ids)))
        if self.max_cols is not None:
            over = sum(len(v) for v in self.taxa_.values()) + self._other_cols() - int(self.max_cols)
            if over > 0:
                if "diatom" not in self.taxa_ or len(self.taxa_["diatom"]) < over:
                    raise ValueError("column limit cannot be met by dropping diatom taxa")
                self.taxa_["diatom"] = self.taxa_["diatom"][:-over]
                self.info_["diatom_taxa_dropped"] = int(over)
                self.info_["n_taxa"]["diatom"] = len(self.taxa_["diatom"])
        return self

    def transform(self, TB: TaxonBlocks, ids) -> np.ndarray:
        ids = pd.Index(ids)
        S = TB.S.loc[ids]
        miss = np.nan if self.nan_blocks else 0.0
        parts = []
        if self.taxon_form not in ("hellinger", "raw"):
            raise ValueError(f"taxon_form is 'hellinger' or 'raw', not {self.taxon_form!r}")
        for m in self.modalities:
            block = TB.hellinger if self.taxon_form == "hellinger" else TB.raw_counts
            H, has = block(m, ids, self.taxa_[m], miss)
            parts.append(H)
            if self.prevalence:
                parts.append(pool_prevalence_columns(self.prev_[m], TB, m, ids, self.taxa_[m], miss))
            if self.descriptors:
                parts.append(TB.descriptors(m, ids, miss))
            if not self.nan_blocks and self.flag_[m]:
                parts.append((~has).astype(float)[:, None])
        for c in self.numeric:
            x = pd.to_numeric(S[c], errors="coerce").to_numpy(float)
            bad = ~np.isfinite(x)
            parts.append(np.where(bad, self.fill_[c], x)[:, None])
            if c == "altitude_m":
                parts.append(bad.astype(float)[:, None])
        if self.tokens:
            parts.append(np.column_stack([(S["source"].astype(str) == k).to_numpy(float)
                                          for k in self.cats_["source"]]))
            for m in self.modalities:
                p = S["protocol_" + m].astype(object)
                if self.cats_["protocol_" + m]:
                    parts.append(np.column_stack([(p == k).to_numpy(float) for k in self.cats_["protocol_" + m]]))
            if "diatom" in self.modalities:
                x = pd.to_numeric(S["diatom_offset_days"], errors="coerce").to_numpy(float)
                x = np.where(S["diatom_key"].notna().to_numpy() & np.isfinite(x), x, self.fill_["diatom_offset_days"])
                parts.append(x[:, None])
        X = np.hstack(parts) if parts else np.zeros((len(ids), 0))
        if self.max_cols is not None and X.shape[1] > int(self.max_cols):
            raise AssertionError(f"{X.shape[1]} columns exceed the limit of {self.max_cols}")
        return X


# ------------------------------------------------------------------------------------------------ comparators
ALT_GEO = ("lat", "lon", "altitude_m")
# name -> (learner, featurizer keyword arguments). F-Z input sets by ``ftrack.FZ_INPUT_SETS`` (lead ruling (a)).
ML_SPECS = {
    "rf__community": ("rf", {}),
    "rf__coords": ("rf", {"numeric": F.FZ_INPUT_SETS["coords"]}),
    "rf__nocoords": ("rf", {"numeric": F.FZ_INPUT_SETS["nocoords"]}),
    "gbm__community": ("gbm", {"nan_blocks": True}),
    "gbm__coords": ("gbm", {"numeric": F.FZ_INPUT_SETS["coords"], "nan_blocks": True}),
    "gbm__nocoords": ("gbm", {"numeric": F.FZ_INPUT_SETS["nocoords"], "nan_blocks": True}),
    # fixed members of #8 ``ens_zs`` (lead ruling B2; comparator table §7): both assemblages, context without
    # coordinates, no count descriptors
    "b2_rf_zs": ("rf", {"modalities": FD.MODALITIES, "descriptors": False, "numeric": F.CONTEXT_COLS_NO_COORDS,
                        "tokens": True}),
    # Round-3 amendment §3.3 and stamp ruling B1. These train on every row, with no cap (A4).
    # `lgbm_full_tuned`: the strongest simple baseline (A5).
    "lgbm_full_tuned__community": ("lgbm_tuned", {"nan_blocks": True}),
    "lgbm_full_tuned__coords": ("lgbm_tuned", {"numeric": F.FZ_INPUT_SETS["coords"], "nan_blocks": True}),
    "lgbm_full_tuned__nocoords": ("lgbm_tuned", {"numeric": F.FZ_INPUT_SETS["nocoords"], "nan_blocks": True}),
    # `lgbm_full_tuned_2a`: the tuned GBM given the same inputs AND the same new signal S1 (FIC.3). The input set is
    # FIXED to both assemblages (diatom block missing where no diatom sample is attached), plus context and tokens.
    # (addendum_03, review F1: the pool-prevalence columns the candidate receives, one per feature taxon)
    "lgbm_full_tuned_2a__coords": ("lgbm_tuned", {"modalities": FD.MODALITIES, "numeric": F.FZ_INPUT_SETS["coords"],
                                                  "tokens": True, "nan_blocks": True, "prevalence": True}),
    "lgbm_full_tuned_2a__nocoords": ("lgbm_tuned", {"modalities": FD.MODALITIES, "tokens": True, "nan_blocks": True,
                                                    "numeric": F.FZ_INPUT_SETS["nocoords"], "prevalence": True}),
    # B1: the TabPFN v2 member of #8 `ens_zs` (and of `fzr_noset` / `fzr_swap`) is replaced by `lgbm_full_tuned`,
    # on the same inputs as the retired member.
    "b2_lgbm_zs": ("lgbm_tuned", {"modalities": FD.MODALITIES, "descriptors": False,
                                  "numeric": F.CONTEXT_COLS_NO_COORDS, "tokens": True, "nan_blocks": True}),
    # French tracks F-A / F-T (addendum_10). [community + context] = the closed context list of §9.1: day of year,
    # coordinates, altitude with its flag, and the source and field-protocol one-hots and the diatom offset (French
    # and UK rows train together, so the tokens are informative here, unlike the single-source UK design).
    "rf__cctx": ("rf", {"numeric": F.CONTEXT_COLS, "tokens": True}),
    "gbm__cctx": ("gbm", {"numeric": F.CONTEXT_COLS, "tokens": True, "nan_blocks": True}),
    "lgbm_full_tuned__cctx": ("lgbm_tuned", {"numeric": F.CONTEXT_COLS, "tokens": True, "nan_blocks": True}),
    "lgbm_full_tuned_2a__cctx": ("lgbm_tuned", {"modalities": FD.MODALITIES, "numeric": F.CONTEXT_COLS,
                                                "tokens": True, "nan_blocks": True, "prevalence": True}),
    # the fixed baseline members of #6 `ens_f` (comparator table §7; B1): both assemblages, the §9.1 context, no
    # count descriptors; trained on the candidate's own pool for the track
    "f_rf_member": ("rf", {"modalities": FD.MODALITIES, "descriptors": False, "numeric": F.CONTEXT_COLS,
                           "tokens": True}),
    "f_lgbm_member": ("lgbm_tuned", {"modalities": FD.MODALITIES, "descriptors": False, "numeric": F.CONTEXT_COLS,
                                     "tokens": True, "nan_blocks": True}),
}
# Multi-output RF (Kocev et al. 2013; comparator table §4; addendum_11): one forest per fold on every target column
# with >= 50 labelled training rows; [community] and [community + context] (F-A / F-T), and the F-Z input sets.
MO_RF_SPECS = {
    "mo_rf__community": {},
    "mo_rf__cctx": {"numeric": F.CONTEXT_COLS, "tokens": True},
    "mo_rf__coords": {"numeric": F.FZ_INPUT_SETS["coords"]},
    "mo_rf__nocoords": {"numeric": F.FZ_INPUT_SETS["nocoords"]},
}
MO_RF_MIN_ROWS = 50
# Comparator variants (protocol §8 "Comparator variants"; the protocol the lead accepted on 2026-12-08, recorded in the
# comparator table before any French fit). A variant name is an item-6 spec name with single-change suffixes, in this
# order: "+dia" (the diatom block, missing where no diatom sample), "+dionly" (diatom-only training rows too, their
# invertebrate block missing; implies "+dia"), "+prev" (the pool-prevalence columns, built on the candidate's pool),
# "+rd" (the 20 region descriptors, `fregion`), "+aux" (out-of-fold predictions of the §6.4 auxiliary targets by the
# same learner and settings; RF and yaml LightGBM only: for `lgbm_full_tuned` it is "not compared: cost", allowed
# because BioSet-MA takes auxiliary targets as outputs only), then at most one pool change: "@fr" (France-only pool,
# F-A / F-T) or "@nrsa" (UK + NRSA pool, F-Z).
VARIANT_FLAGS = ("+dia", "+dionly", "+prev", "+rd", "+aux")
VARIANT_POOLS = ("@fr", "@nrsa")
AUX_KINDS = ("rf", "gbm")                                   # learners that receive "+aux"


def parse_variant(name: str) -> tuple[str, frozenset, str | None]:
    """(base spec name, flags, pool: None | "fr" | "nrsa") of a variant name; the base must be an item-6 spec."""
    pool, core = None, name
    for p_ in VARIANT_POOLS:
        if core.endswith(p_):
            pool, core = p_[1:], core[: -len(p_)]
    flags, base = [], core
    for f in reversed(VARIANT_FLAGS):
        if base.endswith(f):
            flags.append(f)
            base = base[: -len(f)]
    if (base not in ML_SPECS and base not in MO_RF_SPECS) or base.startswith(("b2_", "f_")) or "_2a__" in base:
        raise KeyError(f"{name}: not a variant of an item-6 learner")
    if "".join(f for f in VARIANT_FLAGS if f in flags) + (f"@{pool}" if pool else "") != name[len(base):]:
        raise KeyError(f"{name}: variant suffixes out of order")
    if "+aux" in flags and (base in MO_RF_SPECS or ML_SPECS[base][0] not in AUX_KINDS):
        raise KeyError(f"{name}: '+aux' is defined for RF and yaml LightGBM only")
    if "+dionly" in flags:
        if pool:
            raise KeyError(f"{name}: '+dionly' with a pool change is not a defined variant")
        flags.append("+dia")
    return base, frozenset(flags), pool


def is_variant(name: str) -> bool:
    try:
        return name not in ML_SPECS and name not in MO_RF_SPECS and bool(parse_variant(name))
    except KeyError:
        return False


def spec_of(name: str) -> tuple[str, dict]:
    """(learner kind, FFeaturizer kwargs) of a spec or variant name."""
    if name in ML_SPECS:
        return ML_SPECS[name][0], dict(ML_SPECS[name][1])
    if name in MO_RF_SPECS:
        return "mo_rf", dict(MO_RF_SPECS[name])
    base, flags, _ = parse_variant(name)
    kind, kw = ("mo_rf", dict(MO_RF_SPECS[base])) if base in MO_RF_SPECS else (ML_SPECS[base][0],
                                                                                 dict(ML_SPECS[base][1]))
    if "+dia" in flags:
        kw["modalities"] = tuple(FD.MODALITIES)
    if "+prev" in flags:
        kw["prevalence"] = True
    return kind, kw


def variant_pool(name: str) -> str | None:
    return parse_variant(name)[2] if is_variant(name) else None


def all_rows(name: str) -> bool:
    """Models that train on every labelled row of the pool (diatom-only rows included)."""
    return name in MEMBERS_B2 + ALL_ROW_2A + MEMBERS_F or (is_variant(name) and "+dionly" in parse_variant(name)[1])


def france_only(name: str) -> bool:
    return name in FRANCE_ONLY or variant_pool(name) == "fr"
# Round-3 amendment §3.1 (A4: no row cap the candidate does not share).
# * RF and multi-output RF train on every labelled row; each tree draws a bootstrap of min(n, RF_MAX_SAMPLES) rows.
# * LightGBM, MEMLM, WA-PLS2, kNN-MAT, bio.infer and the index regressions use every row.
# * Only TabPFN keeps a context cap: the method's own limit, disclosed.
RF_MAX_SAMPLES = 60000
# `lgbm_full_tuned` (amendment §3.3): the yaml setting plus 23 seeded draws over this space, inner 3-fold CV grouped
# by region, early stopping on L2.
LGBM_SPACE = {"num_leaves": [31, 63, 127, 255], "learning_rate": [0.02, 0.05], "min_child_samples": [10, 20, 50, 100],
              "colsample_bytree": [0.1, 0.2, 0.3, 0.5], "subsample": [0.7, 0.8, 1.0], "reg_lambda": [0.0, 1.0, 10.0],
              "objective": ["regression", "huber"]}
LGBM_N_SETTINGS, LGBM_SPACE_SEED, LGBM_INNER_K, LGBM_MAX_TREES, LGBM_ES_ROUNDS = 24, 20261207, 3, 5000, 100
# MEMLM (reimplemented), published settings (comparator table §9, 2026-11-12T06:05Z and 06:25Z): three
# 1,000-tree ensembles stacked by a multiple linear regression whose weights come from an internal 5-fold CV.
# The input form is decided by measurement, so both forms are fitted on the measurement cell and only the
# stronger one is the comparator of record. The reduced-budget variant is never the comparator.
MEMLM_PARAMS = {"n_estimators": 1000, "min_samples_leaf": 3, "max_features": 0.3, "cv_folds": 5}
MEMLM_REDUCED = 300
MEMLM_SPECS = {                                  # name -> (taxon form, trees per member, is the comparator form?)
    "memlm__raw": ("raw", MEMLM_PARAMS["n_estimators"], True),
    "memlm__hellinger": ("hellinger", MEMLM_PARAMS["n_estimators"], True),
    "memlm_rb300__raw": ("raw", MEMLM_REDUCED, False),
    "memlm_rb300__hellinger": ("hellinger", MEMLM_REDUCED, False),
}
MEMLM_LABEL = {True: "MEMLM (reimplemented)",
               False: f"MEMLM reduced-budget variant ({MEMLM_REDUCED} trees, not the published setting)"}
SIMPLE = ("pool_mean", "month_clim", "rf_geography", "nearest_station")
TRANSFER = ("wapls2", "knn_mat")
# Assemblage variants of WA-PLS2 and kNN-MAT (comparator table §3, rulings §2.2): diatom-trained, and two-assemblage
# (the two Hellinger blocks side by side, each transformed on its own). They train on the labelled invertebrate rows
# that carry an attached diatom sample (invertebrate methods: no diatom-only rows, §8 parity table); a row to predict
# without a diatom sample takes the invertebrate variant's prediction.
TRANSFER_VARIANTS = {"wapls2_dia": ("wapls2", ("diatom",)), "wapls2_2a": ("wapls2", ("invertebrate", "diatom")),
                     "knn_mat_dia": ("knn_mat", ("diatom",)), "knn_mat_2a": ("knn_mat", ("invertebrate", "diatom"))}
INDEX_MODELS = ("idx_ols", "idx_ols_geo", "idx_rf", "idx_rf_geo")
# UK design: only the ``nocoords`` ensembles (comparator table §9, line of 2026-11-11T00:00Z)
# The two UK baseline ensembles of the 2026-11-11T00:00Z line both contained TabPFN v2: cancelled with every TabPFN
# role by the lead's ruling of 2026-12-08 (`docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208.md`, row e84863dd805e).
ENSEMBLES: dict = {}
MEMBERS_B2 = ("b2_rf_zs", "b2_lgbm_zs")              # stamp ruling B1 (was b2_tabpfn_zs)
ALL_ROW_2A = ("lgbm_full_tuned_2a__coords", "lgbm_full_tuned_2a__nocoords",   # train on every row, as the candidate
              "lgbm_full_tuned_2a__cctx")
MEMBERS_F = ("f_rf_member", "f_lgbm_member")          # #6 `ens_f` baseline members (B1): the candidate's pool
ENS_ZS = ("ma_zs",) + MEMBERS_B2                     # #8 = unweighted mean of these, per target
LGBM_TUNED = ("lgbm_full_tuned__community", "lgbm_full_tuned__coords", "lgbm_full_tuned__nocoords",
              "lgbm_full_tuned_2a__coords", "lgbm_full_tuned_2a__nocoords")
# reference set of the UK development design (comparator table §9, line of 2026-11-10): the comparator development
# table of gate G5 for this design is complete when each of these has stored seed-0 predictions for every area
UK_REFERENCES = SIMPLE + TRANSFER + INDEX_MODELS + ("rf__nocoords", "gbm__nocoords")   # TabPFN removed (e84863dd805e)
B2_POOL = "all"                 # members train on the rows of #7 (invertebrate and diatom-only rows)


def _strata(S: pd.DataFrame) -> np.ndarray:
    return (S["source"].astype(str) + "|" + S["region"].astype(str)).to_numpy()


def memlm_fit_predict(Xtr: np.ndarray, y: np.ndarray, Xte: np.ndarray, *, seed: int = 0, n_jobs: int = 5,
                      n_estimators: int | None = None, cv_folds: int | None = None,
                      info: dict | None = None) -> np.ndarray:
    """MEMLM of Sun, Holden & Birks 2024 (doi:10.5194/cp-20-2373-2024, §2), as the comparator table fixes it.

    Layer 1: random forest, extremely randomised trees and LightGBM, ``n_estimators`` trees each. Layer 2:
    multiple linear regression (with intercept) of the three members' predictions, its weights fitted on the
    members' **out-of-fold** predictions from an internal ``cv_folds``-fold cross-validation of the training rows
    (the paper's rule; equal weights would be averaging, which this is not). Members are then refitted on all
    training rows and the regression is applied to their test predictions. ``info`` receives the weights, the
    intercept and the per-member fit seconds — the cost figures the lead asked to see before the full run.
    """
    import time

    import lightgbm as lgb
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import KFold

    from sentinel.models.bioassess import xdev as XD  # shared LightGBM rules, comparator table §1

    n_est = int(n_estimators or MEMLM_PARAMS["n_estimators"])
    folds = int(cv_folds or MEMLM_PARAMS["cv_folds"])
    tree = {"n_estimators": n_est, "min_samples_leaf": MEMLM_PARAMS["min_samples_leaf"],
            "max_features": MEMLM_PARAMS["max_features"]}

    def members(s):
        return {
            "rf": RandomForestRegressor(**tree, random_state=s, n_jobs=n_jobs),
            "ert": ExtraTreesRegressor(**tree, random_state=s, n_jobs=n_jobs),
            "gbm": lgb.LGBMRegressor(**{**XD.GBM_PARAMS, "n_estimators": n_est}, random_state=s, n_jobs=n_jobs),
        }

    names = ("rf", "ert", "gbm")
    y = np.asarray(y, float)
    oof = np.full((len(y), len(names)), np.nan)
    secs = dict.fromkeys(names, 0.0)
    kf = KFold(n_splits=min(folds, max(2, len(y))), shuffle=True, random_state=seed)
    for k, (itr, iva) in enumerate(kf.split(Xtr)):
        ms = members(seed + 1000 * (k + 1))
        for j, nm in enumerate(names):
            t0 = time.time()
            oof[iva, j] = ms[nm].fit(Xtr[itr], y[itr]).predict(Xtr[iva])
            secs[nm] += time.time() - t0
    use = np.isfinite(oof).all(1)
    meta = LinearRegression().fit(oof[use], y[use])
    full, P = members(seed), np.empty((len(Xte), len(names)))
    for j, nm in enumerate(names):
        t0 = time.time()
        P[:, j] = full[nm].fit(Xtr, y).predict(Xte)
        secs[nm] += time.time() - t0
    if info is not None:
        info.update(memlm_n_estimators=n_est, memlm_cv_folds=int(kf.get_n_splits()),
                    memlm_weights=dict(zip(names, map(float, meta.coef_))),
                    memlm_intercept=float(meta.intercept_),
                    memlm_member_seconds={k: round(v, 1) for k, v in secs.items()},
                    memlm_fit_seconds=round(sum(secs.values()), 1))
    return meta.predict(P)


def knn_distance_predict(Xtr: np.ndarray, y: np.ndarray, Xte: np.ndarray, k: int = 10, chunk: int = 512) -> np.ndarray:
    """kNN-MAT: the k nearest training rows (Euclidean), inverse-distance weights. It is the prediction of
    `KNeighborsRegressor(n_neighbors=k, weights="distance")`, with deterministic ties (review F12):
    * the search is brute force, single-threaded;
    * among equal distances the lower training-row index wins (a stable sort);
    * a query with zero-distance neighbours takes their unweighted mean, as scikit-learn does."""
    Xtr, Xte, y = np.asarray(Xtr, float), np.asarray(Xte, float), np.asarray(y, float)
    k = min(int(k), len(Xtr))
    sq = (Xtr ** 2).sum(1)
    out = np.empty(len(Xte))
    for s in range(0, len(Xte), chunk):
        q = Xte[s:s + chunk]
        d2 = np.maximum((q ** 2).sum(1)[:, None] + sq[None, :] - 2.0 * q @ Xtr.T, 0.0)
        nn = np.argsort(d2, axis=1, kind="stable")[:, :k]
        dist = np.sqrt(np.take_along_axis(d2, nn, axis=1))
        with np.errstate(divide="ignore"):
            w = 1.0 / dist
        inf = np.isinf(w)
        rows = inf.any(1)
        w[rows] = inf[rows].astype(float)
        out[s:s + chunk] = (w * y[nn]).sum(1) / w.sum(1)
    return out


def parity_against_pool(model: str, parity: dict, n_rows_of_7: int, n_inv_rows_of_7: int,
                        n_pool_of_7: int, n_fr_inv_rows_of_7: int | None = None,
                        n_inv_dia_rows_of_7: int | None = None, n_dia_rows_of_7: int | None = None) -> None:
    """Amendment §3.2 (review F6). The comparator's training rows against the candidate's pool for the same fold and
    target, and its column blocks against the declared rule. Raises on any difference other than the declared method
    limits:
    * every-row models (`MEMBERS_B2`, `ALL_ROW_2A`) use the rows of #7;
    * invertebrate-input models use the invertebrate rows of #7 (stamped design rule);
    * TabPFN keeps its context limit;
    * the delivered-index regressions use the French invertebrate rows of #7 (declared method limit: the UK has no
      such columns; ``n_fr_inv_rows_of_7`` is then required);
    * a `_2a` model must carry both assemblages and the pool-prevalence columns (FIC.3);
    * a diatom-trained transfer variant (`*_dia`) uses every row of #7 with a diatom sample, diatom-only rows included
      (rulings §2.3 (i); review A2, addendum_17: ``n_dia_rows_of_7``); a two-assemblage variant (`*_2a` of §3) uses the
      invertebrate rows of #7 with a diatom sample (``n_inv_dia_rows_of_7``)."""
    n = int(parity.get("n_fit_rows", 0))
    want = n_rows_of_7 if all_rows(model) else n_inv_rows_of_7
    if france_only(model):
        if n_fr_inv_rows_of_7 is None:
            raise TypeError("parity of a France-only model needs n_fr_inv_rows_of_7")
        want = int(n_fr_inv_rows_of_7)
    if model in TRANSFER_VARIANTS:                            # declared variant rule: rows with a diatom sample
        if TRANSFER_VARIANTS[model][1] == ("diatom",):
            if n_dia_rows_of_7 is None:
                raise TypeError("parity of a diatom-trained variant needs n_dia_rows_of_7")
            want = int(n_dia_rows_of_7)
        else:
            if n_inv_dia_rows_of_7 is None:
                raise TypeError("parity of a two-assemblage variant needs n_inv_dia_rows_of_7")
            want = int(n_inv_dia_rows_of_7)
    if model in ML_SPECS and ML_SPECS[model][0] == "tabpfn":
        want = min(want, TABPFN_MAX_ROWS)
    if n != want:
        raise AssertionError(f"parity: {model} trained on {n} rows; the candidate's pool gives {want}")
    prev_variant = is_variant(model) and "+prev" in parse_variant(model)[1]
    if model in ALL_ROW_2A:
        b = parity.get("blocks") or {}
        if tuple(b.get("modalities") or ()) != tuple(FD.MODALITIES) or not b.get("prevalence"):
            raise AssertionError(f"parity: {model} lacks both assemblages or the pool-prevalence columns (FIC.3)")
    if model in ALL_ROW_2A or prev_variant:
        if parity.get("prevalence_pool_rows") != int(n_pool_of_7):   # re-check R1; always checked (addendum_09)
            raise AssertionError(f"parity: {model} pool prevalence built on {parity.get('prevalence_pool_rows')} "
                                 f"rows; the candidate's pool has {n_pool_of_7}")


def mo_rf_fit_predict(Xtr: np.ndarray, Ytr: np.ndarray, Xte: np.ndarray, *, seed: int = 0, n_jobs: int = 5,
                      info: dict | None = None) -> np.ndarray:
    """Multi-output RF of the comparator table §4 (Kocev et al. 2013). ``Ytr``: [n, k] labels, NaN = missing.

    * Each column is z-scored with its training rows' statistics; a missing label is 0 (the training mean) for the split
      search only.
    * yaml `rf` settings; each tree draws a bootstrap of min(n, 60,000) rows (amendment §3.1).
    * Leaf value of a target = the mean of the **observed** z-scored labels of that target over the training rows of the
      fit that fall in the leaf; where the leaf holds none, the tree's own leaf value. Prediction = mean over trees,
      back-transformed."""
    from sklearn.ensemble import RandomForestRegressor

    Ytr = np.asarray(Ytr, float)
    obs = np.isfinite(Ytr)
    mu = np.array([Ytr[obs[:, j], j].mean() for j in range(Ytr.shape[1])])
    sd = np.array([Ytr[obs[:, j], j].std() for j in range(Ytr.shape[1])])
    sd = np.where(sd > 0, sd, 1.0)
    Z = np.where(obs, (Ytr - mu) / sd, 0.0)
    n = len(Xtr)
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.3, n_jobs=n_jobs,
                               random_state=seed, max_samples=(RF_MAX_SAMPLES if n > RF_MAX_SAMPLES else None))
    rf.fit(Xtr, Z)
    out = np.zeros((len(Xte), Ytr.shape[1]))
    lt, le = rf.apply(Xtr), rf.apply(Xte)
    for t, est in enumerate(rf.estimators_):
        nl = est.tree_.node_count
        own = est.tree_.value[:, :, 0]
        val = np.empty((nl, Ytr.shape[1]))
        for j in range(Ytr.shape[1]):
            s = np.bincount(lt[:, t], weights=Z[:, j] * obs[:, j], minlength=nl)
            c = np.bincount(lt[:, t], weights=obs[:, j].astype(float), minlength=nl)
            val[:, j] = np.where(c > 0, s / np.maximum(c, 1.0), own[:, j])
        out += val[le[:, t]]
    out /= len(rf.estimators_)
    if info is not None:
        info.update(n_fit_rows=int(n), max_samples=(RF_MAX_SAMPLES if n > RF_MAX_SAMPLES else None),
                    n_targets=int(Ytr.shape[1]))
    return out * sd + mu


# §6.4 auxiliary targets (both windows where labels exist) and the F-T secondary means
AUX_ANALYTES = ("log10_tp_mg_l", "log10_ss_mg_l", "do_sat_pct", "log10_do_mg_l", "log10_bod5_mg_l", "log10_no2n_mg_l",
                "log10_ton_mg_l", "log10_nkj_mg_l", "temp_c", "log10_alk_mg_l")
AUX_COLUMNS = tuple(f"{a}__{w}" for a in AUX_ANALYTES for w in ("pm30d", "p365")) + \
    ("log10_cond25_us_cm__p365", "log10_chloride_mg_l__p365")
AUX_MIN_ROWS = 50
AUX_FOLDS = 5


def aux_oof_features(base: str, D, TB: "TaxonBlocks", pool_ids, test_ids, *, seed: int = 0, n_jobs: int = 4,
                     inner_groups: str = "region") -> pd.DataFrame:
    """The "+aux" block (comparator table §4): predictions of each auxiliary target (`AUX_COLUMNS` with at least
    AUX_MIN_ROWS labelled rows in the pool) by the same learner and settings (``base``). Training rows get out-of-fold
    predictions from 5 folds grouped by station (seed 0); the rows to predict get the fit on all training rows. One
    column per auxiliary target; rows = pool ∪ test rows. No label of a test row is read."""
    S = D.samples
    pool_ids, test_ids = pd.Index(pool_ids), pd.Index(test_ids)
    cols = [c for c in AUX_COLUMNS if int(np.isfinite(D.Y.loc[pool_ids, c].to_numpy(float)).sum()) >= AUX_MIN_ROWS]
    st = S.loc[pool_ids, "station"].astype(str)
    u = np.array(sorted(set(st)))
    perm = np.random.default_rng(seed).permutation(len(u))
    fold_of = {u[j]: i % AUX_FOLDS for i, j in enumerate(perm)}
    fold = st.map(fold_of).to_numpy()
    out = pd.DataFrame(np.nan, index=pool_ids.append(test_ids), columns=cols)
    for c in cols:
        for k in range(AUX_FOLDS):
            tr, te = pool_ids[fold != k], pool_ids[fold == k]
            if len(te):
                out.loc[te, c] = fit_predict(base, c, D, TB, tr, te, seed=seed, n_jobs=n_jobs, device="cpu",
                                             inner_groups=inner_groups)
        out.loc[test_ids, c] = fit_predict(base, c, D, TB, pool_ids, test_ids, seed=seed, n_jobs=n_jobs, device="cpu",
                                           inner_groups=inner_groups)
    return out


def lgbm_settings() -> list[dict]:
    """The 24 settings of `lgbm_full_tuned`, amendment §3.3. Setting 0 is the yaml `gbm` setting (tree count by early
    stopping); settings 1–23 are seeded draws. Identical to the K-GBM parity check's list."""
    from sentinel.models.bioassess import xdev as XD

    base = {k: v for k, v in XD.GBM_PARAMS.items() if k not in ("n_estimators", "verbose")}
    base.setdefault("objective", "regression")
    rng = np.random.default_rng(LGBM_SPACE_SEED)
    out = [base]
    while len(out) < LGBM_N_SETTINGS:
        s = {k: v[int(rng.integers(len(v)))] for k, v in LGBM_SPACE.items()}
        s = {**s, "subsample_freq": 1 if s["subsample"] < 1 else 0}
        if s not in out:
            out.append(s)
    return out


def lgbm_tuned_fit_predict(Xtr: np.ndarray, y: np.ndarray, groups, Xte: np.ndarray, *, seed: int = 0,
                           n_jobs: int = 5, info: dict | None = None) -> np.ndarray:
    """`lgbm_full_tuned` (amendment §3.3).
    * Every training row is used (no cap).
    * Inner CV: 3 folds grouped by ``groups`` (the region of each row), training rows only.
    * Each of the 24 settings is early-stopped on L2 (100 rounds, at most 5,000 trees); the setting with the lowest
      mean inner L2 wins (ties go to the lower index).
    * The winner is refit on all rows with n_trees = max(50, round(1.1 × its mean best iteration)). The floor of 50
      is the K-GBM check's (it binds only below a mean best iteration of 46; disclosed in addendum_01).

    ``info`` receives the chosen setting, its inner L2 and the seconds taken."""
    import time

    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold, KFold

    t0 = time.time()
    Xtr, Xte = np.asarray(Xtr, np.float32), np.asarray(Xte, np.float32)        # as in the K-GBM check
    y = np.asarray(y, float)
    groups = np.asarray(groups).astype(str)
    if len(np.unique(groups)) >= LGBM_INNER_K:
        splits = list(GroupKFold(n_splits=LGBM_INNER_K).split(Xtr, y, groups))
    else:                                                   # too few regions: seeded row folds, recorded
        splits = list(KFold(n_splits=LGBM_INNER_K, shuffle=True, random_state=seed).split(Xtr))
    sets = lgbm_settings()
    score = np.full((len(sets), len(splits)), np.nan)
    iters = np.zeros_like(score)
    for i, s in enumerate(sets):
        for k, (tr, va) in enumerate(splits):
            m = lgb.LGBMRegressor(**s, n_estimators=LGBM_MAX_TREES, random_state=seed, n_jobs=n_jobs, verbose=-1,
                                  metric="l2")
            m.fit(Xtr[tr], y[tr], eval_set=[(Xtr[va], y[va])],
                  callbacks=[lgb.early_stopping(LGBM_ES_ROUNDS, first_metric_only=True, verbose=False)])
            score[i, k] = float(m.best_score_["valid_0"]["l2"])
            iters[i, k] = int(m.best_iteration_ or LGBM_MAX_TREES)
    mean = score.mean(1)
    best = int(np.argmin(mean))                             # argmin returns the first, i.e. the lower index on ties
    n_trees = max(50, int(round(1.1 * float(iters[best].mean()))))
    final = lgb.LGBMRegressor(**sets[best], n_estimators=n_trees, random_state=seed, n_jobs=n_jobs, verbose=-1)
    pred = final.fit(Xtr, y).predict(Xte)
    if info is not None:
        info.update(lgbm_tuned={"setting": int(best), "params": sets[best], "n_trees": n_trees,
                                "inner_l2": float(mean[best]), "inner_grouped": len(np.unique(groups)) >= LGBM_INNER_K,
                                "n_rows": int(len(y)), "seconds": round(time.time() - t0, 1)})
    return pred


def rf_fit_predict(Xtr: np.ndarray, y: np.ndarray, Xte: np.ndarray, *, seed: int = 0, n_jobs: int = 5) -> np.ndarray:
    """RF on every labelled row (amendment §3.1). Each tree draws a bootstrap of min(n, RF_MAX_SAMPLES) rows: a
    per-tree sample size, not a row cap. Below RF_MAX_SAMPLES this is exactly the yaml RF of `xdev`."""
    from sklearn.ensemble import RandomForestRegressor

    from sentinel.models.bioassess import xdev as XD
    n = len(y)
    ms = RF_MAX_SAMPLES if n > RF_MAX_SAMPLES else None
    m = RandomForestRegressor(**XD.RF_PARAMS, max_samples=ms, n_jobs=n_jobs, random_state=seed)
    return m.fit(Xtr, y).predict(Xte)


def cost_probes_logged(registry_path=None) -> bool:
    """Amendment §3.3: the measured MEMLM and MEMLMc cost goes to the lead before any candidate validation number. True
    when both cost probes have logged their CPU-time rows (`scripts/eval/bioassess_r3_memlm_probe.py`,
    `bioassess_r3_memlmc_probe.py`)."""
    for exp in ("bioassess_f/memlm_probe", "bioassess_f/memlmc_probe"):
        if not any(str(r.get("metric", "")).startswith("cpu_seconds") for r in F.gate_rows(exp, registry_path)):
            return False
    return True


def rule_controls(baseline_members, preds: dict, dev_scores: dict, eligible) -> tuple[dict, dict]:
    """Matched controls of a C-ens candidate (amendment §3.4, stamp ruling B1), from stored predictions; no fit.

    * ``noset`` (`fxr_noset` / `fzr_noset`): the unweighted mean of the ensemble's baseline members, i.e. the ensemble
      without its BioSet-MA member.
    * ``swap`` (`fxr_swap` / `fzr_swap`): those members plus the best single baseline that is not a member, chosen per
      target by the development selection score (mean of pooled R² and `r2_anomaly`, seed 0); ties go to the first
      name in sorted order.
    * No TabPFN model is ever a member or the swap partner: the F8 role was cancelled with every TabPFN role by the
      lead's ruling of 2026-12-08 (`LEAD_RULING_NO_TABPFN_20261208.md`, row e84863dd805e).

    ``preds``: name -> DataFrame (rows × targets). ``dev_scores``: name -> {target: score}. ``eligible``: the
    listed single baselines. Returns ({"noset": DataFrame, "swap": DataFrame}, {target: swap partner})."""
    members = tuple(baseline_members)
    if any(m.startswith(("ma_", "ens_")) or "tabpfn" in m for m in members):      # F7: b2_tabpfn_zs too
        raise ValueError("rule controls: a baseline member is a BioSet-MA model, an ensemble or TabPFN")
    missing = [m for m in members if m not in preds]
    if missing:
        raise KeyError(f"rule controls: no stored predictions for members {missing}")
    pool = sorted(n for n in eligible if n not in members and "tabpfn" not in n      # F8 cancelled (e84863dd805e)
                  and not n.startswith(("ma_", "ens_", "fxr_", "fzr_", "b2_")))
    targets = list(preds[members[0]].columns)
    noset = sum(preds[m][targets] for m in members) / len(members)
    swap, chosen = pd.DataFrame(index=noset.index), {}
    for t in targets:
        cand = [(float(dev_scores[n][t]), n) for n in pool
                if n in preds and n in dev_scores and np.isfinite(dev_scores[n].get(t, np.nan))]
        if not cand:
            raise ValueError(f"rule controls: no eligible swap partner with a development score for {t}")
        best = max(cand, key=lambda x: x[0])[1]          # ``pool`` is sorted: max() keeps the first on ties
        chosen[t] = best
        swap[t] = (sum(preds[m][t] for m in members) + preds[best][t]) / (len(members) + 1)
    return {"noset": noset, "swap": swap}, chosen


def expected_fit_rows(name: str, D, train_ids, target: str) -> int:
    """The training-row count the parity rule allows (amendment §3.1–3.2), computed independently of
    `fit_predict`: every labelled row; invertebrate-input methods use the rows with an invertebrate list (stamped
    design rule); TabPFN keeps its context limit (method limit)."""
    S, ids = D.samples, pd.Index(train_ids)
    dia_only_ok = name in TRANSFER_VARIANTS and TRANSFER_VARIANTS[name][1] == ("diatom",)
    if not all_rows(name) and not dia_only_ok:                # rulings §2.3 (i): diatom-trained, diatom-only too
        ids = ids[S.loc[ids, "has_inv"].to_numpy(bool)]
    if france_only(name):                                     # delivered indices / "@fr" variants (§5, §8)
        ids = ids[(S.loc[ids, "source"] == "fr").to_numpy()]
    if name in TRANSFER_VARIANTS:                             # rows with a diatom sample (§3 variants)
        ids = ids[S.loc[ids, "diatom_key"].notna().to_numpy()]
    n = int(np.isfinite(D.Y.loc[ids, target].to_numpy(float)).sum())
    if name in ML_SPECS and ML_SPECS[name][0] == "tabpfn":
        n = min(n, TABPFN_MAX_ROWS)
    return n


def fit_predict(name: str, target: str, dev_or_design, TB: TaxonBlocks, train_ids, test_ids, *, seed: int = 0,
                n_jobs: int = 5, device: str = "cuda", info: dict | None = None,
                inner_groups: str = "region", region_desc: pd.DataFrame | None = None,
                aux_feats: pd.DataFrame | None = None) -> np.ndarray:
    """Predictions of one comparator (or B2 member) for one target column. Fit on the labelled rows of
    ``train_ids`` only; the caller has passed ``train_ids`` through the fit guard of its design.

    ``inner_groups``: the sample column that holds the fold group of each training row, used by the inner CV of
    `lgbm_full_tuned` (amendment §3.3). On the UK design that is ``region`` (= the EA ``agency_area``). ``info``
    receives ``parity`` (amendment §3.2): the training-row count, the column blocks, the label id and the row cap."""
    from sentinel.models.bioassess import xdev as XD

    if "tabpfn" in name.lower():                          # lead ruling e84863dd805e: no TabPFN anywhere
        raise ValueError(f"{name}: TabPFN is not used in round 3, not even as a comparator")
    D = dev_or_design.D if hasattr(dev_or_design, "D") else dev_or_design
    train_ids, test_ids = pd.Index(train_ids), pd.Index(test_ids)
    if len(train_ids.intersection(test_ids)):
        raise AssertionError("train and test ids overlap")
    S = D.samples
    pool_ids = train_ids                                      # the fold's whole training pool, before any label filter
    if not all_rows(name):                                    # invertebrate methods: rows with an invertebrate list
        train_ids = train_ids[S.loc[train_ids, "has_inv"].to_numpy(bool)]
    if france_only(name):                                     # §5 / "@fr": France-only pool
        train_ids = train_ids[(S.loc[train_ids, "source"] == "fr").to_numpy()]
    y_all = D.Y.loc[train_ids, target].to_numpy(float)
    ok = np.isfinite(y_all)
    lab, y = train_ids[ok], y_all[ok]
    if len(lab) == 0:
        return np.full(len(test_ids), np.nan)
    s_lab, s_te = S.loc[lab], S.loc[test_ids]
    parity = {"label": target, "n_fit_rows": int(len(lab)), "row_cap": "none (amendment §3.1)",
              "rows": "labelled rows with an invertebrate list" if not all_rows(name)
              else "every labelled row (the rows of #7)", "blocks": {}}
    if info is not None:
        info["parity"] = parity
    if name == "pool_mean":
        return np.full(len(test_ids), float(np.mean(y)))
    if name == "month_clim":
        mo = pd.to_datetime(s_lab["date"]).dt.month.to_numpy()
        g = pd.Series(y).groupby(mo).agg(["mean", "size"])
        clim = g["mean"].where(g["size"] >= 10)
        out = pd.to_datetime(s_te["date"]).dt.month.map(clim).to_numpy(float)
        return np.where(np.isfinite(out), out, float(np.mean(y)))
    if name == "nearest_station":
        from sklearn.neighbors import BallTree

        st = pd.DataFrame({"station": s_lab["station"].astype(str).to_numpy(), "lat": s_lab["lat"].to_numpy(float),
                           "lon": s_lab["lon"].to_numpy(float), "y": y}).groupby("station").mean()
        tree = BallTree(np.radians(st[["lat", "lon"]].to_numpy(float)), metric="haversine")
        _, idx = tree.query(np.radians(s_te[["lat", "lon"]].to_numpy(float)), k=1)
        return st["y"].to_numpy(float)[idx[:, 0]]
    strata = _strata(s_lab)
    if name == "rf_geography":
        fz = FFeaturizer(modalities=(), descriptors=False, numeric=ALT_GEO).fit(TB, lab)
        Xtr, Xte = fz.transform(TB, lab), fz.transform(TB, test_ids)
        parity.update(blocks={"numeric": list(ALT_GEO)}, rf_max_samples=RF_MAX_SAMPLES)
        return rf_fit_predict(Xtr[:, :3], y, Xte[:, :3], seed=seed, n_jobs=n_jobs)
    if name in INDEX_MODELS:
        def feats(ids, fill=None):
            A = TB.indices(ids)
            if name.endswith("_geo"):
                A = np.hstack([A, S.loc[ids, list(ALT_GEO)].to_numpy(float)])
            return A

        Xtr, Xte = feats(lab), feats(test_ids)
        med = np.nanmedian(Xtr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xtr, Xte = np.where(np.isfinite(Xtr), Xtr, med), np.where(np.isfinite(Xte), Xte, med)
        parity.update(blocks={"indices": list(INDEX_COLS), "geo": name.endswith("_geo")})
        if name.startswith("idx_ols"):
            return XD._fit_learner("ols", Xtr, y, Xte, seed, n_jobs)
        return rf_fit_predict(Xtr, y, Xte, seed=seed, n_jobs=n_jobs)
    if name in FRANCE_ONLY:
        cols = list(DELIVERED_COLS) + (list(ALT_GEO) if name.endswith("_geo") else [])
        Atr, Ate = S.loc[lab, cols].to_numpy(float), S.loc[test_ids, cols].to_numpy(float)
        med = np.nanmedian(np.where(np.isfinite(Atr), Atr, np.nan), axis=0) if len(Atr) else np.zeros(len(cols))
        med = np.where(np.isfinite(med), med, 0.0)
        k = len(DELIVERED_COLS)                               # one missing indicator per index (§5); geo: median only
        Xtr = np.hstack([np.where(np.isfinite(Atr), Atr, med), (~np.isfinite(Atr[:, :k])).astype(float)])
        Xte = np.hstack([np.where(np.isfinite(Ate), Ate, med), (~np.isfinite(Ate[:, :k])).astype(float)])
        parity.update(blocks={"delivered_indices": list(DELIVERED_COLS), "geo": name.endswith("_geo")},
                      rows="labelled French rows with an invertebrate list (method limit: France-only columns)")
        if name.startswith("idx_delivered_ols"):
            return XD._fit_learner("ols", Xtr, y, Xte, seed, n_jobs)
        return rf_fit_predict(Xtr, y, Xte, seed=seed, n_jobs=n_jobs)
    if name in TRANSFER_VARIANTS:
        base, mods = TRANSFER_VARIANTS[name]
        out = fit_predict(base, target, D, TB, pool_ids, test_ids, seed=seed, n_jobs=n_jobs, device=device)
        if mods == ("diatom",):
            # lead rulings §2.3, variant (i) (review A2; addendum_17): every labelled training row of the pool that has
            # a diatom sample, diatom-only rows included
            cand = pool_ids[S.loc[pool_ids, "diatom_key"].notna().to_numpy()]
            yy = D.Y.loc[cand, target].to_numpy(float)
            labd, yd = cand[np.isfinite(yy)], yy[np.isfinite(yy)]
            rows_txt = "every labelled pool row with a diatom sample, diatom-only rows included (rulings §2.3 (i))"
        else:
            # variant (ii): both assemblages, on the training rows that have both
            dia = S.loc[lab, "diatom_key"].notna().to_numpy()
            labd, yd = lab[dia], y[dia]
            rows_txt = "labelled invertebrate rows with an attached diatom sample (rulings §2.3 (ii))"
        te_d = S.loc[test_ids, "diatom_key"].notna().to_numpy()
        parity.update(n_fit_rows=int(len(labd)), blocks={"modalities": list(mods), "each_transformed_on_its_own": True},
                      rows=rows_txt)
        if len(labd) == 0 or not te_d.any():
            return out
        blocks = [FFeaturizer(modalities=(m,), descriptors=False).fit(TB, labd) for m in mods]
        Htr = np.hstack([b.transform(TB, labd) for b in blocks])
        Hte = np.hstack([b.transform(TB, test_ids[te_d]) for b in blocks])
        if base == "wapls2":
            from sentinel.models.bioassess.baselines import wapls_fit_predict

            out[te_d] = wapls_fit_predict(Htr ** 2, yd, Hte ** 2, 2)
        else:
            out[te_d] = knn_distance_predict(Htr, yd, Hte, k=10)
        return out
    if name in TRANSFER:
        fz = FFeaturizer(descriptors=False).fit(TB, lab)
        Htr, Hte = fz.transform(TB, lab), fz.transform(TB, test_ids)
        parity.update(blocks={"modalities": ["invertebrate"]})
        if name == "wapls2":
            from sentinel.models.bioassess.baselines import wapls_fit_predict

            return wapls_fit_predict(Htr ** 2, y, Hte ** 2, 2)
        return knn_distance_predict(Htr, y, Hte, k=10)
    if name in MEMLM_SPECS:
        form, n_est, is_comparator = MEMLM_SPECS[name]
        fz = FFeaturizer(descriptors=True, taxon_form=form).fit(TB, lab)
        parity.update(blocks={"modalities": ["invertebrate"], "taxon_form": form})
        if info is not None:
            info.update(fz.info_, n_fit_rows=len(lab), n_labelled=len(lab), taxon_form=form,
                        label=MEMLM_LABEL[is_comparator], is_comparator_form=bool(is_comparator))
        return memlm_fit_predict(fz.transform(TB, lab), y, fz.transform(TB, test_ids), seed=seed,
                                 n_jobs=n_jobs, n_estimators=n_est, info=info)
    if name in ML_SPECS or (is_variant(name) and parse_variant(name)[0] in ML_SPECS):
        kind, kw = spec_of(name)
        prev_ids = None
        if kw.get("prevalence"):                              # R1: the candidate's pool, as bioset_ma.MAFeaturizer
            from sentinel.models.bioassess import bioset_ma as MA

            cand = pool_ids[(S.loc[pool_ids, "source"] != "nrsa").to_numpy()]   # never NRSA rows
            prev_ids = MA.usable_ids(S, cand, FD.MODALITIES)            # the candidate's whole pool (R1)
        fz = FFeaturizer(**kw).fit(TB, lab, prevalence_ids=prev_ids)
        if prev_ids is not None:
            parity["prevalence_pool_rows"] = int(len(prev_ids))
        pick = XD.stratified_subsample(strata, TABPFN_MAX_ROWS, seed) if kind == "tabpfn" else np.arange(len(lab))
        parity.update(blocks={k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()},
                      n_fit_rows=int(len(pick)),
                      row_cap=(f"TabPFN context {TABPFN_MAX_ROWS} (method limit)" if kind == "tabpfn" else "none"))
        if info is not None:
            info.update(fz.info_, n_fit_rows=int(len(pick)), n_labelled=int(len(lab)))
        Xtr, Xte = fz.transform(TB, lab[pick]), fz.transform(TB, test_ids)
        if is_variant(name) and "+rd" in parse_variant(name)[1]:     # §8 item 9: the 20 region descriptors
            if region_desc is None:
                raise ValueError(f"{name}: the region descriptors of the rows are required")
            Xtr = np.hstack([Xtr, region_desc.loc[lab[pick]].to_numpy(float)])
            Xte = np.hstack([Xte, region_desc.loc[pd.Index(test_ids)].to_numpy(float)])
            parity["blocks"]["region_descriptors"] = int(region_desc.shape[1])
        if is_variant(name) and "+aux" in parse_variant(name)[1]:     # §8 parity: auxiliary out-of-fold features
            if aux_feats is None:
                raise ValueError(f"{name}: the auxiliary out-of-fold features of the rows are required")
            A = aux_feats.drop(columns=[target], errors="ignore")        # never the target's own prediction
            Xtr = np.hstack([Xtr, A.loc[lab[pick]].to_numpy(float)])
            Xte = np.hstack([Xte, A.loc[pd.Index(test_ids)].to_numpy(float)])
            parity["blocks"]["auxiliary_oof"] = list(A.columns)
        if kind == "rf":
            return rf_fit_predict(Xtr, y[pick], Xte, seed=seed, n_jobs=n_jobs)
        if kind == "lgbm_tuned":
            return lgbm_tuned_fit_predict(Xtr, y[pick], s_lab[inner_groups].astype(str).to_numpy()[pick], Xte,
                                          seed=seed, n_jobs=n_jobs, info=info)
        return XD._fit_learner(kind, Xtr, y[pick], Xte, seed, n_jobs, device)
    raise ValueError(f"unknown comparator {name}")


__all__ = ["UKDev", "TaxonBlocks", "FFeaturizer", "fit_predict", "fold_tag", "ML_SPECS", "SIMPLE", "TRANSFER",
           "INDEX_MODELS", "ENSEMBLES", "MEMBERS_B2", "ALL_ROW_2A", "MEMBERS_F", "ENS_ZS", "cost_probes_logged",
           "DELIVERED_CODES", "DELIVERED_COLS", "FRANCE_ONLY", "MO_RF_SPECS", "MO_RF_MIN_ROWS", "mo_rf_fit_predict",
           "TRANSFER_VARIANTS", "VARIANT_FLAGS", "VARIANT_POOLS", "AUX_KINDS", "parse_variant", "is_variant", "spec_of",
           "all_rows", "france_only", "variant_pool", "AUX_COLUMNS", "aux_oof_features",
           "LGBM_TUNED", "RF_MAX_SAMPLES",
           "lgbm_settings", "lgbm_tuned_fit_predict", "rf_fit_predict", "rule_controls", "expected_fit_rows",
           "knn_distance_predict", "parity_against_pool", "pool_prevalence_fit", "pool_prevalence_columns",
           "UK_REFERENCES", "UKDEV_DIR", "INDEX_COLS", "TRACK",
           "GUARD_DESIGN", "MEMLM_PARAMS", "MEMLM_SPECS", "MEMLM_LABEL", "MEMLM_REDUCED", "memlm_fit_predict"]
