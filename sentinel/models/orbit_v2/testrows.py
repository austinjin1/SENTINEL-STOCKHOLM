# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Protected-row loader of the single look ``M2S/test`` (arch-v2 amendment §1.1, §2.4, §4, §5; lead rulings R-1/C-1,
R-9, R-9b, R-21, O2, O30, O33; the stamped Test-S lock ``docs/preregistration/orbit_testS_lock_20261209.json``,
registry rows 346b4cded788 (lock) and aa6e349af192 (lead stamp)).

Two calls, made by ``scripts/eval/orbitv2_test_s.py``:

* :func:`prepare` (step 1, BEFORE the claim; keys and image metadata only, no label value): verifies the lock files
  and both registry rows (loader contract item 1), re-runs the lock script's keys-only functions on the pinned inputs
  and requires every stage count, the candidate-id sha256, the per-cell candidate counts, the C-1 exclusion sha256
  and the excluded-id sha256 of each cell to equal the lock record (items 2-3), and checks everything else that can
  fail without a value (sensing times, chips in their shard files, R-9b sample sets, side-table coverage and hash,
  new-target unit keys, the context-store pin). Every failure here stops before the claim.
* :func:`load` (step 3, INSIDE the open claim): the first statement is ``looks.require_open_claim``; the gate of v1
  (``guard.check_rows(allow_test=True)``: freeze + open claim) is then passed as ``looks.check_rows`` before the
  first value column is read. Values are read only for the locked rows' own keys (AquaCorr member matchup ids, WQP
  point-dates, side-table sample keys, ``wqp_discrete`` site-dates), with the filter applied at the reader.

Rules, identical to the ones that built ``dev_v5m`` (each assembly written once more here is compared with the
frozen function on the same synthetic rows in ``tests/test_orbit_v2_testrows.py``):

* raw rows: ``data.aquacorr_rows`` / ``data.wqp_rows`` (WQP labels through ``wqp_surface.apply``, side table
  ``8ed6a309…``; never ``sentinel.data.wqp_v2``: E9 and O10 do not apply to the pinned arch-v2 track), image QC
  and the AquaCorr 20 m merge of ``data.dedupe`` were applied to every row of every role and year by the lock
  functions BEFORE the restriction to Test-S (loader contract item 2); the merged label is ``data.dedupe``'s median
  over the members;
* protocol §2.1 WQP preference (``data.dedupe`` step 2) on the 100 m same-date components of the locked AquaCorr
  rows. A WQP row of such a component that is not a locked Test-S row is never read: it is PRESUMED labelled, so
  the AquaCorr row gives way (strictest reading; counted as ``wqp_preference_presumed_label``);
* ``split.assign`` (read-only lake look-up), ``data.apply_valid_ranges``, ``data.apply_turbidity_unit_policy``
  (O33: the fitted and scored turbidity is the NTU class = NTU family plus AquaCorr-unspecified), rows with no base
  target dropped, the v1 row id;
* dev_v5m (§4): ``turbidity_fnu`` of v1 carried as ``turbidity_fnu_v1``; ``chip_date``; added rows (WQP point-dates
  of the lock without a base label that carry a new-target value; an added row within 100 m on the same date as a
  base row gives way; a non-locked chip row is presumed to be a base row); new targets through
  ``targets.site_date_labels`` / ``targets.join_site_date`` with the R-8 join of the dev_v5m builder for the test
  role; R-9: AquaCorr's own DOC / aCDOM values are not read (no unit stated);
* d_p, land ring, glint (``orbitv2_build_dev_v5m.row_features``) and the R-7 context set of test-role chips
  (``context.select``, ``orbitv2_build_dev_v5m.context_arrays``) are computed here, inside the claim.

C-1 is re-run (``m7keys.match``, strictest reading) and recorded in ``rec["c1"]``; O2 is applied through the lock
(its dev_v5m and GLORIA references lie outside DATA_PIN_SPECS and are not read here). The loader keeps exactly the
locked ids that yield a labelled row, refuses any row whose id is not in its cell's list, and counts the others per
cell and reason (:data:`REASONS`, in pipeline order: a locked id is counted under the first rule that removed it,
``wqp_preference`` > ``wqp_preference_presumed_label`` > ``surface_rule`` > ``added_row_gives_way`` >
``no_label_after_rules``; ``rec["no_label_reason_order"]``); nothing is imputed and no row is added. Two presumed
readings are counted by cell in ``rec["presumed"]``: an AquaCorr row that gave way only to a never-read WQP row, and
an added row that gave way only to a non-locked (presumed base) row. Before the claim, :func:`prepare` checks that
some locked non-Secchi WQP sample has a sample depth (presence only; ``wqp_surface.apply`` would otherwise raise its
depth guard inside the claim). Every file opened is checked against
``looks.DATA_PIN_SPECS`` first (:func:`pinned`). Nothing is written; ``rec`` holds counts and hashes only.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import sys
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ...core import paths
from ..orbit import data as D
from ..orbit import wqp_surface as WS
from ..orbit.testlook import _pin_root, _sha_file
from ..sonde.guard import ProtectedDataError
from . import context as CX
from . import devm as DM
from . import looks as LK
from . import m7keys as M7
from . import targets as T

LOOK = LK.LOOKS[0]
CELL_OF = {"lake": LK.CELL_LAKE, "nonlake": LK.CELL_NONLAKE}
TEST_ROLES = ("test",)
LOCK_EXPERIMENT = "orbit_round3/testS_lock"
TEST_S_WQP_SET = "s2_wqp_matchups_hist"                       # R-9b: the 2015-2023 build as launched 2026-11-09
_DEDUPE = inspect.signature(D.dedupe).parameters
WQP_PREF_M = float(_DEDUPE["radius_wqp_m"].default)            # 100 m, data.dedupe step (2)
ADDED_RADIUS_M = 100.0                                          # dev_v5m added rows give way (orbitv2_build_dev_v5m)
WINDOW = (pd.Timestamp(LK.ARCHIVE_DATE_MIN), pd.Timestamp(LK.ARCHIVE_DATE_MAX))
# why a locked id yields no row, the first rule in pipeline order that removed it: AquaCorr rows -- the WQP preference
# (a labelled locked WQP row in the component; or only non-locked WQP rows, presumed labelled), else no label after
# the label rules; WQP point-dates -- base-target samples none of which has a QC-passed surface result, else the
# dev_v5m added row gives way to a base row within 100 m on the same date, else no label after the label rules
REASONS = ("wqp_preference", "wqp_preference_presumed_label", "surface_rule", "added_row_gives_way",
           "no_label_after_rules")
# the four readers that return label values; each is called only after the gate of load()
VALUE_READERS = ("aquacorr_requests", "wqp_samples", "side_table", "results")
AQ_REQ_COLS = ("matchup_id", "site_id", "source", "lat", "lon", "date_insitu", "sensor", "chip_request_key")
AQ_LABEL_COLS = ("chla_value", "tss_value", "sdd_value", "turbidity_value", "chla_method_class", "chla_recommended",
                 "chla_outlier", "tss_outlier", "sdd_outlier", "turbidity_outlier")        # data.aquacorr_rows
WQP_RENAMED = ("scl_c3_n_water", "scl_c7_n_water", "scl_c3_cloud_medium", "scl_c3_cloud_high", "scl_c3_thin_cirrus",
               "scl_c3_cloud_shadow")                                                     # data.wqp_rows: <c>_chip
WQP_IDX_COLS = ("request_key", "chip_id", "shard", "platform", "sensing_time_utc", "scene_cloud_cover", "item_id")
SAMPLE_KEY_COLS = ("point_key", "date", "site_id", "lat", "lon", "provider", "jrc_water_ok", "target", "sample_key")
UNIT_KEY_COLS = ("site_id", "activity_start_date", "characteristic", "unit", "fraction_class")   # pre-claim only
DEPTH_COLS = ("sample_key", "sample_depth_m")      # the only side-table columns read before the claim (presence)
CTX_META_COLS = ("chip_id", "store", "store_chip_id", "shard", "waterbody", "in_lake", "block", "role", "tblock",
                 "buffer_excluded", "date", "aot", "platform", "lon", "lat")           # as the dev_v5m context cache


class LoaderError(ProtectedDataError):
    """The Test-S rows cannot be loaded as locked and ruled: nothing is returned."""


def _quiet(*a, **k):
    return None


# ------------------------------------------------------------------------------------------------ the stamped lock
@dataclass(frozen=True)
class LockSpec:
    lock_file: Path
    ids_files: dict
    lock_sha256: str
    ids_sha256: dict
    lock_row: str
    stamp_row: str
    script: Path
    side_table_sha256: str
    build_script: Path = field(default=paths.REPO_ROOT / "scripts" / "data" / "orbitv2_build_dev_v5m.py")


_PRE = paths.REPO_ROOT / "docs" / "preregistration"
STAMPED = LockSpec(
    lock_file=_PRE / "orbit_testS_lock_20261209.json",
    ids_files={"lake": _PRE / "orbit_testS_ids_20261209.txt", "nonlake": _PRE / "orbit_testS_nonlake_ids_20261209.txt"},
    lock_sha256="48de012b01577f55bfa06b8c1b17addb2b4ba68182ede5e18639f40ed537cc14",
    ids_sha256={"lake": "0ff374d7168dd9191bdd3fcc371f8bc842fd62fe1702e173659f5db442777e34",
                "nonlake": "d82c47e41bd83063b94bee68bf8dce83004a3c1887f017795b719101f14bce0e"},
    lock_row="346b4cded788", stamp_row="aa6e349af192",
    script=paths.REPO_ROOT / "scripts" / "data" / "orbitv2_testS_lock.py",
    side_table_sha256="8ed6a309cca10abdd02ffd8a1690be09ec39c9580731ba5fdf8c97a2f5853a31")

_MODULES: dict = {}


def _script(path: Path, name: str):
    """A script module loaded from its file (its main is never run); one instance per path."""
    path = Path(path)
    if path not in _MODULES:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod                 # worker processes look its functions up by module name
        spec.loader.exec_module(mod)
        mod.log = _quiet
        _MODULES[path] = mod
    return _MODULES[path]


def lock_script(spec: LockSpec = STAMPED):
    return _script(spec.script, "orbitv2_testS_lock_for_testrows")


def build_script(spec: LockSpec = STAMPED):
    return _script(spec.build_script, "orbitv2_build_dev_v5m_for_testrows")


def _norm(x):
    return json.loads(json.dumps(x, default=str))


def verify_lock(spec: LockSpec = STAMPED, registry=None, LS=None) -> dict:
    """Loader contract item 1: both id files and the record at their stamped sha256, the lock's registry row and the
    lead's stamp row naming exactly these hashes, the code the lock was built with unchanged. No table is read."""
    LS = LS if LS is not None else lock_script(spec)
    files = {"lock": Path(spec.lock_file), **{k: Path(spec.ids_files[k]) for k in CELL_OF}}
    want = {"lock": spec.lock_sha256, **{k: spec.ids_sha256[k] for k in CELL_OF}}
    got = {k: (_sha_file(p) if p.is_file() else "<missing>") for k, p in files.items()}
    bad = [k for k in files if got[k] != want[k]]
    if bad:
        raise LoaderError(f"Test-S lock files differ from the stamped sha256: {bad}")
    if registry is None:
        from ...core.registry import read_registry

        registry = read_registry()
    by = {str(r.get("id")): r for r in registry}
    lr, st = by.get(spec.lock_row), by.get(spec.stamp_row)
    lx, sx = (lr or {}).get("extra") or {}, (st or {}).get("extra") or {}
    if (lr is None or lr.get("experiment") != LOCK_EXPERIMENT or lx.get("lock_sha256") != spec.lock_sha256
            or lx.get("ids_sha256") != {k: spec.ids_sha256[k] for k in CELL_OF}):
        raise LoaderError(f"registry row {spec.lock_row} is not the Test-S lock row of these files")
    stamped = {Path(k).name: v for k, v in (sx.get("sha256") or {}).items()}
    if (st is None or str(sx.get("written_by", "")).lower() != "lead"
            or any(stamped.get(p.name) != want[k] for k, p in files.items())):
        raise LoaderError(f"registry row {spec.stamp_row} is not the lead's stamp of these files")
    rec = json.loads(files["lock"].read_text())
    ids = {}
    for k in CELL_OF:
        text = files[k].read_text()
        lines = text.splitlines()
        if LS.ids_text(lines) != text or len(set(lines)) != len(lines):
            raise LoaderError(f"{files[k].name}: not one sorted, unique id per line")
        ids[k] = frozenset(lines)
    if (rec.get("ids_sha256") != {k: spec.ids_sha256[k] for k in CELL_OF}
            or rec.get("n_ids") != {k: len(ids[k]) for k in CELL_OF} or rec.get("cells") != CELL_OF
            or rec.get("test_s_wqp_set") != TEST_S_WQP_SET
            or rec.get("window") != [LK.ARCHIVE_DATE_MIN, LK.ARCHIVE_DATE_MAX]
            or lx.get("candidate_ids_sha256") != rec.get("candidate_ids_sha256")):
        raise LoaderError("the lock record does not describe these id files, cells, window and WQP set")
    if ids["lake"] & ids["nonlake"]:
        raise LoaderError("a row id is in both locked lists")
    code = rec.get("code_sha256") or {}
    changed = []
    for k, v in code.items():
        f = paths.REPO_ROOT / (k[5:] if k.startswith("REPO:") else k)
        if (_sha_file(f) if f.is_file() else "<missing>") != v:
            changed.append(k)
    if not code or _sha_file(spec.script) not in code.values() or changed:
        raise LoaderError(f"the lock's key logic changed since the lock (code_sha256): {changed or 'script'}")
    return {"record": rec, "ids": ids, "sha256": got, "lock_row": spec.lock_row, "stamp_row": spec.stamp_row}


# ------------------------------------------------------------------------------------------------ pinned reads
def _glob(rel: str, pat: str) -> bool:
    rp, pp = rel.split("/"), pat.split("/")
    if "**" in pp:
        i = pp.index("**")
        head, tail = pp[:i], pp[i + 1:]
        return (len(rp) >= len(head) + len(tail) and all(map(fnmatchcase, rp[:len(head)], head))
                and all(map(fnmatchcase, rp[len(rp) - len(tail):], tail)))
    return len(rp) == len(pp) and all(map(fnmatchcase, rp, pp))


def pinned(path) -> Path:
    """``path`` if a pattern of ``looks.DATA_PIN_SPECS`` names it; otherwise refused (R-21: the Test-S loader reads
    nothing the freeze does not pin)."""
    p = Path(path).resolve()
    for d, pats in LK.DATA_PIN_SPECS.values():
        try:
            rel = p.relative_to(Path(_pin_root(d)).resolve()).as_posix()
        except ValueError:
            continue
        if any(_glob(rel, pat) for pat in pats):
            return Path(path)
    raise LoaderError(f"{path}: not a file of looks.DATA_PIN_SPECS; the Test-S loader reads nothing else (R-21)")


def _pairs(a, b) -> np.ndarray:
    return (pd.Series(np.asarray(a, dtype=object)).astype(str) + "|"
            + pd.to_datetime(pd.Series(np.asarray(b))).dt.strftime("%Y-%m-%d")).to_numpy()


def _day_bounds(typ, days) -> tuple:
    """Reader predicate bounds [first day, last day + 1) of ``days`` (YYYY-MM-DD) in the column's own type, so the
    file is filtered by date at the reader as well as by key (dates outside the locked ones never leave the file)."""
    import pyarrow as pa

    lo, hi = pd.Timestamp(min(days)), pd.Timestamp(max(days)) + pd.Timedelta(days=1)
    if pa.types.is_timestamp(typ):
        return (pa.scalar(lo.tz_localize(typ.tz) if typ.tz else lo, type=typ),
                pa.scalar(hi.tz_localize(typ.tz) if typ.tz else hi, type=typ))
    if pa.types.is_date(typ):
        return lo.date(), hi.date()
    if pa.types.is_string(typ) or pa.types.is_large_string(typ):
        return lo.strftime("%Y-%m-%d"), hi.strftime("%Y-%m-%d")
    raise LoaderError(f"date column of type {typ}: no reader predicate can be formed")


def _shard_path(store: str, shard: str) -> Path:
    return paths.PROCESSED / "s2_chips" / str(store) / "shards" / str(shard)


class Sources:
    """Every file the loader reads. Each path goes through :func:`pinned` before it is opened. The methods in
    :data:`VALUE_READERS` return label values and filter by the locked keys at the reader."""

    def __init__(self, workers: int = 6, log=_quiet, spec: LockSpec = STAMPED):
        self.workers, self.log, self.spec = workers, log, spec
        self._idx: dict = {}

    # ---- keys and image metadata
    def index(self, store: str) -> pd.DataFrame:
        if store not in self._idx:
            root = paths.PROCESSED / "s2_chips" / store
            for f in sorted((root / "index").glob("part-*.parquet")):
                pinned(f)
            self._idx[store] = D._index(store)
        return self._idx[store]

    def m7_list(self) -> pd.DataFrame:
        pinned(M7.LIST_PATH)
        return M7.load_list()

    def aquacorr_plan(self) -> pd.DataFrame:
        f = pinned(paths.PROCESSED / "aquacorr_global" / "s2_chip_plan.parquet")
        return pd.read_parquet(f, columns=["chip_request_key", "match_kind"])

    def _sets(self):
        for name in D.WQP_MATCHUP_SETS:                         # data._wqp_tables: a set needs both files
            d = paths.PROCESSED / name
            if (d / "samples.parquet").exists() and (d / "matchups.parquet").exists():
                yield name, pinned(d / "samples.parquet"), pinned(d / "matchups.parquet")

    @staticmethod
    def _pair_read(f, want: set, columns=None, key="point_key", day="date"):
        import pyarrow as pa
        import pyarrow.parquet as pq

        pk = sorted({w.split("|", 1)[0] for w in want})
        if not pk:
            return None
        lo, hi = _day_bounds(pq.read_schema(f).field(day).type, [w.rsplit("|", 1)[1] for w in want])
        t = pq.read_table(f, columns=columns, filters=[(key, "in", pk), (day, ">=", lo), (day, "<", hi)])
        k = t.select([key, day]).to_pandas()
        m = np.isin(_pairs(k[key], k[day]), list(want)) if len(k) else np.zeros(0, bool)
        return t.filter(pa.array(m, type=pa.bool_())).to_pandas()

    def wqp_sample_keys(self, want: set) -> pd.DataFrame:
        """Key columns of the matchup samples of the given point-dates (no value)."""
        out = [x.assign(_set=n) for n, f, _ in self._sets()
               if (x := self._pair_read(f, want, list(SAMPLE_KEY_COLS))) is not None]
        return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=[*SAMPLE_KEY_COLS, "_set"])

    def wqp_matchups(self, want: set) -> pd.DataFrame:
        """Image metadata of the matchups of the given point-dates (``orbitv2_build_dev_v5m.matchup_columns``)."""
        import pyarrow.parquet as pq

        B = build_script(self.spec)
        need = {*B.MATCHUP_KEYS, *D.IMG_COLS, *(f"{c}_chip" for c in WQP_RENAMED), *WQP_RENAMED}
        out = []
        for _, _, f in self._sets():
            cols = B.matchup_columns(pq.read_schema(f).names, need)
            x = self._pair_read(f, want, cols)
            if x is not None:
                out.append(x)
        return pd.concat(out, ignore_index=True) if out else pd.DataFrame()

    def side_meta(self) -> tuple[dict, str]:
        d = WS.side_dir()
        meta = json.loads(pinned(d / WS.META_FILE).read_text())
        return meta, _sha_file(pinned(d / WS.SIDE_FILE))

    def side_keys(self, keys) -> set:
        import pyarrow.parquet as pq

        keys = sorted(set(map(str, keys)))
        if not keys:
            return set()
        f = pinned(WS.side_dir() / WS.SIDE_FILE)
        return set(pq.read_table(f, columns=["sample_key"], filters=[("sample_key", "in", keys)])
                   .column("sample_key").to_pylist())

    def side_depth_present(self, keys) -> pd.DataFrame:
        """(sample_key, depth_present) of the given side-table rows: whether ``sample_depth_m`` is present (not null,
        not NaN), reduced to one boolean per sample in arrow memory. No result or value column is read."""
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        keys = sorted(set(map(str, keys)))
        if not keys:
            return pd.DataFrame({"sample_key": pd.Series(dtype=object), "depth_present": pd.Series(dtype=bool)})
        f = pinned(WS.side_dir() / WS.SIDE_FILE)
        t = pq.read_table(f, columns=list(DEPTH_COLS), filters=[("sample_key", "in", keys)])
        d = t.column("sample_depth_m")
        ok = pc.is_valid(d)
        if pa.types.is_floating(d.type):
            ok = pc.and_(ok, pc.fill_null(pc.invert(pc.is_nan(d)), False))
        out = pd.DataFrame({"sample_key": t.column("sample_key").to_pylist(),
                            "depth_present": np.asarray(ok.to_numpy(zero_copy_only=False), bool)})
        del t, d, ok
        return out

    def stations(self) -> pd.DataFrame:
        f = pinned(paths.PROCESSED / "wqp_discrete" / "_stations.parquet")
        return pd.read_parquet(f, columns=["site_id", "lat", "lon", "lat_std", "lon_std"])

    def result_unit_keys(self, target: str, site_ids) -> pd.DataFrame:
        """Only :data:`UNIT_KEY_COLS` of a new-target table for the given sites in the window (before the claim: no
        value, detection limit, censoring flag, depth or status column)."""
        import pyarrow.parquet as pq

        f = pinned(T.source_file(target))
        ids = sorted({str(x) for x in site_ids})
        if not ids:
            return pd.DataFrame(columns=list(UNIT_KEY_COLS))
        return pq.read_table(f, columns=list(UNIT_KEY_COLS),
                             filters=[("site_id", "in", ids), ("activity_start_date", ">=", WINDOW[0].date()),
                                      ("activity_start_date", "<=", WINDOW[1].date())]).to_pandas()

    def chip_files(self, store: str, shard: str) -> set:
        with np.load(pinned(_shard_path(store, shard))) as z:
            return set(z.files)

    def context_pin(self):
        d = DM.pin_dir()
        pinned(d / CX.PIN_CHIPS)
        pinned(d / CX.PIN_INFO)
        return CX.load_pin(d)

    def context_candidates(self) -> pd.DataFrame:
        return DM.store_candidates(log=self.log, index=self.index)

    # ---- label values (only after the gate of load)
    def aquacorr_requests(self, matchup_ids) -> pd.DataFrame:
        import pyarrow as pa
        import pyarrow.parquet as pq

        f = pinned(paths.PROCESSED / "aquacorr_global" / "s2_chip_requests.parquet")
        cols = [*AQ_REQ_COLS, *AQ_LABEL_COLS]
        typ = pq.read_schema(f).field("matchup_id").type
        ids = sorted({int(x) if pa.types.is_integer(typ) else str(x) for x in matchup_ids})
        if not ids:
            return pd.DataFrame(columns=cols)
        return pq.read_table(f, columns=cols, filters=[("matchup_id", "in", ids)]).to_pandas()

    def wqp_samples(self, want: set) -> pd.DataFrame:
        """Samples (all columns, as data._wqp_tables reads them) of the given point-dates, every set pooled in set
        order, a sample key present twice kept once (first set)."""
        out = [x.assign(_set=n) for n, f, _ in self._sets() if (x := self._pair_read(f, want)) is not None]
        smp = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
        return smp.drop_duplicates("sample_key", keep="first") if "sample_key" in smp else smp

    def side_table(self, keys) -> pd.DataFrame:
        import pyarrow.parquet as pq

        keys = sorted(set(map(str, keys)))
        f = pinned(WS.side_dir() / WS.SIDE_FILE)
        if not keys:
            return pq.read_schema(f).empty_table().to_pandas()
        return pq.read_table(f, filters=[("sample_key", "in", keys)]).to_pandas()

    def results(self, target: str, site_ids, want: set) -> pd.DataFrame:
        """Result rows WITH values of ``target`` for the given (site, date) pairs only (targets.read_results is for
        development sites; the Test-S look reads its rows here, inside the claim)."""
        import pyarrow as pa
        import pyarrow.dataset as ds

        f = pinned(T.source_file(target))
        if f.name in WS.SIDECARS:
            raise LoaderError(f"{f.name} is not a harmonised, QC-passed result table")
        cols = (*T.KEY_COLS, *T.VALUE_COLS)
        d = ds.dataset(f, format="parquet")
        missing = [c for c in cols if c not in d.schema.names]
        if missing:
            raise LoaderError(f"{f}: missing columns {missing}")
        flt = (ds.field("site_id").isin(pa.array(sorted({str(s) for s in site_ids}), type=pa.string()))
               & (ds.field("activity_start_date") >= WINDOW[0].date())
               & (ds.field("activity_start_date") <= WINDOW[1].date()))
        t = d.to_table(columns=list(cols), filter=flt)
        k = t.select(["site_id", "activity_start_date"]).to_pandas()
        m = np.isin(_pairs(k["site_id"], k["activity_start_date"]), list(want)) if len(k) else np.zeros(0, bool)
        return t.filter(pa.array(m, type=pa.bool_())).to_pandas()

    # ---- chip arrays (inside the claim)
    def _shards(self, store_col, shard_col):
        for st, sh in sorted(set(zip(map(str, store_col), map(str, shard_col)))):
            pinned(_shard_path(st, sh))

    def pixels(self, df: pd.DataFrame) -> dict:
        self._shards(df["chip_store"], df["shard"])
        return D.extract_pixels(df, workers=self.workers, log=self.log)

    def row_features(self, df: pd.DataFrame, pix: dict) -> dict:
        self._shards(df["chip_store"], df["shard"])
        return build_script(self.spec).row_features(df, pix, self.workers)

    def context_arrays(self, cmeta: pd.DataFrame) -> dict:
        self._shards(cmeta["store"], cmeta["shard"])
        return build_script(self.spec).context_arrays(cmeta, self.workers)


# ------------------------------------------------------------------------------------------------ keys (pre-claim)
def candidate_stage(LS, lst: pd.DataFrame) -> SimpleNamespace:
    """The lock script's keys-only functions in the order of its ``build`` (image QC and the AquaCorr merge on every
    row of every role and year, then the window, the split and the cells), up to the C-1 flags. Keys only."""
    LS.COLUMNS_READ.clear()
    stages: dict = {}
    a = LS.aquacorr_key_rows(LS.chip_index("aquacorr", LS.AQ_IDX_COLS))
    stages["aquacorr_chip_rows"] = int(len(a))
    a = a[D.image_qc(a).to_numpy()].reset_index(drop=True)
    stages["aquacorr_image_qc_pass"] = int(len(a))
    reps, members = LS.merge_aquacorr(a)
    stages["aquacorr_merge"] = LS.check_merge(a, reps)
    w, smp, sets = LS.wqp_key_rows(LS.chip_index("wqp", LS.WQP_IDX_COLS))
    stages["wqp_sets"] = sets
    stages["wqp_point_dates_with_same_day_chip"] = int(len(w))
    w = w[D.image_qc(w).to_numpy()].reset_index(drop=True)
    stages["wqp_image_qc_pass"] = int(len(w))
    a_win = reps[((reps.date >= LS.DATE_MIN) & (reps.date <= LS.DATE_MAX)).to_numpy()].reset_index(drop=True)
    w_win = w[((w.date >= LS.DATE_MIN) & (w.date <= LS.DATE_MAX)).to_numpy()].reset_index(drop=True)
    stages["in_window"] = {"aquacorr": int(len(a_win)), "wqp": int(len(w_win))}
    rows = pd.concat([a_win, w_win], ignore_index=True)
    if not (np.isfinite(rows.lat.to_numpy(float)) & np.isfinite(rows.lon.to_numpy(float))).all():
        raise LoaderError("chip rows in the window without finite coordinates")
    rows = LS.assign_split(rows)
    rows["cell_s"] = LK.test_s_cell(rows)
    stages["wqp_coordinates"] = LS.coordinate_variants(rows[rows.source == "wqp"], smp)
    cand = rows[rows["cell_s"] != ""].reset_index(drop=True)
    other = cand[(cand.source == "wqp") & (cand["_set"] != TEST_S_WQP_SET)]
    if len(other):
        raise LoaderError(f"R-9b: {len(other)} Test-S WQP rows come from another matchup set")
    cand["row_id"] = LS.row_ids(cand.source, cand.row_src_id, cand.chip_id)
    if cand["row_id"].duplicated().any():
        raise LoaderError("row_id collision among the Test-S candidates")
    cand["wqp_pref_possible"] = LS.wqp_preference_possible(cand, a_win, w_win)
    cand = pd.concat([cand, LS.wqp_target_flags(cand, smp)], axis=1)
    keys = LS.member_keys(cand, members, smp)
    c1 = LS.c1_flags(keys, lst, len(cand))
    for x in (a_win, w_win):
        x["row_id"] = LS.row_ids(x.source, x.row_src_id, x.chip_id)
    return SimpleNamespace(stages=stages, cand=cand, members=members, smp=smp, a_win=a_win, w_win=w_win, keys=keys,
                           c1=c1)


def reproduce(LS, st: SimpleNamespace, lock: dict) -> dict:
    """Loader contract items 2-3: the re-run equals the lock record (stages, candidate ids, per-cell counts, C-1
    exclusion, excluded ids); every locked id is a candidate of its cell and matches no C-1 key. Returns the C-1 and
    O2 records."""
    rec, ids, cand = lock["record"], lock["ids"], st.cand
    if _norm(st.stages) != rec.get("stages"):
        raise LoaderError("the keys-only stages differ from the lock record (inputs changed since the lock)")
    c1, c1_cells, o2_cells = st.c1["any"], {}, {}
    for k, c in CELL_OF.items():
        m = (cand["cell_s"] == c).to_numpy()
        rid = cand["row_id"].astype(str).to_numpy()
        if LS.sha_text(LS.ids_text(rid[m])) != rec["candidate_ids_sha256"][k]:
            raise LoaderError(f"{c}: the candidate ids differ from the lock (sha256)")
        if _norm(LS.counts(cand[m])) != rec["candidates"][k]:
            raise LoaderError(f"{c}: the candidate counts differ from the lock")
        if LS.sha_text(LS.ids_text(rid[m & c1])) != rec["excluded_ids_sha256"]["c1_m7"][k]:
            raise LoaderError(f"{c}: the C-1 exclusion differs from the lock")
        out = set(ids[k]) - set(rid[m])
        if out:
            raise LoaderError(f"{c}: {len(out)} locked ids are not Test-S candidates of this cell")
        if set(rid[m & c1]) & set(ids[k]):
            raise LoaderError(f"{c}: a locked id matches the M7 keys list (C-1)")
        excl = set(rid[m]) - set(ids[k])
        if LS.sha_text(LS.ids_text(excl)) != rec["excluded_ids_sha256"]["any"][k]:
            raise LoaderError(f"{c}: the excluded ids differ from the lock")
        n_c1 = int((m & c1).sum())
        if (len(excl) - n_c1 + rec["excluded_rows"]["c1_and_o2"][k]["n_rows"]
                != rec["excluded_rows"]["o2_dev_v5m_or_gloria"][k]["n_rows"]):
            raise LoaderError(f"{c}: the O2 count implied by the lists differs from the lock record")
        c1_cells[k] = {"n_candidates": int(m.sum()), "n_excluded": n_c1,
                       "by_source": {s: int((m & c1 & (cand.source == s).to_numpy()).sum())
                                     for s in ("aquacorr", "wqp")}}
        o2_cells[k] = {"n_excluded_not_c1": len(excl) - n_c1}
    c1_rec = {**M7.record(), "n_key_rows_tested": int(len(st.keys)), "cells": c1_cells,
              "excluded_ids_sha256": rec["excluded_ids_sha256"]["c1_m7"], "equals_lock": True,
              "n_locked_rows_matching": 0,
              "reading": "strictest: every member of an AquaCorr merged row and every site id of a WQP point-date"}
    o2_rec = {"applied": "through the stamped lock (the locked lists hold no O2 row)", "recomputed": False,
              "why": "its references (dev_v5m table, GLORIA samples) are outside looks.DATA_PIN_SPECS",
              "excluded_any_ids_sha256": rec["excluded_ids_sha256"]["any"], "cells": o2_cells}
    return {"c1": c1_rec, "o2": o2_rec}


def check_columns_read(LS, lock: dict) -> dict:
    """Every table the lock functions read here is pinned, with no column the lock did not read."""
    roots = {"PROCESSED": paths.PROCESSED, "RUNS": paths.RUNS_ROOT, "MANIFESTS": paths.MANIFESTS}
    done = dict(LS.COLUMNS_READ)
    for key, cols in done.items():
        tag, rel = key.split(":", 1)
        if tag not in roots:
            raise LoaderError(f"{key}: the lock functions read outside the data roots")
        pinned(Path(roots[tag]) / rel)
        if not set(cols) <= set(lock["record"]["columns_read"].get(key, [])):
            raise LoaderError(f"{key}: columns the lock did not read")
    return done


def preference_nodes(a_win: pd.DataFrame, w_win: pd.DataFrame, locked: set) -> SimpleNamespace:
    """Keys of the 100 m same-date components (AquaCorr merged rows and keys-only WQP rows, every role) that hold a
    locked AquaCorr row: a superset of the components of data.dedupe step (2) (the lock's wqp_preference_possible)."""
    both = pd.concat([a_win[["lat", "lon", "date"]], w_win[["lat", "lon", "date"]]], ignore_index=True)
    comp = (D._components_within(both.lat.to_numpy(float), both.lon.to_numpy(float),
                                 pd.to_datetime(both.date).dt.strftime("%Y-%m-%d").to_numpy(), WQP_PREF_M)
            if len(both) else np.zeros(0, int))
    ca, cw = comp[:len(a_win)], comp[len(a_win):]
    la = a_win["row_id"].isin(locked).to_numpy()
    keep = np.unique(ca[la])
    a = a_win[np.isin(ca, keep)].reset_index(drop=True)
    w = w_win[np.isin(cw, keep)].reset_index(drop=True)
    return SimpleNamespace(a=a, w=w, w_locked=w["row_id"].isin(locked).to_numpy(),
                           flagged=set(a_win["row_id"][la & np.isin(ca, np.unique(cw))]))


def prepare(freeze: dict | None = None, *, sources: Sources | None = None, spec: LockSpec = STAMPED, registry=None,
            lock_module=None, log=print) -> SimpleNamespace:
    """Step 1 of the look, before the claim: everything that needs no label value (see the module docstring)."""
    src = sources if sources is not None else Sources(log=_quiet, spec=spec)
    LS = lock_module if lock_module is not None else lock_script(spec)
    lock = verify_lock(spec, registry, LS)
    st = candidate_stage(LS, src.m7_list())
    exc = reproduce(LS, st, lock)
    cols_read = check_columns_read(LS, lock)
    cand = st.cand
    cell_of_id = {i: CELL_OF[k] for k in CELL_OF for i in lock["ids"][k]}
    locked = cand[cand["row_id"].isin(set(cell_of_id))].reset_index(drop=True)
    if len(locked) != len(cell_of_id) or not (locked["cell_s"].to_numpy() == locked["row_id"].map(cell_of_id)).all():
        raise LoaderError("a locked id is not a candidate of its cell")
    if not locked["protected"].to_numpy(bool).all():
        raise LoaderError("a locked row is not protected under the frozen split rule")
    DM.sensing_date(locked["sensing_time_utc"])                         # G-02: raises before the claim
    # the chip of every locked row is in its pinned shard file
    shard = {}
    for store in CX.STORES:
        ix = src.index(store)
        shard.update(dict(zip(store + ":" + ix["chip_id"].astype(str), ix["shard"].astype(str))))
    full = (locked["chip_store"].astype(str) + ":" + locked["chip_id"].astype(str)).to_numpy()
    if not all(f in shard for f in full):
        raise LoaderError("a locked row's chip is not in the chip index")
    locked["shard"] = [shard[f] for f in full]
    for (store, sh), g in locked.groupby(["chip_store", "shard"]):
        if not set(g["chip_id"].astype(str)) <= src.chip_files(store, sh):
            raise LoaderError(f"shard {store}/{sh}: a locked row's chip is missing")
    # WQP: samples by set (R-9b), side-table coverage and hash
    wq = locked[locked.source == "wqp"]
    want = set(_pairs(wq["point_key"], wq["date"]))
    sk = src.wqp_sample_keys(want)
    sk = sk[sk["jrc_water_ok"].astype("boolean").fillna(False).to_numpy(bool)].reset_index(drop=True)
    sk["date"] = _dates(sk["date"]).to_numpy()
    if (sk["_set"] != TEST_S_WQP_SET).any():
        raise LoaderError(f"R-9b: {int((sk['_set'] != TEST_S_WQP_SET).sum())} samples of Test-S point-dates come "
                          "from another matchup set; stop and report to the lead")
    if set(_pairs(sk["point_key"], sk["date"])) != want:
        raise LoaderError("a locked WQP point-date has no JRC-water sample")
    meta, sha = src.side_meta()
    if not (sha == meta.get("side_table_sha256") == spec.side_table_sha256) or meta.get("rule") != WS.RULE \
            or meta.get("sidecars_left_out") != list(WS.SIDECARS):
        raise LoaderError("the WQP side table is not the stamped one (8ed6a309…) under the ruled rule")
    WS.require_rulings()
    inputs = [paths.PROCESSED / f for f in meta.get("input_files", {}) if (paths.PROCESSED / f).exists()]
    for f in inputs:
        pinned(f)
    if WS.input_fingerprint(inputs) != meta.get("input_files"):
        raise LoaderError("processed wqp_discrete tables changed since the side table was built")
    base_keys = set(sk.loc[sk["target"].isin(D.TARGETS), "sample_key"].astype(str))
    if base_keys - src.side_keys(base_keys):
        raise LoaderError("a sample key of a Test-S point-date is not in the side table")
    # wqp_surface.apply's depth guard (check_depth_read) raises when every kept non-Secchi sample lacks a depth;
    # a sample depth exists only for a sample with a surface result, so presence alone decides it (lead ruling)
    nonsecchi = set(sk.loc[sk["target"].isin(D.TARGETS) & ~sk["target"].isin(WS.M.DEPTH_EXEMPT),
                           "sample_key"].astype(str))
    dp = src.side_depth_present(nonsecchi)
    depth = {"n_non_secchi_samples": len(nonsecchi), "n_depth_present": int(dp["depth_present"].sum()),
             "n_depth_missing": int(len(nonsecchi) - dp["depth_present"].sum())}
    if nonsecchi and not depth["n_depth_present"]:
        raise LoaderError(f"none of the {len(nonsecchi)} locked non-Secchi WQP samples has a sample depth: "
                          "wqp_surface.apply's depth guard would stop the look inside the claim; stop and report")
    # new targets: the R-8 sites of every locked row (superset: every JRC-water site of a WQP point-date), unit keys
    sup = pd.concat([locked[locked.source == "aquacorr"],
                     wq.drop(columns=["site_id"], errors="ignore").merge(
                         sk[["point_key", "date", "site_id"]].drop_duplicates(), on=["point_key", "date"])],
                    ignore_index=True)
    stations = src.stations()
    _, sites, jc = join_sites(sup, stations, TEST_ROLES)
    unit_check = {}                      # targets._prepared refuses another unit: checked here on a superset
    for t in T.SPECS:                    # (every fraction-filtered row, no surface or depth filter), keys only
        uk = src.result_unit_keys(t, sites["site_id"]) if len(sites) else pd.DataFrame(columns=list(UNIT_KEY_COLS))
        uk = uk[T.fraction_mask(uk, t)]
        bad = sorted(set(uk["unit"].fillna("").astype(str)) - {T.SPECS[t].unit})
        if bad:
            raise LoaderError(f"{t}: unit(s) {bad} in the result table for Test-S sites; the rule assumes "
                              f"{T.SPECS[t].unit!r} only (it would refuse inside the claim)")
        unit_check[t] = {"n_rows_checked": int(len(uk))}
    # the context-store pin: the stores still hold what they held at the pin (non-protected chips by id, the
    # withheld ones by count and sha256)
    pin_chips, pin_rec = src.context_pin()
    now = CX.pin_table({s: src.index(s) for s in CX.STORES})
    now_ids = set(now["store"] + ":" + now["store_chip_id"])
    kept = set(pin_chips["store"] + ":" + pin_chips["store_chip_id"])
    wh = CX.withheld_record(sorted(now_ids - kept))
    if not kept <= now_ids or wh["sha256"] != pin_rec["withheld_protected_chip_ids"]["sha256"] \
            or wh["n"] != pin_rec["withheld_protected_chip_ids"]["n"]:
        raise LoaderError("the chip stores differ from the dev_v5m context-store pin (R-7)")
    pref = preference_nodes(st.a_win, st.w_win, set(locked["row_id"]))
    want_flag = set(locked.loc[locked["wqp_pref_possible"].to_numpy(bool), "row_id"])
    if pref.flagged != want_flag:
        raise LoaderError("the WQP-preference components differ from the lock's flags")
    others = pd.concat([st.a_win[~st.a_win["row_id"].isin(set(locked["row_id"]))],
                        st.w_win[~st.w_win["row_id"].isin(set(locked["row_id"]))]], ignore_index=True)
    log(f"[testrows] prepared: {len(locked)} locked rows ({lock['record']['n_ids']}); keys only, before the claim")
    return SimpleNamespace(
        LS=LS, spec=spec, sources=src, lock=lock, stage=st, c1=exc["c1"], o2=exc["o2"], locked=locked,
        cell_of_id=cell_of_id, members=st.members, sample_keys=sk, pref=pref,
        others=others[["row_id", "lat", "lon", "date"]].reset_index(drop=True), stations=stations,
        pin=(pin_chips, pin_rec), join_counts=jc, unit_check=unit_check, columns_read=cols_read, depth=depth,
        freeze_sha256=(freeze or {}).get("_sha256"))


# ------------------------------------------------------------------------------------------------ label assembly
def aquacorr_rows(sel: pd.DataFrame, plan: pd.DataFrame, idx: pd.DataFrame) -> pd.DataFrame:
    """``data.aquacorr_rows`` on the request rows handed in (the frozen function reads the values of every request;
    the same assembly is applied here to the locked members only)."""
    ix = idx.rename(columns={"request_key": "chip_request_key"})
    df = sel.merge(plan, on="chip_request_key", how="left").merge(
        ix[["chip_request_key"] + [c for c in D.IMG_COLS if c in ix.columns]], on="chip_request_key", how="inner")
    st = pd.to_datetime(df.sensing_time_utc, utc=True, errors="coerce")
    same_acq = (df.platform == df.sensor) & (st.dt.strftime("%Y-%m-%d") == pd.to_datetime(df.date_insitu).dt.strftime(
        "%Y-%m-%d")) & df.match_kind.isin(["designated", "alternate_tile"])
    out = pd.DataFrame({"source": "aquacorr", "row_src_id": df.matchup_id.astype(str),
                        "site_id": df.site_id.astype(str), "provider": df.source.astype(str),
                        "lat": df.lat.astype(float), "lon": df.lon.astype(float),
                        "date": pd.to_datetime(df.date_insitu).dt.normalize(), "chip_store": "aquacorr",
                        "same_acquisition": same_acq.to_numpy()})
    for c in D.IMG_COLS:
        if c in df:
            out[c] = df[c].to_numpy()
    lab = df.chla_method_class.astype(str)
    chla = df.chla_value.where(~lab.eq("in_vivo_sensor") & ~df.chla_outlier.astype("boolean").fillna(False))
    out["chla"] = chla.astype(float).to_numpy()
    out["chla_lab"] = lab.eq("extraction_lab").to_numpy()
    for t, c in (("tss", "tss"), ("turbidity", "turbidity"), ("secchi", "sdd")):
        v = df[f"{c}_value"].where(~df[f"{c}_outlier"].astype("boolean").fillna(False))
        out[t] = v.astype(float).to_numpy()
    out["turbidity_unit"] = "NTU_or_FNU_unspecified"
    return out


def chosen_matchups(mt_all: pd.DataFrame, idx: pd.DataFrame) -> pd.DataFrame:
    """The chip of each point-date as ``data.wqp_rows`` chooses it (same-day, chip-ok matchups of every set; most
    centre water pixels, ties to the lowest request key; a chosen request without an ok chip drops the point-date),
    with the image columns of ``data.IMG_COLS``."""
    mt = mt_all[mt_all.win_same_day & mt_all.chip_ok].copy()
    mt["date"] = pd.to_datetime(mt.date).dt.normalize()
    ren = {f"{c}_chip": c for c in WQP_RENAMED}
    mt = mt.drop(columns=[v for v in ren.values() if v in mt.columns]).rename(columns=ren)
    mt = mt.sort_values(["point_key", "date", "scl_c3_n_water", "request_key"], ascending=[True, True, False, True])
    mt = mt.drop_duplicates(["point_key", "date"])
    ix = idx[list(WQP_IDX_COLS)]
    keep = [c for c in D.IMG_COLS if c in mt.columns and c not in ix.columns]
    return mt[["point_key", "date", "request_key"] + keep].merge(ix, on="request_key", how="inner")


def wqp_rows(smp: pd.DataFrame, mt: pd.DataFrame, side: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """``data.wqp_rows`` on the samples handed in (labels through ``wqp_surface.apply`` with the side table rows of
    these samples), with ``mt`` from :func:`chosen_matchups`. Returns (rows, point-date sets for the accounting)."""
    smp = smp[smp.target.isin(D.TARGETS) & smp.jrc_water_ok.astype("boolean").fillna(False)].copy()
    acc = {"with_base_sample": set(_pairs(smp["point_key"], smp["date"]))}
    smp = WS.apply(smp, log=_quiet, side=side)
    acc["with_surface_result"] = set(_pairs(smp["point_key"], smp["date"]))
    fac = pd.Series([D.WQP_UNIT_FACTORS.get(t, {}).get(u, np.nan) for t, u in zip(smp.target, smp.unit)],
                    index=smp.index, dtype=float)
    smp["v"] = smp.value * fac
    smp = smp[np.isfinite(smp.v)].copy()
    smp["date"] = pd.to_datetime(smp.date).dt.normalize()
    if not len(smp):
        return pd.DataFrame(), acc
    piv = smp.pivot_table(index=["point_key", "date"], columns="target", values="v", aggfunc="median").reset_index()
    tu = smp[smp.target == "turbidity"].groupby(["point_key", "date"]).unit.agg(lambda u: "|".join(sorted(set(u))))
    meta = smp.drop_duplicates(["point_key", "date"])[["point_key", "date", "site_id", "lat", "lon", "provider",
                                                        "site_class", "organization"]]
    df = meta.merge(piv, on=["point_key", "date"]).merge(mt, on=["point_key", "date"], how="inner")
    out = pd.DataFrame({"source": "wqp",
                        "row_src_id": (df.point_key + "|" + df.date.dt.strftime("%Y-%m-%d")).to_numpy(),
                        "site_id": df.site_id.astype(str).to_numpy(), "provider": df.provider.astype(str).to_numpy(),
                        "lat": df.lat.astype(float).to_numpy(), "lon": df.lon.astype(float).to_numpy(),
                        "date": df.date.to_numpy(), "chip_store": "wqp", "same_acquisition": True})
    for c in D.IMG_COLS:
        if c in df:
            out[c] = df[c].to_numpy()
    for t in D.TARGETS:
        out[t] = df[t].astype(float).to_numpy() if t in df else np.nan
    out["chla_lab"] = True
    tu_map = tu.to_dict()
    out["turbidity_unit"] = [tu_map.get((p, dd), "") for p, dd in zip(df.point_key, df.date)]
    return out, acc


def wqp_added_rows(sk: pd.DataFrame, mt: pd.DataFrame) -> pd.DataFrame:
    """``orbitv2_build_dev_v5m.added_rows`` for the point-dates handed in: the row's site is the lowest site id of its
    JRC-water samples (any target), the chip as :func:`chosen_matchups`. Keys and image metadata only."""
    smp = sk[sk.jrc_water_ok.astype("boolean").fillna(False)].copy()
    smp["date"] = pd.to_datetime(smp.date).dt.normalize()
    meta = smp.sort_values(["point_key", "date", "site_id"]).drop_duplicates(["point_key", "date"])
    df = meta[["point_key", "date", "site_id", "lat", "lon", "provider"]].merge(mt, on=["point_key", "date"],
                                                                                 how="inner")
    out = pd.DataFrame({"source": "wqp",
                        "row_src_id": (df.point_key + "|" + df.date.dt.strftime("%Y-%m-%d")).to_numpy(),
                        "site_id": df.site_id.astype(str).to_numpy(), "provider": df.provider.astype(str).to_numpy(),
                        "lat": df.lat.astype(float).to_numpy(), "lon": df.lon.astype(float).to_numpy(),
                        "date": df.date.to_numpy(), "chip_store": "wqp", "same_acquisition": True})
    for c in D.IMG_COLS:
        if c in df:
            out[c] = df[c].to_numpy()
    return out


def join_sites(rows: pd.DataFrame, stations: pd.DataFrame, roles=TEST_ROLES) -> tuple[np.ndarray, pd.DataFrame, dict]:
    """``orbitv2_build_dev_v5m.join_sites`` (R-8 / C-9, from keys only) with the split roles of the rows served here
    in the place of the development roles (``tests/test_orbit_v2_testrows.py`` checks equality with the builder for
    the development roles)."""
    site = np.full(len(rows), None, dtype=object)
    buf = rows.buffer_excluded.to_numpy(bool)
    r_role = rows.role.astype(str).to_numpy()
    own_row = np.isin(r_role, roles) & ~buf
    stations = stations.drop_duplicates("site_id")
    stations = stations.assign(site_id=stations.site_id.astype(str))
    wq = (rows.source == "wqp").to_numpy() & own_row
    r_site = rows.site_id.astype(str).to_numpy()
    counts = {"wqp_rows_non_buffer": int(wq.sum())}
    st_w = pd.DataFrame(columns=["site_id", "role", "buffer_excluded"])
    if wq.any():
        wroles = T.site_roles(stations[stations.site_id.isin(set(r_site[wq]))], log=_quiet).set_index("site_id")
        s_role = wroles.role.reindex(r_site).fillna("").astype(str).to_numpy()
        s_wb = wroles.waterbody.reindex(r_site).fillna("").astype(str).to_numpy()
        s_buf = wroles.buffer_excluded.reindex(r_site).astype("boolean").fillna(True).to_numpy(bool)
        okw = wq & (s_role == r_role) & (s_wb == rows.waterbody.astype(str).to_numpy()) & ~s_buf
        site[okw] = r_site[okw]
        counts["wqp_rows_with_site"] = int(okw.sum())
        counts["wqp_rows_station_role_or_waterbody_differs_unknown_or_buffer_no_site"] = int((wq & ~okw).sum())
        st_w = pd.DataFrame({"site_id": r_site[okw], "role": r_role[okw], "buffer_excluded": False}).drop_duplicates()
    else:
        counts["wqp_rows_with_site"] = 0
    aq = np.flatnonzero((rows.source == "aquacorr").to_numpy() & own_row)
    st_a = pd.DataFrame(columns=["site_id", "role", "buffer_excluded"])
    if aq.size:
        from scipy.spatial import cKDTree

        st = stations
        slat, slon = st.lat_std.fillna(st.lat).to_numpy(float), st.lon_std.fillna(st.lon).to_numpy(float)
        ok = np.isfinite(slat) & np.isfinite(slon)
        st, slat, slon = st[ok].reset_index(drop=True), slat[ok], slon[ok]
        a = rows.iloc[aq]
        tree = cKDTree(T._unit_xyz(a.lon.to_numpy(float), a.lat.to_numpy(float)))
        chord = 2.0 * np.sin(T.JOIN_RADIUS_M * 1.05 / 6_371_008.8 / 2.0)
        near = np.array([len(x) > 0 for x in tree.query_ball_point(T._unit_xyz(slon, slat), chord)])
        counts["stations_within_100m_of_an_aquacorr_row"] = int(near.sum())
        if near.any():
            sr = T.site_roles(st[near], log=_quiet)
            ok_st = sr[sr.role.isin(roles) & ~sr.buffer_excluded.astype(bool)].reset_index(drop=True)
            counts["of_which_stations_of_these_roles"] = int(len(ok_st))
            j = T.nearest_station(a[["lon", "lat", "waterbody", "role"]], ok_st)
            got = j.join_site_id.notna().to_numpy()
            if got.any():
                d = ok_st.set_index("site_id")
                same = (d.role.reindex(j.join_site_id[got]).to_numpy() == a.role.to_numpy()[got]) & (
                    d.waterbody.reindex(j.join_site_id[got]).to_numpy() == a.waterbody.to_numpy()[got])
                if not same.all():
                    raise LoaderError("a joined station has another water body or split role than its row")
            site[aq[got]] = j.join_site_id.to_numpy()[got]
            counts["aquacorr_rows_with_station"] = int(got.sum())
            st_a = ok_st.loc[ok_st.site_id.isin(set(j.join_site_id[got])), ["site_id", "role", "buffer_excluded"]]
    sites = pd.concat([st_w, st_a], ignore_index=True).drop_duplicates(["site_id", "role"])
    if sites.site_id.duplicated().any():
        raise LoaderError("a site id appears with two split roles")
    counts["rule"] = T.RULE_R8
    return site, sites.reset_index(drop=True), counts


def new_targets(rows: pd.DataFrame, site: np.ndarray, sites: pd.DataFrame, src: Sources) -> tuple[pd.DataFrame, dict]:
    """New-target columns of ``rows`` (``targets.site_date_labels`` + ``targets.join_site_date``), read for the
    rows' own (site, date) pairs."""
    r = pd.DataFrame({"site_id": pd.Series(site, index=rows.index).fillna("").astype(str), "date": rows.date})
    has = r["site_id"].to_numpy() != ""
    want = set(_pairs(r["site_id"][has], r["date"][has]))
    out, counts = {}, {}
    for t in T.SPECS:
        res = src.results(t, sites["site_id"], want) if want else pd.DataFrame()
        if len(res):
            lab, c = T.site_date_labels(res, t)
            j = T.join_site_date(r, lab, t)
            for col in j.columns:
                out[col] = j[col].to_numpy()
        else:
            out[t], out[f"{t}_cens"], out[f"{t}_dl"] = np.full(len(rows), np.nan), np.zeros(len(rows), bool), \
                np.full(len(rows), np.nan)
            c = {}
        counts[t] = {**c, "n_result_rows_read": int(len(res)), "rows_quantified": int(np.isfinite(out[t]).sum()),
                     "rows_left_censored": int(np.asarray(out[f"{t}_cens"], bool).sum())}
    return pd.DataFrame(out, index=rows.index), counts


def _dates(x) -> pd.Series:
    return pd.to_datetime(pd.Series(np.asarray(x))).dt.normalize()


def _nodes(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Rows handed to data.dedupe as graph nodes (keys and, for AquaCorr, the merge columns)."""
    cols = {"source": source, "lat": df["lat"].to_numpy(float), "lon": df["lon"].to_numpy(float),
            "date": _dates(df["date"]).to_numpy(), "row_id": df["row_id"].astype(str).to_numpy()}
    if source == "aquacorr":
        cols.update(platform=df["platform"].astype(str).to_numpy(), scl_c3_n_water=df["scl_c3_n_water"].to_numpy(float),
                    row_src_id=df["row_src_id"].astype(str).to_numpy())
    out = pd.DataFrame(cols)
    for t in D.TARGETS:
        out[t] = np.nan
    return out


def wqp_preference(pref: SimpleNamespace, labelled_wqp_ids: set) -> dict:
    """``data.dedupe`` step (2) on the components of :func:`preference_nodes`: run once with the locked WQP rows that
    carry a label and once adding the non-locked WQP rows (never read; presumed labelled). Returns the sets of
    locked AquaCorr ids dropped by each run."""
    a = _nodes(pref.a, "aquacorr")
    w = _nodes(pref.w, "wqp")
    real = w[pref.w_locked & w["row_id"].isin(labelled_wqp_ids).to_numpy()]
    presumed = w[~pref.w_locked]
    out = {}
    for name, ww in (("real", real), ("presumed", pd.concat([real, presumed], ignore_index=True))):
        kept = D.dedupe(pd.concat([a, ww], ignore_index=True), log=_quiet)
        out[name] = set(a["row_id"]) - set(kept.loc[kept.source == "aquacorr", "row_id"])
    return out


def _cell_check(df: pd.DataFrame, cell_of_id: dict, what: str) -> None:
    cell = LK.test_s_cell(df)
    want = df["row_id"].map(cell_of_id).fillna("").to_numpy()
    if (want == "").any():
        raise LoaderError(f"{int((want == '').sum())} {what} are not locked ids")
    if (cell != want).any():
        raise LoaderError(f"{int((cell != want).sum())} {what} fall in another cell than their locked cell")


# ------------------------------------------------------------------------------------------------ load
def load(freeze: dict, prepared: SimpleNamespace | None = None, *, sources: Sources | None = None,
         spec: LockSpec = STAMPED, registry=None, lock_module=None, log=print):
    """(table, pixels, features, (context meta, context arrays), record) of the Test-S rows in the dev_v5m format,
    read inside the open ``M2S/test`` claim of ``freeze`` only."""
    LK.require_open_claim(freeze)            # nothing at all is read without the open claim of this freeze
    p = prepared if prepared is not None else prepare(freeze, sources=sources, spec=spec, registry=registry,
                                                      lock_module=lock_module, log=log)
    if p.freeze_sha256 is None or p.freeze_sha256 != freeze.get("_sha256"):
        raise LoaderError("the keys were prepared under no freeze or another freeze")
    src, LS, keys = (sources if sources is not None else p.sources), p.LS, p.locked
    gate = LK.check_rows(keys["protected"].to_numpy(bool), allow_test=True, what="Test-S rows")   # v1's pattern
    if not len(keys) or gate.get("n_protected") != len(keys) or gate.get("freeze_sha256") != freeze.get("_sha256"):
        raise LoaderError("the gate did not authorise exactly the locked Test-S rows of this freeze")
    # ---- AquaCorr: the locked merged rows from their members (data.aquacorr_rows, data.dedupe step 1)
    aq = keys[keys.source == "aquacorr"]
    mem = p.members[p.members["_k"].isin(set(aq["_k"]))]
    pair_m = set(zip(mem.row_src_id.astype(str), mem.chip_id.astype(str)))
    sel = src.aquacorr_requests(mem["row_src_id"].unique())
    araw = aquacorr_rows(sel, src.aquacorr_plan(), src.index("aquacorr"))
    araw = araw[[x in pair_m for x in zip(araw.row_src_id.astype(str), araw.chip_id.astype(str))]]
    araw = araw[D.image_qc(araw).to_numpy()].reset_index(drop=True)
    if set(zip(araw.row_src_id.astype(str), araw.chip_id.astype(str))) != pair_m or araw[["row_src_id", "chip_id"]] \
            .duplicated().any():
        raise LoaderError("the AquaCorr member rows differ from the locked keys")
    merged = D.dedupe(araw, log=_quiet) if len(araw) else araw.assign(n_merged=pd.Series(dtype=int))
    merged["row_id"] = LS.row_ids(merged.source, merged.row_src_id, merged.chip_id)
    if set(merged["row_id"]) != set(aq["row_id"]):
        raise LoaderError("the AquaCorr merge differs from the locked merged rows")
    # ---- WQP: data.wqp_rows on the locked point-dates
    wk = keys[keys.source == "wqp"]
    want = set(_pairs(wk["point_key"], wk["date"]))
    smp, mt, wbase, wacc = pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {"with_base_sample": set(),
                                                                            "with_surface_result": set()}
    if want:
        smp = src.wqp_samples(want)
        mt = chosen_matchups(src.wqp_matchups(want), src.index("wqp"))
        base_samples = smp[smp.target.isin(D.TARGETS) & smp.jrc_water_ok.astype("boolean").fillna(False)]
        wbase, wacc = wqp_rows(smp, mt, src.side_table(base_samples["sample_key"]))
    if len(wbase):
        wbase["row_id"] = LS.row_ids(wbase.source, wbase.row_src_id, wbase.chip_id)
        if not set(wbase["row_id"]) <= set(wk["row_id"]) or not D.image_qc(wbase).all():
            raise LoaderError("a WQP row differs from its locked key row (chip or image QC)")
        wbase["n_merged"] = 1
    else:
        wbase = pd.DataFrame({"row_id": pd.Series(dtype=object)})
    # ---- WQP preference (data.dedupe step 2), every node a keys-only row; non-locked WQP rows presumed labelled
    pref = wqp_preference(p.pref, set(wbase["row_id"]))
    drop_aq = pref["presumed"]
    df = pd.concat([merged[~merged["row_id"].isin(drop_aq)], wbase], ignore_index=True)
    df = LS.assign_split(df.drop(columns=["row_id"]))                       # build_table: split after the dedupe
    df["row_id"] = LS.row_ids(df.source, df.row_src_id, df.chip_id)
    _cell_check(df, p.cell_of_id, "base rows")
    LK.require_test_s_only(df, "Test-S rows")
    labels = {"invalid_range_dropped": D.apply_valid_ranges(df),
              "turbidity_unit_classes": D.apply_turbidity_unit_policy(df)}   # O33: NTU + unspecified are fitted
    df = df[df[list(D.TARGETS) + ["turbidity_fnu"]].notna().any(axis=1)].reset_index(drop=True)
    df["doy"] = pd.to_datetime(df.date).dt.dayofyear
    df["year"] = pd.to_datetime(df.date).dt.year
    df = df.rename(columns={"turbidity_fnu": "turbidity_fnu_v1"})          # dev_v5m: v1's column, carried
    # ---- dev_v5m added rows: locked WQP point-dates without a base row
    no_base = wk[~wk["row_id"].isin(set(df["row_id"]))]
    add = pd.DataFrame()
    if len(no_base):
        add = wqp_added_rows(p.sample_keys[np.isin(_pairs(p.sample_keys["point_key"], p.sample_keys["date"]),
                                                   list(_pairs(no_base["point_key"], no_base["date"])))], mt)
    if len(add):
        if not D.image_qc(add).all():
            raise LoaderError("an added-row candidate fails the image QC its locked key row passed")
        add = LS.assign_split(add)
        add["row_id"] = LS.row_ids(add.source, add.row_src_id, add.chip_id)
        _cell_check(add, p.cell_of_id, "added rows")
        oth = p.others[_dates(p.others["date"]).isin(set(_dates(add["date"]))).to_numpy()]
        nodes = pd.concat([df[["lat", "lon", "date"]], oth[["lat", "lon", "date"]], add[["lat", "lon", "date"]]],
                          ignore_index=True)
        comp = D._components_within(nodes.lat.to_numpy(float), nodes.lon.to_numpy(float),
                                    _dates(nodes["date"]).dt.strftime("%Y-%m-%d").to_numpy(), ADDED_RADIUS_M)
        nb = len(df) + len(oth)
        gave_way = np.isin(comp[nb:], comp[:nb])
        gave_way_ids = set(add["row_id"][gave_way])
        to_real = np.isin(comp[nb:], comp[:len(df)])           # a locked base row is in the component
        gave_way_presumed_ids = set(add["row_id"][gave_way & ~to_real])
        add = add[~gave_way].reset_index(drop=True)
        add["n_merged"] = 1
        add["doy"] = pd.to_datetime(add.date).dt.dayofyear
        add["year"] = pd.to_datetime(add.date).dt.year
    else:
        gave_way_ids, gave_way_presumed_ids = set(), set()
    rows = pd.concat([df.assign(added=False), add.assign(added=True)], ignore_index=True)
    rows["added"] = rows["added"].astype(bool)
    rows["chip_date"] = DM.sensing_date(rows.sensing_time_utc).to_numpy()
    site, sites, jc = join_sites(rows, p.stations, TEST_ROLES)
    new, tcounts = new_targets(rows, site, sites, src)
    rows = pd.concat([rows, new], axis=1)
    has_new = np.zeros(len(rows), bool)
    for t in T.SPECS:
        has_new |= rows[t].notna().to_numpy() | rows[f"{t}_cens"].to_numpy(bool)
    rows = rows[~rows["added"].to_numpy() | has_new]
    rows = rows.sort_values(["added", "row_id"]).reset_index(drop=True)
    # ---- the rows are locked ids of their own cell, each once; the rest is counted by reason
    _cell_check(rows, p.cell_of_id, "rows")
    LK.require_test_s_only(rows, "Test-S rows")
    if rows["row_id"].duplicated().any():
        raise LoaderError("a locked id yields two rows")
    kept = set(rows["row_id"])
    k_row = keys.set_index("row_id").loc[rows["row_id"]]
    split_differs = int(((k_row["waterbody"].astype(str).to_numpy() != rows["waterbody"].astype(str).to_numpy())
                         | (k_row["block"].astype(str).to_numpy() != rows["block"].astype(str).to_numpy())).sum())
    why = {}
    for rid in aq["row_id"]:
        if rid not in kept:
            why[rid] = ("wqp_preference" if rid in pref["real"] else "wqp_preference_presumed_label"
                        if rid in drop_aq else "no_label_after_rules")
    wkey = dict(zip(wk["row_id"], _pairs(wk["point_key"], wk["date"])))
    for rid in wk["row_id"]:
        if rid not in kept:
            pdk = wkey[rid]
            why[rid] = ("surface_rule" if pdk in wacc["with_base_sample"] and pdk not in wacc["with_surface_result"]
                        else "added_row_gives_way" if rid in gave_way_ids else "no_label_after_rules")
    no_label, row_counts, presumed = {}, {}, {}
    for k, c in CELL_OF.items():
        ids = p.lock["ids"][k]
        m = rows["row_id"].isin(ids).to_numpy()
        no_label[k] = {r: int(sum(1 for i in ids if why.get(i) == r)) for r in REASONS}
        presumed[k] = {"wqp_preference_presumed_label": no_label[k]["wqp_preference_presumed_label"],
                       "added_row_gives_way_to_a_presumed_base_row": int(sum(
                           1 for i in ids if why.get(i) == "added_row_gives_way" and i in gave_way_presumed_ids))}
        row_counts[k] = {"n_locked": len(ids), "n_rows": int(m.sum()), "n_base": int((m & ~rows["added"]).sum()),
                         "n_added": int((m & rows["added"]).sum())}
        if row_counts[k]["n_rows"] + sum(no_label[k].values()) != len(ids):
            raise LoaderError(f"{c}: rows and no-label reasons do not add up to the locked ids")
    # ---- chip arrays and the R-7 context set of test-role chips (inside the claim)
    pix = src.pixels(rows)
    feats = src.row_features(rows, pix)
    pin_chips, pin_rec = p.pin
    cand = src.context_candidates()
    cand = cand[(cand["role"].astype(str).isin(TEST_ROLES)) & ~cand["buffer_excluded"].to_numpy(bool)]
    cand = cand.reset_index(drop=True)
    rctx = rows[["waterbody", "in_lake", "block", "role", "lon", "lat"]].assign(date=rows.chip_date)
    cidx, cdt, ccounts = CX.select(rctx, cand[list(CX.CAND_COLS)])
    used = np.unique(cidx[cidx >= 0])
    remap = np.full(len(cand), -1, np.int64)
    remap[used] = np.arange(used.size)
    cidx = np.where(cidx >= 0, remap[np.clip(cidx, 0, None)], -1)
    cmeta = cand.iloc[used].reset_index(drop=True)
    in_pin = [f"{a}/{b}" in pin_rec["shard_sha256"] for a, b in zip(cmeta.store, cmeta.shard)]
    n_sh = CX.check_pinned_shards(pin_rec, zip(cmeta.store[in_pin], cmeta.shard[in_pin]))
    carrays = src.context_arrays(cmeta)
    feats.update(cidx=cidx, cdt=cdt)
    DM.check_context(rows, cidx, cdt, cmeta)
    cmeta_out = cmeta[list(CTX_META_COLS)]
    rec = {"loader": __name__, "look": LOOK, "freeze_sha256": freeze.get("_sha256"),
           "gate": {k: gate.get(k) for k in ("n_protected", "freeze_sha256", "look")},
           "lock": {"sha256": p.lock["sha256"], "lock_row": p.lock["lock_row"], "stamp_row": p.lock["stamp_row"],
                    "candidate_ids_sha256": p.lock["record"]["candidate_ids_sha256"], "reproduced": True},
           "c1": p.c1, "o2": p.o2, "rows": row_counts, "no_label": no_label,
           "no_label_reason_order": list(REASONS), "presumed": presumed, "depth_presence_before_claim": p.depth,
           "n_rows_waterbody_or_block_differs_from_the_locked_key_row": split_differs,
           "wqp_preference": {"n_dropped": len(pref["real"]), "n_dropped_presumed_label": len(drop_aq - pref["real"]),
                              "presumed": "a non-locked WQP row of the component is never read and is presumed "
                                          "labelled (strictest reading)"},
           "labels": {**labels, "side_table_sha256": p.spec.side_table_sha256, "wqp_rule": WS.RULE,
                      "aquacorr_doc_acdom": "not read (R-9: AquaCorr states no unit)",
                      "join_sites": jc, "new_targets": tcounts},
           "values_read": {"aquacorr_request_rows": int(len(sel)), "wqp_sample_rows": int(len(smp)),
                           "wqp_discrete_rows": {t: v["n_result_rows_read"] for t, v in tcounts.items()}},
           "context": {**ccounts, "n_context_chips": int(len(cmeta)), "n_shards_checked_against_the_pin": n_sh,
                       "n_shards_covered_by_the_freeze_content_pin_only": int(len(set(
                           zip(cmeta.store[[not x for x in in_pin]], cmeta.shard[[not x for x in in_pin]]))))}}
    log(f"[testrows] {row_counts} (counts only)")
    return rows, pix, feats, (cmeta_out, carrays), _norm(rec)
