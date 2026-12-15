#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""One-time Test-free, test-role-free copy of the AquaCorr Landsat window MEANS that "RF re-implemented after Rubin
et al. 2021" needs (lead ruling O43 item 3, second option; O40). After review this copy is built once, pinned by sha256,
and is the only AquaCorr source of any D3 fit and of the materialisation refits. No D3 fit opens the raw table.

**Procedure.**
1. **Keys first** (:data:`KEY_COLS`): ``matchup_id, site_id, lat, lon, date_insitu, sensor, passed_qc, region,
   source``. No label column and no band column is read at this step.
2. **Roles, read-only:** frozen split-v3 roles per ``site_id`` at its first coordinate (as the Test-L lock and
   dev_v6a), with ``devv6a.roles``: ``orbit.split.assign`` over ``devv6a.lakes_readonly``, the procedure dev_v6a's own
   rows were assigned with (imported; the shared lake cache is never written). It is the Test-L lock script's
   ``lakes_readonly`` with one change: point keys are compared as unicode arrays, because numpy 2.x compares a
   unicode array against the cache's object array in an O(n·m) loop (the lock's function did not finish its set
   difference in 470 s here). ``tblock`` from ``orbit.split.time_block``. A row without finite coordinates has no
   role.
3. **Kept rows:** Landsat (L5 / L7 / L8 / L9) rows whose role is known and NOT test, and that are not protected
   (role test, or tblock test / test_b, i.e. dated ≥ 2024-01-01: amendment §4.2). Every test-role row is excluded,
   not only the Test-L ids; the kept ids must not meet the Test-L list.
4. **Then** the band columns Rubin needs (blue, green, red, NIR and SWIR2 window means of each sensor's
   ``srf.AQUACORR_BANDS``: ``d3rf.columns("rubin")``) are read, with a reader filter on the kept ``matchup_id``.
   No label column is read at any step.
5. **Assertions (keys only; the build refuses on any failure; counts go into the log):**
   - (a) :func:`check_testl`: every locked Test-L id that is a Landsat row of the table is PROTECTED, and none is
     kept;
   - (b) :func:`check_v6a_roles`: the role and block assigned here equal dev_v6a's stored ``role`` and ``block``
     (``rows.parquet``, columns ``matchup_id, role, block`` only, sha256 checked) on every overlapping row, and every
     dev_v6a row overlaps;
   - (b) :func:`reconcile_lock`: the protected test-role Landsat rows that meet the Test-L lock's candidate
     definition (passed_qc, US_conus, in-lake, not buffer-excluded, dated ≤ 2023-12-31) number exactly the lock
     record's ``candidates_before_exclusions`` (39,283), and the total test-role Landsat count is logged.
6. Output: the keys, the split columns and those band columns of the kept rows, written once (``O_EXCL``, mode 0444),
   plus a JSON build log (:data:`STATEMENT`, input sha256, counts by role and sensor, output sha256,
   ``label_values_read: false``).

    python -B scripts/data/orbitv3_aquacorr_landsat_nontest.py --dry-run   # keys only: counts, writes nothing
    python -B scripts/data/orbitv3_aquacorr_landsat_nontest.py --write     # once, after review
    python -B scripts/data/orbitv3_aquacorr_landsat_nontest.py --pin       # once, after --write: registry pin row

``--dry-run`` reads the key columns only and decodes no band column.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "4"
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd

from sentinel.core import paths
from sentinel.models.orbit import split as SP
from sentinel.models.orbit_v3 import d3rf as D3

TAG = "20261214"
AQUACORR = paths.PROCESSED / "aquacorr_global" / D3.RAW_NAME
AQUACORR_SHA256 = "e73c17073170b604802a941c52d996a1c90103e2944bd10d499ca3243a6283c2"
SPLIT_SHA256 = "ffe288f2fafecada964fc8125dcd35ddd9b332d3a04f782d0298e01f097a5e32"
OUT = D3.NONTEST_COPY
V6A_ROWS = paths.RUNS_ROOT / "orbit" / "cache" / "dev_v6a" / "rows.parquet"
V6A_ROWS_SHA256 = "8f39e47c11103c49636d0783052bcefedeaeb6b0b086a99078ad4d1b117e0a12"   # dev_v6a info.json
TESTL_LOCK = REPO / "docs" / "preregistration" / "orbit_testL_lock_20261207.json"
TESTL_LOCK_SHA256 = "3942896056a86069c60071b2820fc367d228061f617c34d581e859d7c0e77487"
LOCK_END = pd.Timestamp("2023-12-31")
LOG = OUT.with_suffix(".json")
PIN_EXPERIMENT = D3.COPY_PIN_EXPERIMENT
KEY_COLS = ["matchup_id", "site_id", "lat", "lon", "date_insitu", "sensor", "passed_qc", "region", "source"]
SPLIT_COLS = ["waterbody", "in_lake", "block", "role", "buffer_excluded"]
LANDSAT = D3.LANDSAT
STATEMENT = ("column pages holding test-role rows are decoded once in memory by the parquet reader and discarded; "
             "only non-test rows are written; no protected value is retained, compared or logged")


class CopyError(RuntimeError):
    pass


def band_columns() -> list[str]:
    return D3.columns("rubin")


def read_keys(path: Path) -> pd.DataFrame:
    """Key columns only."""
    import pyarrow.parquet as pq

    return pq.read_table(str(path), columns=KEY_COLS).to_pandas()


def split_roles(lon, lat) -> pd.DataFrame:
    """Frozen split-v3 columns per point: ``devv6a.roles`` (read-only lake lookup; dev_v6a's own procedure)."""
    from sentinel.models.orbit_v3 import devv6a as V

    return V.roles(np.asarray(lon, float), np.asarray(lat, float))


def assign_roles(keys: pd.DataFrame, role_fn=split_roles) -> pd.DataFrame:
    """Keys plus split columns (per site_id at its first finite coordinate), date, tblock and protected."""
    x = keys.copy()
    x["matchup_id"] = x.matchup_id.astype(np.int64)
    x["date"] = pd.to_datetime(x.date_insitu).dt.normalize()
    fin = np.isfinite(x.lat.to_numpy(float)) & np.isfinite(x.lon.to_numpy(float))
    sites = x[fin].drop_duplicates("site_id")[["site_id", "lat", "lon"]].reset_index(drop=True)
    sp = role_fn(sites.lon.to_numpy(float), sites.lat.to_numpy(float)).reset_index(drop=True)
    sites = pd.concat([sites[["site_id"]], sp[SPLIT_COLS]], axis=1)
    x = x.merge(sites, on="site_id", how="left")
    x.loc[~fin, "role"] = np.nan                 # no finite coordinate: no role, never kept
    x["tblock"] = SP.time_block(x.date.to_numpy())
    x["protected"] = (x.role.astype(str) == "test").to_numpy() | np.isin(x.tblock.astype(str), ["test", "test_b"])
    return x


def kept_mask(x: pd.DataFrame) -> np.ndarray:
    return (x.sensor.astype(str).isin(LANDSAT).to_numpy() & x.role.notna().to_numpy()
            & (x.role.astype(str) != "test").to_numpy() & ~x.protected.to_numpy(bool))


def counts(x: pd.DataFrame, keep: np.ndarray) -> dict:
    ls = x[x.sensor.astype(str).isin(LANDSAT)]
    by = ls.groupby([ls.role.astype(str).fillna("none"), ls.sensor.astype(str)]).size()
    return {"n_rows_table": int(len(x)), "n_landsat": int(len(ls)),
            "landsat_by_role_sensor": {f"{r}|{s}": int(n) for (r, s), n in by.items()},
            "n_landsat_no_role": int(ls.role.isna().sum()),
            "n_landsat_protected": int(ls.protected.sum()),
            "n_kept": int(keep.sum()),
            "kept_by_role_sensor": {f"{r}|{s}": int(n) for (r, s), n in
                                    x[keep].groupby([x.role[keep].astype(str), x.sensor[keep].astype(str)])
                                    .size().items()}}


def check_testl(x: pd.DataFrame, keep: np.ndarray, testl: np.ndarray) -> dict:
    """(a) Every locked Test-L id that is a Landsat row of the table is protected, and none is kept."""
    mid = x.matchup_id.to_numpy(np.int64)
    is_t = np.isin(mid, testl)
    land = x.sensor.astype(str).isin(LANDSAT).to_numpy()
    t_land = is_t & land
    n_unprot = int((t_land & ~x.protected.to_numpy(bool)).sum())
    n_kept = int((is_t & keep).sum())
    out = {"n_testL_ids": int(len(testl)), "n_testL_landsat_rows_in_table": int(t_land.sum()),
           "n_testL_in_table_not_landsat": int((is_t & ~land).sum()),
           "n_testL_ids_absent_from_table": int((~np.isin(testl, mid)).sum()),
           "n_testL_landsat_not_protected": n_unprot, "n_testL_kept": n_kept}
    if n_unprot or n_kept:
        raise CopyError(f"Test-L check failed: {n_unprot} locked Landsat rows are not protected, {n_kept} are kept")
    return out


def check_v6a_roles(x: pd.DataFrame, rows_path: Path = V6A_ROWS, rows_sha256: str = V6A_ROWS_SHA256) -> dict:
    """(b) The role and block assigned here equal dev_v6a's stored ones on every overlapping row (keys only)."""
    import pyarrow.parquet as pq

    if D3.sha_file(rows_path) != rows_sha256:
        raise CopyError(f"{rows_path}: sha256 differs from dev_v6a's recorded {rows_sha256[:12]}")
    v = pq.read_table(str(rows_path), columns=["matchup_id", "role", "block"]).to_pandas()
    v["matchup_id"] = v.matchup_id.astype(np.int64)
    m = v.merge(x[["matchup_id", "role", "block"]], on="matchup_id", how="left", suffixes=("_v6a", "_here"),
                validate="one_to_one", indicator=True)
    both = (m._merge == "both").to_numpy()
    role_eq = (m.role_v6a.astype(str) == m.role_here.astype(str)).to_numpy() & both
    block_eq = (m.block_v6a.astype(str) == m.block_here.astype(str)).to_numpy() & both
    out = {"n_v6a_rows": int(len(v)), "n_overlap": int(both.sum()), "n_v6a_rows_absent": int((~both).sum()),
           "n_role_mismatch": int((both & ~role_eq).sum()), "n_block_mismatch": int((both & ~block_eq).sum())}
    if out["n_v6a_rows_absent"] or out["n_role_mismatch"] or out["n_block_mismatch"]:
        raise CopyError(f"dev_v6a role check failed: {out}")
    return out


def reconcile_lock(x: pd.DataFrame, lock_path: Path = TESTL_LOCK, lock_sha256: str = TESTL_LOCK_SHA256) -> dict:
    """(b) The protected test-role Landsat rows that meet the Test-L lock's candidate definition number exactly the
    lock record's ``candidates_before_exclusions``."""
    if D3.sha_file(lock_path) != lock_sha256:
        raise CopyError(f"{lock_path}: sha256 differs from the Test-L lock record {lock_sha256[:12]}")
    rec = json.loads(Path(lock_path).read_text())
    land = x.sensor.astype(str).isin(LANDSAT).to_numpy()
    test = (x.role.astype(str) == "test").to_numpy()
    prot = x.protected.to_numpy(bool)
    cand = (land & test & (x.passed_qc == True).to_numpy()                                    # noqa: E712
            & x.region.astype(str).str.startswith("US_conus").to_numpy()
            & (x.in_lake == True).to_numpy() & ~x.buffer_excluded.astype(bool).to_numpy()      # noqa: E712
            & (x.date <= LOCK_END).to_numpy())
    out = {"n_test_role_landsat": int((land & test).sum()),
           "n_test_role_landsat_protected": int((land & test & prot).sum()),
           "n_lock_candidates_here": int(cand.sum()), "n_lock_candidates_recorded": int(rec["candidates_before_exclusions"]),
           "n_lock_candidates_not_protected": int((cand & ~prot).sum())}
    if out["n_test_role_landsat_protected"] != out["n_test_role_landsat"] \
            or out["n_lock_candidates_here"] != out["n_lock_candidates_recorded"] or out["n_lock_candidates_not_protected"]:
        raise CopyError(f"split-v3 test-role reconciliation failed: {out}")
    return out


def read_bands(path: Path, ids) -> pd.DataFrame:
    """Rubin's band columns of exactly ``ids`` (reader filter on matchup_id). The parquet reader decodes the column
    pages of the row groups, test-role rows included, in memory; the filter drops them before anything is returned."""
    import pyarrow as pa
    import pyarrow.dataset as ds

    ids = np.asarray(ids, np.int64)
    t = ds.dataset(str(path), format="parquet").to_table(
        columns=["matchup_id", *band_columns()], filter=ds.field("matchup_id").isin(pa.array(ids, pa.int64())))
    return t.to_pandas()


def write_once(p: Path, data: bytes) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)


def build(*, write: bool, path: Path = AQUACORR, out: Path = OUT, log_path: Path = LOG, role_fn=split_roles,
          aquacorr_sha256: str = AQUACORR_SHA256, split_sha256: str = SPLIT_SHA256, testl_path=D3.TESTL_IDS,
          testl_sha256: str = D3.TESTL_SHA256, v6a_rows: Path = V6A_ROWS, v6a_rows_sha256: str = V6A_ROWS_SHA256,
          lock_path: Path = TESTL_LOCK, lock_sha256: str = TESTL_LOCK_SHA256) -> dict:
    if write and (Path(out).exists() or Path(log_path).exists()):
        raise CopyError(f"{out} or its log exists: the copy is built once")
    if D3.sha_file(path) != aquacorr_sha256:
        raise CopyError(f"{path}: sha256 differs from {aquacorr_sha256[:8]}")
    if split_sha256 != SPLIT_SHA256 or SP.split_sha256() != SPLIT_SHA256:
        raise CopyError("the frozen split-v3 file differs from ffe288f2")
    x = assign_roles(read_keys(path), role_fn)
    keep = kept_mask(x)
    testl = D3.load_testl_ids(testl_path, testl_sha256)
    ids = x.matchup_id.to_numpy(np.int64)[keep]
    if pd.Index(ids).duplicated().any():
        raise CopyError("duplicated matchup_id among the kept rows")
    checks = {"testL": check_testl(x, keep, testl), "v6a_roles": check_v6a_roles(x, v6a_rows, v6a_rows_sha256),
              "lock_reconciliation": reconcile_lock(x, lock_path, lock_sha256)}
    log = {"script": "scripts/data/orbitv3_aquacorr_landsat_nontest.py",
           "script_sha256": D3.sha_file(Path(__file__).resolve()),
           "statement": STATEMENT, "ruling": "O43 item 3 (row 0967f109bff9)",
           "inputs_sha256": {"aquacorr_matchups": aquacorr_sha256, "orbit_split_v3": SP.split_sha256(),
                             "testL_ids": testl_sha256, "dev_v6a_rows": v6a_rows_sha256,
                             "testL_lock_record": lock_sha256},
           "role_assignment": "devv6a.roles: orbit.split.assign over devv6a.lakes_readonly, per site_id at its first "
                              "finite coordinate (dev_v6a's and the Test-L lock's procedure)",
           "key_columns": KEY_COLS, "band_columns": band_columns(), "label_values_read": False,
           "selection": "Landsat L5/L7/L8/L9, split-v3 role known and not test, not protected (tblock test/test_b)",
           "counts": counts(x, keep), "checks": checks}
    if not write:
        log["dry_run"] = True
        return log
    b = read_bands(path, ids)
    if len(b) != len(ids) or not np.array_equal(np.sort(b.matchup_id.to_numpy(np.int64)), np.sort(ids)):
        raise CopyError("band read returned rows other than the kept ids")
    cols = ["matchup_id", "site_id", "lat", "lon", "date", "sensor", "passed_qc", "region", "source", *SPLIT_COLS,
            "tblock"]
    o = x.loc[keep, cols].merge(b, on="matchup_id", how="inner", validate="one_to_one")
    o = o.sort_values("matchup_id", kind="stable").reset_index(drop=True)
    if (o.role.astype(str) == "test").any() or np.isin(o.tblock.astype(str), ["test", "test_b"]).any() \
            or np.intersect1d(o.matchup_id.to_numpy(np.int64), testl).size or not o.sensor.isin(LANDSAT).all():
        raise CopyError("a test-role, protected, Test-L or non-Landsat row reached the output")
    buf = io.BytesIO()
    o.to_parquet(buf, index=False)
    write_once(Path(out), buf.getvalue())
    log.update(output=str(out), output_sha256=D3.sha_file(out), n_rows_written=int(len(o)),
               columns_written=list(o.columns))
    write_once(Path(log_path), (json.dumps(log, indent=1, sort_keys=True, default=str) + "\n").encode())
    return log


def pin(registry_path=None) -> dict:
    """Registry pin row of the written copy (once, after --write and its review)."""
    from sentinel.core.registry import log_result, read_registry

    if not (OUT.is_file() and LOG.is_file()):
        raise CopyError("--pin needs the written copy and its log")
    prev = [r["id"] for r in read_registry(registry_path) if r.get("experiment") == PIN_EXPERIMENT]
    if prev:
        raise CopyError(f"a copy pin already exists: {prev}")
    rec = json.loads(LOG.read_text())
    if D3.sha_file(OUT) != rec["output_sha256"]:
        raise CopyError("the copy on disk is not the one its log names")
    extra = {"path": str(OUT), "sha256": D3.sha_file(OUT), "log": str(LOG), "log_sha256": D3.sha_file(LOG),
             "script_sha256": D3.sha_file(Path(__file__).resolve()), "ruling_row": "0967f109bff9",
             "label_values_read": False, "n_rows": rec["n_rows_written"]}
    r = log_result(workstream="M2-orbit", experiment=PIN_EXPERIMENT, model="aquacorr_landsat_nontest_means",
                   metric="copy_pinned", value=1.0, split="non-test Landsat (dev roles only)", n=rec["n_rows_written"],
                   notes="O43 item 3: the Test-free, test-role-free copy every D3 fit reads", extra=extra,
                   registry_path=registry_path)
    return {"pin_row": r["id"], **extra}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--write", action="store_true")
    g.add_argument("--pin", action="store_true")
    a = ap.parse_args(argv)
    if a.pin:
        print(json.dumps(pin(), indent=1))
        return 0
    print(json.dumps(build(write=a.write), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
