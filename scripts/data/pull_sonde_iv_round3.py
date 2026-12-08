#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Round-3 hourly-tier expansion for SENTINEL-Sonde (M1).

Authority: ``docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md`` §B "M1 SENTINEL-Sonde", NOW item 1: hourly IV pull
approved for train- and val-role split sites, up to 3 GB kept within M1's 10 GB cap; reserved new-site data locked on
download under the existing rule (here: never requested at all); legacy IV service shuts down 2027-02-22.
Plan: ``docs/plans/round3/M1_round3_plan.md`` §6 P1 ("Data, within the disk cap") and §3 D-1 / D-10.

Phases
------
``sites``    Build the frozen site list: train/val-role sites of the FINAL split (``sonde_split.json``, sha-pinned)
             that have a water-quality DV series (>= 365 values) overlapping 2007-10-01..2023-09-30, are surface-water
             types, are NOT in the current hourly tier, and are NOT reserved (``sentinel.data.reserved``). Writes
             ``site_list.json`` + its sha256 under the output tier. Counts only; no value is read.
``pull``     Resumable, chunked (each process stops starting new sites after ``--max-minutes`` and exits 75, so a
             wrapper re-launches it; every process stays under 2 h). Per site: the SAME legacy-IV quarterly windows
             and fetch code as ``scripts/data/download_usgs_iv.py`` (loaded from that file, not copied), window
             2007-10-01..2023-09-30 only; then the SAME QC and hourly aggregation as the current tier
             (``sonde_hourly.clean_iv`` / ``hourly_site``) plus a ``<var>_ts`` provenance column (which USGS time
             series supplied each hour; review W6 / plan D-1). The provenance is checked to cover exactly the hours
             that carry a value. Then a ledger line (raw-file sha256s and row counts) and the raw files are deleted.
``finalize`` Splice log + content-hashed manifest (plan D-10) + summary counts.

Guards: split sha pinned; reserved list via ``reserved.assert_no_reserved``; test-role sites refused; end date
<= 2023-09-30 (no WY2024-25 at any role); disk floor 60 GB (+5 GB margin) checked before every site; kept tier
<= 2.9 GB; failure rate > 5 % of attempted site-years (after >= 200) stops the run (plan kill K-D). No value is
printed or summarised: logs carry counts, sizes and hashes only.

    python -B scripts/data/pull_sonde_iv_round3.py --phase sites
    python -B scripts/data/pull_sonde_iv_round3.py --phase pull --workers 2 --max-minutes 105
    python -B scripts/data/pull_sonde_iv_round3.py --phase finalize
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import shutil
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sentinel.core import paths  # noqa: E402
from sentinel.core.manifest import write_manifest  # noqa: E402
from sentinel.data import reserved  # noqa: E402
from sentinel.data.sonde_daily import _tolerance  # noqa: E402
from sentinel.data.sonde_hourly import clean_iv, hourly_site  # noqa: E402
from sentinel.data.sources import usgs_legacy as U  # noqa: E402

SPLIT = REPO / "docs" / "preregistration" / "sonde_split.json"
SPLIT_SHA256 = "fd4bb14fe7304d05310e286e9aced22675fd6d07aa4dcac6415ed039a1e06a80"
START, END = pd.Timestamp("2007-10-01"), pd.Timestamp("2023-09-30")
ROLES = ("train", "val")
OUT_NAME = "sonde_hourly_round3"
RAW_NAME = "usgs_iv_round3"
KEPT_CAP_BYTES = int(2.9e9)
DISK_FLOOR_BYTES = int(65e9)          # 60 GB floor + 5 GB margin
FAIL_RATE_STOP, FAIL_MIN_ATTEMPTS = 0.05, 200

log = logging.getLogger("iv_round3")
_lock = threading.Lock()


def _load_downloader():
    """The frozen-logic downloader, loaded from its file so the windows and fetch code are identical."""
    spec = importlib.util.spec_from_file_location("download_usgs_iv", REPO / "scripts" / "data" / "download_usgs_iv.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def _out() -> Path:
    return paths.processed(OUT_NAME)


def _runs() -> Path:
    p = paths.RUNS_ROOT / "sonde" / "round3" / "iv_pull"
    p.mkdir(parents=True, exist_ok=True)
    return p


# ----------------------------------------------------------------------------------------------- phase: sites
def phase_sites() -> int:
    raw = SPLIT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SPLIT_SHA256:
        raise SystemExit("sonde_split.json differs from its pinned sha256")
    role = json.loads(raw)["site_role"]
    dl = _load_downloader()
    cat = pd.read_parquet(paths.RAW / "usgs_dv" / "dv_series_catalog.parquet")
    cat = cat[(cat["data_type_cd"] == "dv") & cat["parm_cd"].isin(U.WQ_PARAMS)].copy()
    cat["begin_date"] = pd.to_datetime(cat["begin_date"], errors="coerce")
    cat["end_date"] = pd.to_datetime(cat["end_date"], errors="coerce")
    cat["count_nu"] = pd.to_numeric(cat["count_nu"], errors="coerce")
    cat = cat[(cat["count_nu"] >= 365) & (cat["begin_date"] <= END) & (cat["end_date"] >= START)]
    cat = cat[cat["site_tp_cd"].isin(dl.SURFACE_TYPES)]
    have = {f.stem for f in (paths.processed("sonde_hourly") / "sites").glob("*.parquet")}
    span = cat.groupby("site_no").agg(b=("begin_date", "min"), e=("end_date", "max"),
                                      site_tp_cd=("site_tp_cd", "first"), huc_cd=("huc_cd", "first"))
    span["role"] = span.index.map(role.get)
    n_all = len(span)
    span = span[span["role"].isin(ROLES)]
    n_role = len(span)
    span = span[~span.index.isin(have)]
    n_new = len(span)
    keep = reserved.exclude_reserved(list(span.index))
    n_res = n_new - len(keep)
    span = span.loc[keep]
    reserved.assert_no_reserved(list(span.index), where="round-3 IV pull site list")
    if (span["role"] == "test").any():
        raise SystemExit("test-role site in the list")
    rows = []
    for site, r in span.sort_index().iterrows():
        b, e = max(r["b"], START), min(r["e"], END)
        years = [y for y, _ in dl.site_windows(b, e)]
        rows.append({"site_no": site, "role": r["role"], "site_tp_cd": r["site_tp_cd"], "huc4": str(r["huc_cd"])[:4],
                     "begin": b.strftime("%Y-%m-%d"), "end": e.strftime("%Y-%m-%d"), "n_years": len(years)})
    out = _out()
    out.mkdir(parents=True, exist_ok=True)
    rec = {"created_utc": pd.Timestamp.now(tz="UTC").isoformat(), "rule": __doc__.split("Phases")[0].strip()[:400],
           "split_sha256": SPLIT_SHA256, "reserved_list_sha256": reserved.NEWSITE_LIST_SHA256,
           "window": [START.strftime("%Y-%m-%d"), END.strftime("%Y-%m-%d")], "roles": list(ROLES),
           "counts": {"wq_dv_sites_overlapping_window": int(n_all), "train_or_val_role": int(n_role),
                      "not_in_current_hourly_tier": int(n_new), "reserved_removed": int(n_res),
                      "final_sites": len(rows), "site_years": int(sum(r["n_years"] for r in rows)),
                      "by_role": pd.Series([r["role"] for r in rows]).value_counts().to_dict()},
           "sites": rows}
    p = out / "site_list.json"
    if p.exists():
        raise SystemExit(f"{p} exists; the list is frozen once written")
    p.write_text(json.dumps(rec, indent=1))
    p.chmod(0o444)
    (out / "site_list.sha256").write_text(_sha(p) + "\n")
    print(json.dumps(rec["counts"], indent=1))
    print("site_list sha256", _sha(p))
    return 0


# ----------------------------------------------------------------------------------------------- provenance
def ts_provenance(cl: pd.DataFrame) -> dict[str, pd.Series]:
    """Which USGS time series (ts_id) supplied each hour, per variable, by the SAME splice rule as
    ``sonde_hourly.hourly_site`` (primary = most hours; a secondary fills gaps only if consistent on >= 72
    overlapping hours, or unconditionally when overlap < 72)."""
    df = cl.copy()
    df["hour"] = df["time_utc"].dt.floor("h")
    out = {}
    for parm, g in df.groupby("parm_cd"):
        name = U.ALL_PARAMS[parm]
        per_ts = {ts: s.groupby("hour")["value"].mean() for ts, s in g.groupby("ts_id")}
        order = sorted(per_ts, key=lambda t: -len(per_ts[t]))
        prim = per_ts[order[0]]
        src = pd.Series(str(order[0]), index=prim.index)
        for ts in order[1:]:
            sec = per_ts[ts]
            ov = prim.index.intersection(sec.index)
            ok = True
            if len(ov) >= 72:
                mad = float(np.median(np.abs(prim.loc[ov] - sec.loc[ov])))
                ok = mad <= _tolerance(parm, prim)
            if ok:
                add = sec.index.difference(prim.index)
                prim = pd.concat([prim, sec.loc[add]])
                src = pd.concat([src, pd.Series(str(ts), index=add)])
        out[name] = src.sort_index()
    return out


# ----------------------------------------------------------------------------------------------- phase: pull
def _load_list() -> dict:
    out = _out()
    p = out / "site_list.json"
    want = (out / "site_list.sha256").read_text().strip()
    if _sha(p) != want:
        raise SystemExit("site_list.json differs from its recorded sha256")
    rec = json.loads(p.read_text())
    reserved.assert_no_reserved([r["site_no"] for r in rec["sites"]], where="round-3 IV pull (pull phase)")
    return rec


def _guards(out: Path) -> str | None:
    free = shutil.disk_usage("/").free
    if free < DISK_FLOOR_BYTES:
        return f"disk free {free / 1e9:.1f} GB < floor+margin {DISK_FLOOR_BYTES / 1e9:.0f} GB"
    kept = _dir_bytes(out / "sites") if (out / "sites").exists() else 0
    if kept > KEPT_CAP_BYTES:
        return f"kept tier {kept / 1e9:.2f} GB > cap {KEPT_CAP_BYTES / 1e9:.1f} GB"
    return None


def do_site(dl, row: dict, raw_root: Path, sites_dir: Path, stats: dict) -> dict:
    site = row["site_no"]
    dest = sites_dir / f"{site}.parquet"
    if dest.exists():
        return {"site_no": site, "status": "already_built"}
    b, e = pd.Timestamp(row["begin"]), pd.Timestamp(row["end"])
    params = list(U.ALL_PARAMS)
    n_fail = 0
    for year, wins in dl.site_windows(b, e):
        try:
            dl.fetch_site_year(site, year, wins, params, raw_root)
            with _lock:
                stats["attempted"] += 1
        except Exception as exc:  # noqa: BLE001 — counted; the rerun resumes at this site-year
            n_fail += 1
            with _lock:
                stats["attempted"] += 1
                stats["failed"] += 1
            log.error("%s %d failed: %s", site, year, str(exc)[:200])
    if n_fail:
        return {"site_no": site, "status": "incomplete", "failed_years": n_fail}
    sdir = raw_root / site
    files = sorted(sdir.glob("*.parquet"))
    raw_info = [{"file": f.name, "sha256": _sha(f), "bytes": f.stat().st_size} for f in files]
    n_empty = len(list(sdir.glob("*.empty")))
    if files:
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        cl = clean_iv(df)
        wide, splice = hourly_site(cl)
        n_raw = int(len(df))
    else:
        wide, splice, n_raw, cl = pd.DataFrame(), [], 0, None
    n_hours = 0
    if not wide.empty:
        prov = ts_provenance(cl)
        for name, src in prov.items():
            col = f"{name}_mean"
            if col not in wide:
                continue
            ts_col = src.reindex(wide.index)
            has_val = wide[col].notna().to_numpy()
            has_ts = ts_col.notna().to_numpy()
            if not np.array_equal(has_val, has_ts):
                raise RuntimeError(f"{site} {name}: provenance does not cover exactly the hours with a value")
            wide[f"{name}_ts"] = ts_col.astype("string")
        n_hours = int(len(wide))
        tmp = dest.with_suffix(".tmp")
        wide.to_parquet(tmp, compression="zstd")
        tmp.rename(dest)
    rec = {"site_no": site, "role": row["role"], "status": "built" if n_hours else "no_data",
           "n_raw_files": len(files), "n_empty_years": n_empty, "raw_rows": n_raw, "raw_files": raw_info,
           "n_hours": n_hours, "kept_bytes": dest.stat().st_size if dest.exists() else 0,
           "columns": [c for c in wide.columns] if n_hours else [], "splice": splice,
           "utc": pd.Timestamp.now(tz="UTC").isoformat()}
    with _lock:
        with open(_out() / "ledger.jsonl", "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
    shutil.rmtree(sdir, ignore_errors=True)   # raw is transient: deleted once its hourly table and ledger line exist
    return rec


def phase_pull(workers: int, max_minutes: float) -> int:
    t0 = time.time()
    out = _out()
    sites_dir = out / "sites"
    sites_dir.mkdir(parents=True, exist_ok=True)
    raw_root = paths.raw(RAW_NAME)
    dl = _load_downloader()
    rec = _load_list()
    todo = [r for r in rec["sites"] if not (sites_dir / f"{r['site_no']}.parquet").exists()]
    done_ledger = set()
    if (out / "ledger.jsonl").exists():
        for line in open(out / "ledger.jsonl"):
            try:
                done_ledger.add(json.loads(line)["site_no"])
            except Exception:  # noqa: BLE001
                pass
    todo = [r for r in todo if r["site_no"] not in done_ledger]
    # Processing ORDER only (the frozen list is unchanged): sites with DO, then SC, then turbidity DV series first,
    # so that the scarcest training variables are in the tier if a guard (kept cap, disk) stops the pull early.
    cat = pd.read_parquet(paths.RAW / "usgs_dv" / "dv_series_catalog.parquet", columns=["site_no", "parm_cd"])
    has = cat.groupby("site_no")["parm_cd"].agg(set)
    def prio(r):
        s = has.get(r["site_no"], set())
        return (0 if "00300" in s else 1, 0 if "00095" in s else 1, 0 if "63680" in s else 1, r["site_no"])
    todo = sorted(todo, key=prio)
    log.info("pull start: %d of %d sites to do (workers %d, max %.0f min)", len(todo), len(rec["sites"]), workers,
             max_minutes)
    stats = {"attempted": 0, "failed": 0}
    stop_reason = None
    built = incomplete = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        it = iter(todo)
        running = set()

        def submit_next() -> bool:
            nonlocal stop_reason
            if stop_reason is not None:
                return False
            if (time.time() - t0) / 60 > max_minutes:
                stop_reason = "chunk_time"
                return False
            g = _guards(out)
            if g:
                stop_reason = "guard: " + g
                return False
            r = next(it, None)
            if r is None:
                return False
            running.add(ex.submit(do_site, dl, r, raw_root, sites_dir, stats))
            return True

        for _ in range(workers):
            submit_next()
        while running:
            fin, _ = wait(running, return_when=FIRST_COMPLETED)
            for f in fin:
                running.discard(f)
                try:
                    r = f.result()
                    if r.get("status") in ("built", "no_data"):
                        built += 1
                    elif r.get("status") == "incomplete":
                        incomplete += 1
                except Exception as exc:  # noqa: BLE001
                    incomplete += 1
                    log.error("site task error: %s", str(exc)[:300])
            with _lock:
                att, fl = stats["attempted"], stats["failed"]
            if att >= FAIL_MIN_ATTEMPTS and fl / max(att, 1) > FAIL_RATE_STOP and stop_reason is None:
                stop_reason = f"failure rate {fl}/{att} > {FAIL_RATE_STOP:.0%}"
            while len(running) < workers and submit_next():
                pass
            if (built + incomplete) % 10 == 0:
                _status(out, rec, stats, built, incomplete, stop_reason)
    _status(out, rec, stats, built, incomplete, stop_reason)
    remaining = [r for r in rec["sites"] if not (out / "sites" / f"{r['site_no']}.parquet").exists()]
    remaining = [r for r in remaining if r["site_no"] not in _ledger_sites(out)]
    log.info("pull chunk end: built %d, incomplete %d, attempted site-years %d, failed %d, remaining sites %d, "
             "stop: %s", built, incomplete, stats["attempted"], stats["failed"], len(remaining), stop_reason)
    if stop_reason and stop_reason.startswith(("guard", "failure")):
        return 3
    if remaining and built == 0 and incomplete > 0:
        log.error("no progress in this chunk (0 sites built, %d incomplete): stopping; report to the lead", incomplete)
        return 4
    return 75 if remaining else 0


def _ledger_sites(out: Path) -> set:
    s = set()
    p = out / "ledger.jsonl"
    if p.exists():
        for line in open(p):
            try:
                s.add(json.loads(line)["site_no"])
            except Exception:  # noqa: BLE001
                pass
    return s


def _status(out: Path, rec: dict, stats: dict, built: int, incomplete: int, stop: str | None) -> None:
    kept = _dir_bytes(out / "sites") if (out / "sites").exists() else 0
    st = {"utc": pd.Timestamp.now(tz="UTC").isoformat(), "sites_total": len(rec["sites"]),
          "sites_in_ledger": len(_ledger_sites(out)), "this_chunk_built": built,
          "this_chunk_incomplete": incomplete, "site_years_attempted_this_chunk": stats["attempted"],
          "site_years_failed_this_chunk": stats["failed"], "kept_gb": round(kept / 1e9, 3),
          "disk_free_gb": round(shutil.disk_usage("/").free / 1e9, 1), "stop": stop}
    (_runs() / "status.json").write_text(json.dumps(st, indent=1))


# ----------------------------------------------------------------------------------------------- phase: finalize
def phase_finalize() -> int:
    out = _out()
    rec = _load_list()
    led = {}
    for line in open(out / "ledger.jsonl"):
        r = json.loads(line)
        led[r["site_no"]] = r
    missing = [r["site_no"] for r in rec["sites"] if r["site_no"] not in led]
    if missing:
        raise SystemExit(f"{len(missing)} sites not in the ledger yet; finalize refused")
    splice = [{"site_no": s, **x} for s, r in led.items() for x in (r.get("splice") or [])]
    p = out / "splice_log.parquet"
    if splice:
        pd.DataFrame(splice).to_parquet(p, index=False)
    files = sorted((out / "sites").glob("*.parquet"))
    stats = {"n_sites_listed": len(rec["sites"]), "n_sites_built": len(files),
             "n_sites_no_data": sum(1 for r in led.values() if r["status"] == "no_data"),
             "raw_rows": int(sum(r["raw_rows"] for r in led.values())),
             "kept_bytes": int(sum(f.stat().st_size for f in files)),
             "site_list_sha256": (out / "site_list.sha256").read_text().strip()}
    write_manifest(OUT_NAME, files=files + [out / "site_list.json"] + ([p] if p.exists() else []),
                   sources=[U.IV_URL, "manifest:sonde_split fd4bb14f"], license="US public domain", hash_files=True,
                   description="SENTINEL-Sonde round-3 hourly-tier expansion: train/val-role FINAL-split sites not in "
                               "the current hourly tier, USGS legacy IV 2007-10-01..2023-09-30, same QC and splice "
                               "rule as sonde_hourly plus per-variable ts provenance; raw deleted per site after build.",
                   stats=stats)
    print(json.dumps(stats, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("sites", "pull", "finalize"), required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-minutes", type=float, default=105.0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(_runs() / "pull.log"), logging.StreamHandler()])
    if a.phase == "sites":
        return phase_sites()
    if a.phase == "pull":
        return phase_pull(max(1, min(a.workers, 3)), a.max_minutes)
    return phase_finalize()


if __name__ == "__main__":
    raise SystemExit(main())
