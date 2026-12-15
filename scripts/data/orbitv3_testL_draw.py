#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The Test-L §6.4 unit-balanced draw (orbit_round3_amendment.md §6.4; lead ruling O39, row 19aff17c5c11).

**Keys only.** Reads the stamped Test-L id list and, from the AquaCorr table, only the lock script's key columns
(``orbitv3_testL_lock.KEY_COLS``: ids, site, coordinates, date, sensor, QC, region, source and the per-target same-day
COUNT columns). No label value column is loaded. Frozen split-v3 roles and role blocks are assigned in memory with the
lock script's own read-only lake lookup (imported, not copied); the shared lake cache is never written.

**Procedure (O39 item 3, fixed before execution).**
- Per claim target ``chla`` and ``secchi`` separately.
- Eligible rows for a target = the locked ids whose key-level presence flag for the target is set, the flag the lock's
  per-target counts use (``chla_n_same_day > 0``; ``sdd_n_same_day > 0`` for Secchi). Their counts (rows, water
  bodies, role blocks) must equal the lock record's, or the script refuses.
- Role block = the split-v3 role-block id (the lock's ``block``).
- Within each role block, eligible rows are ranked by ascending ``sha256(f"{matchup_id}|{target}|20261207")`` (the
  lock-family convention ``a|b|seed``) and the first min(10, n) are taken. The result does not depend on read order.

**Outputs** (written once with O_EXCL, mode 0444; only with ``--write``):
- ``docs/preregistration/orbit_testL_draw_20261214.csv``: ``target,role_block,matchup_id``, sorted by target, block,
  rank (keys only);
- ``docs/preregistration/orbit_testL_draw_20261214.json``: the record: procedure, inputs and their sha256, the
  per-target per-block distribution of eligible and drawn rows, totals, ``label_values_read: false``, the csv sha256.
The pin row (``--pin``, only after the outputs exist) registers both sha256 under ``orbit_round3/testL_draw_pin``.

    python -B scripts/data/orbitv3_testL_draw.py                 # dry run: prints the record, writes nothing
    python -B scripts/data/orbitv3_testL_draw.py --write         # once, after the independent review
    python -B scripts/data/orbitv3_testL_draw.py --pin           # once, after --write, before any D3 fit
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sentinel.core import paths  # noqa: E402

TAG = "20261207"                       # the draw seed of §6.4
DATE = "20261214"                      # the execution date (O39)
K = 10
TARGETS = {"chla": "chla_n_same_day", "secchi": "sdd_n_same_day"}
PRE = REPO / "docs" / "preregistration"
IDS = PRE / f"orbit_testL_ids_{TAG}.txt"
IDS_SHA = "d0d6713cf8b9e9c0f3b0a5746e1166a732b0d1efde97158ad0cda39dbdc6409f"
LOCK = PRE / f"orbit_testL_lock_{TAG}.json"
LOCK_SHA = "3942896056a86069c60071b2820fc367d228061f617c34d581e859d7c0e77487"
LOCK_SCRIPT = REPO / "scripts" / "data" / "orbitv3_testL_lock.py"
OUT_CSV = PRE / f"orbit_testL_draw_{DATE}.csv"
OUT_JSON = PRE / f"orbit_testL_draw_{DATE}.json"
PIN_EXPERIMENT = "orbit_round3/testL_draw_pin"
RULING = "docs/preregistration/orbit_round3_lead_ruling_o39_testL_draw_20261214.md"


class DrawError(RuntimeError):
    pass


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_lock_module():
    spec = importlib.util.spec_from_file_location("orbitv3_testL_lock_ro", LOCK_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rank_key(matchup_id, target: str) -> str:
    return hashlib.sha256(f"{matchup_id}|{target}|{TAG}".encode()).hexdigest()


def draw(keys: pd.DataFrame, k: int = K) -> pd.DataFrame:
    """``keys``: one row per locked id with ``matchup_id``, ``block`` and the presence columns of :data:`TARGETS`.
    Returns the drawn rows (target, role_block, matchup_id, rank), sorted by target, block, rank."""
    out = []
    for t, col in TARGETS.items():
        e = keys.loc[keys[col].to_numpy() > 0, ["matchup_id", "block"]].copy()
        e["h"] = [rank_key(m, t) for m in e["matchup_id"]]
        e = e.sort_values(["block", "h"], kind="mergesort")
        e["rank"] = e.groupby("block").cumcount()
        d = e[e["rank"] < k]
        out.append(pd.DataFrame({"target": t, "role_block": d["block"].astype(str).to_numpy(),
                                 "matchup_id": d["matchup_id"].astype("int64").to_numpy(),
                                 "rank": d["rank"].to_numpy(int)}))
    res = pd.concat(out, ignore_index=True)
    return res.sort_values(["target", "role_block", "rank"], kind="mergesort").reset_index(drop=True)


def distribution(keys: pd.DataFrame, drawn: pd.DataFrame) -> dict:
    rec = {}
    for t, col in TARGETS.items():
        e = keys[keys[col].to_numpy() > 0]
        n_el = e.groupby("block").size()
        n_dr = drawn[drawn.target == t].groupby("role_block").size()
        rec[t] = {"n_blocks": int(len(n_el)), "n_eligible_rows": int(n_el.sum()), "n_drawn_rows": int(n_dr.sum()),
                  "n_blocks_with_fewer_than_k": int((n_el < K).sum()),
                  "eligible_rows_per_block": {"min": int(n_el.min()), "median": float(n_el.median()),
                                              "p90": float(n_el.quantile(0.9)), "max": int(n_el.max())},
                  "per_block": {str(b): {"eligible": int(n_el[b]), "drawn": int(n_dr.get(str(b), 0))}
                                for b in sorted(n_el.index.astype(str))}}
    return rec


def csv_text(drawn: pd.DataFrame) -> str:
    buf = io.StringIO()
    drawn[["target", "role_block", "matchup_id"]].to_csv(buf, index=False, lineterminator="\n")
    return buf.getvalue()


def locked_keys(LS) -> tuple[pd.DataFrame, dict]:
    """The locked rows with their split-v3 role block and the presence columns, keys only."""
    if sha_file(IDS) != IDS_SHA or sha_file(LOCK) != LOCK_SHA:
        raise DrawError("the Test-L id list or lock record is not the stamped one")
    lock = json.loads(LOCK.read_text())
    if sha_file(LS.AQUACORR) != lock["inputs_sha256"]["aquacorr_matchups"]:
        raise DrawError("aquacorr_matchups.parquet is not the table the lock was built from")
    from sentinel.models.orbit import split as SP
    if SP.split_sha256() != lock["inputs_sha256"]["orbit_split_v3"]:
        raise DrawError("the split file is not the one the lock was built with")
    ids = np.array([int(x) for x in IDS.read_text().split()], dtype="int64")
    cols = list(LS.KEY_COLS)
    bad = [c for c in cols if c not in ("matchup_id", "site_id", "lat", "lon", "date_insitu", "sensor", "passed_qc",
                                        "region", "source") and not c.endswith("_n_same_day")]
    if bad:
        raise DrawError(f"non-key columns requested: {bad}")
    x = pd.read_parquet(LS.AQUACORR, columns=cols)
    x = x[x["matchup_id"].isin(ids)].reset_index(drop=True)
    if len(x) != len(ids) or x["matchup_id"].duplicated().any():
        raise DrawError(f"{len(x)} AquaCorr rows for {len(ids)} locked ids")
    sites = x.drop_duplicates("site_id")[["site_id", "lat", "lon"]].reset_index(drop=True)
    lon, lat = sites.lon.to_numpy(float), sites.lat.to_numpy(float)
    sp = SP.assign(lon, lat, np.full(len(sites), np.datetime64("2020-01-01")), lakes=LS.lakes_readonly(lon, lat),
                   log=lambda *a: None)
    sites = pd.concat([sites[["site_id"]], sp[["waterbody", "in_lake", "block", "role", "buffer_excluded"]]], axis=1)
    k = x.merge(sites, on="site_id", how="left")
    if k["block"].isna().any() or not (k["role"] == "test").all():
        raise DrawError("a locked row has no role block, or is not test-role")
    got = LS.counts(k)
    for t in ("any", *TARGETS):
        if got[t] != lock["counts"][t]:
            raise DrawError(f"{t}: rebuilt counts {got[t]} differ from the lock's {lock['counts'][t]}")
    k["block"] = k["block"].astype(str)
    return k, {"ids_sha256": IDS_SHA, "lock_sha256": LOCK_SHA, "lock_script_sha256": sha_file(LOCK_SCRIPT),
               "aquacorr_matchups": lock["inputs_sha256"]["aquacorr_matchups"],
               "orbit_split_v3": lock["inputs_sha256"]["orbit_split_v3"], "columns_read": cols,
               "counts_equal_lock": {t: got[t] for t in ("any", *TARGETS)}}


def record(keys, drawn, inputs) -> dict:
    return {"name": "Test-L §6.4 unit-balanced draw", "ruling": RULING, "ruling_row": "19aff17c5c11",
            "procedure": {"targets": TARGETS, "k_per_role_block": K, "seed": TAG,
                          "rank": "ascending sha256(f'{matchup_id}|{target}|20261207')",
                          "role_block": "split-v3 role-block id (the lock's block)",
                          "eligibility": "key-level presence flag (same-day count > 0), as the lock's counts"},
            "keys_only": True, "label_values_read": False, "inputs": inputs,
            "totals": {t: int((drawn.target == t).sum()) for t in TARGETS},
            "distribution": distribution(keys, drawn), "csv": str(OUT_CSV.relative_to(REPO)),
            "csv_sha256": hashlib.sha256(csv_text(drawn).encode()).hexdigest(),
            "script_sha256": sha_file(Path(__file__).resolve()),
            "disclosure": "the §6.4 draw was executed on 2026-12-14, after the Atlas and comparator fits and before "
                          "any Test-L number, keys only, by the procedure fixed in O39."}


def write_once(p: Path, text: str) -> None:
    fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    with os.fdopen(fd, "w") as fh:
        fh.write(text)


def pin() -> dict:
    from sentinel.core.registry import log_result, read_registry
    if not (OUT_CSV.is_file() and OUT_JSON.is_file()):
        raise DrawError("--pin needs the written draw files")
    prev = [r["id"] for r in read_registry() if r.get("experiment") == PIN_EXPERIMENT]
    if prev:
        raise DrawError(f"a draw pin already exists: {prev}")
    rec = json.loads(OUT_JSON.read_text())
    if sha_file(OUT_CSV) != rec["csv_sha256"]:
        raise DrawError("the csv on disk is not the one the record names")
    extra = {"csv": str(OUT_CSV.relative_to(REPO)), "csv_sha256": sha_file(OUT_CSV),
             "record": str(OUT_JSON.relative_to(REPO)), "record_sha256": sha_file(OUT_JSON),
             "script_sha256": sha_file(Path(__file__).resolve()), "ruling_row": "19aff17c5c11",
             "label_values_read": False, "totals": rec["totals"]}
    r = log_result(workstream="M2-orbit", experiment=PIN_EXPERIMENT, model="testL_draw", metric="draw_pinned",
                   value=1.0, split="Test-L §6.4 draw (keys only)", n=int(sum(rec["totals"].values())),
                   notes="O39: keys-only unit-balanced draw; registered before any D3 fit", extra=extra)
    return {"pin_row": r["id"], **extra}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--pin", action="store_true")
    a = ap.parse_args(argv)
    if a.pin:
        print(json.dumps(pin(), indent=1))
        return 0
    if a.write and (OUT_CSV.exists() or OUT_JSON.exists()):
        raise DrawError("the draw files exist: the draw is executed once")
    keys, inputs = locked_keys(load_lock_module())
    drawn = draw(keys)
    rec = record(keys, drawn, inputs)
    summary = {k: rec[k] for k in ("totals", "csv_sha256", "inputs")}
    summary["blocks"] = {t: {k: v for k, v in d.items() if k != "per_block"} for t, d in rec["distribution"].items()}
    print(json.dumps(summary, indent=1))
    if a.write:
        write_once(OUT_CSV, csv_text(drawn))
        if sha_file(OUT_CSV) != rec["csv_sha256"]:
            raise DrawError("written csv sha differs from the record")
        write_once(OUT_JSON, json.dumps(rec, indent=1, sort_keys=True) + "\n")
        print(json.dumps({"csv": str(OUT_CSV), "csv_sha256": sha_file(OUT_CSV), "record": str(OUT_JSON),
                          "record_sha256": sha_file(OUT_JSON)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
