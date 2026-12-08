#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M5-F step C: French physico-chemistry through Hub'eau (protocol ``bioassess_f_protocol.md`` §2.1 items 3 and 5,
§2.3; lead rulings L1-L3; the lead's gate-G2 row ``d2a5980b16df``; round-3 lead rulings of 2026-12-07, M5 "NOW").

Step B (biology) is ``scripts/data/bioassess_f_pull.py``; that script is left unchanged because its sha256 is pinned
in registry row ``09ffb9f65ff0``.

* C1 ``station_pc`` once, by metropolitan department (station altitude and the fallback pairing of §3). Only the
  ``station_pc`` whitelist is requested, so ``durete`` is never requested or extracted.
* C2 ``analyse_pc`` by batch of <= 50 station codes x the 14 parameter codes of §6.3 x calendar year, from
  2006-01-01 to the download date of the biology pull (``naiades_f_pull_state.json``). Calendar years never span the
  2021-12-31 / 2022-01-01 boundary, so locked and unlocked dates are separate requests (§2.3 item 3).

Stations of C2: every station with at least one invertebrate (support 13) operation dated from 2007-01-01. This is a
superset of the "eligible" stations of §3, built from operation METADATA only: the station field of the lock-file
keys and the (station, date, support) columns of the unlocked biology. No taxon list, index value or locked-
operation input is read for it, because the eligibility rules (>= 3 harmonised taxa, ...) would need them.

Everything goes through ``ftrack.LockedFetcher``:
* the stamp guard (G0), and the lead's G2 row before every chemistry request;
* the disk floor and the 5 GB cap (G1);
* one request at a time, >= 0.5 s apart;
* every response gzip-compressed into the locked store, and every request in the manifest;
* a size check before every block.

Nothing is parsed except the ``count`` field of count responses, and the script prints counts only. A rerun resumes
from the manifest. Every chunk runs inside ``TrainingRun``. Registry rows (counts only) are written by this script
at the first chunk and at the end of each sub-step.

    python -I -B scripts/data/bioassess_f_pull_chem.py --max-minutes 100

Exit codes: 0 step C complete; 3 time limit reached (run again); 4 stopped by a gate or an HTTP error (report).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

from sentinel.core import paths
from sentinel.core.registry import file_sha256, log_result, read_registry
from sentinel.core.runlog import TrainingRun
from sentinel.models.bioassess import ftrack as F

WORKSTREAM = "bioassess"
EXPERIMENT = "bioassess_f/pull_chemistry"
OUT_DIR = paths.RUNS_ROOT / "bioassess" / "round3" / "chem_pull"
STATE_FILE = paths.MANIFESTS / "naiades_f_pull_state.json"
NOTE = ("M5-F step C (French physico-chemistry), protocol §2.1 items 3 and 5, under stamp row f87159c7dc1d and "
        "gate G2 row d2a5980b16df; round-3 lead rulings 2026-12-07 (M5 NOW). Counts only: no result value is parsed.")


class TimeUp(Exception):
    pass


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def invertebrate_stations() -> tuple[list[str], dict]:
    """Station codes with at least one support-13 operation dated >= 2007-01-01, metropolitan only (metadata only)."""
    lock = F.read_lock()                                   # {"fr:<station>:<date>:<support>": role}
    from_lock = {k.split(":")[1].strip() for k in lock if k.split(":")[3] == "13"}
    from_unlocked: set[str] = set()
    for f in sorted((F.unlocked_dir() / "taxons_unlocked").glob("*.parquet")):
        t = pd.read_parquet(f, columns=["code_station_hydrobio", "date_prelevement", "code_support"])
        t = t[t["code_support"].astype(str).str.strip() == "13"]
        d = pd.to_datetime(t["date_prelevement"].astype(str).str[:10], errors="coerce")   # calendar date only
        from_unlocked |= set(t.loc[d >= pd.Timestamp(F.BIO_FROM), "code_station_hydrobio"].astype(str).str.strip())
    st = pd.concat([pd.read_parquet(f, columns=["code_station_hydrobio", "code_departement", "code_commune"])
                    for f in sorted((F.unlocked_dir() / "stations_hydrobio").glob("*.parquet"))])
    st = st.drop_duplicates("code_station_hydrobio")
    metro = {str(s).strip() for s, d, c in st.itertuples(index=False) if F.fold_of(d, c) is not None}
    stations = sorted((from_lock | from_unlocked) & metro)
    counts = {"from_lock_keys": len(from_lock), "from_unlocked_biology": len(from_unlocked),
              "union": len(from_lock | from_unlocked), "metropolitan_requested": len(stations),
              "dropped_not_metropolitan_or_no_station_record": len((from_lock | from_unlocked) - metro)}
    return stations, counts


def registry_rows(metric: str) -> list[dict]:
    return [r for r in read_registry() if r.get("experiment") == EXPERIMENT and r.get("metric") == metric]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-minutes", type=float, default=100.0)
    ap.add_argument("--retries", type=int, default=4)
    args = ap.parse_args()

    row = F.assert_stamped()                                  # gate G0 (L1), before anything else
    g2 = F.assert_g2()                                        # gate G2 (L2): the lead's row, before any chemistry
    ok, free = F.disk_ok()
    log(f"stamp row {row.get('id')}; G2 row {g2.get('id')}; disk free {free:.1f} GB "
        f"(floor {F.DISK_FLOOR_GB:.0f} GB); ok={ok}")
    if not ok:
        return 4
    state = json.loads(STATE_FILE.read_text())
    today = dt.date.fromisoformat(state["download_date"])     # the biology pull's download date, reused
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    stations, st_counts = invertebrate_stations()
    st_text = "\n".join(stations)
    st_sha = hashlib.sha256(st_text.encode()).hexdigest()
    st_file = OUT_DIR / "station_list_c2.json"
    if not st_file.exists():
        st_file.write_text(json.dumps({"stations": stations, "sha256": st_sha, "counts": st_counts,
                                       "rule": "support-13 operations dated >= 2007-01-01, metropolitan; "
                                               "lock-file keys + unlocked biology metadata only"}, indent=1))
    elif json.loads(st_file.read_text())["sha256"] != st_sha:
        log("STOPPED: the station list differs from the one fixed at the first chunk")
        return 4
    log(f"stations for C2: {json.dumps(st_counts)}; list sha256 {st_sha[:16]}")

    deadline = time.monotonic() + 60.0 * args.max_minutes
    sent = {"n": 0}

    def transport(url, headers):
        if time.monotonic() > deadline:
            raise TimeUp
        sent["n"] += 1
        if sent["n"] % 200 == 0:
            log(f"requests sent in this chunk: {sent['n']}")
        return F._http_get(url, headers)

    script_sha = file_sha256(Path(__file__))
    cfg = {"download_date": today.isoformat(), "station_list_sha256": st_sha, "n_stations": len(stations),
           "max_minutes": args.max_minutes, "script_sha256": script_sha}
    with TrainingRun(WORKSTREAM, EXPERIMENT, config=cfg, data=["naiades_f"],
                     plan_ref="docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md (B, M5 NOW)",
                     artifacts_dir=str(OUT_DIR)) as run:
        fx = F.LockedFetcher(transport=transport, today=today, retries=args.retries)
        blocks = {"station_pc": [{"code_departement": d} for d in sorted(F.METROPOLITAN)],
                  "analyse_pc": F.chemistry_blocks(stations, today)}
        log(f"download date {today}; blocks: station_pc {len(blocks['station_pc'])}, analyse_pc "
            f"{len(blocks['analyse_pc'])}; M5-F data on disk {fx.used_gb():.3f} GB of {F.NEW_DATA_CAP_GB:.0f} GB")
        if not registry_rows("n_stations_requested"):
            log_result(workstream=WORKSTREAM, experiment=EXPERIMENT, model="none (data pull)",
                       metric="n_stations_requested", value=float(len(stations)), split="M5-F step C",
                       data_manifests=["naiades_f_fetch"], artifacts=[str(st_file)], notes=NOTE,
                       extra={**cfg, "station_counts": st_counts,
                              "n_blocks": {k: len(v) for k, v in blocks.items()}})
        steps = state.setdefault("steps_c", {})
        try:
            for ep in ("station_pc", "analyse_pc"):
                if steps.get(ep, {}).get("complete"):
                    log(f"{ep}: already complete")
                    continue
                unsplit: list = []
                res = fx.run_step(ep, blocks[ep], unsplit=unsplit)
                res["unsplit_blocks"] = [{"params": p, "records": n} for p, n in unsplit]
                res["complete"] = True
                steps[ep] = res
                STATE_FILE.write_text(json.dumps(state, indent=1))
                log("step done:", json.dumps(res, sort_keys=True))
                run.metric(f"records_{ep}", res["records"])
                log_result(workstream=WORKSTREAM, experiment=EXPERIMENT, model="none (data pull)",
                           metric=f"records_{ep}", value=float(res["records"]), split="M5-F step C",
                           data_manifests=["naiades_f_fetch"], notes=NOTE,
                           extra={**cfg, "blocks": res["blocks"], "gz_bytes_per_record": res["gz_bytes_per_record"],
                                  "used_gb": res["used_gb"], "peak_gb": res["peak_gb"],
                                  "n_unsplit_blocks": len(unsplit)})
        except TimeUp:
            log(f"time limit of {args.max_minutes:.0f} min reached after {sent['n']} requests; run again to resume")
            run.note(f"chunk ended at the time limit after {sent['n']} requests")
            return 3
        except (F.FetchRefused, RuntimeError) as e:
            log(f"STOPPED ({type(e).__name__}): {e}")
            run.note(f"stopped: {type(e).__name__}: {e}")
            return 4
        log(f"step C complete; requests in this chunk {sent['n']}; M5-F data on disk {fx.used_gb():.3f} GB; "
            f"peak {fx.peak_bytes / 1e9:.3f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
