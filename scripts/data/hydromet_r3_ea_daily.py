#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round 3: England daily QC for the train- and val-role stations only (counts only).

    python -B scripts/data/hydromet_r3_ea_daily.py

Authority: round-3 amendment (stamped, row ``db6424d853f4``) §2.2 order of work, after the lead's split-writer run
(``hydromet_ea_split.json``, row ``e6d936cfa916``) and M1's draw (``sonde_ea_split.json``, row ``83bf8f0e4466``;
empty list).

Why not ``scripts/data/sota_hydromet_ea_build.py daily``: that step QC-summarises **every** station's readings,
including the test-role groups that are reserved for all years since the split was frozen (allocation note, rule 2).
This script applies the same QC functions (``sentinel.hydromet_sota.ea``: ``parse_readings``, ``measure_var``,
``clean_measure``, ``daily_stats``; protocol v1.1 §2) but **drops every reading of a station that is not an eligible
M6 train- or val-role station (minus M1-test groups) immediately after parsing**, before any statistic. Test-role,
reserved, ineligible and M1-test stations are never QC-summarised, aggregated or written. Only counts are printed.

Writes ``processed/hydromet_r3_ea/``: ``daily_stats.parquet``, ``station_daily.parquet``, ``qc_measures.parquet``,
``CONTENT_PINS.json``, and the manifest ``hydromet_r3_ea``. Every path read passes ``r3.guards.assert_allowed_path``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
import time

import pandas as pd


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    from sentinel.core import paths
    from sentinel.core.manifest import write_manifest
    from sentinel.core.runlog import TrainingRun
    from sentinel.hydromet_sota import ea as EA
    from sentinel.hydromet_sota import ea_split as ES
    from sentinel.hydromet_sota.r3 import guards as G

    G.install_open_guard()
    raw = paths.RAW / "ea_hydrology" / "readings"
    src = paths.PROCESSED / "ea_wq_sonde"
    out = paths.PROCESSED / "hydromet_r3_ea"
    for p in (raw, src):
        G.assert_allowed_path(p)
    m6, m1_groups = ES.load_pair()                                  # both files verified; hard failure otherwise
    roles = m6["station_role"]
    sg = m6["station_group"]
    allowed = {s for s in ES.m6_stations(m6, ("train", "val")) if sg.get(s) not in set(m1_groups)}
    for s in allowed:                                               # status check against the frozen file itself
        if m6["stations"][s]["status"] not in ("train", "val"):
            raise SystemExit(f"{s}: status {m6['stations'][s]['status']} is not a training-grade role")
    meas = G.guarded_read_parquet(src / "measures.parquet").set_index("measure")
    keep_meas = set(meas.index[meas["station"].isin(allowed)])
    t0 = time.time()
    counts = {"allowed_stations": len(allowed), "m1_test_groups": len(m1_groups), "allowed_measures": len(keep_meas),
              "by_role_stations": pd.Series([roles[s] for s in allowed]).value_counts().to_dict(),
              "by_role_groups": {r: len({sg[s] for s in allowed if roles[s] == r}) for r in ("train", "val")}}
    with TrainingRun("M6-hydromet", "hydromet_round3/ea_daily_qc (train/val-role only)", config=counts,
                     data=["ea_hydrology readings 2012-01..2023-09", "hydromet_ea_split.json", "sonde_ea_split.json"],
                     plan_ref="hydromet_round3_amendment.md §2.2", iteration="round3", artifacts_dir=str(out)) as run:
        parts, qc, n_read, n_kept_rows = [], [], 0, 0
        for prop in EA.PROPS:
            frames = []
            for f in sorted((raw / prop).glob("*.csv.gz")):
                G.assert_allowed_path(f)
                df = EA.parse_readings(gzip.open(f).read())
                n_read += len(df)
                df = df[df["measure"].isin(keep_meas)]                  # drop other stations BEFORE any statistic
                n_kept_rows += len(df)
                frames.append(df)
            df = pd.concat(frames, ignore_index=True)
            df["var"] = df["measure"].map(EA.measure_var)
            df = df[df["var"].notna()]
            for (m, var), g in df.groupby(["measure", "var"], sort=False):
                if meas.reindex([m])["period_s"].iloc[0] == 86400:      # daily qualified series: separate (as v1.1)
                    continue
                kept, info = EA.clean_measure(g, var)
                dd = EA.daily_stats(kept, var)
                qc.append({"measure": m, "var": var, **info, "n_days": int(len(dd)),
                           "n_valid_days": int(dd["valid"].sum()) if len(dd) else 0})
                if len(dd):
                    dd.insert(0, "var", var)
                    dd.insert(0, "measure", m)
                    parts.append(dd)
            del df, frames
        daily = pd.concat(parts, ignore_index=True)
        daily["station"] = daily["measure"].map(meas["station"])
        if (daily["date"] >= EA.RESERVED_FROM).any():
            raise RuntimeError("reserved-period day in the daily table")
        if not set(daily["station"]).issubset(allowed):
            raise RuntimeError("a station outside the train/val-role set reached the daily table")
        v = daily[daily["valid"]]
        wide = []
        for var, cols in (("temp_c", {"mean": "temp_c_mean", "max": "temp_c_max", "min": "temp_c_min"}),
                          ("do_mgl", {"mean": "do_mgl_mean", "min": "do_mgl_min", "max": "do_mgl_max"}),
                          ("do_pct", {"mean": "do_pct_mean"})):
            wide.append(v[v["var"] == var].groupby(["station", "date"])[list(cols)].mean().rename(columns=cols))
        w = pd.concat(wide, axis=1).reset_index()
        out.mkdir(parents=True, exist_ok=True)
        files = {"daily_stats.parquet": daily, "station_daily.parquet": w, "qc_measures.parquet": pd.DataFrame(qc)}
        for name, frame in files.items():
            frame.to_parquet(out / name, index=False)
        pins = {name: _sha(out / name) for name in files}
        pins.update({"hydromet_ea_split.json": _sha(paths.REPO_ROOT / "docs/preregistration/hydromet_ea_split.json"),
                     "sonde_ea_split.json": _sha(paths.REPO_ROOT / "docs/preregistration/sonde_ea_split.json")})
        (out / "CONTENT_PINS.json").write_text(json.dumps(pins, indent=1))
        counts.update({"readings_parsed": int(n_read), "readings_of_allowed_stations": int(n_kept_rows),
                       "measures_qc": len(qc), "measure_days": int(len(daily)), "valid_measure_days": int(v.shape[0]),
                       "station_day_rows": int(len(w)), "stations_with_valid_days": int(w["station"].nunique()),
                       "station_days_by_role": {r: int(w["station"].map(roles).eq(r).sum()) for r in ("train", "val")},
                       "minutes": round((time.time() - t0) / 60, 2)})
        write_manifest("hydromet_r3_ea", files=[out / n for n in files] + [out / "CONTENT_PINS.json"],
                       sources=["EA Hydrology API water-quality readings 2012-01..2023-09 (raw/ea_hydrology/readings)"],
                       description="Round-3 M6 England daily statistics, eligible train- and val-role stations only "
                                   "(test-role, reserved, ineligible and M1-test stations never processed).",
                       license="Open Government Licence v3.0 (Environment Agency)", synthetic=False, stats=counts)
        for k in ("measure_days", "valid_measure_days", "station_day_rows", "stations_with_valid_days"):
            run.metric(k, counts[k])
        print(json.dumps(counts, indent=1, default=str))
        print(json.dumps(pins, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
