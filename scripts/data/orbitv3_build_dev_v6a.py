#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""dev_v6a builder (orbit_round3_amendment.md §4; lead rulings O3, O9). The build-gate pattern applies (L-01 / G-07).

``--mode keys`` reads keys only: ids, coordinates, dates, sensor, QC flag, region, source, tile, same-day counts, WQP
station / date keys and chip-index keys. It writes one registry row, ``orbit_round3/dev_v6a_keys``, which holds
every count of §4 and the sha256 map :func:`pinned_sha` of the builder and the frozen code it imports. No label and
no spectrum is read, and nothing else is written.

``--mode build`` is the one value-reading build. It runs only when all of these hold:
- a lead row ``orbit_round3/dev_v6a_build_gate`` exists, with ``extra.written_by == "lead"``,
  ``extra.builder_sha256`` equal to :func:`pinned_sha` now, and ``extra.wqp_v2_review`` either ``"PASS"`` (O9) or
  ``"PRE_REVIEW"``. The second is an at-risk build under P3-1 (lead message 2026-12-08): if wqp_v2 fails its focused
  review, dev_v6a and every Atlas row built on it are superseded. The status is recorded in the build row, the K4
  row and ``info.json``;
- no ``orbit_round3/dev_v6a_build`` row exists (one build);
- ``df`` leaves ≥ 60 GB free after the 5 GB cap.

The build row is registered BEFORE the first value is read. The K4 audit (O11; counts only) is registered as its
own row (``orbit_round3/dev_v6a_k4``) before anything is written, so before any Atlas fit.

The keys mode also records the O10 counts (lead rulings 02): same-date sample pairs within 100 m at the stations
dev_v6a reads, identical (merged) or differing (kept), and differing pairs straddling two role blocks. For these counts
it compares values for equality only, on non-test-role stations dated ≤ 2023; only counts leave. Values are read for eligible ids only: AquaCorr labels
and spectra by matchup id, and WQP results by non-test-role station and date ≤ 2023 at read time. The audit of
``devv6a.audit_ids`` refuses to write when a protected id, a Test-L id or a Test-S scene key is in any artefact.

Outputs (``sentinel_runs/orbit/cache/dev_v6a``):
- ``rows.parquet``: AquaCorr rows, with keys, cells and labels;
- ``acq.parquet``: spectra of every acquisition used as a row, member or view-A source;
- ``targets.parquet`` and ``history.parquet``;
- ``view_a.parquet``;
- ``info.json``: counts, label audits, K4, band slots and sha256s.

    python -B scripts/data/orbitv3_build_dev_v6a.py --mode keys [--no-register]
    python -B scripts/data/orbitv3_build_dev_v6a.py --mode build
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "4"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.core.registry import log_result, read_registry  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402
from sentinel.models.orbit_v3 import devv6a as V  # noqa: E402

GATED = ("scripts/data/orbitv3_build_dev_v6a.py", "sentinel/models/orbit_v3/devv6a.py", "sentinel/data/wqp_v2.py")
FROZEN_DEPS = ("sentinel/models/orbit/data.py", "sentinel/models/orbit/features.py", "sentinel/models/orbit/split.py",
               "sentinel/data/matchups.py", "sentinel/data/chips.py", "sentinel/data/sources/hydrolakes.py")
INPUTS = (V.AQUACORR, V.TESTL_IDS, V.SONDE, V.DEV_V5M / "table.parquet", V.WQP_ROOT / "_stations.parquet")
CAP_GB, FLOOR_GB = 5.0, 60.0
EXP_KEYS, EXP_GATE, EXP_BUILD = ("orbit_round3/dev_v6a_keys", "orbit_round3/dev_v6a_build_gate",
                                 "orbit_round3/dev_v6a_build")


def pinned_sha() -> dict:
    return {rel: V.sha_file(paths.REPO_ROOT / rel) for rel in GATED + FROZEN_DEPS}


def require_gate() -> dict:
    rows = read_registry()
    if any(r.get("experiment") == EXP_BUILD for r in rows):
        raise SystemExit("a dev_v6a value-reading build row exists: the build runs once (O3)")
    want = pinned_sha()
    ok = [r for r in rows if r.get("experiment") == EXP_GATE and (r.get("extra") or {}).get("written_by") == "lead"
          and (r.get("extra") or {}).get("builder_sha256") == want
          and str((r.get("extra") or {}).get("wqp_v2_review", "")).upper() in ("PASS", "PRE_REVIEW")]
    if not ok:
        raise SystemExit("no lead gate row pins the builder files (extra.builder_sha256) at their current sha256 with "
                         "extra.wqp_v2_review in ('PASS', 'PRE_REVIEW'): value-reading build refused (O3, O9, P3-1)")
    return ok[-1]


def build(run) -> dict:
    gate = require_gate()
    free = shutil.disk_usage(paths.RUNS_ROOT).free / 1e9
    if free - CAP_GB < FLOOR_GB:
        raise SystemExit(f"disk: {free:.0f} GB free; the build would leave < {FLOOR_GB:.0f} GB")
    if V.OUT.exists():
        raise SystemExit(f"{V.OUT} exists: refusing to overwrite")
    review = str(gate["extra"]["wqp_v2_review"]).upper()
    row = log_result(workstream="M2-orbit", experiment=EXP_BUILD, model="orbitv3_build_dev_v6a",
                     metric="value_reading_build", value=1.0, split="dev_v6a (eligible ids only)",
                     notes="O3: the one value-reading dev_v6a build, registered before the first value is read. "
                           f"wqp_v2 review status at the build: {review}"
                           + (" (P3-1 at-risk build: superseded with every Atlas row if wqp_v2 fails its focused "
                              "review)" if review != "PASS" else ""),
                     extra={"gate_row": gate["id"], "builder_sha256": pinned_sha(), "out": str(V.OUT),
                            "wqp_v2_review": review, "pre_review": review != "PASS"})
    k = V.keys_pass()
    x, hist, va, tg = k["x"], k["history"], k["view_a"], k["targets"]
    rows = x[x.is_row].copy()
    # ---- labels: AquaCorr values for every row (K4 audit runs on all train-role rows), then the WQP v2 path
    aq, aq_audit, aq_flags = V.aquacorr_labels(set(rows.matchup_id))
    train_ids = rows.loc[rows.rowcell.isin(["fit", "inner"]), "matchup_id"]
    k4 = V.k4(aq_flags, train_ids)
    k4_row = log_result(workstream="M2-orbit", experiment="orbit_round3/dev_v6a_k4", model="orbitv3_build_dev_v6a",
                        metric="n_targets_dropped", value=float(sum(v["dropped"] for v in k4.values())),
                        split="train-role AquaCorr rows of dev_v6a (fit + inner)",
                        notes="K4 unit/range audit, counts only, registered before any Atlas fit. Turbidity under "
                              "O11: the protocol class (NTU family + AquaCorr-unspecified; FNU / mixed fail). A target "
                              "with > 2 % failing rows is dropped from Atlas's training.",
                        extra={"k4": k4, "rule": "O11 (orbit_round3_lead_rulings_02.md); amendment §4.3 K4",
                               "build_row": row["id"], "wqp_v2_review": review,
                               "aquacorr_audit_all_rows": aq_audit})
    stations = set(V.wqp_label_stations(x, k["wqp_near"]).site_id)
    res, used = V.read_wqp_results(stations, partitions=k["counts"]["wqp_target_partitions"])
    wl, wrep = V.wqp_label_rules(res)
    rows = rows.merge(aq.rename(columns={t: f"aq_{t}" for t in V.TARGETS}), on="matchup_id", how="left")
    rows = rows.merge(wl.rename(columns={"site_id": "site_norm"}), on=["site_norm", "dkey"], how="left")
    isw = rows.wqp_site_date.to_numpy(bool)
    for t in V.TARGETS:
        rows[t] = np.where(isw, rows[t].to_numpy(float), rows[f"aq_{t}"].to_numpy(float))
        rows = rows.drop(columns=[f"aq_{t}"])
    rows["label_source"] = np.where(isw, "wqp_v2", "aquacorr")
    rows["doy"] = rows.date.dt.dayofyear.astype("int16")
    rows["year"] = rows.date.dt.year.astype("int16")
    # ---- spectra of every acquisition used (rows, members, view-A sources)
    need = set(rows.matchup_id) | set(hist.member) | set(va.matchup_id)
    acq, bands = V.read_spectra(need)
    rep = V.audit_ids({"rows": rows.matchup_id, "acq": acq.matchup_id, "history": hist.member,
                       "view_a": va.matchup_id}, x, k["testl"], k["ts_keys"])
    V.OUT.mkdir(parents=True, exist_ok=False)
    keep = ["matchup_id", "site_id", "site_norm", "lat", "lon", "date", "dkey", "sensor", "source", "region",
            "mgrs_tile", "waterbody", "in_lake", "block", "role", "tblock", "cell", "buffer_excluded", "protected",
            "rowcell", "wqp_site_date", "label_source", *V.TARGETS, "doy", "year",
            *[f"{c}_n_same_day" for c in V.AQ_COL.values()]]
    rows[keep].to_parquet(V.OUT / "rows.parquet", index=False)
    acq.to_parquet(V.OUT / "acq.parquet", index=False)
    tg.to_parquet(V.OUT / "targets.parquet", index=False)
    hist.to_parquet(V.OUT / "history.parquet", index=False)
    va.to_parquet(V.OUT / "view_a.parquet", index=False)
    size = sum(f.stat().st_size for f in V.OUT.glob("*.parquet")) / 1e9
    info = {"version": V.VERSION, "base": "dev_v5m (build d7bab2a30ee1)", "build_row": row["id"],
            "gate_row": gate["id"], "k4_row": k4_row["id"], "wqp_v2_review": review, "counts": k["counts"],
            "band_slots": bands, "k4": k4,
            "k4_dropped_targets": [t for t, v in k4.items() if v["dropped"]],
            "labels": {"n_rows": int(len(rows)), "from_wqp_v2": int(isw.sum()),
                       "n_with_label": {t: int(rows[t].notna().sum()) for t in V.TARGETS},
                       "n_with_label_by_cell": {c: {t: int(rows.loc[rows.rowcell == c, t].notna().sum())
                                                    for t in V.TARGETS} for c in ("fit", "inner", "sel")},
                       "aquacorr_audit": aq_audit, "wqp_v2": wrep, "wqp_files_read": [str(f) for f in used],
                       "wqp_stations_read": len(stations)},
            "audit": rep, "size_gb": round(size, 4),
            "sha256": {f.name: V.sha_file(f) for f in sorted(V.OUT.glob("*.parquet"))},
            "builder_sha256": pinned_sha(), "inputs_sha256": {str(p): V.sha_file(p) for p in INPUTS}}
    if size > CAP_GB:
        raise SystemExit(f"dev_v6a is {size:.2f} GB > the {CAP_GB} GB cap")
    (V.OUT / "info.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
    run.metric("size_gb", size)
    run.metric("n_rows", len(rows))
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("keys", "build"), required=True)
    ap.add_argument("--no-register", action="store_true")
    a = ap.parse_args()
    sha = pinned_sha()
    with TrainingRun("M2-orbit", f"orbit_round3/dev_v6a_{a.mode}", config={"mode": a.mode, "builder_sha256": sha},
                     data=["aquacorr_global", "wqp_discrete", "dev_v5m", "s2_chips"],
                     plan_ref="orbit_round3_amendment.md §4; lead rulings O3, O9") as run:
        if a.mode == "build":
            info = build(run)
            print(json.dumps({k: info[k] for k in ("build_row", "size_gb", "labels", "k4", "audit")}, indent=1,
                             default=str))
            return 0
        k = V.keys_pass()
        c = k["counts"]
        print(json.dumps(c, indent=1, default=str), flush=True)
        n_rows = sum(c[f"rows_{cell}_{g}"] for cell in ("fit", "inner", "sel") for g in V.SENSOR_GROUPS)
        run.metric("pool_acquisitions", c["pool_acquisitions"])
        run.metric("n_rows", n_rows)
        if not a.no_register:
            r = log_result(workstream="M2-orbit", experiment=EXP_KEYS, model="orbitv3_build_dev_v6a",
                           metric="n_rows_keys", value=float(n_rows), n=n_rows,
                           split="dev_v6a keys pass (keys; O10 equality counts only)",
                           notes="dev_v6a keys pass (orbit_round3_amendment.md §4.5 item 1; O3), pre_review under "
                                 "P3-1. Counts only: no label or spectrum is read; the O10 counts compare WQP values "
                                 "for equality on non-test stations <= 2023 and keep only counts. The lead's gate row "
                                 "pins extra.builder_sha256 and states extra.wqp_v2_review (PASS or PRE_REVIEW).",
                           extra={"counts": c, "o10": c.get("o10_dev_v6a"), "builder_sha256": sha,
                                  "keys_only": True, "pre_review": True,
                                  "inputs_sha256": {str(p): V.sha_file(p) for p in INPUTS}})
            print(json.dumps({"keys_row": r["id"], "builder_sha256": sha}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
