#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M5-F gate G3 (feasibility), from availability counts only.

Sources: protocol ``bioassess_f_protocol.md`` §3 (pairing choice), §4 (merge rule), §6.3 (rule 10 windows and the
replacement rule), §10 (power gate) and §11 (G3); round-3 lead rulings of 2026-12-07 (M5 "NOW").

**What it reads.**
* The lock-file keys (station, date, support, role). A test key counts only if it is a §3 operation under
  `ffrance.operations`' rules: count records, the qualification rule, >= 3 harmonised taxa and an eligible method
  code (lead ruling A1d, row 3b164cb3600a; addendum_17). That check reads the inputs of locked operations, as the
  lock list's own definition (protocol §2.3 item 6 (a)); it is label-free.
* The French station table: coordinates and department, for the 1-km clusters and the fold groups.
* ``ftrack.locked_availability()``. This is the protocol's one counting reader of locked chemistry. It returns, per
  (operation key, parameter, window), the number of analyses and of distinct dates, and nothing else.

**No label value is read, printed or written.**

**Rules applied (as stamped).**
* Pairing: same SANDRE station code first. It is kept if at least 4 of the 6 listed F-A primary targets reach
  >= 650 test location clusters. Otherwise the fallback (§3) is needed and this script reports that; the fallback
  needs a further step-C pull.
* A label exists for F-A / F-Z with >= 1 analysis in [d-30, d+30], and for F-T with >= 6 analyses in [d-365, d]
  (rule 10, observations after rule 7).
* Replacement (§6.3): each listed target below 650 clusters is replaced by the first passing candidate from the
  stamped list. F-A and F-Z share one list.
* G3 passes when the final F-A list holds >= 4 targets with >= 650 clusters.
* The merge rule (§4) is reported: test clusters per fold group carrying >= 1 listed F-A primary target, against the
  100-cluster threshold.

Outputs: ``$SENTINEL_RUNS/bioassess/round3/g3/g3_counts.json`` and registry rows (experiment
``bioassess_f/g3_counts``, counts only), written from this file inside ``TrainingRun``.

    python -I -B scripts/eval/bioassess_f_g3.py --codepin-sha <sha256>

Every run names a registered code-pin entry (addendum_17; review item D5), and its rows carry `pre_review` and that
sha256.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.core import paths
from sentinel.core.registry import file_sha256, log_result
from sentinel.core.runlog import TrainingRun
from sentinel.models.bioassess import ffrance as FF
from sentinel.models.bioassess import ftrack as F
from sentinel.models.bioassess.data import location_clusters

WORKSTREAM = "bioassess"
EXPERIMENT = "bioassess_f/g3_counts"
OUT = paths.RUNS_ROOT / "bioassess" / "round3" / "g3"
MIN_CLUSTERS = F.MIN_TEST_CLUSTERS                       # 650 (§10)
FA_LISTED = {"ph": "1302", "log10_cond": "1303", "log10_chloride": "1337", "log10_no3n": "1340",
             "log10_nh4n": "1335", "log10_po4p": "1433"}
FA_REPLACE = [("log10_tp", "1350"), ("log10_ss", "1305"), ("do_sat", "1312"), ("log10_bod5", "1313")]
FT_LISTED = {"ph": "1302", "log10_po4p": "1433", "log10_nh4n": "1335", "log10_no3n": "1340",
             "log10_bod5": "1313", "do_sat": "1312"}
FT_REPLACE = [("log10_cond", "1303"), ("log10_chloride", "1337"), ("log10_tp", "1350"), ("log10_ss", "1305")]
WINDOW = {"F-A": ("pm30d", 1), "F-T": ("prior365d", 6)}   # rule 10
NOTE = ("M5-F gate G3 feasibility from locked_availability() counts only (protocol §3, §4, §6.3, §10, §11); no label "
        "value read. Same-station pairing. Workstream computation for the lead to confirm.")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def test_operations() -> pd.DataFrame:
    lock = F.read_lock()                                  # {"fr:<station>:<date>:<support>": role}
    rows = [(k, *k.split(":")[1:4]) for k, r in lock.items() if r == "test" and k.split(":")[3] == "13"]
    ops = pd.DataFrame(rows, columns=["key", "station", "date", "support"])
    ops = ops[ops["key"].isin(FF.locked_test_operation_keys())].reset_index(drop=True)   # A1d: §3 operations only
    st = pd.concat([pd.read_parquet(f) for f in sorted((F.unlocked_dir() / "stations_hydrobio").glob("*.parquet"))])
    st = st.drop_duplicates("code_station_hydrobio").set_index("code_station_hydrobio")
    ops["lat"] = pd.to_numeric(ops["station"].map(st["latitude"]), errors="coerce")
    ops["lon"] = pd.to_numeric(ops["station"].map(st["longitude"]), errors="coerce")
    ops["fold"] = [F.fold_of(d, c) for d, c in zip(ops["station"].map(st["code_departement"]),
                                                    ops["station"].map(st["code_commune"]))]
    ops = ops[ops["lat"].notna() & ops["lon"].notna() & ops["fold"].notna()].reset_index(drop=True)
    ss = ops.drop_duplicates("station")[["station", "lat", "lon"]].reset_index(drop=True)
    ss["cluster"] = location_clusters(ss["lat"].to_numpy(float), ss["lon"].to_numpy(float))
    return ops.merge(ss[["station", "cluster"]], on="station", how="left")


def clusters_with_label(ops: pd.DataFrame, avail: pd.DataFrame, parameter: str, window: str, min_obs: int) -> set:
    a = avail[(avail["parameter"].astype(str) == parameter) & (avail["window"] == window)
              & (avail["n_obs"] >= min_obs)]
    return set(ops.loc[ops["key"].isin(set(a["key"])), "cluster"])


def final_list(ops, avail, track: str) -> tuple[dict, dict]:
    listed, repl = (FA_LISTED, FA_REPLACE) if track == "F-A" else (FT_LISTED, FT_REPLACE)
    w, k = WINDOW[track]
    n = {t: len(clusters_with_label(ops, avail, p, w, k)) for t, p in listed.items()}
    n.update({t: len(clusters_with_label(ops, avail, p, w, k)) for t, p in repl if t not in n})
    final, pool = [], [t for t, _ in repl if t not in listed]
    for t in listed:
        if n[t] >= MIN_CLUSTERS:
            final.append(t)
        else:
            while pool:
                r = pool.pop(0)
                if n[r] >= MIN_CLUSTERS:
                    final.append(r)
                    break
    return {"clusters": n, "final": final}, {t: (listed.get(t) or dict(repl)[t]) for t in n}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--codepin-sha", required=True, help="sha256 of the registered code-pin entry (P3-1; review D5)")
    a = ap.parse_args()
    F.assert_stamped()
    F.assert_g2()
    F.assert_codepin(a.codepin_sha)
    pin = F.pre_review_extra(a.codepin_sha)
    state_f = paths.MANIFESTS / "naiades_f_pull_state.json"
    steps = json.loads(state_f.read_text()).get("steps_c", {}) if state_f.exists() else {}
    if not all(steps.get(ep, {}).get("complete") for ep in ("station_pc", "analyse_pc")):
        log("REFUSED: step C (station_pc, analyse_pc) is not complete; G3 counts would be incomplete")
        return 4
    unsplit = sum(len(steps[ep].get("unsplit_blocks", [])) for ep in ("station_pc", "analyse_pc"))
    if unsplit:
        log(f"REFUSED: {unsplit} unsplit step-C blocks were not pulled; report to the lead before G3")
        return 4
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = {"script_sha256": file_sha256(Path(__file__)), "min_clusters": MIN_CLUSTERS, "pairing": "same station",
           "windows": WINDOW, "test_keys": "§3 operations only (A1d)", **pin}
    with TrainingRun(WORKSTREAM, EXPERIMENT, config=cfg, data=["naiades_f"],
                     plan_ref="docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md (B, M5 NOW: G3)",
                     artifacts_dir=str(OUT)) as run:
        ops = test_operations()
        log(f"test invertebrate operations {len(ops)}; stations {ops['station'].nunique()}; "
            f"1-km clusters {ops['cluster'].nunique()}")
        avail = F.locked_availability(ops[["key", "station", "date"]])
        log(f"availability rows {len(avail)}; analyses dropped by rule: {json.dumps(avail.attrs.get('dropped', {}))}")
        fa, codes = final_list(ops, avail, "F-A")
        ft, codes_t = final_list(ops, avail, "F-T")
        listed_pass = sum(fa["clusters"][t] >= MIN_CLUSTERS for t in FA_LISTED)
        same_station_kept = listed_pass >= 4
        g3 = bool(same_station_kept and len(fa["final"]) >= 4)
        w, k = WINDOW["F-A"]
        any_fa = set()
        for p in FA_LISTED.values():
            any_fa |= clusters_with_label(ops, avail, p, w, k)
        per_fold = (ops[ops["cluster"].isin(any_fa)].groupby("fold")["cluster"].nunique()
                    .reindex(sorted(F.FOLDS), fill_value=0).astype(int).to_dict())
        per_fold_target = {t: ops[ops["cluster"].isin(clusters_with_label(ops, avail, p, w, k))]
                           .groupby("fold")["cluster"].nunique().reindex(sorted(F.FOLDS), fill_value=0)
                           .astype(int).to_dict() for t, p in {**FA_LISTED, **dict(FA_REPLACE)}.items()}
        res = {"written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "counts_only": True,
               "n_test_operations": int(len(ops)), "n_test_stations": int(ops["station"].nunique()),
               "n_test_clusters": int(ops["cluster"].nunique()),
               "F-A": fa, "F-T": ft, "listed_F-A_targets_passing_same_station": int(listed_pass),
               "same_station_pairing_kept": bool(same_station_kept),
               "fallback_pairing_needed": not same_station_kept, "G3_pass": g3,
               "clusters_with_any_listed_F-A_target_per_fold": per_fold,
               "merge_rule_small_units": [g for g, n in per_fold.items() if n < F.MERGE_MIN_CLUSTERS],
               "clusters_per_fold_F-A_window": per_fold_target,
               "dropped_by_rule": avail.attrs.get("dropped", {}),
               "test_key_rule": "lock test keys that are §3 operations (A1d; ffrance.locked_test_operation_keys)",
               **pin}
        out = OUT / "g3_counts.json"
        out.write_text(json.dumps(res, indent=1, default=int))
        log("G3:", json.dumps({k2: res[k2] for k2 in ("n_test_clusters", "same_station_pairing_kept", "G3_pass")}),
            "| F-A clusters", json.dumps(fa["clusters"]), "| final", fa["final"], "| F-T final", ft["final"])
        for track, d, cmap in (("F-A", fa, codes), ("F-T", ft, codes_t)):
            for t, n in d["clusters"].items():
                log_result(workstream=WORKSTREAM, experiment=EXPERIMENT, model="none (availability counts)",
                           metric="n_test_clusters_with_label", value=float(n), split=f"M5-F test, {track}",
                           target=t, n=int(n), data_manifests=["naiades_f_fetch"], artifacts=[str(out)],
                           notes=NOTE, extra={"parameter": cmap[t], "window": WINDOW[track][0],
                                              "min_obs": WINDOW[track][1], "in_final_list": t in d["final"], **pin})
        log_result(workstream=WORKSTREAM, experiment=EXPERIMENT, model="none (availability counts)",
                   metric="g3_feasible", value=float(g3), split="M5-F test", n=int(res["n_test_clusters"]),
                   data_manifests=["naiades_f_fetch"], artifacts=[str(out)], notes=NOTE,
                   extra={"same_station_pairing_kept": same_station_kept, "final_F-A": fa["final"],
                          "final_F-T": ft["final"], "per_fold": per_fold, "results_sha256": file_sha256(out), **pin})
        run.metric("g3_feasible", float(g3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
