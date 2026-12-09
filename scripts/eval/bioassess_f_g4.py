#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M5-F gate G4 materials, for the lead's stamp (protocol §3, §4, §6.3, §10; amendment §4.3; stamp ruling B8).

**Counts only.** Chemistry in the locked store is read only through `ftrack.locked_availability` (counts) and
`ftrack.extract_locked(chemistry="codes")` (code columns, no result or limit). No label value is read.

**Stages.** Each runs after G3 (`round3/g3/g3_counts.json`) and after step C is complete:

    split   docs/preregistration/bioassess_f_split.json
            keys, roles, folds, region units after the §4 merges, 1-km clusters, target availability masks,
            pairing choice, merge log, nearest-training-station distance report, same-watercourse flags,
            input sha256
    power   docs/preregistration/power_f_v1.json
            A3 per cell (amendment §4.3): n(t, k), SE anchors from the M5-X X-U rows (four replaced by the
            strongest non-TabPFN comparator's row, lead ruling of 2026-12-08, addendum_14; the stamped anchors and
            the cells they would make confirmatory are recorded too), MDE = M(72) × SE × √(2,149 / n),
            confirmatory flag, the reason of each descriptive cell, and the √(3.78 / r(t)) sensitivity
    codes   round3/g4/codes_tabulation.json
            per parameter × fraction × unit × method × qualification × remark: number of analyses. The input to
            the lead's G4 entry in `bioassess_f_codes.json`

Every stage names a registered code-pin entry (``--codepin-sha``; rulings part 3, P3-1).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.core import paths
from sentinel.core.registry import file_sha256, log_result, read_registry
from sentinel.models.bioassess import ftrack as F

REPO = Path(__file__).resolve().parents[2]
G3_DIR = paths.RUNS_ROOT / "bioassess" / "round3" / "g3"
OUT = paths.RUNS_ROOT / "bioassess" / "round3" / "g4"
SPLIT_OUT = REPO / F.SPLIT_FILE
POWER_OUT = REPO / "docs" / "preregistration" / "power_f_v1.json"
EXPERIMENT = "bioassess_f/g4_materials"
# §4 merge order: level-1 pairs, level-2 halves, level 3 = all groups
MERGE_LEVELS = ([("G1", "G2"), ("G3", "G4"), ("G5", "G6"), ("G7", "G8")],
                [("G1", "G2", "G3", "G4"), ("G5", "G6", "G7", "G8")],
                [tuple(f"G{i}" for i in range(1, 9))])
# amendment §4.3: SE anchors = (CI high - CI low) / 3.92 of the realised M5-X X-U confirmatory rows. The rows the
# amendment names (kept for the record):
ANCHOR_ROWS_STAMPED = {"ph": "4e68012cf38c", "cond": "938518145c42", "chloride": "9d8e98fa29b0",
                       "no3n": "222a5f5f336c", "nh4n": "5794448dd2b4", "po4p": "d7a178c7a610"}
# Lead ruling of 2026-12-08 (addendum_14): the TabPFN rev1 rule N-2 (row 646092e919b2) applies to the anchors. Four
# stamped anchors are X-U confirmatory rows against a TabPFN ensemble, a comparison M5-F never makes. Each is replaced
# by the X-U listed-comparator test row (`delta_r2_anomaly_listed_comparator`: the same candidate `ens_top2`, the same
# look, the same CI method) of the strongest non-TabPFN comparator, chosen by the same stamped rule (the M5-X
# per-target comparator: the highest development `r2_anomaly`, seed 0) from the same registered X-U development rows
# (`dev_row`). Chloride and ammonium-N were already anchored on a non-TabPFN comparator and keep their rows.
ANCHOR_REPLACEMENT = {
    "ph": {"stamped": "4e68012cf38c", "stamped_comparator": "bens_rfg_gbm_tabpfn", "row": "71152318149e",
           "comparator": "gbm_community", "dev_row": "280091f877ae"},
    "cond": {"stamped": "938518145c42", "stamped_comparator": "bens_rfctx_tabpfn", "row": "8c476c403cdd",
             "comparator": "rf_community_geography", "dev_row": "f4d10ce01ea7"},
    "no3n": {"stamped": "222a5f5f336c", "stamped_comparator": "bens_rfctx_tabpfn", "row": "86ab684cf57b",
             "comparator": "rf_community_context", "dev_row": "68f5eaf98e26"},
    "po4p": {"stamped": "d7a178c7a610", "stamped_comparator": "bens_rfg_gbm_tabpfn", "row": "70dc458503fa",
             "comparator": "gbm_community", "dev_row": "37cbabe253ae"},
}
ANCHOR_ROWS = {k: (ANCHOR_REPLACEMENT[k]["row"] if k in ANCHOR_REPLACEMENT else v)
               for k, v in ANCHOR_ROWS_STAMPED.items()}
ANCHOR_RULE = ("amendment §4.3 anchors with the lead's ruling of 2026-12-08 (addendum_14; TabPFN rev1 N-2, row "
               "646092e919b2): an anchor measured against a TabPFN ensemble is replaced by the X-U listed-comparator "
               "row of the strongest non-TabPFN comparator, by the same stamped rule from the same X-U development rows")
M72 = 4.233
N_ANCHOR = 2149
SESOI = 0.02
ROWS_PER_CLUSTER_XU = 3.78


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------------------------------------- merge rule
def merge_units(clusters_by_group: dict, minimum: int = F.MERGE_MIN_CLUSTERS) -> tuple[dict, list]:
    """Protocol §4 merge rule. ``clusters_by_group``: group -> set of test cluster ids that carry at least one listed
    F-A primary target. Returns (group -> unit name, merge log).

    * A unit is small if it holds fewer than ``minimum`` distinct such clusters.
    * While a small unit exists, the smallest one is merged (ties: the lower group number) with its partner at the
      lowest level not yet merged: the other members of the smallest merge block that strictly contains it.
    * Cluster counts of a merged unit are distinct clusters, not sums (a 1-km cluster can straddle groups)."""
    units = [frozenset([g]) for g in sorted(clusters_by_group, key=lambda g: int(g[1:]))]
    blocks = [frozenset(b) for lvl in MERGE_LEVELS for b in lvl]
    merges = []

    def n(u):
        return len(set().union(*[clusters_by_group[g] for g in u]))

    def first(u):
        return min(int(g[1:]) for g in u)

    while True:
        small = [u for u in units if n(u) < minimum]
        if not small or len(units) == 1:
            break
        u = min(small, key=lambda x: (n(x), first(x)))
        block = min((b for b in blocks if u < b), key=len)          # the lowest level not yet merged
        absorbed = [v for v in units if v & block and v != u]
        new = frozenset(u.union(*absorbed))
        merges.append({"unit": sorted(u, key=lambda g: int(g[1:])), "clusters": n(u),
                       "merged_with": [sorted(v, key=lambda g: int(g[1:])) for v in absorbed],
                       "result": sorted(new, key=lambda g: int(g[1:])), "result_clusters": n(new)})
        units = [v for v in units if v not in absorbed and v != u] + [new]
    name = {g: "+".join(sorted(u, key=lambda x: int(x[1:]))) for u in units for g in u}
    return name, merges


# ------------------------------------------------------------------------------------------------- power (A3)
def anchor_key(target: str) -> str | None:
    t = target.replace("log10_", "")
    for k in ANCHOR_ROWS:
        if t.startswith(k):
            return k
    return None


def anchors(rows: list[dict] | None = None, anchor_rows: dict | None = None) -> dict:
    """SE anchor per analyte from the registered X-U rows (default ``ANCHOR_ROWS``, the replacement anchors). Targets
    without an X-U analogue take the largest."""
    rows = read_registry() if rows is None else rows
    by_id = {r.get("id"): r for r in rows}
    out = {}
    for k, rid in (ANCHOR_ROWS if anchor_rows is None else anchor_rows).items():
        r = by_id.get(rid)
        if r is None or r.get("ci_low") is None or r.get("ci_high") is None:
            raise SystemExit(f"anchor row {rid} ({k}) missing or without a CI")
        out[k] = (float(r["ci_high"]) - float(r["ci_low"])) / 3.92
    return out


def power_table(n_clusters: dict, n_ops: dict, se: dict) -> list[dict]:
    """One record per track × target × metric (amendment §4.3). ``n_clusters`` / ``n_ops``: (track, target) ->
    test location clusters with a label / test operations with a label."""
    out = []
    worst = max(se.values())
    for (track, target), n in sorted(n_clusters.items()):
        k = anchor_key(target)                             # None: no X-U analogue (TP, SS, DO saturation, BOD5)
        s = se[k] if k else worst
        mde = M72 * s * math.sqrt(N_ANCHOR / n) if n > 0 else math.inf
        r = n_ops[(track, target)] / n if n > 0 else math.nan
        sens = mde * math.sqrt(ROWS_PER_CLUSTER_XU / r) if n > 0 and r > 0 else math.inf
        for metric in ("pooled_r2", "r2_anomaly"):
            out.append({"track": track, "target": target, "metric": metric, "n_clusters": int(n),
                        "anchor": k or "largest of the six", "se_anchor": s, "mde_icc1": mde,
                        "confirmatory": bool(n >= F.MIN_TEST_CLUSTERS and mde <= SESOI),
                        "rows_per_cluster": r, "mde_sensitivity": sens,
                        "descriptive_reason": descriptive_reason(int(n), mde)})
    return out


def descriptive_reason(n: int, mde: float) -> str | None:
    """The claim text's reason for a descriptive cell (lead ruling of 2026-12-08: every cell that is not confirmatory
    says why). None for a confirmatory cell."""
    why = []
    if n < F.MIN_TEST_CLUSTERS:
        why.append(f"{n} labelled test clusters, fewer than the stamped {F.MIN_TEST_CLUSTERS}")
    if not mde <= SESOI:
        why.append(f"a minimum detectable effect of {mde:.4f} at icc = 1, above the stamped {SESOI}")
    return ("Descriptive by the G4 power rule (amendment §4.3): " + " and ".join(why) + ".") if why else None


# ------------------------------------------------------------------------------------------------- stages
def _g3():
    f = G3_DIR / "g3_counts.json"
    if not f.exists():
        raise SystemExit("G3 has not run (round3/g3/g3_counts.json missing)")
    return json.loads(f.read_text())


def _guard(a) -> str:
    F.assert_stamped()
    F.assert_round3_stamped()
    if not a.codepin_sha:
        raise SystemExit("--codepin-sha is required (rulings part 3, P3-1)")
    F.assert_codepin(a.codepin_sha)
    return a.codepin_sha


def _g3_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("bioassess_f_g3", REPO / "scripts/eval/bioassess_f_g3.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["bioassess_f_g3"] = m
    spec.loader.exec_module(m)
    return m


def _haversine_km(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = (np.sin((lat2 - lat1) * p / 2) ** 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742.0 * np.arcsin(np.sqrt(a))


def cmd_split(a) -> int:
    from sklearn.neighbors import BallTree

    sha = _guard(a)
    g3 = _g3()
    if not g3.get("same_station_pairing_kept"):
        raise SystemExit("G3 says the fallback pairing is needed; it is not implemented here; report to the lead")
    G3 = _g3_module()
    ops = G3.test_operations()
    avail = F.locked_availability(ops[["key", "station", "date"]])
    masks = {}
    for track in ("F-A", "F-T"):
        listed, repl = (G3.FA_LISTED, G3.FA_REPLACE) if track == "F-A" else (G3.FT_LISTED, G3.FT_REPLACE)
        code = {**listed, **dict(repl)}
        w, k = G3.WINDOW[track]
        for t in g3[track]["final"]:
            sel = avail[(avail["parameter"].astype(str) == code[t]) & (avail["window"] == w) & (avail["n_obs"] >= k)]
            masks[(track, t)] = set(sel["key"])
    any_fa = set()
    for p in G3.FA_LISTED.values():
        any_fa |= G3.clusters_with_label(ops, avail, p, *G3.WINDOW["F-A"])
    by_group = {g: set(ops.loc[(ops["fold"] == g) & ops["cluster"].isin(any_fa), "cluster"]) for g in sorted(F.FOLDS)}
    unit, merges = merge_units(by_group)
    # nearest-training-station distance and same-watercourse flags (test design, protocol §3 pools and §4)
    st = pd.concat([pd.read_parquet(f) for f in sorted((F.unlocked_dir() / "stations_hydrobio").glob("*.parquet"))])
    st = st.drop_duplicates("code_station_hydrobio").set_index("code_station_hydrobio")
    tr_st = set()
    for f in sorted((F.unlocked_dir() / "taxons_unlocked").glob("*.parquet")):
        t = pd.read_parquet(f, columns=["code_station_hydrobio", "date_prelevement", "code_support"])
        t = t[t["code_support"].astype(str).str.strip() == "13"]
        d = t["date_prelevement"].astype(str).str[:10]
        tr_st |= set(t.loc[(d >= "2007-01-01") & (d <= "2021-12-31"), "code_station_hydrobio"].astype(str))
    tr = pd.DataFrame({"station": sorted(tr_st)})
    tr["lat"] = pd.to_numeric(tr["station"].map(st["latitude"]), errors="coerce")
    tr["lon"] = pd.to_numeric(tr["station"].map(st["longitude"]), errors="coerce")
    tr["fold"] = [F.fold_of(dd, c) for dd, c in zip(tr["station"].map(st["code_departement"]),
                                                    tr["station"].map(st["code_commune"]))]
    tr["river"] = tr["station"].map(st["code_cours_eau"]).astype(str)
    tr = tr[tr["lat"].notna() & tr["lon"].notna() & tr["fold"].notna()]
    ts = ops.drop_duplicates("station")[["station", "lat", "lon", "fold"]].copy()
    ts["river"] = ts["station"].map(st["code_cours_eau"]).astype(str)
    dist, same = {}, {}
    for g in sorted(F.FOLDS):
        tg = ts[ts["fold"] == g]
        cand = tr[tr["fold"] != g]
        if tg.empty or cand.empty:
            continue
        rad = np.radians
        tree_t = BallTree(rad(tg[["lat", "lon"]].to_numpy(float)), metric="haversine")
        d1, _ = tree_t.query(rad(cand[["lat", "lon"]].to_numpy(float)), k=1)
        cand = cand[d1[:, 0] * 6371.0 > 1.0]                     # no training station within 1 km of a test station
        tree = BallTree(rad(cand[["lat", "lon"]].to_numpy(float)), metric="haversine")
        d2, _ = tree.query(rad(tg[["lat", "lon"]].to_numpy(float)), k=1)
        rivers = set(cand["river"]) - {"None", "nan", ""}
        for s, km, rv in zip(tg["station"], d2[:, 0] * 6371.0, tg["river"]):
            dist[s], same[s] = float(km), bool(rv in rivers)
    keys = []
    for r in ops.itertuples(index=False):
        keys.append({"key": r.key, "station": r.station, "date": r.date, "fold": r.fold, "unit": unit[r.fold],
                     "cluster": int(r.cluster), "role": "test",
                     "targets": {tr_: [t for (tk, t), ks in masks.items() if tk == tr_ and r.key in ks]
                                 for tr_ in ("F-A", "F-T")},
                     "nearest_training_km": round(dist.get(r.station, float("nan")), 3),
                     "same_watercourse_as_training": same.get(r.station)})
    doc = {"version": "v1", "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "counts_only": True,
           "pairing": "same SANDRE station (G3: same_station_pairing_kept)", "final_targets":
           {"F-A": g3["F-A"]["final"], "F-T": g3["F-T"]["final"], "F-Z": g3["F-A"]["final"]},
           "merge_min_clusters": F.MERGE_MIN_CLUSTERS, "units": sorted(set(unit.values())), "merges": merges,
           "n_region_units": len(set(unit.values())),
           "region_unit_condition_evaluable": len(set(unit.values())) >= 6,
           "distance_report": {"n_test_stations": len(dist), "median_km": float(np.median(list(dist.values()))),
                               "n_ge_50km": int(sum(v >= 50 for v in dist.values())),
                               "n_same_watercourse": int(sum(bool(v) for v in same.values()))},
           "inputs": {"lock_sha256": file_sha256(REPO / F.LOCK_FILE),
                      "g3_counts_sha256": file_sha256(G3_DIR / "g3_counts.json")},
           "codepin_sha256": sha, "keys": keys}
    SPLIT_OUT.write_text(json.dumps(doc, indent=0, default=str))
    log("split written", SPLIT_OUT, file_sha256(SPLIT_OUT)[:16], json.dumps(doc["distance_report"]),
        "units", doc["units"])
    return 0


def cmd_power(a) -> int:
    sha = _guard(a)
    if not SPLIT_OUT.exists():
        raise SystemExit("write the split file first")
    sp = json.loads(SPLIT_OUT.read_text())
    n_cl, n_op = {}, {}
    for track, src in (("F-A", "F-A"), ("F-Z", "F-A"), ("F-T", "F-T")):
        for t in sp["final_targets"][track]:
            ks = [k for k in sp["keys"] if t in k["targets"][src]]
            n_cl[(track, t)] = len({k["cluster"] for k in ks})
            n_op[(track, t)] = len(ks)
    reg = read_registry()
    se = anchors(reg)
    rows = power_table(n_cl, n_op, se)
    stamped = [r for r in power_table(n_cl, n_op, anchors(reg, ANCHOR_ROWS_STAMPED)) if r["confirmatory"]]
    doc = {"version": "v1", "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "rule": "amendment §4.3 (A3 per cell)",
           "M72": M72, "sesoi": SESOI, "se_anchors": se, "anchor_rows": ANCHOR_ROWS, "anchor_rule": ANCHOR_RULE,
           "anchor_replacement": ANCHOR_REPLACEMENT, "anchor_rows_stamped": ANCHOR_ROWS_STAMPED,
           "se_anchors_stamped": anchors(reg, ANCHOR_ROWS_STAMPED),
           "confirmatory_cells_with_stamped_anchors": sorted({f"{r['track']} {r['target']}" for r in stamped}),
           "split_sha256": file_sha256(SPLIT_OUT), "codepin_sha256": sha, "cells": rows,
           "n_confirmatory_cells": int(sum(r["confirmatory"] for r in rows))}
    # Review C5 / lead (2026-12-08): the realised family size m, fixed here from the masks (amendment §1.2): every
    # confirmatory (track, target, metric) cell enters once per confirmatory candidate of its track, C-single and
    # C-ens (amendment §1.1). The Holm family's maximum is 72 (3 tracks x 6 targets x 2 metrics x 2 candidates).
    doc["family_size_m"] = 2 * doc["n_confirmatory_cells"]
    doc["family_rule"] = ("m = 2 x the confirmatory (track, target, metric) cells: C-single and C-ens per track "
                          "(amendment §1.1-1.2), fixed at G4 from the masks; the maximum is 72")
    POWER_OUT.write_text(json.dumps(doc, indent=1, default=float))
    log("power written", POWER_OUT, f"{doc['n_confirmatory_cells']} confirmatory cells of {len(rows)}")
    log_result(workstream="bioassess", experiment=EXPERIMENT, model="none (availability counts)",
               metric="n_confirmatory_cells", value=float(doc["n_confirmatory_cells"]), split="M5-F test (counts)",
               n=len(rows), notes="A3 per cell at G4 (amendment §4.3), counts only.",
               extra={**F.pre_review_extra(sha), "power_sha256": file_sha256(POWER_OUT)})
    return 0


def cmd_codes(a) -> int:
    sha = _guard(a)
    OUT.mkdir(parents=True, exist_ok=True)
    counts = F.extract_locked(a.download_date, chemistry="codes")     # code columns of rows <= 2021 only
    cols = ["code_parametre", "code_fraction", "code_unite", "code_methode_ana", "code_methode",
            "code_qualification", "code_remarque"]
    tab = {}
    for table in sorted(t for t in counts["tables"] if t.startswith("analyse_pc")):
        files = sorted((F.unlocked_dir() / table).glob("*.parquet"))
        df = pd.concat([pd.read_parquet(f) for f in files]) if files else pd.DataFrame()
        use = [c for c in cols if c in df.columns]
        g = df.groupby(use, dropna=False).size().reset_index(name="n_analyses") if use else pd.DataFrame()
        tab[table] = {"group_columns": use, "rows": g.astype(str).to_dict(orient="records")}
    out = OUT / "codes_tabulation.json"
    out.write_text(json.dumps({"written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "codepin_sha256": sha,
                               "extract_counts": counts, "tabulation": tab}, indent=1, default=str))
    log("codes tabulation written", out)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["split", "power", "codes"])
    ap.add_argument("--download-date", default="2026-11-10")
    ap.add_argument("--codepin-sha", default="")
    a = ap.parse_args()
    return {"split": cmd_split, "power": cmd_power, "codes": cmd_codes}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
