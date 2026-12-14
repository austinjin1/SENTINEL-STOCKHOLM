#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Count-determined inputs of the M2 Test-S freeze candidate, as the dev_v5m split report (arch-v2 amendment §1.4,
§1.6, §1.7, §4 item 5; lead rulings R-6, R-9a, R-9c, R-16, R-18, R-18b; round-3 rulings O30 F1 and O33; lead rulings
of 2026-12-14 for this report). COUNTS ONLY.

    python -B scripts/data/orbitv2_split_report_dev_v5m.py [--keys-cache <scratch.parquet>]          # dry run
    python -B scripts/data/orbitv2_split_report_dev_v5m.py --write      # writes the report (lead's call only)

Without ``--write`` nothing is written under ``docs/`` or the runs root: the report is printed (dry run). With
``--write`` it is written once (O_EXCL, mode 0444) to ``docs/preregistration/orbit_split_report_dev_v5m.json``.
``--keys-cache`` (dry runs only) keeps the rebuilt KEY table (ids, keys, split columns, target-name flags; no value)
in a scratch file so a second dry run does not rebuild it; it must not lie under ``docs/`` or the runs root.

**What is read.**
- Test-S side: the stamped lock ``orbit_testS_lock_20261209.json`` (registry row ``aa6e349af192``) and its two id
  lists; the lock's own keys-only functions (``scripts/data/orbitv2_testS_lock.py``, imported unchanged, its
  sha256 checked against the lock record) rebuild the key rows, which are then restricted to the locked ids. The
  rebuilt candidate-id sets and the lock's per-target counts must equal the lock record exactly, else the run stops.
  Every table is read with an explicit column list through a reader that refuses any label-like column
  (:func:`read_keys`, and the lock's ``read_keys``). Key columns only: ids, site, coordinates, dates, platform, item
  id, sensing time, relative orbit, MGRS tile, chip image-QC fields, split columns, AquaCorr's per-target same-day
  COUNT columns and the WQP sample target NAME.
- R-6 reference chips: dev_v5m key columns (all rows), the dev_v5m context cache's chip list
  (``context_meta.parquet``: store and chip id) and per-row context index (``features.npz`` ``cidx``), the SSL
  manifest's included chip list (``orbit_ssl_pixels_v1.json`` / ``chips_included_v1.txt``), and the chip indexes'
  item id, sensing time and relative orbit.
- Validation side (allowed: validation-role rows of dev_v5m, labels included): the four base-target columns,
  ``turbidity_unit_class`` and the Track N censoring flags of dev_v5m rows with role ``val``, read with a parquet
  row filter ``role == "val"`` (:func:`read_val_labels`), which refuses a row of any other role.

**Rules (lead rulings 2026-12-14).**
1. §1.6 / R-6. Reference set = the scene keys of every non-protected, non-buffer dev_v5m row of every role and
   year, of every chip of the dev_v5m context cache, and of every SSL manifest chip (``testcells.reference_set_r6``).
   Scene key = (MGRS tile, sensing date) from the STAC item id. Per target, the "cell" is the locked lake rows whose
   keys name the target (AquaCorr count column > 0, or a WQP sample of that target NAME): the lock's per-target key
   rule. If the scene-disjoint subset keeps >= 60 % of the rows and >= 80 % of the role blocks of the chl-a cell, the
   scene-disjoint subset is primary, else all rows. R-9c: the same counts with the key (sensing date, relative
   orbit), no role in the rule.
2. Binding counts (rule b). For each Test-S stratum and target: rows = floor(sum over source of the lock's keys-only
   row count of the source x the validation label-survival rate of (target, source)). The rate = validation rows
   with a final label for the target among the validation candidate rows whose keys name the target / those
   candidate rows (same key rule; numerator a subset of the denominator). Turbidity's final label is the dev_v5m
   ``turbidity`` column, which holds the NTU class only (NTU family + AquaCorr-unspecified, O11/O33).
   Role blocks and water bodies cannot be shrunk by a row rate; the rule used here (flagged to the lead) is the
   smaller of (A) floor(upper-bound count x the validation block (water-body) survival rate: units with >= 1
   surviving key-named row / units with >= 1 key-named row, sources pooled) and (B) floor(the expected number of
   units with >= 1 surviving row if rows survive independently at their (target, source) rate).
   The validation cell of a stratum is val role x not buffer-excluded x 2015-06-23..2023-12-31 x the stratum's water
   type (lake: in-lake; small lakes: in-lake with lake area < 1 km2; non-lake: not in-lake). The rate used for a
   stratum is the SMALLER of the val in-lake rate and the stratum's own val rate (strictest; flagged).
3. Censoring and context availability are not read from Test-S. Base targets carry no censoring flag in dev_v5m;
   Track N counts are "reported after the claim". Context availability (0, 1-5, 6 context dates) is ESTIMATED from
   the validation rows' context index shares, never counted on Test-S.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "4")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.models.orbit_v2 import testcells as TC  # noqa: E402

LOCK_SCRIPT_REL = "scripts/data/orbitv2_testS_lock.py"
LOCK_JSON_REL = "docs/preregistration/orbit_testS_lock_20261209.json"
LOCK_IDS_REL = {"lake": "docs/preregistration/orbit_testS_ids_20261209.txt",
                "nonlake": "docs/preregistration/orbit_testS_nonlake_ids_20261209.txt"}
LOCK_STAMP_ROW = "aa6e349af192"
OUT_REL = "docs/preregistration/orbit_split_report_dev_v5m.json"
# per-row scene flags of the locked Test-S ids (keys only; lead approval 2026-12-14): pinned in the freeze candidate,
# read by the look by row_id instead of recomputing the reference set inside the claim
FLAGS_REL = "docs/preregistration/orbit_testS_scene_flags_dev_v5m.csv"
FLAG_COLS = ("row_id", "cell", "scene_disjoint", "scene_disjoint_r9c")
SSL_MANIFEST = "orbit_ssl_pixels_v1.json"           # A0 and v1 inherit SSL v1 (configs/orbit_v2/a0.yaml ssl.enabled)
SSL_LIST = "chips_included_v1.txt"
DEV_VERSION = "dev_v5m"
TARGETS = ("chla", "secchi", "tss", "turbidity")    # the lock's per-target key rule covers the four base targets
SOURCES = ("aquacorr", "wqp")
SMALL_LAKE_KM2 = 1.0                                # §1.7 / protocol §11.4
TRACK_N = ("tp", "tn", "doc")
CTX_BINS = ("0", "1-5", "6")
STRATA = ("all", "small_lake", "nonlake")           # Test-S lake cell, its small-lake stratum, the non-lake cell
WINDOW = ("2015-06-23", "2023-12-31")

# key columns this script's own reader accepts (on top of the lock's KEY_COLUMNS)
EXTRA_KEY_COLUMNS = frozenset({"relative_orbit", "mgrs_tile", "item_id", "sensing_time_utc", "chip_id", "chip_store",
                               "request_key", "status", "store", "store_chip_id", "row_id", "role", "protected",
                               "buffer_excluded", "in_lake", "block", "waterbody", "lake_area_km2", "source",
                               "added", "tblock", "cell", "date"})
VAL_LABEL_COLS = (*TARGETS, "turbidity_unit_class", *(f"{t}_cens" for t in TRACK_N), *TRACK_N)
VAL_KEY_COLS = ("row_id", "role", "source", "in_lake", "buffer_excluded", "block", "waterbody", "lake_area_km2")


class ReportError(RuntimeError):
    pass


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_lock_module():
    """The stamped lock's script, imported from its file and not copied or edited."""
    spec = importlib.util.spec_from_file_location("orbitv2_testS_lock_ro", REPO / LOCK_SCRIPT_REL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ keys-only reads
COLUMNS_READ: dict[str, list] = {}


def is_label_like(col) -> bool:
    """The lock's label test (``orbitv2_testS_lock.label_like`` rules, repeated so the guard is testable alone)."""
    import re

    c = str(col).lower()
    exact = {"value", "value_min", "value_max", "detection_limit", "censored", "n_censored", "n_results",
             "n_results_all", "n_results_qc", "sample_depth_m", "depth_rule", "surface", "drop_reason", "chla",
             "tss", "turbidity", "secchi", "sdd", "secchi_depth", "chla_plus_phaeo", "tp", "tn", "doc", "ssc",
             "acdom440", "toc", "turbidity_fnu", "turbidity_fnu_v1", "turbidity_all_units", "chla_lab", "y", "y_dl",
             "turbidity_unit_class", "turbidity_unit", "label"}
    suffixes = ("_value", "_std_same_day", "_selection", "_srcflag", "_outlier", "_recommended", "_method_class",
                "_quality_tier", "_fraction", "_depth_type", "_cens", "_dl", "_unit", "_pred")
    prefixes = ("pred", "cmp:", "cmpd:", "q|", "v1@", "v2@", "track_n", "arm:")
    return (c in exact or c.endswith(suffixes) or c.startswith(prefixes)
            or re.fullmatch(r"point_(chla|tss|turbidity|secchi|tp|tn|doc|ssc|acdom440|turbidity_fnu)", c) is not None)


def check_key_columns(columns, what: str, allowed=None) -> list:
    cols = [str(c) for c in columns]
    if not cols:
        raise ReportError(f"{what}: no column named; a whole-table read is never made")
    allowed = EXTRA_KEY_COLUMNS if allowed is None else allowed
    bad = sorted({c for c in cols if c not in allowed or is_label_like(c)})
    if bad:
        raise ReportError(f"{what}: columns {bad} are not key columns: refused (keys only)")
    return cols


def read_keys(path, columns, *, optional: bool = False, allowed=None) -> pd.DataFrame:
    """Every keys-only table read of this script: a parquet file with the named key columns, nothing else."""
    import pyarrow.parquet as pq

    path = Path(path)
    cols = check_key_columns(columns, str(path), allowed)
    if optional:
        names = set(pq.read_schema(path).names)
        cols = [c for c in cols if c in names]
    df = pd.read_parquet(path, columns=cols)
    key = str(path.parent / "part-*.parquet") if path.name.startswith("part-") else str(path)
    COLUMNS_READ[key] = sorted(set(COLUMNS_READ.get(key, [])) | set(cols))
    return df


def read_val_labels(path) -> pd.DataFrame:
    """Validation-role rows of dev_v5m with their labels (allowed by the lead): a parquet row filter keeps role
    ``val`` only; a row of another role in the result stops the run."""
    import pyarrow.parquet as pq

    names = set(pq.read_schema(path).names)
    cols = [c for c in (*VAL_KEY_COLS, *VAL_LABEL_COLS) if c in names]
    df = pd.read_parquet(path, columns=cols, filters=[("role", "==", "val")])
    if len(df) and not (df["role"].astype(str) == "val").all():
        raise ReportError("the validation label read returned a row whose role is not 'val'")
    COLUMNS_READ[f"{path} [role == 'val' rows only]"] = sorted(cols)
    return df


# ------------------------------------------------------------------------------------------------ preconditions
def registry_row(row_id: str, registry=None) -> dict:
    registry = Path(registry or paths.RESULTS_DIR / "registry.jsonl")
    needle = f'"id": "{row_id}"'
    with open(registry) as fh:
        for line in fh:
            if needle in line:
                r = json.loads(line)
                if r.get("id") == row_id:
                    return r
    raise ReportError(f"registry row {row_id} not found")


def verify_lock(LS, registry=None) -> dict:
    """The stamped lock: record and id files against the stamp row; the lock script and the key code against the
    lock record; the inputs against the lock's input hashes. Any difference stops the run."""
    row = registry_row(LOCK_STAMP_ROW, registry)
    want = (row.get("extra") or {}).get("sha256") or {}
    have = {LOCK_JSON_REL: sha_file(REPO / LOCK_JSON_REL), **{v: sha_file(REPO / v) for v in LOCK_IDS_REL.values()}}
    for rel, sha in have.items():
        if want.get(rel) != sha:
            raise ReportError(f"{rel}: sha256 {sha[:12]} differs from the stamp row {LOCK_STAMP_ROW}")
    rec = json.loads((REPO / LOCK_JSON_REL).read_text())
    for k, rel in LOCK_IDS_REL.items():
        if rec["ids_sha256"][k] != have[rel]:
            raise ReportError(f"{rel}: sha256 differs from the lock record")
    code = rec["code_sha256"]
    for rel, sha in code.items():
        p = REPO / rel.replace("REPO:", "")
        if sha_file(p) != sha:
            raise ReportError(f"{rel} changed since the lock (sha256 {sha[:12]}): the key logic would differ")
    inputs = LS.input_hashes()
    diff = sorted(k for k, v in rec["inputs_sha256"].items() if inputs.get(k) != v)
    if diff:
        raise ReportError(f"inputs differ from the lock record: {diff}")
    return {"stamp_row": LOCK_STAMP_ROW, "sha256": have, "code_sha256_checked": sorted(code),
            "inputs_sha256_checked": len(rec["inputs_sha256"])}, rec


def read_lock_ids() -> dict:
    return {k: set((REPO / rel).read_text().split()) for k, rel in LOCK_IDS_REL.items()}


# ------------------------------------------------------------------------------------------------ the key table
KEY_TABLE_COLS = ("row_id", "source", "row_src_id", "chip_store", "chip_id", "item_id", "sensing_time_utc", "date",
                  "role", "tblock", "in_lake", "buffer_excluded", "block", "waterbody", "lake_area_km2", "cell_s",
                  *(f"n_{t}" for t in TARGETS), *(f"w_{t}" for t in TARGETS))


def build_key_rows(LS) -> pd.DataFrame:
    """Every chip row of every role in the archive window, by the lock's keys-only functions (data.aquacorr_rows /
    data.wqp_rows key logic, data.image_qc, the AquaCorr merge of data.dedupe, split.assign, looks.test_s_cell),
    with the lock's row ids and per-target key flags (``n_<t>``: AquaCorr count column; ``w_<t>``: WQP sample
    target NAME). No value column is read."""
    from sentinel.models.orbit import data as D
    from sentinel.models.orbit_v2 import looks as LK

    a = LS.aquacorr_key_rows(LS.chip_index("aquacorr", LS.AQ_IDX_COLS))
    a = a[D.image_qc(a).to_numpy()].reset_index(drop=True)
    reps, _members = LS.merge_aquacorr(a)
    LS.check_merge(a, reps)
    w, smp, _sets = LS.wqp_key_rows(LS.chip_index("wqp", LS.WQP_IDX_COLS))
    w = w[D.image_qc(w).to_numpy()].reset_index(drop=True)
    lo, hi = LS.DATE_MIN, LS.DATE_MAX
    a_win = reps[((reps.date >= lo) & (reps.date <= hi)).to_numpy()].reset_index(drop=True)
    w_win = w[((w.date >= lo) & (w.date <= hi)).to_numpy()].reset_index(drop=True)
    rows = pd.concat([a_win, w_win], ignore_index=True)
    rows = LS.assign_split(rows)
    rows["cell_s"] = LK.test_s_cell(rows)
    rows["row_id"] = LS.row_ids(rows.source, rows.row_src_id, rows.chip_id)
    rows = pd.concat([rows, LS.wqp_target_flags(rows, smp)], axis=1)
    for t in TARGETS:
        rows[f"n_{t}"] = pd.to_numeric(rows[f"n_{t}"], errors="coerce").fillna(0)
    rows["date"] = pd.to_datetime(rows["date"]).dt.normalize()
    return rows[list(KEY_TABLE_COLS)].reset_index(drop=True)


def chip_key_table(store: str) -> pd.DataFrame:
    """Chip index of a store (the last row per request key, status ok, as ``data._index``): chip id, item id,
    sensing time, relative orbit."""
    root = paths.PROCESSED / "s2_chips" / store
    parts = sorted((root / "index").glob("part-*.parquet"))
    if not parts:
        raise ReportError(f"chip store {store}: no index part")
    cols = ("request_key", "status", "chip_id", "item_id", "sensing_time_utc", "relative_orbit")
    idx = pd.concat([read_keys(p, cols, optional=True) for p in parts], ignore_index=True)
    idx = idx.drop_duplicates("request_key", keep="last")
    idx = idx[idx.status.astype(str) == "ok"]
    if idx["chip_id"].duplicated().any():
        raise ReportError(f"chip store {store}: a chip id has two index rows")
    if "relative_orbit" not in idx.columns:
        idx["relative_orbit"] = np.nan
    return idx[["chip_id", "item_id", "sensing_time_utc", "relative_orbit"]].assign(chip_store=store)


def attach_chip_keys(df: pd.DataFrame, chips: pd.DataFrame, store_col="chip_store", id_col="chip_id",
                     keep_own=False) -> pd.DataFrame:
    """Join the chip index keys by (store, chip id). ``keep_own``: keep the frame's own item id / sensing time and
    take only the relative orbit from the index."""
    c = chips.rename(columns={"chip_store": "_store", "chip_id": "_chip"})
    if keep_own:
        c = c[["_store", "_chip", "relative_orbit"]]
    x = df.drop(columns=[k for k in ("relative_orbit",) if k in df.columns]).merge(
        c, left_on=[store_col, id_col], right_on=["_store", "_chip"], how="left")
    return x.drop(columns=["_store", "_chip"])


# ------------------------------------------------------------------------------------------------ reference parts
def reference_parts(chips: pd.DataFrame) -> tuple[dict, dict]:
    """The three R-6 parts as chip-key frames, and a record of what was read."""
    d = paths.RUNS_ROOT / "orbit" / "cache" / DEV_VERSION
    dev = read_keys(d / "table.parquet", ("row_id", "item_id", "sensing_time_utc", "chip_store", "chip_id", "role",
                                          "protected", "buffer_excluded"))
    dev = attach_chip_keys(dev, chips, keep_own=True)
    cinfo = json.loads((d / "context" / "context_info.json").read_text())
    if sha_file(d / "context" / "context_meta.parquet") != cinfo["sha256"]["context_meta.parquet"]:
        raise ReportError("context_meta.parquet differs from its context_info.json")
    cm = read_keys(d / "context" / "context_meta.parquet", ("store", "store_chip_id", "role", "date"))
    ctx = attach_chip_keys(cm, chips, store_col="store", id_col="store_chip_id")
    cidx = np.load(d / "features.npz", allow_pickle=False)["cidx"]
    if cidx.shape[0] != len(dev):
        raise ReportError("features.npz cidx rows differ from the table rows")
    used = np.unique(cidx[cidx >= 0])
    man = json.loads((paths.MANIFESTS / SSL_MANIFEST).read_text())
    ids = [x for x in (paths.RUNS_ROOT / "orbit" / "ssl" / SSL_LIST).read_text().split("\n") if x]
    if hashlib.sha256("\n".join(ids).encode()).hexdigest() != man["included_chip_ids_sha256"]:
        raise ReportError(f"{SSL_LIST} differs from {SSL_MANIFEST}'s included_chip_ids_sha256")
    if len(ids) != man["n_chips_included"]:
        raise ReportError(f"{SSL_LIST}: {len(ids)} chips, manifest {man['n_chips_included']}")
    st = pd.DataFrame([x.split("/", 1) for x in ids], columns=["store", "store_chip_id"])
    ssl = attach_chip_keys(st, chips, store_col="store", id_col="store_chip_id")
    rec = {"dev_v5m_table_sha256": sha_file(d / "table.parquet"),
           "context_meta_sha256": cinfo["sha256"]["context_meta.parquet"], "n_context_cache_chips": int(len(cm)),
           "n_context_chips_referenced_by_rows": int(len(used)),
           "context_chips_without_index_row": int(ctx["item_id"].isna().sum()),
           "ssl_manifest": SSL_MANIFEST, "ssl_included_chip_ids_sha256": man["included_chip_ids_sha256"],
           "n_ssl_chips": len(ids), "ssl_chips_without_index_row": int(ssl["item_id"].isna().sum()),
           "dev_rows_without_relative_orbit": int(dev["relative_orbit"].isna().sum())}
    return {"dev": dev, "context": ctx, "context_used": ctx.iloc[used].reset_index(drop=True), "ssl": ssl}, rec


# ------------------------------------------------------------------------------------------------ scene rule
def target_masks(df: pd.DataFrame, source=None) -> dict:
    """Rows whose keys name each target (the lock's rule): AquaCorr count column > 0 or WQP sample target name."""
    out = {}
    for t in TARGETS:
        m = (df[f"n_{t}"].fillna(0).to_numpy(float) > 0) | df[f"w_{t}"].astype(bool).to_numpy()
        if source is not None:
            m &= (df["source"].astype(str) == source).to_numpy()
        out[t] = m
    return out


def scene_rule(ts: pd.DataFrame, parts: dict, kind: str, dev_mask_override=None) -> tuple[str, dict, np.ndarray]:
    dev = parts["dev"]
    if dev_mask_override is not None:
        dev = dev.assign(buffer_excluded=~dev_mask_override, protected=False)
    ref, ref_rec = TC.reference_set_r6(dev, parts["context"], parts["ssl"], kind=kind)
    keys = TC.keys_of(ts, kind)
    decision, rec = TC.disjoint_by_target(keys, ts["block"].to_numpy(), target_masks(ts), ref)
    flag, _ = TC.scene_disjoint(keys, ref)
    return decision, {"reference_set": ref_rec, **rec}, flag


# ------------------------------------------------------------------------------------------------ survival
def val_cell_masks(keys: pd.DataFrame) -> dict:
    """Validation cells by stratum: val role x not buffer-excluded x the archive window x the water type."""
    day = pd.to_datetime(keys["date"])
    base = ((keys["role"].astype(str) == "val").to_numpy() & ~keys["buffer_excluded"].to_numpy(bool)
            & (day >= pd.Timestamp(WINDOW[0])).to_numpy() & (day <= pd.Timestamp(WINDOW[1])).to_numpy())
    lake = keys["in_lake"].to_numpy(bool)
    small = lake & (pd.to_numeric(keys["lake_area_km2"], errors="coerce").to_numpy(float) < SMALL_LAKE_KM2)
    return {"all": base & lake, "small_lake": base & small, "nonlake": base & ~lake}


def survival(vk: pd.DataFrame, labels: pd.DataFrame) -> dict:
    """Per target: the rows-by-source rates and the pooled block and water-body rates of one validation cell.
    ``vk``: the cell's candidate key rows (with row ids); ``labels``: dev_v5m val rows with labels."""
    lab = labels.drop_duplicates("row_id").set_index("row_id")
    out = {}
    for t in TARGETS:
        named = target_masks(vk)[t]
        y = pd.to_numeric(vk["row_id"].map(lab[t]), errors="coerce").to_numpy(float)
        surv = named & np.isfinite(y)
        rec = {"by_source": {}}
        for s in SOURCES:
            ms = (vk["source"].astype(str) == s).to_numpy()
            n_named, n_surv = int((named & ms).sum()), int((surv & ms).sum())
            rec["by_source"][s] = {"n_key_named": n_named, "n_labelled": n_surv,
                                   "rate": (n_surv / n_named) if n_named else None}
        for unit, col in (("blocks", "block"), ("waterbodies", "waterbody")):
            u_named = set(vk.loc[named, col].astype(str))
            u_surv = set(vk.loc[surv, col].astype(str))
            rec[unit] = {"n_key_named": len(u_named), "n_with_labelled_row": len(u_surv),
                         "rate": (len(u_surv) / len(u_named)) if u_named else None}
        # checks: labelled val rows outside the key-named candidates (not counted in the numerator)
        in_cell = lab.index.isin(vk["row_id"])
        fin = np.isfinite(pd.to_numeric(lab[t], errors="coerce").to_numpy(float))
        rec["n_labelled_in_cell_rows_not_key_named"] = int(np.isfinite(y[~named]).sum())
        rec["n_labelled_val_rows_matched_to_cell"] = int((fin & in_cell).sum())
        out[t] = rec
    return out


def binding_rates(surv: dict, stratum: str) -> dict:
    """Rate used for a stratum: the smaller of the val in-lake rate and the stratum's own val rate (a missing rate
    falls back to the other; both missing -> 0, flagged)."""
    out = {}
    for t in TARGETS:
        r = {"by_source": {}, "flags": []}
        for s in SOURCES:
            cands = [surv[x][t]["by_source"][s]["rate"] for x in ("all", stratum)]
            vals = [c for c in cands if c is not None]
            r["by_source"][s] = min(vals) if vals else 0.0
            if not vals:
                r["flags"].append(f"{s}: no validation candidate row, rate set to 0")
        for unit in ("blocks", "waterbodies"):
            vals = [surv[x][t][unit]["rate"] for x in ("all", stratum) if surv[x][t][unit]["rate"] is not None]
            r[unit] = min(vals) if vals else 0.0
        out[t] = r
    return out


def shrink(g: pd.DataFrame, rates: dict) -> dict:
    """Upper bound, AquaCorr-only and shrunk binding counts of a Test-S subset ``g`` (key rows) per target."""
    out = {}
    masks = target_masks(g)
    for t in TARGETS:
        m = masks[t]
        src = g["source"].astype(str).to_numpy()
        n_src = {s: int((m & (src == s)).sum()) for s in SOURCES}
        r = rates[t]["by_source"]
        exp_rows = sum(n_src[s] * r[s] for s in SOURCES)
        row_p = np.where(src == "aquacorr", r["aquacorr"], r["wqp"])
        rec = {"upper_bound": {"n": int(m.sum()), "n_waterbodies": int(g.loc[m, "waterbody"].nunique()),
                               "n_blocks": int(g.loc[m, "block"].nunique()), "by_source_rows": n_src},
               "aquacorr_only": {}, "rates": {"rows_by_source": r, "blocks": rates[t]["blocks"],
                                              "waterbodies": rates[t]["waterbodies"]},
               "flags": list(rates[t]["flags"])}
        maq = m & (src == "aquacorr")
        rec["aquacorr_only"] = {"n": int(maq.sum()), "n_waterbodies": int(g.loc[maq, "waterbody"].nunique()),
                                "n_blocks": int(g.loc[maq, "block"].nunique()),
                                "n_shrunk": int(math.floor(maq.sum() * r["aquacorr"] + 1e-9))}
        units = {}
        for unit, col, key in (("blocks", "block", "n_blocks"), ("waterbodies", "waterbody", "n_waterbodies")):
            ub = rec["upper_bound"][key]
            a = math.floor(ub * rates[t][unit] + 1e-9)
            q = pd.Series(1.0 - row_p[m]).groupby(g.loc[m, col].astype(str).to_numpy()).prod()
            b_exp = float((1.0 - q).sum())
            units[unit] = {"A_unit_rate": int(a), "B_expected_independent": b_exp,
                           "binding": int(min(a, math.floor(b_exp + 1e-9)))}
        rec["shrunk_binding"] = {"n": int(math.floor(exp_rows + 1e-9)), "n_expected": float(exp_rows),
                                 "n_waterbodies": units["waterbodies"]["binding"],
                                 "n_blocks": units["blocks"]["binding"], "unit_rules": units}
        out[t] = rec
    return out


# ------------------------------------------------------------------------------------------------ context, censoring
def context_shares(labels: pd.DataFrame, dev_ids: np.ndarray, cidx: np.ndarray, cell_ids: set) -> dict:
    """Share of the val cell's labelled rows per target with 0, 1-5 and 6 context dates (dev_v5m ``cidx``)."""
    n_ctx = pd.Series((cidx >= 0).sum(1), index=pd.Index(dev_ids.astype(str)))
    n_ctx = n_ctx[~n_ctx.index.duplicated()]
    lab = labels[labels["row_id"].astype(str).isin(cell_ids)].drop_duplicates("row_id")
    out = {}
    for t in TARGETS:
        ids = lab.loc[np.isfinite(pd.to_numeric(lab[t], errors="coerce").to_numpy(float)), "row_id"].astype(str)
        k = n_ctx.reindex(ids).to_numpy()
        if np.isnan(k.astype(float)).any():
            raise ReportError("a labelled val row has no context index")
        n = len(k)
        out[t] = {"n_val_rows": int(n), "share": {"0": float((k == 0).mean()) if n else None,
                                                    "1-5": float(((k >= 1) & (k <= 5)).mean()) if n else None,
                                                    "6": float((k == 6).mean()) if n else None}}
    return out


def censored_val(labels: pd.DataFrame, cell_ids: set) -> dict:
    lab = labels[labels["row_id"].astype(str).isin(cell_ids)].drop_duplicates("row_id")
    out = {}
    for t in TRACK_N:
        c = f"{t}_cens"
        if t not in lab.columns or c not in lab.columns:
            out[t] = None
            continue
        cens = lab[c].fillna(False).astype(bool).to_numpy()            # a censored row carries no value
        quant = np.isfinite(pd.to_numeric(lab[t], errors="coerce").to_numpy(float)) & ~cens
        n = int(quant.sum() + cens.sum())
        out[t] = {"n_val_rows_quantified": int(quant.sum()), "n_val_rows_left_censored": int(cens.sum()),
                  "share_left_censored": float(cens.sum() / n) if n else None}
    return out


# ------------------------------------------------------------------------------------------------ assemble
def strata_subsets(ts_lake: pd.DataFrame, ts_non: pd.DataFrame) -> dict:
    small = pd.to_numeric(ts_lake["lake_area_km2"], errors="coerce").to_numpy(float) < SMALL_LAKE_KM2
    return {"all": ts_lake, "small_lake": ts_lake[small], "nonlake": ts_non}


def check_lock_counts(ts: pd.DataFrame, lock_counts: dict, cell: str) -> None:
    """The rebuilt key rows must give the lock's own per-target counts exactly."""
    def c(g):
        return {"n_rows": int(len(g)), "n_waterbodies": int(g["waterbody"].nunique()),
                "n_role_blocks": int(g["block"].nunique())}
    aq = ts[ts["source"] == "aquacorr"]
    got = {"any": c(ts),
           "aquacorr_by_target_count_columns": {t: c(aq[aq[f"n_{t}"] > 0]) for t in TARGETS},
           "wqp_by_target_sample_names": {t: c(ts[ts[f"w_{t}"].astype(bool)]) for t in TARGETS},
           "by_target_upper_bound": {t: c(ts[target_masks(ts)[t]]) for t in TARGETS},
           "small_lake_lt1km2": c(ts[pd.to_numeric(ts["lake_area_km2"], errors="coerce") < SMALL_LAKE_KM2])}
    for k, v in got.items():
        if lock_counts[k] != v:
            raise ReportError(f"{cell} {k}: rebuilt counts {v} differ from the lock {lock_counts[k]}")


def report(keys: pd.DataFrame, lock_rec: dict, lock_ids: dict, parts: dict, parts_rec: dict, labels: pd.DataFrame,
           dev_ids: np.ndarray, cidx: np.ndarray, lock_check: dict | None = None) -> dict:
    """The split report (counts only) from the key table, the lock and the validation labels."""
    check_key_columns(keys.columns, "key table", allowed=EXTRA_KEY_COLUMNS | set(KEY_TABLE_COLS))
    from_lock = {}
    cand = keys[keys["cell_s"] != ""]
    for k, cell in (("lake", "testxarchive_lake"), ("nonlake", "testxarchive_nonlake")):
        ids = sorted(cand.loc[cand["cell_s"] == cell, "row_id"].astype(str))
        sha = hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest() if ids else hashlib.sha256(b"").hexdigest()
        want = lock_rec.get("candidate_ids_sha256", {}).get(k)
        if want is not None and sha != want:
            raise ReportError(f"rebuilt {cell} candidate ids (sha {sha[:12]}) differ from the lock ({want[:12]})")
        missing = lock_ids[k] - set(ids)
        if missing:
            raise ReportError(f"{len(missing)} locked {cell} ids are not among the rebuilt candidates")
        from_lock[k] = cand[(cand["cell_s"] == cell) & cand["row_id"].astype(str).isin(lock_ids[k])]
        if len(from_lock[k]) != len(lock_ids[k]):
            raise ReportError(f"{cell}: {len(from_lock[k])} rows for {len(lock_ids[k])} locked ids")
        if "counts" in lock_rec:
            check_lock_counts(from_lock[k], lock_rec["counts"][k], cell)
    ts = from_lock["lake"]
    ts = attach_chip_keys(ts, parts["chips"], keep_own=True)
    tsn = attach_chip_keys(from_lock["nonlake"], parts["chips"], keep_own=True)

    # §1.6 / R-6 (binding) and R-9c (no role)
    decision, scene_rec, flag = scene_rule(ts, parts, "scene")
    _, orbit_rec, flag_r9c = scene_rule(ts, parts, "orbit")
    alt = {}
    d_ctx, r_ctx, _ = scene_rule(ts, {**parts, "context": parts["context_used"]}, "scene")
    alt["context_chips_referenced_by_rows_only"] = {"decision": d_ctx, "decision_counts": r_ctx["decision_counts"]}
    dev_all = np.ones(len(parts["dev"]), bool)
    d_buf, r_buf, _ = scene_rule(ts, parts, "scene", dev_mask_override=dev_all & ~parts["dev"]["protected"]
                                 .to_numpy(bool))
    alt["buffer_excluded_dev_rows_added"] = {"decision": d_buf, "decision_counts": r_buf["decision_counts"]}
    flagn, _ = TC.scene_disjoint(TC.keys_of(tsn, "scene"),
                                 TC.reference_set_r6(parts["dev"], parts["context"], parts["ssl"], "scene")[0])
    flagn_r9c, _ = TC.scene_disjoint(TC.keys_of(tsn, "orbit"),
                                     TC.reference_set_r6(parts["dev"], parts["context"], parts["ssl"], "orbit")[0])
    flags = scene_flags(ts, tsn, flag, flag_r9c, flagn, flagn_r9c, lock_ids)

    # survival rates on the validation cells
    vm = val_cell_masks(keys)
    surv = {s: survival(keys[vm[s]].reset_index(drop=True), labels) for s in STRATA}
    dev_val_ids = set(labels["row_id"].astype(str))
    cand_ids = set(keys["row_id"].astype(str))
    coverage = {"n_dev_v5m_val_rows": len(dev_val_ids),
                "n_dev_v5m_val_rows_not_among_rebuilt_key_rows": len(dev_val_ids - cand_ids)}

    # shrunk counts per stratum and subset
    subsets_all = strata_subsets(ts, tsn)
    dj = {"all": flag, "small_lake": flag[(pd.to_numeric(ts["lake_area_km2"], errors="coerce").to_numpy(float)
                                           < SMALL_LAKE_KM2)], "nonlake": flagn}
    counts = {}
    for s in STRATA:
        rates = binding_rates(surv, s)
        g = subsets_all[s].reset_index(drop=True)
        counts[s] = {"all_rows": shrink(g, rates), "scene_disjoint": shrink(g[dj[s]].reset_index(drop=True), rates)}
    sub = "scene_disjoint" if decision == "scene_disjoint" else "all_rows"
    primary_counts = {s: {t: {k: counts[s][sub][t]["shrunk_binding"][k] for k in ("n", "n_waterbodies", "n_blocks")}
                          for t in TARGETS} for s in ("all", "small_lake")}

    # context availability (estimated from validation shares) and censoring
    ctx = {}
    for s in ("all", "small_lake"):
        shares = context_shares(labels, dev_ids, cidx, set(keys.loc[vm[s], "row_id"].astype(str)))
        ctx[s] = {t: {**shares[t], "estimated_test_s_rows": {
            b: (None if shares[t]["share"][b] is None else
                int(round(shares[t]["share"][b] * primary_counts[s][t]["n"]))) for b in CTX_BINS}} for t in TARGETS}

    return {
        "name": "orbit_split_report_dev_v5m",
        "created": _dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "counts_only": True,
        "test_s_value_columns_read": [],
        "lock": lock_check,
        "reference_set_inputs": parts_rec,
        "scene_rule_section_1_6": {
            "rule": "R-6 reference set; scene key (MGRS tile, sensing date) from the STAC item id; per-target cell = "
                    "locked testxarchive_lake rows whose keys name the target (AquaCorr count column > 0 or WQP "
                    "sample target name); scene-disjoint subset primary iff it keeps >= 60 % of the rows AND >= "
                    "80 % of the role blocks of the chl-a cell; decided from keys only",
            **scene_rec},
        "r9c_sensing_date_relative_orbit": {"role": "none (R-9c): reported, no role in the rule; the look reports "
                                                    "the subset as an added sensitivity", **orbit_rec},
        "alternative_reference_sets_no_role": alt,
        "test_s_primary_cell": decision,
        "validation_survival": {"cells": {s: f"val role x not buffer x {WINDOW[0]}..{WINDOW[1]} x {s}"
                                          for s in STRATA},
                                "rates": surv, "coverage": coverage,
                                "turbidity": "final label = dev_v5m `turbidity` (NTU class: NTU family + "
                                             "AquaCorr-unspecified; FNU and mixed moved out), O11/O33"},
        "test_s_counts": counts,
        "test_s_primary_counts": primary_counts,
        "test_s_primary_counts_basis": f"shrunk binding counts of the {sub} subset (rule b, lead ruling 2026-12-14)",
        "censored_rows": {"base_targets": "dev_v5m carries no censoring flag for chla, secchi, tss or turbidity: no "
                                          "censored-row count arises for H1-S, H2-S or the small-lake stratum",
                          "track_n": "reported after the claim (no keys-only Test-S count exists for TP, TN, DOC; "
                                     "Track N has no SENTINEL claim, O30 F7/F8)",
                          "track_n_validation_share_for_information": censored_val(
                              labels, set(keys.loc[vm["all"], "row_id"].astype(str)))},
        "context_availability": {"method": "ESTIMATED: share of the val cell's labelled rows with 0, 1-5, 6 context "
                                           "dates (dev_v5m features.npz cidx) x the binding row count; nothing is "
                                           "counted on Test-S",
                                 "strata": ctx},
        "track_n_counts": "not computed: the lock holds no Track N key rule, and orbitv2_power.py needs no Track N "
                          "count when run with --no-track-n-arm (A1 failed its kill criterion, O30 F7/F8)",
        "columns_read": dict(sorted(COLUMNS_READ.items())),
        "scene_flags": {"file": FLAGS_REL, "columns": list(FLAG_COLS), "n_rows": int(len(flags)),
                        "n_scene_disjoint": {c: int(g["scene_disjoint"].sum()) for c, g in flags.groupby("cell")},
                        "n_scene_disjoint_r9c": {c: int(g["scene_disjoint_r9c"].sum())
                                                 for c, g in flags.groupby("cell")},
                        "sha256": flags_sha256(flags)},
        "_flags": flags,
    }


def scene_flags(ts, tsn, flag, flag_r9c, flagn, flagn_r9c, lock_ids: dict) -> pd.DataFrame:
    """One row per locked Test-S id: its §1.6 / R-6 scene flag and its R-9c flag (keys only), sorted by row id.
    Every locked id of both cells appears exactly once."""
    parts = []
    for g, f, f9, cell, k in ((ts, flag, flag_r9c, "testxarchive_lake", "lake"),
                              (tsn, flagn, flagn_r9c, "testxarchive_nonlake", "nonlake")):
        f, f9 = np.asarray(f, bool), np.asarray(f9, bool)
        if len(f) != len(g) or len(f9) != len(g):
            raise ReportError(f"{cell}: flag length differs from the locked rows")
        d = pd.DataFrame({"row_id": g["row_id"].astype(str).to_numpy(), "cell": cell, "scene_disjoint": f,
                          "scene_disjoint_r9c": f9})
        if set(d["row_id"]) != set(lock_ids[k]) or d["row_id"].duplicated().any():
            raise ReportError(f"{cell}: the flag rows are not exactly the locked ids")
        parts.append(d)
    return pd.concat(parts, ignore_index=True).sort_values("row_id", kind="stable").reset_index(drop=True)


def flags_text(flags: pd.DataFrame) -> str:
    return flags[list(FLAG_COLS)].astype({"scene_disjoint": int, "scene_disjoint_r9c": int}).to_csv(
        index=False, lineterminator="\n")


def flags_sha256(flags: pd.DataFrame) -> str:
    return hashlib.sha256(flags_text(flags).encode()).hexdigest()


def write_report(rec: dict, out: Path) -> Path:
    fd = os.open(out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True, default=str) + "\n")
    return out


def _under(p: Path, root: Path) -> bool:
    try:
        p.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write", action="store_true", help=f"write {OUT_REL} (once; the lead's call)")
    ap.add_argument("--keys-cache", default=None, help="dry runs only: a scratch parquet for the rebuilt key table")
    ap.add_argument("--registry", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    out = REPO / OUT_REL
    if a.write and (out.exists() or (REPO / FLAGS_REL).exists()):
        raise ReportError(f"{out} or {FLAGS_REL} exists: the split report is written once")
    cache = Path(a.keys_cache) if a.keys_cache else None
    if cache is not None:
        if a.write:
            raise ReportError("--keys-cache is for dry runs only; --write rebuilds every key")
        if _under(cache, REPO / "docs") or _under(cache, paths.RUNS_ROOT):
            raise ReportError("--keys-cache must not lie under docs/ or the runs root")
    LS = load_lock_module()
    lock_check, lock_rec = verify_lock(LS, a.registry)
    lock_ids = read_lock_ids()
    if cache is not None and cache.exists():
        keys = pd.read_parquet(cache, columns=list(KEY_TABLE_COLS))
        check_key_columns(keys.columns, str(cache), allowed=EXTRA_KEY_COLUMNS | set(KEY_TABLE_COLS))
        log(f"[split-report] key table from {cache} ({len(keys)} rows)")
    else:
        keys = build_key_rows(LS)
        if cache is not None:
            keys.to_parquet(cache, index=False)
    chips = pd.concat([chip_key_table(s) for s in SOURCES], ignore_index=True)
    parts, parts_rec = reference_parts(chips)
    parts["chips"] = chips
    labels = read_val_labels(paths.RUNS_ROOT / "orbit" / "cache" / DEV_VERSION / "table.parquet")
    d = paths.RUNS_ROOT / "orbit" / "cache" / DEV_VERSION
    dev_ids = read_keys(d / "table.parquet", ("row_id",))["row_id"].to_numpy()
    cidx = np.load(d / "features.npz", allow_pickle=False)["cidx"]
    rec = report(keys, lock_rec, lock_ids, parts, parts_rec, labels, dev_ids, cidx, lock_check)
    flags = rec.pop("_flags")
    for name, cols in LS.COLUMNS_READ.items():
        rec["columns_read"][f"[lock reader] {name}"] = cols
    rec["mode"] = "write" if a.write else "dry_run"
    rec["script_sha256"] = sha_file(Path(__file__).resolve())
    rec["testcells_sha256"] = sha_file(REPO / "sentinel/models/orbit_v2/testcells.py")
    text = json.dumps(rec, indent=1, sort_keys=True, default=str)
    if a.write:
        fo = REPO / FLAGS_REL
        if fo.exists():
            raise ReportError(f"{fo} exists: the scene flags are written once")
        fd = os.open(fo, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
        with os.fdopen(fd, "w") as fh:
            fh.write(flags_text(flags))
        if sha_file(fo) != rec["scene_flags"]["sha256"]:
            raise ReportError(f"{fo}: written file's sha256 differs from the recorded one")
        write_report(rec, out)
        log(f"[split-report] wrote {fo} (sha256 {rec['scene_flags']['sha256']}) and {out}")
    else:
        print(text)
        log(f"[split-report] dry run: nothing written ({OUT_REL} needs --write)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
