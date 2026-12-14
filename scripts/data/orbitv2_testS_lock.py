#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Lock of the M2 Test-S block: frozen row-id lists of ``testxarchive_lake`` (the claim cell) and
``testxarchive_nonlake`` (the descriptive companion), with their sha256, written before the M2S freeze candidate
(round-3 lead rulings 07, O30: "A Test-S id-list lock, keys only, like Test-L's, is built and pinned before the
candidate"). The structure follows ``scripts/data/orbitv3_testL_lock.py``.

**Keys only.** Every table is read through :func:`read_keys`, which takes an explicit column list and refuses any
column that is not in :data:`KEY_COLUMNS` or that looks like a label, a measured value or a prediction
(:func:`label_like`). Columns read: ids, site, coordinates, dates, sensor / platform, item id, chip and image-QC
fields, split columns of the development table, AquaCorr's per-target same-day *count* columns
``*_n_same_day`` (as the stamped Test-L lock), the WQP sample ``target`` NAME (which target a sample is of, never its
value; allowed by the lead, as the 2026-11-10 key-count script) and GLORIA's id, coordinates, time and QC flag. The
one exception to the reader is the GLORIA label-presence indicator of exclusion 3 (train-role pretraining samples
only; reduced to booleans in arrow memory). No label value and no prediction of any Test-S or other protected row is
read, and no label value of any row is kept or written. The shared lake-assignment cache is read and never written.
``sentinel.models.orbit.data.build_table`` and every loader that needs a look claim are never called.

**Definition** (arch-v2 amendment §1.1, stamped; protocol §2.1, §2.2), as coded here:
- chip rows of every source, built with the key logic of ``data.aquacorr_rows`` (AquaCorr S2 chip requests with an
  ``ok`` chip) and of ``data.wqp_rows`` (WQP point-dates of every matchup set in ``data.WQP_MATCHUP_SETS`` that have
  a JRC-water sample and a same-day, chip-ok matchup; the point-date's chip is the matchup with the most centre
  water pixels, ties to the lowest ``request_key``);
- that pass ``data.image_qc``;
- after the AquaCorr step of ``data.dedupe`` (rows within 20 m on the same date and platform are one row: the
  representative with the most centre water pixels, ties to the lowest ``row_src_id``);
- whose frozen split-v3 assignment (``split.assign``) is role ``test``, not ``buffer_excluded``, with in-situ date
  2015-06-23..2023-12-31 inclusive: the cell rule ``orbit_v2.looks.test_s_cell`` (``in_lake`` -> lake cell, else the
  non-lake companion).

**Exclusions** (keys only; a row leaves both cells; each rule is counted per cell and source):
1. **C-1 / R-1** (M7 keys list, ``m7keys.load_list``: sha256 ``4786aa12…``, 110 rows): rule (i) the row's M2 water
   body equals ``m2_waterbody`` and its chip's UTC sensing date is within 1 day of ``s2_sensing_date``, or rule (ii)
   its site id and sample date equal ``site_id`` and ``sample_date`` (``m7keys.match``). Strictest reading: an
   AquaCorr merged row is tested with every member row's keys, a WQP point-date with every site id of its JRC-water
   samples.
2. **O2** (round-3 amendment §5 item 4, lead ruling O2): a ``dev_v5m`` fit-cell or inner-cell row (fit scheme
   ``base``, ``features.fit_and_inner``) lies within 100 m on the same in-situ date (any member of an AquaCorr
   merged row).
3. **O2, GLORIA** (lead answer of 2026-12-09 to the open questions; a **conservative guard**, not a leakage
   requirement: neither v1 nor A0 saw GLORIA, because A0's base block sets ``pretrain.enabled=false`` and v1's
   selected configuration ``satwq_v5_noaug_ssl3`` is SSL-only with GLORIA pretraining off; it applies equally to
   every model, so it favours none): a **labelled** GLORIA pretraining sample lies within 100 m on the same date
   (GLORIA's UTC sample date). The pretraining rows are selected as ``data.gloria_rows`` selects them, from keys: not
   ``any_qc_flag``, finite coordinates, split-v3 role ``train``, not buffer-excluded, not an inner block, sample
   year <= 2021. "Labelled" (``data.gloria_rows``: at least one of Chla, TSS, Turbidity, Secchi_depth present) can
   only be told from the presence of a value, so it is a **non-null indicator** (:func:`gloria_label_presence`):
   for those candidate ids only, the four target columns are read into arrow memory, reduced to one boolean per
   sample (not null and not NaN) and released; no value enters a pandas frame, a record or an output. A sample
   whose only values lie outside protocol §2.1's ranges counts as labelled (a superset: the stricter guard).
   Counted separately from rule 2. SSL pixels and dev_v6a are not in the reference.

**Not decided here** (each needs values; the M2S loader applies them mechanically and counts them):
- the protocol §2.1 WQP preference (an AquaCorr row whose 100 m same-date component holds a WQP row is dropped)
  depends on which WQP rows carry a label; locked AquaCorr rows whose component holds a WQP chip row of any role are
  flagged and counted (``wqp_preference_possible``), never excluded;
- the WQP surface rule, unit factors and finite values; the per-target label rules and valid ranges; the dev_v5m
  added-row rules; the §1.6 / R-6 scene-disjointness decision.
So the lock is a superset of the rows the loader can produce: a locked id that yields no labelled row is counted,
never imputed (as Test-L).

**Row ids** are ``data.build_table``'s: ``sha1("<source>|<row_src_id>|<chip_id>").hexdigest()[:16]``, with
``row_src_id`` = ``str(matchup_id)`` (AquaCorr; the representative of a merged row) or ``<point_key>|<YYYY-MM-DD>``
(WQP), and the chip id of the chip index.

**Pins** (verified before any table is read; a difference refuses the run): the stamped texts of
:data:`PINNED_DOCS`; the v1 ``FREEZE_orbit.json`` (:data:`FREEZE_V1_SHA256`) and its content pins of every data
folder this script reads (:data:`FREEZE_PINS`: the AquaCorr tables, both chip stores, the WQP matchup tables, the
lake cache, HydroLAKES and its manifest), re-computed with ``orbit_v2.looks.pin``; the dev_v5m table
(:data:`DEV_V5M_TABLE_SHA256`, also as recorded in its ``info.json``); GLORIA's sample table
(:data:`GLORIA_SHA256`: no FREEZE data pin covers it, only ``gloria/srf_info.parquet``); the M7 list (``m7keys``);
the split file (``split.verify_split_file``).

**Refusals:** an output file exists; the M2S freeze candidate or freeze exists (the lock precedes them); the
registry holds a row of the M2S look; with ``--register``, a lock row already exists or the output folder is not
``docs/preregistration``; a pin differs; the dev_v5m table holds a protected row or split columns that differ from
the frozen rule; the AquaCorr merge differs from ``data.dedupe``; a Test-S WQP row comes from a matchup set other
than the 2015-2023 build (R-9b); a WQP point-date's sample coordinates disagree on the cell; a row in the window has
no finite coordinates; a chip sensing time cannot be read (G-02); a row-id collision; no lake-cell row.

Outputs (``--out-dir``, default ``docs/preregistration``; names carry ``--tag``, default today, YYYYMMDD), each
written once (O_EXCL, mode 0444):
- ``orbit_testS_ids_<tag>.txt``: sorted row ids of ``testxarchive_lake`` after the exclusions, one per line;
- ``orbit_testS_nonlake_ids_<tag>.txt``: the same for ``testxarchive_nonlake``;
- ``orbit_testS_lock_<tag>.json``: definition, rules, pins, the sha256 of every input, the columns read, stage and
  exclusion counts, per-cell counts (rows, water bodies, role blocks; per target for AquaCorr rows from the count
  columns), the sha256 of both id files and of the sorted candidate and excluded id sets (no excluded id is
  written);
- with ``--register`` only (the lead enables it after the review): one registry row ``orbit_round3/testS_lock``,
  written from this file inside ``TrainingRun``.

    python -B scripts/data/orbitv2_testS_lock.py --pins-only           # preconditions and pins; reads no table
    python -B scripts/data/orbitv2_testS_lock.py [--tag YYYYMMDD] [--register]
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import inspect
import json
import os
import re
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "4"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.core.registry import read_registry  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402
from sentinel.data import chips as C  # noqa: E402
from sentinel.data.sources import hydrolakes as H  # noqa: E402
from sentinel.models.orbit import data as D  # noqa: E402
from sentinel.models.orbit import features as F1  # noqa: E402
from sentinel.models.orbit import split as SP  # noqa: E402
from sentinel.models.orbit_v2 import devm as DM  # noqa: E402
from sentinel.models.orbit_v2 import looks as LK  # noqa: E402
from sentinel.models.orbit_v2 import m7keys as M7  # noqa: E402

WORKSTREAM = "M2-orbit"
EXPERIMENT = "orbit_round3/testS_lock"
MODEL = "testS_lock"
PLAN_REF = ("docs/preregistration/orbit_round3_lead_rulings_07.md O30; orbit_arch_v2_amendment.md §1.1; "
            "orbit_arch_v2_lead_rulings.md R-1 / C-1; orbit_round3_amendment.md §5 item 4 (lead ruling O2)")
OUT_DIR_REL = "docs/preregistration"
OUT_NAMES = {"lake": "orbit_testS_ids_{tag}.txt", "nonlake": "orbit_testS_nonlake_ids_{tag}.txt",
             "lock": "orbit_testS_lock_{tag}.json"}
TAG_RE = re.compile(r"20\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])")
CELL_OF = {"lake": LK.CELL_LAKE, "nonlake": LK.CELL_NONLAKE}
DATE_MIN, DATE_MAX = pd.Timestamp(LK.ARCHIVE_DATE_MIN), pd.Timestamp(LK.ARCHIVE_DATE_MAX)
FIT_SCHEME = "base"            # lead rulings 02 (b); configs/orbit_v2/a0.yaml base.fit_scheme; clarification 01 K-2
RADIUS_M = 100.0               # O2: "within 100 m on the same date"
_DEDUPE = inspect.signature(D.dedupe).parameters
AQ_MERGE_M = float(_DEDUPE["radius_aq_m"].default)       # 20 m: protocol §2.1, data.dedupe step (1)
WQP_PREF_M = float(_DEDUPE["radius_wqp_m"].default)      # 100 m: protocol §2.1, data.dedupe step (2)
TEST_S_WQP_SET = "s2_wqp_matchups_hist"                   # R-9b: the 2015-2023 build as launched 2026-11-09
M2S_CANDIDATE, M2S_FREEZE = LK.CANDIDATE_FILE, LK.FREEZE_FILE
M2S_EXPERIMENT_PREFIX = LK.LOOK_EXPERIMENT["M2S/test"].split("{")[0]          # "orbit_TEST_S_"

# ------------------------------------------------------------------------------------------------ pins
# sha256 of the stamped texts this definition comes from. Stamp rows: 51a841e48437 (protocol, arch-v2 amendment and
# its rulings); 50b4ded1e96d (round-3 amendment and orbit_round3_lead_rulings.md, 9e17…); 22141bfb0b65 (rulings 07,
# 3fa6…). The split file is pinned by the v1 FREEZE's split_sha256 and split.verify_split_file.
PINNED_DOCS = {
    "docs/preregistration/orbit_protocol.md": "70225c353a4db429750571f713cb6caefd5fe6a386cf44b12992deb72346c556",
    "docs/preregistration/orbit_split_v3.json": "ffe288f2fafecada964fc8125dcd35ddd9b332d3a04f782d0298e01f097a5e32",
    "docs/preregistration/orbit_arch_v2_amendment.md":
        "5001373da42652926c6ea4a84028ac46628aa0e6d8b6e99380244417aeb8df8a",
    "docs/preregistration/orbit_arch_v2_lead_rulings.md":
        "0a554541e465cc5dd5e778049a8a2d74d7bff1fa8bc14d0e90d88f6457b81761",
    "docs/preregistration/orbit_round3_amendment.md":
        "9d36c1151abed68ece13ebcc2d0b38376256acebf5f69adafa09e85f0e550bf2",
    "docs/preregistration/orbit_round3_lead_rulings.md":
        "9e177906528e3a9daf696869070cf819daf61a4fd3d82302f03529d0cc03c9a3",
    "docs/preregistration/orbit_round3_lead_rulings_07.md":
        "3fa6a57bdcefb22b19c984c32e1a9f30757b4240237ba72689b40e2bb121e458",
}
# the lead-written v1 FREEZE: its content pins fix the data state of every folder this script reads
FREEZE_V1_REL = "docs/preregistration/FREEZE_orbit.json"
FREEZE_V1_SHA256 = "81ccfa2ac6518873993a37c7f435a14316ebd40b50e47ef7f4f04ddecc897347"
FREEZE_PINS = ("aquacorr_tables", "chips_aquacorr", "chips_wqp", "wqp_matchups", "lake_cache", "hydrolakes_manifest",
               "hydrolakes")
DEV_VERSION = DM.VERSION                                                           # dev_v5m (build d7bab2a30ee1)
DEV_V5M_TABLE_SHA256 = "12d687efc948b522f669e2d7b6384e08263aaf00ebf68574d8dbb30d40548512"   # its info.json
GLORIA_REL = "gloria/gloria_samples.parquet"        # under PROCESSED; read by data.gloria_rows
GLORIA_SHA256 = "42f5e82c13d0d56cb556bc6f2e15573887fd47ce064309a9bf59e8fea2983e97"   # 2026-12-09, 7,572 samples
GLORIA_KEY_COLS = ("GLORIA_ID", "Latitude", "Longitude", "time_utc", "any_qc_flag")
GLORIA_TARGET_COLS = tuple(D.GLORIA_TARGETS.values())          # Chla, TSS, Turbidity, Secchi_depth: presence only
CODE_FILES = ("sentinel/models/orbit/data.py", "sentinel/models/orbit/split.py", "sentinel/models/orbit/features.py",
              "sentinel/models/orbit/testlook.py", "sentinel/data/chips.py", "sentinel/data/sources/hydrolakes.py",
              "sentinel/models/orbit_v2/looks.py", "sentinel/models/orbit_v2/m7keys.py",
              "sentinel/models/orbit_v2/devm.py")

# ------------------------------------------------------------------------------------------------ columns
AQ_COUNT_COLS = {"chla": "chla_n_same_day", "secchi": "sdd_n_same_day", "tss": "tss_n_same_day",
                 "turbidity": "turbidity_n_same_day"}            # counts, as orbitv3_testL_lock.py
AQ_REQ_COLS = ("matchup_id", "site_id", "lat", "lon", "date_insitu", "sensor", "chip_request_key",
               *AQ_COUNT_COLS.values())
AQ_PLAN_COLS = ("chip_request_key", "match_kind")
QC_COLS = ("scl_c3_n_water", "jrc_water_ok", "offset_suspect", "scl_c3_cloud_medium", "scl_c3_cloud_high",
           "scl_c3_thin_cirrus", "scl_c3_cloud_shadow", "rw3_B02", "rw3_B11")       # what data.image_qc reads
OFFSET_COLS = ("qc_refl_p01_min", "qc_water_b11_median", "scl_chip_cloud_medium", "scl_chip_cloud_high",
               "scl_chip_thin_cirrus")                                  # what chips.recompute_offset_suspect reads
IDX_KEY_COLS = ("request_key", "status", "chip_id", "item_id", "platform", "sensing_time_utc")
AQ_IDX_COLS = (*IDX_KEY_COLS, *QC_COLS, *OFFSET_COLS)
WQP_IDX_COLS = IDX_KEY_COLS
CHIP_RENAMED = ("scl_c3_n_water", "scl_c3_cloud_medium", "scl_c3_cloud_high", "scl_c3_thin_cirrus",
                "scl_c3_cloud_shadow")                                  # data.wqp_rows: "<c>_chip" -> "<c>"
WQP_SMP_COLS = ("point_key", "date", "site_id", "lat", "lon", "jrc_water_ok", "target")   # target: the NAME
WQP_MT_COLS = ("point_key", "date", "request_key", "win_same_day", "chip_ok", "jrc_water_ok", "offset_suspect",
               "rw3_B02", "rw3_B11", *(f"{c}_chip" for c in CHIP_RENAMED))
DEV_COLS = ("row_id", "lat", "lon", "date", "role", "tblock", "block", "cell", "buffer_excluded", "protected")
LAKE_COLS = ("point_key", "hylak_id", "lake_dist_m", "lake_area_km2", "lake_pour_lon", "lake_pour_lat",
             "near_hylak_id", "near_dist_m", "near_pour_lon", "near_pour_lat")
KEY_COLUMNS = frozenset((*AQ_REQ_COLS, *AQ_PLAN_COLS, *AQ_IDX_COLS, *WQP_SMP_COLS, *WQP_MT_COLS, *DEV_COLS,
                         *GLORIA_KEY_COLS,
                         *LAKE_COLS))
LABEL_EXACT = frozenset({"value", "value_min", "value_max", "detection_limit", "censored", "n_censored", "n_results",
                         "n_results_all", "n_results_qc", "sample_depth_m", "depth_rule", "surface", "drop_reason",
                         "chla", "tss", "turbidity", "secchi", "sdd", "secchi_depth", "chla_plus_phaeo", "tp",
                         "tn", "doc", "ssc", "acdom440", "toc", "turbidity_fnu", "turbidity_fnu_v1",
                         "turbidity_all_units",
                         "chla_lab", "y", "y_dl"})
LABEL_SUFFIXES = ("_value", "_std_same_day", "_selection", "_srcflag", "_outlier", "_recommended", "_method_class",
                  "_quality_tier", "_fraction", "_depth_type", "_cens", "_dl", "_unit", "_pred")
LABEL_PREFIXES = ("pred", "cmp:", "cmpd:", "q|", "v1@", "v2@", "track_n")
LABEL_RE = re.compile(r"point_(chla|tss|turbidity|secchi|tp|tn|doc|ssc|acdom440|turbidity_fnu)")

DEFINITION = ("testxarchive_lake (arch-v2 amendment §1.1): chip rows of every source - AquaCorr S2 chip requests "
              "with an ok chip (data.aquacorr_rows key logic) and WQP point-dates of every matchup set with a "
              "JRC-water sample and a same-day chip-ok matchup (data.wqp_rows key logic) - that pass data.image_qc, "
              "after the AquaCorr 20 m same-date same-platform merge of data.dedupe (representative row), whose "
              "split-v3 assignment (split.assign, read-only lake lookups) is role test, in_lake, not "
              "buffer_excluded, with in-situ date 2015-06-23..2023-12-31 inclusive (orbit_v2.looks.test_s_cell). "
              "testxarchive_nonlake: the same with in_lake false (descriptive companion).")
EXCLUSIONS = ["C-1 / R-1: the M7 keys list (m7keys, sha256 4786aa12...): rule (i) M2 water body = m2_waterbody and "
              "chip UTC sensing date within 1 day of s2_sensing_date, or rule (ii) site id and sample date = site_id "
              "and sample_date (m7keys.match); every member of an AquaCorr merged row and every site id of a WQP "
              "point-date's JRC-water samples is tested (strictest reading)",
              "O2 (round-3 amendment §5 item 4): a dev_v5m fit-cell or inner-cell row (fit scheme 'base', "
              "features.fit_and_inner) within 100 m on the same in-situ date (any member of an AquaCorr merged row)",
              "O2, GLORIA (lead answer 2026-12-09): a labelled GLORIA pretraining sample (data.gloria_rows' "
              "selection from keys; labelled = non-null indicator of Chla, TSS, Turbidity or Secchi_depth) within "
              "100 m on the same UTC sample date; counted separately from the dev_v5m rule",
              "all rules apply to both cells; excluded rows are counted, their ids are not written"]
NOT_APPLIED = ["protocol §2.1 WQP preference: needs to know which WQP rows carry a label; locked AquaCorr rows whose "
               "100 m same-date component holds a WQP chip row (any role) are flagged and counted "
               "(wqp_preference_possible), never excluded",
               "WQP surface rule (wqp_surface), unit factors and finite values",
               "per-target label rules (outlier flags, in-vivo chl-a, valid ranges, turbidity unit class, censoring)",
               "dev_v5m added-row rules (new-target values; an added row within 100 m on the same date as a base "
               "row gives way)",
               "the §1.6 / R-6 scene-disjointness decision (decided from keys, separately, before the freeze)",
               "SSL pretraining pixels and dev_v6a are not in the O2 reference (lead answer 2026-12-09)"]
ROW_ID_RULE = ("row_id = sha1('<source>|<row_src_id>|<chip_id>').hexdigest()[:16] (data.build_table): source "
               "'aquacorr', row_src_id = str(matchup_id) of the merged row's representative, its chip id; source "
               "'wqp', row_src_id = '<point_key>|<YYYY-MM-DD>', the chip of the point-date's same-day chip-ok "
               "matchup (all sets pooled) with the most centre water pixels, ties to the lowest request_key")
LOADER_CONTRACT = [
    "verify the sha256 of both id files and of this record against the lock's registry row before the claim",
    "build the raw chip table with the key logic of data.aquacorr_rows and data.wqp_rows, apply data.image_qc and "
    "data.dedupe to every row of every role and year, and only then restrict to Test-S (split.assign, "
    "orbit_v2.looks.test_s_cell); otherwise merged rows and their representatives differ",
    "re-run this script's keys-only functions on the pinned inputs and require the sha256 of the sorted candidate "
    "ids and of both locked id lists to equal this record's (exact reproduction)",
    "compute row_id by the rule above; keep a row only if its id is in the id list of its cell; refuse a Test-S row "
    "whose id is not among the candidates",
    "count, per cell and reason, the locked ids that yield no labelled row (WQP preference, surface rule, no label "
    "after the label rules); never impute and never add a row",
]


LABEL_VALUES_READ = ("GLORIA target columns only (Chla, TSS, Turbidity, Secchi_depth), for the train-role "
                     "pretraining candidates, read for a presence indicator only (reduced to one boolean per sample "
                     "in arrow memory); no label value is kept or output. No label value of any Test-S or other "
                     "row is read otherwise.")


class LockError(RuntimeError):
    """The lock cannot be made as defined: nothing is written."""


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _log_result(**k):
    from sentinel.core.registry import log_result

    return log_result(**k)


def load_m7_list() -> pd.DataFrame:
    return M7.load_list()            # C-1: refuses another file, other columns or another row count


def canonical_out_dir() -> Path:
    return paths.REPO_ROOT / OUT_DIR_REL


def dev_dir() -> Path:
    return paths.RUNS_ROOT / "orbit" / "cache" / DEV_VERSION


def freeze_v1_path() -> Path:
    return paths.REPO_ROOT / FREEZE_V1_REL


# ------------------------------------------------------------------------------------------------ helpers
def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def ids_text(ids) -> str:
    """One id per line, sorted, each line ending in a newline (an empty list is an empty file)."""
    return "".join(f"{i}\n" for i in sorted(map(str, ids)))


def _rel(p) -> str:
    p = Path(p)
    for tag, root in (("PROCESSED", paths.PROCESSED), ("RUNS", paths.RUNS_ROOT), ("MANIFESTS", paths.MANIFESTS),
                      ("REPO", paths.REPO_ROOT)):
        try:
            return f"{tag}:{p.resolve().relative_to(Path(root).resolve()).as_posix()}"
        except ValueError:
            continue
    return str(p)


def row_ids(source, row_src_id, chip_id) -> list[str]:
    """The row id of data.build_table (sentinel/models/orbit/data.py, frozen)."""
    return [hashlib.sha1(f"{s}|{i}|{c}".encode()).hexdigest()[:16] for s, i, c in zip(source, row_src_id, chip_id)]


def dkey_of(dates) -> np.ndarray:
    return pd.to_datetime(pd.Series(np.asarray(dates))).dt.strftime("%Y%m%d").to_numpy()


def _xyz(lat, lon) -> np.ndarray:
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)] * 6_371_008.8


def near_same_date(lat, lon, dkey, rlat, rlon, rdkey, r_m: float) -> np.ndarray:
    """True where a reference point with the same date key lies within r_m (chord distance; one KD-tree per date).
    The rule of orbit_v3.devv6a.near_same_date and of the registered v1-cell count (crossrole_v1cells)."""
    from scipy.spatial import cKDTree

    lat, lon, dkey = np.asarray(lat, float), np.asarray(lon, float), np.asarray(dkey).astype(str)
    rlat, rlon, rdkey = np.asarray(rlat, float), np.asarray(rlon, float), np.asarray(rdkey).astype(str)
    out = np.zeros(len(lat), bool)
    if not len(lat) or not len(rlat):
        return out
    rg = pd.Series(np.arange(len(rdkey))).groupby(rdkey).indices
    for day, ii in pd.Series(np.arange(len(dkey))).groupby(dkey).indices.items():
        jj = rg.get(day)
        if jj is None:
            continue
        d, _ = cKDTree(_xyz(rlat[jj], rlon[jj])).query(_xyz(lat[ii], lon[ii]), k=1, distance_upper_bound=r_m * 1.001)
        out[ii[d <= r_m]] = True
    return out


# ------------------------------------------------------------------------------------------------ keys-only reads
COLUMNS_READ: dict[str, list] = {}


def label_like(col) -> bool:
    """True for a column name that is, or may be, a label, a measured value or a prediction."""
    c = str(col).lower()
    return (c in LABEL_EXACT or c.endswith(LABEL_SUFFIXES) or c.startswith(LABEL_PREFIXES)
            or LABEL_RE.fullmatch(c) is not None)


def check_columns(columns, what) -> list:
    cols = [str(c) for c in columns]
    if not cols:
        raise LockError(f"{what}: no column named; a whole-table read is never made")
    bad = sorted({c for c in cols if c not in KEY_COLUMNS or label_like(c)})
    if bad:
        raise LockError(f"{what}: columns {bad} are not key columns of the lock: refused (keys only)")
    return cols


def read_keys(path, columns, *, optional: bool = False) -> pd.DataFrame:
    """The only table reader of this script: a parquet file with the named key columns, nothing else. ``optional``:
    columns the file lacks are left out (chip index parts written by different extractor versions)."""
    path = Path(path)
    cols = check_columns(columns, _rel(path))
    if optional:
        import pyarrow.parquet as pq

        names = set(pq.read_schema(path).names)
        cols = [c for c in cols if c in names]
    df = pd.read_parquet(path, columns=cols)
    key = _rel(path.parent) + "/part-*.parquet" if path.name.startswith("part-") else _rel(path)
    COLUMNS_READ[key] = sorted(set(COLUMNS_READ.get(key, [])) | set(cols))
    return df


def lakes_readonly(lon, lat) -> pd.DataFrame:
    """``split.assign_lakes`` without writing the shared cache (as orbitv3_testL_lock.py / orbit_v3.devv6a)."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    keys = SP.point_key(lon, lat)
    cp = SP._lake_cache_path()
    cache = read_keys(cp, LAKE_COLS) if cp.exists() else pd.DataFrame(columns=list(LAKE_COLS))
    uk, first = np.unique(keys, return_index=True)
    # unicode arrays: numpy 2.x compares object arrays in an O(n*m) loop in setdiff1d / isin
    todo = np.setdiff1d(uk.astype(str), cache["point_key"].to_numpy().astype(str))
    if todo.size:
        sel = first[np.searchsorted(uk, todo)]
        lakes = SP._load_lakes()
        log(f"[testS_lock] HydroLAKES assignment for {todo.size} points (in memory only)")
        a = H.assign_points(lon[sel], lat[sel], lakes, max_dist_m=SP.LAKE_MAX_DIST_M)
        b = H.assign_points(lon[sel], lat[sel], lakes, max_dist_m=SP.BUFFER_M)
        a["near_hylak_id"], a["near_dist_m"] = b["hylak_id"].to_numpy(), b["lake_dist_m"].to_numpy()
        a["near_pour_lon"], a["near_pour_lat"] = b["lake_pour_lon"].to_numpy(), b["lake_pour_lat"].to_numpy()
        a.insert(0, "point_key", todo)
        cache = pd.concat([cache, a], ignore_index=True) if len(cache) else a
    return cache.set_index("point_key").loc[keys].reset_index()


def assign_split(df: pd.DataFrame) -> pd.DataFrame:
    """``df`` with the frozen split-v3 columns of its own coordinates and date (``split.assign``)."""
    df = df.reset_index(drop=True)
    if not len(df):
        return df.assign(waterbody=pd.Series(dtype=object), in_lake=pd.Series(dtype=bool),
                         block=pd.Series(dtype=object), role=pd.Series(dtype=object),
                         tblock=pd.Series(dtype=object), buffer_excluded=pd.Series(dtype=bool),
                         lake_area_km2=pd.Series(dtype=float), cell=pd.Series(dtype=object),
                         protected=pd.Series(dtype=bool))
    lon, lat = df["lon"].to_numpy(float), df["lat"].to_numpy(float)
    sp = SP.assign(lon, lat, df["date"].to_numpy(), lakes=lakes_readonly(lon, lat), log=lambda *a: None)
    return pd.concat([df, sp.reset_index(drop=True)], axis=1)


# ------------------------------------------------------------------------------------------------ pins
def pinned_files() -> dict:
    """name -> (path, expected sha256) of every single-file pin."""
    out = {rel: (paths.REPO_ROOT / rel, sha) for rel, sha in PINNED_DOCS.items()}
    out[FREEZE_V1_REL] = (freeze_v1_path(), FREEZE_V1_SHA256)
    out[f"{DEV_VERSION}/table.parquet"] = (dev_dir() / DM.TABLE, DEV_V5M_TABLE_SHA256)
    out["m7_keys_list"] = (Path(M7.LIST_PATH), M7.LIST_SHA256)
    out[f"PROCESSED:{GLORIA_REL}"] = (paths.PROCESSED / GLORIA_REL, GLORIA_SHA256)   # no FREEZE data pin covers it
    return out


def verify_freeze_pins(freeze_path=None, names=None) -> dict:
    """Re-compute the v1 FREEZE's content pin of every data folder this script reads; refuse any difference."""
    names = FREEZE_PINS if names is None else names
    if not names:
        raise LockError("no FREEZE data pin named: the data state of the inputs would not be fixed")
    fr = json.loads(Path(freeze_path or freeze_v1_path()).read_text())
    have = fr.get("data_pins") or {}
    out, bad = {}, []
    for n in names:
        rec, spec = have.get(n), LK.DATA_PIN_SPECS.get(n)
        if rec is None or spec is None:
            bad.append(f"{n}: not pinned in the FREEZE or unknown to orbit_v2.looks")
            continue
        if rec.get("loader_dir_rel") != spec[0] or list(rec.get("patterns", [])) != list(spec[1]):
            bad.append(f"{n}: the FREEZE pins another folder or other patterns than orbit_v2.looks.DATA_PIN_SPECS")
            continue
        now = LK.pin(rec["loader_dir_rel"], rec["patterns"])
        if now["n_files"] == 0 or now["n_files"] != rec.get("n_files") or now["content_sha256"] != rec.get(
                "content_sha256"):
            bad.append(f"{n}: content differs from the FREEZE pin ({now['n_files']} files now, {rec.get('n_files')} "
                       "pinned)")
            continue
        out[n] = now
    if bad:
        raise LockError(f"data pins differ: {bad}")
    return out


def verify_pins(files=None, freeze_names=None) -> dict:
    """Every pin before any table is read: single files, the FREEZE content pins, the split rule."""
    files = pinned_files() if files is None else files
    got, bad = {}, []
    for name, (p, want) in files.items():
        have = sha_file(p) if Path(p).is_file() else "<missing>"
        got[name] = have
        if have != want:
            bad.append(f"{name}: sha256 {have[:16]} differs from the pinned {want[:16]}")
    if bad:
        raise LockError(f"pinned inputs differ: {bad}")
    rec = {"files_sha256": got, "freeze_data_pins": verify_freeze_pins(names=freeze_names)}
    try:                                         # the frozen split rule: constants and rule-code hash
        rec["split"] = SP.verify_split_file()
    except (RuntimeError, FileNotFoundError) as e:
        raise LockError(f"split v3: {e}") from e
    return rec


def preconditions(outs: dict, *, register: bool, registry_path=None) -> dict:
    """Refusals that need no input table: existing outputs, an M2S candidate / freeze / look row, a second lock
    row."""
    exist = [p.name for p in outs.values() if Path(p).exists()]
    if exist:
        raise LockError(f"refusing to overwrite an existing lock: {exist}")
    late = [p.name for p in (M2S_CANDIDATE, M2S_FREEZE) if Path(p).exists()]
    if late:
        raise LockError(f"{late} exist: the Test-S lock is built before the M2S freeze candidate (O30)")
    rows = read_registry(registry_path)
    look = [r.get("id") for r in rows if str(r.get("experiment", "")).startswith(M2S_EXPERIMENT_PREFIX)]
    if look:
        raise LockError(f"the registry holds {len(look)} rows of the M2S look: a lock after the look is refused")
    prior = [r.get("id") for r in rows if r.get("experiment") == EXPERIMENT]
    if register and prior:
        raise LockError(f"a Test-S lock row exists already ({prior}): the lock is registered once")
    return {"n_registry_rows_read": len(rows), "prior_lock_rows": prior}


# ------------------------------------------------------------------------------------------------ chip rows (keys)
def chip_index(store: str, cols) -> pd.DataFrame:
    """``data._index(store)`` with an explicit column list: the index parts in file order, the last row per request
    key, status ok, offset_suspect recomputed (``chips.recompute_offset_suspect``) when it is asked for."""
    root = paths.PROCESSED / "s2_chips" / store
    parts = sorted((root / "index").glob("part-*.parquet"))
    if not parts:
        raise LockError(f"chip store {store}: no index part")
    idx = pd.concat([read_keys(p, cols, optional=True) for p in parts], ignore_index=True)
    idx = idx.drop_duplicates("request_key", keep="last")
    idx = idx[idx.status == "ok"].copy()
    if "offset_suspect" in cols:
        idx["offset_suspect"] = C.recompute_offset_suspect(idx)
    return idx


def aquacorr_key_rows(idx: pd.DataFrame) -> pd.DataFrame:
    """``data.aquacorr_rows`` without any target column: one row per chip request with an ok chip."""
    proc = paths.PROCESSED / "aquacorr_global"
    sel = read_keys(proc / "s2_chip_requests.parquet", AQ_REQ_COLS)
    plan = read_keys(proc / "s2_chip_plan.parquet", AQ_PLAN_COLS)
    ix = idx.rename(columns={"request_key": "chip_request_key"})
    use = [c for c in ("chip_id", "item_id", "platform", "sensing_time_utc", *QC_COLS) if c in ix.columns]
    df = sel.merge(plan, on="chip_request_key", how="left").merge(ix[["chip_request_key"] + use],
                                                                  on="chip_request_key", how="inner")
    st = pd.to_datetime(df.sensing_time_utc, utc=True, errors="coerce")
    same_acq = (df.platform == df.sensor) & (st.dt.strftime("%Y-%m-%d") == pd.to_datetime(df.date_insitu).dt.strftime(
        "%Y-%m-%d")) & df.match_kind.isin(["designated", "alternate_tile"])
    out = pd.DataFrame({"source": "aquacorr", "row_src_id": df.matchup_id.astype(str),
                        "site_id": df.site_id.astype(str), "lat": df.lat.astype(float), "lon": df.lon.astype(float),
                        "date": pd.to_datetime(df.date_insitu).dt.normalize(), "chip_store": "aquacorr",
                        "same_acquisition": same_acq.to_numpy()})
    for c in use:
        out[c] = df[c].to_numpy()
    for t, c in AQ_COUNT_COLS.items():
        out[f"n_{t}"] = df[c].to_numpy()
    return out


def merge_aquacorr(a: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Step (1) of ``data.dedupe``: AquaCorr rows within 20 m on the same date and platform are one row, the
    representative with the most centre water pixels, ties to the lowest ``row_src_id``. Returns (representatives
    with ``n_merged`` and the per-target count of any member, members with their component ``_k``)."""
    a = a.reset_index(drop=True).copy()
    if not len(a):
        return a.assign(_k=pd.Series(dtype=np.int64), n_merged=pd.Series(dtype=np.int64)), a.assign(
            _k=pd.Series(dtype=np.int64))
    a["_k"] = D._components_within(a.lat.to_numpy(), a.lon.to_numpy(),
                                   (a.date.astype(str) + "|" + a.platform.astype(str)).to_numpy(), AQ_MERGE_M)
    reps = a.sort_values(["_k", "scl_c3_n_water", "row_src_id"], ascending=[True, False, True]).drop_duplicates("_k")
    reps = reps.reset_index(drop=True)
    g = a.groupby("_k")
    reps["n_merged"] = g.size().reindex(reps["_k"]).to_numpy()
    for t in AQ_COUNT_COLS:
        reps[f"n_{t}"] = g[f"n_{t}"].max().reindex(reps["_k"]).to_numpy()
    return reps, a


def check_merge(a: pd.DataFrame, reps: pd.DataFrame) -> dict:
    """The representatives must be exactly those of ``data.dedupe`` (run on the same rows with all-missing target
    columns: dedupe takes medians, so the columns must exist; no value exists to be read)."""
    x = a.drop(columns=[c for c in ("_k",) if c in a.columns]).copy()
    for t in D.TARGETS:
        x[t] = np.nan
    ref = D.dedupe(x, log=lambda *k: None)
    want = set(zip(ref.row_src_id.astype(str), ref.chip_id.astype(str)))
    got = set(zip(reps.row_src_id.astype(str), reps.chip_id.astype(str)))
    if want != got:
        raise LockError(f"the AquaCorr merge differs from data.dedupe ({len(want ^ got)} rows)")
    return {"n_rows": int(len(a)), "n_merged_rows": int(len(reps)), "equals_data_dedupe": True}


def wqp_key_rows(idx: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """``data.wqp_rows`` without any sample value: every point-date with a JRC-water sample and a same-day chip-ok
    matchup (all sets pooled; the chip with the most centre water pixels, ties to the lowest request key; a chosen
    request without an ok chip drops the point-date, as there). Returns (rows, JRC-water sample keys, sets)."""
    smp, mt, sets = [], [], {}
    for name in D.WQP_MATCHUP_SETS:
        d = paths.PROCESSED / name
        if not ((d / "samples.parquet").exists() and (d / "matchups.parquet").exists()):
            sets[name] = "absent"
            continue
        smp.append(read_keys(d / "samples.parquet", WQP_SMP_COLS).assign(_set=name))
        mt.append(read_keys(d / "matchups.parquet", WQP_MT_COLS).assign(_set=name))
        sets[name] = "read"
    if not smp:
        raise LockError("no WQP matchup set found")
    smp = pd.concat(smp, ignore_index=True)
    smp = smp[smp.jrc_water_ok.astype("boolean").fillna(False)].copy()
    smp["date"] = pd.to_datetime(smp.date).dt.normalize()
    m = pd.concat(mt, ignore_index=True)
    m = m[m.win_same_day & m.chip_ok].copy()
    m["date"] = pd.to_datetime(m.date).dt.normalize()
    m = m.rename(columns={f"{c}_chip": c for c in CHIP_RENAMED})
    m = m.sort_values(["point_key", "date", "scl_c3_n_water", "request_key"], ascending=[True, True, False, True])
    m = m.drop_duplicates(["point_key", "date"])
    ix = idx[["request_key", "chip_id", "platform", "sensing_time_utc", "item_id"]]
    keep = [c for c in QC_COLS if c in m.columns and c not in ix.columns]
    m = m[["point_key", "date", "request_key", "_set"] + keep].merge(ix, on="request_key", how="inner")
    meta = smp.drop_duplicates(["point_key", "date"])[["point_key", "date", "lat", "lon"]]
    df = meta.merge(m, on=["point_key", "date"], how="inner")
    src = (df.point_key + "|" + df.date.dt.strftime("%Y-%m-%d")).to_numpy()          # data.wqp_rows' row_src_id
    out = pd.DataFrame({"source": "wqp", "row_src_id": src,
                        "lat": df.lat.astype(float).to_numpy(), "lon": df.lon.astype(float).to_numpy(),
                        "date": df.date.to_numpy(), "chip_store": "wqp", "same_acquisition": True,
                        "point_key": df.point_key.to_numpy(), "_set": df["_set"].to_numpy()})
    for c in ("chip_id", "item_id", "platform", "sensing_time_utc", *keep):
        out[c] = df[c].to_numpy()
    return out, smp[["point_key", "date", "site_id", "lat", "lon", "_set", "target"]].reset_index(drop=True), sets


def wqp_target_flags(cand: pd.DataFrame, smp: pd.DataFrame) -> pd.DataFrame:
    """``w_<target>``: the row is a WQP point-date with a JRC-water sample whose target NAME is <target> (the name
    only; an upper bound before the surface rule and every value rule). False for AquaCorr rows."""
    out = pd.DataFrame(False, index=cand.index, columns=[f"w_{t}" for t in AQ_COUNT_COLS])
    w = cand.loc[cand["source"] == "wqp", ["point_key", "date"]].reset_index()
    if len(w):
        x = w.merge(smp[["point_key", "date", "target"]].drop_duplicates(), on=["point_key", "date"], how="inner")
        for t in AQ_COUNT_COLS:
            out.loc[x.loc[x["target"].astype(str) == t, "index"].unique(), f"w_{t}"] = True
    return out


def wqp_preference_possible(cand: pd.DataFrame, a_win: pd.DataFrame, w_win: pd.DataFrame) -> np.ndarray:
    """Step (2) of ``data.dedupe`` with the keys-only WQP rows (a superset of the labelled ones): True for an
    AquaCorr candidate whose 100 m same-date component holds a WQP chip row of any role. A flag, never an
    exclusion: at the look the component may hold no labelled WQP row."""
    out = np.zeros(len(cand), bool)
    if not len(a_win) or not len(w_win):
        return out
    both = pd.concat([a_win[["lat", "lon", "date"]], w_win[["lat", "lon", "date"]]], ignore_index=True)
    comp = D._components_within(both.lat.to_numpy(), both.lon.to_numpy(), both.date.astype(str).to_numpy(),
                                WQP_PREF_M)
    hit = np.isin(comp[:len(a_win)], np.unique(comp[len(a_win):]))
    flagged = set(zip(a_win.row_src_id.astype(str)[hit], a_win.chip_id.astype(str)[hit]))
    aq = (cand.source == "aquacorr").to_numpy()
    out[aq] = [(r, c) in flagged for r, c in zip(cand.row_src_id.astype(str)[aq], cand.chip_id.astype(str)[aq])]
    return out


def coordinate_variants(w_win: pd.DataFrame, smp: pd.DataFrame) -> dict:
    """A WQP row takes its coordinates from one sample of its point-date; samples of one point_key agree to 1e-6
    degrees. Every other coordinate pair of the point-date's JRC-water samples must give the same cell, else the
    lock is refused (the loader's choice of sample depends on values)."""
    v = smp[["point_key", "date", "lat", "lon"]].drop_duplicates()
    v = v.merge(w_win[["point_key", "date", "cell_s"]], on=["point_key", "date"], how="inner")
    n = v.groupby(["point_key", "date"]).size()
    multi = n[n > 1].index
    rec = {"n_point_dates": int(len(n)), "n_point_dates_with_coordinate_variants": int(len(multi)),
           "n_cell_disagreements": 0}
    if len(multi):
        vv = v.set_index(["point_key", "date"]).loc[multi].reset_index()
        cells = LK.test_s_cell(assign_split(vv[["point_key", "date", "lat", "lon", "cell_s"]]))
        bad = int((cells != vv["cell_s"].to_numpy()).sum())
        rec["n_cell_disagreements"] = bad
        if bad:
            raise LockError(f"{bad} WQP sample coordinates of a point-date give another Test-S cell than the row's: "
                            "stop and report to the lead")
    return rec


# ------------------------------------------------------------------------------------------------ exclusions
def member_keys(cand: pd.DataFrame, members: pd.DataFrame, smp: pd.DataFrame) -> pd.DataFrame:
    """One key row per (candidate, member): an AquaCorr candidate's every merged member (its own coordinates, water
    body, chip sensing time, site id, date); a WQP candidate's every site id of its point-date's JRC-water samples.
    ``rep`` marks the candidate's own keys (AquaCorr representative; WQP lowest site id, the dev_v5m convention)."""
    parts = []
    aq = np.flatnonzero((cand.source == "aquacorr").to_numpy())
    if aq.size:
        ca = pd.DataFrame({"_row": aq, "_k": cand["_k"].to_numpy()[aq].astype(np.int64),
                           "_rep": cand["row_src_id"].to_numpy()[aq]})
        mem = members[members["_k"].isin(set(ca["_k"]))][["_k", "row_src_id", "site_id", "lat", "lon", "date",
                                                            "sensing_time_utc"]]
        mem = assign_split(mem)
        x = ca.merge(mem[["_k", "row_src_id", "site_id", "lat", "lon", "date", "sensing_time_utc", "waterbody"]],
                     on="_k", how="inner")
        x["rep"] = (x["row_src_id"] == x["_rep"]).to_numpy()
        parts.append(x[["_row", "waterbody", "sensing_time_utc", "site_id", "date", "lat", "lon", "rep"]])
    wq = np.flatnonzero((cand.source == "wqp").to_numpy())
    if wq.size:
        cw = pd.DataFrame({"_row": wq, "point_key": cand["point_key"].to_numpy()[wq],
                           "date": pd.to_datetime(cand["date"].to_numpy()[wq]),
                           "waterbody": cand["waterbody"].to_numpy()[wq],
                           "sensing_time_utc": cand["sensing_time_utc"].to_numpy()[wq],
                           "lat": cand["lat"].to_numpy()[wq], "lon": cand["lon"].to_numpy()[wq]})
        s = smp[["point_key", "date", "site_id"]].drop_duplicates()
        x = cw.merge(s, on=["point_key", "date"], how="left")
        x["rep"] = (x["site_id"] == x.groupby("_row")["site_id"].transform("min")).to_numpy()
        parts.append(x[["_row", "waterbody", "sensing_time_utc", "site_id", "date", "lat", "lon", "rep"]])
    keys = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["_row", "waterbody", "sensing_time_utc", "site_id", "date", "lat", "lon", "rep"])
    if set(keys["_row"]) != set(range(len(cand))):
        raise LockError("a candidate row has no key row")
    keys["sensing_date"] = DM.sensing_date(keys["sensing_time_utc"]).to_numpy()   # G-02: unreadable -> raise
    return keys


def _per_row(rows: np.ndarray, hit: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros(n, bool)
    out[np.unique(rows[np.asarray(hit, bool)])] = True
    return out


def c1_flags(keys: pd.DataFrame, lst: pd.DataFrame, n: int) -> dict:
    """C-1 / R-1 per candidate row (any key row matches): ``any``, ``rule_i``, ``rule_ii`` and ``rep_only`` (the
    candidate's own keys only, for comparison with the dev_v5m count). ``m7keys.match`` decides every flag."""
    k = keys[list(M7.ROW_COLS)].reset_index(drop=True)
    rows = keys["_row"].to_numpy()
    hit, _ = M7.match(k, lst)
    hit_i, _ = M7.match(k.assign(site_id=None), lst)           # a missing key never matches: rule (i) alone
    hit_ii, _ = M7.match(k.assign(waterbody=None), lst)        # rule (ii) alone
    return {"any": _per_row(rows, hit, n), "rule_i": _per_row(rows, hit_i, n),
            "rule_ii": _per_row(rows, hit_ii, n), "rep_only": _per_row(rows, hit & keys["rep"].to_numpy(bool), n)}


def dev_reference() -> tuple[pd.DataFrame, dict]:
    """Fit-cell and inner-cell rows of dev_v5m under fit scheme ``base`` (lat, lon, date). The table must have the
    pinned sha256 (also the one its info.json records), hold no protected row, and carry the split columns the
    frozen rule gives its coordinates and dates (as devm.load checks)."""
    d = dev_dir()
    info = json.loads((d / DM.INFO).read_text())
    recorded = (info.get("sha256") or {}).get(DM.TABLE)
    if recorded != DEV_V5M_TABLE_SHA256:
        raise LockError(f"{DEV_VERSION} info.json records table sha256 {str(recorded)[:16]}, the pin is "
                        f"{DEV_V5M_TABLE_SHA256[:16]}")
    have = sha_file(d / DM.TABLE)
    if have != DEV_V5M_TABLE_SHA256:
        raise LockError(f"{DEV_VERSION} table sha256 {have[:16]} differs from the pin {DEV_V5M_TABLE_SHA256[:16]}")
    dev = read_keys(d / DM.TABLE, DEV_COLS)
    if dev["protected"].astype(bool).any():
        raise LockError(f"{DEV_VERSION} holds protected rows")
    dev["date"] = pd.to_datetime(dev["date"]).dt.normalize()
    lon, lat = dev["lon"].to_numpy(float), dev["lat"].to_numpy(float)
    re_ = SP.assign(lon, lat, dev["date"].to_numpy(), lakes=lakes_readonly(lon, lat), log=lambda *a: None)
    for c in ("role", "block", "tblock", "buffer_excluded", "cell"):
        if not np.array_equal(re_[c].to_numpy(), dev[c].to_numpy()):
            raise LockError(f"{DEV_VERSION} split column {c!r} differs from the frozen rule")
    fit, inner = F1.fit_and_inner(dev, FIT_SCHEME)
    m = np.asarray(fit, bool) | np.asarray(inner, bool)
    ref = dev.loc[m, ["lat", "lon", "date"]].reset_index(drop=True)
    rec = {"version": DEV_VERSION, "table_sha256": have, "fit_scheme": FIT_SCHEME, "n_dev_rows": int(len(dev)),
           "n_fit_rows": int(np.sum(fit)), "n_inner_rows": int(np.sum(inner)),
           "reference_dates": [str(ref.date.min().date()) if len(ref) else None,
                               str(ref.date.max().date()) if len(ref) else None],
           "m7_c1_dev_v5m": (info.get("build_counts") or {}).get("m7_c1")}
    return ref, rec


def gloria_label_presence(path, ids) -> pd.DataFrame:
    """Lead answer 2026-12-09: "labelled" can only be told from the presence of a value, so this is a non-null
    indicator. For the given GLORIA ids only, the target columns (:data:`GLORIA_TARGET_COLS`) are read into arrow
    memory and reduced at once to one boolean per sample (some target not null and not NaN, data.gloria_rows'
    ``notna``); the arrays are released and only (GLORIA_ID, labelled) leaves. No value enters a pandas frame, a
    record or an output. The one read of this script that names label columns."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    ids = sorted(set(map(str, ids)))
    if not ids:
        return pd.DataFrame({"GLORIA_ID": pd.Series(dtype=object), "labelled": pd.Series(dtype=bool)})
    t = pq.read_table(path, columns=["GLORIA_ID", *GLORIA_TARGET_COLS], filters=[("GLORIA_ID", "in", ids)])
    has = pa.chunked_array([pa.array(np.zeros(t.num_rows, bool))])
    for c in GLORIA_TARGET_COLS:
        col = t.column(c)
        ok = pc.is_valid(col)
        if pa.types.is_floating(col.type):
            ok = pc.and_(ok, pc.fill_null(pc.invert(pc.is_nan(col)), False))
        has = pc.or_(has, ok)
    out = pd.DataFrame({"GLORIA_ID": t.column("GLORIA_ID").to_pandas().astype(str).to_numpy(),
                        "labelled": np.asarray(has.to_numpy(), bool)})
    del t, has, col, ok
    return out.groupby("GLORIA_ID", as_index=False)["labelled"].any()


def gloria_reference() -> tuple[pd.DataFrame, dict]:
    """Labelled GLORIA pretraining samples (lat, lon, UTC sample date), selected as data.gloria_rows selects its rows,
    from keys: not any_qc_flag; finite coordinates; split-v3 role train, not buffer-excluded, not an inner block (the
    lake look-up read-only); sample year <= 2021 (time known); then labelled by :func:`gloria_label_presence`."""
    p = paths.PROCESSED / GLORIA_REL
    g = read_keys(p, GLORIA_KEY_COLS)
    n0 = len(g)
    g = g[~g["any_qc_flag"].astype(bool)]
    n_unflagged = len(g)
    g = g[np.isfinite(g["Latitude"].astype(float)) & np.isfinite(g["Longitude"].astype(float))].reset_index(drop=True)
    t = pd.to_datetime(g["time_utc"], utc=True, errors="coerce").dt.tz_localize(None)
    lon, lat = g["Longitude"].to_numpy(float), g["Latitude"].to_numpy(float)
    sp = SP.assign(lon, lat, t.fillna(pd.Timestamp("2000-01-01")).to_numpy(), lakes=lakes_readonly(lon, lat),
                   log=lambda *a: None)
    keep = ((sp["role"].to_numpy() == "train") & (t.dt.year.to_numpy() <= 2021) & t.notna().to_numpy()
            & ~sp["buffer_excluded"].to_numpy(bool) & ~F1.inner_block(sp["block"]))
    cand = pd.DataFrame({"GLORIA_ID": g["GLORIA_ID"].astype(str).to_numpy()[keep], "lat": lat[keep],
                         "lon": lon[keep], "date": t[keep].dt.normalize().to_numpy()})
    pres = gloria_label_presence(p, cand["GLORIA_ID"])
    lab = cand["GLORIA_ID"].map(pres.set_index("GLORIA_ID")["labelled"]).fillna(False).astype(bool).to_numpy()
    ref = cand.loc[lab, ["lat", "lon", "date"]].reset_index(drop=True)
    rec = {"file": f"PROCESSED:{GLORIA_REL}", "sha256": GLORIA_SHA256, "n_samples": int(n0),
           "n_unflagged": int(n_unflagged), "n_pretraining_candidates": int(len(cand)),
           "n_labelled_reference": int(len(ref)),
           "selection": "data.gloria_rows from keys: not any_qc_flag, finite coordinates, role train, not "
                        "buffer-excluded, not an inner block, year <= 2021",
           "labelled_indicator": "some of Chla, TSS, Turbidity, Secchi_depth not null and not NaN (arrow, reduced "
                                 "to one boolean per sample; no value kept; values outside protocol §2.1's ranges "
                                 "count as present: superset)",
           "date_rule": "same date: GLORIA time_utc UTC date = the Test-S row's in-situ date", "radius_m": RADIUS_M}
    return ref, rec


def o2_flags(keys: pd.DataFrame, ref: pd.DataFrame, n: int) -> dict:
    """O2 per candidate row: a reference (fit or inner) row within 100 m on the same in-situ date of any key row's
    point (``any``) or of the candidate's own point (``rep_only``)."""
    hit = near_same_date(keys["lat"], keys["lon"], dkey_of(keys["date"]), ref["lat"], ref["lon"], dkey_of(ref["date"]),
                         RADIUS_M)
    rows = keys["_row"].to_numpy()
    return {"any": _per_row(rows, hit, n), "rep_only": _per_row(rows, hit & keys["rep"].to_numpy(bool), n)}


# ------------------------------------------------------------------------------------------------ counts
def _c(g: pd.DataFrame) -> dict:
    return {"n_rows": int(len(g)), "n_waterbodies": int(g["waterbody"].nunique()),
            "n_role_blocks": int(g["block"].nunique())}


def counts(g: pd.DataFrame) -> dict:
    aq = g[g["source"] == "aquacorr"]
    return {"any": _c(g), "by_source": {str(s): _c(h) for s, h in g.groupby("source")},
            "aquacorr_by_target_count_columns": {t: _c(aq[aq[f"n_{t}"].fillna(0) > 0]) for t in AQ_COUNT_COLS},
            "wqp_by_target_sample_names": {t: _c(g[g[f"w_{t}"].astype(bool)]) for t in AQ_COUNT_COLS},
            "by_target_upper_bound": {t: _c(g[(g[f"n_{t}"].fillna(0) > 0).to_numpy() | g[f"w_{t}"].astype(bool)
                                              .to_numpy()]) for t in AQ_COUNT_COLS},
            "by_time_block": {str(k): _c(h) for k, h in g.groupby("tblock")},
            "small_lake_lt1km2": _c(g[g["lake_area_km2"] < 1.0]),
            "years": {int(y): int(v) for y, v in pd.to_datetime(g["date"]).dt.year.value_counts().sort_index().items()},
            "aquacorr_wqp_preference_possible": int(g["wqp_pref_possible"].sum())}


C1_DIFFERENCES = [
    "dev_v5m counted chip-bearing, image-QC-passing key rows BEFORE the AquaCorr 20 m merge; the lock counts merged "
    "rows (a merged row's members are tested as keys of that row)",
    "dev_v5m tested each key row's own keys, and a WQP point-date with its lowest site id only; the lock's strict "
    "reading tests every member and every site id (its representative-keys count is the closer analogue)",
    "dev_v5m counted the lake cell only, with the development time blocks (<= 2023-12-31, no lower bound); the lock "
    "uses 2015-06-23..2023-12-31 (no Sentinel-2 chip is older) and counts the non-lake cell separately",
    "dev_v5m was built on 2026-11-13; the lock reads the data state pinned by the v1 FREEZE (2026-12-08)"]


def c1_comparison(dev_c1, cand: pd.DataFrame, c1: dict) -> dict:
    """Both C-1 counts side by side (lead answer 2026-12-09, item 7): dev_v5m's pre-merge count and the lock's."""
    dv = None
    if dev_c1:
        dv = {"n_key_rows_before": (dev_c1.get("before") or {}).get("all", {}).get("n_key_rows"),
              "n_matched": (dev_c1.get("matched_and_removed") or {}).get("n_matched"),
              "removed_by_source": dev_c1.get("removed_by_source")}
    lock = {}
    for k, c in CELL_OF.items():
        m = (cand["cell_s"] == c).to_numpy()
        lock[k] = {"n_candidate_rows": int(m.sum()), "n_matched_strict": int((c1["any"] & m).sum()),
                   "n_matched_representative_keys": int((c1["rep_only"] & m).sum())}
    return {"dev_v5m_build_counts_m7_c1": dv, "lock": lock, "why_they_differ": C1_DIFFERENCES}


# ------------------------------------------------------------------------------------------------ build
def build(lst: pd.DataFrame) -> tuple[dict, dict]:
    """(ids by cell key, record) from keys only. Nothing is written here."""
    COLUMNS_READ.clear()
    stages: dict = {}
    # 1. chip rows (data.aquacorr_rows / data.wqp_rows key logic), image QC, the AquaCorr merge of data.dedupe
    a = aquacorr_key_rows(chip_index("aquacorr", AQ_IDX_COLS))
    stages["aquacorr_chip_rows"] = int(len(a))
    a = a[D.image_qc(a).to_numpy()].reset_index(drop=True)
    stages["aquacorr_image_qc_pass"] = int(len(a))
    reps, members = merge_aquacorr(a)
    stages["aquacorr_merge"] = check_merge(a, reps)
    w, smp, sets = wqp_key_rows(chip_index("wqp", WQP_IDX_COLS))
    stages["wqp_sets"] = sets
    stages["wqp_point_dates_with_same_day_chip"] = int(len(w))
    w = w[D.image_qc(w).to_numpy()].reset_index(drop=True)
    stages["wqp_image_qc_pass"] = int(len(w))
    # 2. the archive window, the frozen split, the cells (orbit_v2.looks.test_s_cell)
    a_win = reps[((reps.date >= DATE_MIN) & (reps.date <= DATE_MAX)).to_numpy()].reset_index(drop=True)
    w_win = w[((w.date >= DATE_MIN) & (w.date <= DATE_MAX)).to_numpy()].reset_index(drop=True)
    stages["in_window"] = {"aquacorr": int(len(a_win)), "wqp": int(len(w_win))}
    rows = pd.concat([a_win, w_win], ignore_index=True)
    bad = ~(np.isfinite(rows.lat.to_numpy(float)) & np.isfinite(rows.lon.to_numpy(float)))
    if bad.any():
        raise LockError(f"{int(bad.sum())} chip rows in the window have no finite coordinates: stop and report")
    rows = assign_split(rows)
    rows["cell_s"] = LK.test_s_cell(rows)
    stages["wqp_coordinates"] = coordinate_variants(rows[rows.source == "wqp"], smp)
    cand = rows[rows["cell_s"] != ""].reset_index(drop=True)
    other = cand[(cand.source == "wqp") & (cand["_set"] != TEST_S_WQP_SET)]
    if len(other):
        raise LockError(f"R-9b: {len(other)} Test-S WQP rows come from matchup sets other than {TEST_S_WQP_SET}: "
                        f"{sorted(set(other['_set']))}")
    cand["row_id"] = row_ids(cand.source, cand.row_src_id, cand.chip_id)
    if cand["row_id"].duplicated().any():
        raise LockError("row_id collision among the Test-S candidates")
    cand["wqp_pref_possible"] = wqp_preference_possible(cand, a_win, w_win)
    cand = pd.concat([cand, wqp_target_flags(cand, smp)], axis=1)
    # 3. exclusions (keys only)
    keys = member_keys(cand, members, smp)
    n = len(cand)
    c1 = c1_flags(keys, lst, n)
    ref, ref_rec = dev_reference()
    o2 = o2_flags(keys, ref, n)
    dev_c1 = ref_rec.pop("m7_c1_dev_v5m", None)
    gref, g_rec = gloria_reference()
    o2g = o2_flags(keys, gref, n)
    drop = c1["any"] | o2["any"] | o2g["any"]
    lock = cand[~drop].reset_index(drop=True)
    ids = {k: sorted(lock.loc[lock["cell_s"] == c, "row_id"].astype(str)) for k, c in CELL_OF.items()}
    if not ids["lake"]:
        raise LockError("no testxarchive_lake row: nothing to lock")
    if set(ids["lake"]) & set(ids["nonlake"]):
        raise LockError("a row id is in both cells")

    def by_cell(mask) -> dict:
        out = {}
        for k, c in CELL_OF.items():
            m = np.asarray(mask, bool) & (cand["cell_s"] == c).to_numpy()
            out[k] = {"n_rows": int(m.sum()), "by_source": {s: int((m & (cand.source == s).to_numpy()).sum())
                                                            for s in ("aquacorr", "wqp")}}
        return out

    def id_sha(mask) -> dict:
        return {k: sha_text(ids_text(cand.loc[np.asarray(mask, bool) & (cand["cell_s"] == c).to_numpy(), "row_id"]))
                for k, c in CELL_OF.items()}

    rec = {
        "stages": stages,
        "candidates": {k: counts(cand[cand["cell_s"] == c]) for k, c in CELL_OF.items()},
        "candidate_ids_sha256": id_sha(np.ones(n, bool)),
        "excluded_rows": {"c1_m7": by_cell(c1["any"]), "c1_m7_rule_i": by_cell(c1["rule_i"]),
                          "c1_m7_rule_ii": by_cell(c1["rule_ii"]), "c1_m7_both": by_cell(c1["rule_i"] & c1["rule_ii"]),
                          "c1_m7_representative_keys_only": by_cell(c1["rep_only"]),
                          "o2_fit_or_inner_within_100m_same_date": by_cell(o2["any"]),
                          "o2_representative_point_only": by_cell(o2["rep_only"]),
                          "o2_gloria_labelled_within_100m_same_date": by_cell(o2g["any"]),
                          "o2_gloria_representative_point_only": by_cell(o2g["rep_only"]),
                          "o2_dev_v5m_or_gloria": by_cell(o2["any"] | o2g["any"]),
                          "c1_and_o2": by_cell(c1["any"] & (o2["any"] | o2g["any"])), "any": by_cell(drop)},
        "excluded_ids_sha256": {"c1_m7": id_sha(c1["any"]), "o2": id_sha(o2["any"]), "o2_gloria": id_sha(o2g["any"]),
                                "any": id_sha(drop)},
        "c1": {**M7.record(), "n_key_rows_tested": int(len(keys)),
               "comparison_with_dev_v5m": c1_comparison(dev_c1, cand, c1)},
        "o2": {**ref_rec, "radius_m": RADIUS_M, "date_rule": "same in-situ date (YYYY-MM-DD)"},
        "o2_gloria": g_rec,
        "n_ids": {k: len(v) for k, v in ids.items()},
        "counts": {k: counts(lock[lock["cell_s"] == c]) for k, c in CELL_OF.items()},
        "columns_read": dict(sorted(COLUMNS_READ.items())),
    }
    for name, cols in rec["columns_read"].items():          # keys only, checked once more on what was read
        check_columns(cols, name)
    return ids, rec


def input_hashes() -> dict:
    """sha256 of every input file read (the chip index parts as one content pin per store)."""
    out = {}
    files = [paths.PROCESSED / "aquacorr_global" / f for f in ("s2_chip_requests.parquet", "s2_chip_plan.parquet")]
    for name in D.WQP_MATCHUP_SETS:
        files += [paths.PROCESSED / name / f for f in ("samples.parquet", "matchups.parquet")]
    files += [SP._lake_cache_path(), paths.MANIFESTS / "hydrolakes.json", dev_dir() / DM.TABLE, dev_dir() / DM.INFO,
              Path(M7.LIST_PATH), paths.PROCESSED / GLORIA_REL]
    for f in files:
        if Path(f).is_file():
            out[_rel(f)] = sha_file(f)
    for store in ("aquacorr", "wqp"):
        out[f"PROCESSED:s2_chips/{store}/index/part-*.parquet"] = LK.pin(f"s2_chips/{store}", ["index/part-*.parquet"])[
            "content_sha256"]
    return out


def code_hashes() -> dict:
    out = {rel: sha_file(paths.REPO_ROOT / rel) for rel in CODE_FILES}
    out[_rel(Path(__file__).resolve())] = sha_file(Path(__file__).resolve())
    return out


# ------------------------------------------------------------------------------------------------ outputs
def out_paths(out_dir, tag: str) -> dict:
    return {k: Path(out_dir) / v.format(tag=tag) for k, v in OUT_NAMES.items()}


def _write_once(p: Path, text: str) -> None:
    fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    with os.fdopen(fd, "w") as fh:
        fh.write(text)


def write_outputs(outs: dict, ids: dict, rec: dict) -> dict:
    """Both id files, then the record carrying their sha256; each written once (O_EXCL, 0444). A failure removes the
    files this call created. Returns {key: sha256 of the file on disk}."""
    made = []
    try:
        texts = {k: ids_text(ids[k]) for k in ("lake", "nonlake")}
        rec["ids_files"] = {k: _rel(outs[k]) for k in texts}
        rec["ids_sha256"] = {k: sha_text(t) for k, t in texts.items()}
        for k, t in texts.items():
            Path(outs[k]).parent.mkdir(parents=True, exist_ok=True)
            _write_once(outs[k], t)
            made.append(outs[k])
        _write_once(outs["lock"], json.dumps(rec, indent=1, default=str) + "\n")
        made.append(outs["lock"])
        got = {k: sha_file(outs[k]) for k in outs}
        if any(got[k] != rec["ids_sha256"][k] for k in texts):
            raise LockError("an id file on disk differs from the text written")
        return got
    except BaseException:
        for p in made:
            try:
                os.chmod(p, 0o644)
                os.unlink(p)
            except OSError:
                pass
        raise


def register(rec: dict, outs: dict, shas: dict) -> dict:
    """The one registry row of the lock (``--register`` only)."""
    return _log_result(
        workstream=WORKSTREAM, experiment=EXPERIMENT, model=MODEL, metric="n_rows_locked",
        value=float(rec["n_ids"]["lake"]), split="testS testxarchive_lake (keys only)", n=int(rec["n_ids"]["lake"]),
        notes="M2 Test-S lock: frozen row-id lists of testxarchive_lake and testxarchive_nonlake with their sha256, "
              "written before the M2S freeze candidate (lead rulings 07, O30). Keys only, with one exception: the "
              "four GLORIA target columns of the train-role pretraining candidates are read for a presence "
              "indicator only (booleans); no label value is kept or output, and no Test-S label is read. "
              "Exclusions C-1 (M7 keys list), O2 (dev_v5m fit/inner row within 100 m on the same date) and O2 "
              "GLORIA (labelled GLORIA pretraining sample within 100 m on the same date; a conservative guard, "
              "counted separately).",
        extra={"ids_files": rec["ids_files"], "ids_sha256": rec["ids_sha256"], "lock_file": _rel(outs["lock"]),
               "lock_sha256": shas["lock"], "n_ids": rec["n_ids"], "excluded_rows_any": rec["excluded_rows"]["any"],
               "candidate_ids_sha256": rec["candidate_ids_sha256"], "inputs_sha256": rec["inputs_sha256"],
               "freeze_data_pins": {k: v["content_sha256"] for k, v in rec["pins"]["freeze_data_pins"].items()},
               "script_sha256": rec["code_sha256"].get(_rel(Path(__file__).resolve()))})


# ------------------------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default=_dt.date.today().strftime("%Y%m%d"), help="YYYYMMDD in the output names")
    ap.add_argument("--out-dir", default=None, help=f"default {OUT_DIR_REL}")
    ap.add_argument("--register", action="store_true",
                    help="write the lock's one registry row (enabled by the lead after the review)")
    ap.add_argument("--pins-only", action="store_true", help="check the preconditions and pins; read no table")
    a = ap.parse_args(argv)
    if not TAG_RE.fullmatch(a.tag):
        raise SystemExit(f"--tag {a.tag!r} is not a date YYYYMMDD")
    out_dir = Path(a.out_dir) if a.out_dir else canonical_out_dir()
    if a.register and out_dir.resolve() != canonical_out_dir().resolve():
        raise SystemExit(f"--register is refused for files outside {OUT_DIR_REL}: the registry row names the "
                         "canonical lock files")
    outs = out_paths(out_dir, a.tag)
    if a.pins_only:
        try:
            rec = {"preconditions": preconditions(outs, register=a.register), "pins": verify_pins()}
        except LockError as e:
            raise SystemExit(f"refused: {e}") from e
        print(json.dumps(rec, indent=1, default=str))
        log("pins and preconditions verified; no table was read")
        return 0
    cfg = {"definition": DEFINITION, "exclusions": EXCLUSIONS, "keys_only": True, "radius_m": RADIUS_M,
           "fit_scheme": FIT_SCHEME, "window": [LK.ARCHIVE_DATE_MIN, LK.ARCHIVE_DATE_MAX], "tag": a.tag,
           "register": bool(a.register)}
    with TrainingRun(WORKSTREAM, EXPERIMENT, config=cfg,
                     data=["aquacorr_global", "s2_chips", "s2_wqp_matchups_hist", "orbit_split_v3",
                           f"orbit_{DEV_VERSION}"], plan_ref=PLAN_REF) as run:
        try:
            pre = preconditions(outs, register=a.register)
            pins = verify_pins()                      # before any table is read
            lst = load_m7_list()
            ids, body = build(lst)
        except (LockError, M7.M7ListError, DM.DevmError) as e:
            raise SystemExit(f"refused: {e}") from e
        rec = {"created": pd.Timestamp.now().isoformat(timespec="seconds"), "block": "M2 Test-S", "tag": a.tag,
               "cells": dict(CELL_OF), "definition": DEFINITION, "exclusion_rules": EXCLUSIONS,
               "not_applied_in_the_lock": NOT_APPLIED, "row_id_rule": ROW_ID_RULE, "loader_contract": LOADER_CONTRACT,
               "keys_only": True, "label_values_read": LABEL_VALUES_READ,
               "window": [LK.ARCHIVE_DATE_MIN, LK.ARCHIVE_DATE_MAX],
               "aquacorr_merge_m": AQ_MERGE_M, "wqp_preference_m": WQP_PREF_M, "test_s_wqp_set": TEST_S_WQP_SET,
               "preconditions": pre, "pins": pins, "inputs_sha256": input_hashes(), "code_sha256": code_hashes(),
               **body}
        shas = write_outputs(outs, ids, rec)
        log(json.dumps({"n_ids": rec["n_ids"], "ids_sha256": rec["ids_sha256"], "lock_sha256": shas["lock"],
                        "excluded_any": rec["excluded_rows"]["any"], "counts_any": {k: v["any"] for k, v in
                                                                                    rec["counts"].items()}}, indent=1))
        run.metric("n_rows_locked", len(ids["lake"]))
        run.metric("n_rows_locked_nonlake", len(ids["nonlake"]))
        if a.register:
            row = register(rec, outs, shas)
            log(f"registry row {row.get('id')} ({EXPERIMENT})")
        else:
            log("no registry row written (--register not given)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
