# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Test-S cells from keys and geometry only (amendment §1.6, §6.4): scene keys, the reference scene set of the
development rows, the scene-disjoint flag, the primary-cell rule and the distance to training points.

Nothing here reads a label, a prediction or a pixel. The functions take key columns (STAC item id, sensing time,
relative orbit, role block, coordinates), so the same code serves the keys-only split report (which fixes the
primary cell before the freeze, from counts) and the look script (which writes the flag into the sealed tables).

**Reference set (R-6; round-3 rulings 07, O30 F1: "R-6 governs"; lead ruling 2026-12-14).** The §1.6 reference set
is the scene keys of every chip read in fitting, early stopping, selection, calibration or pretraining of any arm
or comparator: every non-protected, non-buffer dev_v5m row of every role and year, the context chips of the
development context cache, and the SSL manifest chips (A0 inherits SSL: ``ssl.enabled=true``). It is formed by
:func:`reference_set_r6`, which needs all three parts. :func:`reference_scenes` (fit-cell and inner-cell rows only,
the amendment's superseded text) is kept for existing callers only; it is NOT the §1.6 reference set and no
decision of the split report uses it.

**Keys.** Scene key (§1.6) = (MGRS tile, sensing date) from the STAC item id (:func:`scene_key`). R-9c key (no role
in the rule) = (sensing date, relative orbit) (:func:`orbit_key`).

Conservative reading (reported to the lead): a row whose key cannot be formed (no MGRS tile in the item id, no
sensing date, or no relative orbit) is NOT disjoint, and is counted. A reference chip whose key cannot be formed is
counted; it cannot add a key."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..orbit import features as F1
from ..orbit.split import nearest_distance_km

KEY_COLS = ("item_id", "sensing_time_utc")
ORBIT_KEY_COLS = ("sensing_time_utc", "relative_orbit")  # R-9c
MISSING = "NA"
TILE_RE = r"(?:_T|_)(\d{2}[C-X][A-Z]{2})(?:_|$)"       # the rule of scripts/data/orbitv2_testS_keycounts.py (§1.4)
MIN_ROW_SHARE, MIN_BLOCK_SHARE = 0.60, 0.80             # §1.6 (R-6: unchanged)
_ROW_FRAC, _BLOCK_FRAC = (3, 5), (4, 5)                 # the same thresholds as exact fractions (no float edge)
PRIMARY_TARGET = "chla"                                 # §1.6: the rule is evaluated on the chl-a cell
N_RELATIVE_ORBITS = 143                                 # Sentinel-2 relative orbits 1..143
R6_PARTS = ("dev_rows", "context_chips", "ssl_chips")   # R-6, lead ruling 2026-12-14
KEY_KINDS = ("scene", "orbit")                          # §1.6 scene key; R-9c (sensing date, relative orbit)


class CellError(RuntimeError):
    pass


def utc_day(sensing) -> pd.Series:
    """UTC sensing date as ``YYYYMMDD`` (``NaN`` where unreadable). Parsed as ISO 8601 per value: without
    ``format="ISO8601"`` pandas infers one format from the first value and silently turns every timestamp of another
    ISO shape (with / without fractional seconds, ``Z`` / ``+00:00``) into ``NaT`` (G-02 class)."""
    return pd.to_datetime(pd.Series(np.asarray(sensing, dtype=object)), utc=True, format="ISO8601",
                          errors="coerce").dt.strftime("%Y%m%d")


def scene_key(item_id, sensing) -> np.ndarray:
    """(MGRS tile, sensing date) as ``"<tile>|<YYYYMMDD>"``; ``NA`` for a part that cannot be read."""
    tile = pd.Series(np.asarray(item_id, dtype=object)).astype(str).str.extract(TILE_RE)[0]
    day = utc_day(sensing)
    return (tile.fillna(MISSING) + "|" + day.fillna(MISSING)).to_numpy()


def orbit_key(sensing, relative_orbit) -> np.ndarray:
    """(sensing date, relative orbit) as ``"<YYYYMMDD>|R<ooo>"`` (R-9c); ``NA`` for a part that cannot be read (a
    relative orbit that is missing, not an integer or outside 1..143)."""
    day = utc_day(sensing)
    ro = pd.to_numeric(pd.Series(np.asarray(relative_orbit, dtype=object)), errors="coerce")
    ok = (ro.notna() & (ro == ro.round()) & (ro >= 1) & (ro <= N_RELATIVE_ORBITS)).to_numpy()
    orb = np.where(ok, "R" + ro.where(ok, 0).astype(int).astype(str).str.zfill(3).to_numpy(), MISSING)
    return (day.fillna(MISSING) + "|" + pd.Series(orb)).to_numpy()


def keyed(keys) -> np.ndarray:
    return np.array([MISSING not in str(k).split("|") for k in np.asarray(keys)], bool)


def row_keys(df: pd.DataFrame) -> np.ndarray:
    missing = [c for c in KEY_COLS if c not in df.columns]
    if missing:
        raise CellError(f"the table has no {missing} column: scene keys cannot be formed (amendment §1.6)")
    return scene_key(df["item_id"].to_numpy(), df["sensing_time_utc"].to_numpy())


def keys_of(df: pd.DataFrame, kind: str = "scene") -> np.ndarray:
    """Keys of a frame of chips or rows: ``scene`` (MGRS tile, sensing date; §1.6) or ``orbit`` (sensing date,
    relative orbit; R-9c). A missing key column is an error, never a silent ``NA``."""
    if kind == "scene":
        return row_keys(df)
    if kind == "orbit":
        missing = [c for c in ORBIT_KEY_COLS if c not in df.columns]
        if missing:
            raise CellError(f"the table has no {missing} column: R-9c keys cannot be formed")
        return orbit_key(df["sensing_time_utc"].to_numpy(), df["relative_orbit"].to_numpy())
    raise CellError(f"unknown key kind {kind!r}; one of {KEY_KINDS}")


def r6_dev_mask(dev: pd.DataFrame) -> np.ndarray:
    """R-6: the non-protected, non-buffer development rows of every role and year (added rows included)."""
    missing = [c for c in ("protected", "buffer_excluded") if c not in dev.columns]
    if missing:
        raise CellError(f"the development table has no {missing} column: the R-6 reference set cannot be formed")
    return ~dev["protected"].to_numpy(bool) & ~dev["buffer_excluded"].to_numpy(bool)


def reference_set_r6(dev: pd.DataFrame, context: pd.DataFrame, ssl: pd.DataFrame, kind: str = "scene"
                     ) -> tuple[set, dict]:
    """The §1.6 reference set under R-6 (lead ruling 2026-12-14): the keys of (1) every non-protected, non-buffer
    development row of every role and year (``dev``: key columns plus ``protected`` and ``buffer_excluded``),
    (2) the development context chips (``context``) and (3) the SSL manifest chips (``ssl``); each part is a frame
    of chip key columns. All three parts are required (``None`` is refused; an empty frame is counted as empty).
    ``kind``: ``scene`` (§1.6) or ``orbit`` (R-9c). Returns (keys, counts)."""
    parts = {"dev_rows": dev, "context_chips": context, "ssl_chips": ssl}
    none = [k for k, v in parts.items() if v is None]
    if none:
        raise CellError(f"R-6 reference set: part(s) {none} not given; every chip read in fitting, selection, "
                        "calibration or pretraining is in the set")
    ref: set = set()
    rec = {"rule": "R-6 (O30 F1; lead ruling 2026-12-14): non-protected, non-buffer dev_v5m rows of every role "
                   "and year + their context chips + the SSL manifest chips", "key": kind, "parts": {}}
    for name, df in parts.items():
        if name == "dev_rows":
            m = r6_dev_mask(df)
            rec["parts"][name] = {"n_table_rows": int(len(df)), "n_protected_or_buffer_left_out": int((~m).sum())}
            df = df[m]
        else:
            rec["parts"][name] = {}
        keys = keys_of(df, kind) if len(df) else np.array([], dtype=object)
        ok = keyed(keys)
        got = set(keys[ok])
        rec["parts"][name].update(n_chips=int(len(df)), n_without_key=int((~ok).sum()), n_keys=int(len(got)),
                                  n_keys_new=int(len(got - ref)))
        ref |= got
    rec["n_reference_keys"] = int(len(ref))
    return ref, rec


def disjoint_by_target(keys, blocks, target_rows: dict, reference: set) -> tuple[str, dict]:
    """§1.6 from keys: for each target, the rows whose keys name the target (``target_rows[t]``, a bool mask over
    ``keys``), their rows and role blocks, and how many are disjoint from ``reference``. The decision is
    :func:`primary_cell` on the chl-a rows. Returns (decision, record)."""
    keys, blocks = np.asarray(keys), np.asarray(blocks)
    if PRIMARY_TARGET not in target_rows:
        raise CellError("the §1.6 rule needs the chl-a cell")
    flag, rec_all = scene_disjoint(keys, reference)
    out = {"all_rows_any_target": {**rec_all, **cell_shares(flag, blocks)}, "per_target": {}}
    for t, m in target_rows.items():
        m = np.asarray(m, bool)
        if len(m) != len(keys):
            raise CellError(f"target mask {t!r} has {len(m)} entries for {len(keys)} rows")
        out["per_target"][t] = {**cell_shares(flag[m], blocks[m]), "n_without_key": int((~keyed(keys[m])).sum())}
    m = np.asarray(target_rows[PRIMARY_TARGET], bool)
    decision, rec = primary_cell(flag[m], blocks[m])
    out["decision"] = decision
    out["decision_counts"] = rec
    return decision, out


def cell_shares(disjoint, blocks) -> dict:
    """Rows and role blocks of a cell and of its disjoint subset, with the shares (counts only)."""
    disjoint, blocks = np.asarray(disjoint, bool), np.asarray(blocks)
    n, nb = len(disjoint), len(np.unique(blocks))
    nd, nbd = int(disjoint.sum()), len(np.unique(blocks[disjoint]))
    return {"n_rows": n, "n_blocks": nb, "n_rows_scene_disjoint": nd, "n_blocks_scene_disjoint": nbd,
            "row_share": nd / n if n else None, "block_share": nbd / nb if nb else None}


def reference_scenes(dev: pd.DataFrame, fit_scheme: str) -> tuple[set, dict]:
    """SUPERSEDED for §1.6 by R-6 (O30 F1): scene keys of the fit-cell and inner-cell rows only. Kept so that
    existing callers import; it is not the §1.6 reference set (use :func:`reference_set_r6`), and the split report's
    decision never calls it. Scene keys of every fit-cell and inner-cell row of the development table (any target,
    any water type, added rows included) under the arms' fit scheme. Returns (keys, counts)."""
    fit, inner = F1.fit_and_inner(dev, fit_scheme)
    m = np.asarray(fit, bool) | np.asarray(inner, bool)
    keys = row_keys(dev[m])
    ok = keyed(keys)
    return set(keys[ok]), {"n_reference_rows": int(m.sum()), "n_reference_rows_without_key": int((~ok).sum()),
                           "n_reference_scenes": int(len(set(keys[ok]))), "fit_scheme": fit_scheme}


def scene_disjoint(keys, reference: set) -> tuple[np.ndarray, dict]:
    """True where the row's key is not in ``reference`` (the R-6 set of :func:`reference_set_r6` for §1.6; works
    for either key kind). A row without a key is not disjoint."""
    keys = np.asarray(keys)
    ok = keyed(keys)
    flag = ok & ~np.fromiter((k in reference for k in keys), bool, len(keys))
    return flag, {"n": int(len(keys)), "n_without_key": int((~ok).sum()), "n_scene_disjoint": int(flag.sum())}


def primary_cell(disjoint, blocks) -> tuple[str, dict]:
    """§1.6 on the chl-a rows of ``testxarchive_lake``: the scene-disjoint subset is the primary cell if it keeps
    at least 60 % of the rows and at least 80 % of the role blocks; otherwise all rows. Counts only. The thresholds
    are compared in exact integer arithmetic (5 * kept >= 3 * n and 5 * kept blocks >= 4 * blocks)."""
    disjoint, blocks = np.asarray(disjoint, bool), np.asarray(blocks)
    if not len(disjoint) or len(disjoint) != len(blocks):
        raise CellError("the primary-cell rule needs the chl-a rows of the cell and their role blocks")
    n, nb = len(disjoint), len(np.unique(blocks))
    nd, nbd = int(disjoint.sum()), len(np.unique(blocks[disjoint]))
    rec = {"n_rows": n, "n_blocks": nb, "n_rows_scene_disjoint": nd, "n_blocks_scene_disjoint": nbd,
           "row_share": nd / n, "block_share": nbd / nb, "min_row_share": MIN_ROW_SHARE,
           "min_block_share": MIN_BLOCK_SHARE}
    ok = (_ROW_FRAC[1] * nd >= _ROW_FRAC[0] * n) and (_BLOCK_FRAC[1] * nbd >= _BLOCK_FRAC[0] * nb)
    return ("scene_disjoint" if ok else "all_rows"), rec


def train_points(dev: pd.DataFrame) -> pd.DataFrame:
    """Coordinates of the train-role development rows (§6.4: "> 10 km from any train-role point")."""
    return dev.loc[dev["role"].astype(str) == "train", ["lat", "lon"]].drop_duplicates().reset_index(drop=True)


def dist_train_km(df: pd.DataFrame, train: pd.DataFrame) -> np.ndarray:
    if not len(train):
        raise CellError("no train-role point")
    return np.asarray(nearest_distance_km(df["lat"], df["lon"], train["lat"], train["lon"]), float)
