# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""SENTINEL-Lite round 4, candidate C1 HistLite: the site's own earlier NAIP cycles (imagery only).

Scope (entry 24 §24.8, reconciled 2026-12-15): this development code extracts history chips for national-2b
``train``, ``val``, ``val_n`` and VAL-PM7 sites only; every site table passes ``r4.assert_disjoint`` (lock 03). FRESH-S
history (imagery only) is extracted by the same functions only AFTER the lead's stamp of entry 24 and BEFORE the
FREEZE, under the look's code pin; before that, FRESH-S history COVERAGE (gate G2) is counted from the NAIP
catalogue alone, label-free. Radiometric standardisation (per band, by each chip's own DOQQ ``{band}_mean`` /
``{band}_std``) is applied at training/look time; this module stores the raw chips and the DOQQ statistics.

History chip: every Planetary Computer ``naip`` item 2010-2023 whose footprint contains the site and whose year is
strictly earlier than a labelled chip's NAIP year at that site, at most ``MAX_CYCLES`` most recent such years per
labelled chip (one item per acquisition date: the most interior DOQQ, ``naip.sites_in_items``). Each chip is read
at native GSD over a fixed 256 m x 256 m footprint centred on the site and area-resampled to a common 1.0 m grid
(256 x 256), so every history chip covers the footprint of any labelled chip (<= 256 m at 1.0 m native). Training
code centre-crops it to the labelled chip's footprint. No WQP row and no label value is read.
"""

from __future__ import annotations

import json
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from ...core import paths
from . import r4 as R4

ROOT = Path("/shared/data03/bcheng/lite_r4/history")
CATALOG_ITEMS = paths.interim("naip_catalog") / "wqp_sites" / "items.jsonl"   # read only
FOOTPRINT_M = 256.0
OUT_GSD = 1.0
OUT_PX = 256
MAX_CYCLES = 4
DEV_ROLES = ("train", "val", "val_n")


def point_keys(lon, lat) -> np.ndarray:
    from ..orbit.split import point_key

    return np.asarray(point_key(np.asarray(lon, float), np.asarray(lat, float))).astype(str)


def load_catalog() -> tuple[pd.DataFrame, dict[str, dict]]:
    """The cached NAIP items (2010-2023) intersecting WQP sites: a catalogue frame for ``naip.sites_in_items`` and
    the full items by id. The cache is read, never written."""
    from ...data.sources import stac as S

    rows, items = [], {}
    with open(CATALOG_ITEMS) as fh:
        for line in fh:
            it = json.loads(line)
            if it["id"] in items:
                continue
            p = it["properties"]
            items[it["id"]] = it
            rows.append({"item_id": it["id"], "year": int(p.get("naip:year") or str(p["datetime"])[:4]),
                         "date": S.naip_acquisition_date(it), "gsd": p.get("gsd"),
                         "geometry": json.dumps(it["geometry"])})
    return pd.DataFrame(rows), items


def dev_chips() -> pd.DataFrame:
    """Labelled development chips (keys only): national-2b train/val/val_n and VAL-PM7."""
    k = R4.with_roles(R4.read_keys(), R4.chip_roles())
    d = k[k["role"].isin(DEV_ROLES)][["naip_chip_id", "site_id", "lat", "lon", "naip_year", "role"]]
    v = R4.load_dev_analogue()[["naip_chip_id", "site_id", "lat", "lon", "naip_year"]].assign(role="valpm7")
    out = pd.concat([d, v], ignore_index=True).drop_duplicates("naip_chip_id")
    R4.assert_disjoint(out[["naip_chip_id", "site_id", "lat", "lon"]], "C1 history: development chips")
    return out.reset_index(drop=True)


def fresh_chips() -> pd.DataFrame:
    """FRESH-S chip keys, for the label-free G2 coverage count only (no extraction)."""
    return R4.load_lock()["keys"][["naip_chip_id", "site_id", "lat", "lon", "naip_year"]].assign(role="fresh_s")


def history_pairs(chips: pd.DataFrame, cat: pd.DataFrame, max_cycles: int = MAX_CYCLES) -> pd.DataFrame:
    """Per labelled chip: the history items (earlier years, most recent ``max_cycles`` years, one item per date)."""
    from ...data.naip import sites_in_items

    c = chips.assign(point_key=point_keys(chips["lon"], chips["lat"]))
    sites = c.drop_duplicates("point_key")[["point_key", "lat", "lon"]]
    si = sites_in_items(sites, cat)
    m = c.merge(si, on="point_key", suffixes=("", "_hist"))
    m = m[m["naip_year_hist"].astype(int) < m["naip_year"].astype(int)]
    m = m.sort_values(["naip_chip_id", "naip_year_hist", "naip_date"], ascending=[True, False, False])
    keep_years = m.drop_duplicates(["naip_chip_id", "naip_year_hist"]).groupby("naip_chip_id").head(max_cycles)
    keep = m.merge(keep_years[["naip_chip_id", "naip_year_hist"]], on=["naip_chip_id", "naip_year_hist"])
    keep = keep.drop_duplicates(["naip_chip_id", "naip_year_hist"])
    return keep[["naip_chip_id", "site_id", "point_key", "lat", "lon", "naip_year", "role", "item_id",
                 "naip_year_hist", "naip_date"]].reset_index(drop=True)


def coverage(chips: pd.DataFrame, pairs: pd.DataFrame, unit_col: str | None = None) -> dict:
    """G2: share of units (water bodies) with >= 1 chip that has >= 1 earlier cycle; and of chips."""
    has = set(pairs["naip_chip_id"])
    c = chips.assign(has=chips["naip_chip_id"].isin(has))
    out = {"chips": int(len(c)), "chips_with_history": int(c["has"].sum()),
           "chip_share": round(float(c["has"].mean()) if len(c) else 0.0, 4)}
    if unit_col:
        u = c.groupby(unit_col)["has"].any()
        out.update({"units": int(len(u)), "units_with_history": int(u.sum()),
                    "unit_share": round(float(u.mean()) if len(u) else 0.0, 4)})
    return out


def resample_to_grid(a: np.ndarray, gsd: float) -> np.ndarray:
    """(4, n, n) uint8 at native ``gsd`` over FOOTPRINT_M -> (4, 256, 256) uint8 at 1.0 m by area averaging; a
    1.0-m cell with any outside-image (all-zero) native pixel becomes 0."""
    from PIL import Image

    if abs(gsd - OUT_GSD) < 1e-6 and a.shape[-1] == OUT_PX:
        return a
    valid = (a > 0).any(axis=0).astype(np.float32)
    out = np.stack([np.asarray(Image.fromarray(b.astype(np.float32), mode="F").resize((OUT_PX, OUT_PX),
                                                                                      Image.BOX)) for b in a])
    v = np.asarray(Image.fromarray(valid, mode="F").resize((OUT_PX, OUT_PX), Image.BOX))
    out = np.rint(out).clip(0, 255).astype(np.uint8)
    out[:, v < 0.999] = 0
    return out


def extract(req: pd.DataFrame, items: dict[str, dict], workers: int = 4, log=print,
            deadline: float | None = None) -> dict:
    """``req``: request_key, item_id, lon, lat (+ passthrough). Writes chips to ``ROOT/store`` and per-DOQQ scene
    statistics to ``ROOT/naip_scene_stats.parquet`` (the national build's statistics function)."""
    from ...data import chips as C
    from ...data import naip as N
    from ...data.sources import stac as S

    ROOT.mkdir(parents=True, exist_ok=True)
    sem = {**N.NAIP_SEMANTICS, "grid": f"history chip: native NAIP read over {FOOTPRINT_M:.0f} m x {FOOTPRINT_M:.0f} m "
                                       f"centred on the site, area-resampled to {OUT_GSD} m, {OUT_PX}x{OUT_PX}; "
                                       "a cell with any outside-image native pixel is 0"}
    w = C.ChipWriter(ROOT / "store", layers=N.NAIP_LAYERS, dtype="uint8", semantics=sem)
    stats_path = ROOT / "naip_scene_stats.parquet"
    stats = pd.read_parquet(stats_path) if stats_path.exists() else pd.DataFrame()
    have = set(stats["naip_item_id"]) if len(stats) else set()
    lock = threading.Lock()
    counts: dict = defaultdict(int)
    new_stats: list[dict] = []
    todo = req[~req["request_key"].map(w.is_done) & req["item_id"].isin(items.keys())]
    groups = list(todo.groupby("item_id"))
    log(f"history extraction: {len(todo)} requests in {len(groups)} DOQQs")

    def task(iid: str, g: pd.DataFrame):
        if deadline is not None and time.time() > deadline:      # job budget reached: leave for the next segment
            with lock:
                counts["deferred"] += len(g)
            return
        item = items[iid]
        meta = [c for c in g.columns if c != "request_key"]
        try:
            if iid not in have:
                st = S.naip_scene_stats(item)
                with lock:
                    new_stats.append(st)
                    have.add(iid)
            gsd = float(item["properties"].get("gsd") or 1.0)
            size = int(round(FOOTPRINT_M / gsd))
            pts = list(zip(g["lon"].astype(float), g["lat"].astype(float)))
            arrs, grids, info = S.read_naip_chips(item, pts, size)
            for (k, (_, r)), a, gr in zip(zip(g["request_key"], g.iterrows()), arrs, grids):
                b = resample_to_grid(a, float(info["gsd"]))
                row = {**{c: r[c] for c in meta}, "naip_item_id": iid, "naip_date": S.naip_acquisition_date(item),
                       "gsd_native_m": info["gsd"], "gsd_m": OUT_GSD, "chip_crs": gr.crs, "chip_left": gr.bounds[0],
                       "chip_top": gr.bounds[3], "native_px": size, **N.naip_chip_features(b)}
                if (b[:, OUT_PX // 2, OUT_PX // 2] == 0).all():
                    w.add(k, None, row, status="outside_image")
                    counts["outside_image"] += 1
                else:
                    w.add(k, b, row, status="ok")
                    counts["ok"] += 1
        except Exception as e:  # noqa: BLE001 — recorded per request, never silent
            for k in g["request_key"]:
                w.add(k, None, {"naip_item_id": iid}, status=f"error:{type(e).__name__}:{str(e)[:120]}")
            counts["error"] += len(g)

    def flush_stats():
        nonlocal stats
        with lock:
            if new_stats:
                stats = pd.concat([stats, pd.DataFrame(new_stats)], ignore_index=True) if len(stats) \
                    else pd.DataFrame(new_stats)
                new_stats.clear()
                C.normalise_columns(stats).to_parquet(stats_path, index=False)

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(task, iid, g) for iid, g in groups]
        for n, fu in enumerate(as_completed(futs), 1):
            fu.result()
            if n % 50 == 0:
                log(f"history DOQQs {n}/{len(groups)} ({n / (time.time() - t0) * 3600:.0f}/h) {dict(counts)}")
                flush_stats()
    w.flush()
    flush_stats()
    return dict(counts)
