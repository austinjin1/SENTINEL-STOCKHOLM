# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""SENTINEL-Lite round 4, candidate C1 HistLite: training-time code (entry 24 §24.8, stamp row ``a3d966ccd489``).

This module is the *training-time* half of C1. The *extraction* half is ``r4hist.py`` (pinned, unchanged here).
Stamp condition 6: this file and ``scripts/train/lite_r4_c1_train.py`` get their own code pin and an independent
review before any C1 fit is registered.

What §24.8 fixes, and what this module therefore does:

* **Input, 13 channels** per labelled chip, in this order:
  ``labelled (4) | history median (4) | difference (4) | validity (1)``.
  - every chip, labelled and history, is standardised per band by *its own DOQQ*'s ``{band}_mean`` / ``{band}_std``
    (``naip_scene_stats``; a 1/16-decimated whole-DOQQ read);
  - a history chip is stored on the 256 m / 1.0 m / 256 px grid of ``r4hist``; at training time it is centre-cropped
    to the labelled chip's own footprint (``256 * gsd_m`` metres) and bilinearly resized to 256 x 256;
  - the **median** channel is the per-pixel median of the standardised history chips over *valid* pixels;
  - the **difference** channel is the standardised labelled chip minus that median (0 where no cycle is valid);
  - **validity** is 1 where at least one history cycle is valid, else 0. Outside-image pixels stay 0.
* **Missing history:** all nine history channels are 0 and the row's ``has_hist`` indicator is 0. The indicator is
  given to the residual head (one extra context input), never to the image branch. P2 (river) rows get no history.
* **Architecture:** :class:`HistLite` is ``r3dec_cf``'s ``AnchorLite`` (S6/S8 anchor, bounded residual, no context
  in the image branch, KD 0) with the MobileNetV4-S stem widened to 13 input channels. The widened stem is
  initialised from the warm-start checkpoint: the labelled block copies the leader's RGBN filters, the median block
  copies them too, and the difference and validity blocks start at **zero**, so the fit starts exactly at the
  leader's function (``r3dec_cf``'s warm start) on the labelled channels alone.
* **Configurations:** ``C1a`` = up to the 4 most recent earlier cycles, ``C1b`` = the 2 most recent.
* **Ablation:** median, difference and validity channels zeroed. This is **not C0**: its labelled input is
  DOQQ-standardised while C0 takes raw DN.

The training loop, loss, augmentation, optimiser, schedule and seeds are ``fit.py``'s, imported, not copied: only
the forward pass differs (13 channels and the extra head input), so the loop is re-implemented around
``fit.total_loss`` / ``fit.geometric`` / ``fit.radiometric`` / ``fit._param_groups`` / ``fit._lr_lambda``.
Augmentation: the geometric transform is applied jointly to the labelled chip, the history median and the validity
channel (they share a pixel grid); the radiometric transform is applied to the labelled DN only, as in
``r3dec_cf`` — the history median is already per-DOQQ standardised and carries no vendor colour balance to perturb.

No label value of FRESH-S is read anywhere in this module.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn

from ...core import paths
from . import fit as FT
from . import nets as NN
from . import r4 as R4
from . import r4hist as H

ROOT = Path("/shared/data03/bcheng/lite_r4/c1")
BANDS = ("red", "green", "blue", "nir")              # aligned with data.naip.NAIP_LAYERS = R, G, B, NIR
IN_CH = 13
N_HIST_CH = 9                                        # median (4) + difference (4) + validity (1)
CONFIGS = {"C1a": 4, "C1b": 2}                       # §24.8: most recent earlier cycles kept
OUT_PX = H.OUT_PX
VALID_FRAC = 0.999                                   # a resampled cell is valid only if (almost) fully inside
# Review finding R2-2: statuses that are a permanent property of the imagery, not a fault. Everything else that is
# not "ok" is a fault (an environment or code failure) and is held to FAULT_CEILING, a declared share of the
# requested cycles, above which the C1 inputs refuse to build.
PERMANENT_STATUS = ("outside_image",)
FAULT_CEILING = 0.002


class C1Error(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------ history assembly
def scene_stats(path) -> pd.DataFrame:
    """DOQQ statistics indexed by ``naip_item_id`` (one row per DOQQ; duplicates are an error)."""
    st = pd.read_parquet(path)
    if st["naip_item_id"].duplicated().any():
        raise C1Error(f"{path} holds duplicate naip_item_id rows")
    return st.set_index("naip_item_id")


def band_mean_std(st: pd.DataFrame, item_ids) -> tuple[np.ndarray, np.ndarray]:
    """(n, 4) DOQQ means and standard deviations in NAIP band order for ``item_ids``; a missing DOQQ is an error."""
    sub = st.reindex(pd.Index(np.asarray(item_ids).astype(str)))
    miss = sub.index[sub[[f"{b}_mean" for b in BANDS]].isna().any(axis=1)]
    if len(miss):
        raise C1Error(f"{len(miss)} DOQQ(s) without statistics, e.g. {list(miss[:3])}")
    mean = sub[[f"{b}_mean" for b in BANDS]].to_numpy(np.float32)
    std = sub[[f"{b}_std" for b in BANDS]].to_numpy(np.float32)
    if (std <= 0).any():
        raise C1Error("a DOQQ standard deviation is not positive")
    return mean, std


def standardise(chip: np.ndarray, mean: np.ndarray, std: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(4, H, W) uint8 DN -> standardised float32 and the (H, W) validity mask. Outside-image pixels (0 in every
    band, the store's own convention) are 0 after standardisation and invalid."""
    valid = (chip > 0).any(axis=0)
    x = (chip.astype(np.float32) - mean.reshape(4, 1, 1)) / std.reshape(4, 1, 1)
    x[:, ~valid] = 0.0
    return x, valid


def crop_resize(x: np.ndarray, valid: np.ndarray, gsd_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Centre-crop a history chip (256 m over 256 px at 1.0 m) to the labelled chip's footprint
    (``256 * gsd_m`` metres) and bilinearly resize both it and its validity to 256 x 256 (§24.8)."""
    if not (0.0 < gsd_m <= H.FOOTPRINT_M / OUT_PX + 1e-9):
        raise C1Error(f"labelled GSD {gsd_m} m does not fit the {H.FOOTPRINT_M:.0f} m history footprint")
    n = int(round(OUT_PX * float(gsd_m) / H.OUT_GSD))                 # crop side in history pixels
    n = max(8, min(OUT_PX, n))
    o = (OUT_PX - n) // 2
    xc = torch.from_numpy(np.ascontiguousarray(x[:, o:o + n, o:o + n]))[None]
    vc = torch.from_numpy(np.ascontiguousarray(valid[o:o + n, o:o + n].astype(np.float32)))[None, None]
    if n != OUT_PX:
        xc = Fn.interpolate(xc, size=(OUT_PX, OUT_PX), mode="bilinear", align_corners=False, antialias=False)
        vc = Fn.interpolate(vc, size=(OUT_PX, OUT_PX), mode="bilinear", align_corners=False, antialias=False)
    return xc[0].numpy(), (vc[0, 0].numpy() >= VALID_FRAC)


def row_pairs(rows: pd.DataFrame, pairs: pd.DataFrame, max_cycles: int) -> dict[str, list[tuple[str, str]]]:
    """``{naip_chip_id: [(request_key, history item id), ...]}``, the ``max_cycles`` most recent earlier cycles,
    newest first. ``pairs`` is ``history/pairs_dev.parquet``."""
    if max_cycles < 1:
        raise C1Error("max_cycles must be >= 1")
    p = pairs[pairs["naip_chip_id"].astype(str).isin(set(rows["naip_chip_id"].astype(str)))].copy()
    p["naip_chip_id"] = p["naip_chip_id"].astype(str)
    p = p.sort_values(["naip_chip_id", "naip_year_hist", "naip_date"], ascending=[True, False, False])
    # §24.8 "one item per year": r4hist.history_pairs already drops duplicates, but C1 does not take that on trust
    # (review finding 5) — a second item of the same year would silently enter the median.
    dup = p.duplicated(["naip_chip_id", "naip_year_hist"]).sum()
    if dup:
        raise C1Error(f"pairs_dev.parquet holds {int(dup)} (chip, year) duplicates: §24.8 fixes one item per year")
    p = p.groupby("naip_chip_id").head(max_cycles)
    over = p.groupby("naip_chip_id").size().max() if len(p) else 0
    if over and int(over) > max_cycles:
        raise C1Error(f"a chip kept {int(over)} cycles against the cap of {max_cycles}")
    p["request_key"] = p["point_key"].astype(str) + "|" + p["item_id"].astype(str)
    out: dict[str, list[tuple[str, str]]] = {}
    for cid, g in p.groupby("naip_chip_id"):
        out[str(cid)] = list(zip(g["request_key"].astype(str), g["item_id"].astype(str)))
    return out


def build_history(rows: pd.DataFrame, *, max_cycles: int, out_dir: Path, log=print) -> dict:
    """Write the history median, its validity and the ``has_hist`` indicator for ``rows`` (v2 frame order) to
    ``out_dir`` as memmaps, and return the counts. Rows off the national track, or without an extracted earlier
    cycle, get zeros and ``has_hist = 0``."""
    from ...data.chips import ChipStore

    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    med_p, val_p = out_dir / "hist_median.f16.npy", out_dir / "hist_valid.u8.npy"
    med = np.lib.format.open_memmap(med_p, mode="w+", dtype=np.float16, shape=(n, 4, OUT_PX, OUT_PX))
    val = np.lib.format.open_memmap(val_p, mode="w+", dtype=np.uint8, shape=(n, OUT_PX, OUT_PX))
    has = np.zeros(n, np.uint8)
    n_cycles = np.zeros(n, np.int16)

    store = ChipStore(H.ROOT / "store")
    st = scene_stats(H.ROOT / "naip_scene_stats.parquet")
    pairs = pd.read_parquet(H.ROOT / "pairs_dev.parquet")
    want = row_pairs(rows, pairs, max_cycles)
    ix_all = store.index
    ix = ix_all[ix_all["status"] == "ok"]
    key_of = dict(zip(ix["request_key"].astype(str), ix["chip_id"].astype(str)))
    have_req = set(key_of)
    # Review finding R2-2: ``error:*`` is NOT a data outcome and must not be waved through. Only the statuses in
    # PERMANENT_STATUS are permanent properties of the imagery; every other non-ok status is a fault (the
    # ModuleNotFoundError rows of 2026-12-15 are the example) and is counted, itemised and held to a ceiling.
    status_of = {k: s for k, s in zip(ix_all["request_key"].astype(str), ix_all["status"].astype(str))
                 if k not in have_req}       # an ok row anywhere wins over a non-ok row for the same request
    counts = {"rows": n, "rows_national": 0, "rows_with_pairs": 0, "rows_with_history": 0,
              "cycles_used": 0, "cycles_requested": 0, "cycles_not_extracted": 0, "cycles_permanent_not_ok": 0,
              "cycles_fault_not_ok": 0, "cycles_not_ok_by_status": {}, "cycles_all_invalid": 0}
    cid_all = rows["naip_chip_id"].astype(str).to_numpy()
    track = rows["track"].astype(str).to_numpy()
    gsd_all = rows["gsd_m"].to_numpy(float)
    t0 = time.time()
    for i in range(n):
        if track[i] != "national":
            continue
        counts["rows_national"] += 1
        want_i = want.get(cid_all[i], [])
        counts["cycles_requested"] += len(want_i)
        if not want_i:
            continue
        counts["rows_with_pairs"] += 1
        xs, vs = [], []
        for rk, iid in want_i:
            if rk not in have_req:
                st_rk = status_of.get(rk)
                if st_rk is None:
                    counts["cycles_not_extracted"] += 1
                else:
                    counts["cycles_not_ok_by_status"][st_rk] = counts["cycles_not_ok_by_status"].get(st_rk, 0) + 1
                    counts["cycles_permanent_not_ok" if st_rk in PERMANENT_STATUS else "cycles_fault_not_ok"] += 1
                continue
            chip = store.load(key_of[rk])
            m, s = band_mean_std(st, [iid])
            x, v = standardise(np.asarray(chip), m[0], s[0])
            if not v.any():
                counts["cycles_all_invalid"] += 1
                continue
            x, v = crop_resize(x, v, float(gsd_all[i]))
            if not v.any():
                counts["cycles_all_invalid"] += 1
                continue
            xs.append(x)
            vs.append(v)
        if not xs:
            continue
        X = np.stack(xs)                                   # (k, 4, 256, 256)
        V = np.stack(vs)                                   # (k, 256, 256)
        Xm = np.where(V[:, None, :, :], X, np.nan)
        with np.errstate(all="ignore"):
            m_px = np.nanmedian(Xm, axis=0)
        any_valid = V.any(axis=0)
        m_px[:, ~any_valid] = 0.0
        med[i] = m_px.astype(np.float16)
        val[i] = any_valid.astype(np.uint8)
        has[i] = 1
        n_cycles[i] = len(xs)
        counts["rows_with_history"] += 1
        counts["cycles_used"] += len(xs)
        if (i + 1) % 1000 == 0:
            log(f"history median {i + 1}/{n} ({(i + 1) / max(time.time() - t0, 1e-9) * 3600:.0f}/h) "
                f"with_history={counts['rows_with_history']}")
    med.flush()
    val.flush()
    np.save(out_dir / "has_hist.u8.npy", has)
    np.save(out_dir / "n_cycles.i16.npy", n_cycles)
    store.close()
    # uid.json is written last and is what load_history keys on, so a directory left by either refusal below cannot
    # be used by a fit; it is rebuilt with --rebuild once the extraction is finished.
    if counts["cycles_not_extracted"]:
        raise C1Error(f"{counts['cycles_not_extracted']} requested cycles were not in the store: the C1 inputs are "
                      "not built from a part-extracted store")
    req_cycles = max(counts["cycles_requested"], 1)
    if counts["cycles_fault_not_ok"] > FAULT_CEILING * req_cycles:
        raise C1Error(
            f"{counts['cycles_fault_not_ok']} of {counts['cycles_requested']} requested cycles failed with a FAULT "
            f"status (not a property of the imagery), above the declared ceiling of {FAULT_CEILING:.1%}: "
            f"{counts['cycles_not_ok_by_status']}. Repair the store (drop the faulty index rows so the extractor "
            "retries them) before building the C1 inputs.")
    (out_dir / "inputs_sha256.json").write_text(json.dumps(input_hashes(), indent=1))
    (out_dir / "uid.json").write_text(json.dumps(rows["uid"].astype(str).tolist()))
    counts["seconds"] = round(time.time() - t0, 1)
    counts["max_cycles"] = int(max_cycles)
    counts["mean_cycles_where_present"] = round(float(n_cycles[has == 1].mean()) if has.any() else 0.0, 3)
    return counts


def input_hashes() -> dict:
    """sha256 of every history artefact the C1 inputs are built from, so a fit records what it consumed.

    ``plan.json`` hashes ``requests.parquet`` only; ``pairs_dev.parquet`` and ``naip_scene_stats.parquet`` are not
    in any code pin (review finding 5), so their hashes are recorded here and written beside the built medians."""
    out = {}
    for name in ("requests.parquet", "pairs_dev.parquet", "plan.json", "store/layers.json"):
        p = H.ROOT / name
        if p.is_file():
            out[name] = R4.sha256_file(p)
    # review finding R2-7: naip_scene_stats.parquet is SHARED and grows as the extraction (and, after the stamp, the
    # FRESH-S extraction) appends DOQQs, so hashing the whole file would invalidate every development history
    # directory for a change that cannot touch a development row. Hash the consumed subset instead: the DOQQ
    # statistics of exactly the items in pairs_dev, in item order, to 6 decimals.
    st = scene_stats(H.ROOT / "naip_scene_stats.parquet")
    items = sorted(set(pd.read_parquet(H.ROOT / "pairs_dev.parquet")["item_id"].astype(str)))
    have = [i for i in items if i in st.index]
    cols = [f"{b}_{s}" for b in BANDS for s in ("mean", "std")]
    blob = "|".join(f"{i}:" + ",".join(f"{v:.6f}" for v in st.loc[i, cols].to_numpy(float)) for i in have)
    out["naip_scene_stats.consumed"] = hashlib.sha256(blob.encode()).hexdigest()
    out["naip_scene_stats.consumed_doqqs"] = len(have)
    out["naip_scene_stats.requested_doqqs"] = len(items)
    plan = json.loads((H.ROOT / "plan.json").read_text())
    if out.get("requests.parquet") != plan["requests_sha256"]:
        raise C1Error("requests.parquet differs from the registered C1 history plan")
    out["plan_code_pin_sha256"] = plan["code_pin_sha256"]
    out["index_parts"] = sorted(p.name for p in (H.ROOT / "store" / "index").glob("part-*.parquet"))
    out["shards"] = sorted(p.name for p in (H.ROOT / "store" / "shards").glob("shard-*.npz"))
    return out


def store_state() -> dict:
    """What the history chip store actually holds now, counted from its index (never assumed)."""
    from ...data.chips import read_index_parts

    req = pd.read_parquet(H.ROOT / "requests.parquet")
    ix = read_index_parts(H.ROOT / "store")
    attempted = set(ix["request_key"].astype(str)) if len(ix) else set()
    ok = set(ix.loc[ix["status"] == "ok", "request_key"].astype(str)) if len(ix) else set()
    keys = set(req["request_key"].astype(str))
    by_status: dict[str, int] = {}
    if len(ix):
        sub = ix[ix["request_key"].astype(str).isin(keys) & ~ix["request_key"].astype(str).isin(ok)]
        by_status = {str(k): int(v) for k, v in sub["status"].astype(str).value_counts().items()}
    fault = sum(v for k, v in by_status.items() if k != "ok" and k not in PERMANENT_STATUS)
    return {"requests": int(len(keys)), "attempted": int(len(keys & attempted)), "ok": int(len(keys & ok)),
            "not_attempted": int(len(keys - attempted)), "attempted_not_ok": int(len((keys & attempted) - ok)),
            "not_ok_by_status": by_status, "fault_not_ok": int(fault),
            "fault_share": round(fault / max(len(keys), 1), 5), "fault_ceiling": FAULT_CEILING,
            "doqqs": int(req["item_id"].nunique()),
            "doqqs_attempted": int(ix.loc[ix["request_key"].astype(str).isin(keys), "item_id"].nunique())
            if len(ix) and "item_id" in ix.columns else None}


def assert_store_complete() -> dict:
    """Refuse to build C1 inputs from a part-extracted store (review finding 3).

    A row whose earlier cycles are merely *not yet extracted* would silently become a ``has_hist = 0`` row, and
    :func:`build_history` freezes its output directory, so the deficit would never be noticed again. Every request of
    ``requests.parquet`` must therefore have been attempted; a request that was attempted and failed is a recorded
    outcome (``status`` begins with ``error:`` or is ``outside_image``) and does not block."""
    st = store_state()
    if st["not_attempted"]:
        raise C1Error(f"the history store has {st['not_attempted']} of {st['requests']} requests not yet attempted: "
                      "finish build_lite_r4_history.py extract before building the C1 inputs "
                      f"(attempted {st['attempted']}, ok {st['ok']})")
    if st["fault_share"] > FAULT_CEILING:
        raise C1Error(f"{st['fault_not_ok']} of {st['requests']} requests carry a FAULT status "
                      f"({st['fault_share']:.3%} > {FAULT_CEILING:.1%}): {st['not_ok_by_status']}. These are not "
                      "properties of the imagery; drop their index rows so the extractor retries them.")
    return st


@dataclass
class HistInputs:
    """The C1 history side of one row frame, aligned with a :class:`fit.Tensors` built from the same rows."""
    med: np.ndarray                     # float16 (N, 4, 256, 256) memmap: standardised per-pixel median
    valid: np.ndarray                   # uint8 (N, 256, 256): 1 where >= 1 earlier cycle is valid
    has: np.ndarray                     # uint8 (N,): 1 where the row has any extracted earlier cycle
    doqq_mean: np.ndarray               # float32 (N, 4): the labelled chip's own DOQQ mean per band
    doqq_std: np.ndarray                # float32 (N, 4)
    zero_history: bool = False          # the §24.8 ablation: all nine history channels forced to 0

    @property
    def n(self) -> int:
        return int(self.med.shape[0])


def load_history(out_dir: Path, rows: pd.DataFrame, *, zero_history: bool = False) -> HistInputs:
    """Load a :func:`build_history` directory and check it is the one built for exactly these rows, in order."""
    uid = json.loads((out_dir / "uid.json").read_text())
    if uid != rows["uid"].astype(str).tolist():
        raise C1Error(f"{out_dir} was built for other rows (or another order) than the frame given")
    built = json.loads((out_dir / "inputs_sha256.json").read_text())
    now = input_hashes()
    changed = [k for k in ("requests.parquet", "pairs_dev.parquet", "store/layers.json",
                           "naip_scene_stats.consumed") if built.get(k) != now.get(k)]
    if changed:
        raise C1Error(f"{out_dir} was built from other history artefacts than the ones on disk now: {changed}; "
                      "rebuild it before any fit")
    from . import rows as RW

    sc = RW.scene_table(rows)
    mean = sc[[f"{b}_mean" for b in BANDS]].to_numpy(np.float32)
    std = sc[[f"{b}_std" for b in BANDS]].to_numpy(np.float32)
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
        raise C1Error("a labelled chip has no usable DOQQ statistics")
    return HistInputs(med=np.load(out_dir / "hist_median.f16.npy", mmap_mode="r"),
                      valid=np.load(out_dir / "hist_valid.u8.npy", mmap_mode="r"),
                      has=np.load(out_dir / "has_hist.u8.npy"), doqq_mean=mean, doqq_std=std,
                      zero_history=bool(zero_history))


def batch_inputs(hi: HistInputs, idx: torch.Tensor, device) -> dict:
    """The history side of one batch on ``device``: ``med`` (B, 4, H, W), ``valid`` (B, 1, H, W), ``has`` (B, 1)."""
    j = idx.cpu().numpy()
    med = torch.from_numpy(np.asarray(hi.med[j], dtype=np.float32)).to(device)
    valid = torch.from_numpy(np.asarray(hi.valid[j], dtype=np.float32)).to(device).unsqueeze(1)
    has = torch.from_numpy(hi.has[j].astype(np.float32)).to(device).unsqueeze(1)
    if hi.zero_history:
        med, valid, has = torch.zeros_like(med), torch.zeros_like(valid), torch.zeros_like(has)
    return {"med": med, "valid": valid, "has": has,
            "mean": torch.from_numpy(hi.doqq_mean[j]).to(device).view(-1, 4, 1, 1),
            "std": torch.from_numpy(hi.doqq_std[j]).to(device).view(-1, 4, 1, 1)}


def aug_doqq_stats(mean: torch.Tensor, std: torch.Tensor, p: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Push the radiometric augmentation's per-band map through the labelled chip's DOQQ statistics.

    Review finding 1 (2026-12-15): ``fit.radiometric`` maps the labelled DN, so standardising the augmented chip by
    the *un-augmented* DOQQ mean / std would inject a spurious shift into the difference channel — change that is
    not change in the water, present only during training. The project already has the rule for this:
    ``fit.scene_under_map`` sends the scene statistics through ``fit._band_map``, taking the mean through the map and
    the standard deviation as the half difference of f(mean ± std). The same rule is applied here, with the same
    function, so the standardised labelled chip is invariant to the augmentation up to the map's own non-linearity.

    The per-pixel noise (``aug_noise_dn``) and the resampling draw are not representable in a per-band map and are
    not tracked, exactly as ``scene_under_map`` does not track them.

    **Measured, and disclosed** (synthetic stress test, history median set to the labelled chip itself so the true
    difference is exactly 0; |difference| over inside-image pixels, standardised units):

    =============================  ======  ======
    terms of ``fit.radiometric``    mean    p95
    =============================  ======  ======
    per-band gain and offset only  0.0000  0.0000
    + gamma                        0.0063  ~0.16
    + per-pixel noise              0.0657  0.1648
    + ``aug_p_resample``           0.2911  2.0193
    =============================  ======  ======

    So the mapping is **exact** for the affine part, and the whole remaining artefact is ``aug_p_resample``: the
    0.2-probability box downsample-and-replicate changes the labelled chip's *resolution*, which is a real
    difference from an unblurred history median, not a colour-balance artefact. It is left in place because §24.8
    fixes the augmentation as ``r3dec_cf``'s; applying the same spatial draw to the history median would be a change
    to the recipe and needs the lead's ruling."""
    m = mean.view(-1, 4, 1)
    s = std.view(-1, 4, 1)
    new_mean = FT._band_map(m, p)
    new_std = 0.5 * (FT._band_map(m + s, p) - FT._band_map(m - s, p))
    return new_mean.view(-1, 4, 1, 1), new_std.clamp_min(1e-3).view(-1, 4, 1, 1)


def stack_channels(dn: torch.Tensor, hb: dict, lab_valid: torch.Tensor) -> torch.Tensor:
    """The 13-channel input: labelled (standardised by its own DOQQ), median, difference, validity.

    ``dn`` is the labelled chip in DN (float, after augmentation); ``lab_valid`` (N, 1, H, W) is its outside-image
    mask taken from the DN **before** augmentation (review finding 2: ``radiometric`` adds an offset and noise, so
    ``dn > 0`` after it counts outside-image pixels as valid).

    A pixel outside **either** image is 0 in all thirteen channels, and the validity channel is the conjunction
    (review finding R2-5: masking the median by the history validity alone left history imagery in channels 4:8
    where the labelled DOQQ clips but the history DOQQ does not — every DOQQ-edge chip — while the validity channel
    read 0). The difference is 0 wherever either side is invalid."""
    valid = hb["valid"] * lab_valid
    lab = ((dn - hb["mean"]) / hb["std"]) * lab_valid
    med = hb["med"] * valid
    diff = (lab - med) * valid
    return torch.cat([lab, med, diff, valid], 1)


# ------------------------------------------------------------------------------------------------ model
class HistLite(NN.AnchorLite):
    """``AnchorLite`` with a 13-channel stem and one extra residual-head input (the ``has_hist`` indicator)."""

    def __init__(self, *, targets, use_anchor: bool = True, use_context: bool = False, attention: bool = True,
                 backbone: str = "mnv4s", dec_ch: int = 48, in_chans: int = IN_CH):
        super().__init__(targets=targets, use_anchor=use_anchor, use_context=use_context, attention=attention,
                         backbone=backbone, dec_ch=dec_ch, pretrained=False)
        from ..lite.model import LiteStudent

        self.in_chans = int(in_chans)
        self.student = LiteStudent(backbone, pretrained=False, dec_ch=dec_ch, n_targets=self.student.n_targets,
                                   in_chans=self.in_chans)
        n_ctx = (NN.N_SC if use_context else 0) + (len(self.targets) if use_anchor else 0) + 1
        self.res = NN.ResidualHeads(dec_ch * (2 if attention else 1), n_ctx, self.targets, use_anchor=use_anchor)

    # -------------------------------------------------------------------- warm start
    def _stem(self):
        """The encoder's first convolution (the stem whose input width was changed)."""
        for m in self.student.encoder.modules():
            if isinstance(m, torch.nn.Conv2d) and m.in_channels == self.in_chans:
                return m
        raise C1Error(f"no stem convolution with {self.in_chans} input channels was found")

    def load_leader(self, state_dict: dict) -> dict:
        """Load a 4-channel ``LiteStudent`` leader checkpoint into the widened student (§24.8).

        The stem's 13 input filters are built from the leader's 4: ``labelled`` and ``median`` copy them, and
        ``difference`` and ``validity`` start at zero. Every other tensor is loaded unchanged. ``x_mean`` / ``x_std``
        are the leader's DN/255 statistics and are **not** used by C1 (the input is DOQQ-standardised); they are
        padded so the state dict loads strictly, and kept only for the record."""
        sd = dict(state_dict)
        stem = self._stem()
        names = [k for k, v in sd.items() if getattr(v, "ndim", 0) == 4 and tuple(v.shape) == tuple(
            (stem.out_channels, 4) + tuple(stem.kernel_size))]
        if len(names) != 1:
            raise C1Error(f"expected exactly one 4-channel stem weight in the leader checkpoint; found {names}")
        w = sd[names[0]]
        new = torch.zeros((stem.out_channels, self.in_chans) + tuple(stem.kernel_size), dtype=w.dtype)
        new[:, 0:4] = w                                   # labelled chip: the leader's RGBN filters
        new[:, 4:8] = w                                   # history median: the same filters
        sd[names[0]] = new                                # difference (8:12) and validity (12) stay zero
        for k in ("x_mean", "x_std"):
            if k in sd and sd[k].numel() == 4:
                pad = torch.ones(self.in_chans, dtype=sd[k].dtype) if k == "x_std" \
                    else torch.zeros(self.in_chans, dtype=sd[k].dtype)
                pad[:4] = sd[k]
                sd[k] = pad
        self.student.load_state_dict(sd, strict=True)
        return {"stem_weight": names[0], "stem_in_channels": self.in_chans,
                "stem_init": "labelled 0:4 = leader RGBN; median 4:8 = leader RGBN; difference 8:12 = 0; "
                             "validity 12 = 0", "x_stats_padded": True, "x_stats_used_by_c1": False}

    # -------------------------------------------------------------------- forward
    def forward(self, x: torch.Tensor, sc: torch.Tensor, anchor, pool_w: torch.Tensor, water: torch.Tensor,
                gsd: torch.Tensor, has_hist: torch.Tensor | None = None) -> dict:
        if has_hist is None:
            raise C1Error("HistLite.forward needs the has_hist indicator")
        top = self.decoder(x)
        z = self.ctx(sc)
        if self.film is not None:
            g, b = self.film(z).chunk(2, 1)
            top = top * (1 + g[:, :, None, None]) + b[:, :, None, None]
        aux = self.student.head(top)
        nt = self.student.n_targets
        aux = torch.cat([aux[:, :nt], aux[:, nt:].clamp(*NN.LOGVAR_RANGE)], 1)
        topf = top.float()
        pooled = (topf * pool_w.unsqueeze(1)).sum((2, 3))
        if self.attention:
            aw = self.attention_weights(topf, water, gsd)
            pooled = torch.cat([pooled, (topf * aw.unsqueeze(1)).sum((2, 3))], 1)
        parts = ([z] if self.use_context else []) + ([anchor.float()] if self.use_anchor else [])
        parts.append(has_hist.float().view(-1, 1))
        out = self.res(pooled, torch.cat(parts, 1), anchor)
        out["aux"] = aux
        out["pooled"] = pooled
        return out


def arm_config(config: str, **over) -> dict:
    """The C1 configuration: ``r3dec_cf``'s values (context_free: no context, KD 0) plus the C1 fields."""
    if config not in CONFIGS:
        raise C1Error(f"unknown C1 configuration {config!r} (known: {sorted(CONFIGS)})")
    cfg = FT.arm_config("context_free")
    cfg.update({"arm": f"r4_c1_histlite_{config}", "c1_config": config, "max_cycles": CONFIGS[config],
                "net": "histlite", "in_chans": IN_CH, "zero_history": False,
                "anchor": "S6 GBM-parity (as r3dec_cf)", "entry": "lite_round4_amendment.md §24.8",
                "stamp_row": "a3d966ccd489"})
    cfg.update({k: v for k, v in over.items() if v is not None})
    if cfg["zero_history"]:
        # review finding 8: the §24.8 ablation must not share the main arm's registry model name
        cfg["arm"] = f"r4_c1_histlite_{config}_ablation"
    return cfg


def build_model(cfg: dict) -> HistLite:
    return HistLite(targets=cfg["targets"], use_anchor=cfg["use_anchor"], use_context=cfg["use_context"],
                    attention=cfg["attention"], in_chans=cfg.get("in_chans", IN_CH))


def init_model(model: HistLite, cfg: dict, tr: FT.Tensors, *, leader_state: dict) -> dict:
    """``fit.init_model``'s anchor branch, with the widened-stem warm start (§24.8)."""
    info = {"leader_init": True, "stem": model.load_leader(leader_state)}
    if cfg["use_anchor"]:
        _, var = FT._nan_stats(tr.y, tr.anchor)
    else:
        med, var = FT._nan_stats(tr.y)
        model.res.base.copy_(med)
    model.res.set_logvar_bias(var.tolist())
    model.ctx.fit(tr.sc)
    info["logvar_bias_variance"] = [float(v) for v in var]
    return info


# ------------------------------------------------------------------------------------------------ fit / predict
def _forward(model: HistLite, cfg: dict, t: FT.Tensors, hi: HistInputs, idx: torch.Tensor, device, *,
             train: bool, gen=None, use_amp: bool = False) -> tuple[dict, dict]:
    """One batch. Mirrors ``fit._forward``'s anchor branch; KD is off for C1 (``kd_weight = 0``)."""
    b = {"y": t.y[idx].to(device), "cens": t.cens[idx].to(device), "lim": t.lim[idx].to(device),
         "y_ntru": t.y_ntru[idx].to(device)}
    sc = t.sc[idx].to(device)
    anchor = None if t.anchor is None else t.anchor[idx].to(device)
    dn = t.dn[idx].to(device).float()
    pool_w, water = t.pool_w[idx].to(device), t.water[idx].to(device)
    hb = batch_inputs(hi, idx, device)
    lab_valid = (dn > 0).any(1, keepdim=True).float()     # from the DN *before* augmentation (finding 2)
    if train and cfg["aug"]:
        k = int(torch.randint(0, 4, (1,), generator=gen))
        fl = bool(torch.randint(0, 2, (1,), generator=gen))
        dn, pool_w, water, hb["med"], hb["valid"], lab_valid = FT.geometric(
            k, fl, dn, pool_w, water, hb["med"], hb["valid"], lab_valid)
        dn, p = FT.radiometric(dn, cfg)                   # labelled DN only, as r3dec_cf
        sc = FT.scene_under_map(sc, p)
        hb["mean"], hb["std"] = aug_doqq_stats(hb["mean"], hb["std"], p)     # finding 1
    x = stack_channels(dn, hb, lab_valid)
    with torch.autocast("cuda", enabled=use_amp):
        out = model(x, sc, anchor, pool_w, water, t.gsd[idx].to(device), hb["has"])
    return out, b


def train(cfg: dict, tr: FT.Tensors, hi: HistInputs, *, seed: int = 0, device: str = "cuda",
          leader_state: dict, log=print, deadline: float | None = None):
    """One C1 fit. The loop, loss, optimiser, schedule and augmentation are ``fit.train``'s."""
    if cfg["kd_weight"]:
        raise C1Error("C1 runs with KD weight 0 (r3dec_cf); the KD path is not implemented here")
    if hi.n != tr.n:
        raise C1Error(f"history inputs ({hi.n}) and tensors ({tr.n}) disagree")
    torch.manual_seed(seed)
    np.random.seed(seed)
    if cfg["use_anchor"] and tr.anchor is None:
        raise C1Error("this arm needs anchors")
    model = build_model(cfg)
    info = init_model(model, cfg, tr, leader_state=leader_state)
    model = model.to(device)
    opt = torch.optim.AdamW(FT._param_groups(model, cfg), weight_decay=cfg["wd"])
    spe = max(1, tr.n // cfg["batch"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, FT._lr_lambda(cfg, spe))
    use_amp = bool(cfg["amp"]) and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    gen = torch.Generator().manual_seed(seed)
    hist: list = []
    for ep in range(cfg["epochs"]):
        model.train()
        t0 = time.time()
        perm = torch.randperm(tr.n, generator=gen)
        tot: dict = {}
        for it in range(spe):
            idx = perm[it * cfg["batch"]:(it + 1) * cfg["batch"]]
            out, b = _forward(model, cfg, tr, hi, idx, device, train=True, gen=gen, use_amp=use_amp)
            loss, parts = FT.total_loss(out, b, model, cfg)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {ep + 1}, step {it}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            parts["loss"] = float(loss.detach())
            for k_, v in parts.items():
                tot[k_] = tot.get(k_, 0.0) + v
        rec = {"epoch": ep + 1, **{k_: v / spe for k_, v in tot.items()}, "sec": time.time() - t0}
        event = FT.loss_event(rec, hist)
        if event is not None:
            info.setdefault("loss_events", []).append(event)
            log("LOSS EVENT " + " ".join(f"{k_}={v}" for k_, v in event.items()))
        hist.append(rec)
        log(" ".join(f"{k_}={v:.4g}" if isinstance(v, float) else f"{k_}={v}" for k_, v in rec.items()))
        if deadline is not None and time.time() > deadline and ep + 1 < cfg["epochs"]:
            raise TimeoutError(f"segment budget reached after epoch {ep + 1} of {cfg['epochs']}; "
                               "a C1 fit is run in one segment and is not resumed mid-fit")
    return model, hist, info


@torch.no_grad()
def predict(model: HistLite, cfg: dict, te: FT.Tensors, hi: HistInputs, *, device: str = "cuda",
            batch: int = 64) -> dict:
    model.eval()
    use_amp = bool(cfg["amp"]) and str(device).startswith("cuda")
    mus, sds, pooled = [], [], []
    for s in range(0, te.n, batch):
        idx = torch.arange(s, min(s + batch, te.n))
        out, _ = _forward(model, cfg, te, hi, idx, device, train=False, use_amp=use_amp)
        mus.append(out["mu"].float().cpu().numpy())
        sds.append(torch.exp(0.5 * out["logvar"].float()).cpu().numpy())
        pooled.append(out["pooled"].float().cpu().numpy())
    return {"mu": np.concatenate(mus), "sd": np.concatenate(sds), "pooled": np.concatenate(pooled)}


def run_dir(config: str, *, zero_history: bool = False) -> Path:
    name = f"r4_c1_histlite_{config}" + ("_ablation" if zero_history else "")
    return paths.run_dir("lite", name)


__all__ = ["ROOT", "BANDS", "IN_CH", "CONFIGS", "C1Error", "HistInputs", "HistLite", "arm_config", "assert_store_complete",
           "aug_doqq_stats", "band_mean_std", "batch_inputs", "build_history", "build_model", "crop_resize",
           "init_model", "input_hashes", "load_history", "predict", "row_pairs", "run_dir", "scene_stats",
           "stack_channels", "standardise", "store_state", "train"]
