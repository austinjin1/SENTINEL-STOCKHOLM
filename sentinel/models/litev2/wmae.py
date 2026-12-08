# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""WaterMAE (entry 23 §23.5; ruling L2): colour-preserving masked-reconstruction pretraining of the Lite image branch
on unlabelled NAIP water chips. A **descriptive** science test.

**Starting point.** The image branch (``lite.model.LiteStudent``: MobileNetV4-Conv-S + 48-channel FPN) starts from
the registered seed-0 warm-start checkpoint (the config-3 re-run leader, the same weights ``r3dec_cf`` starts
from). It is then trained to reconstruct masked patches: 16-px patches, ratio 0.6, a learned per-band **dense mask
token** in normalised input space. The loss is MSE on masked, inside-image pixels **in normalised DN space**. No
per-patch normalisation is applied, so absolute colour, the clarity signal, must be predicted. Augmentation is
geometric plus ±5 % per-band gain only.

**Corpus (stamped rule).**
- (a) The existing SSL store ``processed/naip_chips/ssl`` and (c) new 2024–25 chips at national-2b training-site
  locations. Both go through the same spatial exclusion: more than 2 km from every TF25 site of any stratum
  (dropped strata included), every Test-N / ``test_time_n`` site and every ``test_p2`` site; the chip's own M2
  orbit-v3 role is not test. For (c), at most 5,000 sites are taken in salted-hash order, and only chips passing the
  label-free eligibility rule are kept.
- (b) The national-2b training chips (``v2train`` cache).
- No WQP row is read by anything here.

**Fine-tuning** (``scripts/train/lite_r3dec_wmae.py``) is exactly ``r3dec_cf`` (context_free recipe, S6 anchor,
seeds 0–2), started from the self-supervised image branch.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from ...core import paths

SALT = "SENTINEL-Lite-WaterMAE|2026-12-07"
PATCH, MASK_RATIO, SIZE = 16, 0.6, 256
BATCH, LR_ENC, LR_NEW, WD, WARMUP, GRAD_CLIP = 64, 5e-4, 1e-3, 1e-4, 500, 5.0
STEP_CAP, CHUNK_H = 20000, 1.45
GAIN = 0.05
N_HELDOUT, N_NEW_MAX, EXCL_KM = 500, 5000, 2.0
GATE_RATIO = 0.80                     # held-out masked MSE must be <= 0.8 x the mean-colour predictor (§23.5)


def run_dir() -> Path:
    return paths.run_dir("lite", "r3dec_wmae")


def store_new() -> Path:
    return paths.processed("naip_chips") / "lite_wmae"


def u(key: str) -> float:
    return int(hashlib.sha256((SALT + "|" + str(key)).encode()).hexdigest()[:12], 16) / 16 ** 12


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------- exclusion points (keys only)
def exclusion_points() -> pd.DataFrame:
    """lat/lon of every TF25 site (any stratum), every Test-N / test_time_n site and every test_p2 site."""
    from . import tf25 as TF

    pairs = pd.read_parquet(TF.out_dir() / "pairs_locked.parquet", columns=["site_id", "lat", "lon"])
    lab = pd.read_parquet(paths.processed("lite_labels") / "labels_national2b.parquet",
                          columns=["naip_chip_id", "site_id", "lat", "lon"])
    role = json.loads((paths.REPO_ROOT / "docs/preregistration/lite_split_national2b.json").read_text())["chip_role"]
    lab["role"] = lab["naip_chip_id"].astype(str).map(role)
    tn = lab[lab["role"].isin(["test_n", "test_time_n"])][["site_id", "lat", "lon"]]
    lock = json.loads((paths.REPO_ROOT / "docs/preregistration/lite_p2_lock.json").read_text())
    p2t = pd.DataFrame([{"site_id": s["site_id"], "lat": s["lat"], "lon": s["lon"]}
                        for w in lock["water_bodies"] if w["role"] == "test_p2" for s in w["sites"]])
    return pd.concat([pairs, tn, p2t], ignore_index=True).drop_duplicates("site_id").reset_index(drop=True)


def keep_mask(lat, lon, excl: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """True where the point is > EXCL_KM from every exclusion point and its M2 orbit-v3 role is not test."""
    from ...eval.splits import nearest_distance_km
    from .tf25 import orbit_test_role

    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    d = nearest_distance_km(lat, lon, excl["lat"].to_numpy(float), excl["lon"].to_numpy(float))
    far = np.asarray(d) > EXCL_KM
    m2 = orbit_test_role(lat, lon)
    keep = far & ~m2
    return keep, {"n": int(len(lat)), "within_2km_of_excluded_site": int((~far).sum()),
                  "m2_test_role": int(m2.sum()), "kept": int(keep.sum())}


# --------------------------------------------------------------------------- model
class WaterMAE(nn.Module):
    """LiteStudent image branch + learned per-band mask token + pixel-shuffle reconstruction head."""

    def __init__(self, leader_state: dict | None = None):
        super().__init__()
        from ..lite.model import LiteStudent, _dws

        self.student = LiteStudent("mnv4s", pretrained=False, dec_ch=48)
        if leader_state is not None:
            self.student.load_state_dict(leader_state, strict=True)
        self.mask_token = nn.Parameter(torch.zeros(4))
        self.head = nn.Sequential(_dws(48), nn.Conv2d(48, 4 * 16, 1), nn.PixelShuffle(4))

    def normalise(self, dn: torch.Tensor) -> torch.Tensor:
        st = self.student
        return (dn / 255.0 - st.x_mean.view(1, -1, 1, 1)) / st.x_std.view(1, -1, 1, 1)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """The stride-4 decoder output (the same code path as ``AnchorLite.decoder``)."""
        st = self.student
        feats = st.encoder(x)
        top = st.lateral[-1](feats[-1])
        for f, lat in zip(reversed(feats[:-1]), reversed(list(st.lateral[:-1]))):
            top = Fn.interpolate(top, size=f.shape[-2:], mode="nearest") + lat(f)
        return st.smooth(top)

    def forward(self, dn: torch.Tensor, mask_pix: torch.Tensor):
        x = self.normalise(dn)
        xm = torch.where(mask_pix, self.mask_token.view(1, -1, 1, 1).to(x.dtype), x)
        return self.head(self.features(xm)), x


def patch_mask(n: int, gen: np.random.Generator) -> np.ndarray:
    """(n, 1, SIZE, SIZE) bool: round(MASK_RATIO x patches) 16-px patches masked per chip."""
    g = SIZE // PATCH
    k = int(round(MASK_RATIO * g * g))
    m = np.zeros((n, g * g), bool)
    for i in range(n):
        m[i, gen.permutation(g * g)[:k]] = True
    m = m.reshape(n, 1, g, 1, g, 1)
    return np.broadcast_to(m, (n, 1, g, PATCH, g, PATCH)).reshape(n, 1, SIZE, SIZE).copy()


def masked_losses(pred: torch.Tensor, x: torch.Tensor, mask: torch.Tensor, valid: torch.Tensor) -> tuple:
    """(model MSE, mean-colour MSE) over masked, inside-image pixels; per-chip, per-band mean of visible pixels."""
    w = (mask & valid).float()
    denom = w.sum().clamp_min(1.0) * x.shape[1]
    mse = (((pred.float() - x.float()) ** 2) * w).sum() / denom
    vis = ((~mask) & valid).float()
    mc = (x.float() * vis).sum((2, 3), keepdim=True) / vis.sum((2, 3), keepdim=True).clamp_min(1.0)
    base = (((mc - x.float()) ** 2) * w).sum() / denom
    return mse, base


def augment(dn: torch.Tensor, gen: np.random.Generator) -> torch.Tensor:
    """Random flip / rot90 per batch and per-band gain U(1 - GAIN, 1 + GAIN) per chip (DN kept at 0 outside)."""
    k = int(gen.integers(4))
    if k:
        dn = torch.rot90(dn, k, (2, 3))
    if gen.random() < 0.5:
        dn = torch.flip(dn, (3,))
    g = torch.from_numpy(gen.uniform(1 - GAIN, 1 + GAIN, size=(dn.shape[0], 4, 1, 1)).astype(np.float32)).to(dn.device)
    out = (dn * g).clamp(0, 255)
    return torch.where(dn > 0, out, dn)


class Corpus:
    """Random batches from the memory-mapped corpus parts (uint8, (N, 4, 256, 256))."""

    def __init__(self, parts: dict[str, Path], exclude: dict[str, np.ndarray] | None = None):
        self.arrs = {k: np.load(v, mmap_mode="r") for k, v in parts.items()}
        idx = []
        for k, a in self.arrs.items():
            keep = np.ones(len(a), bool)
            if exclude and k in exclude:
                keep[exclude[k]] = False
            idx += [(k, i) for i in np.flatnonzero(keep)]
        self.index = idx

    def __len__(self):
        return len(self.index)

    def batch(self, gen: np.random.Generator, n: int = BATCH) -> np.ndarray:
        sel = gen.integers(0, len(self.index), size=n)
        return np.stack([self.arrs[self.index[j][0]][self.index[j][1]] for j in sel])


def lr_factor(step: int) -> float:
    if step < WARMUP:
        return (step + 1) / WARMUP
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - WARMUP) / max(1, STEP_CAP - WARMUP))))


def pretrain_chunk(chunk: int, leader_state: dict, corpus: Corpus, device: str = "cuda", log=print) -> dict:
    """One resumable chunk (<= CHUNK_H hours or until STEP_CAP). Checkpoint ``pretrain_last.pt`` (atomic)."""
    ck = run_dir() / "pretrain_last.pt"
    model = WaterMAE(leader_state).to(device)
    new = [model.mask_token, *model.head.parameters()]
    opt = torch.optim.AdamW([{"params": list(model.student.parameters()), "lr": LR_ENC},
                             {"params": new, "lr": LR_NEW}], weight_decay=WD)
    base_lr = [LR_ENC, LR_NEW]
    scaler = torch.cuda.amp.GradScaler()
    step = 0
    if chunk > 1:
        d = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(d["model"])
        opt.load_state_dict(d["opt"])
        scaler.load_state_dict(d["scaler"])
        step = int(d["step"])
    elif ck.exists():
        raise RuntimeError(f"{ck} exists; chunk 1 is run once")
    model.train()
    t0, hist = time.time(), []
    while step < STEP_CAP and time.time() - t0 < CHUNK_H * 3600:
        gen = np.random.default_rng(int(hashlib.sha256(f"{SALT}|step|{step}".encode()).hexdigest()[:8], 16))
        dn = torch.from_numpy(corpus.batch(gen)).to(device, non_blocking=True).float()
        dn = augment(dn, gen)
        mask = torch.from_numpy(patch_mask(dn.shape[0], gen)).to(device)
        valid = (dn > 0).any(1, keepdim=True)
        for g, lr in zip(opt.param_groups, base_lr):
            g["lr"] = lr * lr_factor(step)
        with torch.autocast("cuda", dtype=torch.float16):
            pred, x = model(dn, mask)
        loss, base = masked_losses(pred, x, mask, valid)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(opt)
        scaler.update()
        step += 1
        if step % 250 == 0:
            hist.append({"step": step, "loss": float(loss), "mean_colour": float(base),
                         "ratio": float(loss) / max(float(base), 1e-12), "minutes": round((time.time() - t0) / 60, 1)})
            log(f"chunk {chunk} step {step} loss {float(loss):.5f} mean-colour {float(base):.5f}")
    tmp = ck.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step,
                "chunk": chunk, "hist": hist}, tmp)
    tmp.rename(ck)
    return {"chunk": chunk, "step": step, "minutes": round((time.time() - t0) / 60, 1), "hist_tail": hist[-4:],
            "checkpoint_sha256": sha256_file(ck)}


@torch.no_grad()
def heldout_ratio(model: WaterMAE, arr: np.ndarray, device: str = "cuda") -> dict:
    """Held-out masked MSE of the model and of the per-chip mean-colour predictor, with fixed masks."""
    model.eval()
    gen = np.random.default_rng(int(hashlib.sha256(f"{SALT}|heldout".encode()).hexdigest()[:8], 16))
    tot_m = tot_b = 0.0
    n = 0
    for i in range(0, len(arr), 50):
        dn = torch.from_numpy(np.asarray(arr[i:i + 50])).to(device).float()
        mask = torch.from_numpy(patch_mask(dn.shape[0], gen)).to(device)
        valid = (dn > 0).any(1, keepdim=True)
        pred, x = model(dn, mask)
        m, b = masked_losses(pred, x, mask, valid)
        tot_m += float(m) * dn.shape[0]
        tot_b += float(b) * dn.shape[0]
        n += dn.shape[0]
    return {"n": n, "mse_model": tot_m / n, "mse_mean_colour": tot_b / n, "ratio": (tot_m / n) / max(tot_b / n, 1e-12),
            "gate_ratio": GATE_RATIO, "gate_pass": (tot_m / n) <= GATE_RATIO * (tot_b / n)}


# --------------------------------------------------------------------------- 2024-25 chip extraction (no scene stats)
def extract_plain(req: pd.DataFrame, items: dict, workers: int = 4, log=print) -> dict:
    """Chips at 0.6 m (2x2 block mean of native 0.3 m) into ``store_new()``; no per-scene statistics."""
    import threading
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from ...data import chips as C
    from ...data import naip as N
    from ...data.sources import stac as S
    from .tf25 import CHIP, TARGET_GSD, block_mean_2x2

    sem = {**N.NAIP_SEMANTICS, "grid": "0.6 m (2x2 block mean of native 0.3 m); 256x256; point at (128, 128)",
           "use": "unlabelled WaterMAE corpus (entry 23 §23.5)"}
    w = C.ChipWriter(store_new(), layers=N.NAIP_LAYERS, dtype="uint8", semantics=sem)
    counts: dict = defaultdict(int)
    lock = threading.Lock()
    todo = req[~req["request_key"].map(w.is_done) & req["item_id"].isin(items.keys())]
    groups = list(todo.groupby("item_id"))
    log(f"WaterMAE 2024-25 extraction: {len(todo)} requests in {len(groups)} DOQQs")

    def task(iid, g):
        item = items[iid]
        f = 2 if float(item["properties"].get("gsd") or 0.6) < 0.45 else 1
        try:
            arrs, grids, info = S.read_naip_chips(item, list(zip(g["lon"].astype(float), g["lat"].astype(float))),
                                                  CHIP * f)
            for k, a, gr in zip(g["request_key"], arrs, grids):
                if f == 2:
                    a = block_mean_2x2(a)
                row = {"naip_item_id": iid, "naip_date": S.naip_acquisition_date(item),
                       "gsd_m": TARGET_GSD if f == 2 else info["gsd"], "gsd_native_m": info["gsd"],
                       "chip_crs": gr.crs, "chip_left": gr.bounds[0], "chip_top": gr.bounds[3]}
                ok = not (a[:, CHIP // 2, CHIP // 2] == 0).all()
                w.add(k, a if ok else None, row, status="ok" if ok else "outside_image")
                with lock:
                    counts["ok" if ok else "outside_image"] += 1
        except Exception as e:  # noqa: BLE001
            for k in g["request_key"]:
                w.add(k, None, {"naip_item_id": iid}, status=f"error:{type(e).__name__}:{str(e)[:120]}")
            with lock:
                counts["error"] += len(g)

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(task, iid, g) for iid, g in groups]
        for n, fu in enumerate(as_completed(futs), 1):
            fu.result()
            if n % 100 == 0:
                log(f"WaterMAE DOQQs {n}/{len(groups)} ({n / (time.time() - t0) * 3600:.0f}/h) {dict(counts)}")
    w.flush()
    return dict(counts)


def full_items_cached(item_ids, cache: Path, log=print) -> dict:
    """Full STAC items by id, cached as JSON lines in ``cache`` (separate from the TF25 cache)."""
    from ...data.sources import stac as S

    items: dict = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            it = json.loads(line)
            items[it["id"]] = it
    todo = sorted(set(item_ids) - set(items))
    with open(cache, "a") as fh:
        for j in range(0, len(todo), 100):
            for it in S.stac_search(S.MPC, collections=[S.NAIP_MPC], ids=todo[j:j + 100], limit=100):
                if it["id"] not in items:
                    items[it["id"]] = it
                    fh.write(json.dumps(it, separators=(",", ":")) + "\n")
    log(f"full NAIP items: {len(items)}")
    return items
