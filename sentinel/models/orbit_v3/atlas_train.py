# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Configuration and training of one SatWQ-Atlas network (orbit_round3_amendment.md §2.3 items 6–7; §8).

**Configuration** (``configs/orbit_v3/atlas.yaml``).
- **The v1 recipe (§2.1).** The base block in ``atlas.yaml`` holds the values stamped in amendment §2.1, bound to
  the regenerated candidate. It is checked with A0's own rules (``orbit_v2.arm.check_selection``, R-19 / R-02) and
  applied with A0's helpers. Atlas may start before A0 under P3-1 (lead message 2026-12-08).
- **Fixed in this file.** The Atlas constants are repeated in :data:`FIXED` and checked against the file.

**Variants.**

| Variant | Selectable | What changes |
|---|---|---|
| ``main`` | yes | — |
| ``a_a`` | no | S2 fit rows and S2 history members only |
| ``a_b`` | no | per-(sensor, band) one-hot in place of λ |
| ``a_c`` | no | history off (empty-set token always) |

The ablation (A-d), view A off, is an inference switch on the ``main`` unit-0 networks (``AtlasSet.view_a_off``), so
no network is trained for it.

**Training** (§2.3 item 6).
- The v1 fine-tuning recipe: learning rate, batch, epochs, patience, dropout and the inner-cell early-stopping rule
  on chl-a and Secchi. The fine-tuning augmentation applies to view S.
- The loop is ``orbit_v2.train.run_epochs_ema``: EMA 0.999, fp16 AMP and checkpoint / resume. Network seed =
  100 × unit + init.
- The acquisition encoder starts from the SSL-initialised v1 network of the same network seed
  (``orbit_v2.arm.pretrained_v1``). Its cache is shared with A0 / A1.
- Targets are standardised log10 values (fit-cell mean / SD). All loss weights are 1. A target dropped by K4 (dev_v6a
  ``info.json``) has no head.

No function here computes a validation number.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch

from ...core import paths
from ..orbit import data as D
from ..orbit import features as F1
from ..orbit import pipeline as PL
from ..orbit_v2 import arm as ARM
from ..orbit_v2 import train as TR
from . import atlas as A
from . import atlas_data as AD

VARIANTS = {"main": {"selectable": True, "s2_only": False, "band_mode": "lambda", "history": True},
            "a_a": {"selectable": False, "s2_only": True, "band_mode": "lambda", "history": True},
            "a_b": {"selectable": False, "s2_only": False, "band_mode": "onehot", "history": True},
            "a_c": {"selectable": False, "s2_only": False, "band_mode": "lambda", "history": False}}
UNITS_BY_VARIANT = {"main": TR.UNITS, "a_a": (0,), "a_b": (0,), "a_c": (0,)}
FIXED = {"ema_decay": TR.EMA_DECAY, "amp": True, "p_view_drop": AD.P_VIEW_DROP, "p_set_drop": AD.P_SET_DROP,
         "h_slots": AD.H_SLOTS, "n_sab": 2, "k": 5, "targets": list(AD.TARGETS), "select_targets": list(AD.SELECT),
         "units": list(TR.UNITS), "inits": list(TR.INITS), "checkpoint_every": 5}
V1_AUG_KEYS = ("p_pixel_subset", "mult_noise", "add_noise", "band_add_noise", "p_rgbn", "p_band_drop")


class AtlasConfigError(RuntimeError):
    pass


def resolve(atlas_file: Path, *, variant: str, smoke: bool = False, smoke_base: Path | None = None,
            repo_root: Path | None = None) -> dict:
    import yaml

    root = Path(repo_root) if repo_root else paths.REPO_ROOT
    spec = yaml.safe_load(Path(atlas_file).read_text())
    for k, v in FIXED.items():
        if spec.get(k) != v:
            raise AtlasConfigError(f"{atlas_file}: {k} = {spec.get(k)!r} differs from the amendment value {v!r}")
    extra = set(spec) - set(FIXED) - {"budget_minutes", "base"}
    if extra:
        raise AtlasConfigError(f"{atlas_file}: unknown keys {sorted(extra)}")
    if variant not in VARIANTS:
        raise AtlasConfigError(f"variant {variant!r}: one of {sorted(VARIANTS)}")
    base = dict(spec.get("base") or {})
    if set(base) - set(ARM.BASE_KEYS):
        raise AtlasConfigError(f"{atlas_file}: unknown base keys {sorted(set(base) - set(ARM.BASE_KEYS))}")
    if smoke_base is not None:
        if not smoke:
            raise AtlasConfigError("a base configuration given on the command line is for smoke tests only")
        base = {"config_file": str(smoke_base), "config_sha256": ARM._sha(root / smoke_base), "set": [],
                "fit_scheme": "base", "selection_registry_row": None, "candidate_sha256": None}
    else:
        missing = [k for k in ARM.BASE_KEYS if k != "set" and not base.get(k)]
        if missing:
            raise AtlasConfigError(f"{atlas_file}: base.{missing} not set")
        ARM.check_selection(base, root)            # R-19 / R-02: current selection, bound to the candidate on disk
    f = root / base["config_file"]
    if ARM._sha(f) != base["config_sha256"]:
        raise AtlasConfigError(f"{f}: content differs from base.config_sha256")
    v1 = yaml.safe_load(f.read_text())
    v1_smoke = v1.pop("smoke", {}) or {}
    for kv in base.get("set") or []:
        ARM._set(v1, kv)
    if smoke:
        v1 = ARM._deep_update(v1, v1_smoke)
    if (v1.get("blend") or {}).get("enabled"):
        raise AtlasConfigError("the inherited configuration forms a blend; Atlas forms none")
    cfg = {"model": "satwq_atlas", "variant": variant, **VARIANTS[variant], **copy.deepcopy(FIXED),
           "base": base, "v1": v1, "fit_scheme": base.get("fit_scheme") or "base",
           "budget_minutes": float(spec.get("budget_minutes", 105)), "smoke": bool(smoke),
           "atlas_file": str(atlas_file), "atlas_file_sha256": ARM._sha(Path(atlas_file))}
    if cfg["fit_scheme"] != "base":
        raise AtlasConfigError("Atlas fits on the base scheme (dev_v6a fit rows are ≤ 2021)")
    if cfg["budget_minutes"] > 115:
        raise AtlasConfigError("one process stays below 2 h (§2.3 item 6): budget_minutes <= 115")
    return cfg


def finetune_aug(v1: dict) -> dict:
    fa = dict(v1["finetune"]["aug"])
    aug = {k: fa[k] for k in V1_AUG_KEYS if k in fa}
    aug.update(p_view_drop=AD.P_VIEW_DROP, p_set_drop=AD.P_SET_DROP)
    return aug


def norm_of(y_log: np.ndarray, fit: np.ndarray, targets) -> tuple[np.ndarray, np.ndarray]:
    n = np.isfinite(y_log[fit]).sum(0)
    if (n < 2).any():
        raise AtlasConfigError(f"targets {[t for t, k in zip(targets, n) if k < 2]} have < 2 fit values")
    return np.nanmean(y_log[fit], 0), np.nanstd(y_log[fit], 0) + 1e-6


def build_model(cfg: dict, n_targets: int, n_band_ids: int = 0) -> A.SatWQAtlas:
    v1 = cfg["v1"]
    return A.SatWQAtlas(n_targets, d=v1["d"], n_layers=v1["n_layers"], n_heads=v1["n_heads"], k=cfg["k"],
                        dropout=v1["dropout"], n_sab=cfg["n_sab"], band_mode=cfg["band_mode"], n_band_ids=n_band_ids,
                        use_history=cfg["history"])


def v1_norm4(dev, pix, feats) -> PL.Norm:
    """A0's base-target normalisation (its SSL cache key depends on it): dev_v5 fit rows, as arm.train_network."""
    fit_all = F1.fit_and_inner(dev, "base")[0]
    return ARM.fit_norm("a0", dev, pix, feats, fit_all & ~dev["added"].to_numpy(bool), list(D.TARGETS))


def train_network(cfg: dict, tab: AD.AtlasTable, norm4: PL.Norm, *, unit: int, init: int, device, run_dir: Path,
                  pretrain_cache: Path | None, smoke_n_fit: int | None = None, max_seconds: float | None = None,
                  log=print) -> dict:
    if unit not in UNITS_BY_VARIANT[cfg["variant"]] or init not in TR.INITS:
        raise AtlasConfigError(f"variant {cfg['variant']}: unit {unit} / init {init} outside its design")
    seed = TR.network_seed(unit, init)
    t0 = time.time()
    k4 = set((tab.meta.get("k4_dropped") or []))
    targets = [t for t in tab.targets if t not in k4]
    if not set(AD.SELECT) <= set(targets):
        raise AtlasConfigError(f"K4 dropped a selection target: {sorted(k4)}")
    cols = [tab.targets.index(t) for t in targets]
    y_log = tab.y_log[:, cols]
    cl = AD.cells(tab, s2_only=cfg["s2_only"])
    fit = cl["fit"] & np.isfinite(y_log).any(1)
    fit_norm = fit.copy()
    if smoke_n_fit:
        idx = np.flatnonzero(fit)
        fit = np.zeros_like(fit)
        fit[np.random.default_rng(0).choice(idx, min(len(idx), int(smoke_n_fit)), replace=False)] = True
    y_mean, y_std = norm_of(y_log, fit_norm, targets)
    ys = (y_log - y_mean) / y_std
    onehot = cfg["band_mode"] == "onehot"
    tr = AD.AtlasSet(tab, np.flatnonzero(fit), ys[fit], members_s2_only=cfg["s2_only"], onehot=onehot,
                     history_off=not cfg["history"])
    inn = AD.AtlasSet(tab, np.flatnonzero(cl["inner"]), ys[cl["inner"]], members_s2_only=cfg["s2_only"],
                      onehot=onehot, history_off=not cfg["history"])
    pre, pinfo = ARM.pretrained_v1(cfg["v1"], norm4, seed=seed, device=device, fit_scheme="base", gloria=None,
                                   cache_dir=pretrain_cache, log=log)
    torch.manual_seed(seed)
    model = build_model(cfg, len(targets), len(tab.meta.get("voc") or {})).to(device)
    transferred = model.load_v1_encoder(pre.state_dict())
    fc = cfg["v1"]["finetune"]
    sel = [targets.index(t) for t in AD.SELECT]
    left = None if max_seconds is None else max(60.0, max_seconds - (time.time() - t0))
    h = TR.run_epochs_ema(model, tr, inner_set=inn, epochs=fc["epochs"], lr=fc["lr"], batch=fc["batch"],
                          device=device, seed=seed, aug=finetune_aug(cfg["v1"]), y_mean=y_mean, y_std=y_std,
                          select_idx=sel, patience=fc.get("patience", 15), log=log, ema_decay=cfg["ema_decay"],
                          loss_weights=None, ckpt=Path(run_dir) / "finetune.ckpt", ckpt_every=cfg["checkpoint_every"],
                          amp=bool(cfg["amp"]) and torch.device(device).type == "cuda", max_seconds=left)
    return {"model": model, "targets": targets, "y_mean": y_mean, "y_std": y_std, "cells": {**cl, "fit_used": fit},
            "history": h, "complete": h["complete"], "seed": seed, "pretrain": pinfo,
            "n_transferred": len(transferred), "sets": {"fit": tr, "inner": inn}}


def save_network(path: Path, cfg: dict, res: dict, tab: AD.AtlasTable) -> None:
    TR._atomic_save({"state_dict": res["model"].state_dict(), "config": cfg, "targets": list(res["targets"]),
                     "y_mean": np.asarray(res["y_mean"]).tolist(), "y_std": np.asarray(res["y_std"]).tolist(),
                     "seed": res["seed"], "best_epoch": res["history"]["best_epoch"],
                     "voc": {f"{s}|{b}": i for (s, b), i in (tab.meta.get("voc") or {}).items()}}, Path(path))
