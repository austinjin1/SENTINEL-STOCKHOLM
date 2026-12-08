# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The pinned England prediction path. It is used by the ids freeze (label-free predictions that bound the ICC) and
by the look driver ``scripts/eval/microbe_ea_final.py``. **Nothing is fitted here:** every state was fitted on NEON
before the look by ``scripts/eval/microbe_ea_prefit.py`` and is loaded from its sha256 pin.

**The pins** sit in the EA freeze block ``ea_prefit``:

    {"dir": "microbe/ea_prefit",
     "manifests": {"core:P": {"path": ..., "sha256": ...}, "core:G": ..., "warren:P": ..., "warren:G": ...},
     "inputs": {"neon_window_taxonomy": {"path": ..., "sha256": ...}, "genus_rdp_ea": {"path": ..., "sha256": ...}}}

- A manifest lists its units as ``{key: {path, sha256, family, model, seed, ...}}``. A path is relative to ``dir``,
  and ``dir`` is relative to the runs root.
- :func:`verify_pinned` hashes every manifest, every state and every input before the claim. Each state is then
  loaded through ``store.load``, which refuses a changed file, or one that holds another unit.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.core import paths
from sentinel.models.microbe_ea import models as M
from sentinel.models.microbe_ea import store

KEYS = ("core:P", "core:G", "warren:P", "warren:G")


class PinError(RuntimeError):
    """An England pin is missing, malformed or does not match."""


def base_dir(block: dict) -> Path:
    d = Path(block["dir"])
    return d if d.is_absolute() else paths.RUNS_ROOT / d


def _resolve(block: dict, rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else base_dir(block) / p


def load_manifests(block: dict) -> dict:
    """{key: manifest} for every manifest pinned in ``block``; each file must hash to its pin."""
    out = {}
    pins = block.get("manifests") or {}
    if not pins:
        raise PinError("the ea_prefit block pins no manifest")
    for key, pin in pins.items():
        if key not in KEYS:
            raise PinError(f"unknown manifest key {key!r}")
        f = _resolve(block, pin["path"])
        if not f.is_file() or store.sha_file(f) != str(pin["sha256"]).lower():
            raise PinError(f"manifest {key} ({f}) is missing or differs from its pin")
        man = json.loads(f.read_text())
        stage, fam = key.split(":")
        if man.get("stage") != stage or man.get("family") != fam:
            raise PinError(f"manifest {f} is not {key}")
        out[key] = man
    return out


def input_path(block: dict, name: str) -> Path:
    pin = (block.get("inputs") or {}).get(name)
    if not pin:
        raise PinError(f"the ea_prefit block pins no input {name!r}")
    f = _resolve(block, pin["path"])
    if not f.is_file() or store.sha_file(f) != str(pin["sha256"]).lower():
        raise PinError(f"input {name} ({f}) is missing or differs from its pin")
    return f


def verify_pinned(block: dict) -> dict:
    """Hash every pinned manifest, state and input. Returns counts; raises on the first mismatch."""
    mans = load_manifests(block)
    n = 0
    for key, man in mans.items():
        for k, e in man["units"].items():
            f = base_dir(block) / e["path"]
            if not f.is_file() or store.sha_file(f) != str(e["sha256"]).lower():
                raise PinError(f"{key} unit {k}: {f} is missing or differs from its pin")
            n += 1
    for name in block.get("inputs") or {}:
        input_path(block, name)
    return {"manifests": len(mans), "states": n, "inputs": len(block.get("inputs") or {})}


def units_of(mans: dict, family: str, model: str) -> list:
    """Every pinned unit of (family, model), over the core and Warren manifests, sorted by seed."""
    out = [e for key, man in mans.items() if key.endswith(":" + family) for e in man["units"].values()
           if e["family"] == family and e["model"] == model]
    return sorted(out, key=lambda e: int(e["seed"]))


def needs_gpu(mans: dict) -> bool:
    return any(e["model"] in M.TABPFN for man in mans.values() for e in man["units"].values())


def ea_samples(ea_dir: Path | None = None) -> pd.DataFrame:
    """The read stream's England sample table (ENA fields, incl. ``sample_title``); label-free."""
    return pd.read_parquet((Path(ea_dir) if ea_dir else paths.PROCESSED / "ea_biofilm") / "samples.parquet")


def ea_design(block: dict, ea_dir: Path | None = None):
    """The England design (``design.build``) with the pinned NEON window taxonomy, and the classifier genus
    (``genus_rdp``) from the pinned England map when one is pinned. Label-free."""
    from sentinel.models.microbe_ea import design as ED
    from sentinel.models.microbe_ea import rdp as R

    tax = pd.read_parquet(input_path(block, "neon_window_taxonomy")).set_index("window")
    d = ED.build(Path(ea_dir) if ea_dir else paths.PROCESSED / "ea_biofilm", tax)
    if "genus_rdp_ea" in (block.get("inputs") or {}):
        g = pd.read_parquet(input_path(block, "genus_rdp_ea"))
        d = R.with_genus_rdp(d, g.set_index("window")["genus_rdp"])
    return d


def predict(block: dict, family: str, names, design, ids, *, mans: dict | None = None,
            device: str = "cpu") -> dict:
    """{name: (seed-mean frame, {seed: frame})} for every model name of a family, from the pinned states only.
    An ensemble is combined from its members (``models.combine``)."""
    mans = mans or load_manifests(block)
    ids = np.asarray(ids)
    frames: dict = {}
    need = []
    for nm in names:
        need += [m for m in M.members(nm) if m not in need]
    for m in need:
        ents = units_of(mans, family, m)
        if not ents:
            raise PinError(f"no pinned England state for {family}:{m}")
        frames[m] = {}
        for e in ents:
            st = store.load(base_dir(block) / e["path"], e["sha256"], model=m, seed=int(e["seed"]), family=family)
            frames[m][int(e["seed"])] = M.predict_any(st, design, ids, device=device)
    return {nm: M.combine(nm, frames) for nm in names}
