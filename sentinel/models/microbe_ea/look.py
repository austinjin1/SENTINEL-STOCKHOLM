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


CLOSED_NAME = "EA_PREFIT_CLOSED.json"


def closed_record(block: dict) -> dict:
    """England review E6: the closed England pre-fit record the freeze pins (``block["closed"]``). It must exist,
    be read-only, hash to its pin and list the same manifest hashes as the freeze. Every pinned manifest must be
    read-only."""
    import os

    pin = block.get("closed") or {}
    f = base_dir(block) / CLOSED_NAME
    if not pin or not f.is_file():
        raise PinError(f"no closed England pre-fit record ({f}) pinned in the freeze")
    if os.stat(f).st_mode & 0o777 != 0o444 or store.sha_file(f) != str(pin.get("sha256", "")).lower():
        raise PinError("the closed England pre-fit record is not read-only or differs from its pin")
    rec = json.loads(f.read_text())
    want = {k: v["sha256"] for k, v in (block.get("manifests") or {}).items()}
    if rec.get("manifests") != want:
        raise PinError("the closed record and the freeze pin different England manifests")
    for k, v in (block.get("manifests") or {}).items():
        if os.stat(_resolve(block, v["path"])).st_mode & 0o777 != 0o444:
            raise PinError(f"England manifest {k} is not read-only")
    return rec


# ------------------------------------------------------------------------------------------------ E4: pre-claim predictions
PRED_MANIFEST = "ea_predictions_manifest.json"


EA_DATA = ("processed/ea_biofilm", ["*.parquet"])          # the England data, as the EA freeze pins it (X-2)


def ea_data_pin() -> str:
    """Content pin of the England data the predictions are made from (England re-check X-2)."""
    from sentinel.models.microbe import testlook as TL

    return TL.content_pin(*EA_DATA)


def write_predictions(block: dict, names: dict, design, runs, out_dir: Path, *, device: str = "cpu",
                      mans: dict | None = None, extra_frames: dict | None = None) -> dict:
    """England review E4. Predict every model of every family (TabPFN included) on the England runs **before the
    claim**, and write each seed-mean and per-seed frame once (0444).

    The manifest records:
    - every file's sha256;
    - the names and seeds;
    - the pins of the state manifests and of the pre-fit inputs;
    - the England data pin (``ea_biofilm``, X-2);
    - the runs.

    The look then only verifies these files, copies them, seals them and scores."""
    import os

    mans = mans or load_manifests(block)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):
        raise PinError(f"{out_dir} is not empty: England predictions are written once")
    runs = sorted(map(str, runs))
    files, seeds = {}, {}
    for fam in ("P", "G"):
        res = predict(block, fam, names[fam], design, runs, mans=mans, device=device)
        seeds[fam] = {}
        for nm, (mean, per) in res.items():
            for tag, frame in [("", mean)] + [(f"__seed{s}", f) for s, f in per.items()]:
                p = out_dir / f"{fam}__{nm}{tag}.parquet"
                frame.to_parquet(p)
                os.chmod(p, 0o444)
                files[p.name] = store.sha_file(p)
            seeds[fam][nm] = sorted(int(s) for s in per)
    for name, frame in (extra_frames or {}).items():          # e.g. the per-sample OOV share (ruling EA-1)
        p = out_dir / f"{name}.parquet"
        frame.to_parquet(p)
        os.chmod(p, 0o444)
        files[p.name] = store.sha_file(p)
    meta = {"runs": runs, "names": names, "seeds": seeds, "device": device}
    mp = out_dir / "predicted.json"
    mp.write_text(json.dumps(meta, indent=1))
    os.chmod(mp, 0o444)
    files[mp.name] = store.sha_file(mp)
    man = {"files": files, "state_manifests": {k: v["sha256"] for k, v in (block.get("manifests") or {}).items()},
           "inputs": {k: v["sha256"] for k, v in (block.get("inputs") or {}).items()},
           "data": {"ea_biofilm": ea_data_pin()}, "data_spec": {"ea_biofilm": list(EA_DATA)}}
    f = out_dir / PRED_MANIFEST
    f.write_text(json.dumps(man, indent=1, sort_keys=True))
    os.chmod(f, 0o444)
    return {"manifest": str(f), "sha256": store.sha_file(f), "n_files": len(files)}


def verify_predictions(fr: dict) -> tuple[Path, dict]:
    """Before the claim (E4): the pinned prediction manifest, every file it lists, and its tie to the freeze's state
    manifests, the freeze's pre-fit inputs and the England data (X-2). Returns (directory, the ``predicted.json``
    record)."""
    pin = fr.get("ea_predictions") or {}
    d = Path(pin.get("dir", ""))
    d = d if d.is_absolute() else paths.RUNS_ROOT / d
    f = d / PRED_MANIFEST
    if not pin or not f.is_file() or store.sha_file(f) != str(pin.get("sha256", "")).lower():
        raise PinError("the England prediction manifest is missing or differs from the freeze's pin (E4)")
    man = json.loads(f.read_text())
    want = {k: v["sha256"] for k, v in ((fr.get("ea_prefit") or {}).get("manifests") or {}).items()}
    if man.get("state_manifests") != want:
        raise PinError("the predictions were made from other state manifests than the freeze pins (E4)")
    want_in = {k: v["sha256"] for k, v in ((fr.get("ea_prefit") or {}).get("inputs") or {}).items()}
    if man.get("inputs") != want_in:
        raise PinError("the predictions were made from other pre-fit inputs than the freeze pins (X-2)")
    got = (man.get("data") or {}).get("ea_biofilm")
    snap = (fr.get("data_snapshots") or {}).get("ea_biofilm") or {}
    if (snap.get("rel_dir"), list(snap.get("patterns") or [])) != (EA_DATA[0], EA_DATA[1]):
        raise PinError(f"the freeze must pin ea_biofilm as {EA_DATA} (X-2)")
    if not got or got != snap.get("content_sha256") or got != ea_data_pin():
        raise PinError("the predictions were made from other England data than the freeze pins (X-2)")
    present = {p.name for p in d.iterdir() if p.is_file() and p.name != PRED_MANIFEST}
    if present != set(man["files"]):
        raise PinError("the England prediction folder holds unlisted or missing files (E4)")
    for name, h in man["files"].items():
        if store.sha_file(d / name) != h:
            raise PinError(f"England prediction {name} differs from its manifest (E4)")
    return d, json.loads((d / "predicted.json").read_text())
