# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Write-once, sha256-pinned England states (the England analogue of ``prefit.save_state`` / ``load_state``).

A state file is a gzip pickle (level 6, mtime 0) of a record {"model", "seed", "family", "state"}. It is written once
and never overwritten. :func:`load` refuses a file whose sha256 differs from its pin, or whose record names another
model, seed or family. Only the project's own pinned files are ever loaded.
"""

from __future__ import annotations

import gzip
import hashlib
import pickle
from pathlib import Path


class StoreError(RuntimeError):
    """A pinned England state is missing, changed, or does not hold the requested unit."""


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def save(state, path, *, model: str, seed: int, family: str) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise StoreError(f"{path} exists: an England state is written once")
    rec = {"model": model, "seed": int(seed), "family": family, "state": state}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(gzip.compress(pickle.dumps(rec, protocol=pickle.HIGHEST_PROTOCOL), compresslevel=6, mtime=0))
    tmp.replace(path)
    return sha_file(path)


def load(path, sha256: str, *, model: str, seed: int, family: str):
    path = Path(path)
    if not path.is_file():
        raise StoreError(f"pinned England state {path} is missing")
    raw = path.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != str(sha256).strip().lower():
        raise StoreError(f"pinned England state {path}: sha256 {got[:12]}… differs from the pin {str(sha256)[:12]}…")
    rec = pickle.loads(gzip.decompress(raw))
    if not isinstance(rec, dict) or (rec.get("model"), rec.get("seed"), rec.get("family")) != (model, int(seed), family):
        raise StoreError(f"pinned England state {path} does not hold {family}:{model} seed {seed}")
    return rec["state"]
