# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Stamp guard of R3-A (amendment ``microbe_round3_amendment.md`` §3.3; lead rulings ``microbe_round3_lead_rulings.md``).

Every R3-A entry point calls :func:`require_round3_stamp` before it computes anything on a development row. The guard
passes only if, for **each** governing file in :data:`GOVERNING`, a registry row with all of the following exists:

* experiment ``microbe/prereg_snapshot``;
* ``extra.written_by`` = "lead";
* ``extra.sha256`` mapping that file's repository path to the file's **current** sha256.

A file that changed after its stamp, a file that is missing, or a row that was not written by the lead, is refused.

``sentinel.models.microbe.stamp.require_stamp`` is **not** used. It checks only the fixed path of the architecture-v2
amendment, so it says nothing about the round-3 files (execution log E47). ``stamp.py`` is not edited: it lies
inside the NEON guard's frozen globs.

Superseded rows are not dropped here, because a stamp row is never superseded by a later stamp of another file. A
lead correction of a stamp would carry a new file hash, and only the current hash is accepted.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from sentinel.core import paths

STAMP_EXPERIMENT = "microbe/prereg_snapshot"
WRITTEN_BY = "lead"
GOVERNING = ("docs/preregistration/microbe_round3_amendment.md", "docs/preregistration/microbe_round3_route.md")


class Round3StampError(RuntimeError):
    """An R3-A entry point was called without the lead's stamp of the current round-3 governing files."""


def stamped_shas(registry_path: Path | None = None) -> dict:
    """{repo-relative path: {sha256: (row id, timestamp)}} over the lead-written rows of :data:`STAMP_EXPERIMENT`."""
    reg = Path(registry_path) if registry_path is not None else paths.REGISTRY_PATH
    out: dict = {}
    if not reg.is_file():
        return out
    with reg.open() as fh:
        for line in fh:
            if STAMP_EXPERIMENT not in line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("experiment") != STAMP_EXPERIMENT:
                continue
            extra = r.get("extra") or {}
            if extra.get("written_by") != WRITTEN_BY:
                continue
            shas = extra.get("sha256") or {}
            if not isinstance(shas, dict):
                continue
            for k, v in shas.items():
                out.setdefault(str(k), {})[str(v).lower()] = (r.get("id"), r.get("timestamp"))
    return out


def round3_status(registry_path: Path | None = None, repo_root: Path | None = None, governing=GOVERNING) -> dict:
    """Per governing file: its current sha256 (``None`` if missing) and the stamp row that carries that hash, if
    any."""
    root = Path(repo_root) if repo_root is not None else paths.REPO_ROOT
    stamped = stamped_shas(registry_path)
    out = {}
    for rel in governing:
        f = root / rel
        cur = hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else None
        hit = stamped.get(rel, {}).get(cur) if cur else None
        out[rel] = {"sha256": cur, "stamped": hit is not None, "row_id": hit[0] if hit else None,
                    "timestamp": hit[1] if hit else None}
    return out


def require_round3_stamp(what: str, registry_path: Path | None = None, repo_root: Path | None = None,
                         governing=GOVERNING) -> dict:
    """Raise :class:`Round3StampError` unless every governing file is stamped by the lead at its current hash."""
    st = round3_status(registry_path, repo_root, governing)
    bad = {k: v for k, v in st.items() if not v["stamped"]}
    if bad:
        detail = "; ".join(f"{k}: " + ("missing" if v["sha256"] is None else f"current sha256 {v['sha256'][:12]}… "
                                       "is carried by no lead-written stamp row") for k, v in bad.items())
        raise Round3StampError(f"{what}: refused before the lead's stamp of the current round-3 files ({detail}). "
                               "Allowed without it: code, synthetic-data tests, label-free gate computations.")
    return st
