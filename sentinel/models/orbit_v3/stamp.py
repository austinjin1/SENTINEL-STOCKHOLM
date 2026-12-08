# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Lead-stamp gate for the SENTINEL-Orbit round-3 amendment (lead stamp row 50b4ded1e96d, 2026-12-07).

The v2 gate (:mod:`sentinel.models.orbit_v2.stamp`) checks the arch-v2 amendment and its rulings only. This module checks
the ROUND-3 stamp: one registry row of experiment ``orbit/prereg_snapshot`` with metric ``round3_amendment_stamp``,
written by the lead, whose ``extra.sha256`` maps EVERY file of :data:`STAMPED_FILES` to its sha256 on disk now; every
one of those files must be read-only. An edit of any of them after the stamp closes the gate again.

Every code path that produces a validation number of a round-3 arm (Atlas), of an Atlas parity comparator or of a
Test-L quantity calls :func:`require_round3_stamp` first. No code of this workstream writes a stamp row.
"""

from __future__ import annotations

import hashlib
import json
import stat
from pathlib import Path

from ...core import paths

STAMPED_FILES = (
    "docs/preregistration/orbit_round3_amendment.md",
    "docs/preregistration/orbit_round3_route.md",
    "docs/novelty_checks/orbit_round3_20261207.md",
    "docs/preregistration/orbit_testL_ids_20261207.txt",
    "docs/preregistration/orbit_testL_lock_20261207.json",
    "docs/preregistration/orbit_round3_lead_rulings.md",
    "docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md",
    "docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part2.md",
    "docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part3.md",
)
STAMP_EXPERIMENT = "orbit/prereg_snapshot"
STAMP_METRIC = "round3_amendment_stamp"
WRITTEN_BY = "lead"


class Round3StampError(RuntimeError):
    """A round-3 validation number was requested without a valid lead stamp of the round-3 files."""


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def file_state(repo_root: Path | None = None) -> dict:
    root = repo_root or paths.REPO_ROOT
    out = {}
    for rel in STAMPED_FILES:
        p = root / rel
        if p.is_file():
            out[rel] = {"exists": True, "sha256": _sha(p),
                        "read_only": not (p.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))}
        else:
            out[rel] = {"exists": False, "sha256": None, "read_only": False}
    return out


def stamp_status(registry_path: Path | None = None, repo_root: Path | None = None) -> dict:
    files = file_state(repo_root)
    out = {"stamped": False, "reason": "", "row_id": None, "timestamp": None, "n_rows": 0,
           "sha256": {k: v["sha256"] for k, v in files.items()}}
    missing = [rel for rel, f in files.items() if not f["exists"]]
    if missing:
        out["reason"] = f"missing file(s) {missing}"
        return out
    writable = [rel for rel, f in files.items() if not f["read_only"]]
    if writable:
        out["reason"] = f"not read-only: {writable}"
        return out
    reg = Path(registry_path) if registry_path else (repo_root or paths.REPO_ROOT) / "results" / "registry.jsonl"
    if not reg.is_file():
        out["reason"] = f"no registry at {reg}"
        return out
    with reg.open() as fh:
        for line in fh:
            if STAMP_METRIC not in line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("experiment") != STAMP_EXPERIMENT or r.get("metric") != STAMP_METRIC:
                continue
            out["n_rows"] += 1
            extra = r.get("extra") if isinstance(r.get("extra"), dict) else {}
            shas = extra.get("sha256") if isinstance(extra.get("sha256"), dict) else {}
            if extra.get("written_by") != WRITTEN_BY:
                continue
            if all(shas.get(rel) == files[rel]["sha256"] for rel in STAMPED_FILES):
                out.update(stamped=True, row_id=r.get("id"), timestamp=r.get("timestamp"))
    out["reason"] = "stamped" if out["stamped"] else (
        f"no lead row of {STAMP_EXPERIMENT}/{STAMP_METRIC} maps all {len(STAMPED_FILES)} round-3 files to their "
        f"current sha256 ({out['n_rows']} candidate rows)")
    return out


def require_round3_stamp(what: str, registry_path: Path | None = None, repo_root: Path | None = None) -> dict:
    st = stamp_status(registry_path, repo_root)
    if not st["stamped"]:
        raise Round3StampError(f"{what}: refused before the lead's round-3 stamp ({st['reason']}). Allowed without "
                               "it: code, tests, keys-only builds, synthetic smoke tests.")
    return st
