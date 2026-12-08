# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Code-pin entries of M6 round 3 (lead ruling H6 as changed by part 3, P3-1).

An entry (``docs/preregistration/hydromet_round3_code_pins_v<N>.json``, 0444, written and registered by
``scripts/data/hydromet_r3_code_pins.py``) lists the sha256 of every round-3 code and data file a fit uses. A fit
runs only under an entry that
* still matches every listed file,
* pins the fit's own script (and any other file the caller names), and
* has its registry row (experiment ``hydromet_round3/code_pins``, ``extra.pre_review = true``) — P3-1 step 1.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from ...core import paths

ENTRY_DIR = paths.REPO_ROOT / "docs" / "preregistration"
ENTRY_RE = re.compile(r"hydromet_round3_code_pins_v(\d+)\.json$")
EXPERIMENT = "hydromet_round3/code_pins"


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def resolve(rel: str) -> Path:
    if rel.startswith("$DATA/"):
        return paths.DATA_ROOT / rel[len("$DATA/"):]
    if rel.startswith("$RUNS/"):
        return paths.RUNS_ROOT / rel[len("$RUNS/"):]
    return paths.REPO_ROOT / rel


def rel_of(path) -> str:
    return str(Path(path).resolve().relative_to(paths.REPO_ROOT.resolve()))


def latest_entry() -> Path:
    found = sorted((int(m.group(1)), p) for p in ENTRY_DIR.glob("hydromet_round3_code_pins_v*.json")
                   if (m := ENTRY_RE.search(p.name)))
    if not found:
        raise SystemExit("no M6 round-3 code-pin entry exists: register one first (P3-1 step 1)")
    return found[-1][1]


def registered(entry_sha: str) -> dict | None:
    from ...core.registry import read_registry

    rows = read_registry()
    superseded = {r.get("supersedes") for r in rows if r.get("supersedes")}
    for r in rows:
        ex = r.get("extra") or {}
        if r.get("experiment") == EXPERIMENT and ex.get("entry_sha256") == entry_sha and ex.get("pre_review") is True:
            if r["id"] in superseded:
                raise SystemExit(f"code-pin entry row {r['id']} is superseded: use the entry that supersedes it")
            return r
    return None


def verify_entry(entry=None, *, must_pin=()) -> tuple[str, dict, str]:
    """Return (entry sha256, entry body, registry row id); raise SystemExit on any mismatch."""
    p = Path(entry) if entry else latest_entry()
    if not p.is_absolute():
        p = paths.REPO_ROOT / p
    body = json.loads(p.read_text())
    bad = [rel for rel, want in body["files"].items() if sha256(resolve(rel)) != want]
    if bad:
        raise SystemExit(f"code-pin entry {p.name}: {len(bad)} file(s) changed since it was written: {bad[:6]}")
    missing = [m for m in must_pin if m not in body["files"]]
    if missing:
        raise SystemExit(f"code-pin entry {p.name} does not pin {missing}: refusing")
    sha = sha256(p)
    row = registered(sha)
    if row is None:
        raise SystemExit(f"code-pin entry {p.name} ({sha[:12]}…) has no registry row with pre_review = true: refusing")
    return sha, body, row["id"]

def entry_path_by_sha(sha: str):
    """The code-pin entry file whose sha256 is ``sha`` (any version), or None."""
    for q in ENTRY_DIR.glob("hydromet_round3_code_pins_v*.json"):
        if ENTRY_RE.search(q.name) and sha256(q) == sha:
            return q
    return None


def row_of_entry(entry_sha: str):
    """The registry row of an entry (superseded or not), or None: a record made under an earlier entry stays valid."""
    from ...core.registry import read_registry

    for r in read_registry():
        ex = r.get("extra") or {}
        if r.get("experiment") == EXPERIMENT and ex.get("entry_sha256") == entry_sha:
            return r
    return None


def registered_record(experiment: str, record_sha: str):
    """The newest non-superseded registry row of ``experiment`` whose ``extra.record_sha256`` is ``record_sha``."""
    from ...core.registry import read_registry

    rows = read_registry()
    superseded = {r.get("supersedes") for r in rows if r.get("supersedes")}
    hit = None
    for r in rows:
        if r.get("experiment") == experiment and (r.get("extra") or {}).get("record_sha256") == record_sha \
                and r["id"] not in superseded:
            hit = r
    return hit
