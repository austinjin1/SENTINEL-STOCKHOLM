# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Code-pin entries of M6 round 4 (P3-1: registered with ``extra.pre_review = true`` before the first development
run; nothing becomes final before an independent review passes and the lead stamps).

An entry (``docs/preregistration/hydromet_round4_code_pins_v<N>.json``, 0444, written and registered by
``scripts/data/hydromet_r4_code_pins.py``) lists the sha256 of every round-4 code and data file a run uses. A run
proceeds only under an entry that still matches every listed file, pins the run's own script, and has its registry
row (experiment ``hydromet_round4/code_pins``)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ...core import paths
from ..r3.pins import resolve, sha256  # noqa: F401  (read-only reuse of the round-3 helpers)

ENTRY_DIR = paths.REPO_ROOT / "docs" / "preregistration"
ENTRY_RE = re.compile(r"hydromet_round4_code_pins_v(\d+)\.json$")
EXPERIMENT = "hydromet_round4/code_pins"


def rel_of(path) -> str:
    return str(Path(path).resolve().relative_to(paths.REPO_ROOT.resolve()))


def latest_entry() -> Path:
    found = sorted((int(m.group(1)), p) for p in ENTRY_DIR.glob("hydromet_round4_code_pins_v*.json")
                   if (m := ENTRY_RE.search(p.name)))
    if not found:
        raise SystemExit("no M6 round-4 code-pin entry exists: register one first (P3-1 step 1)")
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
