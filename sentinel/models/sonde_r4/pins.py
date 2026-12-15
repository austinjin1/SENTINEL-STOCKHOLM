# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Code-pin entries of M1 round 4: P3-1 development only. Each entry is registered with ``extra.pre_review = true``
before the first development run. Nothing becomes final before an independent review passes and the lead stamps.

An entry is ``docs/preregistration/sonde_round4_code_pins_v<N>.json``, 0444, written and registered by
``scripts/data/sonde_r4_codepin.py``. It lists the sha256 of:
- every round-4 code file;
- every repo module on their import closure;
- the data files the runs read. A directory gets an aggregate: the sha256 of its sorted (relative path, sha256) list.
A run proceeds only if the newest entry still matches every listed object, pins the run's own script, and has its
registry row (experiment ``sonde_r4/code_pins``, pre_review true, not superseded)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from sentinel.core import paths

ENTRY_DIR = paths.REPO_ROOT / "docs" / "preregistration"
ENTRY_RE = re.compile(r"sonde_round4_code_pins_v(\d+)\.json$")
EXPERIMENT = "sonde_r4/code_pins"


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def resolve(key: str) -> Path:
    """'$RUNS/…' and '$DATA/…' keys are run and data paths; any other key is relative to the repo."""
    if key.startswith("$RUNS/"):
        return paths.RUNS_ROOT / key[len("$RUNS/"):]
    if key.startswith("$DATA/"):
        return paths.DATA_ROOT / key[len("$DATA/"):]
    return paths.REPO_ROOT / key


def dir_sha(d: Path, pattern: str = "*") -> str:
    """Aggregate of a directory: sha256 over the sorted (relative path, file sha256) list of matching files."""
    d = Path(d)
    rows = [[str(p.relative_to(d)), sha256(p)] for p in sorted(d.rglob(pattern)) if p.is_file()]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def pin_of(key: str, kind: str) -> str:
    p = resolve(key)
    return dir_sha(p, "*.npz") if kind == "dir_npz" else dir_sha(p) if kind == "dir" else sha256(p)


def latest_entry() -> Path:
    found = sorted((int(m.group(1)), p) for p in ENTRY_DIR.glob("sonde_round4_code_pins_v*.json")
                   if (m := ENTRY_RE.search(p.name)))
    if not found:
        raise SystemExit("no M1 round-4 code-pin entry exists: register one first (P3-1)")
    return found[-1][1]


def registered(entry_sha: str, registry_path=None) -> dict | None:
    rows = []
    reg = Path(registry_path) if registry_path else paths.REPO_ROOT / "results" / "registry.jsonl"
    with open(reg) as fh:
        for line in fh:
            if EXPERIMENT in line:
                rows.append(json.loads(line))
    all_sup = set()
    with open(reg) as fh:
        for line in fh:
            if '"supersedes"' in line and EXPERIMENT in line:
                r = json.loads(line)
                if r.get("supersedes"):
                    all_sup.add(r["supersedes"])
    for r in rows:
        ex = r.get("extra") or {}
        if r.get("experiment") == EXPERIMENT and ex.get("entry_sha256") == entry_sha and ex.get("pre_review") is True:
            if r["id"] in all_sup:
                raise SystemExit(f"code-pin entry row {r['id']} is superseded: use the entry that supersedes it")
            return r
    return None


def verify_entry(entry=None, *, must_pin=(), registry_path=None) -> tuple[str, dict, str]:
    """(entry sha256, entry body, registry row id). SystemExit on any changed object, an unpinned script or a missing
    registry row."""
    p = Path(entry) if entry else latest_entry()
    body = json.loads(p.read_text())
    bad = [k for k, rec in body["pins"].items() if pin_of(k, rec["kind"]) != rec["sha256"]]
    if bad:
        raise SystemExit(f"code-pin entry {p.name}: {len(bad)} pinned object(s) changed: {bad[:6]}")
    missing = [m for m in must_pin if m not in body["pins"]]
    if missing:
        raise SystemExit(f"code-pin entry {p.name} does not pin {missing}: refusing")
    sha = sha256(p)
    row = registered(sha, registry_path)
    if row is None:
        raise SystemExit(f"code-pin entry {p.name} ({sha[:12]}…) has no registry row with pre_review = true: refusing")
    return sha, body, row["id"]


def require(script_file: str) -> dict:
    """Entry check for a round-4 script: returns {"entry": name, "entry_sha256", "codepin_row"}."""
    rel = str(Path(script_file).resolve().relative_to(paths.REPO_ROOT.resolve()))
    sha, body, row = verify_entry(must_pin=(rel,))
    return {"entry": body["entry"], "entry_sha256": sha, "codepin_row": row}
