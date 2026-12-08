#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Content-hashed manifests of the frozen sonde tiers (plan D-10; `sonde_round3_amendment.md` §5.1), re-issued after
review finding F9 of code-pin entry 08.

**What is hashed (F9).**
- Only the per-site files of train- and val-role sites of the stamped split (`docs/preregistration/sonde_split.json`)
  that are not reserved (`sentinel.data.reserved.exclude_reserved`).
- Test-role and reserved new-site files are never opened. They are not listed, and not counted by id.
- Tier-level files that hold rows of all sites (index, QC counts, splice log, comparisons) are not opened. Their names
  are listed as "not hashed".

**Outputs.**
- A NEW manifest outside the tier: `$SENTINEL_RUNS/sonde/round3/tier_manifests/manifest_<tier>__<resolved dir>.json`,
  chmod 0444. The name contains "manifest", so `reserved.preclaim_audit` opens it.
- One counts row per tier, superseding the first issue's row (`--supersede tier=row_id`).
- Per tier: the resolved directory, file count, total bytes, a sha256 per file, and an aggregate sha256 over the sorted
  "path NUL sha256" lines.

    python -B scripts/data/sonde_r3_tier_manifest.py --supersede sonde_daily=ab042f21774a --supersede sonde_hourly=120543685ce3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sentinel.core import paths  # noqa: E402
from sentinel.core.registry import log_result  # noqa: E402
from sentinel.data.reserved import exclude_reserved  # noqa: E402
from sentinel.data.sonde_splits import SondeSplit  # noqa: E402

TIERS = ("sonde_daily", "sonde_hourly")
OUT = paths.RUNS_ROOT / "sonde" / "round3" / "tier_manifests"
SPLIT = REPO / "docs" / "preregistration" / "sonde_split.json"
ROLES = ("train", "val")
REASON = ("F9 (review of code-pin entry 08): the first issue hashed whole tiers, reserved new-site and test-role "
          "files included; re-issued over train/val-role, non-reserved per-site files only")


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def eligible(root: Path, site_role: dict) -> tuple[list[Path], list[str]]:
    """(per-site files to hash, names of tier-level files not opened). A per-site file is `<sites>/<site id>.parquet`;
    it is eligible only if its site has a train or val role and is not reserved. Nothing else is opened."""
    site_files = sorted((root / "sites").glob("*.parquet")) if (root / "sites").is_dir() else []
    ok_ids = set(exclude_reserved([s for s, r in site_role.items() if r in ROLES]))
    keep = [p for p in site_files if p.stem in ok_ids]
    others = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and p.parent != root / "sites")
    return keep, others


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--supersede", action="append", default=[], help="tier=row_id of the row this issue supersedes")
    a = ap.parse_args()
    sup = dict(x.split("=", 1) for x in a.supersede)
    role = SondeSplit.load(SPLIT).site_role
    OUT.mkdir(parents=True, exist_ok=True)
    for tier in TIERS:
        root = (paths.PROCESSED / tier).resolve()
        out = OUT / f"manifest_{tier}__{root.name}.json"
        if out.exists():
            print(f"{out} exists; a manifest is never rewritten")
            continue
        files, others = eligible(root, role)
        sha = {str(p.relative_to(root)): _sha(p) for p in files}
        agg = hashlib.sha256("\n".join(f"{k}\0{v}" for k, v in sha.items()).encode()).hexdigest()
        rec = {"tier": tier, "resolved": str(root), "roles": list(ROLES), "reserved_excluded": True,
               "n_files": len(files), "total_bytes": int(sum(p.stat().st_size for p in files)),
               "aggregate_sha256": agg, "not_hashed_tier_level_files": others,
               "split_sha256": _sha(SPLIT), "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "written_by": "scripts/data/sonde_r3_tier_manifest.py (M1, plan D-10, re-issued after F9)",
               "files": sha}
        out.write_text(json.dumps(rec, indent=1))
        out.chmod(0o444)
        row = log_result(workstream="M1-sonde", experiment="sonde_r3/tier_manifest", model=tier, metric="n_files",
                         value=float(len(files)), split="data (train/val-role, non-reserved)", n=len(files),
                         notes=f"D-10 content-hashed manifest of {tier} -> {root.name}. {REASON}",
                         artifacts=[str(out)], supersedes=sup.get(tier),
                         extra={"aggregate_sha256": agg, "manifest_sha256": _sha(out), "resolved": str(root),
                                "total_bytes": rec["total_bytes"], "n_not_hashed_tier_level": len(others)})
        print(json.dumps({"tier": tier, "n_files": len(files), "aggregate_sha256": agg, "manifest": str(out),
                          "registry_row": row["id"], "supersedes": sup.get(tier)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
