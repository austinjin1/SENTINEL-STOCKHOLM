#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round 4: lock the U-1 screening cell KEYS-ONLY (lead ruling of 2026-12-14; plan §2A).

    python -B scripts/data/hydromet_r4_u1_lock.py            # dry run: prints the counts, writes nothing
    python -B scripts/data/hydromet_r4_u1_lock.py --register # writes the lock (0444) and one registry row

U-1 = FINAL test-role sites (``docs/preregistration/sonde_split.json``) x the train block (WY2008-2021), scored once
after K2-R4 by each fold's model on its own region's sites. This script reads ONLY keys: the split file (site roles,
basin groups, time blocks, embargo), the track-R fold file (``fold_of``) and the round-3 pool's ``locations.parquet``
(``site``, ``keep`` columns, to prove 0 overlap). It opens no label, observation, forcing or prediction file, and
the lock records ``label_values_read: false``. It refuses to overwrite an existing lock.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import os
import sys


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    import pandas as pd

    from sentinel.core import paths
    from sentinel.hydromet_sota.r4 import pins as P4

    pre = paths.REPO_ROOT / "docs" / "preregistration"
    split_f, folds_f = pre / "sonde_split.json", pre / "hydromet_track_r_folds.json"
    loc_f = paths.DATA_ROOT / "processed" / "hydromet_r3_pool" / "locations.parquet"
    out = pre / "hydromet_round4_u1_lock.json"
    if out.exists():
        raise SystemExit(f"{out} exists: the lock is written once")
    split = json.loads(split_f.read_text())
    fold_of = json.loads(folds_f.read_text())["fold_of"]
    sites = sorted(s for s, r in split["site_role"].items() if r == "test")
    groups = {s: split["basin_group"][s] for s in sites}
    train_groups = {split["basin_group"][s] for s, r in split["site_role"].items() if r != "test"}
    pool = pd.read_parquet(loc_f, columns=["site", "keep"])
    overlap = sorted(set(sites) & set(pool["site"]))
    if overlap:
        raise SystemExit(f"{len(overlap)} U-1 sites are in the round-3/4 pool: U-1 would not be untouched")
    shared = sorted(set(groups.values()) & train_groups)
    if shared:
        raise SystemExit(f"{len(shared)} U-1 basin groups are shared with train/val-role sites")
    folds = {s: fold_of.get(s) for s in sites}
    body = {
        "cell": "U-1: FINAL test-role sites x train block (M6 round 4 pre-England screening veto; plan §2A)",
        "written": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "authority": "lead ruling by message 2026-12-14 (after plan revision 1): U-1 ruled in as a screening gate, "
                     "not a claim cell; lock keys-only before any S4 number; score once after K2-R4; a failure stops "
                     "the England look",
        "label_values_read": False,
        "files_read": {"sonde_split.json": _sha(split_f), "hydromet_track_r_folds.json": _sha(folds_f),
                       "hydromet_r3_pool/locations.parquet (columns site, keep only)": _sha(loc_f)},
        "block": {"name": "train", "dates": split["time_blocks"]["train"], "embargo_days": split["embargo_days"],
                  "note": "the train block starts the frame; no embargo applies at its start"},
        "n_sites": len(sites), "n_basin_groups": len(set(groups.values())),
        "n_by_fold": dict(sorted(collections.Counter(str(f) for f in folds.values()).items())),
        "scored_only_with_a_fold": True,
        "overlap_with_r3_r4_pool": 0, "basin_groups_shared_with_other_roles": 0,
        "sites": [{"site": s, "basin_group": groups[s], "fold": folds[s]} for s in sites],
    }
    print(json.dumps({k: v for k, v in body.items() if k != "sites"}, indent=1))
    if not a.register:
        return 0
    entry_sha, _, entry_row = P4.verify_entry(must_pin=[P4.rel_of(__file__)])
    body.update({"code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row})
    out.write_text(json.dumps(body, indent=1))
    os.chmod(out, 0o444)
    sha = _sha(out)
    from sentinel.core.registry import log_result

    row = log_result(workstream="M6-hydromet", experiment="M6R4/u1_lock", model="u1_lock", metric="n_sites",
                     value=float(len(sites)), split="U-1 keys only (FINAL test-role sites x train block); no label read",
                     artifacts=[str(out)], notes="keys-only lock of the U-1 screening cell, before any S4 number",
                     extra={"pre_review": True, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
                            "record_sha256": sha, "label_values_read": False,
                            "n_basin_groups": body["n_basin_groups"], "n_by_fold": body["n_by_fold"]})
    print(json.dumps({"lock": str(out), "sha256": sha, "row": row["id"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
