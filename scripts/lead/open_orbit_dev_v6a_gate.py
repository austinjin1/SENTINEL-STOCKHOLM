"""Lead-only: write the M2 gate row ``orbit_round3/dev_v6a_build_gate`` (2026-12-08).

The gate allows ``scripts/data/orbitv3_build_dev_v6a.py`` to run its single value-reading build of dev_v6a.

What the script checks before it writes:
- ``extra.builder_sha256`` is copied from the M2 keys row, and every one of the nine files must hash on disk to exactly
  that value. Otherwise the script refuses.
- It refuses if a value-reading build row already exists, or if a gate row with this map already exists.

``wqp_v2_review`` is PRE_REVIEW: ``sentinel/data/wqp_v2.py`` is in the focused re-review. If that review fails, the build
and every Atlas row built on it are superseded (lead rulings 02, P3-1).

The lead checked these protections in the code (2026-12-08) before opening the gate:
- WQP values are read only for non-test-role stations, dated <= 2023-12-31, with the filter applied at read time
  (``devv6a.wqp_label_stations`` and ``read_wqp_results``).
- AquaCorr values are read only for keys-pass rows: role train or val, Test-L ids, Test-S scene keys and protected ids
  excluded (``devv6a.select``).
- The read ids are audited after the read (``audit_ids``).

Run it dry first; pass ``--register`` to write the row.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from sentinel.core.registry import log_result, read_registry  # noqa: E402

KEYS_ROW = "16d119c8074b"
EXP_GATE, EXP_BUILD = "orbit_round3/dev_v6a_build_gate", "orbit_round3/dev_v6a_build"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    rows = read_registry()
    keys = [r for r in rows if r.get("id") == KEYS_ROW]
    if len(keys) != 1 or keys[0].get("experiment") != "orbit_round3/dev_v6a_keys":
        raise SystemExit(f"REFUSED: keys row {KEYS_ROW} not found as orbit_round3/dev_v6a_keys")
    want = (keys[0].get("extra") or {}).get("builder_sha256")
    if not isinstance(want, dict) or len(want) != 9:
        raise SystemExit("REFUSED: keys row lacks the nine-file builder_sha256 map")
    for rel, h in want.items():
        got = sha(REPO / rel)
        if got != h:
            raise SystemExit(f"REFUSED: {rel} hashes {got[:12]} on disk, keys row pins {h[:12]}")
    if any(r.get("experiment") == EXP_BUILD for r in rows):
        raise SystemExit("REFUSED: a dev_v6a value-reading build row already exists")
    if any(r.get("experiment") == EXP_GATE and (r.get("extra") or {}).get("builder_sha256") == want for r in rows):
        raise SystemExit("REFUSED: a gate row with this builder map already exists")
    extra = {"written_by": "lead", "builder_sha256": want, "wqp_v2_review": "PRE_REVIEW", "keys_row": KEYS_ROW,
             "gate_script": "scripts/lead/open_orbit_dev_v6a_gate.py",
             "lead_checks": ["nine builder files hash to the keys-row map on disk",
                             "WQP read: non-test-role stations, date <= 2023-12-31 at read time",
                             "AquaCorr read: keys-pass rows only (train/val roles; Test-L, Test-S, protected excluded)",
                             "post-read audit_ids present"]}
    print(json.dumps({"experiment": EXP_GATE, "extra": extra}, indent=1)[:1500])
    if not a.register:
        print("dry run: nothing written (pass --register)")
        return 0
    row = log_result(workstream="M2-orbit", experiment=EXP_GATE, model="lead_gate", metric="build_gate_open",
                     value=1.0, split="dev_v6a (single value-reading build)",
                     notes="Lead gate for the single dev_v6a value-reading build, PRE_REVIEW (P3-1 at-risk): "
                           "superseded with every Atlas row if wqp_v2 fails its focused re-review.",
                     extra=extra)
    print(f"gate row {row['id']} written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
