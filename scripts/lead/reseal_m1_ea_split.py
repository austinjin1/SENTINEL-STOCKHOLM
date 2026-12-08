"""Lead, format-only reseal of M1's England draw (docs/preregistration/sonde_ea_split.json) into M6's contract form.

M1's file (row 83bf8f0e4466) records an EMPTY draw. It carries the M6 split sha only nested under
``hydromet_ea_split.core_sha256``, but the contract checked by ``sentinel.hydromet_sota.ea_split.verify_m1`` requires a
top-level ``hydromet_ea_split_sha256`` among ``core_keys``. This script keeps every field of M1's file, adds the
top-level key, seals the result with ``ea_split.seal_m1``, and checks it with ``verify_m1``. M1's decision (an empty
list) is unchanged. It writes only with ``--write``; otherwise it prints what it would write.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sentinel.hydromet_sota import ea_split  # noqa: E402

M1_FILE = REPO / "docs" / "preregistration" / "sonde_ea_split.json"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    m6 = json.loads(ea_split.SPLIT_FILE.read_text())
    old = json.loads(M1_FILE.read_text())
    extras = {k: v for k, v in old.items() if k not in ("core_keys", "sha256", "m1_test_groups")}
    extras["format_reseal"] = ("lead, 2026-12-07: format-only reseal into the ea_split contract (top-level "
                               "hydromet_ea_split_sha256); M1's draw and decision unchanged; previous file sha256 "
                               + old["sha256"])
    new = ea_split.seal_m1(m6, old["m1_test_groups"], **extras)
    groups = ea_split.verify_m1(new, m6)
    assert new["m1_test_groups"] == old["m1_test_groups"] and groups == sorted(old["m1_test_groups"])
    print(json.dumps({"m1_test_groups": groups, "hydromet_ea_split_sha256": new["hydromet_ea_split_sha256"],
                      "n_core_keys": len(new["core_keys"]), "sha256": new["sha256"]}, indent=1))
    if a.write:
        M1_FILE.write_text(json.dumps(new, indent=1, ensure_ascii=False) + "\n")
        print("written:", M1_FILE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
