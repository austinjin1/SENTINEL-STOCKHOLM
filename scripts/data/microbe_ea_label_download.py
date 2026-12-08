#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Download the England label file once, after the ids freeze (deviations 02 §5.4; M3E §5; deviations 03 §2.1;
England driver review fix E7). **Run with ``python -I``.** It never parses the file: it checks only the bytes.

**Refusals, in order:**
- no frozen ids file (0444), or no `ids_frozen` registry row;
- a `label_pinned` row already exists (the file is downloaded once);
- the target directory is not new, or lies inside the repository, the data root or the runs root (firewall,
  M3E §6).

**Steps:**
1. Fetch `water_chem.csv` from Zenodo record 18668846 (`curl --fail`, a generic user agent).
2. Check the size (309,159 bytes) and the md5 (`39cf8a63480a8b1e872e329cc7839a6e`), both pinned 2026-11-10. On a
   mismatch it stops and reports, and reads nothing.
3. Compute the sha256 and set the file to 0444.
4. Write the pre-look row `label_pinned`: experiment `microbe_ea_test`, split `ea_england/label_download`, the value
   the byte size, extra md5, sha256 and path.

The lead writes the sha256 into `FREEZE_microbe_ea.json` (OQ7).

    python -I -B scripts/data/microbe_ea_label_download.py --target /home/bcheng/STOCKHOLM/ea_labels/<UTC date>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

URL = "https://zenodo.org/api/records/18668846/files/water_chem.csv/content"
UA = "SENTINEL-v2 research (public-data download)"


def pre_look_rows(metric: str) -> list:
    from sentinel.models.microbe import testlook_ea as EA

    return [r for r in EA.test_rows() if r.get("metric") == metric]


def main(argv=None) -> int:
    from sentinel.models.microbe import testlook_ea as EA

    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, help="a NEW directory outside every project root")
    a = ap.parse_args(argv)
    if not sys.flags.isolated:
        raise SystemExit("run with python -I")
    EA.load_ids()                                           # exists and is 0444
    if not pre_look_rows("ids_frozen"):
        raise SystemExit("no ids_frozen row: the ids freeze precedes the label download (dev02 §5.3)")
    if pre_look_rows("label_pinned"):
        raise SystemExit("a label_pinned row exists: the label file is downloaded once")
    tgt = Path(a.target)
    if tgt.exists() and any(tgt.iterdir()):
        raise SystemExit(f"{tgt} is not empty: the label file goes into its own new directory")
    if not EA._outside_all_roots(tgt / EA.LABEL_NAME):
        raise SystemExit("the target lies inside a project root (firewall, M3E §6)")
    tgt.mkdir(parents=True, exist_ok=True)
    f = tgt / EA.LABEL_NAME
    subprocess.run(["curl", "-sS", "--fail", "--retry", "3", "-A", UA, "-o", str(f), URL], check=True)
    size = f.stat().st_size
    md5 = EA.md5_file(f)
    if size != EA.LABEL_SIZE or md5 != EA.LABEL_MD5:
        raise SystemExit(f"downloaded {size} bytes, md5 {md5}: differs from the pins; stop and report")
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    os.chmod(f, 0o444)
    from sentinel.core.registry import log_result

    row = log_result(workstream="M3-microbe", experiment="microbe_ea_test", model="microbe_ea_label_download",
                     metric="label_pinned", value=float(size), split="ea_england/label_download",
                     extra={"md5": md5, "sha256": sha, "path": str(f), "url": URL},
                     notes="dev02 §5.4 label download; bytes checked, never parsed (dev03 §2.1 pre-look row)")
    print(json.dumps({"path": str(f), "size": size, "md5": md5, "sha256": sha, "row": row["id"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
