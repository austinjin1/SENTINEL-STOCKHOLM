#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Write the data manifest ``manifests/orbit_dev_v5m.json`` (arch-v2 amendment §4 item 5), which
``orbit_v2.looks.load_freeze`` requires (``data_manifest_sha256``; ``verify_manifest``).

Records the sha256 of the dev_v5m cache files as they stand (table, pixels, features, info.json, development context
cache and context-store pin). Before writing, it requires the table / pixels / features hashes to equal the ones the
build recorded in ``info.json["sha256"]`` and the context-store pin's chips hash to equal the artefact audit's. Reads no
row of any file (hashes only); writes no row anywhere else. Refuses to overwrite an existing manifest.

    python -B scripts/data/orbitv2_dev_v5m_manifest.py [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sentinel.core import paths  # noqa: E402
from sentinel.core.manifest import write_manifest  # noqa: E402
from sentinel.core.registry import file_sha256  # noqa: E402

NAME = "orbit_dev_v5m"
FILES = ("table.parquet", "pixels.npz", "features.npz", "info.json", "context/context_arrays.npz",
         "context/context_info.json", "context/context_meta.parquet", "context_store_pin/chips.parquet",
         "context_store_pin/pin.json")


def check(d: Path) -> dict:
    info = json.loads((d / "info.json").read_text())
    if info.get("version") != "dev_v5m":
        raise SystemExit(f"{d}/info.json: version {info.get('version')!r}, not dev_v5m")
    got = {f: file_sha256(d / f) for f in FILES}
    for f, want in (info.get("sha256") or {}).items():
        if got.get(f) != want:
            raise SystemExit(f"{f}: sha256 {got.get(f)} != the build's recorded {want}")
    if not {"table.parquet", "pixels.npz", "features.npz"} <= set(info.get("sha256") or {}):
        raise SystemExit("info.json does not record the build's table / pixels / features hashes")
    want = ((info.get("artefact_audit") or {}).get("context_store_pin") or {}).get("chips_sha256")
    if want != got["context_store_pin/chips.parquet"]:
        raise SystemExit(f"context_store_pin/chips.parquet sha256 != artefact audit's {want}")
    return got


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    d = paths.RUNS_ROOT / "orbit" / "cache" / "dev_v5m"
    got = check(d)
    out = paths.MANIFESTS / f"{NAME}.json"
    print(json.dumps({"dir": str(d), "sha256": got, "manifest": str(out)}, indent=1))
    if a.dry_run:
        return 0
    if out.exists():
        raise SystemExit(f"{out} exists; not overwritten")
    info = json.loads((d / "info.json").read_text())
    p = write_manifest(NAME, files=[d / f for f in FILES],
                       sources=["manifest:orbit_dev_v5", "manifest:s2_chips_aquacorr",
                                "manifest:s2_wqp_matchups", "manifest:s2_wqp_matchups_hist",
                                "manifest:s2_wqp_matchups_2026", "manifest:hydrolakes", "manifest:aquacorr_global",
                                "manifest:orbit_wqp_surface", "manifest:wqp_discrete"],
                       description="SENTINEL-Orbit dev_v5m (arch-v2 amendment §4): dev_v5 + co-located multi-target "
                                   "join, features, development context cache and context-store pin (train/val roles "
                                   "x <= 2023 only; protected rows never written)",
                       license="derived: AquaCorr CC-BY-4.0, WQP public, Copernicus Sentinel data, JRC GSW, "
                               "HydroLAKES CC-BY-4.0",
                       synthetic=False, stats={"build_sha256": info.get("sha256"), "counts": info.get("counts")})
    print(json.dumps({"written": str(p), "sha256": file_sha256(p)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
