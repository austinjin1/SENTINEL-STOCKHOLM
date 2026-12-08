#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""USGS relative spectral response tables of Landsat 5 TM, Landsat 7 ETM+, Landsat 8 OLI and Landsat 9 OLI-2,
downloaded from the official USGS source (lead ruling O12, orbit_round3_lead_rulings_02.md; amendment §2.3 item 1).

1. Each workbook is downloaded from the USGS Landsat spectral-characteristics viewer
   (``https://landsat.usgs.gov/landsat/spectral_viewer/bands/<file>``) into ``raw/usgs_rsr/``. The script refuses to
   overwrite a file, checks that it is a readable workbook, and records its sha256.
2. A manifest ``manifests/usgs_rsr_landsat.json`` records the URL, the retrieval time (UTC), the bytes and the sha256
   of each file. For L8 / L9 it also says whether the file equals the earlier copy in ``raw/srf`` (manifest
   ``srf_tables_raw``, downloaded 2026-10-22 from the same USGS URLs).
3. The SRF centroid of every band is computed as in ``sentinel.data.sources.gloria.srf_table``: the RSR on a 1 nm grid
   over its full measured range, then sum(λ · RSR) / sum(RSR). It is written with the file sha256s to the pin
   ``docs/preregistration/orbit_round3_srf_landsat.json``, which ``sentinel/models/orbit_v3/srf.py`` reads.
4. The four files, the manifest and the pin are set to 0444.

    python -B scripts/data/orbitv3_usgs_rsr.py
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.data.sources import gloria as G  # noqa: E402

BASE = "https://landsat.usgs.gov/landsat/spectral_viewer/bands/"
FILES = {"L5": "L5_TM_RSR.xlsx", "L7": "L7_ETM_RSR.xlsx", "L8": "L8_OLI_RSR.xlsx", "L9": "L9_OLI2_RSR.xlsx"}
OUT = paths.RAW / "usgs_rsr"
MANIFEST = paths.MANIFESTS / "usgs_rsr_landsat.json"
PIN = paths.REPO_ROOT / "docs" / "preregistration" / "orbit_round3_srf_landsat.json"
EARLIER = paths.RAW / "srf"
TM_SHEET = {"Blue": "B1", "Green": "B2", "Red": "B3", "NIR": "B4", "SWIR(5)": "B5", "SWIR(7)": "B7"}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def centroid(wl, rsr) -> float:
    wl, rsr = np.asarray(wl, float), np.asarray(rsr, float)
    grid = np.arange(int(np.floor(wl.min())), int(np.ceil(wl.max())) + 1)
    o = np.argsort(wl)
    r = np.clip(np.interp(grid, wl[o], rsr[o], left=0.0, right=0.0), 0, None)
    return float((r * grid).sum() / r.sum())


def tm_bands(path: Path) -> dict:
    """TM / ETM+ workbook: one sheet per band, header ['Wavelength', 'Band N'], rows [λ, RSR]."""
    out = {}
    for name, rows in G.read_xlsx(path).items():
        key = name.split("-")[0]
        if key not in TM_SHEET:
            continue                                   # 'Plot of AllBands', 'Pan-L7'
        body = [r for r in rows[1:] if r and isinstance(r[0], float) and len(r) > 1 and isinstance(r[1], float)]
        out[TM_SHEET[key]] = centroid([r[0] for r in body], [r[1] for r in body])
    if sorted(out) != sorted(TM_SHEET.values()):
        raise SystemExit(f"{path.name}: bands {sorted(out)} != {sorted(TM_SHEET.values())}")
    return out


def oli_bands(path: Path) -> dict:
    return {b: centroid(df.wavelength_nm, df.rsr) for b, df in G.load_oli_rsr(path).items()}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rec = []
    for sensor, name in FILES.items():
        f = OUT / name
        if f.exists():
            raise SystemExit(f"{f} exists: refusing to overwrite (the files are pinned 0444)")
        url = BASE + name
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research data client)"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
            final_url = resp.geturl()
        if data[:2] != b"PK":
            raise SystemExit(f"{url}: not a workbook (first bytes {data[:16]!r})")
        f.write_bytes(data)
        G.read_xlsx(f)                                # parses
        rec.append({"sensor": sensor, "file": str(f), "url": url, "final_url": final_url,
                    "retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                    "bytes": len(data), "sha256": sha(f),
                    "equals_raw_srf_copy": (sha(EARLIER / name) == sha(f)) if (EARLIER / name).is_file() else None})
    cents = {"L5": tm_bands(OUT / FILES["L5"]), "L7": tm_bands(OUT / FILES["L7"]),
             "L8": oli_bands(OUT / FILES["L8"]), "L9": oli_bands(OUT / FILES["L9"])}
    man = {"name": "usgs_rsr_landsat", "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "description": "USGS Landsat 5 TM, Landsat 7 ETM+, Landsat 8 OLI and Landsat 9 OLI-2 relative spectral "
                          "response workbooks, official USGS spectral-characteristics viewer (lead ruling O12)",
           "license": "USGS (public domain)", "source": BASE, "files": rec,
           "script": "scripts/data/orbitv3_usgs_rsr.py", "script_sha256": sha(Path(__file__))}
    MANIFEST.write_text(json.dumps(man, indent=1) + "\n")
    pin = {"ruling": "orbit_round3_lead_rulings_02.md O12; amendment §2.3 item 1",
           "method": "RSR on a 1 nm grid over its measured range (linear interpolation, negatives clipped), "
                     "centroid = sum(lambda * RSR) / sum(RSR) (as sentinel.data.sources.gloria.srf_table)",
           "centroids": cents, "files_sha256": {r["sensor"]: r["sha256"] for r in rec},
           "files": {r["sensor"]: r["file"] for r in rec}, "manifest": str(MANIFEST), "manifest_sha256": sha(MANIFEST)}
    PIN.write_text(json.dumps(pin, indent=1) + "\n")
    for p in [OUT / n for n in FILES.values()] + [MANIFEST, PIN]:
        os.chmod(p, 0o444)
    print(json.dumps({"files": [(r["sensor"], r["sha256"][:12], r["bytes"], r["equals_raw_srf_copy"]) for r in rec],
                      "centroids": cents, "pin_sha256": sha(PIN), "manifest_sha256": sha(MANIFEST)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
