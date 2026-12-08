# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Band wavelengths of SatWQ-Atlas (orbit_round3_amendment.md §2.3 item 1).

λ is the SRF centroid of each band:
- **S2A, S2B:** from the pinned ``processed/gloria/srf_info.parquet`` (ESA SRF workbook v3.2).
- **L5 TM, L7 ETM+, L8 OLI, L9 OLI-2:** from the official USGS relative spectral response workbooks (lead ruling O12),
  downloaded by ``scripts/data/orbitv3_usgs_rsr.py`` and pinned in :data:`LANDSAT_PIN` with the files' sha256.
  Every read re-hashes the four workbooks. Without the pin, or with a changed file, a request for a Landsat wavelength
  fails closed (:class:`SRFError`). The L8 / L9 centroids equal ``srf_info``'s: the same USGS files.

AquaCorr names its columns by a nominal wavelength (``rrs_<nm>``). A column maps to the band of its sensor whose
centroid is nearest, within :data:`MAX_NM_GAP`; any other column is an error.

The one-hot ablation (A-b) needs a band vocabulary, :func:`band_vocab`: one id per (sensor, band). It holds S2A and
S2B with 12 bands each (view S and view A share the id of the same band) and L5 / L7 / L8 / L9 with their AquaCorr
bands.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ...core import paths
from ..orbit import data as D

SRF_INFO = paths.PROCESSED / "gloria" / "srf_info.parquet"
LANDSAT_PIN = paths.REPO_ROOT / "docs" / "preregistration" / "orbit_round3_srf_landsat.json"
LANDSAT = ("L5", "L7", "L8", "L9")
MAX_NM_GAP = 15.0
S2_ALIAS = {"S2C": "S2A"}              # as v1 (orbit.data.band_wavelengths): no S2C SRF table locally
# AquaCorr band sets per sensor (nominal nm), read from the GLORIA-sourced rows of the AquaCorr table (2026-12-07);
# L9 follows OLI-2. dev_v6a's build records the sets it finds (info.json 'band_slots') and the loader checks them.
AQUACORR_BANDS = {"L5": (486, 571, 660, 839, 1678, 2217), "L7": (479, 561, 661, 835, 1650, 2208),
                  "L8": (443, 483, 561, 655, 865, 1609, 2201), "L9": (443, 482, 561, 654, 865, 1608, 2201),
                  "S2A": (492, 560, 665, 865, 1614, 2202), "S2B": (492, 559, 665, 864, 1610, 2186)}


class SRFError(RuntimeError):
    pass


def centroids(landsat: dict | None = None, info_path: Path = SRF_INFO, pin: Path = LANDSAT_PIN) -> dict:
    """{sensor: {band: centroid_nm}}: S2A / S2B from ``srf_info``; L5 / L7 / L8 / L9 from the USGS pin (verified), or
    from ``landsat`` in a test. Without either, the Landsat sensors are absent and :func:`band_of` refuses them."""
    import hashlib

    info = pd.read_parquet(info_path)
    out = {}
    for s in ("S2A", "S2B"):
        g = info[info.sensor == s]
        if g.empty:
            raise SRFError(f"{info_path}: no SRF rows for {s}")
        out[s] = {str(b): float(c) for b, c in zip(g.band, g.centroid_nm)}
    if landsat is not None:
        out.update({s: dict(v) for s, v in landsat.items()})
    elif Path(pin).is_file():
        rec = json.loads(Path(pin).read_text())
        for s in LANDSAT:
            f = Path(rec["files"][s])
            if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != rec["files_sha256"][s]:
                raise SRFError(f"{f}: missing or changed since the USGS RSR pin {Path(pin).name} (O12)")
        out.update({s: {str(b): float(c) for b, c in rec["centroids"][s].items()} for s in LANDSAT})
    return out


def band_of(sensor: str, nm: float, table: dict) -> tuple[str, float]:
    """(band name, SRF centroid) of an AquaCorr nominal wavelength."""
    s = S2_ALIAS.get(sensor, sensor)
    if s not in table:
        raise SRFError(f"no SRF centroids for {sensor}: the USGS RSR tables must be pinned in "
                       f"{LANDSAT_PIN.name} before an Atlas fit reads {sensor} rows (amendment §2.3 item 1; O12)")
    bands = table[s]
    name, c = min(bands.items(), key=lambda kv: abs(kv[1] - nm))
    if abs(c - nm) > MAX_NM_GAP:
        raise SRFError(f"{sensor} {nm} nm: nearest band {name} at {c:.1f} nm is more than {MAX_NM_GAP} nm away")
    return name, c


def view_a_lambda(sensor, nm, table: dict) -> np.ndarray:
    """SRF centroids [N, B] for AquaCorr slot wavelengths ``nm`` [N, B] (NaN slots stay NaN)."""
    sensor, nm = np.asarray(sensor).astype(str), np.asarray(nm, float)
    out = np.full(nm.shape, np.nan, np.float32)
    cache = {}
    for i, j in zip(*np.nonzero(np.isfinite(nm))):
        key = (sensor[i], float(nm[i, j]))
        if key not in cache:
            cache[key] = band_of(*key, table)[1]
        out[i, j] = cache[key]
    return out


def band_vocab(table: dict) -> dict[tuple[str, str], int]:
    """(sensor, band) -> id for the one-hot ablation. S2 bands by v1 names (B01..B12)."""
    voc = {}
    for s in ("S2A", "S2B"):
        for b in D.BANDS:
            voc[(s, b)] = len(voc)
    for s in ("L5", "L7", "L8", "L9"):
        for nm in AQUACORR_BANDS[s]:
            name = band_of(s, nm, table)[0] if s in table else f"{nm}nm"
            if (s, name) not in voc:
                voc[(s, name)] = len(voc)
    return voc


def s2_band_name(sensor: str, nm: float, table: dict) -> str:
    """v1 name (B01..B12) of an S2 band given by its nominal wavelength."""
    name = band_of(sensor, nm, table)[0]
    return "B" + name[1:].zfill(2) if name[1:].isdigit() else name


def view_a_bids(sensor, nm, table: dict, voc: dict) -> np.ndarray:
    sensor, nm = np.asarray(sensor).astype(str), np.asarray(nm, float)
    out = np.full(nm.shape, -1, np.int64)
    for i, j in zip(*np.nonzero(np.isfinite(nm))):
        s = S2_ALIAS.get(sensor[i], sensor[i])
        name = s2_band_name(s, nm[i, j], table) if s.startswith("S2") else band_of(s, nm[i, j], table)[0]
        out[i, j] = voc[(s, name)]
    return out


def view_s_bids(platforms, voc: dict) -> np.ndarray:
    p = [S2_ALIAS.get(str(x), str(x)) for x in np.asarray(platforms)]
    return np.array([[voc[(s if s in ("S2A", "S2B") else "S2A", b)] for b in D.BANDS] for s in p], np.int64)
