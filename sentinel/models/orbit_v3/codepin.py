# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Pre-review code pin of round-3 development fits (lead rulings part 3, P3-1; O7).

Before any development fit, a registry row of experiment :data:`EXPERIMENT` is written from
``scripts/adhoc/orbit/orbit_r3_code_pin.py``. Its ``extra.sha256`` maps every repository file the fit imports to its
sha256, together with the configuration and data files it reads, and it carries ``extra.pre_review = true``. The code
review runs in parallel. A file changed after the pin needs a new pin row before the next fit.

**Import closure.** The closure of an entry script is the static import closure that
``scripts/eval/orbit_look_closure.py`` computes: every import at module or function level, followed transitively,
together with every package ``__init__.py``.

**Check.** :func:`require_code_pin` refuses a fit unless some pin row maps every file of the entry's closure, its
configurations and its data to their current sha256.
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

from ...core import paths

EXPERIMENT = "orbit_round3/code_pin"
METRIC = "n_files_pinned"
ATLAS_ENTRY = ("scripts/train/orbitv3_atlas.py",)
COMPARATOR_ENTRY = ("scripts/train/orbitv3_comparators.py",)
ARM_ENTRY = ("scripts/train/orbitv2_arm.py",)
BUILD_ENTRY = ("scripts/data/orbitv3_build_dev_v6a.py",)
ALL_ENTRIES = ATLAS_ENTRY + COMPARATOR_ENTRY + ARM_ENTRY + BUILD_ENTRY
CONFIGS = {"scripts/train/orbitv3_atlas.py": ("configs/orbit_v3/atlas.yaml", "configs/orbit_v2/a0.yaml",
                                              "configs/orbit/satwq.yaml"),
           "scripts/train/orbitv3_comparators.py": (),
           "scripts/train/orbitv2_arm.py": ("configs/orbit_v2/a0.yaml", "configs/orbit_v2/a1_c1.yaml",
                                            "configs/orbit_v2/a1_c2.yaml", "configs/orbit_v2/a1_c3.yaml",
                                            "configs/orbit_v2/a0_tss.yaml", "configs/orbit_v2/a0_turb.yaml",
                                            "configs/orbit/satwq.yaml"),
           "scripts/data/orbitv3_build_dev_v6a.py": ()}
DATA = ("docs/preregistration/orbit_testL_ids_20261207.txt", "docs/preregistration/orbit_round3_srf_landsat.json")
DATA_ABS = (paths.PROCESSED / "gloria" / "srf_info.parquet", paths.MANIFESTS / "usgs_rsr_landsat.json",
            *(paths.RAW / "usgs_rsr" / n for n in ("L5_TM_RSR.xlsx", "L7_ETM_RSR.xlsx", "L8_OLI_RSR.xlsx",
                                                   "L9_OLI2_RSR.xlsx")))   # O12: pinned in the next code pin


class CodePinError(RuntimeError):
    pass


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def _closure_tool():
    f = paths.REPO_ROOT / "scripts" / "eval" / "orbit_look_closure.py"
    spec = importlib.util.spec_from_file_location("_orbit_look_closure", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def files_for(entries) -> list[str]:
    tool = _closure_tool()
    out = set(tool.static_closure(tuple(entries)))
    for e in entries:
        out |= set(CONFIGS.get(e, ()))
    out |= set(DATA)
    return sorted(out)


def pin_map(entries) -> dict:
    m = {rel: _sha(paths.REPO_ROOT / rel) for rel in files_for(entries)}
    m.update({str(p): _sha(p) for p in DATA_ABS})
    return m


def require_code_pin(entries, *, what: str, registry_path=None) -> dict:
    from ...core.registry import read_registry

    want = pin_map(entries)
    rows = [r for r in read_registry(registry_path) if r.get("experiment") == EXPERIMENT
            and (r.get("extra") or {}).get("pre_review") is True]
    for r in reversed(rows):
        have = (r.get("extra") or {}).get("sha256") or {}
        if all(have.get(k) == v for k, v in want.items()):
            return r
    stale = []
    if rows:
        have = (rows[-1].get("extra") or {}).get("sha256") or {}
        stale = sorted(k for k, v in want.items() if have.get(k) != v)[:10]
    raise CodePinError(f"{what}: no pre-review code-pin row ({EXPERIMENT}) pins the {len(want)} files this run imports "
                       f"at their current sha256 (P3-1). Unpinned or changed: {stale}")
