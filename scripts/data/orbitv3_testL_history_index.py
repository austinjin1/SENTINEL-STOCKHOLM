#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The keys-only history index of the Test-L rows (lead ruling O41 Q3, Q4, Q9), built and pinned BEFORE the M2L freeze.

**Keys only.** It reads AquaCorr key columns (``devv6a.aquacorr_keys``: ids, site, coordinates, dates, sensor, QC,
region, source, MGRS tile and the same-day COUNT columns), the chip indexes (Test-S scene keys), the WQP station table
and the (site, date, characteristic) keys of the WQP partitions. No label value and no band value is read. The rules
are ``sentinel/models/orbit_v3/testl_rows.py`` (:func:`build_index`): dev_v6a's member rules with role test, dev_v6a's
history selection, dev_v6a's WQP site-date flag, and the Q9 partner stations.

Outputs (``--write`` only, once; each file O_EXCL, mode 0444) in ``sentinel_runs/orbit/v3/testL_history_index/``:
``targets.parquet`` (the 37,124 locked ids, t = 0..n-1), ``history.parquet`` (t, member, slot, dt_days),
``members.parquet``, ``flags.parquet`` (wqp_site_date per locked id), ``stations.parquet`` (Q9) and ``record.json``
(counts, ``keys_only: true``, ``label_values_read: false``). ``--pin`` then registers their sha256 under
``orbit_round3/testL_history_index_pin``. The look re-derives the index and compares it with these files.

    python -B scripts/data/orbitv3_testL_history_index.py                  # dry run: prints the record only
    python -B scripts/data/orbitv3_testL_history_index.py --out <scratch>  # dry run written to a scratch folder
    python -B scripts/data/orbitv3_testL_history_index.py --write          # once, after its review
    python -B scripts/data/orbitv3_testL_history_index.py --pin            # once, after --write
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "4")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.models.orbit.testlook import _sha_file  # noqa: E402
from sentinel.models.orbit_v3 import looks_l as LL  # noqa: E402
from sentinel.models.orbit_v3 import testl_rows as TL  # noqa: E402


class IndexError_(RuntimeError):
    pass


def locked_ids() -> np.ndarray:
    p = LL._abs(LL.LOCK["ids"])
    if _sha_file(p) != LL.LOCK["ids_sha256"]:
        raise IndexError_("the Test-L id list is not the stamped one")
    ids = np.array([int(x) for x in p.read_text().split()], np.int64)
    if len(ids) != LL.LOCK["n_ids"]:
        raise IndexError_(f"{len(ids)} locked ids, expected {LL.LOCK['n_ids']}")
    return ids


def write_once(p: Path, data: bytes) -> None:
    fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)


def write_index(idx: dict, out: Path, script_sha: str) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    for name in TL.INDEX_FILES:
        buf = io.BytesIO()
        idx[name[:-8]].to_parquet(buf, index=False)
        write_once(out / name, buf.getvalue())
        files[name] = _sha_file(out / name)
    rec = {**idx["record"], "files_sha256": files, "script_sha256": script_sha,
           "testl_rows_sha256": _sha_file(REPO / "sentinel/models/orbit_v3/testl_rows.py"),
           "devv6a_sha256": _sha_file(REPO / "sentinel/models/orbit_v3/devv6a.py"),
           "ids_sha256": LL.LOCK["ids_sha256"], "ruling": "O41 Q3, Q4, Q9 (row 2c01525d0d2a)"}
    write_once(out / TL.INDEX_RECORD, (json.dumps(rec, indent=1, sort_keys=True, default=str) + "\n").encode())
    files[TL.INDEX_RECORD] = _sha_file(out / TL.INDEX_RECORD)
    return files


def refuse_scratch(out: Path) -> Path:
    o = out.resolve()
    for bad in (Path(paths.RUNS_ROOT).resolve(), (REPO / "docs").resolve()):
        if o == bad or bad in o.parents:
            raise IndexError_(f"--out {out}: a dry run never writes under {bad}")
    return out


def pin(registry_path=None) -> dict:
    from sentinel.core.registry import log_result, read_registry

    d = TL.index_dir()
    names = (*TL.INDEX_FILES, TL.INDEX_RECORD)
    if not all((d / n).is_file() for n in names):
        raise IndexError_("--pin needs the written index files")
    prev = [r["id"] for r in read_registry(registry_path) if r.get("experiment") == TL.INDEX_PIN_EXPERIMENT]
    if prev:
        raise IndexError_(f"a history-index pin already exists: {prev}")
    files = {n: _sha_file(d / n) for n in names}
    rec = json.loads((d / TL.INDEX_RECORD).read_text())
    if rec.get("files_sha256") != {n: files[n] for n in TL.INDEX_FILES} or rec.get("label_values_read") is not False:
        raise IndexError_("the record does not name the files on disk, or claims a label read")
    extra = {"dir": str(d.relative_to(paths.RUNS_ROOT)), "files": files, "keys_only": True,
             "label_values_read": False, "script_sha256": _sha_file(Path(__file__).resolve()),
             "ruling": "O41 Q4: keys-only index reviewed and pinned before the freeze"}
    r = log_result(workstream="M2-orbit", experiment=TL.INDEX_PIN_EXPERIMENT, model="testL_history_index",
                   metric="index_pinned", value=1.0, split="Test-L history index (keys only)",
                   n=int(rec.get("n_targets", 0)), notes="O41 Q4: keys-only Test-L history index, pinned before the "
                   "M2L freeze; the look re-derives it", extra=extra)
    return {"pin_row": r["id"], **extra}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true")
    g.add_argument("--pin", action="store_true")
    g.add_argument("--out", default=None, help="dry run: write the index to this scratch folder")
    a = ap.parse_args(argv)
    if a.pin:
        print(json.dumps(pin(), indent=1))
        return 0
    if a.write and TL.index_dir().exists():
        raise IndexError_(f"{TL.index_dir()} exists: the index is written once")
    out = refuse_scratch(Path(a.out)) if a.out else (TL.index_dir() if a.write else None)
    idx = TL.build_index_from_disk(locked_ids())
    print(json.dumps(idx["record"], indent=1, default=str))
    if out is not None:
        files = write_index(idx, out, _sha_file(Path(__file__).resolve()))
        print(json.dumps({"dir": str(out), "files": files}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
