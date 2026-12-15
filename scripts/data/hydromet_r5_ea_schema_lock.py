#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round 5: lock the England RiverATLAS extract's SCHEMA, keys-and-nulls only (lead ruling 01, 2026-12-15,
row ``3c3be2d39ad5``).

    python -B scripts/data/hydromet_r5_ea_schema_lock.py             # dry run: prints, writes nothing
    python -B scripts/data/hydromet_r5_ea_schema_lock.py --register  # writes the lock (0444) and one registry row

**What this answers.** R5-S proposes widening the static attribute set from the stamped 40 to a larger subset of the
same global RiverATLAS product. The 40 exist because they are the set verified present in BOTH domains
(``configs/hydromet_sota/r3/round3_config.json``: ``static_source`` is ``ea_data.COMMON_STATIC`` minus lat/lon). So
R5-S is viable only if the extra columns are also present on the England side. **If they are absent, R5-S is
withdrawn before any fit and the withdrawal is registered: this read can kill the arm, which is why it runs first.**

**What is read, and the mechanism that bounds it.** Only the parquet FOOTER. The reader opens
``processed/ea_wq_sonde/riveratlas_gb.parquet`` through :mod:`pyarrow.parquet` and touches:

* ``schema_arrow`` — column names and Arrow types;
* ``metadata.num_rows`` — the whole-file row count;
* ``metadata.row_group(i).column(j).statistics.null_count`` — summed over row groups to a whole-file per-column
  non-null count.

**It never calls** ``read()``, ``read_row_group()``, ``to_pandas()``, ``iter_batches()`` **or any other method that
decodes a value**, so no value column is ever materialised: the reader refuses rather than selects. That is a
property of which pyarrow calls exist in this file, not a promise — :func:`_assert_metadata_only` re-parses this
script's own source with ``ast`` and refuses to run if a value-reading call appears anywhere in it, and
``tests/test_hydromet_r5_ea_schema_lock.py`` asserts the same property against a planted violation.

**Forbidden by the ruling, recorded verbatim in the lock so a later reader can check the scope rather than trust
it:** any value of any column; any per-site or per-group breakdown of the null counts; any join to site identifiers;
any region row count; any materialisation of a value column.

Why the lead could authorise it: a column's existence is a property of the global RiverATLAS product, not of
England's water quality, and a whole-file non-null count carries no per-site information.

The lock records ``label_values_read: false`` and refuses to overwrite an existing lock.
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import json
import os
from pathlib import Path

RULING_ROW = "3c3be2d39ad5"
FORBIDDEN = [
    "any value of any column",
    "any per-site or per-group breakdown of the null counts",
    "any join to site identifiers",
    "any region row count",
    "any materialisation of a value column",
]
# pyarrow entry points that decode data. None of these may appear anywhere in this file.
#
# `.column(j)` is deliberately NOT on this list. On a RowGroupMetaData it returns ColumnChunkMetaData, which is
# footer metadata; on a Table it would return data. It is safe here because a Table can only come from one of the
# calls below, and every one of those is forbidden, so no Table can exist in this process. Listing `.column` and
# then evading the check with getattr would defeat the point of having the check at all.
VALUE_READING_CALLS = {"read", "read_row_group", "read_row_groups", "to_pandas", "to_pydict", "to_table",
                       "iter_batches", "read_table", "read_pandas", "to_batches", "scanner", "to_arrow"}


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _assert_metadata_only(path=None) -> list[str]:
    """Re-parse this script and refuse to run if it contains any value-decoding pyarrow call.

    The guarantee in the docstring is only worth something if it is checked, so it is checked here, against this
    file's own bytes, every single run — before the England file is opened."""
    src_path = Path(path or __file__)
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    # `_sha` hashes the file's raw bytes with `fh.read(1 << 20)`. That is a byte-level fingerprint for provenance,
    # in the same category as the whole-file row count, and it decodes no column: the U-1 keys-only lock recorded
    # the sha256 of every file it read for exactly this reason. Its body is therefore excluded from the walk, by
    # name, and the exclusion is asserted below to be no wider than that one helper.
    skip = {n for fn in tree.body if isinstance(fn, ast.FunctionDef) and fn.name == "_sha"
            for n in ast.walk(fn)}
    bad = []
    for node in ast.walk(tree):
        if node in skip:
            continue
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            name = node.func.attr
            if name in VALUE_READING_CALLS:
                bad.append(f"line {node.lineno}: .{name}(...)")
    # the exclusion must cover nothing but the hashing read, or it could hide a real decode
    sha_reads = [n for n in skip if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and n.func.attr in VALUE_READING_CALLS]
    if len(sha_reads) != 1 or sha_reads[0].func.attr != "read":
        bad.append(f"the _sha exclusion covers {len(sha_reads)} value-reading call(s), not the single byte hash: "
                   "refusing, because a wider exclusion could hide a real decode")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--self-check-only", action="store_true", help="run the ast self-check and exit")
    a = ap.parse_args()

    violations = _assert_metadata_only()
    if violations:
        raise SystemExit("this script contains value-decoding call(s), which the ruling forbids; refusing to run:\n"
                         + "\n".join("  " + v for v in violations))
    print("[ea-schema] ast self-check: no value-decoding pyarrow call in this script")
    if a.self_check_only:
        return 0

    import pyarrow.parquet as pq

    from sentinel.core import paths
    from sentinel.hydromet_sota.r5 import pins as P5

    target = paths.PROCESSED / "ea_wq_sonde" / "riveratlas_gb.parquet"
    if not target.exists():
        raise SystemExit(f"the England RiverATLAS extract is not at {target}: refusing to guess another path")
    out = paths.REPO_ROOT / "docs" / "preregistration" / "hydromet_round5_ea_schema_lock.json"
    if out.exists():
        raise SystemExit(f"{out} already exists: a lock is never overwritten")

    # ---- FOOTER ONLY ------------------------------------------------------------------------------------------
    pf = pq.ParquetFile(target)
    schema = pf.schema_arrow
    md = pf.metadata
    n_rows = int(md.num_rows)
    names = list(schema.names)
    types = {n: str(schema.field(n).type) for n in names}
    nulls = dict.fromkeys(names, 0)
    stats_missing = []
    for i in range(md.num_row_groups):
        rg = md.row_group(i)
        for j in range(rg.num_columns):
            cm = rg.column(j)          # ColumnChunkMetaData: footer metadata, never data
            nm = cm.path_in_schema
            st = cm.statistics
            if st is None or st.null_count is None:
                if nm not in stats_missing:
                    stats_missing.append(nm)
                continue
            if nm in nulls:
                nulls[nm] += int(st.null_count)
    non_null = {n: (n_rows - nulls[n]) if n not in stats_missing else None for n in names}

    # ---- the question R5-S asks -------------------------------------------------------------------------------
    cfg = json.loads((paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json").read_text())
    base40 = list(cfg["schema"]["static"])
    import importlib.util as _u
    spec = _u.spec_from_file_location("_scr", paths.REPO_ROOT / "scripts/eval/hydromet_r5_attr_screen.py")
    scr = _u.module_from_spec(spec)
    spec.loader.exec_module(scr)
    extra44 = list(scr.EXTRA)

    present = {c: (c in names) for c in extra44}
    absent = sorted(c for c, ok in present.items() if not ok)
    fully_null = sorted(c for c in extra44 if c in names and non_null.get(c) == 0)
    usable = sorted(c for c in extra44 if c in names and (non_null.get(c) is None or non_null.get(c) > 0))

    body = {
        "cell": "England RiverATLAS extract SCHEMA (M6 round 5, R5-S precondition): keys and whole-file null counts",
        "written": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "authority": f"lead ruling 01 of 2026-12-15, row {RULING_ROW}: column names, types and whole-file "
                     "per-column non-null counts only, registered as the U-1 keys-only lock was",
        "label_values_read": False,
        "read_mechanism": "parquet footer only: schema_arrow, metadata.num_rows, and row-group column statistics "
                          "null_count. No read()/read_row_group()/to_pandas()/iter_batches() call exists in the "
                          "reader; an ast self-check over the reader's own source refuses to run if one appears.",
        "forbidden_and_not_done": FORBIDDEN,
        "file_read": {"path": str(target.relative_to(paths.REPO_ROOT.parent)) if paths.REPO_ROOT.parent in
                      target.parents else str(target), "sha256": _sha(target)},
        "n_rows_whole_file": n_rows,
        "n_columns": len(names),
        "column_types": types,
        "non_null_counts_whole_file": non_null,
        "columns_without_null_statistics": stats_missing,
        "base40_present": sorted(c for c in base40 if c in names),
        "base40_absent": sorted(c for c in base40 if c not in names),
        "r5s_extra_requested": extra44,
        "r5s_extra_absent": absent,
        "r5s_extra_present_but_all_null": fully_null,
        "r5s_extra_usable": usable,
        "r5s_precondition_met": bool(not absent and not fully_null),
    }
    summary = {k: v for k, v in body.items()
               if k not in ("column_types", "non_null_counts_whole_file", "r5s_extra_requested", "r5s_extra_usable")}
    summary["n_r5s_extra_usable"] = len(usable)
    summary["n_r5s_extra_requested"] = len(extra44)
    print(json.dumps(summary, indent=1))
    print(f"\n[ea-schema] R5-S precondition: {len(usable)} of {len(extra44)} requested columns usable; "
          f"{len(absent)} absent, {len(fully_null)} present but all-null")
    print(f"[ea-schema] base-40 schema: {len(body['base40_present'])} of 40 present "
          f"(a sanity check on the file's identity, not a new fact)")

    if not a.register:
        print("\n[ea-schema] dry run: nothing written, nothing registered")
        return 0

    entry_sha, _, entry_row = P5.verify_entry(must_pin=[P5.rel_of(__file__)])
    body.update({"code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row})
    out.write_text(json.dumps(body, indent=1, sort_keys=True))
    os.chmod(out, 0o444)
    sha = _sha(out)
    from sentinel.core.registry import log_result

    row = log_result(
        workstream="M6-hydromet", experiment="M6R5/ea_schema_lock", model="ea_schema_lock",
        metric="n_r5s_extra_usable", value=float(len(usable)),
        split="England RiverATLAS extract, schema and whole-file null counts only; no value of any column read",
        artifacts=[str(out)],
        notes="keys-and-nulls schema lock of the England RiverATLAS extract, before any round-5 fit; "
              "R5-S precondition under lead ruling 01",
        extra={"pre_review": True, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
               "record_sha256": sha, "label_values_read": False, "lead_ruling_row": RULING_ROW,
               "forbidden_and_not_done": FORBIDDEN,
               "n_r5s_extra_requested": len(extra44), "n_r5s_extra_absent": len(absent),
               "n_r5s_extra_all_null": len(fully_null),
               "r5s_precondition_met": body["r5s_precondition_met"]})
    print(json.dumps({"lock": str(out), "sha256": sha, "row": row["id"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
