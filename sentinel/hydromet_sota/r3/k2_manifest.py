# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""K2's input manifest (lead ruling M3, row ``4e18950ca118``, 2026-12-08; finding M3 of the second v8 post-run + v9
review): K2 reads only files whose identity and provenance are recorded, and checked again before it runs.

**The inputs** are the 54 files ``loro/<model>/<fold>/s0/pred_scored.npz``: 9 models x 6 folds, the K2 scorer's
``MODELS`` and folds.

**Per file, :func:`build` records:**
- its sha256, size and mtime;
- the registry rows it traces to, and their code-pin entries. For C1-B, free head B, Pc, Pc-Q and the two R-TDc forms
  that is the current result row ``<model>.<fold>_s0`` (metric ``es_J_T``). For G1c, G2c and G1c-Ta it is the
  variant's current selection rows ``<variant>.select.<target>``, written right after the selection writes the file.

**:func:`build` flags:**
- **late:** the mtime is later than the earliest trace row's time plus ``WRITE_WINDOW_S``. Every runner writes its
  predictions before it logs the row (``scripts/train/hydromet_r3_loro_*.py``, ``scripts/eval/hydromet_r3_gbm_select.py``),
  so a later mtime means the file changed after its row;
- **recorded_mismatch:** where a counted-rows record holds the file's sha256 (C1-B and free head B: status row
  ``b6b9332f5209``; Pc-Q: status row ``7f93856f7d8e``), the two differ;
- **recorded_absent:** the file belongs to an arm whose counted-rows record must hold its sha256 (C1-B, free head B,
  Pc-Q), and that record does not. This fails closed (reviewer's note, 2026-12-08); it does not pass silently;
- **untraced:** no current trace row, or a trace row without a code-pin entry;
- **missing:** the file does not exist.

``all_ok`` requires all five lists to be empty. Flagged files go to the lead before K2 (ruling M3). :func:`verify`
compares the files as they are now with a manifest: one differing byte refuses.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path

FOLDS = ["R1_northeast", "R2_southeast", "R3_midwest_greatlakes", "R4_plains_texas", "R5_southwest_basin", "R6_pacific"]
MODELS = ["c1_B", "free_head_B", "g1c", "g2c", "g1c_ta", "pc", "pcq", "rtd_fixed", "rtd_published"]
GBMS = ("g1c", "g2c", "g1c_ta")
WRITE_WINDOW_S = 60.0
RECORDED_ROWS = {"b6b9332f5209": ("c1_B", "free_head_B"), "7f93856f7d8e": ("pcq",)}
RECORDED_MODELS = tuple(m for ms in RECORDED_ROWS.values() for m in ms)
EXPERIMENT = "M6R3/loro_dev_v1"


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _ts(r: dict) -> float:
    return dt.datetime.fromisoformat(r["timestamp"]).timestamp()


def trace_rows(current: list, model: str, fold: str) -> list:
    """The current registry rows a K2 input traces to (see the module docstring)."""
    if model in GBMS:
        return [r for r in current if r.get("experiment") == EXPERIMENT
                and str(r.get("model", "")).startswith(f"{model}.select.")]
    return [r for r in current if r.get("experiment") == EXPERIMENT and r.get("model") == f"{model}.{fold}_s0"
            and r.get("metric") == "es_J_T"]


def recorded_hashes(rows: list, superseded: set) -> tuple[dict, list]:
    """(model, fold) -> the pred_scored.npz sha256 a counted-rows record holds, and the problems found reading them."""
    by_id = {r["id"]: r for r in rows}
    out, problems = {}, []
    for rid, models in RECORDED_ROWS.items():
        r = by_id.get(rid)
        if r is None or rid in superseded:
            problems.append(f"counted-rows status row {rid} missing or superseded")
            continue
        rec = Path(r["artifacts"][0])
        if not rec.exists() or sha256(rec) != (r.get("extra") or {}).get("record_sha256"):
            problems.append(f"record of status row {rid} missing or differs from its recorded sha256")
            continue
        body = json.loads(rec.read_text())
        c = body.get("counted", {})
        for m in models:
            counted = c[m] if m in c else c          # rows_counted v1 nests by arm; v2/v3 (one arm) by fold
            for f in FOLDS:
                if f in counted and "pred_scored_sha256" in counted[f]:
                    out[(m, f)] = counted[f]["pred_scored_sha256"]
    return out, problems


def build(loro: Path, rows: list, models=MODELS, folds=FOLDS, recorded: dict | None = None,
          window_s: float = WRITE_WINDOW_S, recorded_models=RECORDED_MODELS) -> dict:
    """The manifest of ``models`` x ``folds`` under ``loro`` against the registry ``rows`` (see the module docstring)."""
    superseded = {r.get("supersedes") for r in rows if r.get("supersedes")}
    current = [r for r in rows if r["id"] not in superseded]
    rec_problems = []
    if recorded is None:
        recorded, rec_problems = recorded_hashes(rows, superseded)
    files, missing, late, mismatch, untraced, absent = [], [], [], [], [], []
    for m in models:
        for f in folds:
            p = Path(loro) / m / f / "s0" / "pred_scored.npz"
            key = f"{m}/{f}"
            if not p.exists():
                missing.append(key)
                continue
            st = p.stat()
            sha = sha256(p)
            tr = trace_rows(current, m, f)
            entries = sorted({(r.get("extra") or {}).get("code_pin_entry_row") or "" for r in tr})
            rec = {"model": m, "fold": f, "path": str(p), "sha256": sha, "size": int(st.st_size),
                   "mtime": dt.datetime.fromtimestamp(st.st_mtime, dt.timezone.utc).isoformat(),
                   "trace_rows": [r["id"] for r in tr], "trace_code_pin_entry_rows": entries}
            if not tr or "" in entries or (m not in GBMS and len(tr) != 1):
                untraced.append(key)
            else:
                t_row = min(_ts(r) for r in tr)
                rec["row_time"] = dt.datetime.fromtimestamp(t_row, dt.timezone.utc).isoformat()
                rec["mtime_minus_row_s"] = round(st.st_mtime - t_row, 3)
                if st.st_mtime > t_row + window_s:
                    late.append(key)
            want = recorded.get((m, f))
            if want is None and m in recorded_models:
                absent.append(key)                     # fail closed: the record must hold this file's hash
            if want is not None:
                rec["recorded_sha256"] = want
                rec["recorded_match"] = want == sha
                if want != sha:
                    mismatch.append(key)
            files.append(rec)
    return {"n_expected": len(models) * len(folds), "n_files": len(files), "files": files, "missing": missing,
            "late": late, "recorded_mismatch": mismatch, "recorded_absent": absent, "untraced": untraced,
            "recorded_problems": rec_problems, "write_window_s": window_s,
            "all_ok": not (missing or late or mismatch or absent or untraced or rec_problems)
            and len(files) == len(models) * len(folds)}


def verify(manifest: dict, loro: Path, models=MODELS, folds=FOLDS) -> list:
    """Problems between the files as they are now and ``manifest``: a missing or differing file, or a K2 input the
    manifest does not list. An empty list is a pass."""
    listed = {(r["model"], r["fold"]): r for r in manifest.get("files", [])}
    out = []
    for m in models:
        for f in folds:
            p = Path(loro) / m / f / "s0" / "pred_scored.npz"
            r = listed.get((m, f))
            if r is None:
                out.append(f"{m}/{f}: not in the manifest")
            elif not p.exists():
                out.append(f"{m}/{f}: missing")
            elif os.path.realpath(p) != os.path.realpath(r["path"]) or sha256(p) != r["sha256"]:
                out.append(f"{m}/{f}: differs from the manifest")
    return out


def gate_problems(rows: list, loro: Path, k2_entry_sha: str, models=MODELS, folds=FOLDS) -> list:
    """K2's manifest gate (ruling M3). The problems are:
    - not exactly one current ``hydromet_round3/k2_input_manifest`` row;
    - its value is not 0, or ``all_ok`` is not true;
    - it was verified under another entry than ``k2_entry_sha``, the one K2 verifies;
    - its record is missing or differs from its recorded sha256;
    - any K2 input differs from the manifest (:func:`verify`).
    An empty list is a pass."""
    superseded = {r.get("supersedes") for r in rows if r.get("supersedes")}
    cur = [r for r in rows if r.get("experiment") == "hydromet_round3/k2_input_manifest" and r["id"] not in superseded]
    if len(cur) != 1:
        return [f"{len(cur)} current manifest rows (exactly 1 required)"]
    r, ex = cur[0], cur[0].get("extra") or {}
    out = []
    if float(r["value"]) != 0.0 or ex.get("all_ok") is not True:
        out.append(f"manifest row {r['id']}: value {r['value']}, all_ok {ex.get('all_ok')}")
    if ex.get("code_pin_entry_sha256") != k2_entry_sha:
        out.append(f"manifest row {r['id']} was verified under another entry than the one K2 verifies")
    rec = Path(r["artifacts"][0])
    if not rec.exists() or sha256(rec) != ex.get("record_sha256"):
        return out + [f"manifest record {rec} missing or differs from its recorded sha256"]
    return out + verify(json.loads(rec.read_text()), loro, models, folds)
