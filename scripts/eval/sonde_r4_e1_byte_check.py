#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""E1's production-scale byte-identity check (entry-24 review note 3; round-4 amendment §10 step 1).

STAGED FOR INDEPENDENT REVIEW (2026-12-15): pinned, NOT reviewed, NOT stamped, and **NOT YET RUN**.

Entry 24's byte-identity evidence was a 1,003-row fake and one small real unit, neither of which crosses the
200,000-row internal blocks that ``HourlyFeatures.table`` builds. Production chunks are 100,000 rows and a single pass
blocks 1,216,603 rows as 7 blocks of 200,000, so the two block the rows differently. Fold 1 already holds the
single-pass out-of-fold file, so a handful of E1 chunks on fold 1's own boosters settles it at scale.

What it does:
- loads fold 1's Q19 boosters through E1's forecast-only path (no fit or ES matrix, no booster key);
- re-forecasts ``--chunks`` production-size chunks of the SAME rows, in order, from the stored out-of-fold file;
- compares ``tobytes()`` of the result against the matching slice of the stored ``qm``.

It holds no GPU lock. It writes no registry row: it is a check, and its result is reported to the lead.

Fold 1 is development design data (§3), so this reads nothing confirmatory. It does NOT score anything: it compares
forecasts to forecasts, never to a label.

Usage: python -B scripts/eval/sonde_r4_e1_byte_check.py --chunks 2 [--start-chunk 0]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sentinel.core import paths  # noqa: E402
from sentinel.models.sonde_r4 import gbm_forecast as E1  # noqa: E402

FOLD1 = paths.RUNS_ROOT / "sonde" / "round3" / "fold1"
OOF = FOLD1 / "gbm_hourly_Q19" / "oof_gbm_hourly_Q19.npz"
STORE = FOLD1 / "gbm_boosters"
CONFIG = "Q19"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=2, help="how many production-size chunks to re-forecast")
    ap.add_argument("--start-chunk", type=int, default=0)
    ap.add_argument("--chunk-rows", type=int, default=E1.CHUNK_ROWS)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    if not OOF.is_file():
        raise SystemExit(f"{OOF}: the fold-1 single-pass out-of-fold file is missing; nothing to compare against")
    z = np.load(OOF, allow_pickle=False)
    si, ti, qm = z["si"], z["ti"], z["qm"]
    n = int(si.size)
    size = int(a.chunk_rows)
    lo = a.start_chunk * size
    hi = min(lo + a.chunks * size, n)
    if lo >= n:
        raise SystemExit(f"--start-chunk {a.start_chunk} is past the {n} rows of the file")
    print(f"[e1-bytecheck] fold-1 OOF {n} rows; re-forecasting rows {lo}-{hi} "
          f"({(hi - lo + size - 1) // size} chunks of {size}); stored qm {qm.shape} {qm.dtype}")

    # The CPU build and the features object come from the round-3 driver, loaded and used unchanged (the same
    # importlib pattern scripts/eval/sonde_r4_gbm_es_forecast.py uses; sonde_r3_cv.py is pinned and is not edited).
    import importlib.util

    from sentinel.models.sonde_r3 import gbm_hourly as GH, guard, hx_data as HD
    from sentinel.models.sonde_r4 import pins

    pins.require(__file__)
    spec = importlib.util.spec_from_file_location("sonde_r3_cv", REPO / "scripts" / "train" / "sonde_r3_cv.py")
    cv = importlib.util.module_from_spec(spec)
    sys.modules["sonde_r3_cv"] = cv
    spec.loader.exec_module(cv)

    g = guard.require_development("round-4 E1: production-scale byte-identity check, fold 1")
    snap = cv.snapshot_gate(g)
    fr = json.loads((cv.RUN / "folds.json").read_text())
    cv.check_folds_row(fr)
    hdir, hrec = HD.merged_hourly_dir()
    key, parts = cv.gbm_cache_key(1, g, fr["sha256"], snap, hrec["listing_sha256"])
    cached = cv.gbm_cache_load(key, parts)
    if cached is None:
        b = cv.build(1, g=g)
        extra = GH.load_hourly_extra(b["data"], b["utc"], hdir)
        cv.gbm_cache_save(key, parts, {"b": b, "extra": extra}, log=cv.log)
    else:
        b, extra = cached["b"], cached["extra"]
        print(f"[e1-bytecheck] CPU build of fold 1 from the cache (key {key[:12]})")

    from sentinel.data import reserved
    reserved.assert_no_reserved(np.unique(np.asarray(b["data"].sites)[b["rows"]["oof"][0]]),
                                "round-4 E1 byte-check loader")                              # ruling 01
    cfg = GH.hourly_config(CONFIG)
    gbm = GH.GBMHourly(GH.HourlyFeatures(b["hxt"], extra, cfg=cfg), cfg)
    use = "real"

    # A fit must be impossible here: this check only loads.
    def no_fit(*_a, **_k):
        raise SystemExit("[e1-bytecheck] a booster fit was about to start; this check only loads: refused")

    GH.GBMHourly.fit_var_lead = no_fit                       # on the instance's class, for this process only

    brief = E1.load_forecast_only(gbm, STORE, CONFIG)
    print(f"[e1-bytecheck] {json.dumps(brief)}")

    # The rows must be the stored file's own rows, or the comparison is meaningless.
    oof_si, oof_ti = b["rows"]["oof"]
    if not (np.array_equal(np.asarray(oof_si), si) and np.array_equal(np.asarray(oof_ti), ti)):
        raise SystemExit("[e1-bytecheck] the fold-1 build's out-of-fold rows differ from the stored file's rows; "
                         "the comparison would not be like for like: refused")

    def predict(s, t):
        return gbm.predict_all(s, t, use=use)

    class NoBudget:
        """No GPU, no lock, no budget: this check is a one-shot comparison, not a segmented production run."""

        class clock:
            @staticmethod
            def elapsed():
                return 0.0

        @staticmethod
        def require_room(what):
            return None

    got = E1.forecast_chunked(predict, si[lo:hi], ti[lo:hi], FOLD1 / "e1_bytecheck_chunks", NoBudget(),
                              brief["store_sha256"], chunk_rows=size)
    want = qm[lo:hi]
    same = got.tobytes() == want.tobytes()
    diff = int(np.sum(got != want)) if not same else 0
    nan_both = int(np.sum(np.isnan(got) & np.isnan(want)))
    res = {"rows": [lo, hi], "n_rows": hi - lo, "chunk_rows": size, "shape": list(got.shape),
           "byte_identical": bool(same), "differing_cells": diff, "cells": int(got.size),
           "nan_in_both": nan_both, "store_sha256": brief["store_sha256"],
           "crosses_200k_block": bool(hi > 200_000 or lo % 200_000 != 0)}
    print(f"[e1-bytecheck] {json.dumps(res, indent=1)}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    if not same:
        raise SystemExit(f"NOT byte-identical: {diff} of {got.size} cells differ")
    print("[e1-bytecheck] byte-identical to the stored single pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
