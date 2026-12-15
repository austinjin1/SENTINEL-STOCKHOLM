#!/usr/bin/env python
"""MMoE comparator re-run, fit v2 — the fix for the under-trained v1 arm (lead ruling 1).

New runner; the pinned ``arch_v3_mmoe.py`` and its v1 runner are untouched. Fixes both defects the
workstream and the reviewer found: a fair epoch budget with real early stopping, and a **grouped**
inner split (reviewer note 9). ``extra.stopped_early`` is registered so a budget-bound fit is
visible rather than inferred.

Rows land under ``chemtox_arch_v3_mmoe2``; the 21 superseded v1 rows stay where they are.
``--codepin-sha`` is **validated** against a registered code-pin row (review F8), not merely
accepted.

    python -B -m sentinel.core.gpu --name m4_mmoe2 --prefer 4 --min-free-mb 4000 -- \
        python -B scripts/train/chemtox_mmoe2.py --tracks T1 T6 --max-hours 1.9 \
               --codepin-sha <64 hex>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

from sentinel.core import paths, registry                             # noqa: E402
from sentinel.core.runlog import TrainingRun                          # noqa: E402
from sentinel.models.chemtox import arch_v2_driver as D               # noqa: E402
from sentinel.models.chemtox import arch_v2_folds as F                # noqa: E402
from sentinel.models.chemtox import arch_v2_harness as H             # noqa: E402
from sentinel.models.chemtox import arch_v2_scorer as S              # noqa: E402
from sentinel.models.chemtox import arch_v3 as V3                     # noqa: E402
from sentinel.models.chemtox import arch_v3_mmoe as M1                # noqa: E402
from sentinel.models.chemtox import mmoe_fit2 as M2                   # noqa: E402
from sentinel.models.chemtox import parity as PAR                     # noqa: E402

WORKSTREAM = "chemtox"
EXPERIMENT = "chemtox_arch_v3_mmoe2"
ARM = "mmoe"
RUN_ROOT = Path("/home/bcheng/STOCKHOLM/sentinel_runs/chemtox/round3/arch_v3_mmoe2")
FOLDS = {"T1": ("G0", "G1", "G2", "G3"), "T6": ("S1", "S2", "S3", "G2xTOP")}


def validate_codepin(sha: str) -> dict:
    """**F8**: the sha must match a registered code-pin row, and its files must still hash to it."""
    if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha.lower()):
        raise SystemExit("--codepin-sha must be 64 lowercase hex characters")
    import hashlib
    found = None
    for line in Path(paths.REGISTRY_PATH).read_text().splitlines():
        if not line.strip() or "codepin_entry" not in line:
            continue
        r = json.loads(line)
        if (r.get("extra") or {}).get("codepin_sha256") == sha:
            found = r
    if found is None:
        raise SystemExit(f"no registered code-pin row carries sha256 {sha[:16]}... (F8)")
    files = (found["extra"] or {}).get("files") or {}
    bad = []
    for rel, want in files.items():
        if rel.startswith("$DATA"):
            continue
        p = Path("/home/bcheng/STOCKHOLM/SENTINEL-STOCKHOLM") / rel
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != want:
            bad.append(rel)
    if bad:
        raise SystemExit(f"code-pin {sha[:16]} no longer matches these files, refusing: {bad}")
    return {"row_id": found["id"], "addendum": (found["extra"] or {}).get("addendum"),
            "n_files": len(files)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tracks", nargs="+", default=["T1", "T6"], choices=["T1", "T6"])
    ap.add_argument("--max-hours", type=float, default=1.9)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--codepin-sha", default="")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.max_hours > 2.0:
        raise SystemExit("A8: no job may exceed 2 h")
    pin = {"row_id": None} if args.smoke else validate_codepin(args.codepin_sha)

    base = D.load_context()
    ctx = V3.FoldCleanContext(base.pool, base.emb_rep, base.pinned, base.cfg)

    cells = [{"track": t, "ci": ci, "fold": f}
             for t in args.tracks for ci in range(len(M1.grid(t))) for f in FOLDS[t]]
    if args.smoke:
        cells = cells[:1]
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    status = RUN_ROOT / "status.json"
    t0 = time.time()
    done = skipped = failed = 0
    parity_done: set[str] = set()
    parity_report: dict = {}

    with TrainingRun(workstream=WORKSTREAM, experiment=EXPERIMENT,
                     config={"arm": ARM, "tracks": args.tracks, "n_cells": len(cells),
                             "codepin_sha256": args.codepin_sha, "pre_review": True,
                             "fit_version": 2, "deviations": list(M2.DEVIATIONS2)},
                     plan_ref="docs/preregistration/chemtox_round3_addendum_03.md",
                     artifacts_dir=str(RUN_ROOT)) as run:
        run.note(f"fit v2: fair epoch budget + grouped inner split; code-pin {args.codepin_sha[:16]}")
        for cell in cells:
            if (time.time() - t0) / 3600.0 >= args.max_hours:
                print(f"BOUND after {done + skipped + failed} of {len(cells)}")
                break
            track, ci, fname = cell["track"], cell["ci"], cell["fold"]
            d = RUN_ROOT / track / f"c{ci:02d}" / fname
            d.mkdir(parents=True, exist_ok=True)
            if (d / "DONE.json").exists():
                skipped += 1
                continue
            fold = {f.name: f for f in F.folds_for(track, ctx.pool)}[fname]
            ctx.set_fold(track, fname)
            train, val = ctx.pool[fold.train], ctx.pool[fold.val]
            block = ctx.block(track, fname)
            aux, aux_rep = ctx.aux("H3", track)
            split_name = f"{track}/pool_val/{fname}"
            params = M1.grid(track)[ci]

            # ---- F4: the parity gate, before this fold's arm is fitted. This runner has one arm,
            # so the gate records its inputs and checks it against itself; the value here is that
            # the row ids, column fingerprint and row cap are captured on every row, so a drift
            # between this comparator and the candidate's fold is detectable after the fact and
            # the same code path runs in every runner rather than only in p1x.
            if fname not in parity_done:
                plan = PAR.plan_arm(ARM, train, block, emb_columns=ctx.emb_cols, row_cap=None,
                                    published_form=True)
                try:
                    parity_report[fname] = PAR.parity_gate(fname, [plan], candidate=ARM,
                                                           say=run.note)
                except PAR.ParityError as pexc:
                    msg = str(pexc)[:900]
                    registry.log_result(
                        workstream=WORKSTREAM, experiment=EXPERIMENT, model="parity_gate",
                        metric="parity_failed", value=1.0, split=split_name, n=int(len(val)),
                        target=H.TARGET, config={"fold": fname},
                        notes="A4 / amendment §3: fold refused before any fit. " + msg,
                        extra={"pre_review": True, "codepin_sha256": args.codepin_sha,
                               "error": msg})
                    failed += 1
                    continue
                parity_done.add(fname)
            try:
                fitted = M2.fit_mmoe2(track, train, block, emb_columns=ctx.emb_cols, aux=aux,
                                      params=params, seed=0, threads=args.threads)
                pred = M2.predict_mmoe2(fitted, val, block)
            except Exception as exc:                                 # noqa: BLE001
                msg = f"{type(exc).__name__}: {exc}"[:500]
                registry.log_result(
                    workstream=WORKSTREAM, experiment=EXPERIMENT, model=ARM, metric="fit_failed",
                    value=1.0, split=split_name, n=int(len(val)), target=H.TARGET,
                    is_baseline=True,
                    config={"config_index": ci, "fold": fname, "seed": 0, **params},
                    notes=f"kill rule 5; {msg}",
                    extra={"pre_review": True, "codepin_sha256": args.codepin_sha,
                           "error": msg, "fit_version": 2})
                failed += 1
                continue
            y = pd.to_numeric(val[H.TARGET], errors="coerce").to_numpy(dtype=float)
            if not np.isfinite(pred).all():
                failed += 1
                continue
            rmse = S.micro_rmse(pred - y)
            if args.smoke:
                print(json.dumps({"track": track, "fold": fname, "micro_rmse": round(rmse, 4),
                                  "epochs_run": fitted.epochs_run,
                                  "max_epochs": fitted.max_epochs,
                                  "stopped_early": fitted.stopped_early,
                                  "inner_split": fitted.inner_split,
                                  "seconds": round(fitted.fit_seconds, 1),
                                  "device": fitted.device}, indent=1))
                return 0
            pd.DataFrame({"result_id": val["result_id"].astype(str).to_numpy(),
                          "prediction": pred}).to_parquet(d / "predictions.parquet", index=False)
            row = registry.log_result(
                workstream=WORKSTREAM, experiment=EXPERIMENT, model=ARM, metric="micro_rmse",
                value=rmse, split=split_name, n=int(len(val)), target=H.TARGET, is_baseline=True,
                config={"config_index": ci, "fold": fname, "seed": 0, **params},
                artifacts=[str(d / "predictions.parquet")],
                notes=("MMoE comparator, fit v2: fair epoch budget with real early stopping and a "
                       "GROUPED inner split. Supersedes the under-trained v1 rows. Re-implemented "
                       "after Wu et al. 2026 (D3). Chronic rows fold-clean (C2). Pool-validation "
                       "only; F1 keeps T1/T6a/T6b descriptive."),
                extra={"pre_review": True, "codepin_sha256": args.codepin_sha,
                       "codepin_row": pin["row_id"], "fit_version": 2,
                       "track": track, "fold": fname, "fold_definition": fold.definition,
                       "epochs_run": fitted.epochs_run, "max_epochs": fitted.max_epochs,
                       "stopped_early": fitted.stopped_early,
                       "best_inner_val": fitted.best_val, "inner_split": fitted.inner_split,
                       "n_train_rows": fitted.n_train_rows, "n_aux": fitted.n_aux,
                       "reimplementation_after": "Wu et al. 2026, DOI 10.1021/acs.jcim.6c02487",
                       "d3_deviations": list(M2.DEVIATIONS2),
                       "aux_leak_counters": aux_rep,
                       "parity_gate": parity_report.get(fname),
                       "pins_sha256": ctx.pinned["pins_sha256"],
                       "fit_seconds": round(fitted.fit_seconds, 2),
                       "not_final_until": "review passes and the lead stamps the code-pin entry"})
            (d / "DONE.json").write_text(json.dumps({"row_id": row["id"], "rmse": rmse}) + "\n")
            done += 1
            print(f"{track} c{ci:02d} {fname}: {rmse:.4f} ({fitted.epochs_run} ep, "
                  f"early={fitted.stopped_early}, {fitted.fit_seconds:.0f}s) -> {row['id'][:12]}")
            status.write_text(json.dumps(
                {"done": done, "skipped": skipped, "failed": failed, "total": len(cells),
                 "elapsed_h": round((time.time() - t0) / 3600.0, 3)}, indent=1) + "\n")
        run.metric("cells_done", done)
        run.metric("cells_failed", failed)
    print(json.dumps({"done": done, "skipped": skipped, "failed": failed, "total": len(cells)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
