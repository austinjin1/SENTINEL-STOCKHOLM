# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Write and register a SENTINEL-Lite project-Round-3 code-pin entry (rulings part 3, P3-1 step 1).

    python -B scripts/train/lite_r3dec_codepin.py --purpose "<what the entry covers>"

The entry ``docs/preregistration/lite_r3dec_codepin_NN.json`` (next free NN; never overwritten) lists the sha256
of the following:
- every ``sentinel/`` module in the import closure of the round-3 code, measured by importing it and reading
  ``sys.modules``;
- the round-3 scripts;
- every data file a development fit or score reads: labels, split, locks, caches and warm-start checkpoints.

It is registered from this script with ``extra.pre_review = true``. Every round-3 development row names the
entry's sha256. A change to any listed file needs a new entry; old entries are never edited.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")                 # lead CPU rule of 2026-12-07

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sentinel.core import paths  # noqa: E402

MODULES = ["sentinel.models.litev2.r3dec", "sentinel.models.litev2.tf25", "sentinel.models.litev2.fit",
           "sentinel.models.litev2.harness", "sentinel.models.litev2.nets", "sentinel.models.litev2.rows",
           "sentinel.models.litev2.tabular", "sentinel.models.litev2.launch", "sentinel.models.litev2.labels2b",
           "sentinel.models.litev2.stamp", "sentinel.models.litev2.anchor_store", "sentinel.models.litev2.p2",
           "sentinel.models.litev2.p2_index", "sentinel.models.litev2.wqp_rule", "sentinel.models.litev2.tests_mask",
           "sentinel.models.litev2.checks", "sentinel.models.lite.runner", "sentinel.models.lite.distill",
           "sentinel.models.lite.evaluate", "sentinel.models.lite.data", "sentinel.models.lite.features",
           "sentinel.models.orbit.split", "sentinel.data.naip", "sentinel.data.chips", "sentinel.data.reserved",
           "sentinel.core.registry", "sentinel.core.runlog", "sentinel.core.gpu",
           # the TF25 look's run-time modules (re-review R4): the pin lists every file a look run uses
           "sentinel.data.sonde_splits", "sentinel.models.lite.export", "sentinel.models.lite.guard",
           "sentinel.models.lite.splits", "sentinel.models.sonde", "sentinel.models.sonde.guard",
           "sentinel.models.litev2.tf25_look", "sentinel.models.litev2.tf25_stats",
           "sentinel.models.litev2.tf25_labels", "sentinel.models.litev2.tf25_precheck", "sentinel.data.wqp_v2"]
EXTRA_MODULE_FILES = ["sentinel/models/litev2/wmae.py",            # added when present (WaterMAE, pin 02+)
                      "sentinel/models/litev2/tf25_look.py", "sentinel/models/litev2/tf25_stats.py",
                      "sentinel/models/litev2/tf25_labels.py", "sentinel/data/wqp_v2.py",
                      "sentinel/models/litev2/export.py", "sentinel/models/litev2/anchor_export.py",  # look pin 13
                      "sentinel/models/litev2/tf25_precheck.py"]                         # review fixes (pin 15+)
SCRIPTS = ["scripts/train/lite_r3dec_train.py", "scripts/train/lite_r3dec_codepin.py",
           "scripts/data/build_lite_tf25.py", "scripts/train/lite_r3dec_wmae.py", "scripts/data/build_lite_wmae.py",
           "scripts/train/lite_r3dec_refit_check.py", "scripts/train/litev2_comparators.py",   # pin 05
           "scripts/train/lite_r3dec_s10_check.py",                                            # pin 06
           "scripts/train/lite_r3dec_wmae_gate2.py",                                           # pin 09
           "scripts/train/lite_r3dec_wmae_pc16.py", "scripts/train/lite_r3dec_tf25_pool_projection.py",  # pin 10
           "scripts/train/lite_r3dec_determinism.py",                                          # pin 11
           "scripts/train/lite_r3dec_carrier.py",                                              # pin 12
           "scripts/eval/lite_tf25_look.py", "scripts/train/litev2_train.py",                  # look pin 13
           "tests/test_lite_tf25_look.py", "tests/test_lite_tf25_labels.py",
           "scripts/data/lite_tf25_reserved_exclusion.py",                                     # pin 14 (F5)
           "tests/test_lite_tf25_look_flow.py"]                                                # review fixes


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def code_files() -> dict:
    for m in MODULES:
        importlib.import_module(m)
    root = paths.REPO_ROOT.resolve()
    out = {}
    for name, mod in sorted(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if not name.startswith("sentinel") or not f:
            continue
        p = Path(f).resolve()
        if root in p.parents and p.suffix == ".py":
            out[str(p.relative_to(root))] = sha(p)
    for rel in [*EXTRA_MODULE_FILES, *SCRIPTS]:
        if (root / rel).is_file():
            out[rel] = sha(root / rel)
    return out


def data_files() -> dict:
    from sentinel.models.litev2 import harness as H
    from sentinel.models.litev2 import launch as LA
    from sentinel.models.litev2 import rows as RW

    tr = RW.train_rows()
    ev = {b: RW.eval_rows(b) for b in RW.EVAL_BLOCKS}
    feat = paths.run_dir("lite", "litev2_features")
    cache = paths.run_dir("lite", "cache")

    def chip_key(rows):
        sub = rows.loc[rows["track"] == "national", "naip_chip_id"].astype(str)
        return hashlib.sha256("|".join(sub).encode()).hexdigest()[:12]

    files = [
        paths.PROCESSED / "lite_labels" / "labels_national2b.parquet",
        paths.REPO_ROOT / "docs/preregistration/lite_split_national2b.json",
        paths.REPO_ROOT / "docs/preregistration/lite_p2_lock.json",
        paths.REPO_ROOT / "docs/preregistration/lite_tf25_lock.json",
        paths.PROCESSED / "naip_matchups" / "lite_p2" / "index.parquet",
        paths.PROCESSED / "naip_matchups" / "lite_tf25" / "pairs_locked.parquet",
        feat / f"train_{H._key(tr)}.parquet",
        feat / f"teacher_means_train_{H._key(tr)}.parquet",
        *[feat / f"{b}_{H._key(r)}.parquet" for b, r in ev.items()],
        cache / f"v2train_{chip_key(tr)}.npy",
        cache / f"v2val_{chip_key(ev['national_val'])}.npy",
        paths.run_dir("lite", "litev2_anchors") / "anchor_model.pkl",
        *[paths.run_dir("lite", "litev2_anchors") / f"anchors_{n}.parquet" for n in ("train", "national_val", "val_p2")],
        *[LA.init_checkpoint(True, s) for s in (0, 1, 2)],
        *[paths.run_dir("lite", "litev2_context_free") / f"model_seed{s}.pt" for s in (0, 1, 2)],
    ]
    missing = [str(f) for f in files if not Path(f).is_file()]
    if missing:
        raise SystemExit(f"missing data files: {missing}")
    return {str(Path(f).resolve()): sha(f) for f in files}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--purpose", required=True)
    a = ap.parse_args()
    from sentinel.core.registry import log_result

    d = paths.REPO_ROOT / "docs" / "preregistration"
    n = len(list(d.glob("lite_r3dec_codepin_*.json"))) + 1
    out = d / f"lite_r3dec_codepin_{n:02d}.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    code, data = code_files(), data_files()
    rec = {"entry": out.name, "written_by": "M7", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "rule": "LEAD_RULINGS_ROUND3_20261207_part3.md P3-1 step 1 (pre-review code pin)",
           "amendment": "docs/preregistration/lite_round3_amendment.md (entry 23), stamp row fd1847aa7d3f",
           "purpose": a.purpose, "pre_review": True,
           "closure_method": "import of the listed modules, then every sentinel/*.py in sys.modules; plus scripts",
           "files": {**code, **data}, "kinds": {**{k: "code" for k in code}, **{k: "data" for k in data}},
           "n_code": len(code), "n_data": len(data)}
    out.write_text(json.dumps(rec, indent=1))
    s = sha(out)
    row = log_result(workstream="lite", experiment="lite_r3dec/code_pin", model=out.stem, metric="n_files",
                     value=float(len(rec["files"])), split="not applicable (a code-pin entry; no data read)",
                     artifacts=[str(out)], notes=f"Pre-review code-pin entry (P3-1): {a.purpose}",
                     extra={"pre_review": True, "sha256": s, "entry": out.name, "n_code": len(code),
                            "n_data": len(data), "stamp_row": "fd1847aa7d3f", "written_by": "M7"})
    print(json.dumps({"entry": str(out), "sha256": s, "row": row["id"], "n_code": len(code), "n_data": len(data)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
