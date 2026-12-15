# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Write and register a SENTINEL-Lite ROUND-4 pre-review code-pin entry (rulings part 3, P3-1 step 1).

    python -B scripts/train/lite_r4_codepin.py --purpose "<what the entry covers>"

Writes ``docs/preregistration/lite_r4_codepin_NN.json`` (next free NN; never overwritten; 0444) listing the sha256 of
- every ``sentinel/`` module in the import closure of the round-4 code (import, then ``sys.modules``);
- the round-4 scripts and the third-party model code they load (Clay, Apache-2.0, outside the repo);
- every data file a round-4 development job reads: the round-3 development data files (the pinned round-3 pin
  script's ``data_files()``, imported unchanged), the FRESH-S lock and keys, and the Clay checkpoint.

Registered from this script under ``lite_r4/code_pin`` with ``extra.pre_review = true``. Every round-4 development
row names the entry's sha256. A change to any listed file needs a new entry. The round-3 pin script is not edited.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import stat
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sentinel.core import paths  # noqa: E402

R4_ROOT = Path(os.environ.get("LITE_R4_ROOT", "/shared/data03/bcheng/lite_r4"))
MODULES = ["sentinel.models.litev2.r4", "sentinel.models.litev2.tf25", "sentinel.models.litev2.rows",
           "sentinel.models.litev2.harness", "sentinel.models.litev2.tabular", "sentinel.models.litev2.labels2b",
           "sentinel.models.litev2.stamp", "sentinel.models.litev2.fit", "sentinel.models.litev2.nets",
           "sentinel.models.litev2.anchor_store", "sentinel.models.litev2.p2", "sentinel.models.litev2.p2_index",
           "sentinel.models.lite.baselines", "sentinel.models.lite.data", "sentinel.models.lite.guard",
           "sentinel.models.orbit.split", "sentinel.data.reserved", "sentinel.eval.splits",
           "sentinel.core.registry", "sentinel.core.runlog", "sentinel.core.gpu",
           # pin 03: C1 history extractor and the VAL-PM7 development scorer (drives the pinned TF25 look functions)
           "sentinel.models.litev2.r4hist", "sentinel.data.naip", "sentinel.data.chips", "sentinel.data.sources.stac",
           "sentinel.models.litev2.tf25_look", "sentinel.models.litev2.tf25_stats", "sentinel.models.litev2.export",
           "sentinel.models.litev2.anchor_export", "sentinel.models.litev2.r3dec", "sentinel.models.litev2.launch",
           "sentinel.models.lite.evaluate", "sentinel.models.lite.runner"]
SCRIPTS = ["scripts/train/lite_r4_codepin.py", "scripts/data/build_lite_r4_fresh_lock.py",
           "scripts/train/lite_r4_fm_screen.py", "tests/test_lite_r4.py",
           "scripts/data/build_lite_r4_history.py", "scripts/eval/lite_r4_valpm7.py", "scripts/eval/lite_tf25_look.py",
           "scripts/train/litev2_train.py", "scripts/train/litev2_comparators.py", "scripts/train/lite_r3dec_train.py"]
EXTERNAL_CODE = [R4_ROOT / "clay/repo/claymodel" / f for f in ("model.py", "backbone.py", "factory.py",
                                                                 "utils.py", "__init__.py")]
EXTERNAL_DATA = [R4_ROOT / "clay/clay-v1.5.ckpt"]


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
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
    for rel in SCRIPTS:
        if (root / rel).is_file():
            out[rel] = sha(root / rel)
    for p in EXTERNAL_CODE:
        if p.is_file():
            out[str(p)] = sha(p)
    return out


def data_files() -> dict:
    spec = importlib.util.spec_from_file_location("lite_r3dec_codepin_pinned",
                                                  paths.REPO_ROOT / "scripts/train/lite_r3dec_codepin.py")
    r3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r3)                       # imported unchanged; only its data_files() is used
    out = r3.data_files()
    from sentinel.models.litev2 import r4 as R4

    carrier = sorted(paths.run_dir("lite", "r3dec_carrier").glob("*"))      # pin 03: the INT8 carrier the scorer runs
    for p in (R4.LOCK_FILE, R4.keys_path(), R4.dev_keys_path(), *EXTERNAL_DATA, *[c for c in carrier if c.is_file()]):
        if not Path(p).is_file():
            raise SystemExit(f"missing data file {p}")
        out[str(Path(p).resolve())] = sha(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--purpose", required=True)
    a = ap.parse_args()
    from sentinel.core.registry import log_result

    d = paths.REPO_ROOT / "docs" / "preregistration"
    n = len(list(d.glob("lite_r4_codepin_*.json"))) + 1
    out = d / f"lite_r4_codepin_{n:02d}.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    code, data = code_files(), data_files()
    rec = {"entry": out.name, "written_by": "M7", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "rule": "LEAD_RULINGS_ROUND3_20261207_part3.md P3-1 step 1 (pre-review code pin); lead message "
                   "2026-12-14 (round-4 code-pin script approved, pre_review=true)",
           "plan": "docs/plans/round4/M7_round4_plan.md (DRAFT, under independent review; not stamped)",
           "purpose": a.purpose, "pre_review": True,
           "closure_method": "import of the listed modules, then every sentinel/*.py in sys.modules; plus scripts "
                             "and the external Clay model files",
           "files": {**code, **data}, "kinds": {**{k: "code" for k in code}, **{k: "data" for k in data}},
           "n_code": len(code), "n_data": len(data)}
    out.write_text(json.dumps(rec, indent=1))
    os.chmod(out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    s = sha(out)
    row = log_result(workstream="lite", experiment="lite_r4/code_pin", model=out.stem, metric="n_files",
                     value=float(len(rec["files"])), split="not applicable (a code-pin entry; no data read)",
                     artifacts=[str(out)], notes=f"Round-4 pre-review code-pin entry (P3-1): {a.purpose}",
                     extra={"pre_review": True, "sha256": s, "entry": out.name, "n_code": len(code),
                            "n_data": len(data), "written_by": "M7"})
    print(json.dumps({"entry": str(out), "sha256": s, "row": row["id"], "n_code": len(code), "n_data": len(data)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
