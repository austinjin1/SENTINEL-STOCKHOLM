# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""L3 refit-reproduction of comparator S10 (TabPFN v2), one short GPU segment (lead message of 2026-12-08).

    SENTINEL_GPUS=1,3,4,5 python -m sentinel.core.gpu --name r3dec_s10_check --min-free-mb 10000 -- \
        python -B scripts/train/lite_r3dec_s10_check.py

**The original fit's configuration.**
- `scripts/train/litev2_comparators.py --group tabpfn`, run 2026-11-11 (`litev2_comparators_tabpfn_20261111-182444`).
- Its frozen `tabpfn_group` is imported and called unchanged: `tabular.fit_predict_tabpfn` with TabPFN v2 package
  defaults, `random_state` = seed for seeds (0, 1, 2), averaged.
- The registered row cap (`lite/tabpfn_memtest`, 10,000) with the water-body keep rule.
- float32 parity features, `HF_HUB_OFFLINE=1`, device `cuda`.
- The checkpoint is the one `model_path="auto"` resolves to: `~/.cache/tabpfn/tabpfn-v2-regressor.ckpt`.

**Recorded:** the device name, the TabPFN version, the sha256 of the package's dist-info `RECORD`, the
checkpoint's path, size, mtime and sha256, and the thread count. Threads are the ORIGINAL 6 (lead correction of 2026-12-08:
a reproduction uses the original configuration).

**Pass rule (L3):** |refit − registered| ≤ 0.01 on every target's primary metric on both validation blocks.
**If it fails, nothing is changed to make it pass. The failure is reported to the lead.**
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "6"                         # the ORIGINAL fit's 6 threads (lead correction 2026-12-08; pin 08)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import signal  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sentinel.models.lite import runner as R  # noqa: E402

R.cpu_threads(6)

from sentinel.core import paths  # noqa: E402
from sentinel.core.registry import log_result, read_registry  # noqa: E402
from sentinel.models.litev2 import harness as H  # noqa: E402
from sentinel.models.litev2 import r3dec as X  # noqa: E402
from sentinel.models.litev2 import rows as RW  # noqa: E402
from sentinel.models.litev2 import stamp  # noqa: E402

TOL = 0.01
CKPT = Path.home() / ".cache" / "tabpfn" / "tabpfn-v2-regressor.ckpt"
ORIGINAL = {"script": "scripts/train/litev2_comparators.py --group tabpfn",
            "run_dir": "litev2_comparators_tabpfn_20261111-182444", "device": "cuda", "cpu_threads": 6,
            "tabpfn_version_memtest": "2.2.1 (row ad650fe62de2)"}


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def package_fingerprint() -> dict:
    """Version and dist-info RECORD hash read through importlib.metadata: tabpfn is NOT imported here, so the
    project loader (chemtox.tabpfn_model.load_tabpfn) applies its sklearn shim before the first import (pin 08)."""
    from importlib import metadata

    dist = metadata.distribution("tabpfn")
    rec = Path(dist.locate_file(f"tabpfn-{dist.version}.dist-info/RECORD"))
    return {"version": dist.version, "dist_info_record": str(rec) if rec.is_file() else None,
            "dist_info_record_sha256": sha(rec) if rec.is_file() else None,
            "read_via": "importlib.metadata (no import before the project loader)"}


def main() -> int:
    import os as _os
    v = _os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not v or "," in v:
        raise SystemExit("run through the lock helper: CUDA_VISIBLE_DEVICES must name one GPU")

    def stop(*_):
        raise TimeoutError("GPU segment budget of 1.9 h reached")
    signal.signal(signal.SIGALRM, stop)
    signal.alarm(int(1.9 * 3600))
    stamp.require_stamp("lite_r3dec S10 refit check (validation blocks)")
    pin, pin_sha = X.current_codepin()
    X.verify_codepin(pin)
    import torch
    spec = importlib.util.spec_from_file_location(
        "litev2_comparators_frozen", paths.REPO_ROOT / "scripts" / "train" / "litev2_comparators.py")
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    R.cpu_threads(6)                              # the original configuration (the frozen module also sets 6)
    env = {"device_name": torch.cuda.get_device_name(0), "cuda_visible_devices": v,
           "torch_threads": torch.get_num_threads(),
           "thread_env": {k: _os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                         "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
           "package": package_fingerprint(),
           "checkpoint": {"path": str(CKPT), "bytes": CKPT.stat().st_size,
                          "mtime": time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(CKPT.stat().st_mtime)),
                          "sha256": sha(CKPT)},
           "hf_hub_offline": _os.environ.get("HF_HUB_OFFLINE"), "original": ORIGINAL}
    reg = {}
    for r in read_registry():
        if r.get("experiment") in H.EXPERIMENT.values() and r.get("model") == "litev2_S10_tabpfn":
            reg.setdefault((r["experiment"], r.get("target"), r.get("metric")), []).append(
                (r["timestamp"], float(r["value"]), r["id"]))
    run_dir = paths.run_dir("lite", "r3dec_s10_check")
    with R.training_run("lite_r3dec/s10_refit_check", {**env, "code_pin_sha256": pin_sha}, run_dir) as run:
        log = lambda m: (print(m, flush=True), run.note(m))[0]  # noqa: E731
        t0 = time.time()
        tr = RW.train_rows()
        ftr = H.feature_store(tr, "train", None)
        table, worst = [], 0.0
        for b in RW.EVAL_BLOCKS:
            ev = RW.eval_rows(b)
            fev = H.feature_store(ev, b, None)
            preds, info = C.tabpfn_group(tr, ftr, ev, fev, "cuda", log)
            for t, sc in H.score_block(b, ev, preds["S10_tabpfn"]).items():
                rows = sorted(reg.get((H.EXPERIMENT[b], t, sc["primary"]), []))
                if not rows:
                    table.append({"block": b, "target": t, "refit": float(sc["value"]), "registered": None})
                    continue
                _, val, rid = rows[-1]
                d = float(sc["value"]) - val
                worst = max(worst, abs(d))
                table.append({"block": b, "target": t, "metric": sc["primary"], "refit": float(sc["value"]),
                              "registered": val, "row": rid, "n_registered_rows": len(rows), "diff": d,
                              "within_tol": bool(abs(d) <= TOL), "info": info["S10_tabpfn"].get(t)})
            log(f"block {b} done ({time.time() - t0:.0f} s)")
        cells = [r for r in table if r.get("registered") is not None]
        passed = bool(cells) and all(r["within_tol"] for r in cells)
        out = {"pass": passed, "tolerance": TOL, "max_abs_diff": worst, "n_cells": len(cells), "env": env,
               "table": table, "seconds": round(time.time() - t0)}
        f = run_dir / "s10_refit_check.json"
        f.write_text(json.dumps(out, indent=1, default=str))
        row = log_result(workstream=X.WS, experiment="lite_r3dec/refit_check", model="S10_tabpfn_refit",
                         metric="max_abs_mdsa_diff", value=float(worst), split="val", n=len(cells),
                         artifacts=[str(f)],
                         notes="L3 refit-reproduction of S10 TabPFN on GPU (lead message 2026-12-08); pass iff "
                               "|refit - registered| <= 0.01 on every target of both validation blocks.",
                         extra={**X.pre_review_extra(pin, pin_sha), "pass": passed, "env": env})
        run.metric("max_abs_diff", worst)
        log(f"S10 refit check: pass={passed}, max |diff| {worst:.6f} over {len(cells)} cells; row {row['id']}")
    return 0 if passed else 3


if __name__ == "__main__":
    raise SystemExit(main())
