#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""TabPFN-2.5 / 3.5 worker for M5-F round 3 (amendment §6.1; stamp rulings B1 / B2). Comparators only.

**Where it runs.**
* Only in the separate environment `tabpfn_r3`, never in `sentinel2`.
* With `python -I -B`, offline (`HF_HUB_OFFLINE=1`, telemetry off).
* From local weight files only, which the lead provides. A local `model_path` loads without any download or licence
  call. No credential is read or needed.
* It imports nothing from `sentinel`.
* It reads unit inputs written by `scripts/eval/bioassess_r3_tabpfn_next.py` (sentinel2) and writes predictions next
  to them.
* **It never computes a score** and never sees a test label: unit files hold training labels only.

**Stages.**

    hash  --weights-dir D                                       sha256 of the weight files (JSON on stdout)
    vram  --release R --weights-dir D --units a.npz,b.npz --out F.json
          fit + predict per context, ascending; records seconds and peak VRAM. It stops at the first failure, since
          a larger context would fail too.
    run   --release R --weights-dir D --units-dir DIR --max-minutes M
          predictions for every unit file without one; stops between units after M minutes (exit 3)

Exit codes: 0 done; 3 time limit reached (run again); 2 refused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"                                  # lead CPU rule of 2026-12-08
os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.pop("TABPFN_TOKEN", None)                      # never used: local weights only

FILES = {"2.5": "tabpfn-v2.5-regressor-v2.5_default.ckpt", "3.5": "tabpfn-v3.5-20260909.safetensors"}
PREDICT_CHUNK = 1000


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def weights(release: str, weights_dir: str) -> Path:
    f = Path(weights_dir) / FILES[release]
    if not f.is_file():
        print(f"refused: weight file {f} does not exist (the lead provides it)", file=sys.stderr)
        sys.exit(2)
    return f


def fit_predict(release: str, wfile: Path, Xtr, ytr, Xte, seed: int) -> tuple:
    import numpy as np
    import torch
    import tabpfn
    from tabpfn import TabPFNRegressor

    if not torch.cuda.is_available():
        print("refused: no CUDA device (start through the GPU lock helper)", file=sys.stderr)
        sys.exit(2)
    torch.set_num_threads(4)                              # lead CPU rule of 2026-12-08
    torch.cuda.reset_peak_memory_stats()
    import resource

    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    t0 = time.time()
    m = TabPFNRegressor(model_path=str(wfile), device="cuda", n_estimators="auto", random_state=seed,
                        ignore_pretraining_limits=True)
    m.fit(np.asarray(Xtr, np.float32), np.asarray(ytr, np.float64))
    Xq = np.asarray(Xte, np.float32)
    p = np.concatenate([np.asarray(m.predict(Xq[i:i + PREDICT_CHUNK]), float).ravel()
                        for i in range(0, len(Xq), PREDICT_CHUNK)])
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    cpu = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
    cfg = getattr(m, "inference_config_", None)
    limits = {k: getattr(cfg, k, None) for k in ("MAX_NUMBER_OF_FEATURES", "MAX_NUMBER_OF_SAMPLES")} if cfg else {}
    meta = {"release": release, "tabpfn_version": tabpfn.__version__, "torch": torch.__version__,
            "checkpoint_limits": limits,
            "device_name": torch.cuda.get_device_name(0), "n_ctx": int(len(ytr)), "n_features": int(Xq.shape[1]),
            "n_test": int(len(Xq)), "seconds": round(time.time() - t0, 2), "cpu_seconds": round(cpu, 2),
            "threads": 4, "six_thread_job_hours": round(cpu / 6.0 / 3600.0, 5),
            "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1),   # the rule's measure (B3)
            "peak_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),            # allocated, recorded too
            "n_estimators_effective": getattr(m, "n_estimators_", getattr(m, "n_estimators", None)),
            "visible_gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}
    del m
    torch.cuda.empty_cache()
    return p, meta


def cmd_hash(a) -> int:
    out = {}
    for r, f in FILES.items():
        p = Path(a.weights_dir) / f
        out[r] = {"file": str(p), "exists": p.is_file(), **({"sha256": sha256(p), "bytes": p.stat().st_size}
                                                              if p.is_file() else {})}
    print(json.dumps(out))
    return 0


def cmd_vram(a) -> int:
    import numpy as np

    wfile = weights(a.release, a.weights_dir)
    recs = []
    for u in a.units.split(","):
        d = np.load(u)
        rec = {"unit": Path(u).name, "context": int(d["context"]), "n_ctx": int(len(d["ytr"]))}
        try:
            _, meta = fit_predict(a.release, wfile, d["Xtr"], d["ytr"], d["Xte"], int(a.seed))
            rec.update(ok=True, **meta)
        except Exception as e:                            # OOM or any other failure ends the ascending grid
            rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")
        recs.append(rec)
        print(json.dumps(rec), flush=True)
        Path(a.out).write_text(json.dumps({"release": a.release, "weights_sha256": sha256(wfile), "records": recs},
                                          indent=1))
        if not rec["ok"]:
            break
    return 0


def cmd_run(a) -> int:
    import numpy as np

    wfile = weights(a.release, a.weights_dir)
    wsha = sha256(wfile)
    deadline = time.monotonic() + 60.0 * float(a.max_minutes)
    units = sorted(Path(a.units_dir).rglob("*.npz"))
    todo = [u for u in units if not u.with_suffix(".pred.npy").exists()]
    print(f"{len(units)} units, {len(todo)} to run", flush=True)
    for u in todo:
        if time.monotonic() > deadline:
            print("time limit reached; run again to resume", flush=True)
            return 3
        d = np.load(u)
        p, meta = fit_predict(a.release, wfile, d["Xtr"], d["ytr"], d["Xte"], int(a.seed))
        tmp = u.with_suffix(".pred.tmp.npy")
        np.save(tmp, p)
        meta.update(unit=str(u.relative_to(a.units_dir)), weights_sha256=wsha, seed=int(a.seed),
                    context=int(d["context"]))
        u.with_suffix(".meta.json").write_text(json.dumps(meta))
        tmp.rename(u.with_suffix(".pred.npy"))
        print(f"{meta['unit']}: n_ctx {meta['n_ctx']}, {meta['seconds']}s, reserved {meta['peak_reserved_mb']} MB",
              flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["hash", "vram", "run"])
    ap.add_argument("--release", choices=sorted(FILES), default="2.5")
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--units", default="")
    ap.add_argument("--units-dir", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=100.0)
    a = ap.parse_args()
    return {"hash": cmd_hash, "vram": cmd_vram, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
