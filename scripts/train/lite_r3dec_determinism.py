# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""D23-10 follow-up (lead message of 2026-12-08, step 1): is GPU inference of the TF25 look's networks reproducible
on the look device, and what caused the CPU/GPU gap of the parity-control check?

    G="python -m sentinel.core.gpu --min-free-mb 8000"
    SENTINEL_GPUS=9 $G --name r3dec_det_A -- python -B scripts/train/lite_r3dec_determinism.py infer --tag A
    SENTINEL_GPUS=9 $G --name r3dec_det_B -- python -B scripts/train/lite_r3dec_determinism.py infer --tag B
    nice -n 10 python -B scripts/train/lite_r3dec_determinism.py infer --tag cpu     # CPU only
    nice -n 10 python -B scripts/train/lite_r3dec_determinism.py compare --tags A B  # CPU only; one registry row

**What runs.** Every network of the TF25 look's prediction pass (entry 23 §23.4, §23.7), on both validation blocks,
through the frozen evaluation code paths (FP32, batch 64, `eval()` mode):
- `r3dec_cf` (the frozen `context_free` checkpoints) and `r3dec_cf_mt`, seeds 0–2: the two counted arms;
- slot 7 `anchor_lite`, seeds 0–2: the context ablation;
- the P3a and P3b DenseNets, both rates, seeds 0–2: the published-style comparators;
- the S11 leader embeddings, seeds 0–2, on the training rows and both blocks: the attribution control's input.

For the D23-10 diagnosis only, it also runs the WaterMAE self-supervised embedding (training rows and both blocks).
The CPU run covers the two arms and the WaterMAE embedding.

**Mode.**
- `--mode default` is the frozen evaluation path as it ran: cuDNN heuristics, `benchmark` off.
- `--mode deterministic` adds `torch.use_deterministic_algorithms(True)`, `cudnn.deterministic = True` and
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- Both modes fix the torch seed (0). Each run records its device, flags and library versions.

**Compare** (CPU) checks:
- runs A and B for identity, every array, bit for bit;
- run A against the saved predictions behind the registered validation rows;
- the CPU run against run A, including the effect on the arms' scores;
- the parity-control GBM, refitted on the GPU embedding and on the CPU embedding, against its registered rows and
  against the D23-10 CPU refit.

It writes `compare.json` and one registry row (`lite_r3dec/determinism`).
"""

from __future__ import annotations

import argparse
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"                         # lead CPU rule of 2026-12-07
_early = argparse.ArgumentParser(add_help=False)
_early.add_argument("cmd", nargs="?")
_early.add_argument("--tag", default=None)
_early.add_argument("--mode", default="default")
_E, _ = _early.parse_known_args()
if _E.mode == "deterministic":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"      # must be set before CUDA initialises
if _E.cmd == "compare" or _E.tag == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""                # CPU jobs see no GPU

import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sentinel.models.lite import runner as R  # noqa: E402

R.cpu_threads(4)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.core.registry import log_result, read_registry  # noqa: E402
from sentinel.models.lite import baselines as B  # noqa: E402
from sentinel.models.litev2 import anchor_store as AS  # noqa: E402
from sentinel.models.litev2 import fit as FT  # noqa: E402
from sentinel.models.litev2 import harness as H  # noqa: E402
from sentinel.models.litev2 import labels2b as L  # noqa: E402
from sentinel.models.litev2 import nets as NN  # noqa: E402
from sentinel.models.litev2 import r3dec as X  # noqa: E402
from sentinel.models.litev2 import rows as RW  # noqa: E402
from sentinel.models.litev2 import stamp  # noqa: E402
from sentinel.models.litev2 import tabular as T  # noqa: E402

OUT = paths.run_dir("lite", "r3dec_determinism")
SEEDS = (0, 1, 2)
DENSENETS = tuple((arm, lr) for arm in ("P3a_densenet", "P3b_densenet_parity") for lr in H.DENSENET_LRS)
S11_INIT = "natstudent_mnv4s_raw_crop256_kd03_national2b_20261111-130652"
REG98 = "r3dec_wmae_gbm_on_ssl_embedding"
SETS = ("train", "national_val", "val_p2")


def _module(name: str, rel: str):
    """A pinned script, imported unchanged."""
    spec = importlib.util.spec_from_file_location(name, paths.REPO_ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def frozen_modules():
    LT = _module("litev2_train_frozen", "scripts/train/litev2_train.py")     # calls cpu_threads(6) on import
    RT = _module("lite_r3dec_train_pinned", "scripts/train/lite_r3dec_train.py")
    WM = _module("lite_r3dec_wmae_pinned", "scripts/train/lite_r3dec_wmae.py")
    torch.set_num_threads(4)                                                 # back to the 4-thread rule
    return LT, RT, WM


def set_mode(mode: str) -> dict:
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    if mode == "deterministic":
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
    elif mode != "default":
        raise SystemExit(f"unknown mode {mode!r}")
    return {"mode": mode, "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "torch_seed": 0}


def versions() -> dict:
    import lightgbm
    import sklearn

    out = {"python": platform.python_version(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version(), "numpy": np.__version__, "pandas": pd.__version__,
           "lightgbm": lightgbm.__version__, "sklearn": sklearn.__version__}
    try:
        from importlib.metadata import version
        out["tabpfn"] = version("tabpfn")
    except Exception:  # noqa: BLE001
        out["tabpfn"] = None
    return out


def device_record(device: str) -> dict:
    rec = {"device": device, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "host": platform.node(), "torch_threads": torch.get_num_threads()}
    if device == "cuda":
        rec["gpu_name"] = torch.cuda.get_device_name(0)
        rec["gpu_capability"] = list(torch.cuda.get_device_capability(0))
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,driver_version", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
            vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            rec["nvidia_smi"] = [ln for ln in q if ln.split(",")[0].strip() == vis] or q[:1]
        except Exception as e:  # noqa: BLE001
            rec["nvidia_smi"] = repr(e)
    return rec


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save(out: Path, name: str, block: str, uid, **arrays) -> None:
    np.savez(out / f"{name}__{block}.npz", uid=np.asarray(uid, dtype=str), **arrays)


# --------------------------------------------------------------------------- inference
def infer_arms(LT, RT, out: Path, device: str, cks: dict, log) -> None:
    """r3dec_cf (context_free checkpoints) and r3dec_cf_mt, both blocks, seeds 0-2."""
    cfg_cf = FT.arm_config("context_free")
    cfg_mt = RT.cfg_cf_mt()
    for b in RW.EVAL_BLOCKS:
        tens, ev = LT.eval_tensors(cfg_cf, b, paths.run_dir("lite", "litev2_context_free"))
        for s in SEEDS:
            ck = paths.run_dir("lite", "litev2_context_free") / f"model_seed{s}.pt"
            cks[str(ck)] = sha(ck)
            p = FT.predict(LT._load_model(cfg_cf, ck, device), {**cfg_cf, "amp": False}, tens, device=device)
            save(out, f"r3dec_cf_seed{s}", b, ev["uid"], mu=p["mu"], sd=p["sd"])
        ev = RW.eval_rows(b)
        fev = H.feature_store(ev, b, None)
        chips = RW.chips(ev, cache_name=LT.VAL_CACHE if b == "national_val" else None)
        anchors = X.load_anchor_table(RT.RUN_DIR, b, ev["uid"])
        tens = FT.build_tensors(ev, chips, fev["sc"], anchors[list(cfg_mt["targets"])], cfg_mt["targets"],
                                reduced=False, with_set=False)
        for s in SEEDS:
            ck = RT.RUN_DIR / f"model_seed{s}.pt"
            cks[str(ck)] = sha(ck)
            d = torch.load(ck, map_location="cpu", weights_only=True)
            if d["cfg"]["arm"] != RT.ARM:
                raise RuntimeError(f"{ck} is not an {RT.ARM} checkpoint")
            model = FT.build_model(cfg_mt)
            model.load_state_dict(d["state_dict"], strict=True)
            p = FT.predict(model.to(device).eval(), {**cfg_mt, "amp": False}, tens, device=device)
            save(out, f"r3dec_cf_mt_seed{s}", b, ev["uid"], mu=p["mu"], sd=p["sd"])
        log(f"arms done on {b}")


def infer_others(LT, out: Path, device: str, cks: dict, log) -> None:
    """Slot 7 anchor_lite, the four DenseNet runs and the S11 leader embeddings (GPU runs only)."""
    cfg_a7 = FT.arm_config("anchor_lite")
    d7 = paths.run_dir("lite", "litev2_anchor_lite")
    for b in RW.EVAL_BLOCKS:
        tens, ev = LT.eval_tensors(cfg_a7, b, d7)
        for s in SEEDS:
            ck = d7 / f"model_seed{s}.pt"
            cks[str(ck)] = sha(ck)
            p = FT.predict(LT._load_model(cfg_a7, ck, device), {**cfg_a7, "amp": False}, tens, device=device)
            save(out, f"anchor_lite_seed{s}", b, ev["uid"], mu=p["mu"], sd=p["sd"])
        for arm, lr in DENSENETS:
            cfg = LT.arm_cfg(SimpleNamespace(arm=arm, backbone_lr=lr, no_kd=False))
            rd = paths.run_dir("lite", f"litev2_{arm}_lr{lr}")
            tens, ev = LT.eval_tensors(cfg, b, rd)
            for s in SEEDS:
                ck = rd / f"model_seed{s}.pt"
                cks[str(ck)] = sha(ck)
                p = FT.predict(LT._load_model(cfg, ck, device), {**cfg, "amp": False}, tens, device=device)
                save(out, f"{arm}_lr{lr}_seed{s}", b, ev["uid"], mu=p["mu"], sd=p["sd"])
                torch.cuda.empty_cache()
        log(f"slot 7 and DenseNets done on {b}")
    for nm in SETS:
        rows = RW.train_rows() if nm == "train" else RW.eval_rows(nm)
        chips = RW.chips(rows, cache_name={"train": LT.TRAIN_CACHE, "national_val": LT.VAL_CACHE}.get(nm))
        sc = H.feature_store(rows, nm, chips)["sc"]
        tens = FT.build_tensors(rows.assign(**{c: np.nan for c in RW.Y_COLS}), chips, sc, None, L.TARGETS,
                                reduced=True)
        for s in SEEDS:
            m = NN.AnchorLite()
            m.load_leader(LT.leader_state(True, s))
            e = LT._embed(m.to(device).eval(), tens, device)
            save(out, f"s11emb_seed{s}", nm, rows["uid"], E=e)
        del tens, chips
        log(f"S11 embeddings done on {nm}")


@torch.no_grad()
def wmae_embed(state: dict, tens: FT.Tensors, device: str, batch: int = 64) -> np.ndarray:
    """``lite_r3dec_wmae.embed`` with the device as a parameter; identical to D23-10's CPU path."""
    from sentinel.models.litev2 import wmae as W

    m = W.WaterMAE(None)
    m.student.load_state_dict(state, strict=True)
    m = m.to(device).eval()
    out = []
    for i in range(0, tens.n, batch):
        dn = tens.dn[i:i + batch].to(device).float()
        top = m.features(m.normalise(dn)).float()
        out.append((top * tens.pool_w[i:i + batch].to(device).unsqueeze(1)).sum((2, 3)).cpu().numpy())
    return np.concatenate(out)


def infer_wmae(WM, out: Path, device: str, cks: dict, log) -> None:
    cfg = WM.cfg_wmae()
    state, ssl_sha = WM.ssl_student()
    cks["wmae_student.pt"] = ssl_sha
    for nm in SETS:
        if nm == "train":
            rows = RW.train_rows()
            fs = H.feature_store(rows, "train", None)
            chips = RW.chips(rows, cache_name="v2train")
        else:
            rows = RW.eval_rows(nm)
            fs = H.feature_store(rows, nm, None)
            chips = RW.chips(rows, cache_name="v2val" if nm == "national_val" else None)
        anchors = AS.load_table(nm, rows["uid"])[list(L.TARGETS)].reset_index(drop=True)
        tens = FT.build_tensors(rows, chips, fs["sc"], anchors[list(cfg["targets"])], cfg["targets"],
                                reduced=False, with_set=False)
        e = WM.embed(state, tens) if device == "cuda" else wmae_embed(state, tens, "cpu")
        save(out, "wmae_emb", nm, rows["uid"], E=e)
        del tens, chips
        log(f"WaterMAE embedding done on {nm} ({device})")


def cmd_infer(a, pin, pin_sha) -> None:
    device = "cpu" if a.tag == "cpu" else "cuda"
    if device == "cuda":
        v = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not v or "," in v:
            raise SystemExit("run through the lock helper: CUDA_VISIBLE_DEVICES must name one GPU")
        signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("1.9 h job budget reached")))
        signal.alarm(int(1.9 * 3600))
    elif torch.cuda.is_available():
        raise SystemExit("the CPU run sees a GPU")
    out = OUT / a.tag
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists; one run per tag")
    out.mkdir(parents=True, exist_ok=True)
    LT, RT, WM = frozen_modules()
    flags = set_mode(a.mode)
    meta = {"tag": a.tag, "flags": flags, "versions": versions(), "device": device_record(device),
            "code_pin": Path(pin).name, "code_pin_sha256": pin_sha, "batch": 64, "precision": "fp32",
            "started": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    cks: dict = {}
    with R.training_run(f"lite_r3dec/determinism_{a.tag}", {"tag": a.tag, "mode": a.mode, "device": device,
                        "code_pin_sha256": pin_sha}, out) as run:
        log = lambda m: (print(m, flush=True), run.note(m))[0]  # noqa: E731
        t0 = time.time()
        infer_arms(LT, RT, out, device, cks, log)
        if device == "cuda":
            infer_others(LT, out, device, cks, log)
        infer_wmae(WM, out, device, cks, log)
        meta.update({"checkpoints_sha256": cks, "seconds": round(time.time() - t0, 1),
                     "files": sorted(p.name for p in out.glob("*.npz"))})
        R.write_json(out / "meta.json", meta)
        log(f"run {a.tag}: {len(meta['files'])} files in {meta['seconds']} s")


# --------------------------------------------------------------------------- compare
def saved_reference(name: str, block: str) -> tuple[Path, list] | None:
    """The saved file behind the registered validation rows, and its columns, for an npz name."""
    base = name.rsplit("_seed", 1)[0]
    s = name.rsplit("_seed", 1)[1] if "_seed" in name else None
    lite = paths.RUNS_ROOT / "lite"
    if base == "r3dec_cf":
        return lite / "litev2_context_free" / f"pred_{block}_context_free_seed{s}.parquet", list(L.TARGETS)
    if base == "r3dec_cf_mt":
        return lite / "r3dec_cf_mt" / f"pred_{block}_r3dec_cf_mt_seed{s}.parquet", list(L.TARGETS)
    if base == "anchor_lite":
        return lite / "litev2_anchor_lite" / f"pred_{block}_anchor_lite_seed{s}.parquet", list(L.TARGETS)
    for arm, lr in DENSENETS:
        if base == f"{arm}_lr{lr}":
            return (lite / f"litev2_{arm}_lr{lr}" / f"pred_{block}_{arm}_lr{lr}_seed{s}_fp32.parquet",
                    list(FT.arm_config(arm)["targets"]))
    if base == "s11emb":
        return lite / "litev2_embeddings" / S11_INIT / f"emb_{block}_seed{s}.parquet", None
    return None


def max_abs(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    both = np.isfinite(a) & np.isfinite(b)
    if not np.array_equal(np.isfinite(a), np.isfinite(b)):
        return float("inf")
    return float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0


def compare_saved(z, name: str, block: str) -> dict:
    ref = saved_reference(name, block)
    if ref is None:
        return {"reference": None}
    f, cols = ref
    if not f.is_file():
        return {"reference": str(f), "missing": True}
    df = pd.read_parquet(f)
    uid = z["uid"]
    df = df.set_index(df["uid"].astype(str)).loc[uid]
    if cols is None:                                               # an embedding file: e000..e047
        E = df[[c for c in df.columns if c.startswith("e") and c[1:].isdigit()]].to_numpy(float)
        d = max_abs(z["E"], E)
        return {"reference": str(f), "max_abs": d, "identical": bool(np.array_equal(z["E"].astype(float), E))}
    mu = z["mu"]
    P = np.column_stack([df[f"p_{t}"].to_numpy(float) for t in cols])
    S = np.column_stack([df[f"s_{t}"].to_numpy(float) for t in cols]) if f"s_{cols[0]}" in df.columns else None
    rec = {"reference": str(f), "max_abs_mu": max_abs(mu[:, :len(cols)], P),
           "identical_mu": bool(np.array_equal(np.asarray(mu[:, :len(cols)], float), P))}
    if S is not None:
        rec.update({"max_abs_sd": max_abs(z["sd"][:, :len(cols)], S),
                    "identical_sd": bool(np.array_equal(np.asarray(z["sd"][:, :len(cols)], float), S))})
    return rec


def arm_scores(z, block: str, ev_cache: dict) -> dict:
    ev = ev_cache.setdefault(block, RW.eval_rows(block))
    if not np.array_equal(ev["uid"].astype(str).to_numpy(), z["uid"]):
        raise RuntimeError("row order differs from the evaluation rows")
    mu = {t: z["mu"][:, j] for j, t in enumerate(L.TARGETS)}
    sd = {t: z["sd"][:, j] for j, t in enumerate(L.TARGETS)}
    return {t: v["value"] for t, v in H.score_block(block, ev, mu, sd).items()}


def registered_values(model: str) -> dict:
    inv = {v: k for k, v in X.EXPERIMENT.items()}
    out = {}
    for r in read_registry():
        if r.get("experiment") in inv and r.get("model") == model:
            out.setdefault((inv[r["experiment"]], r.get("target")), []).append((r["timestamp"], float(r["value"]),
                                                                               r["id"]))
    return {k: sorted(v)[-1][1:] for k, v in out.items()}


def parity_refit(tag_dir: Path) -> dict:
    """The 98-feature parity control (S6 set on 98 features + 16 PCs) on one run's WaterMAE embedding."""
    B.GBM_PARAMS["n_jobs"] = 4                 # as the registered rows (stage_eval of lite_r3dec_wmae.py)
    tr = RW.train_rows()
    ftr = H.feature_store(tr, "train", None)
    ztr = np.load(tag_dir / "wmae_emb__train.npz")
    if not np.array_equal(ztr["uid"], tr["uid"].astype(str).to_numpy()):
        raise RuntimeError("training-row order differs")
    out = {}
    for b in RW.EVAL_BLOCKS:
        ev = RW.eval_rows(b)
        fev = H.feature_store(ev, b, None)
        zev = np.load(tag_dir / f"wmae_emb__{b}.npz")
        p98, _ = T.fit_predict_stacked(ftr["X"], tr[list(RW.Y_COLS)], ztr["E"], fev["X"], zev["E"])
        for t, sc in H.score_block(b, ev, p98, None).items():
            if np.isfinite(sc.get("value", np.nan)):
                out[f"{b}/{t}"] = float(sc["value"])
    return out


def cmd_compare(a, pin, pin_sha) -> None:
    if torch.cuda.is_available():
        raise SystemExit("compare is a CPU job")
    ta, tb = (OUT / t for t in a.tags)
    tc = OUT / "cpu"
    metas = {t: json.loads((OUT / t / "meta.json").read_text()) for t in [*a.tags, "cpu"] if (OUT / t / "meta.json").is_file()}
    files = sorted(p.name for p in ta.glob("*.npz"))
    if sorted(p.name for p in tb.glob("*.npz")) != files:
        raise SystemExit("runs A and B hold different files")
    with R.training_run("lite_r3dec/determinism_compare", {"tags": list(a.tags), "code_pin_sha256": pin_sha},
                        OUT) as run:
        log = lambda m: (print(m, flush=True), run.note(m))[0]  # noqa: E731
        table, ev_cache = [], {}
        for f in files:
            za, zb = np.load(ta / f), np.load(tb / f)
            name, block = f[:-4].split("__")
            keys = [k for k in za.files if k != "uid"]
            rec = {"file": f, "name": name, "block": block,
                   "identical_AB": bool(np.array_equal(za["uid"], zb["uid"])
                                        and all(np.array_equal(za[k], zb[k]) for k in keys)),
                   "max_abs_AB": max(max_abs(za[k], zb[k]) for k in keys)}
            rec["vs_saved"] = compare_saved(za, name, block)
            if (tc / f).is_file():
                zc = np.load(tc / f)
                rec["max_abs_cpu_vs_A"] = max(max_abs(za[k], zc[k]) for k in keys)
                if name.startswith("r3dec_cf"):
                    sa, scpu = arm_scores(za, block, ev_cache), arm_scores(zc, block, ev_cache)
                    rec["scores_A"], rec["scores_cpu"] = sa, scpu
                    rec["score_diff_cpu_minus_A"] = {t: scpu[t] - sa[t] for t in sa if t in scpu}
            table.append(rec)
        log(f"{sum(r['identical_AB'] for r in table)} of {len(table)} files identical between runs {a.tags}")
        reg = registered_values(REG98)
        gpu_fit = parity_refit(ta)
        cpu_fit = parity_refit(tc) if (tc / "wmae_emb__train.npz").is_file() else {}
        d10 = json.loads((paths.RUNS_ROOT / "lite" / "r3dec_wmae_pc16" / "summary.json").read_text())["check"]
        d10_cpu = {f"{r['block']}/{r['target']}": r["refit_cpu"] for r in d10["table"]}
        parity = {"registered": {f"{b}/{t}": v[0] for (b, t), v in reg.items()},
                  "refit_on_gpu_A": gpu_fit, "refit_on_cpu": cpu_fit, "d23_10_cpu_refit": d10_cpu,
                  "max_abs_gpu_refit_vs_registered": max(abs(gpu_fit[k] - v[0]) for (b, t), v in reg.items()
                                                         if (k := f"{b}/{t}") in gpu_fit),
                  "max_abs_cpu_refit_vs_d23_10": (max(abs(cpu_fit[k] - v) for k, v in d10_cpu.items() if k in cpu_fit)
                                                  if cpu_fit else None)}
        emb = [r for r in table if r["name"] == "wmae_emb"]
        arms = [r for r in table if r["name"].startswith("r3dec_cf")]
        verdict = {
            "gpu_deterministic_all": all(r["identical_AB"] for r in table),
            "n_files": len(table), "n_identical": sum(r["identical_AB"] for r in table),
            "max_abs_AB": max(r["max_abs_AB"] for r in table),
            "reproduces_saved_all": all(r["vs_saved"].get("identical", r["vs_saved"].get("identical_mu", True))
                                        for r in table if r["vs_saved"].get("reference")),
            "max_abs_vs_saved": max((r["vs_saved"].get("max_abs", r["vs_saved"].get("max_abs_mu", 0.0))
                                     for r in table if r["vs_saved"].get("reference")), default=0.0),
            "wmae_embedding_max_abs_cpu_vs_gpu": max((r.get("max_abs_cpu_vs_A", 0.0) for r in emb), default=None),
            "arms_max_abs_cpu_vs_gpu": max((r.get("max_abs_cpu_vs_A", 0.0) for r in arms), default=None),
            "arms_max_abs_score_diff_cpu_vs_gpu": max((abs(v) for r in arms
                                                       for v in r.get("score_diff_cpu_minus_A", {}).values()),
                                                      default=None),
            "parity_gpu_refit_reproduces_registered": parity["max_abs_gpu_refit_vs_registered"] <= 0.01,
            "parity_cpu_refit_reproduces_d23_10": (parity["max_abs_cpu_refit_vs_d23_10"] is not None
                                                  and parity["max_abs_cpu_refit_vs_d23_10"] <= 0.01)}
        out = {"verdict": verdict, "parity": parity, "table": table, "runs": metas,
               "code_pin": Path(pin).name, "code_pin_sha256": pin_sha}
        f = OUT / "compare.json"
        R.write_json(f, out)
        row = log_result(workstream=X.WS, experiment="lite_r3dec/determinism", model="look_networks_gpu_runs",
                         metric="max_abs_diff_run_A_vs_B", value=float(verdict["max_abs_AB"]),
                         split="val (national_val, val_p2; predictions and embeddings, no score)",
                         n=len(table), artifacts=[str(f)],
                         notes="D23-10 follow-up (lead, 2026-12-08): run-to-run identity of every network of the "
                               "TF25 look on the look device; CPU/GPU gap diagnosis.",
                         extra={**X.pre_review_extra(pin, pin_sha), "verdict": verdict,
                                "parity": {k: v for k, v in parity.items() if k.startswith("max_abs")},
                                "runs": {t: {"flags": m.get("flags"), "device": m.get("device"),
                                             "versions": m.get("versions")} for t, m in metas.items()}})
        run.metric("max_abs_AB", verdict["max_abs_AB"])
        log(f"verdict {json.dumps(verdict)}; row {row['id']}")
        log(f"parity: GPU refit vs registered {parity['max_abs_gpu_refit_vs_registered']}, "
            f"CPU refit vs D23-10 {parity['max_abs_cpu_refit_vs_d23_10']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    i = sp.add_parser("infer")
    i.add_argument("--tag", required=True, help="A, B, C, D (GPU runs) or cpu")
    i.add_argument("--mode", default="default", choices=["default", "deterministic"])
    c = sp.add_parser("compare")
    c.add_argument("--tags", nargs=2, default=["A", "B"])
    a = ap.parse_args(argv)
    stamp.require_stamp(f"lite_r3dec determinism {a.cmd} (validation blocks only)")
    pin, pin_sha = X.current_codepin()
    X.verify_codepin(pin)
    {"infer": cmd_infer, "compare": cmd_compare}[a.cmd](a, pin, pin_sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
