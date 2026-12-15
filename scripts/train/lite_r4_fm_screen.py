# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""SENTINEL-Lite round 4, candidate C2 screen (plan ``docs/plans/round4/M7_round4_plan.md`` §4 C2, gate G1).
DEVELOPMENT ONLY, pre-review (P3-1): national-2b training rows and national validation rows; FRESH-S is never read.

    # GPU, through the lock helper (never GPU 2; <= 2 h):
    SENTINEL_GPUS=9 python -m sentinel.core.gpu --name lite_r4_fm_embed --min-free-mb 8000 -- \
        python -B scripts/train/lite_r4_fm_screen.py embed
    # CPU, nice 10, 4 threads:
    nice -n 10 python -B scripts/train/lite_r4_fm_screen.py score

**Encoder (pre-declared before any number).** Clay v1.5 (Apache-2.0 code and weights; NAIP 4-band in its
pretraining), the ViT-L encoder only (dim 1024, depth 24, patch 8, input 256), frozen, FP32 weights, autocast off.
Input: the full 256-px national chip (0.6 m), bands R, G, B, NIR normalised with Clay's NAIP mean/std, wavelengths
0.65/0.56/0.48/0.842 µm, gsd 0.6. **Time and lat/lon encodings are zeros**, so the image representation carries no
location or date (the context-free lesson of entry 20/22); location and season reach the GBM through the 98 parity
features exactly as for S5/S6/S8/S11.

**Two embedding forms, both reported (2 counted forms):** ``cls`` = the class token; ``centre`` = the mean of the
8 x 8 centre patch tokens (the 38 m around the site).

**Head:** the S11 form unchanged (``tabular.fit_predict_stacked``): the S6 model set on the 98 parity features + the
16 principal components of the embedding (PCA on training rows only), frozen ``GBM_PARAMS`` (n_jobs 4), seeds 0-2.

**Gate G1 (plan rev. 1 §8):** a form passes if its national-validation Secchi MdSA is at least 2.0 points below the best
of S5 36.511 (`41d666b6c7a0`), S8 36.664 (`e726543adc92`), P3b-1e-4 36.092 (`3e3ae4cdd305`) and the anchor alone
35.623 (`faa5627c287b`), i.e. <= 33.623.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.core.registry import log_result  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402
from sentinel.models.litev2 import r4 as R4  # noqa: E402

WS = "lite"
OUT = Path(os.environ.get("LITE_R4_ROOT", "/shared/data03/bcheng/lite_r4"))
CLAY_REPO = OUT / "clay" / "repo"
CLAY_CKPT = OUT / "clay" / "clay-v1.5.ckpt"
EMB = OUT / "emb"
FORMS = ("cls", "centre")
NAIP_MEAN = (110.16, 115.41, 98.15, 139.04)
NAIP_STD = (47.23, 39.82, 35.43, 49.86)
WAVES = (0.65, 0.56, 0.48, 0.842)
GSD = 0.6
COMPARATORS = {"S5_gbm_ctx": ("41d666b6c7a0", 36.511), "S8_gbm_parity_mt": ("e726543adc92", 36.664),
               "P3b_densenet_parity_lr1e-4": ("3e3ae4cdd305", 36.092),
               "S8nested_anchor_alone": ("faa5627c287b", 35.623)}       # lead ruling 01: the anchor is a comparator
GATE_MARGIN = 2.0
EXPERIMENT = "lite_r4/val_national"
PLAN = "docs/plans/round4/M7_round4_plan.md (rev. 1) §4 C2, §8 G1"


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def codepin() -> tuple[Path, str]:
    fs = sorted((paths.REPO_ROOT / "docs" / "preregistration").glob("lite_r4_codepin_*.json"))
    if not fs:
        raise SystemExit("no round-4 code pin: run scripts/train/lite_r4_codepin.py first (P3-1 step 1)")
    rec = json.loads(fs[-1].read_text())
    bad = [f for f, h in rec["files"].items() if R4.sha256_file(f if f.startswith("/") else paths.REPO_ROOT / f) != h]
    if bad:
        raise SystemExit(f"{len(bad)} file(s) differ from {fs[-1].name}: {bad[:5]}")
    return fs[-1], R4.sha256_file(fs[-1])


def dev_rows():
    from sentinel.models.litev2 import rows as RW

    tr = RW.train_rows().reset_index(drop=True)     # national-2b train ∪ train_p2, exactly the S11 training rows
    ev = RW.eval_rows("national_val").reset_index(drop=True)
    for r, w in ((tr, "national-2b train rows"), (ev, "national validation rows")):
        R4.assert_disjoint(r[["naip_chip_id", "site_id", "lat", "lon"]], w)
    return tr, ev


def clay_encoder(device):
    import torch

    sys.path.insert(0, str(CLAY_REPO))
    from claymodel.model import Encoder  # Apache-2.0, Clay-foundation/model (commit recorded in the run)

    enc = Encoder(mask_ratio=0.0, patch_size=8, shuffle=False, dim=1024, depth=24, heads=16, dim_head=64,
                  mlp_ratio=4)
    ck = torch.load(CLAY_CKPT, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck)
    pre = "model.encoder."
    sub = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
    if not sub:
        raise SystemExit(f"no '{pre}*' keys in the Clay checkpoint")
    enc.load_state_dict(sub, strict=True)
    return enc.eval().to(device)


def embed_chips(enc, chips: np.ndarray, device, batch: int = 16) -> dict:
    import torch

    mean = torch.tensor(NAIP_MEAN, device=device).view(1, 4, 1, 1)
    std = torch.tensor(NAIP_STD, device=device).view(1, 4, 1, 1)
    waves = torch.tensor(WAVES, device=device)
    gsd = torch.tensor(GSD, device=device)
    out = {f: [] for f in FORMS}
    with torch.no_grad():
        for i in range(0, len(chips), batch):
            x = torch.from_numpy(chips[i:i + batch]).to(device).float()
            b = x.shape[0]
            dc = {"pixels": (x - mean) / std, "time": torch.zeros(b, 4, device=device),
                  "latlon": torch.zeros(b, 4, device=device), "gsd": gsd, "waves": waves}
            enc_out = enc(dc)[0]                                     # [B, 1 + L, D]
            out["cls"].append(enc_out[:, 0].float().cpu().numpy())
            tok = enc_out[:, 1:].reshape(b, 32, 32, -1)[:, 12:20, 12:20].mean((1, 2))
            out["centre"].append(tok.float().cpu().numpy())
    return {f: np.concatenate(v) for f, v in out.items()}


def cmd_embed(_a) -> None:
    import subprocess

    import torch
    from sentinel.models.litev2 import rows as RW

    pin, pin_sha = codepin()
    if not torch.cuda.is_available() or len(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")) != 1:
        raise SystemExit("embed needs exactly one GPU from the lock helper")
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "2":
        raise SystemExit("GPU 2 is never used")
    EMB.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "-C", str(CLAY_REPO), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    cfg = {"encoder": "clay-v1.5 ViT-L encoder", "ckpt_sha256": R4.sha256_file(CLAY_CKPT), "clay_commit": commit,
           "forms": FORMS, "time_latlon": "zeros", "gsd": GSD, "code_pin_sha256": pin_sha, "amp": False}
    with TrainingRun(WS, "lite_r4/fm_embed", config=cfg, plan_ref=PLAN, artifacts_dir=str(EMB)) as run:
        dev = torch.device("cuda")
        t0 = time.time()
        enc = clay_encoder(dev)
        tr, ev = dev_rows()
        man = {"cfg": cfg, "blocks": {}}
        for name, rows, cache in (("train", tr, "v2train"), ("national_val", ev, "v2val")):
            chips = RW.chips(rows, cache_name=cache)
            E = embed_chips(enc, chips, dev)
            del chips
            for f, e in E.items():
                p = EMB / f"{name}_{f}.npy"
                np.save(p, e.astype(np.float32))
                man["blocks"].setdefault(name, {})[f] = {"file": str(p), "sha256": R4.sha256_file(p),
                                                          "shape": list(e.shape)}
            uid = EMB / f"{name}_uid.json"
            uid.write_text(json.dumps(rows["uid"].astype(str).tolist()))
            man["blocks"][name]["uid_sha256"] = R4.sha256_file(uid)
            log(f"{name}: {len(rows)} chips embedded ({time.time() - t0:.0f} s)")
            run.metric(f"n_{name}", len(rows))
        (EMB / "manifest.json").write_text(json.dumps(man, indent=1))
        run.metric("seconds", time.time() - t0)


def cmd_score(_a) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from sentinel.models.lite import baselines as B
    from sentinel.models.litev2 import harness as H
    from sentinel.models.litev2 import labels2b as L
    from sentinel.models.litev2 import rows as RW
    from sentinel.models.litev2 import tabular as T

    pin, pin_sha = codepin()
    B.GBM_PARAMS["n_jobs"] = 4
    man = json.loads((EMB / "manifest.json").read_text())
    for blk in man["blocks"].values():
        for f in FORMS:
            if R4.sha256_file(blk[f]["file"]) != blk[f]["sha256"]:
                raise SystemExit(f"embedding {blk[f]['file']} does not match its manifest")
    cfg = {"head": "S11 form (98 parity + 16 PCs), frozen GBM_PARAMS n_jobs 4, seeds 0-2", "forms": FORMS,
           "code_pin_sha256": pin_sha, "embed_manifest_sha256": R4.sha256_file(EMB / "manifest.json"),
           "gate": f"Secchi <= min(S5, S8, P3b, anchor alone) - {GATE_MARGIN}"}
    run_dir = OUT / "fm_screen"
    run_dir.mkdir(parents=True, exist_ok=True)
    with TrainingRun(WS, "lite_r4/fm_screen", config=cfg, plan_ref=PLAN, artifacts_dir=str(run_dir)) as run:
        tr, ev = dev_rows()
        for name, rows in (("train", tr), ("national_val", ev)):
            if json.loads((EMB / f"{name}_uid.json").read_text()) != rows["uid"].astype(str).tolist():
                raise SystemExit(f"{name}: row order differs from the embedding's")
        ftr = H.feature_store(tr, "train", None)
        fev = H.feature_store(ev, "national_val", None)
        best = min(v for _, v in COMPARATORS.values())
        summary = {"comparators": COMPARATORS, "bar": best - GATE_MARGIN, "forms": {}}
        for f in FORMS:
            Etr = np.load(EMB / f"train_{f}.npy")
            Eev = np.load(EMB / f"national_val_{f}.npy")
            pred, info = T.fit_predict_stacked(ftr["X"], tr[list(RW.Y_COLS)], Etr, fev["X"], Eev)
            pf = run_dir / f"pred_national_val_r4_clay_s11_{f}.parquet"
            H.save_predictions(pf, ev, pred, None)
            sc = H.score_block("national_val", ev, pred, None)
            ids = {}
            for t, s in sc.items():
                if not np.isfinite(s.get("value", np.nan)):
                    continue
                sec = {k: v for k, v in s.items() if k not in ("value", "ci_low", "ci_high")}
                ids[t] = log_result(
                    workstream=WS, experiment=EXPERIMENT, model=f"r4_clay_s11_{f}", metric=s["primary"],
                    value=s["value"], split="val", n=s["n"], ci_low=s["ci_low"], ci_high=s["ci_high"],
                    ci_method=f"cluster bootstrap over water bodies (B=2000, {s['n_groups']} groups)", target=t,
                    artifacts=[str(pf)],
                    notes="SENTINEL-Lite round 4 DEVELOPMENT (pre-review, P3-1): C2 screen, Clay v1.5 frozen "
                          f"embedding ({f}) in the S11 stacked-GBM form; national validation only",
                    extra={"secondary": sec, "pre_review": True, "code_pin": pin.name, "code_pin_sha256": pin_sha,
                           "form": f, "info": info, "label_version": L.VERSION, "plan": PLAN,
                           "embed_manifest_sha256": cfg["embed_manifest_sha256"]})["id"]
                run.metric(f"{f}/{t}", s["value"])
            secchi = float(sc["secchi"]["value"])
            summary["forms"][f] = {"scores": {t: s["value"] for t, s in sc.items()}, "rows": ids,
                                   "secchi_edge_vs_best": best - secchi, "passes_G1": bool(secchi <= best - GATE_MARGIN)}
            log(f"{f}: secchi {secchi:.3f} (bar {best - GATE_MARGIN:.3f}); "
                f"{({t: round(s['value'], 3) for t, s in sc.items()})}")
        passed = any(v["passes_G1"] for v in summary["forms"].values())
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
        row = log_result(workstream=WS, experiment="lite_r4/gate_g1", model="r4_clay_s11", metric="passes_G1",
                         value=float(passed), split="val", artifacts=[str(run_dir / "summary.json")],
                         notes=f"Gate G1 (plan §8): C2 screen passes if a form's national-val Secchi MdSA <= "
                               f"min(S5, S8, P3b, anchor alone) - {GATE_MARGIN} = {best - GATE_MARGIN:.3f}; 2 forms counted",
                         extra={**summary, "pre_review": True, "code_pin": pin.name, "code_pin_sha256": pin_sha})
        log(f"G1 {'PASS' if passed else 'FAIL'}; row {row['id']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("embed").set_defaults(fn=cmd_embed)
    sub.add_parser("score").set_defaults(fn=cmd_score)
    a = ap.parse_args()
    a.fn(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
