# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""INT8 carrier of the selected TF25 configuration (entry 23 §23.4 "Carrier and budgets", §23.8; DS-09).

    nice -n 10 python -B scripts/train/lite_r3dec_carrier.py --arm r3dec_cf        # CPU only; validation rows only

**Rulings applied** (`lite_arch_v2_lead_rulings.md` l.743, bound word for word):
- The INT8 carrier is `scope="image"`: INT8 image branch, with FP32 context, pooling, heads and anchor sum. Every
  write-up says "mixed precision", never "fully INT8".
- `scope="graph"` is also exported, and its metrics are reported descriptively.
- **Export parity** uses the three conditions of `lite_arch_v2_code_readings_export_20261110.md` §4. The thresholds
  are fixed and are never loosened after a failure:
  1. ONNX FP32 against the training code (`export.torch_predict`, CPU float32) on every national-validation row and
     every `val_p2` row: max |Δ log10 μ| < 1e-4.
  2. The anchor file against LightGBM on the same float32 features: max |Δ| < 1e-4 log10.
  3. The INT8 file returns a finite μ and σ on every one of those rows.
- **Reported, not pass conditions:**
  - the INT8-against-FP32 metric difference on validation;
  - the count above 1e-4, and the maximum, of the float64-against-float32 anchor difference.
- **Budgets** (§23.4), on the whole pipeline:
  - ≤ 3 M parameters: the exported network plus the anchor file's `n_numbers`;
  - INT8 ≤ 4 MB: the INT8 network file plus the anchor file;
  - ≤ 100 ms per 512² tile: the INT8 network on 1 thread, plus the feature code (`tile_inputs`, `feature_table`) and
    the anchor trees, as desktop-proxy medians.

**Selection.** Only `r3dec_cf` is supported: seed 0 of the frozen `context_free` checkpoints, with the S6 anchor
file. Its anchor is one exportable GBM set. The S8 nested anchor of `r3dec_cf_mt` is a mean of five refitted models
and has no single anchor file. Entry 23 §23.9 selects `r3dec_cf` by the tie rule (see the FREEZE candidate).

**Calibration.**
- Tiles: the frozen 2 × 2 mosaics of training chips (`lite.export.calibration_tiles`, n = 32, size 512, seed 0).
- Each tile takes the anchor and GSD of one training row, drawn with `default_rng(0)`.

One registry row: `lite_r3dec/carrier`. Every artefact's sha256 is in the report.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"                         # lead CPU rule of 2026-12-07
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # CPU job

import argparse  # noqa: E402
import hashlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sentinel.models.lite import runner as R  # noqa: E402

R.cpu_threads(4)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.core.registry import log_result  # noqa: E402
from sentinel.models.lite import export as X1  # noqa: E402
from sentinel.models.lite import features as F  # noqa: E402
from sentinel.models.litev2 import anchor_export as AE  # noqa: E402
from sentinel.models.litev2 import anchor_store as AS  # noqa: E402
from sentinel.models.litev2 import export as EX  # noqa: E402
from sentinel.models.litev2 import fit as FT  # noqa: E402
from sentinel.models.litev2 import harness as H  # noqa: E402
from sentinel.models.litev2 import labels2b as L  # noqa: E402
from sentinel.models.litev2 import r3dec as X  # noqa: E402
from sentinel.models.litev2 import rows as RW  # noqa: E402
from sentinel.models.litev2 import stamp  # noqa: E402
from sentinel.models.litev2 import tabular as T  # noqa: E402

OUT = paths.run_dir("lite", "r3dec_carrier")
PARITY_TOL = 1e-4
BUDGET = {"params": 3e6, "int8_mb": 4.0, "latency_ms": 100.0}
ONNX_THREADS = 4


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def block_inputs(model, af, s6, block: str) -> tuple[dict, np.ndarray, np.ndarray, pd.DataFrame]:
    """Pipeline inputs of a validation block, with anchors from the anchor file (float32 features).

    Also returns the LightGBM anchors on float32 and on float64 features, for parity conditions 2 and the report."""
    ev = RW.eval_rows(block)
    fev = H.feature_store(ev, block, None)
    chips = RW.chips(ev, cache_name="v2val" if block == "national_val" else None)
    inp = EX.tile_inputs(chips, ev["gsd_m"].to_numpy(float))
    a_file = AE.predict_anchor(af, fev["X"])[list(L.TARGETS)].to_numpy(np.float32)
    X32 = fev["X"].astype(np.float32).astype(np.float64)
    a_lgb32 = T.predict_parity(s6, X32)[list(L.TARGETS)].to_numpy(np.float64)
    a_lgb64 = T.predict_parity(s6, fev["X"])[list(L.TARGETS)].to_numpy(np.float64)
    inp["anchor"] = a_file
    inp["sc"] = fev["sc"].to_numpy(np.float32)
    inp = {k: inp[k] for k in EX.input_names(model)}
    return inp, a_lgb32, a_lgb64, ev


def pipeline_latency(af, int8: Path, s6_cols: list, tile_feed: dict) -> dict:
    """Median ms of the feature code and the anchor trees for one 512² tile, plus the INT8 network (1 thread)."""
    rng = np.random.default_rng(0)
    tile = rng.integers(0, 256, (1, 4, 512, 512), dtype=np.uint8)
    feat_ms, tree_ms = [], []
    Xrow = pd.DataFrame([rng.normal(size=len(s6_cols))], columns=s6_cols)
    for _ in range(35):
        t0 = time.perf_counter()
        EX.tile_inputs(tile, [0.6])
        F.chip_features(tile, np.array([0.6]), np.full((1, 4), 60.0))
        feat_ms.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter()
        AE.predict_anchor(af, Xrow)
        tree_ms.append((time.perf_counter() - t0) * 1e3)
    net = EX.latency(int8, tile_feed, threads=1)
    f, t = float(np.median(feat_ms[5:])), float(np.median(tree_ms[5:]))
    return {"network_int8_1thr": net, "feature_code_median_ms": f, "anchor_trees_median_ms": t,
            "pipeline_median_ms": net["median_ms"] + f + t,
            "label": "desktop proxy (ONNX Runtime CPU EP and numpy on this host), not device latency"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=["r3dec_cf"])
    a = ap.parse_args(argv)
    stamp.require_stamp("lite_r3dec INT8 carrier export (validation rows only)")
    pin, pin_sha = X.current_codepin()
    X.verify_codepin(pin)
    if torch.cuda.is_available():
        raise SystemExit("CPU job: a GPU is visible")
    if any(OUT.glob("*.onnx")):
        raise SystemExit(f"{OUT} holds an export already; the carrier is exported once")
    cfg = FT.arm_config("context_free")
    ck = paths.run_dir("lite", "litev2_context_free") / "model_seed0.pt"
    d = torch.load(ck, map_location="cpu", weights_only=True)
    if d["cfg"]["arm"] != "context_free":
        raise SystemExit(f"{ck} is not a context_free checkpoint")
    model = FT.build_model(cfg)
    model.load_state_dict(d["state_dict"], strict=True)
    model = model.eval().cpu()
    s6, s6_sha = AS.load_model()
    with R.training_run("lite_r3dec/carrier", {"arm": a.arm, "seed": 0, "scope_carrier": "image",
                        "code_pin_sha256": pin_sha}, OUT) as run:
        log = lambda m: (print(m, flush=True), run.note(m))[0]  # noqa: E731
        t0 = time.time()
        f_anchor = OUT / "anchor_s6.bin"
        header = AE.export_anchor(s6, f_anchor)
        af = AE.load_anchor(f_anchor)
        f32 = EX.export_onnx(model, OUT / "r3dec_cf_seed0_fp32.onnx", size=512)
        tr = RW.train_rows()
        ftr = H.feature_store(tr, "train", None)
        chips_tr = RW.chips(tr, cache_name="v2train")
        tiles = X1.calibration_tiles(chips_tr, n=32, size=512, seed=0)
        pick = np.random.default_rng(0).choice(len(tr), 32, replace=False)
        a_tr = AE.predict_anchor(af, ftr["X"].iloc[pick])[list(L.TARGETS)].to_numpy(np.float32)
        feeds = EX.calibration_feeds(model, tiles, ftr["sc"].to_numpy(np.float32)[pick], a_tr,
                                     tr["gsd_m"].to_numpy(float)[pick])
        del chips_tr
        f8 = EX.quantise_int8(f32, OUT / "r3dec_cf_seed0_int8_image.onnx", list(feeds), scope="image")
        f8g = EX.quantise_int8(f32, OUT / "r3dec_cf_seed0_int8_graph.onnx", list(feeds), scope="graph")
        log(f"exported: {[p.name for p in (f_anchor, f32, f8, f8g)]} ({time.time() - t0:.0f} s)")
        parity, metrics = {}, {}
        for b in RW.EVAL_BLOCKS:
            inp, a32, a64, ev = block_inputs(model, af, s6, b)
            mu_t, _ = EX.torch_predict(model, inp)
            mu32, sd32 = EX.onnx_predict(f32, inp, threads=ONNX_THREADS)
            mu8, sd8 = EX.onnx_predict(f8, inp, threads=ONNX_THREADS)
            mu8g, sd8g = EX.onnx_predict(f8g, inp, threads=ONNX_THREADS)
            d_a32 = np.abs(inp["anchor"].astype(np.float64) - a32)
            d_a64 = np.abs(inp["anchor"].astype(np.float64) - a64)
            parity[b] = {"n_rows": int(len(ev)),
                         "c1_max_abs_onnx_fp32_vs_torch": float(np.max(np.abs(mu32 - mu_t))),
                         "c2_max_abs_anchor_file_vs_lgb_float32": float(np.nanmax(d_a32)),
                         "c3_int8_image_all_finite": bool(np.isfinite(mu8).all() and np.isfinite(sd8).all()),
                         "int8_graph_all_finite": bool(np.isfinite(mu8g).all() and np.isfinite(sd8g).all()),
                         "report_anchor_f64_vs_f32_count_gt_1e-4": int(np.sum(d_a64 > PARITY_TOL)),
                         "report_anchor_f64_vs_f32_max": float(np.nanmax(d_a64))}
            sc = {}
            for nm, mu in (("onnx_fp32", mu32), ("int8_image", mu8), ("int8_graph", mu8g), ("torch_fp32", mu_t)):
                sc[nm] = {t: v["value"] for t, v in H.score_block(b, ev, FT.prediction_dict(cfg, mu), None).items()}
            sc["delta_int8_image_minus_fp32"] = {t: sc["int8_image"][t] - sc["onnx_fp32"][t] for t in sc["onnx_fp32"]}
            sc["delta_int8_graph_minus_fp32"] = {t: sc["int8_graph"][t] - sc["onnx_fp32"][t] for t in sc["onnx_fp32"]}
            metrics[b] = sc
            log(f"{b}: parity {parity[b]}")
        p_c1 = all(v["c1_max_abs_onnx_fp32_vs_torch"] < PARITY_TOL for v in parity.values())
        p_c2 = all(v["c2_max_abs_anchor_file_vs_lgb_float32"] < PARITY_TOL for v in parity.values())
        p_c3 = all(v["c3_int8_image_all_finite"] for v in parity.values())
        params = EX.count_params(model)
        tile = EX.example_inputs(model, 512)
        feed = {k: v.numpy() for k, v in tile.items()}
        lat = pipeline_latency(af, f8, list(header.get("cols", T.parity_columns())), feed)
        size_mb = (f8.stat().st_size + f_anchor.stat().st_size) / 1e6
        n_params = params["exported"] + af.n_numbers
        budgets = {"params": n_params, "params_le_3M": bool(n_params <= BUDGET["params"]),
                   "int8_plus_anchor_mb": size_mb, "int8_le_4MB": bool(size_mb <= BUDGET["int8_mb"]),
                   "pipeline_latency_ms": lat["pipeline_median_ms"],
                   "latency_le_100ms": bool(lat["pipeline_median_ms"] <= BUDGET["latency_ms"])}
        rep = {"arm": a.arm, "seed": 0, "checkpoint": str(ck), "checkpoint_sha256": sha(ck),
               "anchor_model_sha256": s6_sha, "anchor_header": header, "macs_512": EX.count_macs(model, 512),
               "params": params, "anchor_n_numbers": af.n_numbers,
               "files": {p.name: sha(p) for p in (f_anchor, f32, f8, f8g)},
               "parity": parity, "parity_pass": {"c1": p_c1, "c2": p_c2, "c3": p_c3, "all": p_c1 and p_c2 and p_c3},
               "budgets": budgets, "latency": lat, "validation_metrics": metrics,
               "scope": {"carrier": "image (mixed precision)", "descriptive": "graph"},
               "calibration": {"tiles": "lite.export.calibration_tiles(train chips, n=32, size=512, seed=0)",
                               "row_pick": "default_rng(0).choice(len(train rows), 32, replace=False)"},
               "code_pin": Path(pin).name, "code_pin_sha256": pin_sha, "seconds": round(time.time() - t0)}
        f = OUT / "carrier_report.json"
        R.write_json(f, rep)
        ok = rep["parity_pass"]["all"] and all(budgets[k] for k in ("params_le_3M", "int8_le_4MB", "latency_le_100ms"))
        row = log_result(workstream=X.WS, experiment="lite_r3dec/carrier", model="r3dec_cf_seed0_int8_image",
                         metric="parity_and_budgets_pass", value=float(ok), split="val (national_val, val_p2)",
                         n=sum(v["n_rows"] for v in parity.values()), artifacts=[str(f), *[str(OUT / k) for k in rep["files"]]],
                         notes="INT8 carrier (scope image, mixed precision) of r3dec_cf seed 0 with the S6 anchor file: "
                               "export parity (three ruled conditions) and budgets; scope graph descriptive.",
                         extra={**X.pre_review_extra(pin, pin_sha), "parity_pass": rep["parity_pass"],
                                "budgets": budgets, "files": rep["files"],
                                "parity": parity, "validation_metrics": metrics})
        run.metric("parity_and_budgets_pass", float(ok))
        log(f"carrier: parity {rep['parity_pass']}, budgets {budgets}; row {row['id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
