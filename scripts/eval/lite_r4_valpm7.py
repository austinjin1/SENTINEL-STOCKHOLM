# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""SENTINEL-Lite round 4: development scoring on VAL-PM7 (entry 24 draft §24.3, §24.4 B4, §24.7 G3).
DEVELOPMENT ONLY. FRESH-S is never loaded; every VAL-PM7 row passes ``r4.assert_disjoint`` (lock 03).

    # GPU, through the lock helper (never GPU 2; <= 2 h):
    SENTINEL_GPUS=9 python -m sentinel.core.gpu --name lite_r4_valpm7 --min-free-mb 8000 -- \
        python -B scripts/eval/lite_r4_valpm7.py dev-predict
    # after the lead's stamp of entry 24 only:
    python -B scripts/eval/lite_r4_valpm7.py dev-score --stamp-row <row id>

``dev-predict`` drives the PINNED TF25 look prediction functions unchanged (``scripts/eval/lite_tf25_look.py``:
``frozen_scripts``, ``base_inputs``, ``refit_pass``, ``predict_rows``): every comparator is refitted from frozen code on
the pinned training rows and predicts VAL-PM7 in the same calls as national validation; the networks (`r3dec_cf`,
`r3dec_cf_mt`, slot 7, the four DenseNets) and the INT8 carrier predict from their pinned checkpoints. Prediction
files go to /shared/data03/bcheng/lite_r4/valpm7_pred (uid + p_/s_ columns, never a label).

``dev-score`` (G3 for C0 / `r3dec_cf_mt`, and the B4 power figure, §24.4 and §24.7 of the STAMPED entry 24, stamp row
a3d966ccd489) runs only with that exact stamp row (lead id, metric round4_entry24_amendment_stamp) and only on a
prediction pass whose reproduction check passed. B4 logs the realised E[1/n] of every draw beside FRESH-S's 0.715.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"                                       # lead CPU rule: 4 threads per process

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.core.registry import log_result  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402
from sentinel.models.litev2 import r4 as R4  # noqa: E402

WS = "lite"
OUT = Path("/shared/data03/bcheng/lite_r4/valpm7_pred")
ROLE = "valpm7"
PLAN = "docs/preregistration/lite_round4_amendment.md §24.3-24.4 (draft); lead message 2026-12-15"


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def look_module():
    """The pinned TF25 look script, imported unchanged. Its import-time environment rule would hide the GPU for any
    sub-command other than its own; the caller's CUDA_VISIBLE_DEVICES and the 4-thread rule are restored after."""
    keep = {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                           "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
    spec = importlib.util.spec_from_file_location("lite_tf25_look_pinned",
                                                  paths.REPO_ROOT / "scripts" / "eval" / "lite_tf25_look.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for k, v in keep.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    return mod


def codepin() -> tuple[Path, str]:
    fs = sorted(R4.PREREG.glob("lite_r4_codepin_*.json"))
    rec = json.loads(fs[-1].read_text())
    bad = [f for f, h in rec["files"].items()
           if R4.sha256_file(f if f.startswith("/") else paths.REPO_ROOT / f) != h]
    if bad:
        raise SystemExit(f"{len(bad)} file(s) differ from {fs[-1].name}: {bad[:5]}")
    if "scripts/eval/lite_r4_valpm7.py" not in rec["files"]:
        raise SystemExit(f"{fs[-1].name} does not pin this script: register a new code pin first")
    return fs[-1], R4.sha256_file(fs[-1])


def valpm7_rows() -> pd.DataFrame:
    """VAL-PM7 rows in the v2 frame. The label table is read through a pyarrow row filter on the VAL-PM7 chip ids, so
    no other row is returned. (Arrow may decode whole row groups internally; their other rows are discarded inside the
    scanner and never reach Python.) The file is checked by its sha256 against lock 03's record (see the code
    comment). After the read, the frozen ``view='v2'`` rule is applied: a row needs at least one label or censored
    value. ``water_body`` = ``national2b_wb`` (the unit of lock 03)."""
    import pyarrow.parquet as pq

    from sentinel.models.litev2 import labels2b as L2
    from sentinel.models.litev2 import rows as RW

    split = json.loads(R4.SPLIT_FILE.read_text())
    dev = R4.load_dev_analogue()
    ids = sorted(dev["naip_chip_id"].astype(str))
    lab = pq.read_table(R4.labels_path(), filters=[("naip_chip_id", "in", ids)]).to_pandas()
    if len(lab) != len(ids) or set(lab["naip_chip_id"].astype(str)) != set(ids):
        raise SystemExit("VAL-PM7 rows do not match the locked dev analogue")
    # integrity: the file's sha256 must equal the one recorded in lock 03 (and pinned in the code pin). The split's
    # content hash ``labels_sha256`` is not recomputed here: it hashes every row's label columns and would materialise
    # FRESH-S label values in this process. Lock 03 was built from the file with this sha256 and that split.
    lock_rec = R4.load_lock()["rec"]
    if R4.sha256_file(R4.labels_path()) != lock_rec["inputs_sha256"]["labels_national2b.parquet"]:
        raise SystemExit("labels_national2b.parquet differs from the file lock 03 was built from")
    if R4.sha256_file(R4.SPLIT_FILE) != lock_rec["inputs_sha256"]["lite_split_national2b.json"] \
            or not split.get("labels_sha256"):
        raise SystemExit("lite_split_national2b.json differs from the split lock 03 was built from")
    any_lab = lab[list(L2.Y_COLS)].notna().any(axis=1) | (lab[list(L2.CENS_COLS)] != 0).any(axis=1)
    lab = lab[any_lab].copy()
    lab["naip_chip_id"] = lab["naip_chip_id"].astype(str)
    lab["role"] = ROLE
    lab["uid"] = lab["naip_chip_id"]
    lab["track"] = "national"
    lab["water_body"] = lab["national2b_wb"]
    lab["dt_label_days"] = (pd.to_datetime(lab["sample_date"]) - pd.to_datetime(lab["naip_date"])).dt.days.astype(float)
    rows = RW._finish(lab)
    R4.assert_disjoint(rows[["naip_chip_id", "site_id", "lat", "lon"]], "VAL-PM7 rows")
    return rows


def cmd_predict(a) -> None:
    import torch

    pin, pin_sha = codepin()
    if not torch.cuda.is_available() or len(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")) != 1 \
            or os.environ.get("CUDA_VISIBLE_DEVICES") == "2":
        raise SystemExit("dev-predict needs exactly one GPU (never GPU 2) from the lock helper")
    LOOK = look_module()
    from sentinel.models.lite import data as D
    from sentinel.models.litev2 import harness as H

    out = OUT / pin.stem                       # one prediction directory per code pin; earlier passes are kept
    if out.exists() and any(out.glob("*.parquet")):
        raise SystemExit(f"{out} already holds predictions; a pass is never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"code_pin_sha256": pin_sha, "supersedes": a.supersedes, "rows": "VAL-PM7 (dev_valpm7_03)", "device": "cuda",
           "threads": "4 (look: 6)"}
    with TrainingRun(WS, "lite_r4/valpm7_predict", config=cfg, plan_ref=PLAN, artifacts_dir=str(out)) as run:
        t0 = time.time()
        rows = valpm7_rows()
        chips = np.asarray(D.load_chips(rows["naip_chip_id"].tolist()))
        feats = H.feature_store(rows, "valpm7_03", chips)
        LOOK.memoize_lightgbm()      # as the look's cmd_predict (D23-18): one fit per LightGBM model, reused post-claim
        fs = LOOK.frozen_scripts()
        os.environ["OMP_NUM_THREADS"] = "4"
        torch.set_num_threads(4)
        base = LOOK.base_inputs(fs)
        pre = LOOK.refit_pass(fs, base, log=log)
        log(f"pre refit done ({time.time() - t0:.0f} s)")
        from sentinel.core.registry import read_registry

        rep = LOOK.reproduction(base, pre, read_registry())        # stamp condition 1: as the look, refuse on failure
        log(f"reproduction check: pass={rep['check']['pass']} problems={rep['check']['problems'][:3]}")
        if not rep["check"]["pass"]:
            raise SystemExit(f"refits do not reproduce their registered validation rows: {rep['check']['problems'][:5]}")
        info = LOOK.predict_rows(fs, base, pre, rows, chips, feats, out, "cuda", log)
        files = sorted(out.glob("*.parquet"))
        man = {f.name: R4.sha256_file(f) for f in files}
        (out / "SHA256SUMS.json").write_text(json.dumps(man, indent=1))
        row = log_result(workstream=WS, experiment="lite_r4/valpm7_predict", model="valpm7_prediction_pass",
                         metric="n_prediction_files", value=float(len(files)), n=int(len(rows)),
                         split="VAL-PM7 (development; dev_valpm7_03)", artifacts=[str(out / "SHA256SUMS.json")],
                         supersedes=a.supersedes,
                         notes="Round-4 development prediction pass on VAL-PM7 with the pinned TF25 look functions; "
                               "no score is computed here (G3/B4 wait for the stamp of entry 24)",
                         extra={**{k: v for k, v in info.items() if k != "post_claim"},
                                "reproduction_check": rep["check"], "s8_nested_exact": rep["s8_nested"],
                                "post_claim_check":
                                info.get("post_claim"), "code_pin": pin.name, "code_pin_sha256": pin_sha,
                                "pre_review": True, "seconds": round(time.time() - t0),
                                "threads": "4 (look: 6; lead CPU rule overrides the look's GPU-stage 6)"})
        run.metric("n_files", len(files))
        log(json.dumps({"row": row["id"], "files": len(files), "seconds": round(time.time() - t0)}))


STAMP_ROW = "a3d966ccd489"                       # lead stamp of entry 24 (2026-12-15)
LOG_LO, LOG_HI = float(np.log10(0.05)), float(np.log10(30.0))      # §24.4: clip every prediction to [0.05, 30] m
FRESH_CPU = {1: 178, 2: 72, 3: 37, 4: 18, 5: 8, 6: 5, 7: 2, 8: 5, 9: 1, 10: 1, 12: 1}   # lock 03 (§24.4 B4)
FRESH_UNITS, VALPM7_UNITS = 328, 187
CARRIER = "r3dec_cf_int8_seed0"
FIXED = ("P3b_densenet_parity_lr1e-4", "S5_gbm_ctx")                 # Holm-2 pair (§24.4)
FAMILY = ("P1_kloiber_linear", "P1_kloiber_log", "P1_kloiber_log_water", "P2a_cyfi", "P2b_cyfi_parity",
          "P3a_densenet_lr1e-4", "P3a_densenet_lr3e-4", "P3b_densenet_parity_lr1e-4", "P3b_densenet_parity_lr3e-4",
          "S1_train_median", "S2_loc_knn", "S3_loc_season_gbm", "S4_gbm_rgbn", "S5_gbm_ctx", "S6_gbm_parity",
          "S7_gbm_parity_unit", "S8_gbm_parity_mt", "S9_gbm_parity_aft", "S11_gbm_stacked", "S6_anchor", "S12")
G3_COMPARATORS = ("P3b_densenet_parity_lr1e-4", "S5_gbm_ctx", "S8_gbm_parity_mt", "S8nested_anchor", "S12")
G3_NATIONAL = {"P3b_densenet_parity_lr1e-4": ("3e3ae4cdd305", "3-seed ensemble (no per-seed row registered)"),
               "S5_gbm_ctx": ("41d666b6c7a0", "GBM, 3-seed bagged"), "S8_gbm_parity_mt": ("e726543adc92", "GBM"),
               "S8nested_anchor": ("faa5627c287b", "anchor alone")}
ARM_SEEDS_NATIONAL = {"r3dec_cf": ("a5ccf0cf25e7", "0b6103b4e0b1", "5836f9a42465"),
                      "r3dec_cf_mt": ("8f2251c7d545", "6361755666d9", "7e626182e2f8")}
G3_MARGIN = 2.0


def require_stamp(row_id: str) -> dict:
    """Stamp condition 5: the exact row id, written by the lead, metric round4_entry24_amendment_stamp."""
    from sentinel.core.registry import read_registry

    hit = [r for r in read_registry() if r.get("id") == row_id]
    ok = (row_id == STAMP_ROW and len(hit) == 1 and hit[0].get("workstream") == "lite"
          and hit[0].get("metric") == "round4_entry24_amendment_stamp"
          and (hit[0].get("extra") or {}).get("written_by") == "lead")
    if not ok:
        raise SystemExit(f"{row_id!r} is not the lead's stamp of entry 24 ({STAMP_ROW}); G3/B4 refused")
    return hit[0]


def load_pass(row_id: str) -> tuple[Path, dict]:
    from sentinel.core.registry import read_registry

    hit = [r for r in read_registry() if r.get("id") == row_id and r.get("experiment") == "lite_r4/valpm7_predict"]
    if len(hit) != 1 or not (hit[0].get("extra") or {}).get("reproduction_check", {}).get("pass"):
        raise SystemExit(f"{row_id}: not a VAL-PM7 prediction pass with a passing reproduction check")
    d = Path(hit[0]["artifacts"][0]).parent
    man = json.loads((d / "SHA256SUMS.json").read_text())
    bad = [f for f, h in man.items() if R4.sha256_file(d / f) != h]
    if bad:
        raise SystemExit(f"prediction files differ from SHA256SUMS: {bad[:5]}")
    return d, hit[0]


def clipped(d: Path, name: str, uid) -> np.ndarray:
    p = pd.read_parquet(d / f"{name}.parquet").set_index("uid").reindex(pd.Index(uid).astype(str))["p_secchi"]
    return np.clip(p.to_numpy(float), LOG_LO, LOG_HI)


def mdsa(y, p) -> float:
    ok = np.isfinite(y) & np.isfinite(p)
    return float(100.0 * (10 ** np.median(np.abs(p[ok] - y[ok])) - 1.0))


def cmd_score(a) -> None:
    from sentinel.core.registry import read_registry
    from sentinel.models.litev2 import tf25_stats as ST

    stamp = require_stamp(a.stamp_row)
    pin, pin_sha = codepin()
    d, prow = load_pass(a.pass_row)
    rows = valpm7_rows()
    y = rows["y_secchi"].to_numpy(float)
    wb = rows["water_body"].astype(str).to_numpy()
    dev = R4.load_dev_analogue().set_index("naip_chip_id")
    noval = ~dev.reindex(rows["naip_chip_id"].astype(str))["site_has_val_chip"].to_numpy(bool)
    avail = {f.stem for f in d.glob("*.parquet")}
    reg = {r["id"]: r for r in read_registry()}
    base_extra = {"pre_review": False, "stamp_row": stamp["id"], "code_pin": pin.name, "code_pin_sha256": pin_sha,
                  "prediction_pass_row": prow["id"], "clip_m": [0.05, 30.0], "label_values_read": "VAL-PM7 only"}
    out = {"g3": {}, "b4": {}}
    with TrainingRun(WS, "lite_r4/valpm7_score", config={"stamp_row": stamp["id"], "pass_row": prow["id"],
                                                         "code_pin_sha256": pin_sha}, plan_ref=PLAN,
                     artifacts_dir=str(d)) as run:
        # ---------------- G3 (§24.7): per-seed mean Secchi; national validation from registered rows, VAL-PM7 here
        for arm in ("r3dec_cf", "r3dec_cf_mt"):
            nat_seeds = [float(reg[i]["value"]) for i in ARM_SEEDS_NATIONAL[arm]]
            for subset, m in (("valpm7", np.ones(len(rows), bool)), ("valpm7_no_val_site", noval)):
                seeds = [mdsa(y[m], clipped(d, f"{arm}_seed{s}", rows["uid"])[m]) for s in (0, 1, 2)]
                res = {"per_seed": seeds, "per_seed_mean": float(np.mean(seeds)), "comparators": {}}
                for c in G3_COMPARATORS:
                    if c not in avail:
                        res["comparators"][c] = {"status": "not yet available (S12 pending)"}
                        continue
                    cv = mdsa(y[m], clipped(d, c, rows["uid"])[m])
                    res["comparators"][c] = {"mdsa": cv, "edge": cv - res["per_seed_mean"],
                                             "every_seed_better": all(sv < cv for sv in seeds),
                                             "passes": bool(cv - res["per_seed_mean"] >= G3_MARGIN
                                                            and all(sv < cv for sv in seeds))}
                out["g3"][f"{arm}|{subset}"] = res
            nat = {"per_seed": nat_seeds, "per_seed_mean": float(np.mean(nat_seeds)), "comparators": {}}
            for c, (rid, note) in G3_NATIONAL.items():
                cv = float(reg[rid]["value"])
                nat["comparators"][c] = {"mdsa": cv, "row": rid, "note": note, "edge": cv - nat["per_seed_mean"],
                                         "every_seed_better": all(sv < cv for sv in nat_seeds),
                                         "passes": bool(cv - nat["per_seed_mean"] >= G3_MARGIN
                                                        and all(sv < cv for sv in nat_seeds))}
            nat["comparators"]["S12"] = {"status": "not yet available (S12 pending)"}
            out["g3"][f"{arm}|national_val"] = nat
            avail_pass = [v["passes"] for k in (f"{arm}|national_val", f"{arm}|valpm7")
                          for v in out["g3"][k]["comparators"].values() if "passes" in v]
            g3 = bool(avail_pass) and all(avail_pass)
            r = log_result(workstream=WS, experiment="lite_r4/gate_g3", model=arm, metric="passes_G3_available",
                           value=float(g3), split="national val + VAL-PM7 (development)", target="secchi",
                           artifacts=[str(d / "SHA256SUMS.json")],
                           notes="Gate G3 (§24.7) on the comparators available now; S12 and parity twins pending; "
                                 "a fail on any available comparator is final for this arm",
                           extra={**base_extra, "national_val": out["g3"][f"{arm}|national_val"],
                                  "valpm7": out["g3"][f"{arm}|valpm7"],
                                  "valpm7_no_val_site": out["g3"][f"{arm}|valpm7_no_val_site"]})
            out["g3"][f"{arm}|row"] = r["id"]
            log(f"G3 {arm}: {g3} row {r['id']}")
        # ---------------- B4 (§24.4): realised A2 SE of the carrier against every comparator, chip-matched draws
        units = pd.Series(np.arange(len(rows))).groupby(wb).apply(list)
        sizes = np.array(list(FRESH_CPU.keys()))
        probs = np.array(list(FRESH_CPU.values()), float) / sum(FRESH_CPU.values())
        pc = clipped(d, CARRIER, rows["uid"])
        draws, einv = [], []
        for r_ in range(20):
            rs = np.random.default_rng(20261215 + r_)
            pick = []
            ns = []
            for u, idx in units.items():
                n = min(int(rs.choice(sizes, p=probs)), len(idx))
                ns.append(n)
                pick += list(rs.choice(idx, size=n, replace=False))
            draws.append(np.array(sorted(pick)))
            einv.append(float(np.mean(1.0 / np.array(ns))))
        res = {}
        for c in FAMILY:
            if c not in avail:
                res[c] = {"status": "not yet available (S12 pending)"}
                continue
            pb = clipped(d, c, rows["uid"])
            ses, diffs = [], []
            for r_, ix in enumerate(draws):
                ma, mb = ST.unit_mdsa(y[ix], pc[ix], wb[ix]), ST.unit_mdsa(y[ix], pb[ix], wb[ix])
                dd = (ma - mb.reindex(ma.index)).to_numpy(float)
                dd = dd[np.isfinite(dd)]
                rs = np.random.default_rng(r_)
                boots = dd[rs.integers(0, dd.size, size=(10_000, dd.size))].mean(axis=1)
                ses.append(float(boots.std(ddof=1)))
                diffs.append(float(dd.mean()))
            se = float(np.mean(ses)) * float(np.sqrt(VALPM7_UNITS / FRESH_UNITS))
            res[c] = {"se_valpm7_mean": float(np.mean(ses)), "se_scaled_to_fresh": se,
                      "mde": (1.960 + 0.842) * se, "a2_diff_mean_over_draws": float(np.mean(diffs))}
        mdes = {c: v["mde"] for c, v in res.items() if "mde" in v}
        binding_c = max(mdes, key=mdes.get)
        b4 = {"binding_mde": mdes[binding_c], "binding_comparator": binding_c, "n_available": len(mdes),
              "pending": [c for c in FAMILY if c not in mdes], "realised_E_inv_n": einv,
              "realised_E_inv_n_mean": float(np.mean(einv)), "fresh_s_E_inv_n": 0.715, "per_comparator": res,
              "confirmatory_possible": bool(mdes[binding_c] <= 3.5)}
        r = log_result(workstream=WS, experiment="lite_r4/b4_power", model=CARRIER, metric="binding_mde",
                       value=float(b4["binding_mde"]), split="VAL-PM7 (development), scaled to FRESH-S units",
                       target="secchi", artifacts=[str(d / "SHA256SUMS.json")],
                       notes="B4 (§24.4): realised paired A2 SE over 20 chip-matched draws, z 1.960, max over the "
                             "available comparators; S12 pending. Above 3.5 means FRESH-S is descriptive.",
                       extra={**base_extra, **b4})
        out["b4"] = {**b4, "row": r["id"]}
        log(f"B4 binding MDE {b4['binding_mde']:.3f} ({binding_c}); E[1/n] {np.mean(einv):.3f}; row {r['id']}")
        run.metric("b4_binding_mde", b4["binding_mde"])
        (d / "dev_score.json").write_text(json.dumps(out, indent=1, default=str))


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dev-predict")
    p.add_argument("--supersedes", default=None, help="registry id of the prediction pass this one replaces")
    p.set_defaults(fn=cmd_predict)
    s = sub.add_parser("dev-score")
    s.add_argument("--stamp-row", required=True)
    s.add_argument("--pass-row", required=True, help="the VAL-PM7 prediction pass to score (pin 06 or later)")
    s.set_defaults(fn=cmd_score)
    a = ap.parse_args()
    a.fn(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
