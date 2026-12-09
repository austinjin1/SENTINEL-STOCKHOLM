# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The TF25 single look of SENTINEL-Lite. Entry 23 §23.8; lead rulings of 2026-12-08 (TF25 spent in project Round 3,
descriptively; no TabPFN anywhere, row `e84863dd805e`; F5 exclusion); fixes of the look-path review of 2026-12-08.

    nice -n 10 python -B scripts/eval/lite_tf25_look.py labelfree          # CPU: label-free checks (F3), registered
    G="python -m sentinel.core.gpu --min-free-mb 9000"
    SENTINEL_GPUS=9 $G --name tf25_rehearse -- python -B scripts/eval/lite_tf25_look.py rehearse-predict  # val_p2
    nice -n 10 python -B scripts/eval/lite_tf25_look.py rehearse-score     # CPU, val_p2; no registry rows but one
    nice -n 10 python -B scripts/eval/lite_tf25_look.py candidate          # CPU: FREEZE candidate + registry row
    nice -n 10 python -B scripts/eval/lite_tf25_look.py freeze --expect-candidate <sha256> --review "<text>"
    SENTINEL_GPUS=9 $G --name lite_tf25_look -- python -B scripts/eval/lite_tf25_look.py predict   # THE LOOK
    nice -n 10 python -B scripts/eval/lite_tf25_look.py score              # after the seal

The lead writes the authorisation with `scripts/lead/stamp_prereg.py` (experiment
`lite_r3dec/tf25_look_authorisation`, the FREEZE file as `--file`, `--written-by lead`). M7 has no subcommand that
writes it (F10).

**What the look predicts.** Entry 23 selects it; the no-TabPFN ruling removes S10 and X8:
- **Counted arms (cap 2):** `r3dec_cf` and `r3dec_cf_mt`, seeds 0–2 and the 3-seed ensemble.
- **Carrier (DS-09):** INT8 seed 0 of the selected `r3dec_cf`, `scope="image"`. `scope="graph"` is descriptive.
- **Ablations:** S6 and the S8 nested anchor alone; slot 7 `anchor_lite`.
- **Attribution control:** S11.
- **Comparators:**
  - S1–S9, every P1 form, P2a and P2b (`tabular_group`);
  - the four DenseNet runs, seeds 0–2 and the ensembles.
  - **No S10 and no X8**: X8 contains TabPFN, so the ensemble is credited against nothing.
- **Fixed comparators** (§23.7(a); rev1 N-2 replaces S10 by the strongest non-TabPFN simple baseline): Secchi S5 and
  P3b-1e-4; turbidity S8 and P3a-3e-4; TSS S8 and P3b-1e-4. The carrier's Holm family has 6 tests.
  - Secchi's report carries rev1's N-3 sentence.

**Refits (§23.7).** They run twice.
- **Before the claim:** on the pinned training rows, predicting the validation blocks. They must reproduce the
  registered validation values (required cells within 0.01; S8 nested exact). Otherwise nothing is claimed.
- **After the claim:** the same deterministic fits predict the validation blocks and TF25 together. The validation
  predictions must be bit-identical to the first run.

**Threads.** The `predict` and `rehearse-predict` processes run at 6 threads, the original configuration of the
refits (lead approval of 2026-12-08, as L3). GPU inference does not depend on CPU threads. Everything else uses 4.
"""

from __future__ import annotations

import argparse
import os
import sys

_CMD = sys.argv[1] if len(sys.argv) > 1 else ""
_GPU_CMDS = ("predict", "rehearse-predict")
_THREADS = "6" if _CMD in _GPU_CMDS else "4"
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = _THREADS
if _CMD not in _GPU_CMDS:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import hashlib  # noqa: E402
import importlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sentinel.models.lite import runner as R  # noqa: E402

R.cpu_threads(int(_THREADS))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.core.registry import log_result, read_registry  # noqa: E402
from sentinel.models.lite import evaluate as E  # noqa: E402
from sentinel.models.litev2 import anchor_export as AE  # noqa: E402
from sentinel.models.litev2 import anchor_store as AS  # noqa: E402
from sentinel.models.litev2 import export as EX  # noqa: E402
from sentinel.models.litev2 import fit as FT  # noqa: E402
from sentinel.models.litev2 import harness as H  # noqa: E402
from sentinel.models.litev2 import labels2b as L  # noqa: E402
from sentinel.models.litev2 import launch as LA  # noqa: E402
from sentinel.models.litev2 import nets as NN  # noqa: E402
from sentinel.models.litev2 import r3dec as X  # noqa: E402
from sentinel.models.litev2 import rows as RW  # noqa: E402
from sentinel.models.litev2 import stamp  # noqa: E402
from sentinel.models.litev2 import tabular as T  # noqa: E402
from sentinel.models.litev2 import tf25 as TF  # noqa: E402
from sentinel.models.litev2 import tf25_look as TL  # noqa: E402
from sentinel.models.litev2 import tf25_stats as ST  # noqa: E402

SEEDS = (0, 1, 2)
DENSENETS = tuple((arm, lr) for arm in ("P3a_densenet", "P3b_densenet_parity") for lr in H.DENSENET_LRS)
S11_INIT = "natstudent_mnv4s_raw_crop256_kd03_national2b_20261111-130652"
CARRIER_DIR = paths.run_dir("lite", "r3dec_carrier")
REHEARSAL_DIR = paths.run_dir("lite", "tf25_look_rehearsal_v3")
N_BOOT_COMPARE, N_BOOT_SCORE = 10_000, 2_000
CHIP_COLS = ["uid", "naip_chip_id", "site_id", "naip_date", "water_body", "site_class"]
S9_REGISTERED = ("secchi", "tss", "chla")
DETERMINISM_ROW, CARRIER_ROW = "6557dacf50df", "49b1225c9eff"
NO_TABPFN_ROW, NO_TABPFN_REV1_ROW = "e84863dd805e", "646092e919b2"
RUNTIME_MODULES = ("sentinel.core.runlog", "sentinel.core.registry", "sentinel.core.gpu", "sentinel.core.paths",
                   "sentinel.models.lite.export", "sentinel.models.lite.features", "sentinel.models.lite.evaluate",
                   "sentinel.models.lite.data", "sentinel.data.chips", "sentinel.data.wqp_v2", "sentinel.data.matchups",
                   "sentinel.models.orbit.wqp_surface", "sentinel.eval.bootstrap", "sentinel.eval.metrics",
                   "sentinel.models.litev2.tf25_labels", "sentinel.models.litev2.tf25_precheck",
                   "sentinel.models.litev2.tf25_stats", "sentinel.models.litev2.tf25_look",
                   "sentinel.models.litev2.anchor_export", "sentinel.models.litev2.export",
                   # loaded lazily by the row loaders' reserved-site guards (found by the F8 rehearsal-closure check)
                   "sentinel.data.sonde_splits", "sentinel.models.lite.guard", "sentinel.models.lite.splits",
                   "sentinel.models.sonde", "sentinel.models.sonde.guard")
SCRIPTS = ("scripts/eval/lite_tf25_look.py", "scripts/train/litev2_train.py", "scripts/train/litev2_comparators.py",
           "scripts/train/lite_r3dec_train.py", "scripts/data/lite_tf25_reserved_exclusion.py",
           "tests/test_lite_tf25_look.py", "tests/test_lite_tf25_look_flow.py", "tests/test_lite_tf25_labels.py")


def _module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, paths.REPO_ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def frozen_scripts() -> SimpleNamespace:
    """The frozen / pinned scripts whose functions the look calls, imported unchanged."""
    ns = SimpleNamespace(LT=_module("litev2_train_frozen", "scripts/train/litev2_train.py"),
                         C=_module("litev2_comparators_frozen", "scripts/train/litev2_comparators.py"),
                         RT=_module("lite_r3dec_train_pinned", "scripts/train/lite_r3dec_train.py"))
    R.cpu_threads(int(_THREADS))
    torch.set_num_threads(int(_THREADS))
    return ns


def sha(p) -> str:
    return TL.sha_file(p)


def write_pred(name: str, uid, preds: dict, sigmas: dict | None, out: Path) -> Path:
    """One prediction file per model: uid, p_<target> (log10) and s_<target>. Never a label column."""
    df = pd.DataFrame({"uid": np.asarray(uid).astype(str)})
    for t, p in preds.items():
        df[f"p_{t}"] = np.asarray(p, float)
    for t, s in (sigmas or {}).items():
        df[f"s_{t}"] = np.asarray(s, float)
    f = out / f"{name}.parquet"
    df.to_parquet(f, index=False)
    return f


def no_tabpfn() -> None:
    """The no-TabPFN ruling (row e84863dd805e): TabPFN is never imported in the look's processes."""
    bad = sorted(m for m in sys.modules if m.split(".")[0] == "tabpfn" or m.endswith("tabpfn_model"))
    if bad:
        raise TL.LookError(f"TabPFN was imported in the look process: {bad[:3]}")


def training_teacher(tr: pd.DataFrame):
    """The cached teacher table, for TRAINING rows only (S8 needs it); never a look or validation row (F17)."""
    if set(tr["role"]) - {"train", "train_p2"}:
        raise TL.LookError("a teacher read was asked for non-training rows")
    return H.teacher_table(tr)


# --------------------------------------------------------------------------- one fit per model (pin 21)
# LightGBM picks col-wise or row-wise histograms by TIMING both, so two fits of the same model can differ in the last
# bits under load (seen once in the pin-20 rehearsal: S7 Secchi on national_val). Within the look's process every
# LightGBM fit is therefore made once: a second fit with the same parameters and data returns the first fitted model.
# The models the pre-claim reproduction validates are then exactly the models that predict TF25.
_LGB_CACHE: dict = {}


def _lgb_key(est, X, y, args, kwargs) -> str | None:
    try:
        h = hashlib.sha256()
        h.update(json.dumps(est.get_params(), sort_keys=True, default=str).encode())
        if hasattr(X, "columns"):
            h.update(json.dumps([str(c) for c in X.columns]).encode())
        xa = np.ascontiguousarray(np.asarray(X, dtype=float))
        ya = np.ascontiguousarray(np.asarray(y, dtype=float))
        h.update(repr((xa.shape, ya.shape)).encode())
        h.update(xa.tobytes())
        h.update(ya.tobytes())
        h.update(repr((args, sorted(kwargs.items()))).encode())
        return h.hexdigest()
    except Exception:  # noqa: BLE001 — anything unusual is simply not cached
        return None


def memoize_lightgbm() -> dict:
    """Patch ``lightgbm.LGBMRegressor.fit`` in this process: one fit per (parameters, data). Returns the cache."""
    import lightgbm as lgb

    if getattr(lgb.LGBMRegressor.fit, "_tf25_memo", False):
        return _LGB_CACHE
    orig = lgb.LGBMRegressor.fit

    def fit(self, X, y, *args, **kwargs):
        k = _lgb_key(self, X, y, args, kwargs)
        if k is not None and k in _LGB_CACHE:
            self.__dict__.update(_LGB_CACHE[k].__dict__)
            return self
        out = orig(self, X, y, *args, **kwargs)
        if k is not None:
            _LGB_CACHE[k] = self
        return out

    fit._tf25_memo = True
    lgb.LGBMRegressor.fit = fit
    return _LGB_CACHE


# --------------------------------------------------------------------------- refits (§23.7)
def registered_validation(model: str, registry: list) -> dict:
    inv = {v: k for k, v in H.EXPERIMENT.items()}
    out = {}
    for r in registry:
        if r.get("experiment") in inv and r.get("model") == f"litev2_{model}":
            out.setdefault((inv[r["experiment"]], r.get("target")), []).append(
                (r["timestamp"], float(r["value"]), r["id"]))
    return {k: sorted(v)[-1][1:] for k, v in out.items()}


def _s11(fs, tr, ftr, Xev, emb_ev: dict, device: str | None, etens=None) -> dict:
    """S11, seed-matched as `stacked_group`; `emb_ev` holds the evaluation embeddings per seed (look rows appended
    after the claim with the leader on the look device)."""
    emb_dir = paths.run_dir("lite", f"litev2_embeddings/{S11_INIT}")
    preds = []
    for s in SEEDS:
        etr = pd.read_parquet(emb_dir / f"emb_train_seed{s}.parquet").set_index("uid").loc[tr["uid"]].to_numpy(float)
        e = emb_ev[s]
        if etens is not None:
            m = NN.AnchorLite()
            m.load_leader(fs.LT.leader_state(True, s))
            e = np.vstack([e, fs.LT._embed(m.to(device).eval(), etens, device)])
        p, _ = T.fit_predict_stacked(ftr["X"], tr[list(RW.Y_COLS)], etr, Xev, e, seeds=(s,))
        preds.append(p)
    return {t: np.mean([p[t] for p in preds], axis=0) for t in preds[0]}


def refit_pass(fs, base: dict, extra=None, log=print) -> dict:
    """The refits: S8 nested anchor, `tabular_group` and S11. `extra` (after the claim only) appends the look rows
    to the validation blocks in the same calls: {'rows', 'X', 'cyfi', 'sc', 'a_s6', 'etens', 'device'}."""
    tr, ftr, teacher, val, fval = base["tr"], base["ftr"], base["teacher"], base["val"], base["fval"]
    blocks = list(RW.EVAL_BLOCKS)
    xev = {b: fval[b]["X"] for b in blocks}
    if extra is not None:
        xev["look"] = extra["X"]
    nest = X.s8_nested(tr, ftr["X"], teacher, xev, log=log)
    ev_all = pd.concat([val[b] for b in blocks] + ([extra["rows"]] if extra is not None else []), ignore_index=True)
    X_all = pd.concat([fval[b]["X"] for b in blocks] + ([extra["X"]] if extra is not None else []), ignore_index=True)
    fev = {"X": X_all,
           "cyfi": pd.concat([fval[b]["cyfi"] for b in blocks] + ([extra["cyfi"]] if extra is not None else []),
                             ignore_index=True),
           "sc": pd.concat([fval[b]["sc"] for b in blocks] + ([extra["sc"]] if extra is not None else []),
                           ignore_index=True)}
    a_val = [AS.load_table(b, val[b]["uid"]).drop(columns=["uid"]) for b in blocks]
    a_ev = pd.concat(a_val + ([extra["a_s6"].drop(columns=["uid"])] if extra is not None else []), ignore_index=True)
    tab, _, _ = fs.C.tabular_group(tr, ftr, ev_all, fev, teacher, log, AS.first_stage(tr), a_ev)
    emb_dir = paths.run_dir("lite", f"litev2_embeddings/{S11_INIT}")
    emb_val = {s: np.vstack([pd.read_parquet(emb_dir / f"emb_{b}_seed{s}.parquet").set_index("uid")
                             .loc[val[b]["uid"]].to_numpy(float) for b in blocks]) for s in SEEDS}
    tab["S11_gbm_stacked"] = _s11(fs, tr, ftr, X_all, emb_val, extra["device"] if extra else None,
                                  extra["etens"] if extra else None)
    return {"nest": nest, "tab": tab, "n_val": {b: len(val[b]) for b in blocks}}


def reproduction(base: dict, fit: dict, registry: list) -> dict:
    """Validation scores of every refit against the registered rows; S8 nested against its saved tables."""
    val, rt_dir = base["val"], base["rt_dir"]
    off, i0 = {}, 0
    for b, n in fit["n_val"].items():
        off[b] = (i0, i0 + n)
        i0 += n
    cells, s8 = {}, {}
    for name, pr in sorted(fit["tab"].items()):
        reg = registered_validation(name, registry)
        for b, (a, z) in off.items():
            sc = H.score_block(b, val[b], {t: np.asarray(v, float)[a:z] for t, v in pr.items()}, None)
            for t, v in sc.items():
                if (b, t) in reg and np.isfinite(v.get("value", np.nan)):
                    cells[f"{name}/{b}/{t}"] = {"refit": float(v["value"]), "registered": reg[(b, t)][0],
                                                "row": reg[(b, t)][1], "diff": float(v["value"]) - reg[(b, t)][0]}
    for b in off:
        saved = X.load_anchor_table(rt_dir, b, val[b]["uid"])[list(L.TARGETS)].to_numpy(float)
        mine = fit["nest"][b][list(L.TARGETS)].to_numpy(float)
        s8[b] = {"exact": bool(np.array_equal(saved, mine, equal_nan=True))}
    rep = {"cells": cells, "s8_nested": s8}
    rep["check"] = TL.check_reproduction(rep)
    return rep


def validation_identity(pre: dict, post: dict) -> list[str]:
    """After the claim: the validation share of every refit must equal the pre-claim run bit for bit."""
    bad = []
    n = sum(pre["n_val"].values())
    for name, pr in pre["tab"].items():
        for t, v in pr.items():
            if not np.array_equal(np.asarray(v, float), np.asarray(post["tab"][name][t], float)[:n], equal_nan=True):
                bad.append(f"{name}/{t}")
    for b in pre["n_val"]:
        if not np.array_equal(pre["nest"][b].to_numpy(float), post["nest"][b].to_numpy(float), equal_nan=True):
            bad.append(f"S8_nested/{b}")
    return bad


def base_inputs(fs) -> dict:
    tr = RW.train_rows()
    ftr = H.feature_store(tr, "train", None)
    teacher, _ = training_teacher(tr)
    aft = T.aft_targets(tr)
    if tuple(sorted(aft)) != tuple(sorted(S9_REGISTERED)):
        raise TL.LookError(f"S9 target list {sorted(aft)} differs from the registered one")
    val = {b: RW.eval_rows(b) for b in RW.EVAL_BLOCKS}
    fval = {b: H.feature_store(val[b], b, None) for b in RW.EVAL_BLOCKS}
    return {"tr": tr, "ftr": ftr, "teacher": teacher, "val": val, "fval": fval, "rt_dir": fs.RT.RUN_DIR}


# --------------------------------------------------------------------------- the look-row networks (GPU)
def network_pass(fs, rows, chips, feats, a_s6, a_s8, out: Path, device: str) -> dict:
    LT, RT = fs.LT, fs.RT
    cf_dir, a7_dir = paths.run_dir("lite", "litev2_context_free"), paths.run_dir("lite", "litev2_anchor_lite")
    cfg_cf, cfg_mt, cfg_a7 = FT.arm_config("context_free"), RT.cfg_cf_mt(), FT.arm_config("anchor_lite")
    tens_s6 = FT.build_tensors(rows, chips, feats["sc"], a_s6[list(L.TARGETS)], L.TARGETS, reduced=False,
                               with_set=False)
    tens_s8 = FT.build_tensors(rows, chips, feats["sc"], a_s8[list(cfg_mt["targets"])], cfg_mt["targets"],
                               reduced=False, with_set=False)

    def family(name, cfg, cks, tens, arm=None):
        mus, sds = [], []
        for s, ck in zip(SEEDS, cks):
            if arm is None:
                model = LT._load_model(cfg, ck, device)
            else:
                d = torch.load(ck, map_location="cpu", weights_only=True)
                if d["cfg"]["arm"] != arm:
                    raise RuntimeError(f"{ck} is not a {arm} checkpoint")
                model = FT.build_model(cfg)
                model.load_state_dict(d["state_dict"], strict=True)
                model = model.to(device).eval()
            p = FT.predict(model, {**cfg, "amp": False}, tens, device=device)
            mus.append(p["mu"])
            sds.append(p["sd"])
            write_pred(f"{name}_seed{s}", rows["uid"], FT.prediction_dict(cfg, p["mu"]),
                       FT.prediction_dict(cfg, p["sd"]), out)
        mu, sd = FT.ensemble(mus, sds)
        write_pred(name, rows["uid"], FT.prediction_dict(cfg, mu), FT.prediction_dict(cfg, sd), out)
        return FT.prediction_dict(cfg, mu)

    ens = {"r3dec_cf": family("r3dec_cf", cfg_cf, [cf_dir / f"model_seed{s}.pt" for s in SEEDS], tens_s6),
           "anchor_lite": family("anchor_lite", cfg_a7, [a7_dir / f"model_seed{s}.pt" for s in SEEDS], tens_s6),
           "r3dec_cf_mt": family("r3dec_cf_mt", cfg_mt, [RT.RUN_DIR / f"model_seed{s}.pt" for s in SEEDS], tens_s8,
                                 arm=RT.ARM)}
    for arm, lr in DENSENETS:
        cfg = LT.arm_cfg(SimpleNamespace(arm=arm, backbone_lr=lr, no_kd=False))
        rd = paths.run_dir("lite", f"litev2_{arm}_lr{lr}")
        tens = FT.build_tensors(rows, chips, feats["sc"], None, cfg["targets"], reduced=False, with_set=False)
        ens[f"{arm}_lr{lr}"] = family(f"{arm}_lr{lr}", cfg, [rd / f"model_seed{s}.pt" for s in SEEDS], tens)
        torch.cuda.empty_cache()
    af = AE.load_anchor(CARRIER_DIR / "anchor_s6.bin")
    inp = EX.tile_inputs(chips, rows["gsd_m"].to_numpy(float))
    inp["anchor"] = AE.predict_anchor(af, feats["X"])[list(L.TARGETS)].to_numpy(np.float32)
    inp["sc"] = feats["sc"].to_numpy(np.float32)
    inp = {k: inp[k] for k in EX.input_names(FT.build_model(cfg_cf))}
    for nm, f in (("r3dec_cf_int8_seed0", "r3dec_cf_seed0_int8_image.onnx"),
                  ("r3dec_cf_int8graph_seed0", "r3dec_cf_seed0_int8_graph.onnx")):
        mu, sd = EX.onnx_predict(CARRIER_DIR / f, inp, threads=4)
        write_pred(nm, rows["uid"], FT.prediction_dict(cfg_cf, mu), FT.prediction_dict(cfg_cf, sd), out)
    return ens


def predict_rows(fs, base: dict, pre: dict, rows, chips, feats, out: Path, device: str, log) -> dict:
    """Everything the look predicts on ``rows`` (TF25 after the claim; val_p2 in the rehearsal)."""
    out.mkdir(parents=True, exist_ok=True)
    s6, s6_sha = AS.load_model()
    a_s6 = T.predict_parity(s6, feats["X"]).reset_index(drop=True).assign(uid=rows["uid"].astype(str).to_numpy())
    etens = FT.build_tensors(rows.assign(**{c: np.nan for c in RW.Y_COLS}), chips, feats["sc"], None, L.TARGETS,
                             reduced=True)
    post = refit_pass(fs, base, {"rows": rows, "X": feats["X"], "cyfi": feats["cyfi"], "sc": feats["sc"],
                                 "a_s6": a_s6, "etens": etens, "device": device}, log)
    bad = validation_identity(pre, post)
    post_check = {"identical": not bad, "non_identical_cells": bad}
    if bad:                                  # not expected with one fit per model; the stamped tolerance decides
        rep_post = reproduction(base, post, read_registry())
        post_check["tolerance_check"] = rep_post["check"]
        if not rep_post["check"]["pass"]:
            raise TL.LookError(f"after the claim the refits fail the reproduction tolerance: "
                               f"{rep_post['check']['problems'][:5]}")
    n = sum(post["n_val"].values())
    a_s8 = post["nest"]["look"].reset_index(drop=True)
    write_pred("S6_anchor", rows["uid"], {t: a_s6[t] for t in L.TARGETS}, None, out)
    write_pred("S8nested_anchor", rows["uid"], {t: a_s8[t] for t in L.TARGETS}, None, out)
    for name, pr in sorted(post["tab"].items()):
        write_pred(name, rows["uid"], {t: np.asarray(v, float)[n:] for t, v in pr.items()}, None, out)
    network_pass(fs, rows, chips, feats, a_s6, a_s8, out, device)
    no_tabpfn()
    return {"s6_anchor_sha256": s6_sha, "n_files": len(list(out.glob("*.parquet"))), "post_claim": post_check,
            "lightgbm_fits_cached": len(_LGB_CACHE)}


# --------------------------------------------------------------------------- closure, environment, FREEZE
def code_closure() -> dict:
    """sha256 of every sentinel module the look imports (statically, lazily and at run time: F8), plus scripts."""
    frozen_scripts()
    for m in RUNTIME_MODULES:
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
        out[rel] = sha(root / rel)
    return out


def closure_sha(code: dict) -> str:
    return hashlib.sha256("".join(f"{k}\0{v}\n" for k, v in sorted(code.items())).encode()).hexdigest()


def check_closure(fr: dict) -> None:
    if closure_sha(code_closure()) != fr["code_sha256"]:
        raise TL.LookError("the code closure differs from the FREEZE")


def check_frozen_pin(fr: dict) -> None:
    """F2: verify the FREEZE's own code-pin entry, not the newest one."""
    pin = paths.REPO_ROOT / "docs" / "preregistration" / fr["code_pin"]
    if sha(pin) != fr["code_pin_sha256"]:
        raise TL.LookError("the FREEZE's code-pin entry changed")
    X.verify_codepin(pin)


def rehearsal_rows(pin_sha: str) -> dict:
    out = {}
    for r in read_registry():
        if r.get("experiment") in ("lite_r3dec/tf25_rehearsal_predict", "lite_r3dec/tf25_rehearsal_score",
                                   "lite_r3dec/tf25_label_free_checks") \
                and (r.get("extra") or {}).get("code_pin_sha256") == pin_sha:
            out[r["experiment"].split("/")[-1]] = r
    return out


def data_pins() -> dict:
    lite = paths.RUNS_ROOT / "lite"
    tf = TF.out_dir()
    files = [TF.LOCK_FILE, tf / "pairs_locked.parquet", tf / "eligibility.parquet", tf / "naip_scene_stats.parquet",
             TF.chip_store() / "index.parquet", TF.chip_store() / "layers.json",
             *sorted((TF.chip_store() / "shards").glob("*")), TL.EXCLUSION_FILE,
             L.labels_path(), paths.REPO_ROOT / "docs/preregistration/lite_split_national2b.json",
             paths.REPO_ROOT / "docs/preregistration/lite_p2_lock.json",
             lite / "litev2_anchors" / "anchor_model.pkl", lite / "litev2_anchors" / "anchors_train.parquet",
             *[lite / "litev2_anchors" / f"anchors_{b}.parquet" for b in RW.EVAL_BLOCKS],
             *[lite / "r3dec_cf_mt" / f"anchors_{b}.parquet" for b in ("train", *RW.EVAL_BLOCKS)],
             lite / "r3dec_cf_mt" / "anchors_sha256.json",
             *[lite / "litev2_context_free" / f"model_seed{s}.pt" for s in SEEDS],
             *[lite / "r3dec_cf_mt" / f"model_seed{s}.pt" for s in SEEDS],
             *[lite / "litev2_anchor_lite" / f"model_seed{s}.pt" for s in SEEDS],
             *[lite / f"litev2_{a}_lr{lr}" / f"model_seed{s}.pt" for a, lr in DENSENETS for s in SEEDS],
             *[LA.init_checkpoint(True, s) for s in SEEDS],
             *[lite / "litev2_embeddings" / S11_INIT / f"emb_{nm}_seed{s}.parquet"
               for nm in ("train", *RW.EVAL_BLOCKS) for s in SEEDS],
             *[CARRIER_DIR / f for f in ("anchor_s6.bin", "r3dec_cf_seed0_fp32.onnx", "r3dec_cf_seed0_int8_image.onnx",
                                         "r3dec_cf_seed0_int8_graph.onnx", "carrier_report.json")]]
    feat = lite / "litev2_features"
    files += sorted(feat.glob("train_*.parquet")) + sorted(feat.glob("teacher_means_train_*.parquet"))
    files += sorted(feat.glob("national_val_*.parquet")) + sorted(feat.glob("val_p2_*.parquet"))
    wqp = paths.PROCESSED / "wqp_discrete"
    files += sorted(wqp.glob("variable=*/data.parquet")) + sorted(wqp.glob("_stations.parquet"))
    missing = [str(f) for f in files if not Path(f).is_file()]
    if missing:
        raise SystemExit(f"missing pinned files: {missing[:5]}")
    return {str(Path(f).resolve()): sha(f) for f in files}


def keys_counts(rows: pd.DataFrame) -> dict:
    out = {}
    for s, g in rows.groupby("role"):
        rec = {"chips": int(len(g)), "water_bodies": int(g["water_body"].nunique())}
        for t in ("secchi", "turbidity", "turb_ntru", "turb_fnu", "tss", "ssc", "chla"):
            m = g["targets_keyed"].str.split(",").apply(lambda xs, t=t: t in xs)
            rec[f"keyed_{t}"] = {"chips": int(m.sum()), "water_bodies": int(g.loc[m, "water_body"].nunique())}
            if t in ("secchi", "chla"):
                lk = m & ST.population_mask(t, g["site_class"])
                rec[f"keyed_{t}_lake_population"] = {"chips": int(lk.sum()),
                                                     "water_bodies": int(g.loc[lk, "water_body"].nunique())}
        out[str(s)] = rec
    return out


# --------------------------------------------------------------------------- scoring
def score_table(rows: pd.DataFrame, preds: dict, stratum: str) -> dict:
    """Every model's score per target on a stratum, exactly as `harness.score_block` scores validation (F1)."""
    sub = rows[rows["role"] == stratum]
    wb, sc = sub["water_body"].astype(str).to_numpy(), sub["site_class"].astype(str).to_numpy()
    out = {}
    for name, p in preds.items():
        pr = p.set_index("uid").reindex(sub["uid"])
        out[name] = {}
        for t in L.TARGETS:
            if f"p_{t}" not in pr.columns:
                continue
            y, pp = sub[f"y_{t}"].to_numpy(float), pr[f"p_{t}"].to_numpy(float)
            m = ST.population_mask(t, sc) & np.isfinite(y) & np.isfinite(pp)
            if not m.any():
                continue
            if t in ST.SCORE_ALIAS:
                r = E.score(ST.metric_target(t), y[m], pp[m], wb[m], n_boot=N_BOOT_SCORE, seed=0)
            else:
                r = E.score_primary(t, y, pp, wb, sc, n_boot=N_BOOT_SCORE, seed=0)
            r["population"] = ST.population_name(t)
            r["n2"] = ST.n2_flags(int(r["n"]), int(r["n_groups"]), paired=False)
            out[name][t] = r
    return out


def pair_plan(preds: dict, arms: list, carrier: str) -> list[tuple[str, str, str, str]]:
    """(role, a, b, target). Roles: the carrier and every FP32 seed against the fixed comparators (credited, Holm on
    the carrier's family); the ensemble against them (not credited: X8 cannot be formed without TabPFN); own anchor;
    S11; slot 7; and the carrier against every applicable baseline (descriptive)."""
    pairs = []
    for t, comps in TL.FIXED.items():
        for c in comps:
            pairs.append(("carrier_fixed", carrier, c, t))
            for arm in arms:
                pairs.append(("ensemble_vs_fixed_not_credited", arm, c, t))
                pairs += [("every_seed", f"{arm}_seed{s}", c, t) for s in SEEDS]
    for arm in arms:
        anchor = "S6_anchor" if arm == "r3dec_cf" else "S8nested_anchor"
        pairs += [("own_anchor", arm, anchor, t) for t in L.TARGETS]
        pairs += [("attribution", arm, "S11_gbm_stacked", t) for t in L.TARGETS]
    pairs += [("slot7_vs_cf", "anchor_lite", "r3dec_cf", t) for t in L.TARGETS]
    skip = {"r3dec_cf", "r3dec_cf_mt", "anchor_lite", carrier, "r3dec_cf_int8graph_seed0", "S6_anchor",
            "S8nested_anchor"}
    baselines = sorted(n for n in preds if n not in skip and "_seed" not in n)
    pairs += [("carrier_fic", carrier, b, t) for b in baselines for t in L.TARGETS]
    return pairs


def comparisons(rows: pd.DataFrame, preds: dict, stratum: str, arms: list, carrier: str) -> dict:
    sub = rows[rows["role"] == stratum]
    wb, sc = sub["water_body"].astype(str).to_numpy(), sub["site_class"].astype(str).to_numpy()

    def p(name, t):
        return preds[name].set_index("uid").reindex(sub["uid"])[f"p_{t}"].to_numpy(float)

    out = {}
    for role, a_, b_, t in pair_plan(preds, arms, carrier):
        if a_ not in preds or b_ not in preds or f"p_{t}" not in preds[a_].columns \
                or f"p_{t}" not in preds[b_].columns:
            continue
        y = sub[f"y_{t}"].to_numpy(float)
        m = ST.population_mask(t, sc)
        pa, pb = p(a_, t), p(b_, t)
        if not (m & np.isfinite(y) & np.isfinite(pa) & np.isfinite(pb)).any():
            continue
        out[f"{role}|{a_}|{b_}|{t}"] = ST.compare_pair(t, y[m], pa[m], pb[m], wb[m], n_boot=N_BOOT_COMPARE, seed=0)
    fam: dict = {}
    for k, r in out.items():
        role, a_, b_, t = k.split("|")
        if role == "carrier_fixed":
            fam.setdefault(("carrier_fixed", a_), {})[f"{b_}|{t}"] = r
        elif role == "carrier_fic":
            fam.setdefault(("carrier_fic", a_, b_), {})[t] = r
    for g in fam.values():
        ST.holm_family(g, "a2")
        ST.holm_family(g, "row_weighted")
    return out


def every_seed_table(comp: dict, arms: list) -> dict:
    out = {}
    for arm in arms:
        for t, comps in TL.FIXED.items():
            for c in comps:
                per = {s: comp.get(f"every_seed|{arm}_seed{s}|{c}|{t}") for s in SEEDS}
                if any(v is None for v in per.values()):
                    continue
                out[f"{arm}|{c}|{t}"] = {est: ST.every_seed(per, est) for est in ("a2", "row_weighted")
                                         if all(est in v for v in per.values())}
    return out


def compute_results(rows: pd.DataFrame, preds: dict, strata, arms: list, carrier: str) -> dict:
    res = {"scores": {}, "comparisons": {}, "every_seed": {},
           "sentences": {t: TL.SECCHI_SENTENCE for t in TL.SENTENCE_TARGETS},
           "notes": {"turb_ntru": "labelled by tf25_labels, never scored (as on validation)",
                     "x8": "not formed: X8 contains TabPFN (no-TabPFN ruling); the ensemble is credited against "
                           "nothing", "n": "always quote the scored n and n_groups of the registered rows (F13)",
                     "n2": "S10's fixed-comparator slots are taken by S5 (Secchi) and S8 (TSS): rev1 N-2 (R8)",
                     "censored_values_cleared": "label_report.json, censored_window_results_value_cleared (D23-14)"}}
    for s in strata:
        res["scores"][s] = score_table(rows, preds, s)
        res["comparisons"][s] = comparisons(rows, preds, s, arms, carrier)
        res["every_seed"][s] = every_seed_table(res["comparisons"][s], arms)
    return res


def plan_rows(results: dict, *, freeze_sha: str, code_pin: str, code_pin_sha: str, anchors: dict,
              artifact: str) -> tuple[list, list]:
    """Every registry row of the scoring, planned and validated before any write (F3). A non-finite value is a
    declared skip, never a NaN row."""
    def _f(v):
        return None if v is None or not np.isfinite(float(v)) else float(v)

    common = {"freeze_sha256": freeze_sha, "code_pin": code_pin, "code_pin_sha256": code_pin_sha,
              "artefacts_sha256": anchors, "descriptive": True, "entry": "entry 23 (stamp fd1847aa7d3f)"}
    rows, skipped = [], []

    def add(kw: dict):
        v = kw.get("value")
        if v is None or not np.isfinite(float(v)):
            skipped.append({k: kw[k] for k in ("experiment", "model", "target", "split")} | {"reason": "non-finite"})
            return
        rows.append(kw)

    for s, tab in results["scores"].items():
        for name, sc in tab.items():
            for t, r in sc.items():
                add(dict(workstream=TL.WS, experiment=TL.SCORE_EXP, model=name, metric=r["primary"], value=r["value"],
                         split=f"tf25:{s}", n=int(r["n"]), target=t, ci_low=_f(r.get("ci_low")), ci_high=_f(r.get("ci_high")),
                         ci_method=f"cluster bootstrap over water bodies (B={N_BOOT_SCORE})", artifacts=[artifact],
                         notes="TF25 look, DESCRIPTIVE (no cell is confirmatory)",
                         extra={**common, "stratum": s, "population": r.get("population"), "n_groups": r["n_groups"],
                                "n2": r["n2"], "sentence": results["sentences"].get(t)}))
    for s, tab in results["comparisons"].items():
        for k, r in tab.items():
            role, a_, b_, t = k.split("|")
            ests = [("a2", r["a2"])] if "a2" in r else []
            ests.append(("row_weighted", r["row_weighted"]))
            for est, e in ests:
                add(dict(workstream=TL.WS, experiment=TL.COMPARE_EXP, model=f"{a_}_vs_{b_}", metric=f"{est}_diff",
                         value=e.get("diff"), split=f"tf25:{s}", n=int(r["n2"]["n"]), target=t,
                         ci_low=_f(e.get("ci_low")), ci_high=_f(e.get("ci_high")),
                         ci_method=f"cluster bootstrap over water bodies (B={N_BOOT_COMPARE}; {est})",
                         artifacts=[artifact], notes="TF25 look, DESCRIPTIVE paired comparison",
                         extra={**common, "role": role, "stratum": s, "estimand": est, "metric_target":
                                r.get("metric_target"), "n_units": r["n2"]["n_units"], "n2": r["n2"],
                                "p_one_sided": e.get("p_one_sided"), "holm": e.get("holm"), "reject": e.get("reject"),
                                "same_sign": r.get("same_sign"), "credited": role in ("carrier_fixed", "every_seed"),
                                "sentence": results["sentences"].get(t)}))
    for s, tab in results["every_seed"].items():
        for k, r in tab.items():
            arm, c, t = k.split("|")
            for est, v in r.items():
                add(dict(workstream=TL.WS, experiment=TL.SEED_EXP, model=f"{arm}_vs_{c}", metric=f"{est}_seeds_better",
                         value=v["n_better"], split=f"tf25:{s}", n=3, target=t, artifacts=[artifact],
                         notes="TF25 look, DESCRIPTIVE every-seed rule (DS-10)",
                         extra={**common, "stratum": s, "estimand": est, "every_seed_better": v["every_seed_better"],
                                "diffs": v["diffs"]}))
    return rows, skipped


def validate_rows(rows: list) -> None:
    for kw in rows:
        if not str(kw["experiment"]).startswith(TL.PREFIX) or not np.isfinite(float(kw["value"])):
            raise TL.LookError(f"invalid planned row: {kw['experiment']} {kw['model']} {kw.get('target')}")
        for k in ("workstream", "model", "metric", "split", "extra"):
            if kw.get(k) in (None, ""):
                raise TL.LookError(f"planned row lacks {k}")


def load_labels(rows: pd.DataFrame, pairs: pd.DataFrame):
    """TF25 labels, after the seal only, through `load_wqp_v2` and `tf25_labels` (frozen national-2b rules)."""
    if TL.sealed_row() is None:
        raise TL.LookError("labels are read only after the seal")
    from sentinel.data.wqp_v2 import load_wqp_v2
    from sentinel.models.litev2 import tf25_labels as LB

    res = load_wqp_v2(targets=LB.LOADER_TARGETS, columns=LB.LOADER_COLUMNS).results
    return LB.tf25_labels(rows[CHIP_COLS], pairs, res)


def score_core(fr: dict, d: Path, out: Path, *, writer, labels_fn, strata, arms, carrier, log) -> dict:
    """Shared by `score` and `rehearse-score`: labels, results, anchored artefacts, planned and validated rows,
    writes with signals blocked."""
    rows = pd.read_parquet(d / "rows.parquet")
    preds = {f.stem: pd.read_parquet(f) for f in sorted(d.glob("*.parquet")) if f.stem not in ("rows", "features")}
    lab, lrep = labels_fn(rows)
    out.mkdir(parents=True, exist_ok=True)
    f_lab, f_rep = out / "labels.parquet", out / "label_report.json"
    lab.to_parquet(f_lab, index=False)
    R.write_json(f_rep, lrep)
    rows = rows.drop(columns=[c for c in RW.Y_COLS if c in rows.columns]).merge(lab[["uid", *RW.Y_COLS]], on="uid",
                                                                                 how="left")
    results = compute_results(rows, preds, strata, arms, carrier)
    f_res = out / "results.json"
    R.write_json(f_res, results)
    anchors = TL.anchor_files([f_lab, f_rep, f_res])
    planned, skipped = plan_rows(results, freeze_sha=fr["_sha256"], code_pin=fr["code_pin"],
                                 code_pin_sha=fr["code_pin_sha256"], anchors=anchors, artifact=str(f_res))
    validate_rows(planned)
    log(f"planned: {len(planned)} rows, {len(skipped)} declared skips")
    return {"planned": planned, "n_rows": len(planned), "skipped": skipped, "artefacts_sha256": anchors}


def write_rows(planned: list, writer) -> None:
    """Every planned row, written inside one protected section by the caller (R1)."""
    for kw in planned:
        writer(**kw)


# --------------------------------------------------------------------------- subcommands
def cmd_labelfree(a, pin, pin_sha) -> None:
    from sentinel.models.litev2 import tf25_precheck as PC

    with R.training_run("lite_r3dec/tf25_label_free_checks", {"code_pin_sha256": pin_sha},
                        paths.run_dir("lite", "tf25_label_free")) as run:
        rows = TL.look_rows()
        pairs = TL.look_pairs(rows)
        pres = PC.presence_results(rows["site_id"].unique())
        rep = PC.label_free_checks(rows[CHIP_COLS], pairs, pres)
        f = paths.run_dir("lite", "tf25_label_free") / "label_free_checks.json"
        R.write_json(f, rep)
        row = log_result(workstream=TL.WS, experiment="lite_r3dec/tf25_label_free_checks", model="tf25_labels_presence",
                         metric="pass", value=1.0, split="keys, metadata and value presence only (no label value)",
                         n=int(len(rows)), artifacts=[str(f)],
                         notes="Label-free run of every check that could stop scoring after the seal (review F3)",
                         extra={**X.pre_review_extra(pin, pin_sha), "chips_with_a_present_label":
                                rep["chips_with_a_present_label"], "sha256": sha(f)})
        run.metric("pass", 1.0)
        print(json.dumps({"row": row["id"], "present": rep["chips_with_a_present_label"]}), flush=True)


REHEARSAL_BLOCKS = ("val_p2", "national_val")      # R6: the score rehearsal covers every target on national_val


def cmd_rehearse_predict(a, pin, pin_sha) -> None:
    """The prediction pass on validation rows in place of TF25 (val_p2 and national_val; re-review R6). No claim,
    no seal; no TF25 file is read; writes only the rehearsal namespace."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != TL.LOOK_GPU:
        raise SystemExit("rehearse on GPU 9 (the look device)")
    if REHEARSAL_DIR.exists() and any(REHEARSAL_DIR.rglob("*.parquet")):
        raise SystemExit(f"{REHEARSAL_DIR} holds a rehearsal already")
    with R.training_run("lite_r3dec/tf25_rehearsal_predict", {"blocks": list(REHEARSAL_BLOCKS),
                        "code_pin_sha256": pin_sha}, REHEARSAL_DIR) as run:
        log = lambda m: (print(m, flush=True), run.note(m))[0]  # noqa: E731
        memoize_lightgbm()
        fs = frozen_scripts()
        base = base_inputs(fs)
        pre = refit_pass(fs, base, None, log)
        rep = reproduction(base, pre, read_registry())
        if not rep["check"]["pass"]:
            raise SystemExit(f"pre-claim reproduction failed: {rep['check']['problems'][:5]}")
        blocks = {}
        for blk in REHEARSAL_BLOCKS:
            out = REHEARSAL_DIR / blk / "predictions"
            out.mkdir(parents=True, exist_ok=True)
            rows = RW.eval_rows(blk).assign(**{c: np.nan for c in RW.Y_COLS})
            chips = RW.chips(rows, cache_name="v2val" if blk == "national_val" else None)
            fx = H.feature_store(rows, blk, chips)
            feats = {"X": fx["X"], "cyfi": fx["cyfi"], "sc": fx["sc"]}
            rows.drop(columns=[*RW.Y_COLS, *RW.CENS_COLS, *RW.LIM_COLS]).to_parquet(out / "rows.parquet", index=False)
            info = predict_rows(fs, base, pre, rows, chips, feats, out, "cuda", log)
            saved = pd.read_parquet(paths.run_dir("lite", "litev2_context_free") / f"pred_{blk}_context_free_seed0.parquet")
            mine = pd.read_parquet(out / "r3dec_cf_seed0.parquet")
            cols = [c for c in mine.columns if c.startswith("p_") and c in saved.columns]
            dmax = float(np.nanmax(np.abs(saved.set_index("uid").loc[mine["uid"], cols].to_numpy(float)
                                          - mine[cols].to_numpy(float))))
            blocks[blk] = {"info": info, "cf_seed0_max_abs_vs_saved": dmax, "n_rows": int(len(rows))}
            del chips
        closure = sorted(str(Path(getattr(m, "__file__", "")).resolve().relative_to(paths.REPO_ROOT.resolve()))
                         for n, m in sys.modules.items() if n.startswith("sentinel") and getattr(m, "__file__", None)
                         and paths.REPO_ROOT.resolve() in Path(m.__file__).resolve().parents)
        env = TL.environment(device=True)
        R.write_json(REHEARSAL_DIR / "rehearsal_predict.json", {"reproduction": rep, "blocks": blocks,
                                                                "runtime_closure": closure, "environment": env})
        ok = rep["check"]["pass"] and all(v["cf_seed0_max_abs_vs_saved"] == 0.0 for v in blocks.values()) \
            and all(v["info"]["post_claim"]["identical"] for v in blocks.values())
        row = log_result(workstream=TL.WS, experiment="lite_r3dec/tf25_rehearsal_predict", model="tf25_prediction_pass",
                         metric="pass", value=float(ok), split="val (val_p2 and national_val rows in place of TF25)",
                         n=sum(v["n_rows"] for v in blocks.values()),
                         artifacts=[str(REHEARSAL_DIR / "rehearsal_predict.json")],
                         notes="Rehearsal of the TF25 prediction pass (no TF25 file read; rehearsal namespace only)",
                         extra={**X.pre_review_extra(pin, pin_sha), "reproduction": rep["check"],
                                "blocks": {k: {kk: vv for kk, vv in v.items() if kk != "info"} for k, v in blocks.items()},
                                "environment": env})
        log(f"rehearse-predict: pass={ok}; row {row['id']}")


def cmd_rehearse_score(a, pin, pin_sha) -> None:
    """The scoring functions on the rehearsal predictions of both blocks, with the registered validation labels
    standing in for the label step. Rows are planned, validated and written (inside one protected section) to a
    JSONL file in the rehearsal namespace; one registry row records the rehearsal."""
    fr = {"_sha256": "rehearsal", "code_pin": Path(pin).name, "code_pin_sha256": pin_sha}
    jl = REHEARSAL_DIR / "rehearsal_rows.jsonl"
    if jl.exists():
        raise SystemExit(f"{jl} exists; the score rehearsal runs once per rehearsal")

    def writer(**kw):
        with jl.open("a") as fh:
            fh.write(json.dumps(kw, default=str) + "\n")

    with R.training_run("lite_r3dec/tf25_rehearsal_score", {"blocks": list(REHEARSAL_BLOCKS),
                        "code_pin_sha256": pin_sha}, REHEARSAL_DIR) as run:
        log = lambda m: (print(m, flush=True), run.note(m))[0]  # noqa: E731
        per, total, skipped, anchors = {}, 0, 0, {}
        for blk in REHEARSAL_BLOCKS:
            d = REHEARSAL_DIR / blk / "predictions"
            val = RW.eval_rows(blk)
            rk = pd.read_parquet(d / "rows.parquet")
            if set(rk["uid"]) != set(val["uid"].astype(str)):
                raise SystemExit(f"rehearsal rows differ from {blk}")
            tmp = REHEARSAL_DIR / blk / "sealed_like"
            tmp.mkdir(exist_ok=True)
            for f in d.glob("*.parquet"):
                if f.stem != "rows":
                    (tmp / f.name).write_bytes(f.read_bytes())
            rk.assign(role="rehearsal").to_parquet(tmp / "rows.parquet", index=False)

            def labels_fn(rows, val=val, blk=blk):
                lab = val[["uid", *RW.Y_COLS]].copy()
                lab["uid"] = lab["uid"].astype(str)
                return lab, {"source": f"registered {blk} labels (rehearsal stand-in for load_wqp_v2 + tf25_labels)"}

            summary = score_core(fr, tmp, REHEARSAL_DIR / blk / "score", writer=writer, labels_fn=labels_fn,
                                 strata=("rehearsal",), arms=["r3dec_cf", "r3dec_cf_mt"],
                                 carrier="r3dec_cf_int8_seed0", log=log)
            with TL.signals_blocked():
                write_rows(summary["planned"], writer)
            per[blk] = {"n_rows": summary["n_rows"], "n_skipped": len(summary["skipped"]),
                        "targets": sorted({kw["target"] for kw in summary["planned"] if kw.get("target")}),
                        "experiments": sorted({kw["experiment"] for kw in summary["planned"]})}
            total += summary["n_rows"]
            skipped += len(summary["skipped"])
            anchors[blk] = summary["artefacts_sha256"]
        n_lines = sum(1 for _ in jl.open())
        ok = n_lines == total and total > 0 and set(per["national_val"]["targets"]) >= set(L.TARGETS)
        row = log_result(workstream=TL.WS, experiment="lite_r3dec/tf25_rehearsal_score", model="tf25_scoring",
                         metric="pass", value=float(ok), split="val (val_p2 and national_val rows in place of TF25)",
                         n=total, artifacts=[str(jl)],
                         notes="Rehearsal of the TF25 scoring (registered validation labels; rows to a JSONL file)",
                         extra={**X.pre_review_extra(pin, pin_sha), "per_block": per, "n_skipped": skipped,
                                "artefacts_sha256": anchors})
        log(f"rehearse-score: pass={ok}; row {row['id']}")


def cmd_candidate(a, pin, pin_sha) -> None:
    reh = rehearsal_rows(pin_sha)
    need = ("tf25_rehearsal_predict", "tf25_rehearsal_score", "tf25_label_free_checks")
    if not all(k in reh and float(reh[k]["value"]) == 1.0 for k in need):
        raise SystemExit(f"a passing {need} row is needed on this pin first (have {sorted(reh)})")
    reg = read_registry()
    sel = TL.selection(reg)
    sel_stamped = TL.selection(reg, TL.FIXED_STAMPED)
    rows = TL.look_rows()
    pre = TL.precheck(rows)
    code = code_closure()
    rp = json.loads((REHEARSAL_DIR / "rehearsal_predict.json").read_text())
    outside = sorted(set(rp["runtime_closure"]) - set(code))
    if outside:
        raise SystemExit(f"modules loaded in the rehearsal are missing from the closure: {outside[:5]}")
    files = {**code, **data_pins()}
    excl = json.loads(TL.EXCLUSION_FILE.read_text())
    byid = {r["id"]: r for r in reg}
    cand = {
        "status": "CANDIDATE", "candidate": True, "look": TL.LOOK, "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "entry": "lite_round3_amendment.md (entry 23), stamp row fd1847aa7d3f; lead ruling of 2026-12-08: TF25 spent "
                 "in project Round 3, descriptively; no cell is confirmatory (§23.2), no label is claimed",
        "rulings": {"no_tabpfn": f"rows {NO_TABPFN_ROW} and {NO_TABPFN_REV1_ROW} (rev1): S10 and X8 removed; N-2: S10's "
                                 "fixed slots taken by S5 (Secchi) and S8 (TSS); N-3: the Secchi sentence",
                    "f5_exclusion": "every TF25 water body holding a Test-N, test_time_n or test_p2 row is excluded",
                    "threads": "6 for the predict process (refits' original configuration; lead approval 2026-12-08)",
                    "rehearsal": "approved; predict and score rehearsed on val_p2 on this pin"},
        "selection_entry23_s23_9": sel, "selection_with_stamped_fixed_incl_S10_for_the_record": sel_stamped,
        "arms_counted": sel["counted_arms"],
        "carrier": {"name": "r3dec_cf_int8_seed0", "of": sel.get("selected"), "scope": "image (mixed precision)",
                    "descriptive_twin": "r3dec_cf_int8graph_seed0 (scope graph)", "row": CARRIER_ROW,
                    "parity_pass": byid[CARRIER_ROW]["extra"].get("parity_pass"),
                    "budgets": byid[CARRIER_ROW]["extra"].get("budgets")},
        "ablations": ["S6_anchor", "S8nested_anchor", "anchor_lite (slot 7; seeds 0-2 and ensemble)"],
        "attribution_control": "S11_gbm_stacked",
        "comparators": {"tabular_group": "S1-S9, every P1 form, P2a, P2b", "densenets": [f"{x}_lr{y}" for x, y in DENSENETS],
                        "fixed_s23_7a_with_N2": {t: sorted(v) for t, v in TL.FIXED.items()},
                        "n2_replacements": TL.N2_REPLACEMENTS,
                        "removed": ["S10_tabpfn", "X8 (contains S10)"],
                        "holm_family": "carrier_fixed: carrier against the fixed comparators across targets (6 tests)",
                        "ensemble": "reported against the fixed comparators, NOT credited (X8 cannot be formed)",
                        "first_in_class_route": "every applicable baseline compared descriptively (moot: L1)"},
        "sentences": {t: TL.SECCHI_SENTENCE for t in TL.SENTENCE_TARGETS},
        "censored_values_cleared": "D23-14 (accepted): counted per target in label_report.json; registered after the "
                                   "look and quoted in the report",
        "strata": {"primary": TL.PRIMARY, "descriptive": [s for s in TL.STRATA if s != TL.PRIMARY]},
        "f5_exclusion": {"file": str(TL.EXCLUSION_FILE.relative_to(paths.REPO_ROOT)), "sha256": sha(TL.EXCLUSION_FILE),
                         "counts": excl["counts"], "n_tf25_water_bodies": excl["n_tf25_water_bodies"]},
        "keys_counts": keys_counts(rows), "precheck": pre,
        "populations": "as validation (harness.score_block): Secchi and chl-a lake/reservoir, turbidity and TSS all "
                       "classes (frozen primary); FNU and SSC all classes, MdSA of their alias. The lock's counts and "
                       "planning MDE (4.465) were over every class, so they are optimistic for the Secchi lake "
                       "population; every report quotes the scored n and n_groups (F13).",
        "turb_ntru": "labelled, never scored (as on validation)",
        "statistics": {"a2": "tf25_stats.a2_compare, B = 10,000 in every stratum", "row_weighted":
                       "lite.evaluate.compare_one_sided on the alias target, B = 10,000, registered as its own row",
                       "scores": "score_primary / score on the alias, B = 2,000", "seed": 0,
                       "every_seed": "registered per arm, fixed comparator and target (DS-10)",
                       "n2": "≥ 10 chips; paired: ≥ 5 water bodies"},
        "labels": {"loader": "sentinel.data.wqp_v2.load_wqp_v2 (targets mode), after the seal only",
                   "rules": "sentinel/models/litev2/tf25_labels.py", "label_free_checks_row":
                   reh["tf25_label_free_checks"]["id"]},
        "rehearsal_rows": {k: v["id"] for k, v in reh.items()},
        "environment": rp["environment"], "determinism_row": DETERMINISM_ROW,
        "code_pin": Path(pin).name, "code_pin_sha256": pin_sha, "code_sha256": closure_sha(code),
        "files_sha256": files, "n_files": len(files),
        "single_run_command": "nohup setsid: SENTINEL_GPUS=9 python -m sentinel.core.gpu --name lite_tf25_look "
                              "--min-free-mb 9000 -- python -B scripts/eval/lite_tf25_look.py predict; then "
                              "nice -n 10 python -B scripts/eval/lite_tf25_look.py score (PYTHONPYCACHEPREFIX set)",
    }
    f = TL.CANDIDATE_FILE
    if f.exists():
        raise SystemExit(f"{f.name} exists; a candidate is written once (archive the previous one first)")
    R.write_json(f, cand)
    s = sha(f)
    row = log_result(workstream=TL.WS, experiment="lite_r3dec/tf25_freeze_candidate", model="FREEZE_lite_tf25_candidate",
                     metric="n_pinned_files", value=float(len(files)), split="not applicable (no label read)",
                     n=int(len(rows)), artifacts=[str(f)],
                     notes="FREEZE candidate of the TF25 look after the review fixes; for the focused re-review",
                     extra={**X.pre_review_extra(pin, pin_sha), "candidate_sha256": s, "code_sha256": cand["code_sha256"],
                            "selected": sel.get("selected"), "counted_arms": sel["counted_arms"],
                            "keys_counts": cand["keys_counts"]})
    print(json.dumps({"candidate": str(f), "sha256": s, "row": row["id"], "n_files": len(files)}), flush=True)


def cmd_freeze(a, pin, pin_sha) -> None:
    """FREEZE once, from the reviewed candidate only (F10), with every pin re-hashed and read-only (F15)."""
    if TL.FREEZE_FILE.exists():
        raise SystemExit("FREEZE_lite_tf25.json exists; it is written once")
    if sha(TL.CANDIDATE_FILE) != a.expect_candidate:
        raise SystemExit("the candidate file is not the reviewed candidate (--expect-candidate)")
    cand = json.loads(TL.CANDIDATE_FILE.read_text())
    TL.verify_pins(cand)
    writable = [f for f in cand["files_sha256"]
                if os.access(Path(f) if Path(f).is_absolute() else paths.REPO_ROOT / f, os.W_OK)]
    if writable:
        raise SystemExit(f"{len(writable)} pinned files are still writable (runbook F15): {writable[:5]}")
    rec = {**cand, "status": "FROZEN", "candidate": False, "candidate_sha256": a.expect_candidate,
           "frozen": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "review": a.review}
    fd = os.open(TL.FREEZE_FILE, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    with os.fdopen(fd, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    s = sha(TL.FREEZE_FILE)
    row = log_result(workstream=TL.WS, experiment="lite_r3dec/tf25_freeze", model="FREEZE_lite_tf25",
                     metric="n_pinned_files", value=float(len(rec["files_sha256"])), split="not applicable",
                     artifacts=[str(TL.FREEZE_FILE)], notes="TF25 look FREEZE (after the review PASS)",
                     extra={**X.pre_review_extra(pin, pin_sha), "freeze_sha256": s,
                            "candidate_sha256": a.expect_candidate, "review": a.review})
    print(json.dumps({"freeze": str(TL.FREEZE_FILE), "sha256": s, "row": row["id"]}), flush=True)


def load_look_inputs(fr: dict):
    """TF25 rows, chips and features: after the claim only, in the claiming process."""
    TL.require_open_claim(fr)
    rows = TL.look_rows()
    chips = TL.look_chips(rows)
    return rows, chips, TL.look_features(rows, chips)


def cmd_predict(a, pin, pin_sha) -> None:
    fr = TL.load_frozen()
    TL.require_authorisation(fr)
    TL.verify_environment(fr["environment"], device=True)
    TL.verify_pins(fr)
    check_closure(fr)
    TL.precheck(TL.look_rows())
    memoize_lightgbm()
    fs = frozen_scripts()
    base = base_inputs(fs)
    pre = refit_pass(fs, base, None, print)
    rep = reproduction(base, pre, read_registry())
    if not rep["check"]["pass"]:
        raise SystemExit(f"pre-claim reproduction failed; nothing was claimed: {rep['check']['problems'][:5]}")
    TL.install_handlers()
    try:                                         # the claim runs INSIDE the recording try (R1)
        TL.claim(fr)
        with R.training_run("lite_r3dec/tf25_test_predict", {"freeze_sha256": fr["_sha256"]}, TL.look_dir()) as run:
            log = lambda m: (print(m, flush=True), run.note(m))[0]  # noqa: E731
            rows, chips, feats = load_look_inputs(fr)
            d = TL.pred_dir()
            d.mkdir(parents=True, exist_ok=True)
            rows.drop(columns=[*RW.Y_COLS, *RW.CENS_COLS, *RW.LIM_COLS]).to_parquet(d / "rows.parquet", index=False)
            feats["table"].to_parquet(d / "features.parquet", index=False)
            info = predict_rows(fs, base, pre, rows, chips, feats, d, "cuda", log)
            R.write_json(d / "reproduction.json", {"pre_claim": rep, "info": info})
            TL.seal(fr)
    except BaseException as e:  # noqa: BLE001 — every failure after OUR claim is recorded (F4, R1)
        if TL.claimed_by_me(fr) and TL.sealed_row() is None:
            TL.mark_aborted(fr, f"{type(e).__name__}: {e!r}\n{traceback.format_exc()[-1500:]}")
        raise


def cmd_score(a, pin, pin_sha) -> None:
    fr = TL.load_frozen()
    TL.require_authorisation(fr)
    TL.verify_environment(fr["environment"], device=False)
    TL.verify_pins(fr)
    check_closure(fr)
    d = TL.check_sealed(fr)
    TL.install_handlers()
    counts: dict = {}
    try:                                         # the lock is taken INSIDE the recording try (R1)
        TL.start_scoring(fr)
        with R.training_run("lite_r3dec/tf25_test_score", {"freeze_sha256": fr["_sha256"]}, TL.look_dir()) as run:
            log = lambda m: (print(m, flush=True), run.note(m))[0]  # noqa: E731
            sel = fr["selection_entry23_s23_9"]

            def labels_fn(rows):
                return load_labels(rows, TL.look_pairs(rows))

            summary = score_core(fr, d, TL.look_dir() / "scores", writer=log_result, labels_fn=labels_fn,
                                 strata=TL.STRATA, arms=list(sel["counted_arms"]), carrier=fr["carrier"]["name"],
                                 log=log)
            counts = {"n_rows": summary["n_rows"], "n_skipped": len(summary["skipped"])}
            with TL.signals_blocked():           # every row and SCORED.json in one protected section (R1)
                write_rows(summary["planned"], log_result)
                TL.mark_scored({k: v for k, v in summary.items() if k != "planned"}
                               | {"freeze_sha256": fr["_sha256"], "sha256sums": TL.sha_file(d / "SHA256SUMS")})
            log(f"scored: {summary['n_rows']} rows written")
    except BaseException as e:  # noqa: BLE001 — recorded if OUR lock is held and scoring did not complete (F3, R1)
        if TL.scoring_lock_mine(fr) and not (TL.look_dir() / "SCORED.json").exists():
            TL.mark_score_failed(fr, e, counts)
        raise


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("labelfree", "rehearse-predict", "rehearse-score", "candidate", "predict", "score"):
        sp.add_parser(c)
    f = sp.add_parser("freeze")
    f.add_argument("--expect-candidate", required=True, help="sha256 of the reviewed candidate file")
    f.add_argument("--review", required=True, help="the review that passed, and the lead's approvals")
    a = ap.parse_args(argv)
    stamp.require_stamp(f"lite_r3dec TF25 look ({a.cmd})")
    if a.cmd in ("predict", "score"):
        fr = TL.load_frozen()
        check_frozen_pin(fr)
        pin, pin_sha = paths.REPO_ROOT / "docs" / "preregistration" / fr["code_pin"], fr["code_pin_sha256"]
    else:
        pin, pin_sha = X.current_codepin()
        X.verify_codepin(pin)
    {"labelfree": cmd_labelfree, "rehearse-predict": cmd_rehearse_predict, "rehearse-score": cmd_rehearse_score,
     "candidate": cmd_candidate, "freeze": cmd_freeze, "predict": cmd_predict, "score": cmd_score}[a.cmd](a, pin, pin_sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
