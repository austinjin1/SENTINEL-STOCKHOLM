# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The TF25 single look of SENTINEL-Lite: entry 23 §23.8, the lead's ruling of 2026-12-08 that TF25 is spent in
project Round 3 descriptively, the no-TabPFN ruling of 2026-12-08 (row `e84863dd805e`) and its rev1 (row
`646092e919b2`: N-2 comparator replacement, N-3 sentence), and the fixes of the look-path review and re-review of
2026-12-08 (F1–F17; R1, R2, R4–R6, R8).

**Order of the look** (`scripts/eval/lite_tf25_look.py`):
1. **Before the claim** (any refusal leaves TF25 unspent; F6):
   - the FREEZE and the lead's authorisation (F10);
   - every pin and the code closure (F2, F8);
   - the environment and the look device, GPU 9 by UUID (F7);
   - the label-free data checks (`precheck`, F6);
   - the comparator refits and their reproduction on validation (§23.7).
   Signal handlers are installed: SIGTERM and SIGHUP raise `SystemExit`, SIGINT raises `KeyboardInterrupt` (F4).
2. **Claim**, with signals blocked. It refuses if any `lite_r3dec/tf25_test*` registry row exists.
3. **One prediction pass**, keys and imagery only. Any `BaseException` writes an abort record (F4).
4. **Seal**, with signals blocked.
5. **Score**, after re-checking the FREEZE, the pins, the closure, the environment and the seal (F2):
   - an O_EXCL `SCORING.lock` and a `score_started` row (F3);
   - the labels, through `load_wqp_v2`;
   - every row planned and validated before any write;
   - the writes with signals blocked, then `SCORED.json` with the sha256 of every score artefact (F14).
   Any failure after the lock writes `SCORE_FAILED.json` and a row. A re-run needs a lead ruling.

**Scored populations** exclude every water body holding a Test-N, `test_time_n` or `test_p2` row (F5; lead ruling;
`lite_tf25_reserved_exclusion.json`). Targets, populations and metrics are those of validation (F1;
`tf25_stats.metric_target`).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import signal
import socket
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ...core import paths
from ..lite import data as D
from . import rows as RW
from . import tabular as T
from . import tf25 as TF

LOOK = "lite_tf25"
PREFIX = "lite_r3dec/tf25_test"
CLAIM_EXP, SEALED_EXP, ABORT_EXP = f"{PREFIX}_claim", f"{PREFIX}_sealed", f"{PREFIX}_aborted"
SCORE_STARTED_EXP, SCORE_FAILED_EXP = f"{PREFIX}_score_started", f"{PREFIX}_score_failed"
SCORE_EXP, COMPARE_EXP, SEED_EXP = f"{PREFIX}_scores", f"{PREFIX}_compare", f"{PREFIX}_every_seed"
NON_SCORING = (CLAIM_EXP, SEALED_EXP, ABORT_EXP)
AUTH_EXP = "lite_r3dec/tf25_look_authorisation"
LEAD_TOOL = "scripts/lead/stamp_prereg.py"
WS = "lite"
PREREG = paths.REPO_ROOT / "docs" / "preregistration"
FREEZE_FILE = PREREG / "FREEZE_lite_tf25.json"
CANDIDATE_FILE = PREREG / "FREEZE_lite_tf25_candidate.json"
EXCLUSION_FILE = PREREG / "lite_tf25_reserved_exclusion.json"
EXCLUSION_SHA = "bfec5eae18da5a0626004faaf6a1f5621acb79fba2ed561d7e22fbaf73c9ef60"      # review F5; lead ruling
STRATA = ("test_tf25", "dev_tf25", "known_tf25", "spent4_tf25")
PRIMARY = "test_tf25"
TRACK = "tf25"
UID_PREFIX = "tf25:"
LOCK_SHA = "94e7c04cd4b631d1f69809ec1d087718613939285cf2e945e7b57f3aa601beb1"       # entry 23 §23.12
PAIRS_SHA = "aed1ff47a03b82a4aa1ed8fab0dddbaf812e2203a3a98eadd847a652cec1345f"      # entry 23 §23.12
LOOK_GPU = "9"
N_X, N_CYFI, N_SC = 98, 30, 56                     # the frozen feature allowlist (F17)
SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


class LookError(RuntimeError):
    """A guard of the TF25 look refused."""


def look_dir() -> Path:
    return paths.run_dir("lite", "tf25_look")


def pred_dir() -> Path:
    return look_dir() / "predictions"


def marker() -> Path:
    return look_dir() / "TEST_LOOK.json"


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _excl_write(path: Path, rec: dict) -> None:
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    with os.fdopen(fd, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)


# --------------------------------------------------------------------------- signals (F4; re-review R1)
# A thread mask cannot hold a signal in a process with BLAS / OpenMP / CUDA threads: the kernel delivers it to another
# thread and CPython runs the handler in the main thread at its next bytecode. So the look defers with a FLAG: Python
# handlers always run in the main thread; inside a protected section the handler records the signal and returns, and
# the section raises it at its end.
_DEFER = {"depth": 0, "pending": None}


def _raise_for(signum: int):
    if signum == signal.SIGINT:
        raise KeyboardInterrupt
    raise SystemExit(128 + signum)


def _handler(signum, _frame):
    if _DEFER["depth"] > 0:
        if _DEFER["pending"] is None:
            _DEFER["pending"] = signum
        return
    _raise_for(signum)


def install_handlers() -> None:
    """SIGTERM and SIGHUP raise SystemExit, SIGINT raises KeyboardInterrupt, except inside a protected section, where
    they are deferred to its end. Installed before the claim and before scoring."""
    for s in SIGNALS:
        signal.signal(s, _handler)


@contextlib.contextmanager
def signals_blocked():
    """SIGINT, SIGTERM and SIGHUP arriving while the block runs are deferred, then raised when it ends (R1)."""
    saved = {s: signal.signal(s, _handler) for s in SIGNALS if signal.getsignal(s) is not _handler}
    _DEFER["depth"] += 1
    try:
        yield
    finally:
        _DEFER["depth"] -= 1
        if _DEFER["depth"] == 0:
            for s, h in saved.items():
                signal.signal(s, h)
            pending, _DEFER["pending"] = _DEFER["pending"], None
            if pending is not None:
                _raise_for(pending)


# --------------------------------------------------------------------------- rows, chips, features (no label)
def reserved_water_bodies() -> set[str]:
    """The TF25 water bodies holding a Test-N, test_time_n or test_p2 row (F5; lead ruling of 2026-12-08)."""
    if sha_file(EXCLUSION_FILE) != EXCLUSION_SHA:
        raise LookError(f"{EXCLUSION_FILE.name} differs from its pinned sha256")
    return set(json.loads(EXCLUSION_FILE.read_text())["water_bodies"])


def look_rows() -> pd.DataFrame:
    """One row per eligible TF25 chip of the four look strata, outside every reserved water body (F5), in the v2
    frame format, from keys only.

    - Label columns are NaN; censoring columns are 0; `s2_chip_id` is null on every row (F17).
    - `dt_label_days` is the signed day gap from the image to the nearest locked key sample over the chip's targets.
      It is key-level and used only by P2a / P2b. National rows take it from the nearest kept sample; TF25 labels
      are joined after the seal.
    - `targets_keyed` lists the targets locked for the chip."""
    d = TF.out_dir()
    if sha_file(TF.LOCK_FILE) != LOCK_SHA:
        raise LookError("the TF25 lock differs from entry 23 §23.12")
    if sha_file(d / "pairs_locked.parquet") != PAIRS_SHA:
        raise LookError("pairs_locked.parquet differs from entry 23 §23.12")
    pairs = pd.read_parquet(d / "pairs_locked.parquet")
    pairs = pairs[pairs["stratum"].isin(STRATA)].copy()
    pairs = pairs[~pairs["wb"].astype(str).isin(reserved_water_bodies())]
    el = pd.read_parquet(d / "eligibility.parquet")
    ok = set(el.loc[el["eligible"].astype(bool), "request_key"].astype(str))
    pairs["request_key"] = pairs["site_id"].astype(str) + "|" + pairs["item_id"].astype(str)
    pairs = pairs[pairs["request_key"].isin(ok)]
    for col in ("stratum", "wb", "site_class", "naip_date", "naip_year"):
        if (pairs.groupby("request_key")[col].nunique() > 1).any():
            raise LookError(f"a chip carries more than one {col}")
    near = pairs.assign(_a=pairs["dt_days"].abs()).sort_values(["request_key", "_a", "dt_days", "target"])
    first = near.groupby("request_key").first()
    keyed = pairs.groupby("request_key")["target"].agg(lambda s: ",".join(sorted(set(s))))
    idx = pd.read_parquet(TF.chip_store() / "index.parquet")
    idx = idx[idx["status"] == "ok"].drop_duplicates("request_key").set_index("request_key")
    missing = sorted(set(first.index) - set(idx.index))
    if missing:
        raise LookError(f"{len(missing)} eligible chips are missing from the TF25 chip store")
    ix = idx.loc[first.index]
    rows = pd.DataFrame({
        "uid": UID_PREFIX + ix["chip_id"].astype(str).to_numpy(),
        "naip_chip_id": ix["chip_id"].astype(str).to_numpy(),
        "track": TRACK,
        "role": first["stratum"].astype(str).to_numpy(),
        "site_id": first["site_id"].astype(str).to_numpy(),
        "water_body": first["wb"].astype(str).to_numpy(),
        "site_class": first["site_class"].astype(str).to_numpy(),
        "lat": ix["lat"].astype(float).to_numpy(),
        "lon": ix["lon"].astype(float).to_numpy(),
        "doy": pd.to_datetime(ix["naip_date"]).dt.dayofyear.astype(int).to_numpy(),
        "gsd_m": ix["gsd_m"].astype(float).to_numpy(),
        "naip_item_id": ix["naip_item_id"].astype(str).to_numpy(),
        "naip_year": first["naip_year"].astype(int).to_numpy(),
        "naip_date": pd.to_datetime(ix["naip_date"]).dt.strftime("%Y-%m-%d").to_numpy(),
        "chip_crs": ix["chip_crs"].to_numpy(),
        "chip_left": ix["chip_left"].astype(float).to_numpy(),
        "chip_top": ix["chip_top"].astype(float).to_numpy(),
        "s2_chip_id": None,
        "dt_label_days": first["dt_days"].astype(float).to_numpy(),
        "request_key": first.index.to_numpy(),
        "targets_keyed": keyed.loc[first.index].to_numpy(),
        "shard": ix["shard"].astype(str).to_numpy() if "shard" in ix.columns else None,
    })
    for c in RW.Y_COLS:
        rows[c] = np.nan
    for c in RW.CENS_COLS:
        rows[c] = 0
    for c in RW.LIM_COLS:
        rows[c] = np.nan
    rows = rows.sort_values("uid").reset_index(drop=True)
    if rows["uid"].duplicated().any():
        raise LookError("duplicate chip ids in the TF25 rows")
    s2_guard(rows)
    return rows


def s2_guard(rows: pd.DataFrame) -> None:
    """F2(a): no Sentinel-2 pairing reaches the look (F17)."""
    if "s2_chip_id" in rows.columns and rows["s2_chip_id"].notna().any():
        raise LookError("a Sentinel-2 pairing id reached the TF25 rows")


def look_pairs(rows: pd.DataFrame) -> pd.DataFrame:
    """The locked (site, item, target) keys of the look rows, with the chip uid (label join). Hash-checked (F2)."""
    f = TF.out_dir() / "pairs_locked.parquet"
    if sha_file(f) != PAIRS_SHA:
        raise LookError("pairs_locked.parquet differs from entry 23 §23.12")
    pairs = pd.read_parquet(f)
    pairs["request_key"] = pairs["site_id"].astype(str) + "|" + pairs["item_id"].astype(str)
    m = rows.set_index("request_key")["uid"]
    pairs = pairs[pairs["request_key"].isin(m.index)].copy()
    pairs["uid"] = m.loc[pairs["request_key"]].to_numpy()
    return pairs.reset_index(drop=True)


def look_chips(rows: pd.DataFrame) -> np.ndarray:
    from ...data.chips import ChipStore

    return D.load_chips(rows["naip_chip_id"].astype(str).tolist(), store=ChipStore(TF.chip_store()))


def look_scene(rows: pd.DataFrame) -> pd.DataFrame:
    st = D.scene_stats(TF.out_dir() / "naip_scene_stats.parquet").reindex(rows["naip_item_id"].astype(str))
    if st.isna().all(axis=1).any():
        raise LookError(f"{int(st.isna().all(axis=1).sum())} TF25 rows lack DOQQ statistics")
    return st.reset_index(drop=True)


def look_features(rows: pd.DataFrame, chips: np.ndarray) -> dict:
    """``harness.feature_store`` for TF25 rows: the same frozen feature functions, with the TF25 scene file. The
    column sets are checked against the frozen allowlist (F17)."""
    scene = look_scene(rows)
    tab = pd.concat([pd.DataFrame({"uid": rows["uid"].astype(str).to_numpy()}),
                     T.feature_table(rows, chips, scene), T.cyfi_features(rows, chips),
                     T.context_block(rows, scene).add_prefix("sc__")], axis=1)
    sc = tab[[c for c in tab.columns if c.startswith("sc__")]]
    out = {"X": tab[T.parity_columns()], "cyfi": tab[[c for c in tab.columns if c.startswith("cy_")]],
           "sc": sc.rename(columns=lambda c: c[4:]), "table": tab}
    feature_guard(out)
    return out


def feature_guard(feats: dict) -> None:
    if list(feats["X"].columns) != list(T.parity_columns()) or feats["X"].shape[1] != N_X:
        raise LookError("the parity feature columns differ from the frozen 98")
    if feats["cyfi"].shape[1] != N_CYFI or feats["sc"].shape[1] != N_SC:
        raise LookError("the CyFi / [s, c] feature columns differ from the frozen 30 / 56")
    extra = set(feats["table"].columns) - {"uid", *feats["X"].columns, *feats["cyfi"].columns,
                                           *[f"sc__{c}" for c in feats["sc"].columns]}
    if extra:
        raise LookError(f"feature columns outside the frozen allowlist: {sorted(extra)[:5]}")


def precheck(rows: pd.DataFrame) -> dict:
    """Label-free data checks before the claim (F6): scene statistics, chip index, shard files, store layers."""
    from ...data.chips import ChipStore

    st = D.scene_stats(TF.out_dir() / "naip_scene_stats.parquet")
    items = rows["naip_item_id"].astype(str)
    if not items.isin(st.index).all():
        raise LookError(f"{int((~items.isin(st.index)).sum())} look rows lack a scene-statistics row")
    p50 = st.loc[items, [c for c in st.columns if c.endswith("_p50")]].to_numpy(float)
    if not np.isfinite(p50).all():
        raise LookError("a look row's DOQQ band medians are not finite")
    idx = pd.read_parquet(TF.chip_store() / "index.parquet").drop_duplicates("chip_id").set_index("chip_id")
    ids = rows["naip_chip_id"].astype(str)
    if not ids.isin(idx.index.astype(str)).all() or (idx.loc[ids, "status"] != "ok").any():
        raise LookError("a look chip is not 'ok' in the TF25 chip index")
    shards = set(idx.loc[ids, "shard"].astype(str)) if "shard" in idx.columns else set()
    missing = [s for s in shards if not (TF.chip_store() / "shards" / s).exists()
               and not (TF.chip_store() / s).exists()]
    if missing:
        raise LookError(f"chip shards missing: {missing[:3]}")
    store = ChipStore(TF.chip_store())
    layers = list(store.layers)
    store.close()
    if layers != list(D.NAIP_BANDS):
        raise LookError(f"TF25 chip-store layers {layers} differ from {list(D.NAIP_BANDS)}")
    return {"rows": int(len(rows)), "items": int(items.nunique()), "chips": int(ids.nunique()),
            "shards": sorted(shards), "layers": layers}


# --------------------------------------------------------------------------- environment (F7)
VERSION_PACKAGES = ("torch", "numpy", "pandas", "lightgbm", "scikit-learn", "xgboost", "onnxruntime", "scipy",
                    "pyarrow", "onnx")


def environment(device: bool) -> dict:
    import platform
    from importlib.metadata import version

    import torch

    rec = {"python": platform.python_version(), "host": socket.gethostname(),
           "packages": {p: version(p) for p in VERSION_PACKAGES},
           "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version()}
    if device:
        rec["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        rec["gpu_name"] = torch.cuda.get_device_name(0)
        rec["gpu_uuid"] = str(torch.cuda.get_device_properties(0).uuid)
        rec["driver"] = _driver()
    return rec


def _driver() -> str | None:
    import subprocess

    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
        return q[0].split(",")[-1].strip() if q else None
    except Exception:  # noqa: BLE001
        return None


def verify_environment(expected: dict, *, device: bool) -> None:
    """Refuse unless the packages, CUDA and cuDNN match the FREEZE and, for the look, GPU 9 by UUID (F7)."""
    now = environment(device=device)
    bad = {k: (expected.get(k), now.get(k)) for k in ("python", "torch_cuda", "cudnn") if expected.get(k) != now.get(k)}
    bad.update({p: (expected["packages"].get(p), now["packages"].get(p)) for p in VERSION_PACKAGES
                if expected["packages"].get(p) != now["packages"].get(p)})
    if device:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != LOOK_GPU:
            raise LookError(f"the look runs on GPU {LOOK_GPU} only (CUDA_VISIBLE_DEVICES="
                            f"{os.environ.get('CUDA_VISIBLE_DEVICES')!r})")
        for k in ("gpu_uuid", "gpu_name", "driver"):
            if expected.get(k) != now.get(k):
                bad[k] = (expected.get(k), now.get(k))
    if bad:
        raise LookError(f"environment differs from the FREEZE: {bad}")


# --------------------------------------------------------------------------- selection (entry 23 §23.9)
SEL_TARGETS = ("secchi", "turbidity", "tss")
FIXED_STAMPED = {"secchi": {"S10_tabpfn": "0675c6c5e811", "P3b_densenet_parity_lr1e-4": "3e3ae4cdd305"},
                 "turbidity": {"S8_gbm_parity_mt": "93e3c739c1d4", "P3a_densenet_lr3e-4": "1ceb961a4c60"},
                 "tss": {"S10_tabpfn": "5db544bd7f98", "P3b_densenet_parity_lr1e-4": "afbf6a22414f"}}  # §23.7(a)
# No-TabPFN ruling rev1 (row 646092e919b2), N-2, applied to M7 by the lead (re-review R8): a TabPFN strongest simple
# baseline is replaced by the strongest non-TabPFN simple baseline, by the same §23.7(a) rule on the same registered
# national-validation rows (S1-S9; S11 is the attribution control).
N2_REPLACEMENTS = {"secchi": {"removed": "S10_tabpfn", "by": "S5_gbm_ctx", "row": "41d666b6c7a0", "value": 36.511},
                   "tss": {"removed": "S10_tabpfn", "by": "S8_gbm_parity_mt", "row": "6a6139dd97ba", "value": 90.373}}
FIXED = {"secchi": {"S5_gbm_ctx": "41d666b6c7a0", "P3b_densenet_parity_lr1e-4": "3e3ae4cdd305"},
         "turbidity": {"S8_gbm_parity_mt": "93e3c739c1d4", "P3a_densenet_lr3e-4": "1ceb961a4c60"},
         "tss": {"S8_gbm_parity_mt": "6a6139dd97ba", "P3b_densenet_parity_lr1e-4": "afbf6a22414f"}}
RULE_S_RGBN = {"secchi": "d882e58fe100", "turbidity": "50741018fe5e", "tss": "9d7cfb00c01c"}   # entry 20 column A
ARMS = {"r3dec_cf": "litev2_context_free_seed{s}", "r3dec_cf_mt": "r3dec_cf_mt_seed{s}"}
PIPELINE_ORDER = {"r3dec_cf": 0, "r3dec_cf_mt": 1}     # same network; S6 is one GBM set, S8 nested is five refits
SECCHI_SENTENCE = ("Comparisons are against the published methods for this task and the stamped baselines; TabPFN, a "
                   "general-purpose tabular model not used for this task, was excluded by project decision.")   # N-3
SENTENCE_TARGETS = ("secchi",)                         # rev1's M7 line: the Secchi sentence becomes the N-3 text


def selection(registry: list[dict], fixed: dict = FIXED) -> dict:
    """The fence, then rule S on the per-seed mean, ties within the larger seed range to the smaller pipeline."""
    byid = {r["id"]: r for r in registry}
    per = {}
    for arm, pat in ARMS.items():
        per[arm] = {}
        for t in SEL_TARGETS:
            vals, ids = [], []
            for s in (0, 1, 2):
                hits = sorted((r for r in registry if r.get("experiment") == "lite_r3dec/val_national_per_seed"
                               and r.get("model") == pat.format(s=s) and r.get("target") == t),
                              key=lambda r: r["timestamp"])
                if not hits:
                    raise LookError(f"no per-seed row for {arm} seed {s} {t}")
                vals.append(float(hits[-1]["value"]))
                ids.append(hits[-1]["id"])
            per[arm][t] = {"per_seed": vals, "rows": ids, "mean": float(np.mean(vals)),
                           "range": float(np.max(vals) - np.min(vals))}
    fence, S = {}, {}
    rgbn = {t: float(byid[i]["value"]) for t, i in RULE_S_RGBN.items()}
    for arm in ARMS:
        fence[arm] = {t: {c: {"value": float(byid[i]["value"]), "row": i,
                              "arm_better": per[arm][t]["mean"] < float(byid[i]["value"])}
                          for c, i in fixed[t].items()} for t in SEL_TARGETS}
        fence[arm]["passes_on"] = [t for t in SEL_TARGETS
                                   if fence[arm][t] and all(v["arm_better"] for v in fence[arm][t].values())]
        seeds = [float(np.mean([per[arm][t]["per_seed"][s] / rgbn[t] for t in SEL_TARGETS])) for s in (0, 1, 2)]
        S[arm] = {"S_per_seed_mean": float(np.mean([per[arm][t]["mean"] / rgbn[t] for t in SEL_TARGETS])),
                  "S_per_seed": seeds, "S_seed_range": float(max(seeds) - min(seeds))}
    passing = [a for a in ARMS if fence[a]["passes_on"]]
    out = {"fixed_comparators": {t: sorted(v) for t, v in fixed.items()}, "per_seed": per, "fence": fence,
           "rule_S": S, "rgbn_denominators": rgbn, "passing_fence": passing, "counted_arms": passing[:2]}
    if not passing:
        out.update({"selected": None, "reason": "no arm passes the fence"})
        return out
    best = min(passing, key=lambda a: S[a]["S_per_seed_mean"])
    if len(passing) == 2:
        a, b = passing
        dS = abs(S[a]["S_per_seed_mean"] - S[b]["S_per_seed_mean"])
        tol = max(S[a]["S_seed_range"], S[b]["S_seed_range"])
        out.update({"delta_S": dS, "tie_tolerance_larger_seed_range": tol, "tie": bool(dS <= tol)})
        if dS <= tol:
            best = min(passing, key=lambda x: PIPELINE_ORDER[x])
    out.update({"selected": best, "carrier": f"{best} INT8 seed 0 (scope image, mixed precision; DS-09)",
                "reason": "tie within the larger seed range -> the smaller pipeline" if out.get("tie") else
                "lowest S on the per-seed mean"})
    return out


# --------------------------------------------------------------------------- reproduction (§23.7; F11)
REQUIRED_REFITS = {"S1_train_median": 7, "S2_loc_knn": 7, "S3_loc_season_gbm": 7, "S4_gbm_rgbn": 7,
                   "S5_gbm_ctx": 7, "S7_gbm_parity_unit": 7, "S8_gbm_parity_mt": 7, "S9_gbm_parity_aft": 3,
                   "S11_gbm_stacked": 7}
REFIT_TOL = 0.01


def check_reproduction(rep: dict) -> dict:
    """Every required refit present with its expected cell count, each within tolerance; S8 nested exact."""
    cells = rep["cells"]
    problems = []
    for name, n in REQUIRED_REFITS.items():
        mine = [v for k, v in cells.items() if k.split("/")[0] == name]
        if len(mine) != n:
            problems.append(f"{name}: {len(mine)} cells, expected {n}")
        problems += [f"{name}: |diff| {abs(v['diff']):.4f}" for v in mine if not abs(v["diff"]) <= REFIT_TOL]
    for b in ("national_val", "val_p2"):
        v = rep["s8_nested"].get(b)
        if v is None or not v.get("exact"):
            problems.append(f"S8 nested anchor on {b}: not exact")
    return {"pass": not problems, "problems": problems, "n_required_cells": sum(REQUIRED_REFITS.values())}


# --------------------------------------------------------------------------- registry-backed guards
def registry_entries(prefix: str = PREFIX) -> list[dict]:
    reg = paths.REPO_ROOT / "results" / "registry.jsonl"
    out = []
    if reg.is_file():
        with reg.open() as fh:
            for line in fh:
                if prefix not in line:
                    continue
                r = json.loads(line)
                if str(r.get("experiment", "")).startswith(prefix):
                    out.append(r)
    return out


def scoring_rows() -> list[dict]:
    return [r for r in registry_entries() if r.get("experiment") not in NON_SCORING]


def sealed_row() -> dict | None:
    rows = [r for r in registry_entries() if r.get("experiment") == SEALED_EXP]
    if len(rows) > 1:
        raise LookError(f"{LOOK}: {len(rows)} sealed rows in the registry")
    return rows[0] if rows else None


def load_frozen() -> dict:
    """The FROZEN record (never the candidate), with `_sha256` and `_path` added."""
    if not FREEZE_FILE.is_file():
        raise LookError(f"{FREEZE_FILE.name} does not exist: the look is not frozen")
    rec = json.loads(FREEZE_FILE.read_text())
    if rec.get("status") != "FROZEN" or rec.get("candidate", False):
        raise LookError("the freeze record is not FROZEN")
    for k in ("candidate_sha256", "code_sha256", "files_sha256", "environment", "code_pin"):
        if not rec.get(k):
            raise LookError(f"the freeze record lacks {k}")
    rec["_sha256"] = sha_file(FREEZE_FILE)
    rec["_path"] = str(FREEZE_FILE)
    return rec


def verify_pins(freeze: dict) -> dict:
    """Every pinned file (code, data, artefacts) re-hashed against the freeze; any difference is a hard stop."""
    bad = {}
    for f, want in freeze["files_sha256"].items():
        p = Path(f) if Path(f).is_absolute() else paths.REPO_ROOT / f
        got = sha_file(p) if p.is_file() else "missing"
        if got != want:
            bad[f] = got
    if bad:
        raise LookError(f"{len(bad)} pinned file(s) differ from the freeze: {list(bad)[:5]}")
    return {"n_files": len(freeze["files_sha256"])}


def require_authorisation(freeze: dict) -> dict:
    """The lead's authorisation (F10): a row written by the lead's own tool, naming this FREEZE file's sha256."""
    rel = str(FREEZE_FILE.relative_to(paths.REPO_ROOT))
    for r in reversed(registry_entries(AUTH_EXP)):
        ex = r.get("extra") or {}
        script = str((r.get("code") or {}).get("script") or "")
        if r.get("experiment") == AUTH_EXP and ex.get("written_by") == "lead" and script.endswith(LEAD_TOOL) \
                and (ex.get("sha256") or {}).get(rel) == freeze["_sha256"]:
            return r
    raise LookError("no lead authorisation row (written by the lead's tool) names this FREEZE")


def claim(freeze: dict) -> dict:
    from ...core.registry import log_result

    with signals_blocked():
        n = len(registry_entries())
        if n:
            raise LookError(f"{LOOK}: the registry already holds {n} {PREFIX}* rows; the TF25 look was used")
        look_dir()
        rec = {"look": LOOK, "freeze_file": freeze["_path"], "freeze_sha256": freeze["_sha256"],
               "code_sha256": freeze["code_sha256"], "claimed": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "pid": os.getpid(), "host": socket.gethostname()}
        try:
            _excl_write(marker(), rec)
        except FileExistsError as e:
            raise LookError(f"{LOOK}: already claimed ({marker()})") from e
        log_result(workstream=WS, experiment=CLAIM_EXP, model="lite_tf25_look", metric="look_claimed", value=1.0,
                   split="TF25 claim (single pass)", notes="claim-time row (single-look guard)",
                   extra={"freeze_sha256": freeze["_sha256"], "marker": str(marker()), "pid": rec["pid"],
                          "host": rec["host"], "code_pin": freeze.get("code_pin")})
    return rec


def open_claim(freeze_sha: str) -> bool:
    """True only in the claiming process, between the claim and the seal."""
    m = marker()
    if not m.is_file():
        return False
    rec = json.loads(m.read_text())
    if rec.get("freeze_sha256") != freeze_sha or rec.get("pid") != os.getpid() \
            or rec.get("host") != socket.gethostname():
        return False
    if any((look_dir() / f).exists() for f in ("SCORED.json", "PREDICTIONS_SAVED.json", "ABORTED.json")):
        return False
    return sealed_row() is None and not any(r.get("experiment") == ABORT_EXP for r in registry_entries())


def require_open_claim(freeze: dict) -> None:
    if not open_claim(freeze["_sha256"]):
        raise LookError("TF25 data load refused: no open claim of this freeze in this process")


def _own(path: Path, freeze: dict) -> bool:
    """True if ``path`` exists and was written by this process for this FREEZE (pid, host, FREEZE sha)."""
    if not path.is_file():
        return False
    try:
        rec = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return rec.get("pid") == os.getpid() and rec.get("host") == socket.gethostname() \
        and rec.get("freeze_sha256") == freeze.get("_sha256")


def claimed_by_me(freeze: dict) -> bool:
    """The claim marker exists and this process wrote it (R1: only then may this process write the abort record)."""
    return _own(marker(), freeze)


def scoring_lock_mine(freeze: dict) -> bool:
    """The scoring lock exists and this process wrote it (R1: only then may it record a scoring failure)."""
    return _own(look_dir() / "SCORING.lock", freeze)


def seal(freeze: dict) -> dict:
    from ...core.registry import log_result

    with signals_blocked():
        d = pred_dir()
        if (look_dir() / "PREDICTIONS_SAVED.json").exists() or (d / "SHA256SUMS").exists() or sealed_row() is not None:
            raise LookError(f"{LOOK}: predictions already sealed")
        files = sorted(f for f in d.rglob("*") if f.is_file())
        if not files:
            raise LookError(f"{LOOK}: no predictions to seal")
        sums = {f.relative_to(d).as_posix(): sha_file(f) for f in files}
        for f in files:
            os.chmod(f, 0o444)
        sp = d / "SHA256SUMS"
        fd = os.open(sp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
        with os.fdopen(fd, "w") as fh:
            fh.write("".join(f"{s}  {n}\n" for n, s in sums.items()))
        rec = {"dir": str(d), "n_files": len(files), "sha256sums": sha_file(sp), "freeze_sha256": freeze["_sha256"],
               "saved": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        _excl_write(look_dir() / "PREDICTIONS_SAVED.json", rec)
        log_result(workstream=WS, experiment=SEALED_EXP, model="lite_tf25_look", metric="predictions_sealed",
                   value=1.0, split="TF25 sealed (single pass)",
                   notes="sealed-predictions anchor; labels are joined after this row",
                   extra={**{k: rec[k] for k in ("sha256sums", "freeze_sha256", "n_files", "dir")},
                          "code_pin": freeze.get("code_pin")})
    return rec


def check_sealed(freeze: dict) -> Path:
    """The sealed predictions, usable for scoring once (refused by SCORED.json alone, by a scoring row alone, by a
    scoring lock, and by any modified or unlisted file)."""
    if (look_dir() / "SCORED.json").exists():
        raise LookError(f"{LOOK}: already scored (SCORED.json)")
    if scoring_rows():
        raise LookError(f"{LOOK}: already scored or a scoring attempt exists (registry)")
    if (look_dir() / "SCORING.lock").exists() or (look_dir() / "SCORE_FAILED.json").exists():
        raise LookError(f"{LOOK}: a scoring attempt exists (lock)")
    reg = sealed_row()
    if reg is None or (reg.get("extra") or {}).get("freeze_sha256") != freeze["_sha256"]:
        raise LookError(f"{LOOK}: no sealed row for this freeze")
    if not marker().is_file() or json.loads(marker().read_text()).get("freeze_sha256") != freeze["_sha256"]:
        raise LookError(f"{LOOK}: the claim marker does not name this freeze")
    rec = json.loads((look_dir() / "PREDICTIONS_SAVED.json").read_text())
    d = Path(rec["dir"])
    s_now = sha_file(d / "SHA256SUMS")
    if rec.get("freeze_sha256") != freeze["_sha256"] or s_now != rec["sha256sums"] \
            or s_now != (reg.get("extra") or {}).get("sha256sums"):
        raise LookError(f"{LOOK}: SHA256SUMS differs from the registry anchor")
    listed = set()
    for line in (d / "SHA256SUMS").read_text().splitlines():
        s, n_ = line.split("  ", 1)
        listed.add(n_)
        if sha_file(d / n_) != s:
            raise LookError(f"{LOOK}: sealed prediction {n_} modified")
    extra = sorted(f.relative_to(d).as_posix() for f in d.rglob("*") if f.is_file()
                   and f.relative_to(d).as_posix() not in listed and f.name != "SHA256SUMS")
    if extra:
        raise LookError(f"{LOOK}: unlisted files in the sealed directory: {extra[:5]}")
    return d


def mark_aborted(freeze: dict, error: str) -> None:
    from ...core.registry import log_result

    with signals_blocked():
        try:
            _excl_write(look_dir() / "ABORTED.json", {"aborted": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                                     "error": error[:2000], "freeze_sha256": freeze.get("_sha256")})
        finally:
            log_result(workstream=WS, experiment=ABORT_EXP, model="lite_tf25_look", metric="look_aborted", value=1.0,
                       split="TF25 aborted before sealing", notes="failure after the claim, before the seal",
                       extra={"error": error[:500], "freeze_sha256": freeze.get("_sha256")})


def start_scoring(freeze: dict) -> dict:
    """F3: an O_EXCL SCORING.lock, then a `score_started` row (a scoring row: any second attempt fails closed)."""
    from ...core.registry import log_result

    with signals_blocked():
        rec = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "pid": os.getpid(), "host": socket.gethostname(),
               "freeze_sha256": freeze["_sha256"]}
        try:
            _excl_write(look_dir() / "SCORING.lock", rec)
        except FileExistsError as e:
            raise LookError(f"{LOOK}: a scoring attempt exists (SCORING.lock)") from e
        log_result(workstream=WS, experiment=SCORE_STARTED_EXP, model="lite_tf25_look", metric="score_started",
                   value=1.0, split="TF25 scoring (single attempt)", notes="scoring lock taken; labels follow",
                   extra={"freeze_sha256": freeze["_sha256"], "code_pin": freeze.get("code_pin")})
    return rec


def mark_score_failed(freeze: dict, error: BaseException, counts: dict) -> None:
    from ...core.registry import log_result

    with signals_blocked():
        try:
            _excl_write(look_dir() / "SCORE_FAILED.json", {"failed": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                                          "error_class": type(error).__name__, "counts": counts,
                                                          "freeze_sha256": freeze.get("_sha256")})
        finally:
            log_result(workstream=WS, experiment=SCORE_FAILED_EXP, model="lite_tf25_look", metric="score_failed",
                       value=1.0, split="TF25 scoring failed (a re-run needs a lead ruling)",
                       notes="scoring failed after the lock; counts only",
                       extra={"error_class": type(error).__name__, "counts": counts,
                              "freeze_sha256": freeze.get("_sha256")})


def anchor_files(files: list[Path]) -> dict:
    """F14: hash the score artefacts, set them 0444, return {name: sha256}."""
    out = {}
    for f in files:
        out[f.name] = sha_file(f)
        os.chmod(f, 0o444)
    return out


def mark_scored(summary: dict) -> None:
    _excl_write(look_dir() / "SCORED.json", {"scored": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **summary})


__all__ = ["LOOK", "PREFIX", "CLAIM_EXP", "SEALED_EXP", "ABORT_EXP", "SCORE_STARTED_EXP", "SCORE_FAILED_EXP",
           "SCORE_EXP", "COMPARE_EXP", "SEED_EXP", "AUTH_EXP", "LEAD_TOOL", "FREEZE_FILE", "CANDIDATE_FILE",
           "EXCLUSION_FILE", "STRATA", "PRIMARY", "UID_PREFIX", "LOOK_GPU", "LookError", "look_dir", "pred_dir",
           "marker", "sha_file", "install_handlers", "signals_blocked", "claimed_by_me", "scoring_lock_mine", "reserved_water_bodies", "look_rows",
           "s2_guard", "look_pairs", "look_chips", "look_scene", "look_features", "feature_guard", "precheck",
           "VERSION_PACKAGES", "environment", "verify_environment", "SEL_TARGETS", "FIXED_STAMPED", "FIXED",
           "RULE_S_RGBN", "ARMS", "N2_REPLACEMENTS", "SECCHI_SENTENCE", "SENTENCE_TARGETS", "selection", "REQUIRED_REFITS",
           "REFIT_TOL", "check_reproduction", "registry_entries", "scoring_rows", "sealed_row", "load_frozen",
           "verify_pins", "require_authorisation", "claim", "open_claim", "require_open_claim", "seal",
           "check_sealed", "mark_aborted", "start_scoring", "mark_score_failed", "anchor_files", "mark_scored"]
