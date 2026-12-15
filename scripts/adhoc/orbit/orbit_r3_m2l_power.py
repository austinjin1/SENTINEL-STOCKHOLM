#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The binding MDE80 of the look ``M2L/test`` (orbit_round3_amendment.md §6.5 "Binding status"; lead ruling O41 Q5,
``docs/preregistration/orbit_round3_lead_ruling_o41_m2l_design_20261214.md``). It is computed ONCE, before the
Test-L freeze, and the lead stamps it before the candidate. Development only: validation rows, never a test row.

**Cell (O41 Q5 (a)).** The NATURAL Landsat validation cell: K2's cell of O24 (``landsat_cell`` of
``orbit_r3_atlas_selection.py``: AquaCorr rows of dev_v6a, role val, L5 / L7 / L8 / L9, dated ≤ 2023-12-31, in-lake,
not buffer-excluded), every labelled row of the target (:data:`N_LABELLED`: 14,632 chl-a, 33,421 Secchi). The labels
are K2's (``tab.y_log`` of the Atlas table, loaded as K2 loaded it). Every labelled row must carry a finite Atlas and
a finite prediction of every claim comparator (K2's L-2 reading); otherwise the run is refused.

**Arm.** Atlas, the reported 3-unit ensemble (``units.point_predictions`` level ``arm``: the equal-weight average of
the 3 seed-unit mixtures of the 9 ``main`` networks, point = the mixture median), from the stored per-network
``preds.npz`` (kind ``aq``), assembled by K2's ``assemble_atlas`` after each file is checked against the sha256 K2
recorded (k2.json ``extra.atlas_preds_sha256``).

**Claim comparators (O41 Q1)** = ``claims_l.CLAIM_COMPARATORS``: chl-a {gbm_pooled, gbm_viewA, gbm_hist (the O44
deterministic refit), mdn_b_acolite, mdn_b_hist, r10 (re-formed per O44), hanly}; Secchi the same + rubin.
- The six bundle comparators: the validation predictions the materialisation saved (``val_preds.npz`` of
  ``sentinel_runs/orbit/v3/comparators_L``). The bundle's ``SHA256SUMS`` is verified (``cmp_bundle_l.load``) and its
  own sha256 must be :data:`BUNDLE_SUMS_SHA256` and ``val_preds.npz`` must be at :data:`VAL_PREDS_FILE_SHA256` (both
  as accepted by the lead's ruling O45); each prediction array must equal its content sha256
  (:data:`VAL_PREDS_SHA256`, from the reviewed dry run ``dry3``); R-10 must equal ``average_log10(mdn_b_hist,
  gbm_hist)``; the manifest must carry the O44 chl-a gbm_hist bag and the re-formed R-10.
- D3 (Hanly, Rubin): ``sentinel_runs/orbit/v3/d3rf/<paper>_<target>/k2_preds.parquet`` (natural units), each at the
  ``preds_sha256`` of its ``orbit_round3/d3_rf`` registry rows and at :data:`D3_PREDS_SHA256`; its rows must be exactly
  the cell's labelled rows, with the same role block and sensor, and labels equal to K2's.

**Statistic (O41 Q5 (b)), the look's own functions.** For each claim comparator c:
- the paired difference MdSA(Atlas) − MdSA(c) on the cell's labelled rows, and its role-block cluster bootstrap,
  B = 10,000, seed 0 (``claims_l.N_BOOT`` / ``claims_l.SEED``): the draws are those of ``orbit_v2.claims.paired``
  (``evaluate._boot_indices`` over the role blocks, ``evaluate.mdsa_log10``), and :func:`paired_with_se` checks that
  ``claims.paired`` reproduces the point difference, both percentile limits and the p-value from them exactly;
- SE = the sample SD (ddof 1, as ``scripts/train/orbitv2_power.py``) of the B draws;
- MDE80 = ``claims_l.mde80(SE, B_val, B_test)`` = (z₀.₉₈₇₅ + 0.8416) × SE × √B_val / √B_test, with B_val
  the role blocks of the target's labelled cell rows and B_test = ``claims_l.B_TEST`` (245 chl-a, 229 Secchi;
  O41 Q5 (c)).
- The binding MDE80 of a target is the largest over EVERY claim comparator. The target is confirmatory only if it is
  ≤ its committed effect (``claims_l.EFFECTS``: 5.0 chl-a, 3.5 Secchi); otherwise descriptive (A3, D1). Holm stays at
  2. The status is derived by ``claims_l.binding_status`` itself, from the freeze-format entry this script writes, so
  the look and this script compute the same thing.

**Modes.**
- ``--dry-run --out DIR``: compute into a scratch directory (refused under ``sentinel_runs``) and print. No registry
  row. ``--bundle DIR`` may point at a scratch bundle (e.g. the reviewed dry run); every check still applies.
- ``--write --register`` (the one real run; both flags, so that no real run goes unregistered, O23 R-3): on entry
  ``codepin.require_code_pin`` (P3-1); refused if any ``orbit_round3/m2l_binding_mde`` row exists or the output exists;
  the bundle, D3 and Atlas files are verified by hash; then the control row ``run_started`` is written BEFORE any
  validation row is read (as ``orbit_r3_atlas_selection.start_run``); then ``sentinel_runs/orbit/v3/m2l_power/
  binding_mde.json`` is written once (O_EXCL, 0444) with every input sha256; then one registry row per (target, claim
  comparator) and one status row per target.

    python -B scripts/adhoc/orbit/orbit_r3_m2l_power.py --dry-run --out <scratch>/m2l_power/dry
    python -B scripts/adhoc/orbit/orbit_r3_m2l_power.py --write --register
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "4"
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.models.orbit import evaluate as E  # noqa: E402
from sentinel.models.orbit_v2 import claims as CL  # noqa: E402
from sentinel.models.orbit_v3 import claims_l as CLL  # noqa: E402
from sentinel.models.orbit_v3 import cmp_bundle_l as BL  # noqa: E402

SCRIPT_REL = "scripts/adhoc/orbit/orbit_r3_m2l_power.py"
EXPERIMENT = "orbit_round3/m2l_binding_mde"
WORKSTREAM = "M2-orbit"
ARM = CLL.ARM
SPLIT = "landsat_val_le2023"
FORMAT = "orbit_r3_m2l_binding_mde/1"
RULINGS = ("orbit_round3_amendment.md §6.5", "O41 Q1 / Q5 (orbit_round3_lead_ruling_o41_m2l_design_20261214.md)",
           "O44 (orbit_round3_lead_ruling_o44_gbm_hist_refit_20261214.md)", "O24-O26 (orbit_round3_lead_rulings_06.md)",
           "O45 (orbit_round3_lead_ruling_o45_bundle_acceptance_20261214.md, row 3ad07af16478)")
OUT_DIR = paths.RUNS_ROOT / "orbit" / "v3" / "m2l_power"
OUT_NAME = "binding_mde.json"
OUT_FILE = OUT_DIR / OUT_NAME

# O41 Q5 (b): B = 10,000, seed 0 — the look's constants, checked against the ruling
N_BOOT, SEED = 10_000, 0
SE_DDOF = 1
if (CLL.N_BOOT, CLL.SEED) != (N_BOOT, SEED):
    raise RuntimeError(f"claims_l has B={CLL.N_BOOT}, seed={CLL.SEED}; O41 Q5 fixes B={N_BOOT}, seed={SEED}")
TARGETS = CLL.FAMILY                                          # ("chla", "secchi")
N_LABELLED = {"chla": 14_632, "secchi": 33_421}               # O41 Q5 (a): the K2 cell's labelled rows
LABEL_ATOL = 1e-9                                             # log10: D3's natural label vs K2's y_log

# The comparator script (its K2 helpers are reused), loaded by path at the sha256 of the lead's stamp row
# 79fd5fea4b0b (m2l_comparators_code_pin_stamp); it in turn loads K2's selection script at K2's sha256.
CMP_SCRIPT_REL = "scripts/adhoc/orbit/orbit_r3_m2l_comparators.py"
CMP_SCRIPT_SHA256 = "2dd186941ffc522b0d02ea4f31060dafa03fa461922b186fc8003102dfab9cd9"
# review F-1 (2026-12-14): both scripts are loaded by path, so the code pin covers this script AND their import
# closures (the table/label loaders orbit_v2/devm.py, orbit_v2/arm.py, ...), as the O44 driver's pin does
K2_SCRIPT_REL = "scripts/adhoc/orbit/orbit_r3_atlas_selection.py"
PIN_ENTRIES = (SCRIPT_REL, CMP_SCRIPT_REL, K2_SCRIPT_REL)

# The materialised bundle (O41 Q2) as ACCEPTED by the lead's ruling O45 (stamp row 3ad07af16478,
# orbit_round3_lead_ruling_o45_bundle_acceptance_20261214.md): the --write bundle's SHA256SUMS, and its val_preds.npz,
# byte-identical to the reviewed dry run dry3's.
BUNDLE_DIR = paths.RUNS_ROOT / "orbit" / "v3" / "comparators_L"
BUNDLE_SUMS_SHA256 = "8a817e6b97e9266de5d1fd93c37a517a99fc713aa6b080452003e7b815668601"
VAL_PREDS = "val_preds.npz"
VAL_PREDS_FILE_SHA256 = "f394936764ab48b36f468cbe601661a4de05249e4a6e7abb3f5cb40efe2cdebc"
# Content sha256 (cmp_bundle_l.sha256_preds) of each comparator's K2-cell predictions in the reviewed dry run's
# val_preds.npz (44,702 cell rows, table order). Independent of the zip container and of the run mode.
VAL_PREDS_SHA256 = {
    "chla__gbm_pooled": "1eabcfd784ae1cd9dce88cdc70fee914c62f202381e0feb9a3ec341f4084fe7a",
    "chla__gbm_viewA": "a4d96e81964d869c4875e915897da3de78c757495ca37081eb91f97e56de1899",
    "chla__gbm_hist": "763c1b59beed51a244211d480e1289ef158e12d52df11fcb357e3d93ead24f7c",
    "chla__mdn_b_acolite": "51c7c54a8a4de1a58f56d0b4f73fd91774df8e83572d73ad2acfa5e221658a2f",
    "chla__mdn_b_hist": "9c39850f1b8cf74e294c90f62f8573f3162c5f1b46d4635e6117a9d46d8307f5",
    "chla__r10": "6a491fb77db4c7a1aafffc825caa67e1455b74a1af6ae44cffb8d7ea3358315b",
    "secchi__gbm_pooled": "571787bee3dcbbcec6b8c3294f793b79e7140cf338ca13b9fd05eeb57344e2cd",
    "secchi__gbm_viewA": "ca7390535a2075fe9463c11531b96fb41e997929255766d0ad24dc8524cddd13",
    "secchi__gbm_hist": "391c355be43ad9c7f5b96e78a03a85c81bafeedf2b36cdebc737d5f591bfcdea",
    "secchi__mdn_b_acolite": "c9601945a4ae3202299a05d515818d4495d3324e3f835e269bf02bbaddeb9393",
    "secchi__mdn_b_hist": "57fa15b570052ff7a064146dbf286f872310f725f503cab99ca750edb444a7ff",
    "secchi__r10": "07d22c0663eaeeaaba2a80a27be49a46436937e57473a2c3aadc8b9483073c3c",
}
O44_GBM_HIST_SHA256 = "bd4d90b099c0883c1697a97b9754a0999cc758726fe7c1b8ba9bdb39d6448ab2"   # O44 chl-a bag (whole table)

# D3 (O40, O41 Q1): k2_preds.parquet of each (paper, target), at the preds_sha256 of its registry rows
D3_ROOT = paths.RUNS_ROOT / "orbit" / "v3" / "d3rf"
D3_EXPERIMENT = "orbit_round3/d3_rf"
D3_MODEL = {"hanly": "rf_after_hanly2025", "rubin": "rf_after_rubin2021"}
D3_PREDS_SHA256 = {
    ("chla", "hanly"): "683f95f230c053d03c0e6180b579e2d5056b5b55967787415fc79413c4ebb0e3",
    ("secchi", "hanly"): "6c4c14477e370daedd209329d74b6df5ce302ba19fd3412b58639bd8198a3882",
    ("secchi", "rubin"): "9ef3a9df7c98273b68d250178d8b14d96ee5443fa9a8c2086c062079c06847e4",
}
ATLAS_ROOT = paths.RUNS_ROOT / "orbit" / "v3" / "atlas"


class PowerError(RuntimeError):
    pass


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(p) -> str:
    return BL.sha256_file(p)


# ------------------------------------------------------------------------------------------------ statistic
def boot_draws(y, pa, pbs: dict, groups, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """{c: [n_boot]} draws of MdSA(a) − MdSA(c) — the expression and the draws of ``orbit_v2.claims.paired``
    (``evaluate._boot_indices`` over ``groups``; ``evaluate.mdsa_log10`` of the log10 errors). One set of resampled
    blocks serves every comparator, as each ``paired`` call with the same groups, B and seed draws the same blocks."""
    y, pa = np.asarray(y, float), np.asarray(pa, float)
    ea = pa - y
    eb = {c: np.asarray(p, float) - y for c, p in pbs.items()}
    out = {c: np.empty(int(n_boot)) for c in pbs}
    for k, ix in enumerate(E._boot_indices(np.asarray(groups), n_boot, seed)):
        ma = E.mdsa_log10(ea[ix])
        for c, e in eb.items():
            out[c][k] = ma - E.mdsa_log10(e[ix])
    return out


def paired_with_se(y, pa, pb, groups, draws, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """``claims.paired`` (the look's paired comparison) plus the bootstrap SE of its draws. Refused unless ``paired``
    reproduces the point difference, the percentile limits and the +1-corrected p-value of ``draws`` exactly, i.e.
    ``draws`` are the look's own bootstrap."""
    d = np.asarray(draws, float)
    if d.shape != (int(n_boot),) or not np.isfinite(d).all():
        raise PowerError(f"{len(d)} bootstrap draws or a non-finite draw (B = {n_boot})")
    pr = CL.paired(y, pa, pb, groups, n_boot=n_boot, seed=seed)
    lo, hi = np.quantile(d, [0.025, 0.975])
    p = min(1.0, 2 * min((int((d <= 0).sum()) + 1) / (n_boot + 1), (int((d >= 0).sum()) + 1) / (n_boot + 1)))
    ea, eb = np.asarray(pa, float) - np.asarray(y, float), np.asarray(pb, float) - np.asarray(y, float)
    diff = float(E.mdsa_log10(ea) - E.mdsa_log10(eb))
    if (pr["diff"], pr["ci_low"], pr["ci_high"], pr["p_value"]) != (diff, float(lo), float(hi), float(p)):
        raise PowerError("claims.paired does not reproduce the bootstrap draws: the SE would not be the look's")
    return {**pr, "se": float(d.std(ddof=SE_DDOF)), "mdsa_arm": float(E.mdsa_log10(ea)),
            "mdsa_comparator": float(E.mdsa_log10(eb)), "seed": int(seed)}


def target_rows(target: str, y, arm, comps: dict, blocks, *, n_boot: int = N_BOOT, seed: int = SEED) -> list[dict]:
    """One record per claim comparator of ``target`` (exactly ``claims_l.CLAIM_COMPARATORS[target]``)."""
    want = list(CLL.CLAIM_COMPARATORS[target])
    if sorted(comps) != sorted(want):
        raise PowerError(f"{target}: comparators {sorted(comps)}; O41 Q1 requires exactly {sorted(want)}")
    y, arm, blocks = np.asarray(y, float), np.asarray(arm, float), np.asarray(blocks)
    n = len(y)
    if not n or len(arm) != n or len(blocks) != n or any(len(np.asarray(comps[c])) != n for c in want):
        raise PowerError(f"{target}: arrays of different lengths or no row")
    ok = np.isfinite(y) & np.isfinite(arm)
    for c in want:
        ok &= np.isfinite(np.asarray(comps[c], float))
    if not ok.all():
        raise PowerError(f"{target}: {int((~ok).sum())} labelled row(s) lack a finite label, Atlas or comparator "
                         "prediction; the natural cell is every labelled row (O26 / L-2)")
    n_val = int(pd.Series(blocks).nunique())
    b_test = int(CLL.B_TEST[target])
    draws = boot_draws(y, arm, {c: comps[c] for c in want}, blocks, n_boot, seed)
    rows = []
    for c in want:
        pr = paired_with_se(y, arm, np.asarray(comps[c], float), blocks, draws[c], n_boot, seed)
        sd_block = pr["se"] * math.sqrt(n_val)
        rows.append({"target": target, "comparator": c, "se": pr["se"], "sd_block": sd_block, "n_blocks_val": n_val,
                     "b_test": b_test, "mde80": float(CLL.mde80(pr["se"], n_val, b_test)), "val_diff": pr["diff"],
                     "ci_low": pr["ci_low"], "ci_high": pr["ci_high"], "p_value": pr["p_value"],
                     "mdsa_atlas": pr["mdsa_arm"], "mdsa_comparator": pr["mdsa_comparator"], "n_rows": int(n),
                     "n_clusters": int(pr["n_clusters"]), "n_boot": int(pr["n_boot"]), "seed": int(seed)})
    return rows


def binding_entry(target: str, rows: list[dict]) -> dict:
    """The freeze entry of ``claims_l.binding_status`` for one target (``confirmatory`` from the max over every claim
    comparator; ``binding_status`` re-derives and checks it)."""
    rs = [r for r in rows if r["target"] == target]
    se = {r["comparator"]: float(r["se"]) for r in rs}
    m = {r["comparator"]: float(r["mde80"]) for r in rs}
    if len(se) != len(rs) or sorted(se) != sorted(CLL.CLAIM_COMPARATORS[target]):
        raise PowerError(f"{target}: rows must name each O41 Q1 claim comparator once")
    nv = {int(r["n_blocks_val"]) for r in rs}
    if len(nv) != 1:
        raise PowerError(f"{target}: the comparators disagree on B_val {sorted(nv)}")
    worst = max(m.values())
    return {"se": se, "n_blocks_val": nv.pop(), "b_test": int(CLL.B_TEST[target]), "mde80": m,
            "committed_effect": float(CLL.EFFECTS[target]), "confirmatory": bool(worst <= CLL.EFFECTS[target])}


def summarise(rows: list[dict]) -> dict:
    """{"binding_mde": freeze entries, "status": claims_l.binding_status of them, "per_target": ...}."""
    entries = {t: binding_entry(t, rows) for t in TARGETS}
    status = CLL.binding_status({"binding_mde": entries})
    per = {}
    for t in TARGETS:
        st = status[t]
        per[t] = {"binding_mde80": float(st["max_mde80"]), "driving_comparator": st["driving_comparator"],
                  "committed_effect": float(st["effect"]), "status": st["status"],
                  "confirmatory": st["status"] == "confirmatory", "n_blocks_val": entries[t]["n_blocks_val"],
                  "b_test": entries[t]["b_test"], "comparators": list(CLL.CLAIM_COMPARATORS[t])}
    return {"binding_mde": entries, "status": status, "per_target": per}


def method() -> dict:
    return {"n_boot": N_BOOT, "seed": SEED, "se_ddof": SE_DDOF, "z_alpha": CLL.Z_ALPHA, "z_power": CLL.Z_POWER,
            "b_test": dict(CLL.B_TEST), "committed_effects": dict(CLL.EFFECTS), "holm_divisor": CLL.DIVISOR,
            "estimand": "natural: every labelled row of the K2 Landsat validation cell (O41 Q5 (a))",
            "difference": "MdSA(Atlas 3-unit ensemble) - MdSA(claim comparator), log10 errors (negative: Atlas better)",
            "bootstrap": "orbit_v2.claims.paired: role-block cluster bootstrap (evaluate._boot_indices), reproduced "
                         "exactly (point, percentile limits, p)",
            "se": f"sample SD (ddof {SE_DDOF}) of the B bootstrap draws",
            "sd_block": "SE x sqrt(B_val), B_val = role blocks of the target's labelled cell rows",
            "mde80": "claims_l.mde80: (z_0.9875 + 0.8416) x SD_block / sqrt(B_test)",
            "binding": "max over every O41 Q1 claim comparator; confirmatory iff <= committed effect "
                       "(claims_l.binding_status)"}


# ------------------------------------------------------------------------------------------------ inputs
def load_cmp_script(path: Path = REPO / CMP_SCRIPT_REL, sha: str = CMP_SCRIPT_SHA256):
    got = sha256_file(path)
    if got != sha:
        raise PowerError(f"{path}: sha256 {got[:12]}…, the stamped comparator script is {sha[:12]}…")
    spec = importlib.util.spec_from_file_location("_orbit_r3_m2l_comparators_stamped", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def verify_bundle_files(bundle_dir, *, sums_sha256: str = BUNDLE_SUMS_SHA256,
                        val_preds_sha256: str = VAL_PREDS_FILE_SHA256) -> dict:
    """Hash checks only (no prediction is read): ``SHA256SUMS`` verifies every file, its own sha256 is the pinned one
    (O45), ``val_preds.npz`` is at its pinned sha256 (O45), the parity record passed, and the manifest names the O41 Q1 bundle comparators with O44's chl-a gbm_hist bag
    and re-formed R-10."""
    try:
        b = BL.load(bundle_dir)
    except BL.BundleError as e:
        raise PowerError(f"comparator bundle: {e}") from None
    if b["sha256sums_sha256"] != sums_sha256:
        raise PowerError(f"comparator bundle: SHA256SUMS {b['sha256sums_sha256'][:12]}…, "
                         f"pinned {sums_sha256[:12]}…")
    if VAL_PREDS not in b["sha256sums"] or "parity.json" not in b["sha256sums"]:
        raise PowerError(f"comparator bundle: {VAL_PREDS} or parity.json is not listed in SHA256SUMS")
    if b["sha256sums"][VAL_PREDS] != val_preds_sha256:
        raise PowerError(f"comparator bundle: {VAL_PREDS} {b['sha256sums'][VAL_PREDS][:12]}…, pinned "
                         f"{val_preds_sha256[:12]}… (O45)")
    d, man = Path(b["dir"]), b["manifest"]
    par = json.loads((d / "parity.json").read_text())
    if par.get("passed") is not True or not all(v is True for v in (par.get("checks") or {}).values()):
        raise PowerError("comparator bundle: its parity record did not pass")
    for t in TARGETS:
        if sorted((man.get("comparators") or {}).get(t, {})) != sorted(BL.COMPARATORS):
            raise PowerError(f"comparator bundle: {t} does not hold exactly {BL.COMPARATORS}")
        if sorted(BL.COMPARATORS) != sorted(c for c in CLL.CLAIM_COMPARATORS[t] if c not in CLL.D3_COMPARATORS[t]):
            raise PowerError(f"{t}: the bundle comparators are not O41 Q1's non-D3 claim comparators")
    o44 = (man.get("o44") or {}).get("chla__gbm_hist") or {}
    if o44.get("rule") != "o44_deterministic" or o44.get("expected_sha256") != O44_GBM_HIST_SHA256 \
            or man["comparators"]["chla"]["r10"].get("o44_reformed") is not True:
        raise PowerError("comparator bundle: the chl-a gbm_hist is not O44's deterministic bag, or R-10 not re-formed")
    return {"dir": str(d), "sha256sums_sha256": b["sha256sums_sha256"], "val_preds_sha256": b["sha256sums"][VAL_PREDS],
            "manifest_sha256": b["sha256sums"].get(BL.MANIFEST), "parity_sha256": b["sha256sums"]["parity.json"],
            "parity_mode": par.get("mode")}


def load_val_preds(bundle_dir, file_sha256: str, *, content_sha256: dict = VAL_PREDS_SHA256) -> dict:
    """The bundle's K2-cell predictions, after the file is re-hashed (SHA256SUMS entry) and every array equals its
    pinned content sha256; R-10 = average_log10(mdn_b_hist, gbm_hist) exactly."""
    from sentinel.models.orbit_v2 import comparators as CMP

    f = Path(bundle_dir) / VAL_PREDS
    if sha256_file(f) != file_sha256:
        raise PowerError(f"{f}: changed since SHA256SUMS was verified")
    with np.load(f) as z:
        out = {"kind": z["kind"].astype(str), "key": z["key"].astype(str), "sensor": z["sensor"].astype(str),
               "pred": {t: {c: np.asarray(z[f"pred_{t}__{c}"], float) for c in BL.COMPARATORS} for t in TARGETS}}
        names = sorted(k for k in z.files if k.startswith("pred_"))
    if names != sorted(f"pred_{k}" for k in content_sha256):
        raise PowerError(f"{VAL_PREDS}: arrays {names} differ from the pinned set")
    for t in TARGETS:
        for c in BL.COMPARATORS:
            if BL.sha256_preds(out["pred"][t][c]) != content_sha256[f"{t}__{c}"]:
                raise PowerError(f"{VAL_PREDS}: {t}/{c} differs from the reviewed bundle's predictions")
        r10 = CMP.average_log10(out["pred"][t]["mdn_b_hist"], out["pred"][t]["gbm_hist"])
        if not np.array_equal(r10, out["pred"][t]["r10"], equal_nan=True):
            raise PowerError(f"{VAL_PREDS}: {t} R-10 is not average_log10(mdn_b_hist, gbm_hist)")
    return out


def d3_pairs() -> list[tuple[str, str]]:
    return [(t, p) for t in TARGETS for p in CLL.D3_COMPARATORS[t]]


def d3_path(target: str, paper: str, root: Path | None = None) -> Path:
    return Path(D3_ROOT if root is None else root) / f"{paper}_{target}" / "k2_preds.parquet"


def verify_d3_files(registry_rows: list[dict], root: Path | None = None, *, expected: dict = D3_PREDS_SHA256) -> dict:
    """Each D3 k2_preds.parquet is at the preds_sha256 of every ``orbit_round3/d3_rf`` row of its model and target,
    and at the pinned sha256. Hash checks only."""
    if sorted(expected) != sorted(d3_pairs()):
        raise PowerError(f"D3: pinned pairs {sorted(expected)}, O41 Q1 needs {sorted(d3_pairs())}")
    out = {}
    for t, p in d3_pairs():
        f = d3_path(t, p, root)
        if not f.is_file():
            raise PowerError(f"D3 {p}/{t}: {f} missing")
        rows = [r for r in registry_rows if r.get("experiment") == D3_EXPERIMENT and r.get("model") == D3_MODEL[p]
                and r.get("target") == t]
        reg = {(r.get("extra") or {}).get("preds_sha256") for r in rows}
        k2r = [r for r in rows if r.get("metric") == "k2_cell_mdsa"]
        if not rows or len(reg) != 1 or len(k2r) != 1:
            raise PowerError(f"D3 {p}/{t}: {len(rows)} registry row(s), {len(k2r)} k2_cell_mdsa row(s), "
                             f"preds_sha256 {sorted(map(str, reg))}")
        got = sha256_file(f)
        want = reg.pop()
        if got != want or got != expected[(t, p)]:
            raise PowerError(f"D3 {p}/{t}: {f.name} sha256 {got[:12]}…, registry {str(want)[:12]}…, "
                             f"pinned {expected[(t, p)][:12]}…")
        if str(f) not in (k2r[0].get("artifacts") or []):
            raise PowerError(f"D3 {p}/{t}: the registry row does not name {f}")
        out[f"{p}_{t}"] = {"path": str(f), "sha256": got, "registry_row": k2r[0]["id"],
                           "registry_k2_cell_mdsa": float(k2r[0]["value"]), "registry_n": int(k2r[0]["n"])}
    return out


def d3_aligned(rec: dict, path: Path, keys, blocks, sensors, y_log) -> np.ndarray:
    """log10 D3 predictions on the cell's labelled rows (``keys`` = matchup ids, table order). The parquet must hold
    exactly these rows (same role block, sensor and label) and reproduce its registered K2 MdSA."""
    from sentinel.models.orbit_v3 import d3rf as D3

    if sha256_file(path) != rec["sha256"]:
        raise PowerError(f"{path}: changed since it was verified")
    d = pd.read_parquet(path)
    if d.matchup_id.duplicated().any():
        raise PowerError(f"{path}: a duplicated matchup_id")
    d = d.set_index(d.matchup_id.astype(np.int64).astype(str))
    keys = np.asarray(keys, str)
    if len(d) != len(keys) or set(d.index) != set(keys):
        raise PowerError(f"{path}: {len(d)} rows, not exactly the cell's {len(keys)} labelled rows")
    d = d.loc[keys]
    if not (d.block.astype(str).to_numpy() == np.asarray(blocks, str)).all():
        raise PowerError(f"{path}: a role block differs from the table's")
    if not (d.sensor.astype(str).to_numpy() == np.asarray(sensors, str)).all():
        raise PowerError(f"{path}: a sensor differs from the table's")
    yv, pv = d.y.to_numpy(float), d.pred.to_numpy(float)
    if not (np.isfinite(pv).all() and (pv > 0).all() and (yv > 0).all()):
        raise PowerError(f"{path}: a non-finite or non-positive prediction or label")
    dl = float(np.max(np.abs(np.log10(yv) - np.asarray(y_log, float))))
    if not dl <= LABEL_ATOL:
        raise PowerError(f"{path}: labels differ from K2's by {dl:.3g} log10 (> {LABEL_ATOL})")
    if D3.mdsa(pv, yv) != rec["registry_k2_cell_mdsa"] or len(yv) != rec["registry_n"]:
        raise PowerError(f"{path}: does not reproduce its registered K2 MdSA")
    rec["max_abs_label_diff_log10"] = dl
    return np.log10(pv)


def verify_atlas_files(SEL, k2: dict, root: Path | None = None) -> dict:
    """Each network's preds.npz at the sha256 K2 recorded (k2.json extra.atlas_preds_sha256)."""
    root = ATLAS_ROOT if root is None else root
    want = k2["extra"]["atlas_preds_sha256"]
    have = SEL.atlas_preds_sha256(root)
    if have != want:
        raise PowerError(f"Atlas preds differ from K2's record: {sorted(k for k in want if have.get(k) != want[k])}")
    return have


def arm_predictions(asm: dict, df: pd.DataFrame, targets=TARGETS) -> dict:
    """{target: [N table rows] log10} of the reported model (``units.point_predictions`` level ``arm``), mapped to
    the table rows as K2's ``unit_predictions`` maps the units."""
    from sentinel.models.orbit_v2 import units as U

    pts = U.point_predictions(asm, levels=("arm",))
    if list(pts) != ["arm"]:
        raise PowerError("no arm-level prediction")
    p = pts["arm"][1]
    pos = pd.Series(np.arange(len(asm["row_id"])), index=asm["row_id"])
    kind = asm["meta"]["row_kind"]
    ix = np.where(df.kind.to_numpy(str) == kind, pos.reindex(df.key.to_numpy(str)).fillna(-1).to_numpy(np.int64), -1)
    out = {}
    for t in targets:
        v = np.full(len(df), np.nan)
        v[ix >= 0] = p[ix[ix >= 0], asm["targets"].index(t)]
        out[t] = v
    return out


def assemble_cell(tab, cell: np.ndarray, arm: dict, val: dict, d3_files: dict) -> dict:
    """{target: {"y", "blocks", "arm", "comps", "keys"}} on the cell's labelled rows (table order)."""
    df = tab.df
    kc, keyc = df.kind.to_numpy(str)[cell], df.key.to_numpy(str)[cell]
    if not (np.array_equal(val["kind"], kc) and np.array_equal(val["key"], keyc)
            and np.array_equal(val["sensor"], df.sensor.to_numpy(str)[cell])):
        raise PowerError(f"{VAL_PREDS}: its rows are not the K2 cell rows of the table, in table order")
    if (np.asarray(kc) != "aq").any() or (df.role.astype(str).to_numpy()[cell] != "val").any():
        raise PowerError("a K2 cell row is not a validation AquaCorr row")
    out = {}
    for t in TARGETS:
        y = tab.y_log[:, tab.targets.index(t)]
        lab_c = np.isfinite(y[cell])                      # within-cell mask
        if int(lab_c.sum()) != N_LABELLED[t]:
            raise PowerError(f"{t}: {int(lab_c.sum())} labelled cell rows; O41 Q5 (a) names {N_LABELLED[t]}")
        lab = np.zeros(len(df), bool)
        lab[np.flatnonzero(cell)[lab_c]] = True
        blocks = df.block.astype(str).to_numpy()[lab]
        comps = {c: val["pred"][t][c][lab_c] for c in BL.COMPARATORS}
        for p in CLL.D3_COMPARATORS[t]:
            rec = d3_files[f"{p}_{t}"]
            comps[p] = d3_aligned(rec, Path(rec["path"]), keyc[lab_c], blocks, df.sensor.to_numpy(str)[lab], y[lab])
        out[t] = {"y": y[lab], "blocks": blocks, "arm": arm[t][lab], "comps": comps, "keys": keyc[lab_c],
                  "lab": lab}
    return out


def k2_crosscheck(cellt: dict, units: dict, k2: dict) -> dict:
    """K2 reproduced on the same rows: each seed unit's natural MdSA equals k2.json's exactly (same networks, rows and
    labels), and so does every GBM comparator whose bag is K2's (O41 Q2 exact parity; O44's chl-a gbm_hist and the
    re-formed R-10 are reported only); the MDN_B comparators are reported beside K2's (O41 Q2 tolerance)."""
    out = {}
    for t, c in cellt.items():
        rec = k2["k2"]["targets"][t]
        if int(rec["n"]) != len(c["y"]) or int(rec["n_labelled"]) != len(c["y"]):
            raise PowerError(f"{t}: K2 scored {rec['n']} rows, the cell holds {len(c['y'])}")
        us = {u: float(E.mdsa_log10(units[t][u][c["lab"]] - c["y"])) for u in units[t]}
        if us != {u: float(v) for u, v in rec["units"].items()}:
            raise PowerError(f"{t}: the seed units do not reproduce K2's MdSA ({us} vs {rec['units']})")
        exact = [f for f in ("gbm_pooled", "gbm_viewA", "gbm_hist") if not (t == "chla" and f == "gbm_hist")]
        cs = {n: float(E.mdsa_log10(c["comps"][n] - c["y"])) for n in BL.COMPARATORS}
        bad = [n for n in exact if cs[n] != float(rec["comparators"][n])]
        if bad:
            raise PowerError(f"{t}: GBM comparators {bad} do not reproduce K2's MdSA")
        out[t] = {"units_equal_k2": True, "gbm_equal_k2": exact,
                  "comparator_minus_k2": {n: cs[n] - float(rec["comparators"][n]) for n in BL.COMPARATORS}}
    return out


# ------------------------------------------------------------------------------------------------ run control
def prior_rows(registry_rows: list[dict]) -> list[str]:
    return [r.get("id") for r in registry_rows if r.get("experiment") == EXPERIMENT]


def refuse_second_run(registry_rows: list[dict], out_file: Path) -> None:
    prev = prior_rows(registry_rows)
    if prev:
        raise PowerError(f"{EXPERIMENT} already holds {len(prev)} row(s) {prev[:3]}: the binding MDE is computed once")
    if Path(out_file).exists():
        raise PowerError(f"{out_file} exists: the binding MDE is computed once")


def start_run(own_sha: str, pin_row: str, inputs: dict, *, log_result, registry_path=None) -> dict:
    """O23 R-3 pattern: one control row before any validation row is read."""
    r = log_result(workstream=WORKSTREAM, experiment=EXPERIMENT, model=ARM, metric="run_started", value=1.0, n=1,
                   split=SPLIT, notes="O23-pattern control row, written before any validation row is read (§6.5)",
                   extra={"script_sha256": own_sha, "code_pin_row": pin_row, "inputs": inputs},
                   registry_path=registry_path)
    return {"control_row": r["id"], "control_timestamp": r["timestamp"]}


def write_once(p: Path, data: bytes) -> str:
    """O_EXCL, then 0444; returns the sha256 of what was written."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    os.chmod(p, 0o444)
    return hashlib.sha256(data).hexdigest()


def _jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def record_bytes(rec: dict) -> bytes:
    return (json.dumps(rec, indent=1, default=_jsonable, allow_nan=False) + "\n").encode()


def plan_rows(rec: dict, out_file: Path, out_sha: str) -> list[dict]:
    """Registry rows (``log_result`` kwargs): one per (target, claim comparator), then one status row per target.
    Every value is finite-checked before anything is registered."""
    common = dict(workstream=WORKSTREAM, experiment=EXPERIMENT, split=SPLIT, data_manifests=["orbit_dev_v6a"],
                  artifacts=[str(out_file)])
    base = {"record_sha256": out_sha, "control_row": rec.get("control_row"), "n_boot": N_BOOT, "seed": SEED,
            "se_ddof": SE_DDOF}
    rows = []
    for r in rec["rows"]:
        rows.append(dict(model=ARM, metric=f"binding_mde80:{r['comparator']}", value=float(r["mde80"]),
                         target=r["target"], n=int(r["n_rows"]),
                         notes="§6.5 / O41 Q5: MDE80 = (z_0.9875 + 0.8416) x SE x sqrt(B_val) / sqrt(B_test)",
                         extra={**base, **{k: r[k] for k in ("comparator", "se", "sd_block", "n_blocks_val", "b_test",
                                                             "val_diff", "ci_low", "ci_high", "p_value", "mdsa_atlas",
                                                             "mdsa_comparator")}}, **common))
    for t, s in rec["per_target"].items():
        rows.append(dict(model=ARM, metric="binding_mde80_target", value=float(s["binding_mde80"]), target=t,
                         n=len(s["comparators"]),
                         notes=f"§6.5 / O41 Q5: binding MDE80 (max over every claim comparator); {s['status']} "
                               f"(committed effect {s['committed_effect']:g}); Holm stays at 2",
                         extra={**base, **s}, **common))
    for kw in rows:
        vals = [kw["value"]] + [kw["extra"][k] for k in ("se", "sd_block", "val_diff") if k in kw["extra"]]
        if not all(np.isfinite(float(v)) for v in vals):
            raise PowerError(f"{kw['metric']}/{kw['target']}: a value is not finite; nothing is registered")
    want = sum(len(CLL.CLAIM_COMPARATORS[t]) for t in TARGETS) + len(TARGETS)
    if len(rows) != want:
        raise PowerError(f"{len(rows)} registry rows planned, expected {want}")
    return rows


# ------------------------------------------------------------------------------------------------ main
def compute(ctx: dict) -> dict:
    """Read the validation rows and compute the record (no file, no registry)."""
    CMPS, SEL, k2 = ctx["CMPS"], ctx["SEL"], ctx["k2"]
    log("loading the Atlas table as K2 did")
    t0 = time.time()
    _dev, _pix, _v6, tab = CMPS.load_table()
    guard = CMPS.guard_table(tab, CMPS.load_testl_ids())                 # no test-role row, no Test-L id
    log(f"table {guard['n_rows']} rows, roles {guard['roles']} ({time.time() - t0:.0f} s)")
    cell = SEL.landsat_cell(tab.df)
    if int(cell.sum()) != int(k2["cell"]["n_rows"]):
        raise PowerError(f"the K2 cell holds {int(cell.sum())} rows; k2.json {k2['cell']['n_rows']}")
    val = load_val_preds(ctx["bundle_dir"], ctx["inputs"]["bundle"]["val_preds_sha256"])
    log("assembling Atlas (9 networks, kind aq)")
    asm = SEL.assemble_atlas(ATLAS_ROOT, kind="aq")
    if SEL.atlas_preds_sha256(ATLAS_ROOT) != ctx["inputs"]["atlas_preds_sha256"]:
        raise PowerError("Atlas preds changed during the run")
    arm = arm_predictions(asm, tab.df)
    units = SEL.unit_predictions(asm, tab.df)
    del asm
    cellt = assemble_cell(tab, cell, arm, val, ctx["inputs"]["d3"])
    xc = k2_crosscheck(cellt, units, k2)
    rows = []
    for t in TARGETS:
        c = cellt[t]
        log(f"{t}: {len(c['y'])} rows, {pd.Series(c['blocks']).nunique()} role blocks; bootstrap B={N_BOOT}")
        rows += target_rows(t, c["y"], c["arm"], c["comps"], c["blocks"])
    summ = summarise(rows)
    return {"rows": rows, **summ, "k2_crosscheck": xc, "guard": guard,
            "cell": {"n_rows": int(cell.sum()), "n_labelled": {t: len(cellt[t]["y"]) for t in TARGETS},
                     "rule": k2["cell"]["rule"],
                     "label_check_max_abs_log10": {k: v.get("max_abs_label_diff_log10")
                                                   for k, v in ctx["inputs"]["d3"].items()}}}


def verify_inputs(bundle_dir: Path, registry_rows: list[dict]) -> dict:
    """Hash checks of every input; no validation value is read."""
    CMPS = load_cmp_script()
    SEL = CMPS.load_selection_module()                     # K2's script at K2's sha256
    k2 = CMPS.load_k2_json()                               # k2.json at K2's sha256
    inputs = {"bundle": verify_bundle_files(bundle_dir), "d3": verify_d3_files(registry_rows),
              "atlas_preds_sha256": verify_atlas_files(SEL, k2), "k2_json_sha256": CMPS.K2_JSON_SHA256,
              "k2_script_sha256": CMPS.K2_SCRIPT_SHA256, "cmp_script_sha256": CMP_SCRIPT_SHA256,
              "claims_l_sha256": sha256_file(REPO / "sentinel/models/orbit_v3/claims_l.py"),
              "cmp_bundle_l_sha256": sha256_file(REPO / "sentinel/models/orbit_v3/cmp_bundle_l.py"),
              "orbit_v2_claims_sha256": sha256_file(REPO / "sentinel/models/orbit_v2/claims.py"),
              "dev_v6a_info_sha256": sha256_file(Path(_v6_dir()) / "info.json")}
    return {"CMPS": CMPS, "SEL": SEL, "k2": k2, "inputs": inputs, "bundle_dir": Path(bundle_dir)}


def _v6_dir():
    from sentinel.models.orbit_v3 import devv6a as V

    return V.OUT


def check_scratch(out: Path) -> Path:
    out = Path(out).resolve()
    runs = paths.RUNS_ROOT.resolve()
    if out == runs or runs in out.parents:
        raise PowerError(f"--dry-run writes only to scratch, never under {paths.RUNS_ROOT}")
    return out


def print_summary(rec: dict) -> None:
    for r in rec["rows"]:
        print(f"{r['target']:7s} {r['comparator']:14s} diff {r['val_diff']:8.3f}  SE {r['se']:.4f}  "
              f"SD_block {r['sd_block']:.4f}  B_val {r['n_blocks_val']}  B_test {r['b_test']}  MDE80 {r['mde80']:.4f}")
    for t, s in rec["per_target"].items():
        print(f"{t}: binding MDE80 {s['binding_mde80']:.4f} ({s['driving_comparator']}) vs effect "
              f"{s['committed_effect']:g} -> {s['status']}")


def main(argv=None, *, registry_path=None, log_result=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true", help="compute into --out (scratch); no registry row")
    g.add_argument("--write", action="store_true", help=f"the real run: write {OUT_FILE} once (needs --register)")
    ap.add_argument("--register", action="store_true", help="with --write: the control row and the result rows")
    ap.add_argument("--out", type=Path, help="--dry-run: the scratch directory")
    ap.add_argument("--bundle", type=Path, help=f"--dry-run only: a bundle directory other than {BUNDLE_DIR}")
    a = ap.parse_args(argv)
    from sentinel.core.registry import read_registry

    if a.write:
        from sentinel.models.orbit_v3 import codepin as CP

        pin = CP.require_code_pin(PIN_ENTRIES, what="orbit_r3_m2l_power --write", registry_path=registry_path)
        if not a.register:
            raise PowerError("--write needs --register: every real run is registered (O23 R-3)")
        if a.out is not None or a.bundle is not None:
            raise PowerError(f"--write takes neither --out nor --bundle: it reads {BUNDLE_DIR}, writes {OUT_FILE}")
        out_file, bundle = OUT_FILE, BUNDLE_DIR
        reg = read_registry(registry_path)
        refuse_second_run(reg, out_file)
    else:
        if a.register:
            raise PowerError("--register is for the real run (--write --register)")
        if a.out is None:
            raise PowerError("--dry-run needs --out (scratch)")
        out_file, bundle = check_scratch(a.out) / OUT_NAME, Path(a.bundle) if a.bundle else BUNDLE_DIR
        if out_file.exists():
            raise PowerError(f"{out_file} exists")
        reg = read_registry(registry_path)
        pin = None
    from sentinel.models.orbit_v3 import stamp as ST3

    ST3.require_round3_stamp(f"orbit_r3_m2l_power {'--write' if a.write else '--dry-run'}",
                             registry_path=registry_path)
    own = sha256_file(Path(__file__))
    ctx = verify_inputs(bundle, reg)
    log(f"inputs verified: bundle SHA256SUMS {ctx['inputs']['bundle']['sha256sums_sha256'][:12]}…, D3 "
        f"{sorted(ctx['inputs']['d3'])}, Atlas 9 networks")
    control = {}
    if a.write:
        if log_result is None:
            from sentinel.core.registry import log_result
        refuse_second_run(read_registry(registry_path), out_file)
        control = start_run(own, pin["id"], ctx["inputs"], log_result=log_result, registry_path=registry_path)
    res = compute(ctx)
    rec = {"format": FORMAT, "experiment": EXPERIMENT, "mode": "write" if a.write else "dry-run",
           "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "rulings": list(RULINGS), "method": method(),
           "script": SCRIPT_REL, "script_sha256": own, "code_pin_row": pin["id"] if pin else None, **control,
           "inputs": ctx["inputs"], **res}
    out_sha = write_once(out_file, record_bytes(rec))
    log(f"wrote {out_file} (sha256 {out_sha})")
    print_summary(rec)
    if a.write:
        rows = plan_rows(rec, out_file, out_sha)
        for kw in rows:
            log_result(**kw, registry_path=registry_path)
        print(f"registered {len(rows)} rows under {EXPERIMENT} (control row {control['control_row']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
