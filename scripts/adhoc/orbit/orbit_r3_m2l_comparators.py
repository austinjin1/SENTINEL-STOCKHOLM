#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Materialise the 12 Landsat claim-comparator objects K2 selected (lead ruling O41 Q2,
``docs/preregistration/orbit_round3_lead_ruling_o41_m2l_design_20261214.md``), so that the M2L/test look can predict
new rows with them (``sentinel/models/orbit_v3/cmp_bundle_l.py``).

**Objects** (verified against K2's ``k2_selection.csv`` / ``k2.json`` at their fixed sha256):
- the 6 GBM 9-seed bags (R-14): chl-a and Secchi × {gbm_pooled, gbm_viewA, gbm_hist};
- the 6 ``JointMDN`` fits: per target, the L8 / 9 and the L5 / 7 halves of the ``mdn_b_acolite`` composite, and the
  ``mdn_b_hist`` member;
- R-10 = ``average_log10(mdn_b_hist, gbm_hist)``. It is computed, not fitted.

**Fits — exactly as the originals, on the same rows.** The table is loaded as ``scripts/train/orbitv3_comparators.py``
and K2 (``main_k2``) load it. The fit rows are ``atlas_data.cells(tab)['fit']`` and the early-stopping rows are its
``'inner'`` rows, as both scripts used them; no other row is fitted or used for stopping.
- GBM: K2's ``gbm_refitter``: ``fit_gbm_bag(X[fit], np.where(fit, y, nan)[fit], X[inner], y[inner], GBM_GRID[j],
  seeds=GBM_SELECTED_SEEDS)``, with ``num_threads`` = ``baselines.N_THREADS`` as before (O44's bag: see below).
- MDN_B: ``orbitv3_comparators.py``'s fit: ``mdn_matrix`` → ``fill_inputs`` on the fit ∩ predictable rows → ``JointMDN``
  (seed 0, CUDA, as originally), one fit per target for a single head and one fit over the K4-kept targets for a
  joint head. Deterministic settings: ``torch.use_deterministic_algorithms(True)``,
  ``CUBLAS_WORKSPACE_CONFIG=:4096:8``, cuDNN deterministic. The card comes from the repo lock helper (never GPU 2).

**Parity (binding).**
- GBM: the refit bag's predictions on every row of the Atlas table — K2's hashing procedure: sha256 of the float64
  bytes of ``f(X)`` over the whole table, in table order — must equal the bag's expected sha256 EXACTLY. On any
  mismatch the part STOPS (exit 3) and saves no booster.
  - Five bags: K2's ``bag_sha256`` (O41 Q2).
  - chl-a gbm_hist ``v3gbm[pooled+hist|g08]`` (lead ruling O44, row 0119a346c59a): LightGBM l2 training at 6 threads
    is not bit-reproducible, so this bag is the deterministic refit — the same call with num_threads 1 and
    ``deterministic=True, force_row_wise=True`` — and its target is its own pinned sha256 (:data:`O44_DET`). The
    chl-a R-10 is re-formed with it. :data:`O44_DISCLOSURE` goes into the bundle record. :func:`plan_o44_rows` makes
    its K2-cell validation rows registerable; :func:`o44_recheck` re-checks K2 against it (with an O42 exclusion,
    :func:`load_o42_exclusions`), from stored or sha-verified predictions (:func:`k2_units_verified`,
    :func:`k2_comparators_verified`). None of them is run here.
- MDN_B: max |Δ| log10 between the refit (predicted from the saved weights on the CPU, as the bundle predicts) and the
  stored ``preds.npz`` of that member on all its stored rows, at tolerance 1e-4 (|Δ| ≤ 1e-4, and the same rows NaN).
  A failure does not stop: the refit becomes the comparator, disclosed. :func:`plan_refit_rows` makes its validation
  rows registerable and :func:`k2_recheck` re-checks K2 against it; neither is run here.

**Rows read.** Development rows only (dev_v5m and dev_v6a, roles train and val). Before any fit the table is refused
if any row has role ``test`` (any role or tblock containing "test"), or if any AquaCorr row or store acquisition is a
Test-L id (``docs/preregistration/orbit_testL_ids_20261207.txt``, at the lock's sha256). Labels are used only on the
fit and inner rows (fitting) — the parity checks compare predictions, not labels.

**Modes.**
- ``--dry-run --out DIR``: refit into a scratch directory and report parity. Refused inside ``sentinel_runs``.
- ``--write``: the same, into ``sentinel_runs/orbit/v3/comparators_L/``. It calls ``codepin.require_code_pin`` on entry
  (P3-1) and needs ``--expect-dry-run DIR``: ``finalize`` refuses unless every object's predictions are bit-identical to
  that dry run's. Nothing is overwritten. No mode writes a registry row.

``--part`` splits the work so that the three can run at once: ``gbm_chla``, ``gbm_secchi`` (CPU), ``mdn`` (GPU), then
``finalize`` (manifest, ``SHA256SUMS``, the bundle round trip through ``cmp_bundle_l.predict``, ``val_preds.npz``,
``parity.json``). ``all`` runs them in order.

    python -B scripts/adhoc/orbit/orbit_r3_m2l_comparators.py --dry-run --out <scratch>/m2l_cmp/dry --part gbm_chla
    python -B scripts/adhoc/orbit/orbit_r3_m2l_comparators.py --write --expect-dry-run <scratch>/m2l_cmp/dry --part all
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "4"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")       # deterministic cuBLAS; read at CUDA init
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.models.orbit_v3 import cmp_bundle_l as BL  # noqa: E402

SCRIPT_REL = "scripts/adhoc/orbit/orbit_r3_m2l_comparators.py"
EXPERIMENT = "orbit_round3/m2l_comparators"
OUT_REAL = paths.RUNS_ROOT / "orbit" / "v3" / "comparators_L"
CMP_ROOT = paths.RUNS_ROOT / "orbit" / "v3" / "comparators"
ATLAS_ROOT = paths.RUNS_ROOT / "orbit" / "v3" / "atlas"
K2_DIR = paths.RUNS_ROOT / "orbit" / "v3" / "selection_val"
# K2's inputs, fixed when this script was written (2026-12-14): the selection script at the sha256 of K2's run
# (k2.json extra.script_sha256, pin row 7bd4ec1a8253) and K2's two outputs.
K2_SCRIPT = REPO / "scripts" / "adhoc" / "orbit" / "orbit_r3_atlas_selection.py"
K2_SCRIPT_SHA256 = "dbfc0289ec722467d19700174472c79420713f40d705adbb1e7cdcceddd99ee3"
K2_JSON_SHA256 = "089b76ea1160e621cee7c99cc68f6cfc14b7e41cf27ae55f0c42bed9b3c3e5fc"
K2_CSV_SHA256 = "74582c7c88910374a9386df4a63b2920bb580fd92febb43b94df298d92e5f711"
MDN_TOL = 1e-4
TARGETS = BL.TARGETS
# O44 (docs/preregistration/orbit_round3_lead_ruling_o44_gbm_hist_refit_20261214.md, row 0119a346c59a): the chl-a
# gbm_hist bag is the deterministic single-thread refit. Its parity target is its own bag sha256 (diagnosis of
# 2026-12-14, two bit-identical runs), not K2's; the same configuration, seeds, rows and early stopping.
O44_RULING = "orbit_round3_lead_ruling_o44_gbm_hist_refit_20261214.md (row 0119a346c59a)"
O44_DET = {("chla", "gbm_hist"): {"sha256": "bd4d90b099c0883c1697a97b9754a0999cc758726fe7c1b8ba9bdb39d6448ab2",
                                  "n_threads": 1, "params": {"deterministic": True, "force_row_wise": True}}}
O44_DISCLOSURE = ("LightGBM l2 training at 6 threads is not bit-reproducible. K2's chl-a history-GBM bag was replaced "
                  "by a deterministic single-thread refit (num_threads 1, deterministic=True, force_row_wise=True; "
                  "force_row_wise accepted by the lead as part of O44's setting) with identical inputs and "
                  "early-stopping rounds, and K2 was re-checked against it.")
# O42 re-exam: the reviewer's (matchup_id, target) rows that K2's re-check may exclude
O42_TOUCHED = paths.RUNS_ROOT / "orbit" / "round3" / "o42_touched_rows_20261214.csv"
O42_TOUCHED_SHA256 = "f8b6133b1b5121363c97af830a914c5dd4de5fbef7a0d48cdac28a2f143c79f2"
PARTS = ("gbm_chla", "gbm_secchi", "mdn", "finalize")
# O41 Q2 (the brief of 2026-12-14): the selected members, checked against K2's files
EXPECTED = {
    "chla": {"gbm_pooled": "v3gbm[pooled|g14]", "gbm_viewA": "v3gbm[v1+viewA|g14]",
             "gbm_hist": "v3gbm[pooled+hist|g08]",
             "mdn_b_acolite": "v3mdn_b[acolite_L89+L57|5k|lin|single|published]",
             "mdn_b_hist": "v3mdn_b[acolite_pooled+hist|20k|log|joint|published]"},
    "secchi": {"gbm_pooled": "v3gbm[pooled|g10]", "gbm_viewA": "v3gbm[v1+viewA|g15]",
               "gbm_hist": "v3gbm[pooled+hist|g15]",
               "mdn_b_acolite": "v3mdn_b[acolite_L89+L57|20k|lin|single|candidate]",
               "mdn_b_hist": "v3mdn_b[acolite_pooled+hist|5k|log|single|published]"},
}


class M2LCmpError(RuntimeError):
    pass


class ParityStop(M2LCmpError):
    """A GBM bag does not reproduce its expected bag sha256 (K2's, or O44's for the deterministic bag): STOP and
    report (O41 Q2, O44)."""


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ K2 inputs
def load_k2_selection(k2_dir: Path = K2_DIR, *, csv_sha: str = K2_CSV_SHA256, json_sha: str = K2_JSON_SHA256,
                      expected: dict = EXPECTED) -> dict:
    """{target: {family: {'member', 'bag_sha256'}}} from K2's files at their fixed sha256, after checking that they name
    the expected members, that K2's R-10 groups are the hist members, and that csv and json agree."""
    k2_dir = Path(k2_dir)
    for f, want in (("k2_selection.csv", csv_sha), ("k2.json", json_sha)):
        got = BL.sha256_file(k2_dir / f)
        if got != want:
            raise M2LCmpError(f"{k2_dir / f}: sha256 {got[:12]}…, K2's is {want[:12]}…")
    sel = pd.read_csv(k2_dir / "k2_selection.csv", dtype=str, keep_default_na=False)
    js = json.loads((k2_dir / "k2.json").read_text())["selection"]
    out = {}
    for t, fams in expected.items():
        out[t] = {}
        for fam, member in fams.items():
            r = sel[(sel.target == t) & (sel.group == fam)]
            if len(r) != 1 or r.member.iloc[0] != member:
                raise M2LCmpError(f"K2 {t}/{fam}: {list(r.member)} — the ruling names {member}")
            bag = r.bag_sha256.iloc[0]
            if fam in BL.GBM_FAMILIES:
                if len(bag) != 64 or bag != js[t][fam].get("bag_sha256"):
                    raise M2LCmpError(f"K2 {t}/{fam}: bag_sha256 missing or differs between csv and json")
            elif bag:
                raise M2LCmpError(f"K2 {t}/{fam}: an MDN_B member carries a bag hash")
            if js[t][fam]["member"] != member:
                raise M2LCmpError(f"K2 {t}/{fam}: k2.json names {js[t][fam]['member']}")
            out[t][fam] = {"member": member, "bag_sha256": bag or None}
        for g, fam in (("r10_mdn_b", "mdn_b_hist"), ("r10_gbm", "gbm_hist")):
            r = sel[(sel.target == t) & (sel.group == g)]
            if len(r) != 1 or r.member.iloc[0] != fams[fam]:
                raise M2LCmpError(f"K2 {t}/{g}: {list(r.member)}, not the {fam} member {fams[fam]}")
    return out


def load_selection_module(path: Path = K2_SCRIPT, sha: str = K2_SCRIPT_SHA256):
    """K2's script, imported by path only at the sha256 of K2's run (its functions are reused, never changed)."""
    got = BL.sha256_file(path)
    if got != sha:
        raise M2LCmpError(f"{path}: sha256 {got[:12]}…, K2 ran {sha[:12]}…")
    spec = importlib.util.spec_from_file_location("_orbit_r3_atlas_selection_k2", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gbm_key(name: str) -> tuple[str, int]:
    """'v3gbm[<set>|g<j>]' -> (set, j) (as K2's gbm_member_key)."""
    if not (name.startswith("v3gbm[") and name.endswith("]")):
        raise M2LCmpError(f"not a GBM member: {name}")
    fs, g = name[len("v3gbm["):-1].rsplit("|", 1)
    return fs, int(g[1:])


def mdn_spec(name: str) -> dict:
    """'v3mdn_b[<inp>|<n>k|lin|log|<head>|<readout>]' -> its fields."""
    if not (name.startswith("v3mdn_b[") and name.endswith("]")):
        raise M2LCmpError(f"not an MDN_B member: {name}")
    inp, n, xl, head, ro = name[len("v3mdn_b["):-1].split("|")
    if xl not in ("lin", "log") or not n.endswith("k"):
        raise M2LCmpError(f"cannot parse {name}")
    return {"input": inp, "n_iter": int(n[:-1]) * 1000, "x_log": xl == "log", "head": head, "readout": ro}


def mdn_fits(selection: dict) -> dict:
    """The 6 fits: {fit key: spec} with the comparator each serves. The composite's halves are separate fits."""
    from sentinel.models.orbit_v3 import comparators as PC

    out = {}
    for t in TARGETS:
        for fam in BL.MDN_FAMILIES:
            sp = mdn_spec(selection[t][fam]["member"])
            sets = (("L89", "acolite_L89"), ("L57", "acolite_L57")) if sp["input"] == "acolite_L89+L57" \
                else ((None, sp["input"]),)
            for half, s in sets:
                key = f"{t}__{s}_{sp['n_iter'] // 1000}k_{'log' if sp['x_log'] else 'lin'}_{sp['head']}_{sp['readout']}"
                out[key] = {"target": t, "family": fam, "half": half, "set": s, "n_iter": sp["n_iter"],
                            "x_log": sp["x_log"], "head": sp["head"], "readout": sp["readout"],
                            "member": PC.mdn_name(s, sp["n_iter"], sp["x_log"], sp["head"], sp["readout"])}
    if len(out) != 6:
        raise M2LCmpError(f"{len(out)} MDN_B fits, expected 6")
    return out


# ------------------------------------------------------------------------------------------------ data + guards
def load_testl_ids() -> np.ndarray:
    from sentinel.models.orbit_v3 import d3rf

    return d3rf.load_testl_ids()                       # refuses a file whose sha256 is not the Test-L lock's


def refuse_test_rows(df: pd.DataFrame) -> None:
    """No row of any test role: any role or tblock value containing 'test' is refused (lead clarification)."""
    for c in ("role", "tblock"):
        if c not in df.columns:
            raise M2LCmpError(f"the table has no {c!r} column: its roles cannot be checked")
        v = df[c].astype(str).str.lower()
        bad = v.str.contains("test", regex=False).to_numpy()
        if bad.any():
            vals = sorted(set(df[c][bad].astype(str)))
            raise M2LCmpError(f"refused: {int(bad.sum())} row(s) with a test {c} ({vals})")


def refuse_testl(tab, testl_ids) -> None:
    """No Test-L matchup id among the table's AquaCorr rows or its store acquisitions (view A, history members)."""
    try:
        BL.refuse_table_ids(tab, testl_ids)
    except BL.BundleError as e:
        raise M2LCmpError(f"Test-L: {e}") from None


def guard_table(tab, testl_ids) -> dict:
    refuse_test_rows(tab.df)
    refuse_testl(tab, testl_ids)
    return {"n_rows": int(len(tab.df)), "roles": sorted(set(tab.df.role.astype(str))),
            "tblocks": sorted(set(tab.df.tblock.astype(str))), "n_testl_ids": int(len(testl_ids)),
            "n_store": int(len(tab.store.matchup_id))}


def load_table():
    """As scripts/train/orbitv3_comparators.py ``load_table`` and K2's ``main_k2``."""
    from sentinel.models.orbit import data as D
    from sentinel.models.orbit_v2 import devm as DM
    from sentinel.models.orbit_v3 import atlas_data as AD
    from sentinel.models.orbit_v3 import srf as SRF

    base, _, _ = D.load_dev(DM.BASE_VERSION)
    dev, pix, _f, _c, _i = DM.load(None, base=base)
    v6 = AD.load_v6a()
    tab = AD.assemble(dev, pix, v6, SRF.centroids())
    return dev, pix, v6, tab


# ------------------------------------------------------------------------------------------------ parity
def gbm_parity(pred: np.ndarray, expected_sha: str) -> dict:
    """Exact: the K2 hash of the refit's predictions equals the expected bag sha256, character for character."""
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        raise M2LCmpError("no expected bag sha256 to compare with")
    got = BL.sha256_preds(pred)
    return {"refit_sha256": got, "expected_sha256": expected_sha, "match": got == expected_sha}


def gbm_rule(target: str, fam: str, k2_sha: str) -> dict:
    """The parity rule and fit settings of one selected GBM bag.
    - O41 Q2: K2's exact bag_sha256, fitted as K2 fitted it (``fit_gbm_bag`` defaults, num_threads = N_THREADS).
    - O44, the chl-a gbm_hist bag: its own pinned sha256, fitted with num_threads 1 and deterministic=True
      (force_row_wise), otherwise identical."""
    from sentinel.models.orbit import baselines as BLN

    det = O44_DET.get((target, fam))
    if det is None:
        return {"rule": "o41_k2_exact", "expected_sha256": k2_sha, "n_threads": int(BLN.N_THREADS),
                "extra_params": {}, "k2_bag_sha256": k2_sha}
    return {"rule": "o44_deterministic", "expected_sha256": det["sha256"], "n_threads": int(det["n_threads"]),
            "extra_params": dict(det["params"]), "k2_bag_sha256": k2_sha}


def stored_positions(SEL, tab_kind, tab_key, z_kind, z_key) -> np.ndarray:
    """Table row of each stored row (-1 where the table has none)."""
    return SEL.align(tab_kind, tab_key, z_kind, z_key)


def mdn_parity(refit: np.ndarray, stored: np.ndarray, pos: np.ndarray, tol: float = MDN_TOL) -> dict:
    """Refit (table-aligned) vs a member's stored predictions on ALL its stored rows. Passed iff every stored row is a
    table row, the refit is NaN exactly where the stored file is, at least one row is compared and max |Δ| ≤ tol."""
    refit, stored, pos = np.asarray(refit, float), np.asarray(stored, float), np.asarray(pos, np.int64)
    if stored.shape != pos.shape:
        raise M2LCmpError("stored predictions and positions differ in length")
    n_missing = int((pos < 0).sum())
    r = np.where(pos >= 0, refit[np.maximum(pos, 0)], np.nan)
    fs, fr = np.isfinite(stored), np.isfinite(r)
    nan_mismatch = int((fs != fr)[pos >= 0].sum())
    both = fs & fr & (pos >= 0)
    d = np.abs(r[both] - stored[both])
    mx = float(d.max()) if both.any() else float("nan")
    return {"n_stored": int(len(stored)), "n_compared": int(both.sum()), "n_missing": n_missing,
            "n_nan_mismatch": nan_mismatch, "max_abs_log10": mx, "tol": tol,
            "passed": bool(n_missing == 0 and nan_mismatch == 0 and both.any() and mx <= tol)}


# ------------------------------------------------------------------------------------------------ GBM
def refit_gbm_bag(X, y, fit, inner, params: dict, rule: dict | None = None):
    """K2's ``gbm_refitter`` body for one (set, j, target): the 9-seed bag and its boosters. Under the O44 rule the
    same call takes num_threads 1 and the deterministic parameters; otherwise it is K2's call unchanged."""
    from sentinel.models.orbit_v2 import comparators as CMP

    if rule is None or rule["rule"] == "o41_k2_exact":
        f = CMP.fit_gbm_bag(X[fit], np.where(fit, y, np.nan)[fit], X[inner], y[inner], params,
                            seeds=CMP.GBM_SELECTED_SEEDS)
    elif rule["rule"] == "o44_deterministic":
        f = CMP.fit_gbm_bag(X[fit], np.where(fit, y, np.nan)[fit], X[inner], y[inner],
                            dict(params, **rule["extra_params"]), seeds=CMP.GBM_SELECTED_SEEDS,
                            n_threads=rule["n_threads"])
    else:
        raise M2LCmpError(f"unknown GBM rule {rule['rule']!r}")
    bag = inspect.getclosurevars(f).nonlocals["bag"]
    if len(bag) != len(CMP.GBM_SELECTED_SEEDS):
        raise M2LCmpError("the bag does not hold one booster per seed")
    return f, bag


def run_gbm_part(target: str, ctx: dict, out: Path) -> dict:
    from sentinel.models.orbit import baselines as BLN
    from sentinel.models.orbit_v2 import comparators as CMP
    from sentinel.models.orbit_v3 import comparators as PC

    tab, dev, pix, sel = ctx["tab"], ctx["dev"], ctx["pix"], ctx["selection"]
    cl = ctx["cells"]
    fit, inner = cl["fit"], cl["inner"]
    frames = {"va": PC.view_a_frame(tab), "vs": PC.view_s_frame(tab, dev, pix),
              "vs3": PC.view_s_frame(tab, dev, pix, rw3_only=True), "hist": PC.history_frame(tab)}
    y = tab.y_log[:, tab.targets.index(target)]
    recs, bags = {}, {}
    for fam in BL.GBM_FAMILIES:
        member = sel[target][fam]["member"]
        fs, j = gbm_key(member)
        if fs != BL.GBM_FAMILIES[fam]:
            raise M2LCmpError(f"{member}: set {fs}, family {fam} is {BL.GBM_FAMILIES[fam]}")
        mj = json.loads((CMP_ROOT / member / "member.json").read_text())
        if mj["params"] != CMP.GBM_GRID[j] or mj["set"] != fs or mj["n_fit"] != int(fit.sum()):
            raise M2LCmpError(f"{member}: member.json differs from the grid / set / fit rows")
        Xf = PC.gbm_frame(fs, frames["va"], frames["vs"], frames["vs3"], frames["hist"])
        X = Xf.to_numpy(float)
        t0 = time.time()
        log(f"GBM {target}/{fam} {member}: 9-seed bag on {int(fit.sum())} fit rows, {int(inner.sum())} inner rows")
        rule = gbm_rule(target, fam, sel[target][fam]["bag_sha256"])
        f, bag = refit_gbm_bag(X, y, fit, inner, CMP.GBM_GRID[j], rule)
        p = f(X)
        par = gbm_parity(p, rule["expected_sha256"])
        log(f"  sha {par['refit_sha256'][:16]}… expected {par['expected_sha256'][:16]}… ({rule['rule']}) "
            f"match={par['match']} ({time.time() - t0:.0f} s, rounds {f.n_rounds})")
        key = f"{target}__{fam}"
        recs[key] = {"target": target, "family": fam, "set": fs, "grid": j, "params": CMP.GBM_GRID[j],
                     "k2_member": member, "comparator": f"{member}#9seed" + ("#o44det" if rule["rule"] ==
                                                                            "o44_deterministic" else ""),
                     "n_rounds": f.n_rounds, "member_n_rounds": mj["n_rounds"][target],
                     "rounds_first3_equal_member": list(f.n_rounds[:3]) == list(mj["n_rounds"][target]),
                     "n_fit": int(fit.sum()), "n_inner": int(inner.sum()), "n_threads": rule["n_threads"],
                     "extra_params": rule["extra_params"], "rule": rule["rule"],
                     "k2_bag_sha256": rule["k2_bag_sha256"], "default_n_threads": int(BLN.N_THREADS),
                     "fit_seconds": round(time.time() - t0, 1), **par}
        bags[key] = (bag, list(map(str, Xf.columns)), X)
    bad = [k for k, r in recs.items() if not r["match"]]
    if bad:
        write_json(out / "parts" / f"gbm_{target}.FAILED.json", {"objects": recs, "stopped": bad})
        raise ParityStop(f"GBM parity FAILED for {bad}: STOP (O41 Q2 / O44); no booster saved")
    for key, (bag, cols, X) in bags.items():
        rec = recs[key]
        rec.update(BL.save_gbm(out, key, bag, rec_seeds(), cols))
        bs, its, c2 = BL.load_gbm(out, rec)                     # the saved strings reproduce the bag exactly
        rt = BL.sha256_preds(BL.gbm_bag_predict(bs, its, X))
        rec["saved_roundtrip_sha256"] = rt
        if rt != rec["refit_sha256"] or c2 != cols:
            raise M2LCmpError(f"{key}: the saved model strings do not reproduce the bag ({rt[:12]}…)")
    part = {"part": f"gbm_{target}", "objects": recs, "view_s_columns": list(map(str, frames["vs"].columns)),
            "view_s_rw3_columns": list(map(str, frames["vs3"].columns))}
    write_json(out / "parts" / f"gbm_{target}.json", part)
    return part


def rec_seeds():
    from sentinel.models.orbit_v2 import comparators as CMP

    return list(CMP.GBM_SELECTED_SEEDS)


# ------------------------------------------------------------------------------------------------ MDN_B
def mdn_column_mask(set_name: str, tab, Xraw: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """The columns ``comparators.mdn_matrix`` kept, as a mask over its unfiltered columns (verified against Xraw)."""
    from sentinel.models.orbit_v3 import atlas_data as AD
    from sentinel.models.orbit_v3 import comparators as PC

    if set_name.startswith("acolite_") and set_name[8:] in PC.SENSOR_GROUPS:
        k = tab.a_idx
        full = np.full((len(k), AD.N_SLOTS), np.nan)
        full[rows] = tab.store.refl[k[rows]] / np.pi
        mask = (np.isfinite(full[rows]).mean(0) >= 0.5) if rows.any() else np.zeros(AD.N_SLOTS, bool)
        if not np.array_equal(full[:, mask], Xraw, equal_nan=True):
            raise M2LCmpError(f"{set_name}: the column mask does not reproduce mdn_matrix")
        return mask
    return np.ones(Xraw.shape[1], bool)


def refit_mdn(spec: dict, tab, hist, fit: np.ndarray, targets_all: list, device: str):
    """orbitv3_comparators.py's MDN_B fit of one configuration and target group."""
    from sentinel.models.orbit_v2 import comparators as CMP
    from sentinel.models.orbit_v3 import comparators as PC

    Xraw, rows_ok = PC.mdn_matrix(spec["set"], tab, hist)
    fit_m = fit & rows_ok
    X, fill = PC.fill_inputs(Xraw, fit_m)
    g = [spec["target"]] if spec["head"] == "single" else list(targets_all)
    y = {t: tab.y_log[:, tab.targets.index(t)] for t in g}
    Y = np.stack([np.where(fit_m, y[t], np.nan) for t in g], 1)
    st = np.isfinite(Y).astype(np.int64)
    m = CMP.JointMDN(len(g), n_iter=spec["n_iter"], x_log=spec["x_log"], device=device)
    m.fit(X[fit_m], Y[fit_m], st[fit_m])
    return {"model": m, "targets": g, "fill": fill, "Xraw": Xraw, "X": X, "rows_ok": rows_ok, "n_fit": int(fit_m.sum())}


def row_independence(mc, X, p, rows_ok, cell, readout: str) -> dict:
    """The bundle's MDN prediction of a row is bit-identical whatever rows are predicted with it: the K2 cell alone,
    997 random rows in shuffled order, the rows in reverse order, and 25 rows one at a time."""
    from sentinel.models.orbit_v3 import cmp_bundle_l as B

    sub = np.flatnonzero(rows_ok)
    rng = np.random.default_rng(0)
    pick = rng.choice(sub, size=min(997, len(sub)), replace=False)          # shuffled order
    kc = np.flatnonzero(cell & rows_ok)
    rev = sub[::-1]
    same = lambda idx: bool(np.array_equal(B.mdn_point(mc, X[idx], readout), p[idx], equal_nan=True))  # noqa: E731
    return {"k2_cell": same(kc) if len(kc) else None, "random_997_shuffled": same(pick), "reversed": same(rev),
            "single_rows": bool(all(same(np.array([i])) for i in pick[:25]))}


def run_mdn_part(ctx: dict, out: Path) -> dict:
    import torch

    from sentinel.core import gpu as G
    from sentinel.models.orbit_v3 import comparators as PC

    card = G.acquire_gpu("orbit_m2l_cmp_mdn", prefer=3)
    if card == 2 or not torch.cuda.is_available():
        raise M2LCmpError(f"GPU {card}: refused (never GPU 2; CUDA must be available, as the originals ran on CUDA)")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.set_num_threads(4)
    SEL, tab, sel = ctx["SEL"], ctx["tab"], ctx["selection"]
    fit = ctx["cells"]["fit"]
    k4 = set(ctx["v6"]["info"].get("k4_dropped_targets", []))
    targets_all = [t for t in tab.targets if t not in k4]
    hist = PC.history_frame(tab)
    kind, key = tab.df.kind.to_numpy(str), tab.df.key.to_numpy(str)
    cell = SEL.landsat_cell(tab.df)
    recs = {}
    t_all = time.time()
    for fk, spec in mdn_fits(sel).items():
        mj = json.loads((CMP_ROOT / spec["member"] / "member.json").read_text())
        for k_, v in (("set", spec["set"]), ("n_iter", spec["n_iter"]), ("x_log", spec["x_log"]),
                      ("head", spec["head"]), ("readout", spec["readout"])):
            if mj[k_] != v:
                raise M2LCmpError(f"{spec['member']}: member.json {k_}={mj[k_]!r}, expected {v!r}")
        t0 = time.time()
        log(f"MDN {fk}: {spec['member']} on cuda:{card}")
        r = refit_mdn(spec, tab, hist, fit, targets_all, "cuda")
        if not np.array_equal(np.asarray(r["fill"]["median"], float), np.asarray(mj["fill"]["median"], float)):
            raise M2LCmpError(f"{fk}: fill medians differ from {spec['member']}/member.json")
        if r["n_fit"] != mj["n_fit"]:
            raise M2LCmpError(f"{fk}: {r['n_fit']} fit rows, member.json says {mj['n_fit']}")
        mask = mdn_column_mask(spec["set"], tab, r["Xraw"], r["rows_ok"])
        m, rows_ok = r["model"], r["rows_ok"]
        p_gpu = np.full((len(tab.df), len(r["targets"])), np.nan)
        p_gpu[rows_ok] = m.predict(r["X"][rows_ok], readout=spec["readout"])
        fit_seconds = time.time() - t0
        rec = {**spec, "targets": r["targets"], "n_fit": r["n_fit"], "fill_median_equal_member_json": True,
               "col_mask": mask.astype(int).tolist(), "fit_seconds": round(fit_seconds, 1)}
        rec.update(BL.save_mdn(out, fk, m, fill_median=r["fill"]["median"], col_mask=mask))
        mc, arr = BL.load_mdn(out, rec)                              # the comparator: the bundle's CPU prediction
        p = BL.mdn_predict(mc, rec, arr, tab, hist)
        inv = row_independence(mc, r["X"], p, rows_ok, cell, spec["readout"])
        with np.load(CMP_ROOT / spec["member"] / "preds.npz") as z:
            zk, zkey = z["kind"].astype(str), z["key"].astype(str)
            stored = {t: np.asarray(z[f"pred_{t}"], float) for t in r["targets"]}
        pos = stored_positions(SEL, kind, key, zk, zkey)
        par = {t: mdn_parity(p[:, i], stored[t], pos) for i, t in enumerate(r["targets"])}
        par_gpu = {t: mdn_parity(p_gpu[:, i], stored[t], pos) for i, t in enumerate(r["targets"])}
        incell = cell[np.maximum(pos, 0)] & (pos >= 0)
        cellpar = mdn_parity(p[:, r["targets"].index(spec["target"])], stored[spec["target"]][incell], pos[incell])
        obj = par[spec["target"]]
        rec.update({"parity": par, "parity_object_target": obj, "passed": obj["passed"],
                    "parity_all_fit_targets_passed": bool(all(v["passed"] for v in par.values())),
                    "max_abs_all_fit_targets": float(max(v["max_abs_log10"] for v in par.values())),
                    "parity_gpu_path_max_abs": {t: v["max_abs_log10"] for t, v in par_gpu.items()},
                    "parity_k2_cell": cellpar, "row_independence": inv,
                    "pred_sha256": BL.sha256_preds(p), "pred_sha256_object_target":
                    BL.sha256_preds(p[:, r["targets"].index(spec["target"])])})
        log(f"  max|Δ| {spec['target']} {obj['max_abs_log10']:.3g} on {obj['n_compared']} rows (all fit targets "
            f"{rec['max_abs_all_fit_targets']:.3g}); passed={obj['passed']}; row-independent={inv}; "
            f"{fit_seconds:.0f} s")
        recs[fk] = rec
    part = {"part": "mdn", "gpu": int(card), "gpu_name": torch.cuda.get_device_name(0), "objects": recs,
            "deterministic": {"use_deterministic_algorithms": True,
                              "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                              "cudnn_deterministic": True}, "seconds": round(time.time() - t_all, 1),
            "targets_all": targets_all}
    write_json(out / "parts" / "mdn.json", part)
    return part


# ------------------------------------------------------------------------------------------------ finalize
def build_manifest(parts: dict, selection: dict, provenance: dict) -> dict:
    gbm = {**parts["gbm_chla"]["objects"], **parts["gbm_secchi"]["objects"]}
    mdn = parts["mdn"]["objects"]
    comps = {}
    for t in TARGETS:
        c = {fam: {"gbm": f"{t}__{fam}"} for fam in BL.GBM_FAMILIES}
        half = {r["half"]: k for k, r in mdn.items() if r["target"] == t and r["family"] == "mdn_b_acolite"}
        hk = [k for k, r in mdn.items() if r["target"] == t and r["family"] == "mdn_b_hist"]
        if set(half) != {"L89", "L57"} or len(hk) != 1:
            raise M2LCmpError(f"{t}: MDN_B fits incomplete")
        c["mdn_b_acolite"] = {"composite": half, "k2_member": selection[t]["mdn_b_acolite"]["member"]}
        c["mdn_b_hist"] = {"mdn": hk[0], "k2_member": selection[t]["mdn_b_hist"]["member"]}
        c["r10"] = {"average_log10": ["mdn_b_hist", "gbm_hist"]}
        if gbm[f"{t}__gbm_hist"]["rule"] == "o44_deterministic":
            c["r10"]["o44_reformed"] = True               # O44 item 1: the R-10 average uses the deterministic bag
        comps[t] = c
    cs = parts["gbm_chla"]["view_s_columns"]
    if cs != parts["gbm_secchi"]["view_s_columns"]:
        raise M2LCmpError("the two GBM parts saw different view-S columns")
    o44 = {k: {"rule": r["rule"], "expected_sha256": r["expected_sha256"], "k2_bag_sha256": r["k2_bag_sha256"],
               "n_threads": r["n_threads"], "extra_params": r["extra_params"], "n_rounds": r["n_rounds"],
               "member_n_rounds": r["member_n_rounds"]} for k, r in gbm.items() if r["rule"] == "o44_deterministic"}
    return {"format": BL.FORMAT, "rulings": ["O41 Q2 (orbit_round3_lead_ruling_o41_m2l_design_20261214.md)",
                                             f"O44 ({O44_RULING})"],
            "disclosures": [O44_DISCLOSURE], "o44": o44,
            "targets": list(TARGETS), "comparators": comps, "gbm": gbm, "mdn": mdn, "view_s_columns": cs,
            "view_s_rw3_columns": parts["gbm_chla"]["view_s_rw3_columns"], "mdn_gpu": parts["mdn"]["gpu"],
            "mdn_deterministic": parts["mdn"]["deterministic"], "provenance": provenance}


def run_finalize(ctx: dict, out: Path, *, expect: Path | None, mode: str) -> dict:
    from sentinel.models.orbit_v2 import comparators as CMP

    SEL, tab = ctx["SEL"], ctx["tab"]
    parts = {}
    for p in ("gbm_chla", "gbm_secchi", "mdn"):
        f = out / "parts" / f"{p}.json"
        if not f.is_file():
            raise M2LCmpError(f"{f}: part {p} has not completed")
        parts[p] = json.loads(f.read_text())
    gb = {**parts["gbm_chla"]["objects"], **parts["gbm_secchi"]["objects"]}
    if len(gb) != 6 or not all(r["match"] for r in gb.values()):
        raise ParityStop("finalize: not every GBM bag reproduced its expected bag sha256")
    want_rules = {f"{t}__{f}": gbm_rule(t, f, "")["rule"] for t in TARGETS for f in BL.GBM_FAMILIES}
    if {k: r["rule"] for k, r in gb.items()} != want_rules:
        raise M2LCmpError("finalize: a GBM bag was fitted under the wrong rule (O41 Q2 / O44)")
    for f in out.glob("parts/*.FAILED.json"):
        raise M2LCmpError(f"{f}: a failed part is in the bundle directory")
    man = build_manifest(parts, ctx["selection"], ctx["provenance"])
    write_json(out / BL.MANIFEST, man)
    BL.write_sha256sums(out)
    res = BL.predict(out, tab, dev=ctx["dev"], pix=ctx["pix"], refuse_ids=ctx["testl"])
    checks, shas = {}, {}
    for k, r in man["gbm"].items():
        got = BL.sha256_preds(res["gbm_bags"][k])
        checks[f"gbm:{k}"] = got == r["expected_sha256"]
        shas[f"gbm:{k}"] = got
    for k, r in man["mdn"].items():
        got = BL.sha256_preds(res["mdn_fits"][k])
        checks[f"mdn:{k}"] = got == r["pred_sha256"]
        checks[f"row_independent:{k}"] = all(v is True for v in r["row_independence"].values())
        shas[f"mdn:{k}"] = got
    sensor = tab.df.sensor.to_numpy(str)
    for t in TARGETS:
        c = man["comparators"][t]
        a = c["mdn_b_acolite"]["composite"]
        k2c = SEL.per_sensor_composite({t: BL.fit_column(man, res["mdn_fits"], a["L89"], t)},
                                       {t: BL.fit_column(man, res["mdn_fits"], a["L57"], t)}, sensor)[t]
        checks[f"composite:{t}"] = bool(np.array_equal(k2c, res["comparators"][t]["mdn_b_acolite"], equal_nan=True))
        r10 = CMP.average_log10(res["comparators"][t]["mdn_b_hist"], res["comparators"][t]["gbm_hist"])
        checks[f"r10:{t}"] = bool(np.array_equal(r10, res["comparators"][t]["r10"], equal_nan=True))
        for name, p in res["comparators"][t].items():
            shas[f"comparator:{t}:{name}"] = BL.sha256_preds(p)
    if expect is not None:
        dry = json.loads((Path(expect) / "parity.json").read_text())
        for k, v in shas.items():
            checks[f"same_as_dry_run:{k}"] = dry["pred_sha256"].get(k) == v
    cell = SEL.landsat_cell(tab.df)
    rows = np.flatnonzero(cell)
    np.savez_compressed(out / "val_preds.npz", kind=tab.df.kind.to_numpy(str)[rows], key=tab.df.key.to_numpy(str)[rows],
                        sensor=sensor[rows], **{f"pred_{t}__{n}": np.asarray(p, float)[rows]
                                               for t in TARGETS for n, p in res["comparators"][t].items()})
    ok = all(checks.values())
    parity = {"mode": mode, "passed": bool(ok), "checks": checks, "pred_sha256": shas,
              "gbm": {k: {"match": r["match"], "rule": r["rule"], "refit_sha256": r["refit_sha256"],
                          "expected_sha256": r["expected_sha256"], "k2_bag_sha256": r["k2_bag_sha256"]}
                      for k, r in man["gbm"].items()},
              "disclosures": [O44_DISCLOSURE],
              "mdn": {k: {"max_abs_log10": r["parity_object_target"]["max_abs_log10"], "passed": r["passed"],
                          "max_abs_all_fit_targets": r["max_abs_all_fit_targets"],
                          "n_compared": r["parity_object_target"]["n_compared"],
                          "row_independence": r["row_independence"]}
                      for k, r in man["mdn"].items()},
              "mdn_refit_is_comparator": sorted(k for k, r in man["mdn"].items() if not r["passed"]),
              "k2_cell_rows": int(cell.sum()), "expect_dry_run": None if expect is None else str(expect)}
    write_json(out / "parity.json", parity)
    if not ok:
        (out / BL.SUMS).rename(out / "SHA256SUMS.FAILED")
        raise M2LCmpError(f"finalize: checks failed {[k for k, v in checks.items() if not v]}; SHA256SUMS withdrawn")
    sums_sha = BL.write_sha256sums(out)
    BL.load(out)
    log(f"bundle {out}: SHA256SUMS {sums_sha}")
    return parity


# ------------------------------------------------------------------------------------------------ registerable rows
def plan_refit_rows(val_preds: dict, y: dict, cell: np.ndarray, refits: dict, *, extra: dict) -> list[dict]:
    """Registry rows (``log_result`` kwargs) of the validation predictions of each MDN_B comparator whose refit failed
    parity (O41 Q2): its val_mdsa on the K2 cell and the sha256 of its predictions. ``refits``: {(target, family):
    parity record}. Built and finite-checked only; this script never registers them."""
    from sentinel.models.orbit_v2 import comparators as CMP

    rows = []
    for (t, fam), par in sorted(refits.items()):
        p = np.asarray(val_preds[t][fam], float)
        v = float(CMP.val_mdsa(p, y[t], cell))
        rows.append(dict(workstream="M2-orbit", experiment=EXPERIMENT, model=f"{fam}#refit", target=t,
                         metric="m2l_refit_val_mdsa", value=v, split="landsat_val_le2023",
                         n=int((cell & np.isfinite(y[t]) & np.isfinite(p)).sum()), is_baseline=True,
                         data_manifests=["orbit_dev_v6a"],
                         notes="O41 Q2: the MDN_B refit failed parity (1e-4 log10) and is the disclosed comparator",
                         extra={**extra, "parity": par, "pred_sha256": BL.sha256_preds(p)}))
    for r in rows:
        if not np.isfinite(r["value"]):
            raise M2LCmpError(f"{r['model']}/{r['target']}: value not finite; nothing is registered")
    return rows


def load_k2_json(k2_dir: Path = K2_DIR, sha: str = K2_JSON_SHA256) -> dict:
    got = BL.sha256_file(Path(k2_dir) / "k2.json")
    if got != sha:
        raise M2LCmpError(f"k2.json: sha256 {got[:12]}…, K2's is {sha[:12]}…")
    return json.loads((Path(k2_dir) / "k2.json").read_text())


def plan_o44_rows(val: dict, y: np.ndarray, cell: np.ndarray, k2: dict, *, extra: dict) -> list[dict]:
    """O44 item 2: registry rows (``log_result`` kwargs) of the chl-a deterministic gbm_hist bag and the re-formed
    R-10 on the K2 chl-a cell. ``val``: {"gbm_hist": [N], "r10": [N]} table-aligned chl-a log10 predictions; ``y``:
    chl-a log10 labels; ``k2``: k2.json (``load_k2_json``). Each value is the natural MdSA on the cell's labelled rows
    (K2's estimand, O26 / L-2: every labelled row, which must number K2's n), beside K2's recorded value. The sha256 of
    the predictions on those rows and on the whole cell go into ``extra``. Built and finite-checked only; this script
    never registers them."""
    from sentinel.models.orbit import evaluate as E

    rec = k2["k2"]["targets"]["chla"]
    m = np.asarray(cell, bool) & np.isfinite(np.asarray(y, float))
    if int(m.sum()) != int(rec["n"]):
        raise M2LCmpError(f"O44: {int(m.sum())} labelled K2 chl-a rows, K2 scored {rec['n']}")
    det = O44_DET[("chla", "gbm_hist")]
    rows = []
    for name, model in (("gbm_hist", "v3gbm[pooled+hist|g08]#9seed#o44det"), ("r10", "r10#o44")):
        p = np.asarray(val[name], float)
        if not np.isfinite(p[m]).all():
            raise M2LCmpError(f"O44 {name}: a labelled K2 chl-a row has no prediction")
        v = float(E.mdsa_log10(p[m] - np.asarray(y, float)[m]))
        rows.append(dict(workstream="M2-orbit", experiment=EXPERIMENT, model=model, target="chla",
                         metric="m2l_o44_k2cell_mdsa", value=v, split="landsat_val_le2023", n=int(m.sum()),
                         is_baseline=True, data_manifests=["orbit_dev_v6a"],
                         notes=f"O44 item 2: natural MdSA on the K2 chl-a cell, beside K2's "
                               f"{rec['comparators'][name]!r}",
                         extra={**extra, "k2_value": float(rec["comparators"][name]), "k2_n": int(rec["n"]),
                                "pred_sha256_labelled_rows": BL.sha256_preds(p[m]),
                                "pred_sha256_cell_rows": BL.sha256_preds(p[np.asarray(cell, bool)]),
                                "gbm_hist_bag_sha256": det["sha256"], "ruling": O44_RULING,
                                "disclosure": O44_DISCLOSURE}))
    for r in rows:
        if not np.isfinite(r["value"]):
            raise M2LCmpError(f"{r['model']}: value not finite; nothing is registered")
    return rows


def load_o42_exclusions(path: Path = O42_TOUCHED, sha: str = O42_TOUCHED_SHA256) -> list[tuple[str, str]]:
    """The reviewer's O42 (matchup_id, target) rows, at their fixed sha256."""
    got = BL.sha256_file(path)
    if got != sha:
        raise M2LCmpError(f"{path}: sha256 {got[:12]}…, the O42 list is {sha[:12]}…")
    df = pd.read_csv(path, dtype=str)
    if not {"matchup_id", "target"} <= set(df.columns):
        raise M2LCmpError(f"{path}: no matchup_id / target columns")
    return list(zip(df.matchup_id.astype(str), df.target.astype(str)))


def exclusion_masks(kind, key, exclude, targets) -> dict:
    """{target: [N] bool}: the AquaCorr rows (kind 'aq', key = matchup_id) named with that target in ``exclude``."""
    kind, key = np.asarray(kind).astype(str), np.asarray(key).astype(str)
    by_t = {t: set() for t in targets}
    for mid, t in exclude:
        if t in by_t:
            by_t[t].add(str(mid))
    return {t: (kind == "aq") & np.isin(key, np.array(sorted(ids), dtype=str)) for t, ids in by_t.items()}


def k2_recheck(SEL, units: dict, comps: dict, refit: dict, y: dict, cell: np.ndarray, *, kind=None, key=None,
               exclude=None) -> dict:
    """K2 re-checked by K2's own rule (``k2_rule``): every seed unit's natural MdSA below each comparator's on the K2
    cell, on the point estimate. ``comps``: K2's comparators {target: {name: [N]}}; ``refit``: {target: {name: [N]}}
    replacing them (the R-10 average is re-formed when mdn_b_hist or gbm_hist is replaced). ``units``: K2's stored
    Atlas unit predictions (``SEL.unit_predictions``).

    ``exclude`` (the O42 re-exam): (matchup_id, target) rows dropped from that target's cell; ``kind`` and ``key``
    (the table's) are then required. The rule is applied per target on its own cell, so K2's every-labelled-row
    estimand (L-2) holds on the rows that remain."""
    from sentinel.models.orbit_v2 import comparators as CMP

    new, reformed = {}, {}
    for t in comps:
        c = dict(comps[t])
        c.update(refit.get(t, {}))
        reformed[t] = set(refit.get(t, {}))
        if any(n in refit.get(t, {}) for n in ("mdn_b_hist", "gbm_hist")) and "r10" not in refit.get(t, {}):
            c["r10"] = CMP.average_log10(c["mdn_b_hist"], c["gbm_hist"])
            reformed[t].add("r10")
        new[t] = c
    targets = tuple(comps)
    if exclude is None:
        res = SEL.k2_rule(units, new, y, cell, targets=targets)
        res["excluded"] = {t: {"n_cell_rows": 0, "n_scored_rows": 0} for t in targets}
    else:
        if kind is None or key is None:
            raise M2LCmpError("an exclusion needs the table's kind and key")
        ex = exclusion_masks(kind, key, exclude, targets)
        res = {"targets": {}, "passed": True, "excluded": {}}
        for t in targets:
            r = SEL.k2_rule(units, new, y, np.asarray(cell, bool) & ~ex[t], targets=(t,))
            res["targets"][t] = r["targets"][t]
            res["passed"] = bool(res["passed"] and r["passed"])
            res["excluded"][t] = {"n_cell_rows": int((cell & ex[t]).sum()),
                                  "n_scored_rows": int((cell & ex[t] & np.isfinite(y[t])).sum())}
    res["refit_replaced"] = {t: sorted(reformed[t]) for t in targets}
    res["refit_beaten"] = {t: {n: res["targets"][t]["units_beat"][n] for n in sorted(reformed[t])} for t in targets}
    return res


def o44_recheck(SEL, units: dict, comps: dict, y: dict, cell: np.ndarray, *, kind=None, key=None, exclude=None,
                expect_gbm_hist_sha: str | None = O44_DET[("chla", "gbm_hist")]["sha256"]) -> dict:
    """O44 item 3 (and, with ``exclude``, the O42 re-exam): K2's rule on ALL K2 comparators, with chl-a's gbm_hist
    the deterministic bag and chl-a's R-10 re-formed from it. ``comps`` holds K2's comparators with chl-a gbm_hist
    already the deterministic bag (``k2_comparators_verified``). The O44 gate: every unit beats the new gbm_hist AND
    the re-formed R-10 on chl-a; ``passed`` also needs every other comparator beaten, as K2. ``expect_gbm_hist_sha``:
    the bag's sha256 over the whole table, checked when given (the real call)."""
    from sentinel.models.orbit_v2 import comparators as CMP

    g = np.asarray(comps["chla"]["gbm_hist"], float)
    if expect_gbm_hist_sha is not None and BL.sha256_preds(g) != expect_gbm_hist_sha:
        raise M2LCmpError("O44: chl-a gbm_hist is not the deterministic bag")
    refit = {"chla": {"gbm_hist": g}}
    res = k2_recheck(SEL, units, {t: {n: v for n, v in c.items() if not (t == "chla" and n == "r10")}
                                  for t, c in comps.items()}, refit, y, cell, kind=kind, key=key, exclude=exclude)
    r10 = CMP.average_log10(comps["chla"]["mdn_b_hist"], g)
    if "r10" in comps["chla"] and not np.array_equal(np.asarray(comps["chla"]["r10"], float), r10, equal_nan=True):
        raise M2LCmpError("O44: the chl-a R-10 given is not the re-formed average")
    beat = res["targets"]["chla"]["units_beat"]
    res["o44"] = {"gbm_hist_beaten": bool(beat["gbm_hist"]), "r10_beaten": bool(beat["r10"]),
                  "passed": bool(beat["gbm_hist"] and beat["r10"]), "disclosure": O44_DISCLOSURE}
    res["passed"] = bool(res["passed"] and res["o44"]["passed"])
    return res


def k2_units_verified(SEL, tab, k2: dict) -> dict:
    """K2's stored Atlas unit predictions on the table (as ``main_k2``), after every network's preds.npz is checked
    against the sha256 K2 recorded (k2.json extra.atlas_preds_sha256)."""
    want = k2["extra"]["atlas_preds_sha256"]
    have = SEL.atlas_preds_sha256(ATLAS_ROOT)
    if have != want:
        raise M2LCmpError(f"Atlas preds differ from K2's record: {sorted(k for k in want if have.get(k) != want[k])}")
    return SEL.unit_predictions(SEL.assemble_atlas(ATLAS_ROOT, kind="aq"), tab.df)


def k2_comparators_verified(SEL, tab, bundle_res: dict, selection: dict, k2: dict) -> dict:
    """K2's comparators on the table, each from stored or sha-verified predictions:
    - GBM: the bundle's bags, each at its expected bag sha256 (K2's, or O44's for chl-a gbm_hist);
    - MDN_B: K2's stored member files, each at the sha256 K2 recorded (k2.json extra.member_preds_sha256), the
      per-sensor composite formed as K2 formed it;
    - R-10: ``average_log10(mdn_b_hist, gbm_hist)`` (for chl-a, the O44 re-formed average)."""
    from sentinel.models.orbit_v2 import comparators as CMP
    from sentinel.models.orbit_v3 import comparators as PC

    rec = k2["extra"]["member_preds_sha256"]
    kind, key, sensor = (tab.df[c].to_numpy(str) for c in ("kind", "key", "sensor"))
    out = {}
    for t in TARGETS:
        c = {}
        for fam in BL.GBM_FAMILIES:
            p = np.asarray(bundle_res["gbm_bags"][f"{t}__{fam}"], float)
            want = gbm_rule(t, fam, selection[t][fam]["bag_sha256"])["expected_sha256"]
            if BL.sha256_preds(p) != want:
                raise M2LCmpError(f"{t}/{fam}: bundle bag is not at its expected sha256")
            c[fam] = p
        for fam in BL.MDN_FAMILIES:
            sp = mdn_spec(selection[t][fam]["member"])
            halves = ("acolite_L89", "acolite_L57") if sp["input"] == "acolite_L89+L57" else (sp["input"],)
            ps = []
            for h in halves:
                nm = PC.mdn_name(h, sp["n_iter"], sp["x_log"], sp["head"], sp["readout"])
                if nm not in rec or BL.sha256_file(CMP_ROOT / nm / "preds.npz") != rec[nm]:
                    raise M2LCmpError(f"{nm}: preds.npz is not at the sha256 K2 recorded")
                ps.append(SEL.member_preds(CMP_ROOT / nm, kind, key, (t,)))
            c[fam] = SEL.per_sensor_composite(ps[0], ps[1], sensor)[t] if len(ps) == 2 else ps[0][t]
        c["r10"] = CMP.average_log10(c["mdn_b_hist"], c["gbm_hist"])
        out[t] = c
    return out


# ------------------------------------------------------------------------------------------------ main
def write_json(p: Path, obj) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=_jsonable))


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def check_out(out: Path, mode: str, part: str) -> None:
    out = Path(out).resolve()
    real = OUT_REAL.resolve()
    if mode == "dry-run":
        if out == real or real in out.parents or paths.RUNS_ROOT.resolve() in out.parents:
            raise M2LCmpError(f"--dry-run writes only to scratch, never under {paths.RUNS_ROOT}")
        return
    if out != real:
        raise M2LCmpError(f"--write writes only {real}")
    if (out / BL.SUMS).exists():
        raise M2LCmpError(f"{out}: a finished bundle exists; nothing is overwritten")
    if part in ("gbm_chla", "gbm_secchi", "mdn") and (out / "parts" / f"{part}.json").exists():
        raise M2LCmpError(f"{out}: part {part} already written; nothing is overwritten")


def provenance(ctx: dict) -> dict:
    import lightgbm
    import sklearn
    import torch

    from sentinel.models.orbit import baselines as BLN

    used = sorted({f["member"] for f in mdn_fits(ctx["selection"]).values()}
                  | {ctx["selection"][t][f]["member"] for t in TARGETS for f in BL.GBM_FAMILIES})
    return {"script": SCRIPT_REL, "script_sha256": BL.sha256_file(REPO / SCRIPT_REL),
            "cmp_bundle_l_sha256": BL.sha256_file(REPO / "sentinel/models/orbit_v3/cmp_bundle_l.py"),
            "k2_script_sha256": K2_SCRIPT_SHA256, "k2_json_sha256": K2_JSON_SHA256, "k2_csv_sha256": K2_CSV_SHA256,
            "members": {m: {"member_json_sha256": BL.sha256_file(CMP_ROOT / m / "member.json"),
                            "preds_sha256": BL.sha256_file(CMP_ROOT / m / "preds.npz")} for m in used},
            "versions": {"lightgbm": lightgbm.__version__, "torch": torch.__version__, "sklearn": sklearn.__version__,
                         "numpy": np.__version__, "pandas": pd.__version__},
            "gbm_num_threads": int(BLN.N_THREADS), "guard": ctx["guard"],
            "dev_v6a_info_sha256": BL.sha256_file(Path(ctx["v6_dir"]) / "info.json"), "mode": ctx["mode"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true", help="refit into --out (scratch) and report parity")
    g.add_argument("--write", action="store_true", help=f"write the bundle to {OUT_REAL} (code pin required)")
    ap.add_argument("--out", type=Path, help="--dry-run: the scratch directory")
    ap.add_argument("--part", default="all", choices=PARTS + ("all",))
    ap.add_argument("--expect-dry-run", type=Path, help="--write: a finished dry run whose predictions must recur")
    a = ap.parse_args(argv)
    mode = "write" if a.write else "dry-run"
    if a.write:                                            # P3-1, on entry, before anything is read
        from sentinel.models.orbit_v3 import codepin as CP

        CP.require_code_pin((SCRIPT_REL,), what=f"orbit_r3_m2l_comparators --write --part {a.part}")
        if a.out is not None and Path(a.out).resolve() != OUT_REAL.resolve():
            raise M2LCmpError(f"--write writes only {OUT_REAL}")
        out = OUT_REAL
        if a.expect_dry_run is None or not (Path(a.expect_dry_run) / "parity.json").is_file():
            raise M2LCmpError("--write needs --expect-dry-run DIR of a finished dry run (parity.json)")
        dry = json.loads((Path(a.expect_dry_run) / "parity.json").read_text())
        if not dry.get("passed") or dry.get("mode") != "dry-run":
            raise M2LCmpError(f"{a.expect_dry_run}: the dry run did not pass")
    else:
        if a.out is None:
            raise M2LCmpError("--dry-run needs --out (scratch)")
        if a.expect_dry_run is not None:
            raise M2LCmpError("--expect-dry-run is for --write")
        out = Path(a.out)
    parts = PARTS if a.part == "all" else (a.part,)
    for p in parts:
        check_out(out, mode, p)
    from sentinel.models.orbit_v3 import devv6a as V
    from sentinel.models.orbit_v3 import stamp as ST3

    ST3.require_round3_stamp(f"orbit_r3_m2l_comparators {mode}")
    selection = load_k2_selection()
    SEL = load_selection_module()
    testl = load_testl_ids()
    log(f"{mode} part={a.part} out={out}: K2 selection verified; loading the Atlas table")
    t0 = time.time()
    dev, pix, v6, tab = load_table()
    gi = guard_table(tab, testl)
    from sentinel.models.orbit_v3 import atlas_data as AD

    ctx = {"tab": tab, "dev": dev, "pix": pix, "v6": v6, "SEL": SEL, "selection": selection, "testl": testl,
           "cells": AD.cells(tab), "guard": gi, "v6_dir": V.OUT, "mode": mode}
    log(f"table {gi['n_rows']} rows, roles {gi['roles']}, tblocks {gi['tblocks']}; Test-L clear "
        f"({time.time() - t0:.0f} s)")
    out.mkdir(parents=True, exist_ok=True)
    for p in parts:
        if p.startswith("gbm_"):
            run_gbm_part(p[4:], ctx, out)
        elif p == "mdn":
            run_mdn_part(ctx, out)
        else:
            ctx["provenance"] = provenance(ctx)
            res = run_finalize(ctx, out, expect=a.expect_dry_run if a.write else None, mode=mode)
            print(json.dumps({k: res[k] for k in ("passed", "gbm", "mdn", "mdn_refit_is_comparator")}, indent=1,
                             default=_jsonable))
    log("done")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ParityStop as e:
        print(f"STOP: {e}", file=sys.stderr)
        raise SystemExit(3)
