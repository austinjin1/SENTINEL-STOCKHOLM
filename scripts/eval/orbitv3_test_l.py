#!/usr/bin/env python
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M2L/test — the single look of SENTINEL-Orbit round 3 at Test-L (orbit_round3_amendment.md §6; lead rulings O24–O26,
O39–O44). Arm: SatWQ-Atlas only (§6.3). Mirrors ``scripts/eval/orbitv2_test_s.py`` in structure and guards.

The look-specific parts: ``sentinel/models/orbit_v3/looks_l.py`` (freeze, go row, claim, sealing, markers),
``sentinel/models/orbit_v3/testl_rows.py`` (the keys-only preparation and the protected loader) and
``sentinel/models/orbit_v3/claims_l.py`` (the rules). Nothing of the M2S look is patched.

Order of a real look (nothing is retried; a second start is refused):
  1. Everything that can fail without a protected value, BEFORE the claim: ``looks_l.load_freeze()`` (only the
     lead-written FREEZE_orbit_L.json, its stamp set, the round-3 stamp, the binding MDE re-derived and the lead's
     ``m2l_look_go`` row naming this FREEZE, O41 Q11; the required registry rows, review F-1), ``--allow-test``,
     ``--gpu`` (one GPU through the lock helper, never GPU 2, deterministic settings, recorded; review F-5), data
     pins, the third-party environment,
     every artefact at its frozen sha256 (the 9 Atlas ``model.pt``, the comparator bundle's SHA256SUMS, the 3 D3
     model directories, the 5 v1 checkpoints), ``testl_rows.prepare`` (lock and draw re-derived; the history index
     re-derived and equal to its pin; V-3), the completeness of the binding-MDE entry (the R-18b analogue), and the
     development tables (dev_v5m, dev_v6a, SRF centroids).
  2. ``looks_l.claim`` (refuses a registry row, a marker, a non-empty look folder or a missing go row).
  3. Inside the claim: ``testl_rows.load`` (locked rows, labels, spectra of rows and members); the rows are appended
     to the dev_v6a tables in memory (``testl_rows.extend_v6``) and one Atlas table is assembled; predictions of
     Atlas (each of the 9 networks as ``scripts/train/orbitv3_atlas.py`` predicts its rows; the 3 seed units and the
     reported 3-unit model as ``orbit_v2.units`` forms them), the 6 bundle comparators (``cmp_bundle_l.predict``),
     the D3 RFs (``d3rf.predict``; Hanly from the rows' packed window medians, Rubin from the window means read for
     the locked ids inside the claim, O43) and frozen v1 zero-shot (O41 Q7); one long table, sealed
     (``looks_l.seal_predictions``: access closes).
  4. Scores from the sealed table alone (``claims_l``): the {chl-a, Secchi} family (Holm 2, B = 10,000), the label
     rule of O41 Q6, the O42 sensitivity and the descriptive tables.
  5. Every value validated before anything is written (E1, ``orbit_v2.lookextra.Registration``); registry rows;
     ``SCORED.json``.

``--dry-run LABEL`` runs steps 2–4 on the K2 Landsat VALIDATION cell (O24: val role × L5/7/8/9 × ≤ 2023, in-lake,
not buffer-excluded) from the candidate's artefacts, under ``test_looks_dryrun/LABEL``, with no registry row, and
checks parity: Atlas within 2e-3 log10 of each network's stored ``preds.npz`` (O41 Q12), the bundle comparators equal
to the bundle's sha-verified ``val_preds.npz``, the D3 RFs equal to their ``k2_preds.parquet``. It reads no protected
row. The O39 draw is defined on the locked ids only and is not reused on validation (O26): in the dry run every
labelled row is "drawn", so the primary estimand equals the natural one; the O42 flags of the K2 cell come from the
pinned K2 touched-row file.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import signal
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402
from sentinel.models.orbit import guard as G1  # noqa: E402
from sentinel.models.orbit import pipeline as PL  # noqa: E402
from sentinel.models.orbit_v2 import lookextra as LX  # noqa: E402
from sentinel.models.orbit_v2 import train as TR  # noqa: E402
from sentinel.models.orbit_v2 import units as U  # noqa: E402
from sentinel.models.orbit_v3 import claims_l as CLL  # noqa: E402
from sentinel.models.orbit_v3 import looks_l as LL  # noqa: E402
from sentinel.models.orbit_v3 import testl_rows as TRL  # noqa: E402

LOOK = LL.LOOK
PLAN_REF = "docs/preregistration/orbit_round3_amendment.md §6; lead rulings O24-O26, O39-O44"
ATLAS_VARIANT = "main"
D3_MODELS = {"hanly_chla": ("hanly", "chla"), "hanly_secchi": ("hanly", "secchi"), "rubin_secchi": ("rubin", "secchi")}
ATLAS_PARITY_TOL = 2e-3                    # O41 Q12: log10, stored float32 val preds
REAL_CELL, DRY_CELL = "testL", "valxlandsat"
SEL_SCRIPT = "scripts/adhoc/orbit/orbit_r3_atlas_selection.py"
O42_K2_FILE = paths.RUNS_ROOT / "orbit" / "round3" / "o42_touched_rows_20261214.csv"
O42_K2_SHA256 = "f8b6133b1b5121363c97af830a914c5dd4de5fbef7a0d48cdac28a2f143c79f2"
DISCLOSURES = (
    "O39: the §6.4 draw was executed on 2026-12-14, after the Atlas and comparator fits and before any Test-L number, "
    "keys only, by the procedure fixed in O39.",
    "O44: LightGBM l2 training at 6 threads is not bit-reproducible. K2's chl-a history-GBM bag was replaced by a "
    "deterministic single-thread refit with identical inputs and early-stopping rounds, and K2 was re-checked against "
    "it.",
    "O42: V-1 and V-2 (wqp_v2 same-day station merge) accepted and disclosed; the Test-L touched-row counts and the "
    "sensitivity without them are reported (descriptive).",
    "O40/D3: the D3 comparators are 'RF re-implemented after Hanly, Webster, Soranno 2025' and 'RF re-implemented "
    "after Rubin et al. 2021', with the deviation list of sentinel/models/orbit_v3/d3rf.py.",
    "O41: lead ruling O41 (row 2c01525d0d2a) governs this look's design; v1 zero-shot is descriptive (Q7).",
    CLL.HISTORY_DISCLOSURE)
NEVER_GPUS = (2,)                          # another user's card (project rule): never used, whatever the lock offers


def _log_result(**k):
    from sentinel.core.registry import log_result

    return log_result(**k)


def resolve(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else paths.RUNS_ROOT / p


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ artefacts
def atlas_dirs(art: dict) -> dict:
    root, var = resolve(art["atlas"]["root"]), art["atlas"].get("variant")
    if var != ATLAS_VARIANT:
        raise SystemExit(f"the Test-L arm is Atlas {ATLAS_VARIANT!r} (§6.3), not {var!r}")
    return {(u, i): root / var / f"u{u}i{i}" for u in TR.UNITS for i in TR.INITS}


def check_artifacts(freeze: dict) -> dict:
    """Step 1: the artefact list is complete and every file has its frozen sha256 (9 Atlas networks, the comparator
    bundle, the 3 D3 RFs, the 5 v1 networks)."""
    from sentinel.models.orbit_v3 import cmp_bundle_l as BL
    from sentinel.models.orbit_v3 import d3rf as D3

    art, w, sm = freeze.get("artifacts") or {}, freeze["weights_sha256"], freeze["sealed_models"]
    if any(not art.get(k) for k in ("atlas", "comparators", "d3", "v1")):
        raise SystemExit("the freeze names no artifacts for Atlas, the comparator bundle, the D3 RFs and v1")
    nets = atlas_dirs(art)
    for (u, i), d in nets.items():
        meta = json.loads((d / "network.json").read_text()) if (d / "network.json").is_file() else {}
        if not (d / "DONE").is_file() or (meta.get("variant"), meta.get("unit"), meta.get("init"), meta.get("seed")) \
                != (ATLAS_VARIANT, u, i, TR.network_seed(u, i)) or meta.get("smoke") or not meta.get("selectable"):
            raise SystemExit(f"{d}: not the complete selectable Atlas network u{u}i{i}")
        LL.verify_weights(freeze, f"atlas@u{u}i{i}", d / "model.pt")
    broot = resolve(art["comparators"]["root"])
    try:
        b = BL.load(broot)                                          # verifies SHA256SUMS before anything else
    except BL.BundleError as e:
        raise SystemExit(str(e)) from e
    if b["sha256sums_sha256"] != w.get("comparators_L"):
        raise SystemExit(f"{broot}: SHA256SUMS is not the frozen comparator bundle")
    man = b["manifest"]
    for t in CLL.FAMILY:
        if not set(CLL.BUNDLE_COMPARATORS) <= set((man.get("comparators") or {}).get(t, {})):
            raise SystemExit(f"the bundle lacks a {t} claim comparator of O41 Q1")
    if (man["gbm"].get("chla__gbm_hist") or {}).get("rule") != "o44_deterministic" \
            or not man["comparators"]["chla"]["r10"].get("o44_reformed"):
        raise SystemExit("the chl-a gbm_hist of the bundle is not O44's deterministic refit")
    d3 = {}
    for key, (paper, t) in D3_MODELS.items():
        d = resolve(art["d3"][key])
        rec = json.loads((d / D3.RECORD_FILE).read_text())
        sha = D3.sha_file(d / D3.MODEL_FILE)
        if (rec.get("paper"), rec.get("target")) != (paper, t) or sha != rec.get("model_sha256") \
                or sha != w.get(f"d3:{key}"):
            raise SystemExit(f"{d}: not the frozen D3 model {key}")
        d3[key] = d
    cks = list(art["v1"]["satwq_checkpoints"])
    v1f = json.loads(Path(G1.FREEZE_FILE).read_text())
    if [str(resolve(c)) for c in cks] != [str(resolve(c)) for c in v1f.get("satwq_checkpoints") or []]:
        raise SystemExit("artifacts.v1.satwq_checkpoints is not FREEZE_orbit.json's (O20)")
    for c in cks:
        name = Path(c).parent.name
        LL.verify_weights(freeze, name, resolve(c))
        if (v1f.get("weights_sha256") or {}).get(name) != w.get(name):
            raise SystemExit(f"v1 network {name}: sha256 differs from FREEZE_orbit.json's")
    if int(sm.get("v1_zero_shot_networks", -1)) != len(cks):
        raise SystemExit("sealed_models.v1_zero_shot_networks differs from the v1 checkpoints")
    try:
        CLL.sealed_columns(sm)
    except CLL.ClaimError as e:
        raise SystemExit(str(e)) from e
    return {"atlas": nets, "bundle_root": broot, "bundle_sums": b["sha256sums_sha256"], "d3": d3,
            "v1": [resolve(c) for c in cks]}


# ------------------------------------------------------------------------------------------------ predictions
def predict_atlas(tab, rows: np.ndarray, nets: dict, device) -> tuple[list, dict]:
    """(targets, {(unit, init): (w, mu, sg)}) of the 9 frozen networks on table rows ``rows``, predicted exactly as
    ``scripts/train/orbitv3_atlas.py`` predicts its rows (L124–134)."""
    import torch

    from sentinel.models.orbit import satwq as V1
    from sentinel.models.orbit_v3 import atlas_data as AD
    from sentinel.models.orbit_v3 import atlas_train as AT

    targets, out = None, {}
    for (u, i), d in nets.items():
        ck = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
        cfg = ck["config"]
        if (cfg.get("variant"), cfg.get("unit"), cfg.get("init"), ck.get("seed")) != (ATLAS_VARIANT, u, i,
                                                                                      TR.network_seed(u, i)):
            raise SystemExit(f"{d}: model.pt is not Atlas {ATLAS_VARIANT} u{u}i{i}")
        targets = list(ck["targets"]) if targets is None else targets
        if list(ck["targets"]) != targets:
            raise SystemExit(f"{d}: its heads differ from the first network's")
        model = AT.build_model(cfg, len(targets), len(ck.get("voc") or {})).to(device)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        ys = np.full((len(rows), len(targets)), np.nan, np.float32)
        ds = AD.AtlasSet(tab, rows, ys, members_s2_only=cfg["s2_only"], onehot=cfg["band_mode"] == "onehot",
                         history_off=not cfg["history"])
        out[(u, i)] = V1.predict_mixture(model, ds, device, ck["y_mean"], ck["y_std"])
    return targets, out


def atlas_columns(targets: list, nets: dict) -> dict:
    """{column: {target: [N] log10}}: the reported 3-unit model, the 3 seed units and the 9 networks (R-17)."""
    mats = {CLL.ARM: U.medians(U.arm_mixture(nets))}
    mats.update({f"{CLL.ARM}@unit{u}": U.medians(U.unit_mixture(nets, u)) for u in TR.UNITS})
    mats.update({f"{CLL.ARM}@u{u}i{i}": U.medians(m) for (u, i), m in nets.items()})
    return {c: {t: m[:, j] for j, t in enumerate(targets)} for c, m in mats.items()}


def subtable(tab, rows: np.ndarray):
    """The table restricted to AquaCorr rows (no view S): every bundle feature of a row depends on that row only."""
    import dataclasses

    rows = np.asarray(rows, np.int64)
    if (tab.df.kind.to_numpy()[rows] == "dev").any() or (tab.s_idx[rows] >= 0).any():
        raise SystemExit("the comparator rows must be AquaCorr rows without view S")
    return dataclasses.replace(tab, df=tab.df.iloc[rows].reset_index(drop=True), y_log=tab.y_log[rows],
                               s_idx=tab.s_idx[rows], a_idx=tab.a_idx[rows], h_idx=tab.h_idx[rows],
                               h_dt=tab.h_dt[rows], meta={"n_dev": 0, "n_aq": int(len(rows)),
                                                          "geo": tab.meta["geo"][rows]})


def predict_bundle(info: dict, sub) -> dict:
    from sentinel.models.orbit_v3 import cmp_bundle_l as BL

    res = BL.predict(info["bundle_root"], sub, targets=CLL.FAMILY)
    if res["sha256sums_sha256"] != info["bundle_sums"]:
        raise SystemExit("the comparator bundle changed between the check and the prediction")
    return {t: {c: np.asarray(res["comparators"][t][c], float) for c in CLL.BUNDLE_COMPARATORS} for t in CLL.FAMILY}


def predict_d3(freeze: dict, info: dict, ids: np.ndarray, sensor: np.ndarray, hanly_acq: pd.DataFrame,
               rubin_reader) -> tuple[dict, dict]:
    """({target: {paper: [N] log10}}, {key: [N] natural}): the D3 RFs on rows ``ids`` (Hanly from the packed window
    medians, as ``d3rf.hanly_frame``; Rubin from ``rubin_reader(ids)``)."""
    from sentinel.models.orbit_v3 import d3rf as D3

    frames = {"hanly": D3.hanly_frame(hanly_acq, ids), "rubin": rubin_reader(ids)}
    out, nat = {t: {} for t in CLL.FAMILY}, {}
    for key, (paper, t) in D3_MODELS.items():
        f = frames[paper]
        if not np.array_equal(f.matchup_id.to_numpy(np.int64), ids) or not np.array_equal(
                f.sensor.astype(str).to_numpy(), np.asarray(sensor, str)):
            raise SystemExit(f"D3 {key}: the band frame is not the rows' (ids or sensors differ)")
        p = D3.predict(info["d3"][key], f, expected_sha256=freeze["weights_sha256"][f"d3:{key}"])
        nat[key] = p
        out[t][paper] = np.log10(p)
    return out, nat


def predict_v1zs(ckpts: list, refl: np.ndarray, lam: np.ndarray, device) -> dict:
    """O41 Q7: frozen v1 zero-shot. The window-median ρ as one pseudo-pixel, the Landsat bands at their SRF centroids
    (``refl`` / ``lam``: the Atlas store rows of view A), unused slots NaN, zero geometry input, context off.
    {column: {target: [N] log10}}: ``v1zs`` (the 5-network equal-weight mixture's median) and ``v1zs@s<i>``."""
    import torch

    from sentinel.models.orbit import data as D
    from sentinel.models.orbit.satwq import Batchable, SatWQNet, predict_mixture

    n, k = refl.shape
    B = len(D.BANDS)
    if k > B:
        raise SystemExit("more acquisition slots than v1 band tokens")
    R = np.full((n, 1, B), np.nan, np.float32)
    L = np.full((n, B), 500.0, np.float32)                  # masked slots: a finite λ (as AtlasSet)
    ok = np.isfinite(refl) & np.isfinite(lam)
    R[:, 0, :k] = np.where(ok, refl, np.nan)
    L[:, :k] = np.where(ok, lam, 500.0)
    mixes, out = [], {}
    for s, c in enumerate(ckpts):
        ck = torch.load(c, map_location="cpu", weights_only=False)
        m = SatWQNet(**ck["arch"]).to(device)
        m.load_state_dict(ck["state_dict"])
        nm = PL.Norm.from_dict(ck["norm"])
        nt = len(nm.y_mean)
        ds = Batchable(R, np.ones(n, np.int64), np.zeros((n, 1, 2), np.float32), L,
                       np.zeros((n, int(ck["arch"]["n_geo"])), np.float32),
                       np.zeros((n, int(ck["arch"]["n_ctx"])), np.float32), np.full((n, nt), np.nan, np.float32))
        mix = predict_mixture(m, ds, device, nm.y_mean, nm.y_std, ctx_off=True)
        mixes.append(mix)
        out[f"{CLL.V1ZS}@s{s}"] = U.medians(mix)
    ens = (np.concatenate([x[0] / len(mixes) for x in mixes], -1), np.concatenate([x[1] for x in mixes], -1),
           np.concatenate([x[2] for x in mixes], -1))
    out[CLL.V1ZS] = TR.mixture_median(ens)[:, :, 0]
    return {col: {t: m[:, j] for j, t in enumerate(D.TARGETS)} for col, m in out.items()}


def long_table(df: pd.DataFrame, y: dict, preds: dict, drawn: set, touched: set, n_v1: int) -> pd.DataFrame:
    """One row per (row, target) with a finite label. ``df``: matchup_id, block, waterbody, sensor, wqp_site_date;
    ``y``: {target: [N] log10}; ``preds``: {column: {target: [N] log10}}; ``drawn`` / ``touched``: {(target, id)}."""
    rid = df.matchup_id.astype(np.int64).to_numpy()
    sensor = df.sensor.astype(str).to_numpy()
    grp = np.where(np.isin(sensor, CLL.SENSOR_GROUPS["L5/7"]), "L5/7",
                   np.where(np.isin(sensor, CLL.SENSOR_GROUPS["L8/9"]), "L8/9", ""))
    if (grp == "").any():
        raise SystemExit("a scored row is not Landsat 5/7/8/9")
    cols = CLL.member_columns() + [CLL.cmp_col(c) for c in CLL.ALL_COMPARATORS] + CLL.v1zs_columns(n_v1)
    out = []
    for t in CLL.TARGETS:
        has = np.isfinite(y[t])
        if not has.any():
            continue
        f = {"target": t, "row_id": rid.astype(str), "block": df.block.astype(str).to_numpy(),
             "waterbody": df.waterbody.astype(str).to_numpy(), "sensor": sensor, "sensor_group": grp,
             "source_stratum": np.where(df.wqp_site_date.astype(bool).to_numpy(), "wqp_site_date", "other"),
             "drawn": np.array([(t, int(r)) in drawn for r in rid]),
             "o42_touched": np.array([(t, int(r)) in touched for r in rid]), "y": y[t]}
        for c in cols:
            key = c[len(CLL.cmp_col("")):] if c.startswith(CLL.cmp_col("")) else c
            f[c] = np.asarray(preds.get(key, {}).get(t, np.full(len(rid), np.nan)), float)
        out.append(pd.DataFrame(f)[has])
    tab = pd.concat(out, ignore_index=True)
    return tab[list(CLL.TABLE_COLS) + cols]


def is_determinism_warning(category: str, message: str) -> bool:
    """Re-check R-1: a warning of ``torch.use_deterministic_algorithms(True, warn_only=True)`` (an op without a
    deterministic implementation) or any other warning about determinism. The nested-tensor "prototype" UserWarning
    and other warnings are recorded but not counted."""
    m = str(message).lower()
    return "determinis" in m and "prototype" not in m


@contextmanager
def capture_warnings(stage: str, sink: list):
    """Every warning raised inside the block (simplefilter "always") is appended to ``sink`` as {stage, category,
    message, where, determinism} and NOT shown again."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            yield
        finally:
            for w in caught:
                cat = w.category.__name__
                sink.append({"stage": stage, "category": cat, "message": str(w.message)[:500],
                             "where": f"{w.filename}:{w.lineno}",
                             "determinism": is_determinism_warning(cat, str(w.message))})


def warning_record(sink: list) -> dict:
    return {"warnings": list(sink), "n_warnings": len(sink),
            "n_determinism_warnings": int(sum(bool(w["determinism"]) for w in sink))}


def check_determinism(p: dict, *, dry: bool) -> int:
    """Re-check R-1 (lead ruling on F-5): the DRY RUN refuses on any determinism warning; the real look records the
    count and never aborts on it."""
    n = int(p.get("n_determinism_warnings", 0))
    if dry and n:
        raise SystemExit(f"dry run: {n} determinism warning(s) during the predictions (re-check R-1); see the record")
    return n


def predict_rows(freeze: dict, info: dict, tab, rows: np.ndarray, *, hanly_acq, rubin_reader, device) -> dict:
    """Every sealed column on table rows ``rows`` (AquaCorr rows). Every warning of every prediction path (Atlas,
    the bundle comparators, D3, v1 zero-shot) is captured and recorded (re-check R-1)."""
    df = tab.df.iloc[rows]
    sink: list = []
    with capture_warnings("atlas", sink):
        targets, nets = predict_atlas(tab, rows, info["atlas"], device)
        preds = atlas_columns(targets, nets)
    with capture_warnings("bundle", sink):
        bundle = predict_bundle(info, subtable(tab, rows))
    ids = df.key.astype(np.int64).to_numpy()
    with capture_warnings("d3", sink):
        d3, d3_nat = predict_d3(freeze, info, ids, df.sensor.astype(str).to_numpy(), hanly_acq, rubin_reader)
    for t in CLL.FAMILY:
        for c, p in {**bundle[t], **d3[t]}.items():
            preds.setdefault(c, {})[t] = p
    st = tab.store
    with capture_warnings("v1_zero_shot", sink):
        preds.update(predict_v1zs(info["v1"], st.refl[tab.a_idx[rows]], st.lam[tab.a_idx[rows]], device))
    return {"preds": preds, "nets": nets, "targets": targets, "bundle": bundle, "d3_natural": d3_nat,
            **warning_record(sink)}


def seal(freeze: dict, tab, rows, meta: pd.DataFrame, p: dict, drawn: set, touched: set, record: dict, *,
         root: str, cell: str, register: bool) -> dict:
    y = {t: tab.y_log[rows, tab.targets.index(t)] for t in CLL.TARGETS}
    lt = long_table(meta, y, p["preds"], drawn, touched, int(freeze["sealed_models"]["v1_zero_shot_networks"]))
    pred_dir = LL.look_dir(LOOK, root) / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=False)
    lt.to_parquet(pred_dir / f"cell_{cell}.parquet", index=False)
    PL.write_json(pred_dir / "predict.json", {**record, "n_table_rows": int(len(lt)),
                                              "n_rows_by_target": lt.target.value_counts().to_dict()})
    return LL.seal_predictions(pred_dir, root, freeze=freeze,
                               required=CLL.sealed_columns(freeze["sealed_models"]), register=register)


# ------------------------------------------------------------------------------------------------ scoring
def flatten(fam: dict, analysis: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, mem = [], []
    for t, e in fam["endpoints"].items():
        hm = e.get("holm") or {}
        for est in CLL.ESTIMANDS:
            x = e[est]
            base = {"analysis": analysis, "target": t, "estimand": est, "status": e["status"],
                    "confirmatory": e["confirmatory"], "n": x["n"], "n_labelled": x["n_labelled"],
                    "n_dropped_nonfinite": x["n_dropped_nonfinite"], "n_blocks": x["n_blocks"],
                    "mdsa_arm": x["mdsa"].get(CLL.ARM), "p_iu": x["p_iu"], "all_favour": x["all_favour"],
                    "per_seed_passed": bool(x["per_seed"].get("passed")),
                    "per_seed_k_networks": x["per_seed"].get("k_networks"),
                    "natural_all_negative": e["natural_all_negative"],
                    "p_holm": hm.get("p_holm") if est == "primary" else None,
                    "rejected": hm.get("rejected") if est == "primary" else None,
                    "label": bool(e["label"]) if analysis == "main" else None}
            for c in x["comparators"]:
                pr = x["pairs"].get(c, {})
                rows.append({**base, "comparator": c, "mdsa_comparator": x["mdsa"].get(CLL.cmp_col(c)),
                             "diff": pr.get("diff"), "ci_low": pr.get("ci_low"), "ci_high": pr.get("ci_high"),
                             "p_value": pr.get("p_value")})
            mem += [{"analysis": analysis, "target": t, "estimand": est, "member": k, "mdsa": v, "n": x["n"]}
                    for k, v in x["mdsa"].items() if not k.startswith(CLL.cmp_col(""))]
    return pd.DataFrame(rows), pd.DataFrame(mem)


def score(pred_dir: Path, freeze: dict, status: dict, cell: str, n_boot: int, *, dry: bool) -> dict:
    """Step 4, from the sealed table only. The real look uses B = 10,000 and nothing else."""
    if not dry and int(n_boot) != CLL.N_BOOT:
        raise SystemExit(f"the look uses B = {CLL.N_BOOT} (§6.4); B = {n_boot} is refused")
    tab = pd.read_parquet(pred_dir / f"cell_{cell}.parquet")
    n1 = int(freeze["sealed_models"]["v1_zero_shot_networks"])
    cap = None if dry else CLL.K_CAP                    # dry run: every labelled validation row is 'drawn'
    fam = CLL.family(tab, status, n_boot=n_boot, k_cap=cap)
    sens = CLL.o42_sensitivity(tab, status, n_boot=n_boot, k_cap=cap)
    e1, m1 = flatten(fam, "main")
    e2, m2 = flatten(sens, "o42_sensitivity")
    labels = [{"target": t, "scope": CLL.SCOPE, "disclosure": CLL.HISTORY_DISCLOSURE,
               "per_seed": CLL.PER_SEED_SENTENCE + "; "
               + U.PER_SEED_SENTENCE.format(k=fam["endpoints"][t]["primary"]["per_seed"].get("k_networks"))}
              for t in fam["labels"]]
    rec = json.loads((pred_dir / "predict.json").read_text())
    summary = {"look": LOOK, "n_boot": int(n_boot), "labels": labels, "n_labels": len(labels),
               "counts_sentence": CLL.counts_sentence(fam), "binding_status": status,
               "not_confirmatory": [t for t, e in fam["endpoints"].items() if not e["confirmatory"]],
               "q10_unlabelled": rec.get("q10_unlabelled"), "o42_touched": rec.get("o42_touched"),
               "o42_touched_scored": sens["n_touched_scored"], "disclosures": list(DISCLOSURES),
               "device": rec.get("device"), "warnings": rec.get("warnings"),
               "n_determinism_warnings": rec.get("n_determinism_warnings")}
    return {"summary": summary, "tables": {
        "endpoints": pd.concat([e1, e2], ignore_index=True), "members": pd.concat([m1, m2], ignore_index=True),
        "strata": pd.json_normalize(CLL.strata(tab, n1)), "descriptive": CLL.descriptive_scores(tab, n1, n_boot=n_boot)}}


def write_scores(res: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=False)
    for name, t in res["tables"].items():
        t.to_csv(out_dir / f"{name}.csv", index=False)
    PL.write_json(out_dir / "summary.json", res["summary"])


def build_registration(res: dict, freeze: dict, out_dir: Path) -> LX.Registration:
    """Every reported number validated before anything is written (E1): endpoint scores and paired differences of
    both estimands (main and O42 sensitivity), members, descriptive scores, strata, labels."""
    common = {"workstream": LL.WORKSTREAM, "experiment": LL.experiment(LOOK, freeze["data_version"]),
              "data_manifests": [f"orbit_{freeze['data_version']}"], "artifacts": [str(out_dir)],
              "config": {"freeze_sha256": freeze["_sha256"]}}
    reg = LX.Registration(common)
    nb = res["summary"]["n_boot"]
    ci = f"paired role-block cluster bootstrap (B={nb}, seed {CLL.SEED}; +1-corrected p, R-17a)"
    seen = set()
    for r in res["tables"]["endpoints"].to_dict("records"):
        split = f"{LOOK} Test-L ({r['analysis']}; {r['estimand']})"
        where = f"{split} / {r['target']} vs {r['comparator']}"
        if r["diff"] is None or not np.isfinite(r["diff"]):
            reg.skip("endpoint_not_evaluable", where, f"no common row with every model finite (n={r['n']})")
            continue
        for model, val, base in ((CLL.ARM, r["mdsa_arm"], False),
                                 (CLL.cmp_col(r["comparator"]), r["mdsa_comparator"], True)):
            if (split, r["target"], model) not in seen:
                seen.add((split, r["target"], model))
                reg.add("endpoint_mdsa", where, model=model, metric="mdsa", value=val, target=r["target"],
                        split=split, n=int(r["n"]), is_baseline=base, notes=f"status {r['status']}")
        reg.add("paired_diff", where, model=CLL.ARM, metric=f"mdsa_diff_vs_{r['comparator']}", value=r["diff"],
                ci_low=r["ci_low"], ci_high=r["ci_high"], ci_method=ci, target=r["target"], split=split, n=int(r["n"]),
                notes=f"status {r['status']}; negative favours Atlas" + (
                    "" if r["analysis"] == "main" else "; O42 sensitivity, descriptive"),
                extra={k: r[k] for k in ("p_value", "p_holm", "rejected", "p_iu", "all_favour", "per_seed_passed",
                                         "natural_all_negative", "label", "n_blocks", "confirmatory")})
    for r in res["tables"]["members"].to_dict("records"):
        if r["member"] != CLL.ARM and r["analysis"] == "main":
            split = f"{LOOK} Test-L (main; {r['estimand']})"
            reg.add("member_mdsa", f"{split} / {r['target']} / {r['member']}", model=r["member"], metric="mdsa",
                    value=r["mdsa"], target=r["target"], n=int(r["n"]), split=split, notes="single member (R-17)")
    d = res["tables"]["descriptive"]
    for r in (d[d["model"].notna()].to_dict("records") if len(d) else []):
        split = f"{LOOK} Test-L natural (descriptive)"
        reg.add("descriptive_mdsa", f"{split} / {r['target']} / {r['model']}", model=r["model"], metric="mdsa",
                value=r["mdsa"], ci_low=r["mdsa_ci_low"], ci_high=r["mdsa_ci_high"],
                ci_method="role-block cluster bootstrap (percentile)", target=r["target"], split=split,
                n=int(r["n_scorable"]), notes="descriptive (§6.3; v1 zero-shot O41 Q7)")
    for r in res["tables"]["strata"].to_dict("records"):
        split = f"{LOOK} Test-L {r['estimand']} / {r['stratum']} (descriptive)"
        diffs = {k[len("diff_vs."):]: v for k, v in r.items() if k.startswith("diff_vs.") and v is not None
                 and np.isfinite(float(v))}
        if not diffs:
            reg.skip("stratum_counts_only", f"{split} / {r['target']}", str(r.get("note")))
            continue
        for c, v in diffs.items():
            reg.add("stratum_diff", f"{split} / {r['target']} vs {c}", model=CLL.ARM, metric=f"mdsa_diff_vs_{c}",
                    value=v, target=r["target"], split=split, n=int(r["n_common"]),
                    notes="descriptive stratum, point estimate only")
    s = res["summary"]
    reg.add("labels", f"{LOOK} labels", model="orbit_v3_test_look_l", metric="n_labels", value=s["n_labels"],
            split=f"{LOOK} labels", notes=s["counts_sentence"] + "; " + CLL.SCOPE,
            extra={k: s[k] for k in ("labels", "binding_status", "q10_unlabelled", "o42_touched", "o42_touched_scored",
                                     "disclosures", "not_confirmatory")})
    return reg


# ---------------------------------------------------------------------------------------------- dry run
def dry_freeze(candidate: Path, label: str) -> tuple[dict, list]:
    """The candidate's entries as a stand-in freeze for a dry run on validation rows. It never unlocks a protected
    row (``looks_l.load_freeze`` is not involved) and nothing is registered."""
    if not Path(candidate).is_file():
        raise SystemExit(f"{candidate}: no candidate file (a dry run reads the artefacts it names)")
    cand = json.loads(Path(candidate).read_text())
    for k in ("artifacts", "sealed_models", "weights_sha256"):
        if not isinstance(cand.get(k), dict):
            raise SystemExit(f"{candidate}: no {k!r} entry")
    assumed = ["every labelled K2 row is 'drawn' (the O39 draw is not reused on validation, O26)"]
    try:
        status = CLL.binding_status(cand)
    except CLL.ClaimError:
        status = {t: {"status": "confirmatory"} for t in CLL.FAMILY}
        assumed.append("both endpoints confirmatory (no valid binding_mde entry in the candidate)")
    return {**cand, "_sha256": f"dryrun:{label}", "_path": None, "data_version": LL.DATA_VERSION,
            "_binding_status": status}, assumed


def k2_rows(tab) -> np.ndarray:
    """O24: the K2 Landsat validation cell, by the K2 script's own ``landsat_cell``."""
    SEL = _load("orbit_r3_atlas_selection_for_l", SEL_SCRIPT)
    return np.flatnonzero(SEL.landsat_cell(tab.df))


def o42_k2_flags() -> set:
    if not O42_K2_FILE.is_file() or LL._sha_file(O42_K2_FILE) != O42_K2_SHA256:
        raise SystemExit(f"{O42_K2_FILE}: missing or not the pinned O42 K2 file")
    f = pd.read_csv(O42_K2_FILE)
    return {(str(t), int(m)) for t, m in zip(f.target, f.matchup_id)}


def rubin_copy_reader(registry_path=None):
    """Dry run only: the Rubin inputs of validation rows from the pinned non-test copy, as the D3 fit read them."""
    from sentinel.core.registry import read_registry
    from sentinel.models.orbit_v3 import d3rf as D3

    rows = [r for r in read_registry(registry_path) if r.get("experiment") == D3.COPY_PIN_EXPERIMENT]
    if len(rows) != 1 or Path((rows[0].get("extra") or {}).get("path", "")) != D3.NONTEST_COPY:
        raise SystemExit("the non-test copy pin is missing or not unique")
    sha = rows[0]["extra"]["sha256"]

    def read(ids):
        f = D3.read_rubin_means(ids, copy_sha256=sha)
        pos = pd.Series(np.arange(len(f)), index=f.matchup_id.to_numpy(np.int64))
        return f.iloc[pos.loc[np.asarray(ids, np.int64)].to_numpy()].reset_index(drop=True)
    return read


def parity(info: dict, tab, rows: np.ndarray, p: dict) -> dict:
    """Dry run only: Atlas within 2e-3 log10 of each network's stored preds.npz (O41 Q12); the bundle comparators
    equal to the bundle's val_preds.npz; the D3 RFs equal to their k2_preds.parquet."""
    from sentinel.models.orbit_v3 import d3rf as D3

    df = tab.df.iloc[rows]
    kind, key = df.kind.to_numpy(str), df.key.to_numpy(str)
    out = {"atlas": {}, "bundle": {}, "d3": {}}
    for (u, i), d in info["atlas"].items():
        with np.load(d / "preds.npz") as z:
            pos = pd.Series(np.arange(len(z["key"])), index=pd.MultiIndex.from_arrays([z["kind"].astype(str),
                                                                                        z["key"].astype(str)]))
            ix = pos.reindex(pd.MultiIndex.from_arrays([kind, key])).to_numpy()
            if np.isnan(ix).any() or list(z["targets"].astype(str)) != list(p["targets"]):
                raise SystemExit(f"atlas u{u}i{i}: stored preds.npz lacks a dry-run row or its targets differ")
            ix = ix.astype(np.int64)
            stored = U.medians(tuple(np.asarray(z[k][ix], np.float64) for k in ("w", "mu", "sg")))
        ours = U.medians(p["nets"][(u, i)])
        if (np.isfinite(stored) != np.isfinite(ours)).any():
            raise SystemExit(f"atlas u{u}i{i}: finite on other rows than the stored predictions")
        worst = float(np.nanmax(np.abs(stored - ours)))
        out["atlas"][f"u{u}i{i}"] = worst
        if not worst <= ATLAS_PARITY_TOL:
            raise SystemExit(f"atlas u{u}i{i}: {worst:.3g} log10 from the stored preds.npz (> {ATLAS_PARITY_TOL})")
    with np.load(info["bundle_root"] / "val_preds.npz") as z:
        pos = pd.Series(np.arange(len(z["key"])), index=pd.MultiIndex.from_arrays([z["kind"].astype(str),
                                                                                    z["key"].astype(str)]))
        ix = pos.reindex(pd.MultiIndex.from_arrays([kind, key])).to_numpy()
        if np.isnan(ix).any():
            raise SystemExit("the bundle's val_preds.npz lacks a dry-run row")
        ix = ix.astype(np.int64)
        for t in CLL.FAMILY:
            for c in CLL.BUNDLE_COMPARATORS:
                a, b = p["bundle"][t][c], np.asarray(z[f"pred_{t}__{c}"], float)[ix]
                if not np.array_equal(a, b, equal_nan=True):
                    raise SystemExit(f"bundle {t}/{c}: differs from val_preds.npz by "
                                     f"{float(np.nanmax(np.abs(a - b))):.3g}")
                out["bundle"][f"{t}:{c}"] = 0.0
    mid = key.astype(np.int64)
    for k, d in info["d3"].items():
        s = pd.read_parquet(d / "k2_preds.parquet")
        pos = pd.Series(np.arange(len(mid)), index=mid)
        if not set(s.matchup_id.astype(np.int64)) <= set(mid):
            raise SystemExit(f"D3 {k}: a stored K2 row is not a dry-run row")
        ours = p["d3_natural"][k][pos.loc[s.matchup_id.astype(np.int64)].to_numpy()]
        if not np.array_equal(ours, s.pred.to_numpy(float)):
            raise SystemExit(f"D3 {k}: differs from k2_preds.parquet by "
                             f"{float(np.max(np.abs(ours - s.pred.to_numpy(float)))):.3g}")
        out["d3"][k] = {"n": int(len(s)), "max_abs": 0.0}
    return out


# ------------------------------------------------------------------------------------------------- main
def setup_device(use_gpu: bool) -> tuple:
    """Review F-5: Atlas (and v1 zero-shot) run on one GPU locked through the shared helper, never GPU 2, with
    deterministic settings; the device is recorded in ``predict.json`` and the summary. A CPU run is refused for the
    look and for the dry run (CPU predictions were not reproducible at the 1e-3 log10 level, review F-5)."""
    import os

    if not use_gpu:
        raise SystemExit("the look and its dry run run Atlas on a GPU through the lock helper: pass --gpu (review F-5)")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")          # read at CUDA initialisation
    g = PL.setup_gpu("orbit_v3_test_l")
    if int(g) in NEVER_GPUS:
        raise SystemExit(f"the lock helper offered GPU {g}, which this look never uses")
    import torch

    if not torch.cuda.is_available():
        raise SystemExit(f"GPU {g} was locked but CUDA is not available: refused (no CPU fallback)")
    # warn_only: an op without a deterministic CUDA kernel warns (logged) instead of raising, so that it can never
    # abort the look inside the claim; every op that has one uses it
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.set_num_threads(2)
    rec = {"type": "cuda", "gpu_index": int(g), "name": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "cuda": torch.version.cuda, "deterministic": "use_deterministic_algorithms(True, warn_only=True)",
           "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
    return torch.device("cuda"), rec


def _terminate(signum, frame):
    raise SystemExit(f"signal {signum}")


def load_dev():
    from sentinel.models.orbit import data as D
    from sentinel.models.orbit_v2 import devm as DM
    from sentinel.models.orbit_v3 import atlas_data as AD
    from sentinel.models.orbit_v3 import srf as SRF

    base, _, _ = D.load_dev(DM.BASE_VERSION)
    dev, pix, _f, _c, _i = DM.load(None, base=base)
    return dev, pix, AD.load_v6a(), SRF.centroids()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--allow-test", action="store_true", help="required for the real look")
    ap.add_argument("--dry-run", default=None, metavar="LABEL", help="K2 validation cell, no registry row")
    ap.add_argument("--candidate", default=str(LL.CANDIDATE_FILE), help="dry run: the candidate file")
    ap.add_argument("--n-boot", type=int, default=CLL.N_BOOT, help="dry run only; the look uses B = 10,000")
    ap.add_argument("--rescore-from-saved", action="store_true",
                    help="score sealed predictions of a look that stopped after sealing and before any score row")
    ap.add_argument("--gpu", action="store_true", help="lock one GPU with the shared helper (required, review F-5)")
    a = ap.parse_args(argv)
    dry = a.dry_run is not None
    if dry and (a.allow_test or a.rescore_from_saved):
        raise SystemExit("--dry-run reads validation rows only; it takes neither --allow-test nor --rescore-from-saved")
    if not dry and a.n_boot != CLL.N_BOOT:
        raise SystemExit(f"the look uses B = {CLL.N_BOOT} (§6.4)")
    root = f"{LL.DRYRUN_ROOT}/{a.dry_run}" if dry else LL.ROOT
    cell = DRY_CELL if dry else REAL_CELL
    # ---- step 1: everything that can fail without a protected value
    if dry:
        freeze, assumed = dry_freeze(Path(a.candidate), a.dry_run)
    else:
        freeze, assumed = LL.load_freeze(), []                  # FREEZE, stamp set, binding MDE, go row (O41 Q11)
        if not a.allow_test:
            raise SystemExit("the real look needs --allow-test")
        LL.verify_data_pins(freeze)
        G1.verify_environment(freeze)
    status = freeze["_binding_status"]                          # R-18b analogue: complete, re-derived
    info = check_artifacts(freeze)
    prepared = None if (dry or a.rescore_from_saved) else TRL.prepare(freeze)
    if a.rescore_from_saved:                                  # nothing is predicted: no device
        device, device_rec = None, {"type": "none (rescore from the sealed predictions)"}
    else:
        device, device_rec = setup_device(a.gpu)                # review F-5: GPU, deterministic, recorded
    name = f"orbit_v3_test_l/{'dryrun_' + a.dry_run if dry else 'M2L_test'}"
    with TrainingRun(LL.WORKSTREAM, name, config={"look": LOOK, "dry_run": a.dry_run, "n_boot": a.n_boot,
                                                  "freeze_sha256": freeze["_sha256"], "assumed": assumed},
                     data=[f"orbit_{freeze['data_version']}"], plan_ref=PLAN_REF, iteration="round3",
                     artifacts_dir=str(LL.look_dir(LOOK, root))) as run:
        parity_rec = None
        if a.rescore_from_saved:
            LL.require_no_scores(freeze)
        else:
            from sentinel.models.orbit_v3 import atlas_data as AD

            dev, pix, v6, srf = load_dev()                       # development tables only (their own guards)
            LL.claim(freeze, root=root, register=not dry)        # ---- step 2
            signal.signal(signal.SIGTERM, _terminate)
            try:                                                 # ---- step 3
                if dry:
                    tab = AD.assemble(dev, pix, v6, srf)
                    rows = k2_rows(tab)
                    meta = v6["rows"].set_index(v6["rows"].matchup_id.astype(str)).loc[tab.df.key.iloc[rows]] \
                        .reset_index(drop=True)
                    drawn = {(t, int(m)) for t in CLL.FAMILY for m in tab.df.key.iloc[rows]}
                    touched, hanly_acq, rubin = o42_k2_flags(), v6["acq"], rubin_copy_reader()
                    record = {"dry_run": a.dry_run, "assumed": assumed, "n_rows": int(len(rows)),
                              "device": device_rec}
                else:
                    app, record = TRL.load(freeze, prepared)
                    record = {**record, "device": device_rec}
                    tab = AD.assemble(dev, pix, TRL.extend_v6(v6, app), srf)
                    n_app = len(app["rows"])
                    rows = np.arange(len(tab.df) - n_app, len(tab.df))
                    if not np.array_equal(tab.df.key.iloc[rows].astype(np.int64).to_numpy(),
                                          app["rows"].matchup_id.astype(np.int64).to_numpy()):
                        raise SystemExit("the appended Test-L rows are not the last rows of the Atlas table")
                    meta = app["rows"].reset_index(drop=True)
                    drawn = {(str(t), int(m)) for t, m in zip(prepared.drawn.target, prepared.drawn.matchup_id)}
                    touched = {(str(t), int(m)) for t, m in zip(app["touched"].target, app["touched"].matchup_id)}
                    locked = meta.matchup_id.astype(np.int64).to_numpy()
                    hanly_acq = app["acq"]
                    rubin = lambda ids: TRL.read_rubin_means_l(freeze, ids, locked)  # noqa: E731
                p = predict_rows(freeze, info, tab, rows, hanly_acq=hanly_acq, rubin_reader=rubin, device=device)
                check_determinism(p, dry=dry)                    # re-check R-1: the dry run refuses, the look records
                record = {**record, **{k: p.get(k) for k in ("warnings", "n_warnings", "n_determinism_warnings")}}
                sealed = seal(freeze, tab, rows, meta, p, drawn, touched, record, root=root, cell=cell,
                              register=not dry)
                run.note(f"predictions sealed: {sealed['n_files']} files, sha256sums {sealed['sha256sums'][:12]}")
                if dry:
                    parity_rec = parity(info, tab, rows, p)
            except BaseException as e:
                LL.mark_aborted(freeze, repr(e), root=root, register=not dry)
                raise
        pred_dir = LL.check_sealed(root)                          # ---- step 4: sealed files only
        res = score(pred_dir, freeze, status, cell, a.n_boot, dry=dry)
        if dry:
            res["summary"].update(dry_run=a.dry_run, assumed=assumed, parity=parity_rec)
        out_dir = LL.look_dir(LOOK, root) / "scores"
        reg = build_registration(res, freeze, out_dir)           # E1: every value validated before any write
        res["summary"]["n_skipped_cells"] = len(reg.skips)
        write_scores(res, out_dir)
        n_rows = 0
        if not dry:                                              # ---- step 5
            LL.require_no_scores(freeze)
            n_rows = reg.write(_log_result, model="orbit_v3_test_look_l", split=f"{LOOK} scoring")
        LL.mark_scored({**res["summary"], "n_registry_rows": n_rows, "scores": str(out_dir)}, root)
        run.metric("n_labels", res["summary"]["n_labels"])
        run.note(res["summary"]["counts_sentence"] + f"; scores in {out_dir}"
                 + ("; DRY RUN on validation rows: not a test result, nothing registered" if dry else ""))
    print(f"{'DRY RUN ' if dry else ''}{LOOK}: scored; {res['summary']['counts_sentence']}; tables in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
