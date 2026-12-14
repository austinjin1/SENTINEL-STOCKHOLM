#!/usr/bin/env python
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Split-conformal interval offsets for the M2S look (orbit_protocol.md §5b; secondary, descriptive).

The look's ``interval_tables`` (``scripts/eval/orbitv2_test_s.py``) reads the JSON named by the freeze's
``artifacts.conformal`` as ``{model: {target: {level: offset}}}``. This script fits those offsets:

* ``v1``: the frozen v1 seed ensemble (``FREEZE_orbit.json`` ``satwq_checkpoints``, each at its frozen sha256);
* ``v2``: arm A0, the pooled mixture of its 3 seed units / 9 networks (``sentinel_runs/orbit/v2/a0``).

The MDN_B interval comparison is dropped (lead, 2026-12-14): no ``cmp:mdn_b`` offset is fitted.

Method: v1's, by import (``sentinel/models/orbit/conformal.py``: water-body-weighted CQR, ``fit``,
``crossfit_intervals``); v1's calibration cells (``scripts/eval/orbit_conformal.py`` ``CAL_CELL``: chl-a and
Secchi ``valxval_lake``, TSS and turbidity ``valxany_lake``). Rows are the dev_v5m VALIDATION rows only.

Quantiles are made by the look's own code, imported from the look script: ``predict_v1`` (v1's ensemble routine
``sentinel.events.orbit``), ``arm_networks`` + ``arm_columns`` (the 9 A0 networks run again, pooled with
``units.arm_mixture``; never the stored float32 ``preds.npz``), and the look's ``long_tables`` and
``claims.endpoint_rows``, so the calibration rows of a target are the rows the look would score for it (quantified
``y``; no added row under a base target; turbidity: NTU class = NTU + AquaCorr-unspecified, lead ruling O33).

    python -B scripts/eval/orbitv2_conformal.py --gpu                  # dry run: prints, writes to --scratch only
    python -B scripts/eval/orbitv2_conformal.py --gpu --write          # writes the artefact + sidecar, prints sha256

With ``--write`` the artefact is ``sentinel_runs/orbit/v2/conformal/conformal_orbitv2_dev_v5m.json`` (model keys
only) and its metadata (rows, water bodies, coverage, input hashes) is the sidecar ``...dev_v5m.meta.json``. An
existing artefact is never overwritten. Nothing is registered.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.models.orbit import conformal as CF  # noqa: E402
from sentinel.models.orbit import data as D  # noqa: E402
from sentinel.models.orbit import guard as G1  # noqa: E402
from sentinel.models.orbit import pipeline as PL  # noqa: E402
from sentinel.models.orbit_v2 import claims as CL  # noqa: E402
from sentinel.models.orbit_v2 import devm as DM  # noqa: E402
from sentinel.models.orbit_v2 import looks as LK  # noqa: E402
from sentinel.models.orbit_v2 import train as TR  # noqa: E402
from sentinel.models.orbit_v2 import units as U  # noqa: E402


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


LOOK_FILE = "scripts/eval/orbitv2_test_s.py"
V1_DRIVER_FILE = "scripts/eval/orbit_conformal.py"
LOOK = _load("orbitv2_test_s", LOOK_FILE)                 # the look: quantiles, long tables, NTU class
V1C = _load("orbit_conformal_v1", V1_DRIVER_FILE)         # v1's driver (frozen): calibration cells

CAL_CELL = dict(V1C.CAL_CELL)
CAL_CELLS = tuple(sorted(set(CAL_CELL.values())))         # ("valxany_lake", "valxval_lake")
MODELS = (LK.V1_MODEL, LK.V2_MODEL)                       # "v1", "v2"
TARGETS = tuple(D.TARGETS)
V2_ARM = "a0"
V2_ROOT = paths.RUNS_ROOT / "orbit" / "v2"
MIN_ROWS = 10                                             # as v1's driver: fewer calibration rows -> no offset
VAL_TBLOCKS = ("train", "val")                            # time blocks of the two calibration cells
OUT_DIR = paths.RUNS_ROOT / "orbit" / "v2" / "conformal"
OUT_NAME = f"conformal_orbitv2_{DM.VERSION}.json"
META_NAME = f"conformal_orbitv2_{DM.VERSION}.meta.json"
DEFAULT_SCRATCH = Path("/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/"
                       "m2s_conformal")
NO_GPU = (2,)                                             # another user's card: never


class ConformalError(RuntimeError):
    pass


def sha256(f) -> str:
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ rows

def require_validation(df: pd.DataFrame, what: str = "rows") -> None:
    """Every row is a development VALIDATION row of a calibration cell: role 'val', time block 'train' or 'val',
    not protected, not buffer-excluded. Anything else is refused (no test role, no protected year)."""
    if not len(df):
        raise ConformalError(f"{what}: no rows")
    for c in ("role", "tblock", "protected", "buffer_excluded"):
        if c not in df.columns:
            raise ConformalError(f"{what}: no {c!r} column; the rows cannot be shown to be validation rows")
    bad = {"role != val": int((df["role"].astype(str) != "val").sum()),
           "time block outside train/val": int((~df["tblock"].astype(str).isin(VAL_TBLOCKS)).sum()),
           "protected": int(df["protected"].to_numpy(bool).sum()),
           "buffer-excluded": int(df["buffer_excluded"].to_numpy(bool).sum())}
    bad = {k: v for k, v in bad.items() if v}
    if bad:
        raise ConformalError(f"{what}: non-validation rows refused {bad}")


def cell_masks(df: pd.DataFrame) -> dict:
    """The two calibration cells on the rows of ``df``, by v1's definitions (``pipeline.load_dev``)."""
    ok = ~df["buffer_excluded"].to_numpy(bool)
    lake = df["in_lake"].to_numpy(bool)
    role, tb = df["role"].astype(str).to_numpy(), df["tblock"].astype(str).to_numpy()
    return {"valxval_lake": (role == "val") & (tb == "val") & lake & ok,
            "valxany_lake": (role == "val") & np.isin(tb, VAL_TBLOCKS) & lake & ok}


def check_masks_against_base(df: pd.DataFrame, cells: dict, base: pd.DataFrame, base_masks: dict) -> dict:
    """On the dev_v5 rows kept in dev_v5m, the cells equal v1's ``pipeline.load_dev`` masks of dev_v5."""
    rid = df["row_id"].astype(str).to_numpy()
    pos = pd.Series(np.arange(len(base)), index=base["row_id"].astype(str).to_numpy())
    kept = ~df["added"].to_numpy(bool)
    out = {}
    for c, m in cells.items():
        bm = np.zeros(len(df), bool)
        bm[kept] = np.asarray(base_masks[c], bool)[pos.loc[rid[kept]].to_numpy()]
        if not np.array_equal(m & kept, bm):
            raise ConformalError(f"{c}: dev_v5m cell differs from v1's dev_v5 cell on the kept rows")
        out[c] = {"n_rows": int(m.sum()), "n_added_rows": int((m & ~kept).sum())}
    return out


# ------------------------------------------------------------------------------------------------ inputs

def v1_spec(freeze_file: Path | None = None) -> tuple[dict, dict]:
    """(artifact spec for the look's ``predict_v1``, record). Every checkpoint at its frozen sha256."""
    ff = Path(freeze_file or G1.FREEZE_FILE)
    fz = json.loads(ff.read_text())
    ws = fz["weights_sha256"]
    rec = {"freeze_file": str(ff), "freeze_sha256": sha256(ff), "checkpoints": {}}
    for c in fz["satwq_checkpoints"]:
        key = Path(c).parent.name
        got = sha256(c)
        if ws.get(key) != got:
            raise ConformalError(f"{c}: sha256 {got} is not the frozen {ws.get(key)}")
        rec["checkpoints"][key] = got
    spec = {"satwq_checkpoints": list(fz["satwq_checkpoints"]), "blend_with": fz.get("blend_with")}
    if spec["blend_with"]:
        spec["fitted_baselines"] = fz["fitted_baselines"]
    rec["blend_with"] = spec["blend_with"]
    return spec, rec


def v2_spec(root: Path = V2_ROOT, arm: str = V2_ARM) -> tuple[dict, dict]:
    """(artifact spec for the look's ``arm_networks``, record with the sha256 of the 9 networks)."""
    import torch

    rec, schemes = {"arm": arm, "root": str(root), "networks": {}}, set()
    for u in TR.UNITS:
        for i in TR.INITS:
            d = U.network_dir(root, arm, u, i)
            if not (d / "DONE").is_file():
                raise ConformalError(f"{d}: the network is not complete")
            rec["networks"][f"u{u}i{i}"] = sha256(d / "model.pt")
            ck = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
            schemes.add(ck["config"]["fit_scheme"])
            nj = json.loads((d / "network.json").read_text())
            if (nj.get("data") or {}).get("version") != DM.VERSION or nj.get("smoke"):
                raise ConformalError(f"{d}: not a {DM.VERSION} network of the arm (network.json)")
    if len(schemes) != 1:
        raise ConformalError(f"{arm}: the networks name different fit schemes {sorted(schemes)}")
    rec["fit_scheme"] = schemes.pop()
    return {"arm": arm, "root": str(root)}, rec


# ------------------------------------------------------------------------------------------------ quantiles

def v1_columns(spec: dict, df: pd.DataFrame, pix: dict, device) -> dict:
    """v1 as the look computes it (``predict_v1``): {"v1": medians, "v1@s<i>", "q": {level: [N, 4]}}."""
    return LOOK.predict_v1(spec, df, pix, device)


def v2_columns(nets: dict) -> dict:
    """v2 as the look computes it (``arm_columns`` of the 9 networks)."""
    return LOOK.arm_columns(LK.V2_MODEL, nets)


def long_tables(df: pd.DataFrame, feats: dict, cells: dict, preds: dict, base: pd.DataFrame | None) -> dict:
    """The look's long tables of the calibration cells (no comparator column; strata not used here are
    placeholders). ``ntu_class`` is the look's (O33: NTU + unspecified)."""
    n = len(df)
    meta = {"scene_disjoint": np.zeros(n, bool), "scene_disjoint_r9c": np.zeros(n, bool), "small_lake": np.zeros(n, bool),
            "ntu_class": LOOK.ntu_class(df, base), "dist_train_km": np.full(n, np.nan)}
    return LOOK.long_tables(df, feats, cells, {**preds, "cmp": {}}, meta)


def calibration_rows(tabs: dict, model: str, target: str) -> pd.DataFrame | None:
    """The look's endpoint rows of ``target`` on its calibration cell with every interval quantile of ``model``
    finite. None if the model has no quantile column."""
    g = CL.endpoint_rows(tabs[CAL_CELL[target]], target)
    cols = [LOOK.qcol(model, q) for lo_hi in CF.LEVELS.values() for q in lo_hi]
    if any(c not in g.columns for c in cols):
        return None
    ok = np.all([np.isfinite(g[c].to_numpy(float)) for c in cols], 0) & np.isfinite(g["y"].to_numpy(float))
    return g[ok].reset_index(drop=True)


PRED_NAME = f"val_preds_orbitv2_{DM.VERSION}.parquet"


def prediction_table(tabs: dict) -> pd.DataFrame:
    """One row per (row_id, target) of the two calibration cells' long tables (``valxval_lake`` lies inside
    ``valxany_lake``): every dev_v5m validation lake row with a quantified base-target label, as the look tabulates
    it. Columns: row_id, target, the look's ``v1`` and ``v2`` and their ``q|<model>|<level>`` quantiles."""
    cols = ["row_id", "target", LK.V1_MODEL, LK.V2_MODEL,
            *[LOOK.qcol(m, q) for m in MODELS for q in LOOK.INTERVAL_QS]]
    big = tabs["valxany_lake"]
    big = big[big["target"].isin(TARGETS)]
    inner = tabs["valxval_lake"]
    inner = inner[inner["target"].isin(TARGETS)]
    k_big = set(zip(big["row_id"], big["target"]))
    if not set(zip(inner["row_id"], inner["target"])) <= k_big:
        raise ConformalError("a valxval_lake row is not in valxany_lake")
    out = big[cols].reset_index(drop=True)
    if out.duplicated(["row_id", "target"]).any():
        raise ConformalError("duplicate (row_id, target) in the prediction table")
    return out


# ------------------------------------------------------------------------------------------------ fitting

def fit_offsets(tabs: dict, models=MODELS, targets=TARGETS, *, min_rows: int = MIN_ROWS) -> tuple[dict, dict, list]:
    """(artefact {model: {target: {level: offset}}}, per-(model, target) metadata, coverage rows)."""
    art, meta, rows = {}, {}, []
    for model in models:
        for t in targets:
            g = calibration_rows(tabs, model, t)
            key = f"{model}/{t}"
            if g is None:
                meta[key] = {"status": "no quantile column", "n": 0}
                continue
            if len(g) < min_rows:
                meta[key] = {"status": f"{len(g)} calibration rows < {min_rows}: no offset", "n": int(len(g))}
                continue
            y, wb = g["y"].to_numpy(float), g["waterbody"].astype(str).to_numpy()
            Q = {q: g[LOOK.qcol(model, q)].to_numpy(float) for lo_hi in CF.LEVELS.values() for q in lo_hi}
            f = CF.fit(y, Q, wb)
            off = {lvl: float(f[lvl]) for lvl in CF.LEVELS}
            if not all(np.isfinite(v) for v in off.values()):
                raise ConformalError(f"{key}: offset not finite {off}")
            art.setdefault(model, {})[t] = off
            cf = CF.crossfit_intervals(y, Q, wb)
            meta[key] = {"status": "fitted", "cell": CAL_CELL[t], "n": int(f["n"]),
                         "n_waterbodies": int(f["n_waterbodies"]), "n_blocks": int(g["block"].nunique()),
                         "offsets": off}
            for lvl, (lo, hi) in CF.LEVELS.items():
                for kind, (a, b) in (("raw", (Q[lo], Q[hi])), ("crossfit", cf[lvl]),
                                     ("insample", (Q[lo] - off[lvl], Q[hi] + off[lvl]))):
                    rows.append({"model": model, "target": t, "cell": CAL_CELL[t], "level": lvl, "kind": kind,
                                 "n": int(f["n"]), "n_waterbodies": int(f["n_waterbodies"]),
                                 "offset": off[lvl], "coverage": CF.coverage(y, a, b),
                                 "mean_width": float(np.nanmean(b - a)), "median_width": float(np.nanmedian(b - a))})
    check_format(art)
    return art, meta, rows


def check_format(art: dict) -> None:
    """``{model: {target: {level: finite float}}}``, models of MODELS, targets of D.TARGETS, levels = LEVELS."""
    if not isinstance(art, dict) or not art:
        raise ConformalError("empty artefact")
    for m, per in art.items():
        if m not in MODELS:
            raise ConformalError(f"top-level key {m!r} is not a model of {MODELS}")
        if not isinstance(per, dict) or not per:
            raise ConformalError(f"{m}: no target")
        for t, lv in per.items():
            if t not in TARGETS:
                raise ConformalError(f"{m}: unknown target {t!r}")
            if not isinstance(lv, dict) or set(lv) != set(CF.LEVELS):
                raise ConformalError(f"{m}/{t}: levels must be exactly {sorted(CF.LEVELS)}")
            for k, v in lv.items():
                if not isinstance(v, float) or not np.isfinite(v):
                    raise ConformalError(f"{m}/{t}/{k}: offset {v!r} is not a finite float")


def v2_parity(nets: dict, rid: np.ndarray) -> dict:
    """Max |median - stored median| of the 9 networks against the stored validation ``preds.npz`` (as the look's
    dry-run parity; the stored files are float32 and are not used for any offset)."""
    asm = U.assemble(V2_ROOT, V2_ARM)
    pos = pd.Series(np.arange(len(asm["row_id"])), index=asm["row_id"])
    both = np.isin(rid, asm["row_id"])
    ix = pos.loc[rid[both]].to_numpy()
    worst = max(float(np.nanmax(np.abs(U.medians(tuple(a[ix] for a in asm["nets"][k]))
                                       - U.medians(tuple(a[both] for a in nets[k]))))) for k in nets)
    return {"n_rows": int(both.sum()), "n_rows_missing": int((~both).sum()), "max_abs_diff_log10": worst,
            "tolerance": LOOK.PARITY_TOL, "passed": bool(worst <= LOOK.PARITY_TOL)}


def v1_reference(art: dict, meta: dict) -> dict:
    """v1's own frozen offsets (``FREEZE_orbit.json`` ``conformal_artifact``, model SENTINEL) next to the refit:
    same networks, same dev_v5 rows, so they should agree."""
    fz = json.loads(Path(G1.FREEZE_FILE).read_text())
    f = Path(fz["conformal_artifact"])
    ref = json.loads(f.read_text())["offsets"]["SENTINEL"]
    out = {"file": str(f), "sha256": sha256(f), "targets": {}}
    for t, r in ref.items():
        if r is None or t not in art.get(LK.V1_MODEL, {}):
            continue
        m = meta[f"{LK.V1_MODEL}/{t}"]
        out["targets"][t] = {"n_frozen": r["n"], "n_refit": m["n"], "n_waterbodies_frozen": r["n_waterbodies"],
                             "n_waterbodies_refit": m["n_waterbodies"],
                             **{f"diff_{lvl}": float(art[LK.V1_MODEL][t][lvl] - r[lvl]) for lvl in CF.LEVELS}}
    return out


# ------------------------------------------------------------------------------------------------ main

def load_rows(fit_scheme: str):
    """dev_v5m through its loader (development rows only), subset to the look's dry-run validation rows
    (``dry_cells``); every kept row is then checked to be a validation row."""
    base, _, _, base_masks = PL.load_dev(DM.BASE_VERSION, fit_scheme)
    df, pix, feats, ctx, info = DM.load(base=base)
    dry = LOOK.dry_cells(df)
    use = np.zeros(len(df), bool)
    for m in dry.values():
        use |= m
    df, pix, feats = LOOK.subset(df, pix, feats, use)
    require_validation(df, f"{DM.VERSION} prediction rows")
    cells = cell_masks(df)
    if not np.array_equal(cells["valxany_lake"], LOOK.dry_cells(df)[LOOK.DRY_CELLS["lake"]]):
        raise ConformalError("valxany_lake differs from the look's dry-run lake cell")
    rec = check_masks_against_base(df, cells, base, base_masks)
    return (df, pix, feats, ctx), cells, base, {"cells": rec, "n_prediction_rows": int(len(df)),
                                                "cache_sha256": info.get("sha256")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", action="store_true", help="lock one GPU with the shared helper (otherwise CPU)")
    ap.add_argument("--write", action="store_true", help=f"write {OUT_DIR / OUT_NAME} and its sidecar")
    ap.add_argument("--scratch", default=str(DEFAULT_SCRATCH), help="dry run: output folder")
    a = ap.parse_args(argv)
    t0 = time.time()
    v1s, v1rec = v1_spec()
    v2s, v2rec = v2_spec()
    out_dir = OUT_DIR if a.write else Path(a.scratch)
    if a.write and ((OUT_DIR / OUT_NAME).exists() or (OUT_DIR / META_NAME).exists()):
        raise SystemExit(f"{OUT_DIR / OUT_NAME} exists: never overwritten")
    gpu = None
    if a.gpu:
        gpu = PL.setup_gpu("orbit_v2_conformal")
        if gpu in NO_GPU:
            raise SystemExit(f"GPU {gpu} is not allowed")
    import torch

    torch.set_num_threads(2 if a.gpu else 4)
    device = torch.device("cuda" if a.gpu and torch.cuda.is_available() else "cpu")
    rows, cells, base, rows_rec = load_rows(v2rec["fit_scheme"])
    df, pix, feats, ctx = rows
    t1 = time.time()
    preds = {LK.V1_MODEL: v1_columns(v1s, df, pix, device)}
    t2_, nets = LOOK.arm_networks(v2s, df, pix, feats, ctx, device)
    preds[LK.V2_MODEL] = (t2_, v2_columns(nets))
    t_inf = time.time() - t1
    tabs = long_tables(df, feats, cells, preds, base)
    art, meta, cov = fit_offsets(tabs)
    rid = df["row_id"].astype(str).to_numpy()
    parity = v2_parity(nets, rid)
    v1ref = v1_reference(art, meta)
    covdf = pd.DataFrame(cov)
    sidecar = {
        "artefact": OUT_NAME, "format": "{model: {target: {level: offset_log10}}}; interval = [q_lo - Q, q_hi + Q]",
        "method": CF.__doc__.strip().splitlines()[0] + " Water-body-weighted CQR (conformal.fit), v1's code by import.",
        "levels": {k: list(v) for k, v in CF.LEVELS.items()}, "cal_cells": CAL_CELL, "n_folds_crossfit": CF.N_FOLDS,
        "min_rows": MIN_ROWS, "rows": "dev_v5m validation rows only (role val, time block train/val, not protected, "
        "not buffer-excluded); the look's endpoint rows (quantified y; turbidity NTU class = NTU + unspecified, O33)",
        "data_version": DM.VERSION, "rows_record": rows_rec, "models": {"v1": v1rec, "v2": v2rec},
        "mdn_b": "dropped (lead, 2026-12-14): no cmp:mdn_b offset", "per_model_target": meta,
        "coverage_validation": cov, "v2_parity_vs_stored_preds": parity, "v1_vs_frozen_v1_offsets": v1ref,
        "device": str(device), "gpu": gpu, "inference_seconds": round(t_inf, 1),
        "code_sha256": {f: sha256(REPO / f) for f in (Path(__file__).resolve().relative_to(REPO).as_posix(),
                                                      LOOK_FILE, V1_DRIVER_FILE, "sentinel/models/orbit/conformal.py",
                                                      "sentinel/models/orbit_v2/claims.py",
                                                      "sentinel/models/orbit_v2/units.py",
                                                      "sentinel/models/orbit_v2/train.py")},
        "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "dry_run": not a.write}
    pd.set_option("display.width", 220)
    print(f"\n=== conformal offsets (log10), {DM.VERSION} validation; {'WRITE' if a.write else 'DRY RUN'} ===")
    for k, m in meta.items():
        print(f"{k:16s} {m['status']:8s} n={m['n']:5d} wb={m.get('n_waterbodies', 0):4d} "
              f"blocks={m.get('n_blocks', 0):4d} offsets={m.get('offsets')}")
    print("\n" + covdf.round(4).to_string(index=False))
    print(f"\nv2 parity vs stored preds.npz: {parity}")
    print(f"v1 refit vs frozen v1 offsets: {json.dumps(v1ref['targets'])}")
    print(f"device {device} gpu {gpu}; inference {t_inf:.0f} s; total {time.time() - t0:.0f} s")
    out_dir.mkdir(parents=True, exist_ok=True)
    fa, fm = out_dir / OUT_NAME, out_dir / META_NAME
    fa.write_text(json.dumps(art, indent=1))
    fm.write_text(json.dumps(sidecar, indent=1, default=float))
    if not a.write:
        covdf.to_csv(out_dir / "coverage_validation.csv", index=False)
        pt = prediction_table(tabs)
        fp = out_dir / PRED_NAME
        pt.to_parquet(fp, index=False)
        print(f"prediction table {fp}: {len(pt)} rows ({pt.groupby('target').size().to_dict()}), "
              f"{fp.stat().st_size / 1e6:.1f} MB, sha256 {sha256(fp)}")
    check_format(json.loads(fa.read_text()))
    print(f"{'artefact' if a.write else 'dry-run artefact (scratch)'} {fa} sha256 {sha256(fa)}")
    print(f"sidecar {fm} sha256 {sha256(fm)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
