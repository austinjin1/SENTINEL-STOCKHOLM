# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The materialised Landsat claim comparators of M2L/test (lead ruling O41 Q2,
``docs/preregistration/orbit_round3_lead_ruling_o41_m2l_design_20261214.md``).

``scripts/adhoc/orbit/orbit_r3_m2l_comparators.py`` refits the 12 objects K2 selected and writes them here. This
module loads a bundle and predicts any rows of an Atlas table (``atlas_data.AtlasTable``) with them. It never fits,
and it reads no label.

**Bundle layout** (every file is listed in ``SHA256SUMS``, which :func:`load` verifies before it reads anything else):
- ``manifest.json``: the objects, the comparator map, the view-S column names and the provenance.
- ``gbm/<target>__<family>/seed<s>.txt``: the LightGBM model string of each of the 9 seeds (R-14), cut at the seed's
  early-stopping iteration. ``gbm/<target>__<family>/columns.json`` holds the feature columns in fit order.
- ``mdn/<fit>/state_dict.pt``: the ``JointMDN`` network (``hidden`` and ``out``), as CPU tensors.
- ``mdn/<fit>/arrays.npz``: the RobustScaler centre and scale, the target range (ylo, yhi), the fill medians (equal
  to the member.json of the original member) and the column mask (``comparators.mdn_matrix``).
- ``val_preds.npz`` / ``parity.json``: the refit's predictions on the K2 cell and the dry-run parity record.

**Prediction.**
- *GBM*: the mean over the 9 seeds, in log10, as ``orbit_v2.comparators.fit_gbm_bag``'s ``predict``. The features
  are ``orbit_v3.comparators.gbm_frame`` of the table.
- *MDN_B*: the stamped ``JointMDN.predict`` on the CPU, from the saved weights, on fixed-shape chunks of
  :data:`MDN_CHUNK` rows (:func:`mdn_point`), so that a row's value does not depend on the table. For a per-sensor
  input, the inputs are the group's own bands under the SAVED column mask (``mdn_matrix`` derives the mask from the
  table it is given, so a new table could drop a different column). Missing inputs take the saved fill medians.
- *mdn_b_acolite*: the per-sensor composite of K2 (the L8 / 9 fit on L8 / 9 rows, the L5 / 7 fit on L5 / 7 rows).
- *R-10*: ``orbit_v2.comparators.average_log10`` of ``mdn_b_hist`` and ``gbm_hist``. It is computed, not fitted.

Each prediction depends only on its own row, so the bundle gives the same value for a row whatever other rows the
table holds. A caller may pass ``refuse_ids`` (matchup ids, such as the Test-L lock) to refuse a table holding any
of them. The M2L look runs this module under its own gates.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

FORMAT = "orbit_v3_cmp_bundle_l/1"
TARGETS = ("chla", "secchi")
GBM_FAMILIES = {"gbm_pooled": "pooled", "gbm_viewA": "v1+viewA", "gbm_hist": "pooled+hist"}
MDN_FAMILIES = ("mdn_b_acolite", "mdn_b_hist")
COMPARATORS = tuple(GBM_FAMILIES) + MDN_FAMILIES + ("r10",)
L89, L57 = ("L8", "L9"), ("L5", "L7")
SUMS = "SHA256SUMS"
MANIFEST = "manifest.json"
MDN_CHUNK = 2048              # rows per MDN forward pass (mdn_point)


class BundleError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ hashing
def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_preds(p) -> str:
    """K2's ``bag_sha256`` (orbit_r3_atlas_selection.k2_stage): sha256 of the float64 C-contiguous bytes."""
    return hashlib.sha256(np.ascontiguousarray(p, np.float64).tobytes()).hexdigest()


def bundle_files(d) -> list[str]:
    d = Path(d)
    return sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file() and p.name != SUMS)


def write_sha256sums(d) -> str:
    """Write ``SHA256SUMS`` over every other file of the bundle; return its own sha256."""
    d = Path(d)
    lines = [f"{sha256_file(d / rel)}  {rel}\n" for rel in bundle_files(d)]
    (d / SUMS).write_text("".join(lines))
    return sha256_file(d / SUMS)


def verify_sha256sums(d) -> dict:
    """Every file of the bundle is listed, and every listed file is present at its recorded sha256."""
    d = Path(d)
    if not (d / SUMS).is_file():
        raise BundleError(f"{d}: no {SUMS}")
    want = {}
    for ln in (d / SUMS).read_text().splitlines():
        if not ln.strip():
            continue
        sha, rel = ln.split("  ", 1)
        if rel in want:
            raise BundleError(f"{SUMS} lists {rel} twice")
        want[rel] = sha
    have = set(bundle_files(d))
    if have != set(want):
        raise BundleError(f"{d}: files differ from {SUMS}: unlisted {sorted(have - set(want))[:5]}, "
                          f"missing {sorted(set(want) - have)[:5]}")
    bad = [rel for rel, sha in want.items() if sha256_file(d / rel) != sha]
    if bad:
        raise BundleError(f"{d}: sha256 differs from {SUMS} for {bad[:5]}")
    return want


# ------------------------------------------------------------------------------------------------ GBM
def save_gbm(d, key: str, boosters, seeds, columns) -> dict:
    """Each booster cut at its early-stopping iteration (the iterations the bag predicts with)."""
    sub = Path(d) / "gbm" / key
    sub.mkdir(parents=True, exist_ok=True)
    files, iters = [], []
    for s, b in zip(seeds, boosters):
        it = int(b.best_iteration)
        if it <= 0:
            raise BundleError(f"{key} seed {s}: no early-stopping iteration")
        (sub / f"seed{int(s)}.txt").write_text(b.model_to_string(num_iteration=it))
        files.append(f"gbm/{key}/seed{int(s)}.txt")
        iters.append(it)
    (sub / "columns.json").write_text(json.dumps(list(map(str, columns))))
    return {"files": files, "best_iteration": iters, "seeds": [int(s) for s in seeds],
            "columns_file": f"gbm/{key}/columns.json"}


def load_gbm(d, rec: dict) -> tuple[list, list, list[str]]:
    import lightgbm as lgb

    bs = [lgb.Booster(model_str=(Path(d) / f).read_text()) for f in rec["files"]]
    cols = json.loads((Path(d) / rec["columns_file"]).read_text())
    for b, it in zip(bs, rec["best_iteration"]):
        if b.num_trees() != it:
            raise BundleError(f"{rec['files']}: {b.num_trees()} trees, the record says {it}")
    return bs, list(rec["best_iteration"]), cols


def gbm_bag_predict(boosters, iters, X) -> np.ndarray:
    """As ``orbit_v2.comparators.fit_gbm_bag``'s ``predict``: the mean over the bag in log10."""
    X = np.asarray(X, float)
    return np.mean([b.predict(X, num_iteration=it) for b, it in zip(boosters, iters)], 0)


# ------------------------------------------------------------------------------------------------ MDN_B
def save_mdn(d, key: str, model, *, fill_median, col_mask) -> dict:
    import torch

    sub = Path(d) / "mdn" / key
    sub.mkdir(parents=True, exist_ok=True)
    sd = {"hidden": {k: v.detach().cpu().clone() for k, v in model.hidden.state_dict().items()},
          "out": {k: v.detach().cpu().clone() for k, v in model.out.state_dict().items()}}
    torch.save(sd, sub / "state_dict.pt")
    np.savez(sub / "arrays.npz", center=np.asarray(model.xs.center_, float), scale=np.asarray(model.xs.scale_, float),
             ylo=np.asarray(model.ylo, float), yhi=np.asarray(model.yhi, float),
             fill_median=np.asarray(fill_median, float), col_mask=np.asarray(col_mask, bool))
    return {"state_file": f"mdn/{key}/state_dict.pt", "arrays_file": f"mdn/{key}/arrays.npz",
            "n_in": int(len(model.xs.center_)), "n_targets": int(model.t), "n_ens": int(model.n_ens), "k": int(model.k)}


def load_mdn(d, rec: dict):
    """The saved ``JointMDN`` on the CPU, ready for ``predict``; and its arrays."""
    import torch
    from sklearn.preprocessing import RobustScaler

    from ..orbit_v2 import comparators as CMP

    with np.load(Path(d) / rec["arrays_file"], allow_pickle=False) as z:
        arr = {k: z[k] for k in z.files}
    m = CMP.JointMDN(int(rec["n_targets"]), n_ens=int(rec["n_ens"]), n_iter=int(rec["n_iter"]),
                     x_log=bool(rec["x_log"]), device="cpu", k=int(rec["k"]))
    with torch.random.fork_rng(devices=[]):             # _net's initialisation must not move the caller's RNG
        m.hidden, m.out = m._net(int(rec["n_in"]))
    sd = torch.load(Path(d) / rec["state_file"], map_location="cpu", weights_only=True)
    m.hidden.load_state_dict(sd["hidden"])
    m.out.load_state_dict(sd["out"])
    m.hidden.eval(), m.out.eval()
    xs = RobustScaler()
    xs.center_, xs.scale_ = arr["center"], arr["scale"]
    xs.n_features_in_ = int(rec["n_in"])
    m.xs, m.ylo, m.yhi = xs, arr["ylo"], arr["yhi"]
    return m, arr


def mdn_raw_inputs(rec: dict, tab, hist: pd.DataFrame | None, col_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(raw Rrs inputs [N, F], rows the fit predicts). Per-sensor inputs use the SAVED column mask."""
    from . import atlas_data as AD
    from . import comparators as PC

    name = rec["set"]
    if name.startswith("acolite_") and name[8:] in PC.SENSOR_GROUPS:
        st, k = tab.store, tab.a_idx
        rows = (k >= 0) & np.isin(tab.df.sensor.astype(str).to_numpy(), list(PC.SENSOR_GROUPS[name[8:]]))
        X = np.full((len(k), AD.N_SLOTS), np.nan)
        X[rows] = st.refl[k[rows]] / np.pi
        if len(col_mask) != X.shape[1]:
            raise BundleError(f"{name}: column mask of {len(col_mask)} slots, table has {X.shape[1]}")
        return X[:, np.asarray(col_mask, bool)], rows
    X, rows = PC.mdn_matrix(name, tab, hist)
    if not np.asarray(col_mask, bool).all() or len(col_mask) != X.shape[1]:
        raise BundleError(f"{name}: a pooled input keeps every column ({X.shape[1]}); the mask says otherwise")
    return X, rows


def mdn_point(model, X, readout: str) -> np.ndarray:
    """``model.predict`` on fixed-shape chunks: every row goes through a forward pass of exactly :data:`MDN_CHUNK`
    rows (the last chunk padded by repeating its last row). A one-row CPU pass takes another matmul path and differs
    in the last bits, so without this a row's value would depend on how many rows the table holds."""
    X = np.asarray(X, float)
    out = np.empty((len(X), int(model.t)))
    for s in range(0, len(X), MDN_CHUNK):
        xb = X[s:s + MDN_CHUNK]
        k = len(xb)
        if k < MDN_CHUNK:
            xb = np.concatenate([xb, np.repeat(xb[-1:], MDN_CHUNK - k, 0)])
        out[s:s + k] = model.predict(xb, readout=readout)[:k]
    return out


def mdn_predict(model, rec: dict, arr: dict, tab, hist) -> np.ndarray:
    """[N, T] log10 of one fit with its read-out, NaN outside the rows it predicts (as orbitv3_comparators.py), on
    fixed-shape chunks (:func:`mdn_point`)."""
    from . import comparators as PC

    Xraw, rows = mdn_raw_inputs(rec, tab, hist, arr["col_mask"])
    X, _ = PC.fill_inputs(Xraw, None, fill={"median": arr["fill_median"].tolist()})
    p = np.full((len(X), int(rec["n_targets"])), np.nan)
    if rows.any():
        p[rows] = mdn_point(model, X[rows], rec["readout"])
    return p


def per_sensor_composite(p89: np.ndarray, p57: np.ndarray, sensor) -> np.ndarray:
    """As K2's ``per_sensor_composite``, for one target."""
    s = np.asarray(sensor, str)
    return np.where(np.isin(s, L89), p89, np.where(np.isin(s, L57), p57, np.nan))


# ------------------------------------------------------------------------------------------------ frames
def gbm_frames(tab, dev, pix, manifest: dict) -> dict:
    """View A, view S (full and rw3) and the history summaries. Without dev rows (``n_dev`` = 0) the view-S columns are
    NaN under their saved names; with dev rows, ``dev`` and ``pix`` are required."""
    from . import comparators as PC

    nd = int(tab.meta["n_dev"])
    cs, cs3 = manifest["view_s_columns"], manifest["view_s_rw3_columns"]
    if nd == 0:
        vs = pd.DataFrame(np.nan, index=np.arange(len(tab.df)), columns=cs)
        vs3 = pd.DataFrame(np.nan, index=np.arange(len(tab.df)), columns=cs3)
    else:
        if dev is None or pix is None:
            raise BundleError("the table holds dev rows: their view-S features need dev and pix")
        vs, vs3 = PC.view_s_frame(tab, dev, pix), PC.view_s_frame(tab, dev, pix, rw3_only=True)
        if list(vs.columns) != cs or list(vs3.columns) != cs3:
            raise BundleError("view-S columns differ from the bundle's")
    return {"va": PC.view_a_frame(tab), "vs": vs, "vs3": vs3, "hist": PC.history_frame(tab)}


def gbm_matrix(rec: dict, frames: dict, columns: list[str]) -> np.ndarray:
    from . import comparators as PC

    f = PC.gbm_frame(rec["set"], frames["va"], frames["vs"], frames["vs3"], frames["hist"])
    if list(map(str, f.columns)) != list(columns):
        raise BundleError(f"{rec['set']}: feature columns differ from the bundle's")
    return f.to_numpy(float)


# ------------------------------------------------------------------------------------------------ predict
def load(bundle_dir) -> dict:
    """The manifest, after ``SHA256SUMS`` is verified."""
    d = Path(bundle_dir)
    sums = verify_sha256sums(d)
    man = json.loads((d / MANIFEST).read_text())
    if man.get("format") != FORMAT:
        raise BundleError(f"{d}: format {man.get('format')!r}, expected {FORMAT!r}")
    return {"dir": d, "manifest": man, "sha256sums": sums, "sha256sums_sha256": sha256_file(d / SUMS)}


def predict(bundle_dir, tab, *, dev=None, pix=None, refuse_ids=None, targets=TARGETS) -> dict:
    """{target: {comparator: [N] log10}} for every row of ``tab``, comparators :data:`COMPARATORS`; and the fits.

    ``SHA256SUMS`` is verified first. ``refuse_ids``: matchup ids the table must not hold (its AquaCorr rows' keys
    and every store acquisition); the table is refused before any prediction."""
    from ..orbit_v2 import comparators as CMP
    from . import comparators as PC

    b = load(bundle_dir)
    d, man = b["dir"], b["manifest"]
    if refuse_ids is not None:
        refuse_table_ids(tab, refuse_ids)
    hist = PC.history_frame(tab)
    frames = None
    fits = {}
    for key, rec in man["mdn"].items():
        m, arr = load_mdn(d, rec)
        fits[key] = mdn_predict(m, rec, arr, tab, hist)
    gbm = {}
    for key, rec in man["gbm"].items():
        if rec["target"] not in targets:
            continue
        if frames is None:
            frames = gbm_frames(tab, dev, pix, man)
        bs, its, cols = load_gbm(d, rec)
        gbm[key] = gbm_bag_predict(bs, its, gbm_matrix(rec, frames, cols))
    sensor = tab.df.sensor.astype(str).to_numpy()
    out = {}
    for t in targets:
        cm = man["comparators"][t]
        out[t] = {}
        for fam in GBM_FAMILIES:
            out[t][fam] = gbm[cm[fam]["gbm"]]
        a = cm["mdn_b_acolite"]["composite"]
        out[t]["mdn_b_acolite"] = per_sensor_composite(fit_column(man, fits, a["L89"], t),
                                                       fit_column(man, fits, a["L57"], t), sensor)
        out[t]["mdn_b_hist"] = fit_column(man, fits, cm["mdn_b_hist"]["mdn"], t)
        r = cm["r10"]["average_log10"]
        out[t]["r10"] = CMP.average_log10(out[t][r[0]], out[t][r[1]])
    return {"comparators": out, "mdn_fits": fits, "gbm_bags": gbm, "sha256sums_sha256": b["sha256sums_sha256"]}


def fit_column(man: dict, fits: dict, key: str, target: str) -> np.ndarray:
    rec = man["mdn"][key]
    if target not in rec["targets"]:
        raise BundleError(f"{key} does not predict {target}")
    return fits[key][:, rec["targets"].index(target)]


def refuse_table_ids(tab, ids) -> None:
    """Refuse a table whose AquaCorr row keys or store acquisitions include any of ``ids``."""
    ids = np.unique(np.asarray(ids, np.int64))
    df = tab.df
    aq = df.key[(df.kind == "aq").to_numpy()].astype(np.int64).to_numpy()
    n_rows = int(np.isin(aq, ids).sum())
    n_store = int(np.isin(np.asarray(tab.store.matchup_id, np.int64), ids).sum())
    if n_rows or n_store:
        raise BundleError(f"refused: the table holds {n_rows} row(s) and {n_store} store acquisition(s) among the "
                          f"{len(ids)} refused matchup ids")
