#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""SatWQ-Atlas §2.3 selection on validation (lead ruling O23, rulings 05 row 16fcea711795; orbit_round3_amendment.md
§2.3 "Selection and kill"). Development only: it reads validation rows, never a test row. The independent reviewer
checks this file BEFORE it reads any validation number, and its sha256 is registered (``orbit_round3/
atlas_selection_pin``) before it runs: a real run refuses otherwise.

**Stage ``kill`` — the §2.3 / §3.7 / R-18a rule, with the stamped v2 functions unchanged** (``orbit_v2.units``):
- Atlas's reported model is the 3-unit ensemble: the equal-weight average of the 3 seed-unit mixtures (each the
  average of its 3 inits) of the 9 ``main`` networks, point prediction = the median of that mixture
  (``units.members`` / ``units.medians``).
- v1 is the reported v1 model: the predictions of ``compare_satwq_v5_noaug_ssl3/val_row_preds.parquet`` (column
  SENTINEL), the validation run behind row 903323f1393c, read exactly as ``scripts/train/orbitv2_units.py`` reads
  them. The v1 reference is ``FREEZE_orbit.json`` (R-18a), which must load (``guard.load_freeze``); its sha256 and the
  parquet's sha256 go into the record.
- Rows: ``valxval_lake`` of the base data version (``pipeline.load_dev``), on the rows where Atlas and v1 are both
  finite and the label exists (``units.score`` with ``other={'v1': ...}``).
- Atlas is carried into the §3.6 v2 selection only if v1 − Atlas ≥ 2.0 MdSA points on BOTH chl-a and Secchi
  (``units.kill_criterion``). The paired role-block CI (``units.paired``, B = 2,000) is reported beside it.
- Reported beside the rule (descriptive): each seed unit's MdSA on the same rows, and Atlas's chl-a MdSA on
  ``valxval_lake`` (its §3.6 selection score; the selection itself needs A0, which has no validation score yet).

**Stage ``k2`` — K2 of §6.6** (lead rulings 06, row e6d6953279ed: O24, O25, O26): "every seed unit beats every claim
comparator on the Landsat validation cell, on the endpoint's point estimate". It gates Test-L (``M2L/test``).
- **Cell (O24, §6.5):** AquaCorr rows of ``dev_v6a`` with role ``val``, sensor L5 / L7 / L8 / L9, dated ≤ 2023-12-31,
  in-lake and not buffer-excluded (the in-lake / buffer rules of every lake cell and of the Test-L lock, §6.1).
- **Comparators (O25):** the §3 item 2 Landsat members — five families — plus the R-10 average; the D3 RFs are not in K2.
  - MDN_B on ACOLITE Rrs: per sensor and pooled. A per-sensor member predicts only its sensor group's rows, so on the
    mixed Landsat cell each configuration enters as the per-sensor composite (the L8 / 9 member on L8 / 9 rows, the
    L5 / 7 member on L5 / 7 rows, same iterations, input scale, head and read-out), beside the pooled members.
  - MDN_B + history summaries (``acolite_pooled+hist``); GBM pooled; GBM + view A (``v1+viewA``); GBM + history
    summaries (``pooled+hist``).
  - **Selection (O24):** per target, on this cell, the stamped ``select_member`` over ``val_mdsa`` (a member must
    predict every labelled row of the cell). A selected GBM member is refitted as a 9-seed bag (R-14) on the Atlas fit
    rows, stopped early on the inner rows exactly as its family was, and that bag is the comparator.
  - **R-10:** the equal-weight log10 average of the val-selected MDN_B member (over both MDN_B families) and the
    val-selected GBM member (over the three GBM families, as its 9-seed bag).
- **Point estimate (O26):** the natural row-weighted MdSA on the cell's labelled rows where every unit and every
  comparator is finite, chl-a and Secchi. K2 passes only if each of the 3 seed units is lower than each comparator on
  both endpoints (``units.units_all_better``).

**Before any read** (review of 2026-12-08, R-2 and R-3), a real run: finds its pin row (this file's sha256); checks
that the pin's code map (the static import closure of this file, ``codepin.pin_map``, which names ``units.py``,
``train.py``, the comparator modules and the loaders) equals the files on disk; and writes one control row
``run_started`` under ``orbit_round3/atlas_selection``. Every real run then registers its results; there is no
unregistered run, and once a run exists the pin writer refuses a new pin.

Outputs (``sentinel_runs/orbit/v3/selection_<tag>/``): ``kill.json`` / ``kill_rows.parquet`` and ``k2.json`` /
``k2_selection.csv`` / ``k2_scores.csv``; registry rows under ``orbit_round3/atlas_selection``, every value
finite-validated before anything is printed.

    python -B scripts/adhoc/orbit/orbit_r3_atlas_selection.py --stage kill
    python -B scripts/adhoc/orbit/orbit_r3_atlas_selection.py --stage k2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "4"
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.models.orbit import evaluate as E  # noqa: E402
from sentinel.models.orbit_v2 import train as TR  # noqa: E402
from sentinel.models.orbit_v2 import units as U  # noqa: E402

PIN_EXPERIMENT = "orbit_round3/atlas_selection_pin"
EXPERIMENT = "orbit_round3/atlas_selection"
SCRIPT_REL = "scripts/adhoc/orbit/orbit_r3_atlas_selection.py"
V1_COMPARE = "compare_satwq_v5_noaug_ssl3"
V1_ROW = "903323f1393c"
# L-1: the v1 reference, checked rather than recorded — the networks of row 903323f1393c's argv, no blend, and the
# validation predictions file at the sha256 fixed when this script was written (2026-12-08)
V1_NETWORKS = tuple(f"satwq_v5_noaug_ssl3_s{s}" for s in range(5))
V1_PREDS_SHA256 = "3f39332e030bd4e967d5af668b19c6e5991cc73d75e64c4ac6be2ef5a169c137"
ARM = "atlas"
VARIANT = "main"
SAME = ("targets", "dev_v6a_build_row", "n_prediction_rows", "smoke")
NET_KEYS = ("unit", "init")      # network.json's config_hash covers them (orbitv3_atlas.py adds them before hashing)


class SelectionError(RuntimeError):
    pass


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------- Atlas networks
def assemble_atlas(root: Path, variant: str = VARIANT, kind: str = "dev") -> dict:
    """The 9 networks of ``variant`` in the layout of ``units.assemble`` (``nets[(unit, init)] = (w, mu, sg)``, log10
    mixtures), on the prediction rows of ``kind``, in one common row order.

    Refused: a missing or unfinished network; a network whose variant, unit, init or seed does not match its folder;
    a smoke or non-selectable network; networks that differ in targets, data build or prediction rows; and, for the
    configuration (lead note orbit_round3_lead_note_o23_repin_20261208.md, row 046b9ae75b13): (i) a network whose
    saved configuration (``model.pt``), with its own unit and init, does not reproduce its ``network.json``
    config_hash; (ii) networks whose configurations differ in any key other than unit and init."""
    import torch

    from sentinel.models.orbit_v2 import arm as V2ARM

    ref, rid, nets, ref_core = None, None, {}, None
    for u in TR.UNITS:
        for i in TR.INITS:
            d = Path(root) / variant / f"u{u}i{i}"
            if not (d / "DONE").is_file():
                raise SelectionError(f"{d}: the network is not complete (no DONE file)")
            meta = json.loads((d / "network.json").read_text())
            if (meta.get("variant"), meta.get("unit"), meta.get("init"), meta.get("seed")) != \
                    (variant, u, i, TR.network_seed(u, i)):
                raise SelectionError(f"{d}: network.json does not describe {variant} unit {u} init {i}")
            if meta.get("smoke") or not meta.get("selectable"):
                raise SelectionError(f"{d}: a smoke or non-selectable network cannot be the reported model")
            same = {k: meta.get(k) for k in SAME}
            cfg = dict(torch.load(d / "model.pt", map_location="cpu", weights_only=False)["config"])
            if V2ARM.config_hash({**cfg, "unit": u, "init": i}) != meta.get("config_hash"):   # (i)
                raise SelectionError(f"{d}: model.pt's configuration with unit {u}, init {i} does not reproduce "
                                     "network.json's config_hash")
            core = V2ARM.config_hash({k: v for k, v in cfg.items() if k not in NET_KEYS})
            if ref_core is None:
                ref_core = core
            elif core != ref_core:                                                            # (ii)
                raise SelectionError(f"{d}: configuration differs from the first network in a key other than "
                                     "unit and init")
            with np.load(d / "preds.npz") as z:
                if list(z["targets"].astype(str)) != list(meta["targets"]):
                    raise SelectionError(f"{d}: preds.npz targets differ from network.json")
                m = z["kind"].astype(str) == kind
                keys = z["key"][m].astype(str)
                mix = tuple(np.asarray(z[k][m], np.float64) for k in ("w", "mu", "sg"))
            if ref is None:
                ref, rid = same, keys
                if len(set(rid)) != len(rid):
                    raise SelectionError(f"{d}: duplicate {kind} keys in preds.npz")
            else:
                bad = [k for k in SAME if same[k] != ref[k]]
                if bad:
                    raise SelectionError(f"{d}: differs from the first network in {bad}")
                if len(keys) != len(rid) or set(keys) != set(rid):
                    raise SelectionError(f"{d}: prediction rows differ from the first network")
            ix = pd.Series(np.arange(len(keys)), index=keys).loc[rid].to_numpy()
            nets[(u, i)] = tuple(a[ix] for a in mix)
            if nets[(u, i)][0].shape != (len(rid), len(ref["targets"]), nets[(u, i)][0].shape[-1]):
                raise SelectionError(f"{d}: mixture shape does not match rows x targets")
    return {"arm": ARM, "kind": "preds", "targets": list(ref["targets"]), "row_id": rid, "nets": nets,
            "meta": {**ref, "variant": variant, "row_kind": kind}}


# --------------------------------------------------------------------------------------------- v1
def check_v1_reference(freeze: dict, compare_dir: Path) -> dict:
    """L-1: the frozen v1 model is the one behind the validation predictions this rule reads."""
    nets = tuple(Path(c).parent.name for c in freeze["satwq_checkpoints"])
    if nets != V1_NETWORKS:
        raise SelectionError(f"the FREEZE names networks {nets}, not those of row {V1_ROW} ({V1_NETWORKS})")
    if freeze.get("blend_with") is not None:
        raise SelectionError(f"the FREEZE has a blend ({freeze['blend_with']}); row {V1_ROW}'s v1 has none")
    got = sha256_file(Path(compare_dir) / "val_row_preds.parquet")
    if got != V1_PREDS_SHA256:
        raise SelectionError(f"val_row_preds.parquet is {got[:12]}…, not the fixed {V1_PREDS_SHA256[:12]}…")
    return {"networks": list(nets), "blend_with": None, "v1_preds_sha256": got}


def v1_predictions(compare_dir: Path) -> dict:
    """As ``scripts/train/orbitv2_units.py``: {target: Series(row_id -> log10 prediction of v1)}."""
    vp = pd.read_parquet(Path(compare_dir) / "val_row_preds.parquet", columns=["target", "row_id", "SENTINEL"])
    return {t: g.drop_duplicates("row_id").set_index("row_id")["SENTINEL"].astype(float)
            for t, g in vp.groupby("target")}


# --------------------------------------------------------------------------------------------- the rule
def kill_stage(asm: dict, base_df: pd.DataFrame, masks: dict, v1: dict, *, n_boot: int = E.N_BOOT) -> dict:
    """§2.3 / §3.7 on valxval_lake: the stamped functions, with Atlas in A1's place."""
    miss = [t for t in U.KILL_TARGETS if t not in v1]
    if miss:
        raise SelectionError(f"v1 has no predictions of {miss}")
    tab, krows = U.score(asm, base_df, masks, cells=(U.SELECT_CELL,), targets=U.KILL_TARGETS,
                         levels=("arm", "unit"), other={"v1": {t: v1[t] for t in U.KILL_TARGETS}}, n_boot=n_boot)
    pr = {t: U.paired(krows, U.SELECT_CELL, t, f"{ARM}:arm", "v1", n_boot=n_boot) for t in U.KILL_TARGETS}
    rule = U.kill_criterion({t: pr[t]["mdsa_a"] for t in U.KILL_TARGETS}, {t: pr[t]["mdsa_b"] for t in U.KILL_TARGETS})
    rule["atlas"] = rule.pop("a1")
    units = {}
    for t in U.KILL_TARGETS:
        r = krows[(krows.cell == U.SELECT_CELL) & (krows.target == t)]
        y = r["y"].to_numpy(float)
        units[t] = {f"unit{u}": float(E.mdsa_log10(r[f"{ARM}:unit{u}"].to_numpy(float) - y)) for u in TR.UNITS}
    chla_sel = float(tab[(tab.target == U.SELECT_TARGET) & (tab.model == f"{ARM}:arm")]["mdsa"].iloc[0])
    return {"rule": rule, "paired": pr, "units": units, "cell": U.SELECT_CELL, "rows": krows, "table": tab,
            "atlas_chla_selection_score": chla_sel,
            "notes": ["§3.6 selection not applied: it needs A0's validation score, and A0 has none yet"]}


# --------------------------------------------------------------------------------------------- K2 (O24-O26)
LANDSAT = ("L5", "L7", "L8", "L9")
L89, L57 = ("L8", "L9"), ("L5", "L7")
K2_TARGETS = ("chla", "secchi")
K2_END = pd.Timestamp("2023-12-31")
GBM_FAMILIES = {"gbm_pooled": "pooled", "gbm_viewA": "v1+viewA", "gbm_hist": "pooled+hist"}
MDN_FAMILIES = {"mdn_b_acolite": ("acolite_L89+L57", "acolite_pooled"), "mdn_b_hist": ("acolite_pooled+hist",)}


def landsat_cell(df: pd.DataFrame) -> np.ndarray:
    """O24 / §6.5: val-role AquaCorr Landsat rows dated <= 2023-12-31, in-lake and not buffer-excluded."""
    return ((df.kind != "dev").to_numpy() & df.sensor.isin(LANDSAT).to_numpy() & (df.role.astype(str) == "val").to_numpy()
            & (pd.to_datetime(df.date) <= K2_END).to_numpy() & df.in_lake.to_numpy(bool)
            & ~df.buffer_excluded.to_numpy(bool))


def align(kinds, keys, tab_kind, tab_key) -> np.ndarray:
    """Positions of the table rows (kind, key) in a prediction file; -1 where the file has no such row."""
    pos = pd.Series(np.arange(len(keys)), index=pd.MultiIndex.from_arrays([np.asarray(kinds, str), np.asarray(keys, str)]))
    idx = pd.MultiIndex.from_arrays([np.asarray(tab_kind, str), np.asarray(tab_key, str)])
    return pos.reindex(idx).fillna(-1).to_numpy(np.int64)


def member_preds(path: Path, tab_kind, tab_key, targets) -> dict:
    """{target: [N table rows] log10} of one comparator member (NaN where it has no prediction)."""
    if not (Path(path) / "DONE").is_file():
        raise SelectionError(f"{path}: the member is not complete (no DONE file)")
    with np.load(Path(path) / "preds.npz") as z:
        ix = align(z["kind"], z["key"], tab_kind, tab_key)
        out = {}
        for t in targets:
            p = np.full(len(ix), np.nan)
            v = np.asarray(z[f"pred_{t}"], float)
            p[ix >= 0] = v[ix[ix >= 0]]
            out[t] = p
    return out


def per_sensor_composite(p89: dict, p57: dict, sensor) -> dict:
    """One MDN_B configuration on a mixed Landsat cell: the L8 / 9 member on L8 / 9 rows, the L5 / 7 member on L5 / 7."""
    s = np.asarray(sensor, str)
    return {t: np.where(np.isin(s, L89), p89[t], np.where(np.isin(s, L57), p57[t], np.nan)) for t in p89}


def build_families(root: Path, df: pd.DataFrame, targets=K2_TARGETS) -> dict:
    """{family: [(member name, {target: preds})]} in the stamped member order (an exact tie: the earlier member)."""
    from sentinel.models.orbit_v2 import comparators as CMP
    from sentinel.models.orbit_v3 import comparators as PC

    kind, key, sensor = df.kind.to_numpy(str), df.key.to_numpy(str), df.sensor.to_numpy(str)
    load = lambda name: member_preds(Path(root) / name, kind, key, targets)  # noqa: E731
    fams = {f: [(PC.gbm_name(fs, j), load(PC.gbm_name(fs, j))) for j in range(len(CMP.GBM_GRID))]
            for f, fs in GBM_FAMILIES.items()}
    for f, inputs in MDN_FAMILIES.items():
        fams[f] = []
        for inp in inputs:
            for n_iter, x_log, head in [(n, xl, h) for n in CMP.MDN_ITERS for xl in CMP.MDN_XLOG for h in CMP.MDN_HEADS]:
                for ro in CMP.MDN_READOUTS:
                    if inp == "acolite_L89+L57":
                        p = per_sensor_composite(load(PC.mdn_name("acolite_L89", n_iter, x_log, head, ro)),
                                                 load(PC.mdn_name("acolite_L57", n_iter, x_log, head, ro)), sensor)
                    else:
                        p = load(PC.mdn_name(inp, n_iter, x_log, head, ro))
                    fams[f].append((PC.mdn_name(inp, n_iter, x_log, head, ro), p))
    return fams


def select_families(fams: dict, y: dict, cell: np.ndarray, targets=K2_TARGETS) -> dict:
    """O24: per target and family, the stamped select_member over val_mdsa on the cell. Also the union selections
    of the R-10 average (all MDN_B members; all GBM members)."""
    from sentinel.models.orbit_v2 import comparators as CMP

    out = {}
    for t in targets:
        out[t] = {}
        groups = {**{f: fams[f] for f in fams},
                  "r10_mdn_b": [m for f in MDN_FAMILIES for m in fams[f]],
                  "r10_gbm": [m for f in GBM_FAMILIES for m in fams[f]]}
        for g, members in groups.items():
            scores = {name: CMP.val_mdsa(p[t], y[t], cell) for name, p in members}
            sel = CMP.select_member(scores, [name for name, _ in members])
            out[t][g] = {"member": sel, "val_mdsa": float(scores[sel]),
                         "n_scorable": int(sum(np.isfinite(v) for v in scores.values())), "n_members": len(members)}
    return out


def k2_rule(units: dict, comps: dict, y: dict, cell: np.ndarray, targets=K2_TARGETS) -> dict:
    """O26: natural row-weighted MdSA on the cell rows where the label, every unit and every comparator are finite;
    K2 passes only if each unit beats each comparator on every endpoint (strictly lower MdSA)."""
    res = {"targets": {}, "passed": True}
    for t in targets:
        m = cell & np.isfinite(y[t])
        for p in list(units[t].values()) + list(comps[t].values()):
            m &= np.isfinite(p)
        n_lab = int((cell & np.isfinite(y[t])).sum())
        if int(m.sum()) < U.MIN_ROWS:
            raise SelectionError(f"K2 {t}: {int(m.sum())} common rows on the Landsat validation cell (floor {U.MIN_ROWS})")
        if int(m.sum()) != n_lab:                      # L-2: O26 fixes ALL labelled rows of the cell
            raise SelectionError(f"K2 {t}: {n_lab - int(m.sum())} labelled rows of the cell lack a unit or comparator "
                                 "prediction; O26's estimand is every labelled row")
        us = {u: float(E.mdsa_log10(p[m] - y[t][m])) for u, p in units[t].items()}
        cs = {c: float(E.mdsa_log10(p[m] - y[t][m])) for c, p in comps[t].items()}
        per = {c: U.units_all_better(list(us.values()), v) for c, v in cs.items()}
        res["targets"][t] = {"n": int(m.sum()), "n_labelled": n_lab, "units": us,
                             "comparators": cs, "units_beat": per, "passed": bool(all(per.values()))}
        res["passed"] &= res["targets"][t]["passed"]
    res["passed"] = bool(res["passed"])
    return res


def plan_rows(res: dict, *, extra: dict, n_boot: int) -> list[dict]:
    """Registry rows of the kill stage, every value finite-checked before anything is shown (E1 spirit)."""
    common = dict(workstream="M2-orbit", experiment=EXPERIMENT, data_manifests=["orbit_dev_v5", "orbit_dev_v6a"])
    rows = []
    for t, p in res["paired"].items():
        rows.append(dict(model=ARM, metric="mdsa_diff_vs_v1", value=float(p["diff"]), split=f"{res['cell']}",
                         n=int(p["n"]), target=t, ci_low=float(p["ci_low"]), ci_high=float(p["ci_high"]),
                         ci_method=f"paired role-block cluster bootstrap (B={n_boot}, percentile)",
                         notes="§2.3 / §3.7 kill rule of Atlas (O23): 3-unit ensemble vs v1, common rows",
                         extra={**extra, "p_value": float(p["p_value"]), "mdsa_atlas": float(p["mdsa_a"]),
                                "mdsa_v1": float(p["mdsa_b"]), "units": res["units"][t]}, **common))
    rule = res["rule"]
    rows.append(dict(model=ARM, metric="kill_rule_passed", value=1.0 if rule["passed"] else 0.0, split=res["cell"],
                     n=len(rule["gain_points"]), notes="§2.3: carried into §3.6 only if v1 − Atlas ≥ 2.0 points on "
                     "both chl-a and Secchi", extra={**extra, **{k: v for k, v in rule.items()},
                                                    "atlas_chla_selection_score": res["atlas_chla_selection_score"],
                                                    "notes": res["notes"]}, **common))
    for kw in rows:
        vals = [kw["value"]] + [kw[k] for k in ("ci_low", "ci_high") if k in kw]
        if not all(np.isfinite(float(v)) for v in vals):
            raise SelectionError(f"{kw['metric']}/{kw.get('target')}: a value is not finite; nothing is shown")
    return rows


def unit_predictions(asm: dict, df: pd.DataFrame, targets=K2_TARGETS) -> dict:
    """{target: {'unit0'..'unit2': [N table rows] log10}} — each seed unit's median, on the table rows of the asm's
    row kind (NaN elsewhere)."""
    pts = U.point_predictions(asm, levels=("unit",))
    pos = pd.Series(np.arange(len(asm["row_id"])), index=asm["row_id"])
    kind = asm["meta"]["row_kind"]
    ix = np.where(df.kind.to_numpy(str) == kind, pos.reindex(df.key.to_numpy(str)).fillna(-1).to_numpy(np.int64), -1)
    out = {}
    for t in targets:
        j = asm["targets"].index(t)
        out[t] = {}
        for name, (_, p) in pts.items():
            v = np.full(len(df), np.nan)
            v[ix >= 0] = p[ix[ix >= 0], j]
            out[t][name] = v
    return out


def gbm_member_key(name: str) -> tuple[str, int]:
    """'v3gbm[<set>|g<j>]' -> (set, j)."""
    inner = name[len("v3gbm["):-1]
    fs, g = inner.rsplit("|", 1)
    return fs, int(g[1:])


def k2_stage(tab, dev, pix, asm: dict, fams: dict, *, refit=None, targets=K2_TARGETS) -> dict:
    """O24-O26 on the Landsat validation cell. ``refit(set, j, t) -> [N] log10`` gives the 9-seed bag (R-14) of a
    selected GBM member; by default it is fitted here exactly as the family was (fit rows, early stop on inner rows)."""
    from sentinel.models.orbit_v2 import comparators as CMP

    cell = landsat_cell(tab.df)
    y = {t: tab.y_log[:, tab.targets.index(t)] for t in targets}
    sel = select_families(fams, y, cell, targets)
    if refit is None:
        refit = gbm_refitter(tab, dev, pix)
    preds = {f: dict(m) for f, m in fams.items()}
    comps, bags = {}, {}
    for t in targets:
        comps[t] = {}
        for g, rec in sel[t].items():
            name = rec["member"]
            if name.startswith("v3gbm["):
                key = (*gbm_member_key(name), t)
                if key not in bags:
                    bags[key] = np.asarray(refit(*key), float)
                p = bags[key]
                rec["comparator"] = f"{name}#9seed"
                rec["bag_sha256"] = hashlib.sha256(np.ascontiguousarray(p, np.float64).tobytes()).hexdigest()
                rec["files"] = [name]
            else:
                fam = [f for f in fams if any(n == name for n, _ in fams[f])][0]
                p = preds[fam][name][t]
                rec["comparator"] = name
                rec["files"] = ([name.replace("acolite_L89+L57", "acolite_L89"),
                                 name.replace("acolite_L89+L57", "acolite_L57")] if "acolite_L89+L57" in name else [name])
            rec["pred"] = p
        for f in fams:
            comps[t][f] = sel[t][f]["pred"]
        comps[t]["r10"] = CMP.average_log10(sel[t]["r10_mdn_b"]["pred"], sel[t]["r10_gbm"]["pred"])
    units = unit_predictions(asm, tab.df, targets)
    rule = k2_rule(units, comps, y, cell, targets)
    for t in targets:
        for rec in sel[t].values():
            rec.pop("pred", None)
    return {"cell": {"n_rows": int(cell.sum()), "n_labelled": {t: int((cell & np.isfinite(y[t])).sum()) for t in targets},
                     "rule": "AquaCorr, role val, L5/L7/L8/L9, date <= 2023-12-31, in-lake, not buffer-excluded (O24)"},
            "selection": sel, "k2": rule, "n_gbm_bags": len(bags)}


def gbm_refitter(tab, dev, pix):
    """R-14: the 9-seed bag of a selected GBM member, fitted as ``scripts/train/orbitv3_comparators.py`` fits it."""
    from sentinel.models.orbit_v2 import comparators as CMP
    from sentinel.models.orbit_v3 import comparators as PC

    cl = AD_cells(tab)
    fit, inner = cl["fit"], cl["inner"]
    frames = {"va": PC.view_a_frame(tab), "vs": PC.view_s_frame(tab, dev, pix),
              "vs3": PC.view_s_frame(tab, dev, pix, rw3_only=True), "hist": PC.history_frame(tab)}

    def refit(fs: str, j: int, t: str) -> np.ndarray:
        X = PC.gbm_frame(fs, frames["va"], frames["vs"], frames["vs3"], frames["hist"]).to_numpy(float)
        y = tab.y_log[:, tab.targets.index(t)]
        f = CMP.fit_gbm_bag(X[fit], np.where(fit, y, np.nan)[fit], X[inner], y[inner], CMP.GBM_GRID[j],
                            seeds=CMP.GBM_SELECTED_SEEDS)
        return f(X)
    return refit


def AD_cells(tab):
    from sentinel.models.orbit_v3 import atlas_data as AD

    return AD.cells(tab)


def plan_k2_rows(res: dict, *, extra: dict) -> list[dict]:
    """K2 registry rows, finite-checked before anything is shown."""
    common = dict(workstream="M2-orbit", experiment=EXPERIMENT, data_manifests=["orbit_dev_v6a"])
    split = "landsat_val_le2023"
    rows = []
    for t, sel in res["selection"].items():
        for g, rec in sel.items():
            rows.append(dict(model=rec["comparator"], metric=f"k2_selection_val_mdsa:{g}", value=float(rec["val_mdsa"]),
                             split=split, target=t, n=int(res["cell"]["n_labelled"][t]), is_baseline=True,
                             notes="O24: stamped select_member over val_mdsa on the Landsat validation cell",
                             extra={**extra, **{k: v for k, v in rec.items()}}, **common))
    for t, r in res["k2"]["targets"].items():
        rows.append(dict(model=ARM, metric="k2_target_passed", value=1.0 if r["passed"] else 0.0, split=split, target=t,
                         n=int(r["n"]), notes="O26: each seed unit's natural MdSA below each comparator's",
                         extra={**extra, **r}, **common))
    rows.append(dict(model=ARM, metric="k2_passed", value=1.0 if res["k2"]["passed"] else 0.0, split=split,
                     n=len(res["k2"]["targets"]), notes="§6.6 K2: Test-L runs only if Atlas passes",
                     extra={**extra, "cell": res["cell"]}, **common))
    for kw in rows:
        if not np.isfinite(float(kw["value"])):
            raise SelectionError(f"{kw['metric']}/{kw.get('target')}: a value is not finite; nothing is shown")
    return rows


def require_pin(own_sha: str) -> dict:
    reg = paths.REPO_ROOT / "results" / "registry.jsonl"
    pins = []
    with reg.open() as fh:
        for line in fh:
            if PIN_EXPERIMENT in line and own_sha in line:
                r = json.loads(line)
                if r.get("experiment") == PIN_EXPERIMENT and (r.get("extra") or {}).get("sha256") == own_sha:
                    pins.append(r)
    if not pins:
        raise SelectionError(f"O23: sha256 {own_sha[:12]}… of this script is not registered ({PIN_EXPERIMENT}); "
                             "the reviewer's check and the pin come before any validation number")
    return {"pin_row": pins[-1]["id"], "pin_timestamp": pins[-1]["timestamp"],
            "code_sha256": (pins[-1].get("extra") or {}).get("code_sha256") or {}}


def require_code_map(pin: dict) -> dict:
    """R-2: every file of this script's static import closure (``codepin.pin_map``: units.py, train.py, the comparator
    modules, the loaders, …) is on disk at the sha256 its pin recorded. Checked before anything is read."""
    from sentinel.models.orbit_v3 import codepin as CP

    want, have = CP.pin_map((SCRIPT_REL,)), pin["code_sha256"]
    if SCRIPT_REL not in have:
        raise SelectionError("R-2: the pin row carries no code map of this script's import closure")
    diff = sorted(k for k in set(want) | set(have) if want.get(k) != have.get(k))
    if diff:
        raise SelectionError(f"R-2: {len(diff)} imported files differ from the pin: {diff[:5]}")
    return {"n_code_files": len(want), "units_py_sha256": want.get("sentinel/models/orbit_v2/units.py")}


def start_run(stage: str, own_sha: str, pin: dict, code: dict, log_result=None) -> dict:
    """R-3: one control row before any read, so that no run of this script can go unrecorded."""
    if log_result is None:
        from sentinel.core.registry import log_result
    r = log_result(workstream="M2-orbit", experiment=EXPERIMENT, model=ARM, metric="run_started", value=1.0, n=1,
                   split=f"stage {stage}", notes="O23 control row, written before any validation row is read (R-3)",
                   extra={"stage": stage, "script_sha256": own_sha, "pin_row": pin["pin_row"], **code})
    return {"control_row": r["id"], "control_timestamp": r["timestamp"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["kill", "k2"])
    ap.add_argument("--tag", default="val")
    a = ap.parse_args(argv)
    own = sha256_file(Path(__file__))
    pin = require_pin(own)                             # before any validation row is read
    code = require_code_map(pin)                       # R-2
    control = start_run(a.stage, own, pin, code)       # R-3: every real run is on the record before it reads
    pin = {k: v for k, v in pin.items() if k != "code_sha256"}
    if a.stage == "k2":
        return main_k2(a, own, {**pin, **code, **control})
    from sentinel.models.orbit import guard
    from sentinel.models.orbit import pipeline as PL
    from sentinel.models.orbit_v2 import devm as DM
    from sentinel.models.orbit_v3 import codepin as CP
    from sentinel.models.orbit_v3 import stamp as ST3

    ST3.require_round3_stamp("orbit_r3_atlas_selection: Atlas §2.3 kill rule on validation")
    freeze = guard.load_freeze()                       # R-18a: the frozen v1 reference
    root = paths.RUNS_ROOT / "orbit" / "v3" / "atlas"
    cmp_dir = paths.RUNS_ROOT / "orbit" / V1_COMPARE
    v1_ref = check_v1_reference(freeze, cmp_dir)       # L-1
    asm = assemble_atlas(root)
    base_df, _, _, masks = PL.load_dev(DM.BASE_VERSION, "base")
    v1 = v1_predictions(cmp_dir)
    res = kill_stage(asm, base_df, masks, v1, n_boot=E.N_BOOT)
    extra = {"script_sha256": own, **pin, **code, **control,
             "v1_reference": {"file": str(guard.FREEZE_FILE), "sha256": freeze["_sha256"], "kind": "frozen", **v1_ref},
             "v1_compare": V1_COMPARE, "v1_row": V1_ROW, "atlas_meta": asm["meta"],
             "atlas_preds_sha256": atlas_preds_sha256(root), "n_boot": E.N_BOOT}
    rows = plan_rows(res, extra=extra, n_boot=E.N_BOOT)
    out = paths.run_dir("orbit", f"v3/selection_{a.tag}")
    res["rows"].to_parquet(out / "kill_rows.parquet", index=False)
    PL.write_json(out / "kill.json", {k: v for k, v in res.items() if k not in ("rows", "table")} | {"extra": extra})
    pd.set_option("display.width", 250)
    print(res["table"].round(3).to_string(index=False))
    print(json.dumps({"rule": res["rule"], "units": res["units"],
                      "atlas_chla_selection_score": res["atlas_chla_selection_score"]}, indent=1, default=str))
    from sentinel.core.registry import log_result

    for kw in rows:                                    # R-3: a real run always registers
        log_result(**kw)
    print(f"registered {len(rows)} rows under {EXPERIMENT}")
    return 0


def atlas_preds_sha256(root: Path, variant: str = VARIANT) -> dict:
    """L-3: the prediction file of each of the 9 networks that was scored."""
    return {f"u{u}i{i}": sha256_file(Path(root) / variant / f"u{u}i{i}" / "preds.npz") for u in TR.UNITS for i in TR.INITS}


def main_k2(a, own: str, pin: dict) -> int:
    from sentinel.models.orbit import data as D
    from sentinel.models.orbit import pipeline as PL
    from sentinel.models.orbit_v2 import devm as DM
    from sentinel.models.orbit_v3 import atlas_data as AD
    from sentinel.models.orbit_v3 import srf as SRF
    from sentinel.models.orbit_v3 import stamp as ST3

    ST3.require_round3_stamp("orbit_r3_atlas_selection: Atlas K2 on the Landsat validation cell")
    base, _, _ = D.load_dev(DM.BASE_VERSION)                  # the comparators' own loader (orbitv3_comparators.py)
    dev, pix, _f, _c, _i = DM.load(None, base=base)
    v6 = AD.load_v6a()
    tab = AD.assemble(dev, pix, v6, SRF.centroids())
    asm = assemble_atlas(paths.RUNS_ROOT / "orbit" / "v3" / "atlas", kind="aq")
    fams = build_families(paths.RUNS_ROOT / "orbit" / "v3" / "comparators", tab.df)
    res = k2_stage(tab, dev, pix, asm, fams)
    root_c = paths.RUNS_ROOT / "orbit" / "v3" / "comparators"
    used = sorted({n for s_ in res["selection"].values() for r in s_.values() for n in r["files"]})
    extra = {"script_sha256": own, **pin, "atlas_meta": asm["meta"], "rulings": "orbit_round3_lead_rulings_06.md "
             "(row e6d6953279ed) O24-O26", "dev_v6a_build_row": asm["meta"].get("dev_v6a_build_row"),
             "atlas_preds_sha256": atlas_preds_sha256(paths.RUNS_ROOT / "orbit" / "v3" / "atlas"),
             "member_preds_sha256": {n: sha256_file(root_c / n / "preds.npz") for n in used}}
    rows = plan_k2_rows(res, extra=extra)
    out = paths.run_dir("orbit", f"v3/selection_{a.tag}")
    PL.write_json(out / "k2.json", {**res, "extra": extra})
    sel = pd.DataFrame([{"target": t, "group": g, **{k: v for k, v in r.items()}}
                        for t, s_ in res["selection"].items() for g, r in s_.items()])
    sel.to_csv(out / "k2_selection.csv", index=False)
    sc = pd.DataFrame([{"target": t, "model": m, "mdsa": v, "kind": kind}
                       for t, r in res["k2"]["targets"].items()
                       for kind, d in (("unit", r["units"]), ("comparator", r["comparators"])) for m, v in d.items()])
    sc.to_csv(out / "k2_scores.csv", index=False)
    pd.set_option("display.width", 250)
    print(sel.to_string(index=False))
    print(sc.round(3).to_string(index=False))
    print(json.dumps({"k2_passed": res["k2"]["passed"], "cell": res["cell"]}, indent=1))
    from sentinel.core.registry import log_result

    for kw in rows:                                    # R-3: a real run always registers
        log_result(**kw)
    print(f"registered {len(rows)} rows under {EXPERIMENT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
