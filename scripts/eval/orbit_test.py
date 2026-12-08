#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""SENTINEL-Orbit frozen test path (orbit_protocol.md §9, §9a, §9b, §11, §12) with code-level single-look
enforcement (``sentinel/models/orbit/testlook.py``).

Looks:
* ``M2/test``  — headline cell (in-lake rows, test role x 2024-2025), Test-B (test role x 2026-01..09), pooled;
  strata: >10-km isolation, turbidity unit classes, track-E bloom strata; event track §12 (E4a + tiers, E3 descriptive);
* ``M2U/test`` — track U (held-out HUC2 regions x 2024-2025; U-fit artifacts from FREEZE ``track_u``).

Order (non-dry-run): ``guard.load_freeze`` (ONLY docs/preregistration/FREEZE_orbit.json, status FROZEN, lead
authorisation, candidate sha, code hash, split, dev manifest) -> ``testlook.verify_data_pins`` -> registry refusal +
O_EXCL claim marker + ``look_claimed`` registry row -> protected rows (guard requires the open claim) -> all
predictions written once and sealed (0444, SHA256SUMS, PREDICTIONS_SAVED) -> scoring from the sealed files only ->
registry rows -> O_EXCL SCORED marker. Every artifact is verified against FREEZE ``weights_sha256``; models,
comparators and the blend come only from the freeze, never from the command line.

``--dry-run-dev`` runs the identical predict -> seal -> score path on the development selection cell (val role x
val years, in-lake) under ``$SENTINEL_RUNS/orbit/test_looks_dryrun/<label>/`` WITHOUT a freeze or protected rows,
for checking against scripts/train/orbit_compare.py and scripts/eval/events_orbit.py.

    python -B scripts/eval/orbit_test.py --dry-run-dev --version dev_v5 --satwq satwq_v5_X_s0 ... \
        --baselines baselines_dev_v5 --comparators-json .../comparators_val_selected.json \
        --events-artifact $SENTINEL_RUNS/orbit/events_X/events_orbit_dev_v5.pkl [--blend-with gbm_imagery_context] \
        --label X --register
    python -B scripts/eval/orbit_test.py --allow-test --look M2/test     # only after the lead writes FREEZE_orbit.json
    python -B scripts/eval/orbit_test.py --allow-test --look M2/test --rescore-from-saved   # crash recovery only
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.models.orbit import baselines as B  # noqa: E402
from sentinel.models.orbit import data as D  # noqa: E402
from sentinel.models.orbit import evaluate as E  # noqa: E402
from sentinel.models.orbit import features as F  # noqa: E402
from sentinel.models.orbit import guard  # noqa: E402
from sentinel.models.orbit import pipeline as PL  # noqa: E402
from sentinel.models.orbit import testlook as TL  # noqa: E402
from sentinel.models.orbit.split import nearest_distance_km  # noqa: E402

MDN_B7 = ("B01", "B02", "B03", "B04", "B05", "B06", "B07")
SATWQ = "SENTINEL"
INTERVAL_QS = (0.025, 0.16, 0.5, 0.84, 0.975)   # central 68% / 95% predictive intervals (log10)
SMALL_LAKE_KM2 = 1.0         # protocol §11.4: a-priori small-lake stratum (HydroLAKES Lake_area < 1 km²)
H1_FAMILIES = ("mdn_b", "gbm_imagery_context", "location_knn")
LABEL_FLOOR = 20             # labelled rows a target, stratum or event code needs to be scored (protocol reporting floor)
E1_RULE_FILE = "docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part2_E1_correction.md"
E1_RULE_SHA256 = "0363bf27ca01e5563d245b640dee2460833b11637d650387426b1a35dccb6853"


def lake_area_km2(waterbody) -> np.ndarray:
    """HydroLAKES v1.0 ``Lake_area`` (km²) of in-lake rows (``L<Hylak_id>``); NaN for non-lake units. Geometry only."""
    lakes = pd.read_parquet(paths.processed("hydrolakes") / "hydrolakes_na_eu.parquet", columns=["Hylak_id", "Lake_area"])
    area = dict(zip(lakes.Hylak_id.astype(int).astype(str), lakes.Lake_area.astype(float)))
    wb = pd.Series(waterbody).astype(str)
    return np.array([area.get(w[1:], np.nan) if w.startswith("L") else np.nan for w in wb], float)


def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for r, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - r) * p[i]))
        adj[i] = running
    return adj           # column name of the evaluated model in the sealed predictions


def baseline_predict(name: str, t: str, fitted: dict, df, Ximg, Xctx):
    """Predictions of a (possibly variant) baseline for target t from the persisted fitted objects."""
    if name.startswith("gbm_imagery_context") or name.startswith("gbm_imagery"):
        base, _, v = name.partition("#v")
        X = pd.concat([Ximg, Xctx], axis=1) if base == "gbm_imagery_context" else Ximg
        return fitted[base](df, X, **({"variant": int(v)} if v else {}))[t]
    if name.startswith("location_knn"):
        base, _, k = name.partition("#k")
        return fitted[base](df, None, **({"k": int(k)} if k else {}))[t]
    if name == "gbm_season_location":
        return fitted[name](df, Xctx)[t]
    if name in ("global_median",):
        return fitted[name](df)[t]
    if name == "index_opt":
        return fitted[name](df, Ximg)[t]
    if re.match(r"^mdn_(b(7|12)(_\d+k_(lin|log))?|gloria)$", name):
        bands = D.BANDS if name.startswith("mdn_b12") else MDN_B7
        div = np.pi if name == "mdn_gloria" else 1.0
        Xl = np.stack([df[f"rw3_{b}"].to_numpy(float) / div for b in bands], 1)
        return fitted[(name, t)].predict(Xl)
    if name == "mdn_official":
        from sentinel.models.orbit.mdn import OfficialMDN

        off = OfficialMDN(paths.RAW / "mdn_stream_weights" / "MSI" / "x2025")
        po = off.predict_log10(np.stack([df[f"rw3_{b}"].to_numpy(float) / np.pi for b in OfficialMDN.MSI_BANDS], 1))
        return po.get({"chla": "chl", "tss": "tss"}.get(t, ""), np.full(len(df), np.nan))
    raise KeyError(name)


def _check_events_artifact(ev_path):
    """Load the events artifact and check it was fitted with the released events.py v1.0 (None if absent)."""
    if ev_path is None:
        return None
    import cloudpickle

    from sentinel.events import orbit as EO

    EO.EV()                                              # only the released events.py v1.0
    art = cloudpickle.loads(Path(ev_path).read_bytes())
    if art.get("events_module_sha256") != EO.EVENTS_V1_SHA256:
        raise guard.ProtectedDataError("event artifact was not fitted with the released events.py v1.0")
    return art


def _predict_and_seal(a, freeze, root, pred_dir, ckpts, fitted_path, comparators, blend_with, events_art, version,
                      df, pix, cells, dev_train):
    """Load (protected rows only inside the open claim), predict every cell, write once, seal (closes test access)."""
    import cloudpickle

    if a.gpu:
        PL.setup_gpu(f"orbit_test_{a.label}")
    import torch

    torch.set_num_threads(2)
    device = "cuda" if a.gpu else "cpu"
    fitted = cloudpickle.loads(Path(fitted_path).read_bytes())["fitted"]
    if not a.dry_run_dev:
        df_all, _ = D.build_table(allow_test=True)            # guard: FREEZE + open claim of this freeze/process
        df = df_all[df_all.protected.to_numpy()].reset_index(drop=True)
        pix = D.extract_pixels(df)
        dev_train = D.load_dev(version, training=False)[0]
        dev_train = dev_train[dev_train.role == "train"]
        if a.look == "M2U/test":
            from sentinel.models.orbit import track_u as U

            cells = {"trackU_test": U.test_mask(df, U.assign(df.anchor_lon, df.anchor_lat))}
        else:
            base = (df.role == "test") & df.in_lake & ~df.buffer_excluded
            sel = (base & (df.tblock == "test")).to_numpy()
            # Test-B (protocol v0.3 §9a, declared 2026-11-08 before any test look)
            sel_b = (base & (df.tblock == "test_b") & (pd.to_datetime(df.date) <= pd.Timestamp("2026-09-30"))).to_numpy()
            cells = {"headline": sel, "testB_2026": sel_b, "pooled_2024_2026": sel | sel_b}
    predict_cells(cells, df, pix, ckpts=ckpts, fitted=fitted, comparators=comparators, blend_with=blend_with,
                  events_art=events_art, dev_train=dev_train, device=device, pred_dir=pred_dir)
    TL.seal_predictions(a.look, pred_dir, root=root, freeze=freeze, register=not a.dry_run_dev)


# =========================================================================== stage 1: predictions (written once)
def predict_cells(cells: dict, df, pix, *, ckpts, fitted, comparators, blend_with, events_art, dev_train, device,
                  pred_dir: Path, log=print) -> dict:
    """Write one parquet per cell: labels (log10), strata inputs, every model's prediction per target and every
    event score (raw and frozen-calibrated). Nothing is scored here."""
    from sentinel.events import orbit as EO
    from sentinel.models.orbit.satwq import mixture_quantiles

    pred_dir.mkdir(parents=True, exist_ok=True)
    summary, ev_status, skipped = {}, {}, {}
    for cell_name, sel in cells.items():
        if sel.sum() == 0:          # R-06: an empty cell is a declared skip recorded in the output, never silence
            skipped[cell_name] = {"n_rows": 0, "reason": "the cell selected no row", "scored": False}
            ev_status[cell_name] = "not run: the cell is empty"
            log(f"[predict] {cell_name}: EMPTY — recorded as a declared skip, not dropped")
            continue
        sub = df[sel].reset_index(drop=True)
        psub = {k: v[sel] for k, v in pix.items()}
        (w, mu, sg), emb = EO.satwq_mixture_embedding(ckpts, sub, psub, device)
        seed_mix = seed_mixtures(w, mu, sg, len(ckpts))      # each frozen network's own mixture (R-5)
        Ximg, Xctx = F.image_features(sub, psub), B.location_season_matrix(sub)
        out = {"row_id": sub.row_id.to_numpy(), "block": sub.block.to_numpy(), "waterbody": sub.waterbody.to_numpy(),
               "dist_train_km": nearest_distance_km(sub.lat, sub.lon, dev_train.lat, dev_train.lon),
               "turbidity_unit_class": sub.turbidity_unit_class.astype(str).to_numpy(),
               "lake_area_km2": lake_area_km2(sub.waterbody)}
        for col in list(D.TARGETS) + ["turbidity_fnu", "turbidity_all_units"]:
            if col in sub:
                out[f"y|{col}"] = np.log10(sub[col].to_numpy(float))
                out[f"ylin|{col}"] = sub[col].to_numpy(float)          # event labels use linear values
        for j, t in enumerate(D.TARGETS):
            qs = mixture_quantiles(w[:, j], mu[:, j], sg[:, j], INTERVAL_QS)      # §5 intervals from the mixture head
            for k, q in enumerate(INTERVAL_QS):
                out[f"q|{t}|{SATWQ}|{q:g}"] = qs[:, k]
            mdn = comparators.get(t, {}).get("mdn_b", {}).get("model")
            if mdn and (mdn, t) in fitted:
                bands = D.BANDS if mdn.startswith("mdn_b12") else MDN_B7
                Xl = np.stack([sub[f"rw3_{b}"].to_numpy(float) for b in bands], 1)
                mq = fitted[(mdn, t)].quantiles(Xl, INTERVAL_QS)
                for k, q in enumerate(INTERVAL_QS):
                    out[f"q|{t}|mdn_b[{mdn}]|{q:g}"] = mq[:, k]
            med = mixture_quantiles(w[:, j], mu[:, j], sg[:, j], (0.5,))[:, 0]
            out[f"pred|{t}|{SATWQ}_mixture_median"] = med
            blend = baseline_predict(blend_with, t, fitted, sub, Ximg, Xctx) if blend_with else None
            out[f"pred|{t}|{SATWQ}"] = 0.5 * med + 0.5 * blend if blend_with else med
            # R-5 / protocol §1 H1 / §15.1(iii): each frozen single network, combined with the frozen blend exactly as
            # the reported model is (no blend in this freeze). Sealed under the "seed|" prefix, which the
            # confirmatory "pred|" scoring never reads, so the ensemble statistics stay as stamped.
            for s_, (ws_, mus_, sgs_) in enumerate(seed_mix):
                qs_s = mixture_quantiles(ws_[:, j], mus_[:, j], sgs_[:, j], INTERVAL_QS)
                for k, q in enumerate(INTERVAL_QS):
                    out[f"seed|{t}|{s_}|q{q:g}"] = qs_s[:, k]
                med_s = qs_s[:, INTERVAL_QS.index(0.5)]
                out[f"seed|{t}|{s_}|pred"] = 0.5 * med_s + 0.5 * blend if blend_with else med_s
            for fam, c in comparators.get(t, {}).items():
                out[f"pred|{t}|{fam}[{c['model']}]"] = baseline_predict(c["model"], t, fitted, sub, Ximg, Xctx)
            if t in ("chla", "tss"):
                out[f"pred|{t}|mdn_official"] = baseline_predict("mdn_official", t, fitted, sub, Ximg, Xctx)
        if events_art is None:
            ev_status[cell_name] = "not run: no events artifact"
        else:
            try:
                jt = {t: j for j, t in enumerate(D.TARGETS)}
                mix = (w[:, jt["chla"]], mu[:, jt["chla"]], sg[:, jt["chla"]])
                chl_pt, mdn_mix, _ = EO.chl_point_inputs(fitted, comparators, sub, Ximg, Xctx)
                Xgbm, spec = pd.concat([Ximg, Xctx], axis=1), EO.spectral_indices(sub)
                for code in EO.E4A_CODES:
                    raw = EO.event_scores(events_art, mix=mix, emb=emb, chl_preds=chl_pt, Xgbm=Xgbm, Xclim=Xctx,
                                          spec=spec, mdn_mix=mdn_mix, code=code)
                    cal = EO.calibrate_all(events_art, raw, code)
                    for c in raw.columns:
                        out[f"event|{code}|{c}|raw"] = raw[c].to_numpy(float)
                        out[f"event|{code}|{c}|cal"] = cal[c].to_numpy(float)
                for code, t in EO.E3_DEFS:
                    out[f"event|{code}|derived|raw"] = EO.mixture_p(w[:, jt[t]], mu[:, jt[t]], sg[:, jt[t]], code)
                ev_status[cell_name] = "run"
            except Exception as e:  # noqa: BLE001 — an event error never burns the look: (A) is still predicted/sealed
                for k in [k for k in out if k.startswith("event|")]:
                    out.pop(k)
                ev_status[cell_name] = f"not run: {type(e).__name__}: {str(e)[:300]}"
                log(f"[predict] event track NOT RUN for {cell_name}: {ev_status[cell_name]}")
        pd.DataFrame(out).to_parquet(pred_dir / f"cell_{cell_name}.parquet", index=False)
        summary[cell_name] = int(len(sub))
        log(f"[predict] {cell_name}: {len(sub)} rows")
    (pred_dir / "cells.json").write_text(json.dumps(summary, indent=1))
    (pred_dir / "seeds.json").write_text(json.dumps({"checkpoints": [str(c) for c in ckpts], "n_seeds": len(ckpts),
                                                     "blend_with": blend_with, "rule": PER_SEED_RULE}, indent=1))
    (pred_dir / "cells_skipped.json").write_text(json.dumps(skipped, indent=1))
    (pred_dir / "events_status.json").write_text(json.dumps(ev_status, indent=1))
    if skipped:
        log(f"[predict] declared skips (empty cells): {sorted(skipped)}")
    return summary


PER_SEED_RULE = ("R-5 (orbit_arch_v2_lead_rulings.md) / protocol §1 H1 / RESEARCH_PLAN §15.1(iii): each frozen single "
                 "network, combined with the frozen blend exactly as the reported model, must beat each claim "
                 "comparator (point estimate) in every confirmatory cell; all_seeds_better per cell")


def seed_mixtures(w, mu, sg, n_seeds: int) -> list:
    """Split the equal-weight seed-ensemble mixture of ``events.orbit.satwq_mixture_embedding`` (components
    concatenated network by network, K per network) back into the n_seeds networks' own mixtures [N, T, K] each."""
    w, mu, sg = (np.asarray(a) for a in (w, mu, sg))
    if n_seeds < 1 or w.shape[-1] % n_seeds:
        raise ValueError(f"{w.shape[-1]} mixture components cannot be split over {n_seeds} networks")
    k = w.shape[-1] // n_seeds
    return [(w[..., s * k:(s + 1) * k], mu[..., s * k:(s + 1) * k], sg[..., s * k:(s + 1) * k]) for s in range(n_seeds)]


def score_seeds(pred_dir: Path, *, label: str) -> tuple[pd.DataFrame, list]:
    """Per-seed rule on the sealed files: in every cell, target (≥ the label floor) and stratum ``all``, each frozen
    network's point estimate MdSA(seed) − MdSA(comparator) on exactly the rows of the confirmatory paired comparison
    (claim-common rows on which the comparator is finite). Returns (table, declared skips). No bootstrap."""
    rows, skips = [], []
    cells = json.loads((pred_dir / "cells.json").read_text())
    sf = pred_dir / "seeds.json"
    if not sf.is_file():
        return pd.DataFrame(rows), [{"kind": "per_seed_not_sealed", "cell": "all_cells",
                                     "reason": "no seeds.json beside the sealed predictions"}]
    seeds = json.loads(sf.read_text())
    for cell_name in cells:
        P = pd.read_parquet(pred_dir / f"cell_{cell_name}.parquet")
        for t in D.TARGETS:
            y = P[f"y|{t}"].to_numpy(float)
            if np.isfinite(y).sum() < LABEL_FLOOR:
                continue                                  # declared once by score_sealed (target_below_label_floor)
            preds = {(label if m == SATWQ else m): P[c].to_numpy(float) for c in P.columns
                     if c.startswith(f"pred|{t}|") for m in [c.split("|", 2)[2]]}
            claim = _claim_models(preds, label)
            common = np.isfinite(y)
            for c in claim:
                common &= np.isfinite(preds[c])
            for comp in [c for c in claim if c not in (label, f"{SATWQ}_mixture_median")]:
                m = common & np.isfinite(preds[comp])
                for s in range(int(seeds["n_seeds"])):
                    col = f"seed|{t}|{s}|pred"
                    base = {"cell": cell_name, "target": t, "stratum": "all", "comparator": comp, "seed": s,
                            "checkpoint": Path(seeds["checkpoints"][s]).parent.name}
                    if col not in P:
                        skips.append({**base, "kind": "per_seed_not_sealed", "reason": f"column {col} not sealed"})
                        continue
                    ps = P[col].to_numpy(float)
                    ms = m & np.isfinite(ps)
                    if int(ms.sum()) < E.MIN_COMMON_ROWS:
                        skips.append({**base, "kind": "seed_below_floor", "n_rows": int(ms.sum()),
                                      "reason": f"fewer than {E.MIN_COMMON_ROWS} common rows"})
                        continue
                    a = E.mdsa_log10(ps[ms] - y[ms])
                    b = E.mdsa_log10(preds[comp][ms] - y[ms])
                    rows.append({**base, "n": int(ms.sum()), "n_confirmatory_rows": int(m.sum()),
                                 "mdsa_seed": a, "mdsa_comparator": b, "diff": a - b, "better": bool(a - b < 0)})
    return pd.DataFrame(rows), skips


def seed_summary(seed_tab: pd.DataFrame) -> pd.DataFrame:
    """all_seeds_better per (cell, target, comparator): every sealed network beats the comparator (point estimate)
    and at least 3 networks were scored (protocol §1 H1)."""
    if seed_tab is None or not len(seed_tab):
        return pd.DataFrame(columns=["cell", "target", "comparator", "n_seeds", "n_seeds_better", "all_seeds_better"])
    g = seed_tab.groupby(["cell", "target", "comparator"])
    out = g.agg(n_seeds=("seed", "nunique"), n_seeds_better=("better", "sum")).reset_index()
    out["n_seeds_better"] = out.n_seeds_better.astype(int)
    out["all_seeds_better"] = (out.n_seeds_better == out.n_seeds) & (out.n_seeds >= 3)
    return out


def _claim_models(preds: dict, label: str) -> list:
    """The models whose finiteness defines the common rows of a claim comparison: the arm, its mixture median and
    the freeze's comparator families, which are sealed as ``family[model]``. A descriptive comparator such as
    ``mdn_official`` carries no bracket and never removes a row from a claim comparison (lead ruling 2026-11-13;
    on an empty intersection ``paired_mdsa`` used to return p = 0.0)."""
    return [k for k in preds if k == label or k.endswith("_mixture_median") or "[" in k]


# =========================================================================== stage 2: scoring (sealed files only)
def score_sealed(pred_dir: Path, *, n_boot: int, events_art, label: str, conformal=None):
    from sentinel.eval import events as EV
    from sentinel.eval import metrics as M
    from sentinel.events import orbit as EO

    trk = json.loads((paths.REPO_ROOT / "docs" / "preregistration" / "orbit_track_u.json").read_text())["track_E"]
    cells = json.loads((pred_dir / "cells.json").read_text())
    ev_status = json.loads((pred_dir / "events_status.json").read_text())
    rows, pairs, evrows, evpairs, stratum_skips = [], [], [], [], []
    for cell_name in cells:
        P = pd.read_parquet(pred_dir / f"cell_{cell_name}.parquet")
        blocks, wb = P.block.to_numpy(), P.waterbody.to_numpy()
        for t in D.TARGETS:
            y = P[f"y|{t}"].to_numpy(float)
            if np.isfinite(y).sum() < LABEL_FLOOR:      # re-review F-2: a declared skip, never a silent omission
                stratum_skips.append({"kind": "target_below_label_floor", "cell": cell_name, "target": t,
                                      "stratum": "all", "n_labelled": int(np.isfinite(y).sum()),
                                      "reason": f"fewer than {LABEL_FLOOR} labelled rows"})
                continue
            preds = {(label if m == SATWQ else m): P[c].to_numpy(float) for c in P.columns
                     if c.startswith(f"pred|{t}|") for m in [c.split("|", 2)[2]]}
            strata = {"all": (np.ones(len(P), bool), y), "isolated_gt10km": (P.dist_train_km.to_numpy() > 10, y),
                      # §11.4 a-priori small-lake stratum (area only); complement reported for context
                      "smalllake_lt1km2": (P.lake_area_km2.to_numpy() < SMALL_LAKE_KM2, y),
                      "lake_ge1km2": (P.lake_area_km2.to_numpy() >= SMALL_LAKE_KM2, y)}
            if t == "chla":
                for thr in list(trk["thresholds_ugL_fixed"]) + [trk["threshold_fit_p95_ugL"]]:
                    strata[f"trackE_chla_ge{thr:g}"] = (y >= np.log10(thr), y)
            if t == "turbidity":
                cls = P.turbidity_unit_class.to_numpy()
                for u in ("NTU", "unspecified"):
                    strata[f"unit={u}"] = (cls == u, y)
                for col, sname in (("turbidity_fnu", "unit=FNU"), ("turbidity_all_units", "pooled_all_units")):
                    if f"y|{col}" in P:
                        strata[sname] = (np.ones(len(P), bool), P[f"y|{col}"].to_numpy(float))
            for sname, (sm, ys) in strata.items():
                yy = np.where(sm, ys, np.nan)
                if np.isfinite(yy).sum() < LABEL_FLOOR:   # re-review F-2: declared, with its count of labelled rows
                    if sname != "all":
                        stratum_skips.append({"kind": "stratum_below_label_floor", "cell": cell_name, "target": t,
                                              "stratum": sname, "n_labelled": int(np.isfinite(yy).sum()),
                                              "reason": f"fewer than {LABEL_FLOOR} labelled rows"})
                    continue
                claim = _claim_models(preds, label)
                try:
                    tab, ok = E.score_models(yy, preds, blocks, compare=claim, n_boot=n_boot)
                except E.ScoreFloorError as e:      # R-08: contain a thin stratum to itself, never end the look
                    stratum_skips.append({"kind": "stratum_below_floor", "cell": cell_name, "target": t,
                                          "stratum": sname, "n_labelled": int(np.isfinite(yy).sum()),
                                          "reason": str(e)})
                    print(f"[score] {cell_name}/{t}/{sname}: declared skip — {e}", flush=True)
                    continue
                _add_intervals(tab, P, t, yy, ok, blocks, label, n_boot, conformal)
                for k, v in (("stratum", sname), ("cell", cell_name), ("target", t)):
                    tab.insert(0, k, v)
                rows.append(tab)
                for comp in [k for k in preds if k not in (label, f"{SATWQ}_mixture_median")]:
                    m = ok & np.isfinite(preds[comp])          # a comparator is paired on the rows it can predict
                    base = {"cell": cell_name, "target": t, "stratum": sname, "comparator": comp,
                            "claim_comparator": comp in claim}
                    if int(m.sum()) < E.MIN_COMMON_ROWS:       # a declared skip, never a number from no rows
                        pairs.append({**base, "diff": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                                      "p_value": np.nan, "n": int(m.sum()), "n_clusters": 0,
                                      "n_input": int(ok.sum()), "n_dropped_nonfinite": int(ok.sum() - m.sum()),
                                      "skipped": f"below the common-row floor ({int(m.sum())} < "
                                                 f"{E.MIN_COMMON_ROWS})"})
                        continue
                    r = E.paired_mdsa(yy[m], preds[label][m], preds[comp][m], blocks[m], n_boot=n_boot)
                    pairs.append({**base, **r, "skipped": None})
        # ---- event track (§12): an error is recorded as "not run", never raised (the look is not burnt)
        if events_art is None or ev_status.get(cell_name) != "run":
            continue
        n_ev0, n_evp0, n_sk0 = len(evrows), len(evpairs), len(stratum_skips)
        try:
            _score_events(P, cell_name, blocks, wb, events_art, n_boot, evrows, evpairs, stratum_skips)
        except Exception as e:  # noqa: BLE001
            del evrows[n_ev0:], evpairs[n_evp0:], stratum_skips[n_sk0:]
            ev_status[cell_name] = f"not run (scoring): {type(e).__name__}: {str(e)[:300]}"
    if not rows:          # every stratum skipped: still a declared record, never an empty silence
        print("[score] no stratum produced a scorable table; all are recorded as declared skips", flush=True)
    res, pr = (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()), pd.DataFrame(pairs)
    # §11.4: small-lake family = 4 targets x 3 H1 comparators, Holm within each cell (secondary family)
    pr["holm_p_smalllake"] = np.nan
    if len(pr):
        fam = (pr.stratum == "smalllake_lt1km2") & pr.comparator.str.split("[").str[0].isin(H1_FAMILIES)
        for cell in pr.cell.unique():
            m = fam & (pr.cell == cell) & pr.p_value.notna()
            if m.any():
                pr.loc[m, "holm_p_smalllake"] = holm(pr.loc[m, "p_value"].to_numpy())
    return res, pr, pd.DataFrame(evrows), pd.DataFrame(evpairs), ev_status, stratum_skips


def _add_intervals(tab, P, t, yy, ok, blocks, label, n_boot, conformal=None):
    """Empirical coverage (role-block CI) and mean log10 width of the central 68% / 95% predictive intervals, for the
    SatWQ-Net mixture (also when the point is the declared +GBM blend) and MDN_B (protocol §5 'Intervals'); raw and,
    when the frozen §5b artifact has an offset for (model, target), split-conformal (``*_conf``)."""
    from sentinel.models.orbit import conformal as CF

    for sfx in ("", "_conf"):
        for lvl in ("68", "95"):
            for c in (f"cov{lvl}{sfx}", f"cov{lvl}{sfx}_ci_low", f"cov{lvl}{sfx}_ci_high", f"width{lvl}{sfx}_log10"):
                tab[c] = np.nan
    srcs = {label: SATWQ} | {m: m for m in tab.model if m.startswith("mdn_b[")}
    for model, key in srcs.items():
        cols = {q: f"q|{t}|{key}|{q:g}" for q in INTERVAL_QS}
        if not all(c in P for c in cols.values()) or model not in set(tab.model):
            continue
        Q = {q: P[c].to_numpy(float)[ok] for q, c in cols.items()}
        y, g = yy[ok], blocks[ok]
        i = tab.index[tab.model == model][0]
        ivs = {"": {lvl: (Q[lo], Q[hi]) for lvl, (lo, hi) in CF.LEVELS.items()}}
        if conformal is not None:
            ck = "SENTINEL" if key == SATWQ else "mdn_b"
            off = conformal["offsets"].get(ck, {}).get(t)
            if off and (ck == "SENTINEL" or f"mdn_b[{conformal['mdn_models'].get(t)}]" == key):
                ivs["_conf"] = CF.apply(Q, off)
        cov = lambda a, b, c: float(np.mean((a >= b) & (a <= c)))   # noqa: E731
        for sfx, iv in ivs.items():
            for lvl, (L, H) in iv.items():
                tab.loc[i, f"cov{lvl}{sfx}"] = cov(y, L, H)
                tab.loc[i, [f"cov{lvl}{sfx}_ci_low", f"cov{lvl}{sfx}_ci_high"]] = E.cluster_ci(cov, (y, L, H), g, n_boot)
                tab.loc[i, f"width{lvl}{sfx}_log10"] = float(np.mean(H - L))


def _score_events(P, cell_name, blocks, wb, events_art, n_boot, evrows, evpairs, skips=None):
    from sentinel.eval import events as EV
    from sentinel.eval import metrics as M
    from sentinel.events import orbit as EO

    skips = [] if skips is None else skips
    ychl = P["ylin|chla"].to_numpy(float)
    for code in EO.E4A_CODES:
        y = EO.labels(ychl, code)
        m = np.isfinite(y)
        if m.sum() < LABEL_FLOOR:                       # re-review F-2: declared
            skips.append({"kind": "event_below_label_floor", "cell": cell_name, "target": code, "stratum": "event",
                          "n_labelled": int(m.sum()), "reason": f"fewer than {LABEL_FLOOR} labelled rows"})
            continue
        ref = P[f"event|{code}|climatology|cal"].to_numpy(float)[m]
        prev = events_art["by_event"][code]["prevalence_fit"]
        cuts = events_art["by_event"][code]["fpr10_cut"]
        scs = [c.split("|")[2] for c in P.columns if c.startswith(f"event|{code}|") and c.endswith("|cal")]
        for calib in ("cal", "raw"):
            pd_ = P[f"event|{code}|derived|{calib}"].to_numpy(float)[m]
            for sc in scs:
                p = P[f"event|{code}|{sc}|{calib}"].to_numpy(float)[m]
                for unit, g in (("waterbody", wb[m]), ("role_block", blocks[m])):
                    if unit == "role_block" and sc not in ("derived", "direct", "climatology"):
                        continue
                    smx = EV.state_metrics(y[m], p, groups=g, p_ref=ref, n_boot=n_boot)
                    rec = {"cell": cell_name, "event": code, "calib": calib, "score": sc, "unit": unit,
                           "n": smx["n"], "n_pos": smx["n_pos"], "prevalence": smx["prevalence"],
                           "n_groups_pos": smx["n_groups_with_pos"], "power_flag": smx["power_flag"],
                           "ece": smx["ece"], "auroc": M.auroc(y[m], p),
                           "bss_prev": M.brier_skill_score(y[m], p, np.full(m.sum(), prev))}
                    for k in ("auprc", "brier", "bss"):
                        rec.update({k: smx[k]["point"], f"{k}_lo": smx[k]["ci_low"], f"{k}_hi": smx[k]["ci_high"]})
                    if calib == "cal":
                        yy, pp = y[m], p
                        rec["recall_at_frozen_fpr10_cut"] = float((pp[yy == 1] >= cuts[sc]).mean()) if (yy == 1).any() else np.nan
                        rec["fpr_at_frozen_cut"] = float((pp[yy == 0] >= cuts[sc]).mean()) if (yy == 0).any() else np.nan
                    evrows.append(rec)
                    if sc != "derived":
                        cr = EV.compare_routes(y[m], pd_, p, groups=g, n_boot=n_boot)
                        evpairs.append({"cell": cell_name, "event": code, "calib": calib, "comparator": sc,
                                        "unit": unit, "n": cr["n"], "n_pos": cr["n_pos"],
                                        "n_units": int(len(np.unique(g))),
                                        **{f"{k}{s}": cr[k][s2] for k in ("delta_brier", "delta_auprc")
                                           for s, s2 in (("", "diff"), ("_lo", "ci_low"), ("_hi", "ci_high"),
                                                         ("_p", "p_value"))}})
    for code, t in EO.E3_DEFS:
        y = EO.labels(P[f"ylin|{t}"].to_numpy(float), code)
        m = np.isfinite(y)
        if m.sum() < LABEL_FLOOR:   # re-review F-2: E3 gets the same floor; never an n_pos = 0.0 row from no labels
            skips.append({"kind": "event_below_label_floor", "cell": cell_name, "target": code, "stratum": "event",
                          "n_labelled": int(m.sum()), "reason": f"fewer than {LABEL_FLOOR} labelled rows"})
            continue
        p = P[f"event|{code}|derived|raw"].to_numpy(float)
        n_pos = int(np.nansum(y[m]))
        ngp = int(pd.Series(wb[m][y[m] == 1]).nunique())
        rec = {"cell": cell_name, "event": code, "calib": "raw", "score": "derived", "unit": "descriptive",
               "n": int(m.sum()), "n_pos": n_pos, "n_groups_pos": ngp, "power_flag": EV.power_flag(n_pos, ngp)}
        if 0 < n_pos < m.sum():
            rec.update(auprc=M.auprc(y[m], p[m]), auroc=M.auroc(y[m], p[m]), brier=M.brier(y[m], p[m]),
                       prevalence=float(np.mean(y[m])))
        evrows.append(rec)


SKIP_METRIC = "n_skipped_cells"
"""Lead ruling round 3 part 2, E1, as corrected (``docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part2_E1_correction.md``,
sha256 0363bf27…; :data:`E1_RULE_SHA256`).
* A skipped or undefined cell gets NO metric row: no 0.0 and no other number standing in for a score.
* ``registry.log_result`` refuses NaN, so a skip cannot be a NaN row either.
* Each scoring run writes exactly ONE row with metric :data:`SKIP_METRIC`. Its value is the number of skip records;
  its ``extra.skipped_cells`` lists every one with its kind and its reason.
* Every value — event pairs included — is validated as finite, or declared a skip, BEFORE anything is printed or
  written (:func:`plan_registration`), so that one undefined metric can never refuse the look's registration after its
  numbers are known (re-review 2026-12-07, B-1). A row whose value is finite but whose CI (when the metric carries one)
  is not is declared too. ``register`` refuses only on a programming error.

Skip kinds: ``cell_empty`` (R-06), ``event_track_not_run``, ``target_below_label_floor``,
``stratum_below_label_floor``, ``event_below_label_floor`` (F-2), ``stratum_below_floor`` and
``comparison_below_floor`` (R-08 / B-02), ``model_no_scorable_row`` (R-07), ``comparison_undefined``,
``event_comparison_undefined``, ``event_metric_undefined`` and ``ci_undefined`` (B-1). Supersessions recorded in the
ruling file: protocol §9b item 8 ("event_track_run = 0") and R-06's ``cell empty`` row became list entries."""
CI_METRICS = ("mdsa", "cov68", "cov95", "cov68_conf", "cov95_conf")   # descriptive rows that carry a CI by design
EV_CI_METRICS = ("auprc", "brier", "bss")


def _fin(*v) -> bool:
    try:
        return all(x is not None and np.isfinite(float(x)) for x in v)
    except (TypeError, ValueError):
        return False


def _undefined_reason(n, n_pos, n_units=None) -> str:
    n, n_pos = int(n or 0), int(n_pos or 0)
    if n == 0:
        return "no labelled row"
    if n_pos == 0:
        return "no positive in the cell"
    if n_pos == n:
        return "no negative in the cell"
    if n_units is not None and int(n_units) < 2:
        return "fewer than 2 resampling units"
    return "undefined: every bootstrap resample was non-finite"


def skip_records(res, pr, ev_status: dict | None, skipped: dict | None, *, label: str,
                 stratum_skips: list | None = None) -> list[dict]:
    """The skips of one scoring run that are known before any row is planned, in a fixed order (E1)."""
    out: list[dict] = []
    for cell, rec in (skipped or {}).items():       # R-06 empty cells (and, from old callers, "cell:target:stratum")
        kind = "stratum_below_floor" if cell.count(":") == 2 else "cell_empty"
        out.append({"kind": kind, "cell": cell, "n_rows": int(rec.get("n_rows", 0)),
                    "reason": str(rec.get("reason") or "the cell selected no row")})
    for cell, st in (ev_status or {}).items():
        if st != "run":
            out.append({"kind": "event_track_not_run", "cell": cell, "n_rows": None, "reason": str(st)})
    for sk in stratum_skips or []:                   # F-2 label floors and R-08 stratum floors
        out.append({"kind": sk.get("kind", "stratum_below_floor"), "cell": f"{sk['cell']}:{sk['stratum']}",
                    "target": sk["target"], "n_rows": int(sk["n_labelled"]), "reason": str(sk["reason"])})
    if res is not None and len(res):
        for r in res.itertuples():
            if r.mdsa is None or not np.isfinite(r.mdsa):       # R-07: a model with too few rows of its own
                out.append({"kind": "model_no_scorable_row", "cell": f"{r.cell}:{r.stratum}", "target": r.target,
                            "model": r.model, "n_rows": int(r.n),
                            "reason": f"no scorable row for this model in this stratum (n = {int(r.n)})"})
    if pr is not None and len(pr):
        for p in pr.itertuples():
            reason = getattr(p, "skipped", None)
            if reason or p.diff is None or not np.isfinite(p.diff):     # R-08 / B-02: a below-floor comparison
                out.append({"kind": "comparison_below_floor", "cell": f"{p.cell}:{p.stratum}", "target": p.target,
                            "model": label, "comparator": p.comparator, "n_rows": int(p.n),
                            "claim_comparator": bool(getattr(p, "claim_comparator", True)),
                            "reason": str(reason or "no paired comparison was computed"),
                            "floor": int(E.MIN_COMMON_ROWS)})
    return out


def _registrable(kw: dict) -> str | None:
    """Why this row could not be written, or None. Mirrors ``registry.log_result``'s own refusals."""
    v = kw.get("value")
    if v is None or (isinstance(v, float) and v != v) or not np.isfinite(float(v)):
        return f"value {v!r} is not a finite number"
    for k in ("model", "metric", "split"):
        if not kw.get(k):
            return f"{k} is empty"
    for k in ("ci_low", "ci_high"):
        if kw.get(k) is not None and not np.isfinite(float(kw[k])):
            return f"{k} is not finite"
    return None


def plan_registration(res, pr, ev, evp, *, experiment: str, label: str, note: str, version: str, extra: dict,
                      ev_status: dict | None = None, skipped: dict | None = None, stratum_skips: list | None = None,
                      n_boot: int = E.N_BOOT, seed_table: pd.DataFrame | None = None,
                      seed_skips: list | None = None) -> tuple[list[dict], list[dict]]:
    """Every row of one scoring run and every declared skip, built without writing or printing anything.

    A metric whose value — or, for a metric that carries one, whose CI — is not finite becomes a declared skip with
    its reason instead of a row (E1 as corrected; re-review B-1). The ``n_skipped_cells`` row comes first."""
    res = res if res is not None else pd.DataFrame()
    pr = pr if pr is not None else pd.DataFrame()
    ev = ev if ev is not None else pd.DataFrame()
    evp = evp if evp is not None else pd.DataFrame()
    extra = {**extra, "n_boot": int(n_boot), "e1_rule_file": E1_RULE_FILE, "e1_rule_sha256": E1_RULE_SHA256}
    common = dict(workstream=PL.WORKSTREAM, experiment=experiment, data_manifests=[f"orbit_{version}"], extra=extra)
    planned: list[dict] = []
    skips = skip_records(res, pr, ev_status, skipped, label=label, stratum_skips=stratum_skips)
    for sk in seed_skips or []:                      # per-seed rule (R-5): declared, never silent
        skips.append({k: v for k, v in sk.items()})
    B = int(n_boot)

    def add(*, ci_by_design: bool = False, skip_kind: str = "ci_undefined", skip: dict | None = None, **kw):
        """Plan one row, or declare it a skip when its value (or its CI, for a metric that carries one) is not
        finite. Nothing here refuses: a data condition is a declared skip, never an exception."""
        base = {"model": kw.get("model"), "metric": kw.get("metric"), "cell": kw.get("split"),
                "target": kw.get("target"), "n_rows": None if kw.get("n") is None else int(kw["n"])}
        sk = dict(skip or {})
        if not _fin(kw.get("value")):
            skips.append({**base, **sk, "kind": sk.get("kind", "metric_undefined"),
                          "reason": sk.get("reason") or "the value is not finite"})
            return
        if ci_by_design and not _fin(kw.get("ci_low"), kw.get("ci_high")):
            skips.append({**base, **sk, "kind": skip_kind,
                          "reason": sk.get("reason") or "the bootstrap CI is not finite"})
            return
        planned.append(kw)

    for cell, st in (ev_status or {}).items():
        if st == "run":                                     # a not-run event track is a declared skip
            add(model=f"{label}:event_track", metric="event_track_run", value=1.0, split=f"{cell}",
                notes=f"{note}; event track §12 status: {st}", **common)
    for r in res.itertuples():
        if r.mdsa is None or not np.isfinite(r.mdsa):       # R-07: already declared, no metric row
            continue
        add(model=r.model, metric="mdsa", value=float(r.mdsa), split=f"{r.cell}:{r.stratum}", n=int(r.n),
            target=r.target, is_baseline=r.model != label, notes=note, ci_by_design=True,
            ci_low=getattr(r, "mdsa_ci_low", np.nan), ci_high=getattr(r, "mdsa_ci_high", np.nan),
            ci_method=f"role-block cluster bootstrap (B={B})", **common)
        for met in ("sspb", "slope", "rmsle", "cov68", "cov95", "width68_log10", "width95_log10",
                    "cov68_conf", "cov95_conf", "width68_conf_log10", "width95_conf_log10"):
            v = getattr(r, met, np.nan)
            if v is None or not np.isfinite(v):             # an interval metric exists only for interval models
                if met in ("sspb", "slope", "rmsle"):
                    skips.append({"kind": "metric_undefined", "model": r.model, "metric": met,
                                  "cell": f"{r.cell}:{r.stratum}", "target": r.target, "n_rows": int(r.n),
                                  "reason": "not finite on this stratum"})
                continue
            ci = {}
            if met in CI_METRICS:
                ci = dict(ci_by_design=True, ci_low=getattr(r, f"{met}_ci_low", np.nan),
                          ci_high=getattr(r, f"{met}_ci_high", np.nan),
                          ci_method=f"role-block cluster bootstrap (B={B})")
            add(model=r.model, metric=met, value=float(v), split=f"{r.cell}:{r.stratum}", n=int(r.n),
                target=r.target, is_baseline=r.model != label, notes=note, **ci, **common)
    for p in pr.itertuples():
        reason = getattr(p, "skipped", None)
        if reason or p.diff is None or not np.isfinite(p.diff):     # R-08 / B-02: already declared
            continue
        add(model=label, metric=f"mdsa_diff_vs_{p.comparator}", value=float(p.diff), split=f"{p.cell}:{p.stratum}",
            n=int(p.n), ci_low=p.ci_low, ci_high=p.ci_high, target=p.target, ci_by_design=True,
            skip_kind="comparison_undefined", skip={"comparator": p.comparator,
                                                    "reason": "the paired bootstrap CI is not finite"},
            ci_method=f"paired role-block cluster bootstrap (B={B})",
            **{**common, "extra": {**extra, "p_value": p.p_value,
                                   **({"holm_p_smalllake": p.holm_p_smalllake}
                                      if np.isfinite(getattr(p, "holm_p_smalllake", np.nan)) else {})}}, notes=note)
    for r in ev.itertuples():
        desc = r.unit == "descriptive"
        mets = ("n_pos", "auprc", "auroc", "brier") if desc else \
            ("auprc", "brier", "bss", "ece", "auroc", "bss_prev", "n_pos") + \
            (("recall_at_frozen_fpr10_cut",) if r.calib == "cal" else ())
        why = _undefined_reason(r.n, r.n_pos, None)
        ex = {**extra, "power_flag": getattr(r, "power_flag", None),
              "n_groups_pos": None if not _fin(getattr(r, "n_groups_pos", np.nan)) else int(r.n_groups_pos)}
        for met in mets:
            v = getattr(r, met, np.nan)
            ci = {}
            if met in EV_CI_METRICS and not desc:
                ci = dict(ci_by_design=True, ci_low=getattr(r, f"{met}_lo", np.nan),
                          ci_high=getattr(r, f"{met}_hi", np.nan), ci_method=f"{r.unit} cluster bootstrap (B={B})")
            add(model=f"{label}:{r.score}", metric=f"{r.event}_{met}" + ("_vs_clim" if met == "bss" else ""),
                value=v if v is None else float(v), split=f"{r.cell}:{r.calib}:{r.unit}", n=int(r.n),
                target=r.event, is_baseline=r.score not in ("derived", "direct"), notes=f"{note}; event track §12",
                skip={"kind": "event_metric_undefined", "reason": why}, **ci, **{**common, "extra": ex})
    for p in evp.itertuples():
        why = _undefined_reason(p.n, p.n_pos, getattr(p, "n_units", None))
        for met in ("delta_brier", "delta_auprc"):
            add(model=label, metric=f"{p.event}_{met}_derived_vs_{p.comparator}", value=float(getattr(p, met)),
                split=f"{p.cell}:{p.calib}:{p.unit}", n=int(p.n), target=p.event, ci_by_design=True,
                ci_low=getattr(p, f"{met}_lo"), ci_high=getattr(p, f"{met}_hi"),
                skip_kind="event_comparison_undefined",
                skip={"kind": "event_comparison_undefined", "comparator": p.comparator, "reason": why},
                ci_method=f"paired {p.unit} cluster bootstrap (B={B})",
                **{**common, "extra": {**extra, "p_value": getattr(p, f"{met}_p")}}, notes=f"{note}; event track §12")
    st_ = seed_table if seed_table is not None else pd.DataFrame()
    for r in st_.itertuples():                        # R-5: each frozen network vs each claim comparator (no CI)
        add(model=f"{label}:seed{r.seed}", metric=f"mdsa_diff_vs_{r.comparator}", value=float(r.diff),
            split=f"{r.cell}:{r.stratum}", n=int(r.n), target=r.target, is_baseline=False,
            skip={"kind": "seed_metric_undefined", "reason": "the per-seed difference is not finite"},
            notes=f"{note}; per-seed rule (R-5, protocol §1 H1, §15.1(iii)): point estimate, no CI",
            **{**common, "extra": {**extra, "checkpoint": r.checkpoint, "mdsa_seed": float(r.mdsa_seed),
                                   "mdsa_comparator": float(r.mdsa_comparator),
                                   "n_confirmatory_rows": int(r.n_confirmatory_rows), "per_seed_rule": PER_SEED_RULE}})
    for r in seed_summary(st_).itertuples():
        add(model=f"{label}:seeds", metric=f"n_seeds_better_vs_{r.comparator}", value=float(r.n_seeds_better),
            split=f"{r.cell}:all", n=int(r.n_seeds), target=r.target, is_baseline=False,
            notes=f"{note}; per-seed rule (R-5): number of frozen networks whose point estimate beats this claim "
                  "comparator; all_seeds_better in extra",
            **{**common, "extra": {**extra, "all_seeds_better": bool(r.all_seeds_better), "n_seeds": int(r.n_seeds),
                                   "per_seed_rule": PER_SEED_RULE}})
    for kw in planned:                     # CIs that passed the check are plain floats in the registry
        for k in ("ci_low", "ci_high"):
            if kw.get(k) is not None:
                kw[k] = float(kw[k])
        if "p_value" in (kw.get("extra") or {}) and not _fin(kw["extra"]["p_value"]):
            kw["extra"] = {**kw["extra"], "p_value": None}
    kinds: dict[str, int] = {}
    for sk in skips:
        kinds[sk["kind"]] = kinds.get(sk["kind"], 0) + 1
    head = dict(model=f"{label}:skips", metric=SKIP_METRIC, value=float(len(skips)), split="all_cells", n=len(skips),
                is_baseline=False,
                notes=f"{note}; declared skips of this scoring run: {len(skips)} (by kind: {kinds or 'none'}). A "
                      "skipped or undefined cell has no metric row (E1 as corrected, "
                      f"{E1_RULE_FILE} sha256 {E1_RULE_SHA256[:12]}…); each is listed in extra.skipped_cells with its "
                      "reason. The count is of skip records (cells, strata, models, comparisons, event tracks)",
                **{**common, "extra": {**extra, "skipped_cells": skips, "skip_counts_by_kind": kinds,
                                       "rule": "E1 as corrected (no metric row for a skipped or undefined cell, never "
                                               "0.0; one n_skipped_cells row per scoring run; every value validated "
                                               "before anything is shown)"}})
    return [head] + planned, skips


def validate_planned(planned: list[dict]) -> None:
    """Refuse the whole set if any planned row is unwritable. After :func:`plan_registration` this can only be a
    programming error, and it is raised before anything is printed or written."""
    unwritable = [(kw, why) for kw in planned for why in [_registrable(kw)] if why]
    if unwritable:
        kw, why = unwritable[0]
        raise ValueError(f"register: {len(unwritable)} of {len(planned)} rows cannot be written, so nothing was "
                         f"registered; the first is {kw.get('model')}/{kw.get('metric')} on {kw.get('split')}: "
                         f"{why}. An irreversible look is never half-registered.")


def write_registration(planned: list[dict], log_result=None) -> int:
    """Write the validated set with SIGINT, SIGTERM and SIGHUP blocked, so that no signal can leave the look
    half-registered (re-review F-8). A blocked signal is delivered after the last row."""
    import signal

    if log_result is None:
        from sentinel.core.registry import log_result
    sigs = {signal.SIGINT, signal.SIGTERM, signal.SIGHUP}
    old = signal.pthread_sigmask(signal.SIG_BLOCK, sigs)
    try:
        for kw in planned:
            log_result(**kw)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, old)
    return len(planned)


def register(res, pr, ev, evp, *, experiment: str, label: str, note: str, version: str, extra: dict,
             ev_status: dict | None = None, skipped: dict | None = None, stratum_skips: list | None = None,
             n_boot: int = E.N_BOOT, log_result=None, seed_table: pd.DataFrame | None = None,
             seed_skips: list | None = None):
    """Plan, validate, then write every row of one scoring run (B-02, B-1, F-8)."""
    planned, _ = plan_registration(res, pr, ev, evp, experiment=experiment, label=label, note=note, version=version,
                                   extra=extra, ev_status=ev_status, skipped=skipped, stratum_skips=stratum_skips,
                                   n_boot=n_boot, seed_table=seed_table, seed_skips=seed_skips)
    validate_planned(planned)
    return write_registration(planned, log_result)


# =========================================================================== pre-claim checks (re-review F-4, F-5)
def side_table_precheck() -> dict:
    """The wqp_surface side-table checks of ``wqp_surface.load_side`` (meta, file sha256, rule, input fingerprint),
    WITHOUT reading the table (it holds protected samples' values). ``load_side`` repeats them inside the claim, so a
    failure there would burn the look; here it refuses before the claim."""
    from sentinel.models.orbit import wqp_surface as WS

    d = WS.side_dir()
    if not ((d / WS.SIDE_FILE).exists() and (d / WS.META_FILE).exists()):
        raise guard.ProtectedDataError(f"pre-claim: side table {d / WS.SIDE_FILE} or its meta is missing")
    meta = json.loads((d / WS.META_FILE).read_text())
    if WS._sha_file(d / WS.SIDE_FILE) != meta["side_table_sha256"]:
        raise guard.ProtectedDataError("pre-claim: the side table does not match its meta file")
    if meta.get("rule") != WS.RULE or meta.get("sidecars_left_out") != list(WS.SIDECARS):
        raise guard.ProtectedDataError("pre-claim: the side table was built under a different rule")
    now = WS.input_fingerprint([paths.PROCESSED / f for f in meta["input_files"] if (paths.PROCESSED / f).exists()])
    if now != meta["input_files"]:
        bad = sorted(k for k in set(now) | set(meta["input_files"]) if now.get(k) != meta["input_files"].get(k))
        raise guard.ProtectedDataError(f"pre-claim: wqp_discrete (size, mtime) fingerprint differs from the side-table "
                                       f"meta for {bad[:5]} (a touch or copy without -p changes mtime; restore it)")
    return {"side_table_sha256": meta["side_table_sha256"], "n_inputs": len(now)}


def look_point_keys() -> np.ndarray:
    """Point keys (``split.point_key``) of every row ``data.build_table`` will assign: WQP samples with a same-day,
    chip-ok matchup and AquaCorr chip requests with an ok chip. Keys only; no label is read."""
    from sentinel.models.orbit import split as SP

    keys = []
    for name in D.WQP_MATCHUP_SETS:
        d = paths.PROCESSED / name
        if not ((d / "samples.parquet").exists() and (d / "matchups.parquet").exists()):
            continue
        mt = pd.read_parquet(d / "matchups.parquet", columns=["point_key", "win_same_day", "chip_ok"])
        pk = set(mt.point_key[mt.win_same_day.astype(bool) & mt.chip_ok.astype(bool)].astype(str))
        smp = pd.read_parquet(d / "samples.parquet", columns=["point_key", "lat", "lon"]).drop_duplicates()
        smp = smp[smp.point_key.astype(str).isin(pk)]
        keys.append(SP.point_key(smp.lon.to_numpy(float), smp.lat.to_numpy(float)))
    req = pd.read_parquet(paths.PROCESSED / "aquacorr_global" / "s2_chip_requests.parquet",
                          columns=["chip_request_key", "lat", "lon"])
    ok = set(D._index("aquacorr").request_key.astype(str))
    req = req[req.chip_request_key.astype(str).isin(ok)].drop_duplicates(["lat", "lon"])
    keys.append(SP.point_key(req.lon.to_numpy(float), req.lat.to_numpy(float)))
    return np.unique(np.concatenate(keys).astype(str))


def lake_cache_precheck() -> dict:
    """F-5: the HydroLAKES manifest is readable and every point the look assigns is already in the lake-assignment
    cache (content-pinned in the freeze's data_pins), so that no assignment is recomputed or written in the look."""
    from sentinel.models.orbit import split as SP

    cp = SP._lake_cache_path()                       # reads manifests/hydrolakes.json (F-4c)
    if not cp.is_file():
        raise guard.ProtectedDataError(f"pre-claim: lake-assignment cache {cp} is missing")
    cached = pd.read_parquet(cp, columns=["point_key"]).point_key.to_numpy().astype(str)
    need = look_point_keys()
    missing = np.setdiff1d(need, cached)
    if missing.size:
        raise guard.ProtectedDataError(f"pre-claim: {missing.size} look points are not in the lake-assignment cache "
                                       f"{cp.name} (first {list(missing[:3])}); the look would assign and write them")
    return {"cache": cp.name, "n_points_needed": int(need.size), "n_cached": int(cached.size)}


def functional_precheck(*, version: str, ckpts, fitted_paths, events_art, comparators, blend_with,
                        extra_ckpts=(), log=print) -> dict:
    """F-4: every artifact the look will load is loaded once BEFORE the claim — each fitted-baselines pickle, every
    checkpoint (``torch.load``) — and one development row (val cell, never protected) runs through
    :func:`predict_cells` with the look's own artifacts into a temporary directory."""
    import shutil
    import tempfile

    import cloudpickle
    import torch

    fitted = None
    for i, fp in enumerate(fitted_paths):
        f = cloudpickle.loads(Path(fp).read_bytes())["fitted"]
        if i == 0:
            fitted = f
    for c in list(ckpts) + list(extra_ckpts):
        torch.load(c, map_location="cpu", weights_only=False)
    df, pix, _, masks = PL.load_dev(version)
    sel = np.zeros(len(df), bool)
    sel[np.flatnonzero(masks[PL.PRIMARY_CELL])[0]] = True
    tmp = Path(tempfile.mkdtemp(prefix="orbit_precheck_"))
    try:
        predict_cells({"precheck": sel}, df, pix, ckpts=ckpts, fitted=fitted, comparators=comparators,
                      blend_with=blend_with, events_art=events_art, dev_train=df[df.role == "train"], device="cpu",
                      pred_dir=tmp, log=lambda *a: None)
        P = pd.read_parquet(tmp / "cell_precheck.parquet")
        st = json.loads((tmp / "events_status.json").read_text())
        if not np.isfinite(P[f"pred|chla|{SATWQ}"].to_numpy(float)).all():
            raise guard.ProtectedDataError("pre-claim: the one-row development prediction is not finite")
        if events_art is not None and st.get("precheck") != "run":
            raise guard.ProtectedDataError(f"pre-claim: the event track did not run on a development row: {st}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log(f"[pre-claim] artifacts load and predict: {len(fitted_paths)} baseline pickles, "
        f"{len(list(ckpts)) + len(list(extra_ckpts))} checkpoints, 1 development row")
    return {"n_columns": int(P.shape[1]), "events": st.get("precheck")}


def _install_handlers() -> None:
    """F-7: SIGTERM and SIGHUP raise SystemExit (SIGINT raises KeyboardInterrupt by default), installed BEFORE the
    claim, so that any of them after the claim is recorded by ``mark_aborted``."""
    import signal

    def _term(signum, frame):
        raise SystemExit(f"signal {signum}")

    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGHUP, _term)
    signal.signal(signal.SIGINT, signal.default_int_handler)


def main() -> int:
    import signal

    ap = argparse.ArgumentParser()
    ap.add_argument("--look", default="M2/test", choices=list(TL.LOOKS))
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--rescore-from-saved", action="store_true", help="crash recovery: score the sealed predictions")
    ap.add_argument("--dry-run-dev", action="store_true")
    ap.add_argument("--satwq", nargs="*", default=None, help="dry-run only (test: from FREEZE)")
    ap.add_argument("--baselines", default=None, help="dry-run only (test: from FREEZE)")
    ap.add_argument("--comparators-json", default=None, help="dry-run only (test: FREEZE comparators)")
    ap.add_argument("--events-artifact", default=None, help="dry-run only (test: FREEZE events_artifact)")
    ap.add_argument("--conformal-artifact", default=None, help="dry-run only (test: FREEZE conformal_artifact, §5b)")
    ap.add_argument("--blend-with", default=None, help="dry-run only (test: FREEZE blend_with)")
    ap.add_argument("--version", default=D.CACHE_VERSION, help="dry-run only (test: FREEZE data_version)")
    ap.add_argument("--label", default="sentinel_orbit", help="dry-run only: run label")
    ap.add_argument("--register", action="store_true", help="dry-run only: register under orbit_dryrun_<version>")
    ap.add_argument("--n-boot", type=int, default=E.N_BOOT, help=f"dry-run only; the test looks use {E.N_BOOT}")
    ap.add_argument("--gpu", action="store_true", help="lock a GPU via the shared helper (cap 0,1) for inference")
    ap.add_argument("--skip-precheck", action="store_true", help="dry-run only: skip the functional pre-claim check")
    a = ap.parse_args()
    if not a.dry_run_dev and a.n_boot != E.N_BOOT:      # re-review F-18: B of the irreversible look is not a CLI knob
        raise SystemExit(f"--n-boot is fixed to {E.N_BOOT} on the test looks (and on rescoring)")
    if not a.dry_run_dev and a.skip_precheck:
        raise SystemExit("--skip-precheck is for dry runs only")

    label = "SENTINEL"
    df = pix = cells = dev_train = None          # dry run: dev val cell; test: loaded inside the guarded claim
    pre = {}
    if a.dry_run_dev:
        if a.allow_test or a.rescore_from_saved:
            raise SystemExit("--dry-run-dev never takes --allow-test / --rescore-from-saved")
        if a.look != "M2/test":
            raise SystemExit("the dry run covers the M2/test code path (track U has no val cell, §11)")
        root = f"{TL.DRYRUN_ROOT}/{a.label}"
        freeze = {"_sha256": f"dryrun:{a.label}", "_path": None, "data_version": a.version,
                  "scoring_code_sha256": guard.scoring_code_sha256()}
        df, pix, _, masks = PL.load_dev(a.version)
        cells = {"valxval_lake": masks[PL.PRIMARY_CELL]}
        dev_train = df[df.role == "train"]
        ckpts = [paths.RUNS_ROOT / "orbit" / r / "model.pt" for r in a.satwq]
        fitted_path = paths.RUNS_ROOT / "orbit" / a.baselines / "fitted_baselines.pkl"
        comparators = json.loads(Path(a.comparators_json).read_text())
        blend_with = a.blend_with
        ev_path = Path(a.events_artifact) if a.events_artifact else None
        cf_path = Path(a.conformal_artifact) if a.conformal_artifact else None
        experiment, version = f"orbit_dryrun_{a.version}", a.version
        events_art = _check_events_artifact(ev_path)
        conformal = json.loads(Path(cf_path).read_text()) if cf_path else None
        if not a.skip_precheck:
            pre["functional"] = functional_precheck(version=version, ckpts=ckpts, fitted_paths=[fitted_path],
                                                    events_art=events_art, comparators=comparators,
                                                    blend_with=blend_with)
    else:
        freeze = guard.load_freeze()       # ONLY FREEZE_orbit.json (status FROZEN, lead-authorised); never a candidate
        if not a.allow_test:
            raise guard.ProtectedDataError("pass --allow-test to score the frozen test look")
        TL.verify_data_pins(freeze)        # before the claim: a data mismatch never burns the look (incl. lake cache)
        pre["environment"] = guard.verify_environment(freeze)      # F-6: third-party distributions
        root = TL.ROOT
        version = freeze["data_version"]
        experiment = TL.experiment(a.look, version)
        art = freeze if a.look == "M2/test" else freeze["track_u"]
        ckpts = art["satwq_checkpoints"]
        for c in ckpts:
            guard.verify_weights(freeze, Path(c).parent.name, c)
        fitted_path = art["fitted_baselines"]
        guard.verify_weights(freeze, "fitted_baselines" if a.look == "M2/test" else "fitted_baselines_track_u",
                             fitted_path)
        ev_path = Path(art["events_artifact"]) if art.get("events_artifact") else None
        if ev_path is not None:
            guard.verify_weights(freeze, "events_orbit" if a.look == "M2/test" else "events_orbit_track_u", ev_path)
        cf_path = Path(art["conformal_artifact"]) if art.get("conformal_artifact") else None
        if cf_path is not None:
            guard.verify_weights(freeze, "conformal_orbit" if a.look == "M2/test" else "conformal_orbit_track_u", cf_path)
        blend_with = freeze.get("blend_with")
        comparators = freeze["comparators"]
        # every artifact / dependency is verified BEFORE the claim (M7 review; re-review F-4): no failure burns the look
        events_art = _check_events_artifact(ev_path)
        conformal = json.loads(Path(cf_path).read_text()) if cf_path else None
        if a.look == "M2U/test":
            from sentinel.models.orbit import track_u as U

            U.verify_track_file()
        if blend_with and not any(blend_with in str(k) for k in comparators.get("chla", {})):
            raise guard.ProtectedDataError(f"blend_with {blend_with} has no frozen comparator entry")
        if not a.rescore_from_saved:
            other = freeze["track_u"] if a.look == "M2/test" and freeze.get("track_u") else freeze
            pre["side_table"] = side_table_precheck()
            pre["lake_cache"] = lake_cache_precheck()
            pre["functional"] = functional_precheck(
                version=version, ckpts=ckpts, fitted_paths=[fitted_path, other["fitted_baselines"]],
                events_art=events_art, comparators=comparators if a.look == "M2/test" else freeze["comparators"],
                blend_with=blend_with, extra_ckpts=other["satwq_checkpoints"])
    look_dir = TL.look_dir(a.look, root)
    pred_dir = look_dir / "predictions"
    sigs = {signal.SIGINT, signal.SIGTERM, signal.SIGHUP}
    if a.rescore_from_saved:
        TL.require_no_scores(a.look, freeze)       # rescore refused once any scoring row exists
    else:
        _install_handlers()                         # F-7: before the claim
        signal.pthread_sigmask(signal.SIG_BLOCK, sigs)       # the claim is never half-written by a signal
        try:
            TL.claim(a.look, freeze, root=root, register=not a.dry_run_dev)   # refusal + O_EXCL marker + claim row
        except BaseException:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, sigs)
            raise
        try:   # opened immediately after the claim: ANY exception or signal from here to the seal is recorded
            signal.pthread_sigmask(signal.SIG_UNBLOCK, sigs)  # a signal that arrived during the claim lands here
            _predict_and_seal(a, freeze, root, pred_dir, ckpts, fitted_path, comparators, blend_with, events_art,
                              version, df, pix, cells, dev_train)
        except BaseException as e:
            TL.mark_aborted(a.look, freeze, repr(e), root=root, register=not a.dry_run_dev)
            raise
    sealed = TL.check_sealed(a.look, root=root)
    res, pr, ev, evp, ev_status, stratum_skips = score_sealed(sealed, n_boot=a.n_boot, events_art=events_art,
                                                              label=label, conformal=conformal)
    seed_tab, seed_sk = score_seeds(sealed, label=label)          # R-5 per-seed rule, from the sealed files only
    note = ("TEST (single look after freeze)" if not a.dry_run_dev else
            "dry run of orbit_test.py on the val cell (development, not a claim)")
    extra = {"look": a.look, "freeze_sha256": freeze["_sha256"], "dry_run": bool(a.dry_run_dev),
             "device": "cuda" if a.gpu else "cpu", "preclaim": pre}
    skipped_cells = {}
    sf = pred_dir / "cells_skipped.json"
    if sf.is_file():
        skipped_cells = json.loads(sf.read_text())
    # B-1: the complete set is planned and validated BEFORE any CSV is written or any number is printed
    planned, skips = plan_registration(res, pr, ev, evp, experiment=experiment, label=label, note=note,
                                       version=version, extra=extra, ev_status=ev_status, skipped=skipped_cells,
                                       stratum_skips=stratum_skips, n_boot=a.n_boot, seed_table=seed_tab,
                                       seed_skips=seed_sk)
    validate_planned(planned)
    out = paths.ensure(look_dir / "scores")
    for name, tab in (("metrics", res), ("paired", pr), ("event_metrics", ev), ("event_paired", evp),
                      ("per_seed", seed_tab), ("per_seed_summary", seed_summary(seed_tab))):
        tab.to_csv(out / f"{name}.csv", index=False)
    (out / "skips.json").write_text(json.dumps(skips, indent=1, default=str))
    pd.set_option("display.width", 250)
    if len(res) and "stratum" in res:                  # F-14: an all-skipped run prints its skips, never crashes
        print(res[res.stratum == "all"].round(3).to_string(index=False))
    if len(pr) and "stratum" in pr:
        print(pr[pr.stratum == "all"].round(3).to_string(index=False))
    if len(ev) and "event" in ev:
        print(ev[(ev.event == "E4a") & (ev.unit == "waterbody")].round(3).to_string(index=False))
    ss = seed_summary(seed_tab)
    if len(ss):
        print(ss.to_string(index=False))
    print(f"event track status: {ev_status}; declared skips: {len(skips)}")
    if not a.dry_run_dev or a.register:
        lock = TL.acquire_scoring_lock(a.look, root=root)      # F-9: one scorer at a time
        if not a.dry_run_dev:
            TL.require_no_scores(a.look, freeze)
        write_registration(planned)                           # F-8: signals blocked for the whole set
        lock.unlink(missing_ok=True)
    TL.mark_scored(a.look, {"experiment": experiment, "n_metric_rows": int(len(res)), "n_event_rows": int(len(ev)),
                            "n_planned_rows": int(len(planned)), "n_skips": int(len(skips)),
                            "freeze_sha256": freeze["_sha256"]}, root=root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
