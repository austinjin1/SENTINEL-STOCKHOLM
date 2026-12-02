#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Score the M6 SOTA levers (``docs/preregistration/hydromet_sota_protocol.md`` §6–§7).

    python -B scripts/eval/sota_hydromet_score.py inner [--register]          # decision table (inner groups only)
    python -B scripts/eval/sota_hydromet_score.py val --model-set docs/preregistration/<file>.json \
        --model-set-sha256 <sha> [--register]                                 # joint validation step (Step A)

* ``inner``: best-epoch inner MSE (7 M6 targets, the early-stopping criterion) and primary inner MSE (4 endpoints) of
  every lever run and of the reference ``ealstm_ws_v1_s{0,1,2}``; screening winner per lever; the "moves" rule
  (3-seed mean primary inner MSE ≤ reference − 0.006). No val number enters this table.
* ``val`` = **Step A**, the joint validation step of ``docs/preregistration/hydromet_joint_val_lead_ruling_20261112.md``
  (sha256 ``5dd453a5…123c``, registry row ``1d0ecb11990f``). FINAL val-role sites × val block, primary endpoints,
  paired basin-group bootstrap (B = 2,000), every-seed signs. **Descriptive**: the cell was selected on in six earlier
  cycles, so no number of it earns a label or any "state of the art" wording.
  The step is ONE invocation over the lever and arch-v2 prediction directories together (ruling §2: a cell enters only
  if it is finite for every model in the look, so the row set is a function of the model set and a lever-only run is
  not authorised). Every model, its prediction directory and its **input set** come from the lead-written model-set
  JSON file, whose sha256 must be given on the command line; nothing else can add a model to the step. Inputs are not
  identical across models (arch-v2: v2 US input set; levers: v1 inputs + upstream forcings) and every table says so in
  its ``input_set`` columns.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PRIMARY = ("temp_c_mean", "temp_c_7dadm", "do_mgl_mean", "do_mgl_min")
MOVE_THRESHOLD = 0.006
REF_RUNS = ("ealstm_ws_v1_s0/g0_s0", "ealstm_ws_v1_s1/g0_s1", "ealstm_ws_v1_s2/g0_s2")
LEVER_OF = {"C1a": 1, "C1b": 1, "C2a": 2, "C2b": 2, "C12": 12}
LEVER_CONFIGS = {1: ("C1a", "C1b"), 2: ("C2a", "C2b"), 12: ("C12",)}
SNAPSHOT_EXPERIMENT = "hydromet_sota/prereg_snapshot"
SNAPSHOT_DOCS = ("docs/preregistration/hydromet_sota_protocol.md", "docs/preregistration/hydromet_sota_lever_pins.json",
                 "docs/preregistration/hydromet_ea_protocol.md")


def check_snapshot() -> str:
    """Refuse to score unless the latest ``hydromet_sota/prereg_snapshot`` registry row equals the protocol, the pins and
    every lever configuration on disk (lead rule 2026-11-10: a new snapshot row follows any append, before the next
    score). Returns the id of that row. A guard only: it changes no number."""
    from sentinel.core import paths
    from sentinel.core.registry import file_sha256, read_registry

    snaps = [r for r in read_registry() if r.get("experiment") == SNAPSHOT_EXPERIMENT]
    if not snaps:
        raise SystemExit(f"no {SNAPSHOT_EXPERIMENT} row in the registry; refusing to score")
    last = sorted(snaps, key=lambda r: r["timestamp"])[-1]
    want = dict(last.get("extra", {}).get("sha256", {}))
    cfgs = sorted((paths.REPO_ROOT / "configs" / "hydromet_sota").glob("C*.yaml"))
    files = list(SNAPSHOT_DOCS) + [str(p.relative_to(paths.REPO_ROOT)) for p in cfgs]
    have = {x: file_sha256(paths.REPO_ROOT / x) for x in files}
    if have != want:
        diff = sorted(x for x in set(have) | set(want) if have.get(x) != want.get(x))
        raise SystemExit(f"snapshot row {last['id']} does not match the files on disk: {diff}; "
                         "log a new snapshot row before scoring")
    return str(last["id"])


def refuse_if_val_hold(what: str) -> None:
    """Val-cell scoring (§7, descriptive) waits while ``<runs>/hydromet/sota/HOLD_VAL_SCORING`` exists."""
    from sentinel.hydromet_sota import runner as SR

    f = SR.ROOT / "HOLD_VAL_SCORING"
    if f.exists():
        raise SystemExit(f"{what}: on hold ({f}): {f.read_text().strip()}")


MODEL_SET_KEYS = ("name", "prediction_dir", "input_set")
JOINT_RULING = "docs/preregistration/hydromet_joint_val_lead_ruling_20261112.md"


def load_model_set(path, sha256_expected: str, extra_dirs=()) -> tuple[dict, list[Path], str]:
    """The lead-written model set of the joint validation step (ruling §2–§4): the ONLY source of models and
    prediction directories. One JSON entry per model with ``name``, ``prediction_dir`` and ``input_set``; a relative
    directory is read under ``RUNS_ROOT``. Refuses: a missing file; a sha256 other than the one the release message
    states; an entry without a name, a directory or an input set; a duplicate name; a named directory that does not
    exist; and any directory passed on the command line that the file does not name. Returns
    ({name: {"input_set", "dir"}}, directories, sha256)."""
    from sentinel.core import paths
    from sentinel.core.registry import file_sha256

    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"model set {p}: no such file; the lead writes it (see {JOINT_RULING})")
    have = file_sha256(p)
    want = str(sha256_expected or "").strip().lower()
    if have != want:
        raise SystemExit(f"model set {p}: sha256 {have} is not the {want or '(none given)'} of the release message; "
                         "refusing to score")
    body = json.loads(p.read_text())
    entries = body.get("models") if isinstance(body, dict) else body
    if not isinstance(entries, list) or not entries:
        raise SystemExit(f"model set {p}: no 'models' list")
    models: dict = {}
    for e in entries:
        if not isinstance(e, dict):
            raise SystemExit(f"model set {p}: entry {e!r} is not an object")
        missing = [k for k in MODEL_SET_KEYS if not str(e.get(k, "")).strip()]
        if missing:
            raise SystemExit(f"model set {p}: entry {e!r} has no {', '.join(missing)} "
                             "(an input set is required for every model; a blank cell is a hard failure)")
        name = str(e["name"]).strip()
        if name in models:
            raise SystemExit(f"model set {p}: duplicate model name {name!r}")
        d = Path(str(e["prediction_dir"]).strip())
        d = (d if d.is_absolute() else paths.RUNS_ROOT / d).resolve()
        if not d.is_dir():
            raise SystemExit(f"model set {p}: prediction directory of {name!r} does not exist: {d}")
        models[name] = {"input_set": str(e["input_set"]).strip(), "dir": d}
    named = {m["dir"] for m in models.values()}
    for x in extra_dirs or ():
        if Path(x).resolve() not in named:
            raise SystemExit(f"directory {x} is not named in the model set {p}; this step scores only what the "
                             f"lead's model set names ({JOINT_RULING} §2)")
    return models, sorted(named, key=str), have


def input_set_map(models: dict, members: dict) -> dict:
    """Input set per scored model name. A seed ensemble inherits its members' input set; mixed input sets, or an
    ensemble built from members outside the model set, are hard failures (never a blank cell)."""
    iset = {n: m["input_set"] for n, m in models.items()}
    for base, mem in sorted(members.items()):
        if base in iset:
            continue
        have = {iset[x] for x in mem if x in iset}
        if not have:
            continue        # ensemble of unnamed models: dropped with its members
        if len(have) > 1:
            raise SystemExit(f"seed ensemble {base} mixes input sets {sorted(have)}")
        outside = [x for x in mem if x not in iset]
        if outside:
            raise SystemExit(f"seed ensemble {base} has members outside the model set: {sorted(outside)}")
        iset[base] = have.pop()
    return iset


def _best(hist):
    k = int(np.nanargmin([h["inner_val_loss"] for h in hist]))
    bt = hist[k]["inner_val_mse_by_target"]
    prim = float(np.mean([bt[v] for v in PRIMARY]))
    return k, float(hist[k]["inner_val_mse"]), prim, bt


def inner_table() -> pd.DataFrame:
    from sentinel.core import paths
    from sentinel.hydromet_sota import runner as SR

    rows = []
    H = paths.RUNS_ROOT / "hydromet"
    for r in REF_RUNS:
        t = json.loads((H / r / "train_info.json").read_text())
        k, allm, prim, bt = _best(t["history"])
        rows.append({"config": "reference_ealstm_ws", "lever": 0, "seed": int(r[-1]), "best_epoch": k,
                     "epochs": len(t["history"]), "inner_mse_7": allm, "inner_primary_mse": prim,
                     **{f"mse_{v}": bt.get(v) for v in bt}, "run": str(H / r)})
    for d in sorted(SR.ROOT.glob("sota_C*_s*")):
        m = re.fullmatch(r"sota_(C\w+?)_s(\d+)", d.name)
        f = d / "train_info.json"
        if not m or not f.exists():
            continue
        t = json.loads(f.read_text())
        k, allm, prim, bt = _best(t["history"])
        rows.append({"config": m.group(1), "lever": LEVER_OF.get(m.group(1), -1), "seed": int(m.group(2)),
                     "best_epoch": k, "epochs": len(t["history"]), "inner_mse_7": allm, "inner_primary_mse": prim,
                     **{f"mse_{v}": bt.get(v) for v in bt}, "run": str(d)})
    return pd.DataFrame(rows)


def decisions(tab: pd.DataFrame) -> dict:
    ref = tab[tab["config"] == "reference_ealstm_ws"]["inner_primary_mse"]
    out = {"reference_mean": float(ref.mean()), "reference_sd": float(ref.std(ddof=1)), "threshold": MOVE_THRESHOLD,
           "levers": {}}
    for lev, g in tab[tab["lever"] > 0].groupby("lever"):
        s0 = g[g["seed"] == 0].set_index("config")["inner_primary_mse"]
        complete = set(LEVER_CONFIGS.get(int(lev), ())) <= set(s0.index)
        win = s0.idxmin() if (len(s0) and complete) else None   # no winner before every screening run exists
        rec = {"screening_seed0": s0.round(5).to_dict(), "screening_complete": bool(complete), "screening_winner": win}
        if win is not None:
            w = g[g["config"] == win]
            rec["winner_seeds"] = sorted(w["seed"].tolist())
            if len(w) >= 3:
                mean3 = float(w["inner_primary_mse"].mean())
                rec.update({"winner_3seed_mean": mean3, "delta_vs_reference": mean3 - out["reference_mean"],
                            "moves": bool(mean3 - out["reference_mean"] <= -MOVE_THRESHOLD)})
        out["levers"][int(lev)] = rec
    return out


def cmd_inner(a) -> int:
    from sentinel.core.registry import log_result
    from sentinel.hydromet_sota import runner as SR

    snap = check_snapshot()
    print(f"prereg snapshot row {snap} matches the protocol, pins and lever configs on disk")
    tab = inner_table()
    dec = decisions(tab)
    dec["prereg_snapshot_row"] = snap
    # Caveats that must travel with this table are written into it, not left to prose at write-up time.
    dec["bounds"] = {
        "scope": "inner split only (256 reference inner sites x train block); no validation or test number is here",
        "discharge": ("discharge has only ever been an auxiliary target, never an input, so a negative result here is "
                      "established for labels and for architecture within our input set, not for inputs: the oracle "
                      "test has never been run"),
        "label": ("amendment A4: no lever model is or can become a claim candidate this round; every lever "
                  "configuration is secondary in the joint look and earns no label"),
        "comparators": ("report the references-only stack and the G1/G2 reference GBMs wherever an arm's number is "
                        "reported (lead ruling 2026-11-13); scoring against a weaker single baseline is refused")}
    od = SR.run_dir("score_inner_v1")
    tab.to_csv(od / "inner_table.csv", index=False)
    SR.write_json(od / "decisions.json", dec)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(tab[["config", "seed", "best_epoch", "epochs", "inner_mse_7", "inner_primary_mse"]].to_string(index=False))
    print(json.dumps(dec, indent=1))
    if a.register:
        from sentinel.core.registry import read_registry

        done = {(x["model"], x["metric"]) for x in read_registry() if x.get("experiment") == "M6SOTA/inner_v1"}
        for r in tab.itertuples(index=False):
            if r.config == "reference_ealstm_ws" or (f"hydromet_sota_{r.config}_s{r.seed}", "inner_primary_mse") in done:
                continue   # each run is registered once
            for met, val in (("inner_primary_mse", r.inner_primary_mse), ("inner_mse_7targets", r.inner_mse_7)):
                log_result(workstream=SR.WORKSTREAM, experiment="M6SOTA/inner_v1", model=f"hydromet_sota_{r.config}_s{r.seed}",
                           metric=met, value=float(val), split="train-role inner basin groups (256 sites, 20 groups) x train block",
                           n=256, target="primary4" if met == "inner_primary_mse" else "all7", is_baseline=False,
                           extra={"best_epoch": int(r.best_epoch), "epochs": int(r.epochs), "run": r.run,
                                  "reference_mean": dec["reference_mean"], "decision": dec["levers"].get(int(r.lever)),
                                  "prereg_snapshot_row": snap},
                           notes="SOTA lever screening (protocol hydromet_sota_protocol.md §6); inner groups only")
    return 0


def _merge_target_files(pred_dir: Path) -> list[Path]:
    """GBM parity writes one file per target; merge them (in memory) into one prediction dict per model."""
    return sorted(pred_dir.glob("*__val__*.npz"))


def load_preds(data, si, ti, dirs) -> dict:
    from sentinel.models.hydromet import evaluate as E

    preds = {}
    for d in dirs:
        d = Path(d)
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*__val.npz")) + _merge_target_files(d):
            pf = E.load_predictions(f)
            if pf["header"].get("split_sha256") != data.split.sha256() or pf["header"].get("smoke"):
                raise ValueError(f"{f}: wrong split or smoke")
            name = pf["header"]["model"]
            al = E.align_predictions(pf, data, si, ti)
            preds.setdefault(name, {}).update({v: x for v, x in al.items() if v in PRIMARY})
    return preds


def cmd_val(a) -> int:
    import time

    from sentinel.core.registry import log_result
    from sentinel.hydromet_sota import runner as SR
    from sentinel.hydromet_sota.data import load_val_cell
    from sentinel.models.hydromet import evaluate as E
    from sentinel.models.hydromet.pipeline import seed_ensembles

    refuse_if_val_hold("val scoring")
    snap = check_snapshot()
    print(f"prereg snapshot row {snap} matches the protocol, pins and lever configs on disk")
    models, dirs, ms_sha = load_model_set(a.model_set, a.model_set_sha256, a.dirs)
    print(f"model set {Path(a.model_set).name} sha256 {ms_sha}: {len(models)} models in {len(dirs)} directories "
          f"(input sets: {sorted({m['input_set'] for m in models.values()})})")
    t0 = time.time()
    od = SR.run_dir(a.out)
    log = print
    data = load_val_cell(log=log)
    si = data.site_idx(["val"])
    ti = np.flatnonzero(data.block_mask("val"))
    preds = load_preds(data, si, ti, dirs)
    ens, members = seed_ensembles(preds)
    preds.update(ens)
    iset = input_set_map(models, members)
    not_in_set = sorted(n for n in preds if n not in iset)
    if not_in_set:
        print(f"found in the named directories but NOT in the model set, so not scored: {not_in_set}")
    preds = {n: p for n, p in preds.items() if n in iset}
    if not preds:
        raise SystemExit("no model of the model set has predictions in the named directories")
    iset = {n: s for n, s in iset.items() if n in preds}
    cfgs = sorted({m.group(1) for n in preds if (m := re.fullmatch(r"sota_(C[A-Za-z0-9]+)", n))})
    print(f"scored models: {len(preds)}; lever configurations with a seed ensemble: {cfgs or 'none'}")
    site_df, rows = E.site_metrics(data, preds, si, ti, "val", min_days=60, targets=PRIMARY)
    site_df["input_set"] = site_df["model"].map(iset)
    site_df.to_parquet(od / "site_metrics_val.parquet", index=False)
    SR.write_json(od / "rows_val.json", rows)
    summ = E.summarize(site_df, n_boot=a.n_boot, metrics=("kge", "rmse"))
    if len(summ):
        summ.insert(1, "input_set", summ["model"].map(iset))
    summ.to_csv(od / "summary_val.csv", index=False)
    phys_ref = {"temp_c_mean": "air2stream_regional_ws", "temp_c_7dadm": "air2stream_regional_ws",
                "do_mgl_mean": "dosat_ratio[air2stream_regional]_ws", "do_mgl_min": "dosat_ratio[air2stream_regional]_ws"}
    out = []
    for c in cfgs:
        lev = f"sota_{c}"
        if lev not in preds:
            log(f"{c}: no seed ensemble yet (members {members.get(lev)})")
            continue
        seeds = {lev: members.get(lev, [])}
        for v in PRIMARY:
            phys_members = [n for n in preds if n.startswith(f"sota_phys_{c}_") and v in preds[n]]
            comps = {
                "own_gbm_bag": f"sota_gbm_{c}_bag",
                "own_physics": (f"sota_phys_{c}_air2stream_regional_ws" if v.startswith("temp")
                                else f"sota_phys_{c}_dosat_ratio[air2stream_regional]_ws"),
                "reference_ealstm_ws": "ealstm_ws",
                "frozen_gbm_ws_bag": "forcing_gbm_ws_bag",
                "frozen_gbm_bag": "forcing_gbm_bag",
                "frozen_physics_ws": phys_ref[v],
            }
            if any("air2stream_q" in n for n in phys_members):
                comps["own_physics_q"] = (f"sota_phys_{c}_air2stream_q_regional_ws" if v.startswith("temp")
                                          else f"sota_phys_{c}_dosat_ratio[air2stream_q_regional]_ws")
            # every other model of the lead's model set (the arch-v2 arms among them): the §2.2 co-scoring condition
            # needs this configuration's point estimate against each of them on the same rows.
            already = set(comps.values()) | {lev} | set(members.get(lev, []))
            for other in sorted(preds):
                if other not in already and v in preds[other]:
                    comps[f"joint:{other}"] = other
            for label, ref in comps.items():
                if ref not in preds or v not in preds[ref]:
                    continue
                res, j = E._paired(site_df, lev, ref, v, "kge", a.n_boot, 0, groups=True)
                if res is None:
                    continue
                sd = []
                for sm in seeds[lev]:
                    r2, j2 = E._paired(site_df, sm, ref, v, "kge", 10, 0, groups=False)
                    sd.append(float(j2["a"].median() - j2["b"].median()) if len(j2) else np.nan)
                out.append({"config": c, "var": v, "vs": label, "comparator": ref, "n_sites": len(j),
                            "n_groups": int(j["basin_group"].nunique()), "kge_model": float(j["a"].median()),
                            "kge_comparator": float(j["b"].median()), "diff": res["diff"], "ci_low": res["ci_low"],
                            "ci_high": res["ci_high"], "p_value": res["p_value"], "seed_diffs": sd,
                            "every_seed_positive": bool(sd) and all(np.isfinite(sd)) and min(sd) > 0,
                            "input_set": iset[lev], "comparator_input_set": iset[ref],
                            "same_inputs": iset[lev] == iset[ref]})
            # the GBM's own gain from the same lever data
            for lab, a_, b_ in (("gbm_gain_from_lever_data", f"sota_gbm_{c}_bag", "forcing_gbm_ws_bag"),):
                if a_ in preds and b_ in preds:
                    res, j = E._paired(site_df, a_, b_, v, "kge", a.n_boot, 0, groups=True)
                    if res is not None:
                        out.append({"config": c, "var": v, "vs": lab, "comparator": b_, "n_sites": len(j),
                                    "n_groups": int(j["basin_group"].nunique()), "kge_model": float(j["a"].median()),
                                    "kge_comparator": float(j["b"].median()), "diff": res["diff"],
                                    "ci_low": res["ci_low"], "ci_high": res["ci_high"], "p_value": res["p_value"],
                                    "seed_diffs": [], "every_seed_positive": None, "model": a_,
                                    "input_set": iset.get(a_), "comparator_input_set": iset.get(b_),
                                    "same_inputs": iset.get(a_) == iset.get(b_)})
    res_df = pd.DataFrame(out)
    res_df.to_csv(od / "parity_val.csv", index=False)
    with pd.option_context("display.width", 260, "display.max_columns", 24, "display.max_rows", 400):
        if len(res_df):
            print(res_df[["config", "input_set", "var", "vs", "comparator_input_set", "same_inputs", "n_sites",
                          "n_groups", "kge_model", "kge_comparator", "diff", "ci_low", "ci_high",
                          "every_seed_positive"]].round(4).to_string(index=False))
    wall_s = time.time() - t0
    SR.write_json(od / "model_set_used.json", {
        "ruling": JOINT_RULING, "model_set": str(Path(a.model_set)), "model_set_sha256": ms_sha,
        "prereg_snapshot_row": snap, "n_models_in_set": len(models), "n_models_scored": len(preds),
        "models": {n: {"input_set": iset[n], "dir": str(models[n]["dir"]) if n in models else "seed ensemble"}
                   for n in sorted(preds)},
        "seed_ensemble_members": {k: v for k, v in sorted(members.items()) if k in preds},
        "found_but_not_in_model_set": not_in_set, "lever_configs": cfgs, "n_boot": a.n_boot,
        "wall_time_s": round(wall_s, 1), "wall_time_min": round(wall_s / 60.0, 1),
        "descriptive": "validation cell selected on in six earlier cycles; no label, no SOTA wording",
        "inputs_not_identical": "models in this look do not see the same inputs; see the input_set columns"})
    print(f"measured wall time {wall_s / 60.0:.1f} min (the 25-45 min figure of the procedure document was an estimate)")
    if a.register and len(res_df):
        for r in res_df.to_dict("records"):
            model = r.get("model") or f"hydromet_sota_{r['config']}"
            log_result(workstream=SR.WORKSTREAM, experiment="M6SOTA/val_v1", model=model,
                       metric=f"diff_median_site_kge_vs_{r['vs']}", value=float(r["diff"]), n=int(r["n_sites"]),
                       ci_low=float(r["ci_low"]), ci_high=float(r["ci_high"]), target=r["var"], is_baseline=False,
                       ci_method="paired percentile bootstrap resampling basin groups (B=%d); descriptive" % a.n_boot,
                       split="val-role sites x val block (FINAL split; descriptive, protocol hydromet_sota §7)",
                       extra={"comparator": r["comparator"], "kge_model": r["kge_model"], "kge_comparator": r["kge_comparator"],
                              "n_groups": r["n_groups"], "p_value": r["p_value"], "seed_diffs": r["seed_diffs"],
                              "every_seed_positive": r["every_seed_positive"], "input_set": r["input_set"],
                              "comparator_input_set": r["comparator_input_set"], "same_inputs": r["same_inputs"],
                              "model_set_sha256": ms_sha, "prereg_snapshot_row": snap,
                              "wall_time_min": round(wall_s / 60.0, 1)},
                       notes="M6 SOTA lever val parity, joint validation step (descriptive; val cell used in 6 earlier "
                             "selection cycles; compared models do not see the same inputs)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inner")
    p.add_argument("--register", action="store_true")
    p = sub.add_parser("val")
    p.add_argument("--model-set", required=True,
                   help="lead-written model-set JSON under docs/preregistration/ (the only source of models and "
                        "prediction directories for this step)")
    p.add_argument("--model-set-sha256", required=True, help="the sha256 the lead's release message states")
    p.add_argument("--dirs", nargs="*", default=[],
                   help="extra prediction directories; each must be named in the model set, or the step refuses")
    p.add_argument("--out", default="score_val_v1")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--register", action="store_true")
    a = ap.parse_args()
    return cmd_inner(a) if a.cmd == "inner" else cmd_val(a)


if __name__ == "__main__":
    sys.exit(main())
