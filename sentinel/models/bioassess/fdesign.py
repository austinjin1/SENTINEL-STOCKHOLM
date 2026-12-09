# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M5-F French development design (protocol §3, §4, §6, §9.1; amendment §8; the frozen split file of G4).

Two forms, built by the same code:

* **Inputs design** (`build_inputs`). The French unlocked rows (`ffrance.build("dev")`) stacked with the UK allowed rows
  (`fdata.load_uk_allowed`). Every French label is missing. It needs no gate beyond the M5-F stamp, because it reads no
  chemistry value. It serves **F-Z only**: F-Z trains on UK allowed rows (`ftrack.training_ids`), so its fits and its
  predictions for French rows need no French label. The French rows keep their fold group (G1–G8).
* **Labelled design** (`build_dev`). The inputs design plus, after the lead's G4 row:
  - the French labels of §6.3 (rules 1–11, `flabels`), from `extract_locked(chemistry="full")`;
  - the region unit of every French row after the §4 merges of the split file (e.g. `G1+G2`). The unit becomes the
    row's `fold` and `region`, so the `ftrack` pools score and exclude whole units, and `r2_anomaly` groups by unit
    (§4: "Region ... is the fold unit after merges").

Pairing is by the same SANDRE station code, as G3 decided. `split_units` refuses a split file that records another
pairing, as the split builder does. Nothing here fits a model.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.core import paths
from sentinel.models.bioassess import fdata as FD
from sentinel.models.bioassess import fdev as FV
from sentinel.models.bioassess import ffrance as FR
from sentinel.models.bioassess import flabels as FL
from sentinel.models.bioassess import ftrack as F

FDEV_DIR = paths.RUNS_ROOT / "bioassess" / "f_track" / "fdev_r3"
# G3 / split-file target names -> `fdata.TARGETS` names
SHORT = {"ph": "ph", "log10_cond": "log10_cond25_us_cm", "log10_chloride": "log10_chloride_mg_l",
         "log10_no3n": "log10_no3n_mg_l", "log10_nh4n": "log10_nh4n_mg_l", "log10_po4p": "log10_po4p_mg_l",
         "log10_tp": "log10_tp_mg_l", "log10_ss": "log10_ss_mg_l", "do_sat": "do_sat_pct",
         "log10_bod5": "log10_bod5_mg_l"}
WINDOW_SUFFIX = {"F-A": "pm30d", "F-Z": "pm30d", "F-T": "p365"}


def target_column(track: str, short: str) -> str:
    """The `fdata.Y_COLUMNS` column of a split-file target in the track's window."""
    col = f"{SHORT[short]}__{WINDOW_SUFFIX[track]}"
    if col not in FD.Y_COLUMNS:
        raise KeyError(col)
    return col


def split_units(split_file: Path | None = None) -> dict:
    """From the frozen split file (G4): fold group -> region unit, the unit order (index k of the mirror rule, §9.1),
    and each track's final targets as `fdata.Y_COLUMNS` names."""
    f = Path(split_file) if split_file is not None else paths.REPO_ROOT / F.SPLIT_FILE
    doc = json.loads(f.read_text())
    if "same SANDRE station" not in str(doc.get("pairing", "")):
        raise ValueError("the split file's pairing is not the same-station rule; the fallback is not implemented")
    units = list(doc["units"])
    unit = {g: u for u in units for g in u.split("+")}
    missing = sorted(set(F.FOLDS) - set(unit))
    if missing:
        raise ValueError(f"the split file's units do not cover the fold groups {missing}")
    targets = {k: [target_column(k, t) for t in v] for k, v in doc["final_targets"].items()}
    return {"unit": unit, "units": units, "k_of": {u: k for k, u in enumerate(units)}, "final_targets": targets,
            "n_region_units": int(doc["n_region_units"])}


INDEX_RECORD_COLS = ["code_indice", "code_station_hydrobio", "date_prelevement", "resultat_indice", "code_support"]


def delivered_indices(S: pd.DataFrame, records: pd.DataFrame | None = None) -> pd.DataFrame:
    """The national indices delivered with each French row's invertebrate operation and with its attached diatom
    operation (protocol §8 item 5; comparator table §5 and its addendum_11 line): columns `fdev.DELIVERED_COLS`, NaN
    where not delivered. Several results for one station, date, support and index (several operations): their mean.
    ``records`` defaults to the unlocked `indices` table (inputs, dated <= 2021; no chemistry)."""
    if records is None:
        files = sorted((F.unlocked_dir() / "indices_unlocked").glob("*.parquet"))
        records = pd.concat([pd.read_parquet(f, columns=INDEX_RECORD_COLS) for f in files]) if files else \
            pd.DataFrame(columns=INDEX_RECORD_COLS)
    t = records.astype(str)
    sup = t["code_support"].str.strip()
    key = "fr:" + t["code_station_hydrobio"].str.strip() + ":" + t["date_prelevement"].str.slice(0, 10) + ":" + sup
    v = pd.DataFrame({"key": key, "code": t["code_indice"].str.strip(),
                      "value": pd.to_numeric(records["resultat_indice"], errors="coerce").to_numpy(float)})
    out = pd.DataFrame(index=S.index)
    for m, kcol, sup_code in (("invertebrate", "inv_key", FR.SUPPORT["invertebrate"]),
                              ("diatom", "diatom_key", FR.SUPPORT["diatom"])):
        codes = FV.DELIVERED_CODES[m]
        w = v[(sup == sup_code).to_numpy() & v["code"].isin(codes).to_numpy() & np.isfinite(v["value"]).to_numpy()]
        piv = w.groupby(["key", "code"])["value"].mean().unstack("code").reindex(columns=list(codes))
        k = S[kcol].astype(object).where(S[kcol].notna(), "").astype(str)
        vals = piv.reindex(k.to_numpy())
        for c in codes:
            out[f"didx_{c}"] = vals[c].to_numpy(float)
    return out[list(FV.DELIVERED_COLS)]


# The F-Z comparators' "UK + NRSA" pool option (protocol §8 parity table; lead ruling of 2026-12-08): NRSA
# development-cycle visits, labelled for the F-Z targets NRSA measures, in the F-Z label units. One visit = one analysis
# on the sampling day, so its ±30-day median is that value; NRSA has no prior-365-day series and no orthophosphate.
NRSA_TARGETS = {"ph__pm30d": ("ph_lab_su", None, None),
                "log10_cond25_us_cm__pm30d": ("cond_us_cm", "log10", 1.0),
                "log10_chloride_mg_l__pm30d": ("chloride_mg_l", "log10", 0.01),
                "log10_no3n_mg_l__pm30d": ("no3_n_mg_l", "log10", 0.01),
                "log10_nh4n_mg_l__pm30d": ("nh4_n_mg_l", "log10", 0.001)}
# NRSA non-detects (review A4; addendum_17): M5's own NRSA label rule (`data.target_frame`) - a censored result takes
# the visit's detection limit (`chemistry_long.detection_limit_canonical`, the smallest), then the floor. The value
# columns of `chemistry_wide` leave non-detects missing, so they are filled from `chemistry_long`.
NRSA_ANALYTE = {"ph_lab_su": "ph_lab", "cond_us_cm": "cond", "chloride_mg_l": "chloride", "no3_n_mg_l": "no3_n",
                "nh4_n_mg_l": "nh4_n"}


def nrsa_rows(nrsa=None, chemistry: pd.DataFrame | None = None, dates: pd.Series | None = None,
              genus_families: set | None = None, chemistry_long: pd.DataFrame | None = None) -> FD.MADesign:
    """NRSA development-cycle visits (`data.load_nrsa`, surveys 2008-09 and 2013-14; never a hold-out survey) as rows
    of the French design, for the F-Z comparators' NRSA pool option only (`ftrack.training_ids(..., extra=("nrsa",))`).
    Taxa take the UK EA resolution, as the French rows do (`ffrance.otu`); labels follow `NRSA_TARGETS`. The
    parameters let tests pass synthetic tables."""
    from sentinel.models.bioassess import data as XB

    if nrsa is None:
        nrsa = XB.load_nrsa(XB.DEV_SURVEYS)
    dev = [str(i) for i in nrsa.samples.index]
    if chemistry is None or dates is None:
        proc, _ = XB._nrsa_paths()                         # development visits only are read (review D4)
        flt = [("visit_id", "in", dev)]
        chemistry = pd.read_parquet(proc / "chemistry_wide.parquet", filters=flt).set_index("visit_id")
        chemistry_long = pd.read_parquet(proc / "chemistry_long.parquet", filters=flt,
                                         columns=["visit_id", "analyte", "censored", "detection_limit_canonical"])
        dates = pd.read_parquet(proc / "visits.parquet", columns=["visit_id", "date"],
                                filters=flt).set_index("visit_id")["date"]
    if chemistry_long is None:                             # a caller's tables without censoring records
        chemistry_long = pd.DataFrame(columns=["visit_id", "analyte", "censored", "detection_limit_canonical"])
    gf = FR.uk_genus_families() if genus_families is None else genus_families
    v = nrsa.samples
    key = pd.Index(["nrsa:" + str(i) for i in v.index])
    S = pd.DataFrame({"source": "nrsa", "station": ("nrsa:" + v["site_id"].astype(str)).to_numpy(),
                      "date": pd.to_datetime(dates.reindex(v.index)).to_numpy(), "lat": v["lat"].to_numpy(float),
                      "lon": v["lon"].to_numpy(float), "altitude_m": v["elevation_m"].to_numpy(float)}, index=key)
    S["doy_sin"], S["doy_cos"] = FD.doy_features(S["date"])
    S["has_inv"], S["inv_key"], S["diatom_key"], S["diatom_offset_days"] = True, key, None, np.nan
    S["protocol_invertebrate"], S["protocol_diatom"] = "nrsa:benthic", None
    S["fold"], S["region"] = "NRSA", ("nrsa:" + v["ag_eco9"].astype(str)).to_numpy()
    S["location_id"] = ("nrsaL" + v["location_id"].astype(str)).to_numpy()
    S["lock_role"], S["uk_allowed"], S["nrsa_allowed"] = None, False, True
    for c in FV.DELIVERED_COLS:
        S[c] = np.nan
    t = nrsa.tokens.copy()
    t["key"] = "nrsa:" + t["visit_id"].astype(str)
    t["mixed_otu"] = [FR.otu(n, f, g, r, "invertebrate", gf) for n, f, g, r in
                      zip(t["name"], t["family"], t["genus"], t["identification_rank"])]
    t["log_class"] = np.clip(np.floor(np.log10(np.maximum(t["count"].to_numpy(float), 1.0))) + 1.0, 1.0, 5.0)
    tok = {"invertebrate": t[["key", "name", "phylum", "class", "order", "family", "genus", "mixed_otu", "count",
                              "log_class"]].reset_index(drop=True),
           "diatom": pd.DataFrame(columns=["key", "name", "phylum", "class", "order", "family", "genus", "mixed_otu",
                                           "count", "log_class"])}
    Y = pd.DataFrame(np.nan, index=key, columns=list(FD.Y_COLUMNS))
    w = chemistry.reindex(v.index)
    cl = chemistry_long[chemistry_long["censored"].fillna(False).astype(bool)]
    n_censored = {}
    for col, (src, how, floor) in NRSA_TARGETS.items():
        x = pd.Series(pd.to_numeric(w[src], errors="coerce").to_numpy(float), index=v.index)
        dl = cl[cl["analyte"] == NRSA_ANALYTE[src]].groupby("visit_id")["detection_limit_canonical"].min()
        dl = pd.to_numeric(dl, errors="coerce").reindex(v.index)
        fill = x.isna() & dl.notna()
        x = x.where(~fill, dl)
        n_censored[col] = int(fill.sum())
        Y[col] = FD.transform(x.to_numpy(float), how, floor)
    return FD.MADesign(S, tok, Y, {"source": "nrsa", "surveys": list(XB.DEV_SURVEYS), "n_rows": int(len(S)),
                                   "nrsa_censored_filled": n_censored})


def build_inputs(records=None, stations=None, altitude=None, uk: FD.MADesign | None = None,
                 index_records: pd.DataFrame | None = None, nrsa: FD.MADesign | None = None) -> FD.MADesign:
    """The inputs design: French unlocked rows (every label missing) + UK allowed rows (with their labels). French rows
    carry the delivered index columns (`delivered_indices`); UK rows have them missing."""
    fr = FR.build("dev", records, stations, altitude)
    fr.samples[list(FV.DELIVERED_COLS)] = delivered_indices(fr.samples, index_records).to_numpy(float)
    uk = FD.load_uk_allowed() if uk is None else uk
    for c in FV.DELIVERED_COLS:
        uk.samples[c] = np.nan
    nr = nrsa_rows() if nrsa is None else nrsa
    for part in (fr, uk):
        part.samples["nrsa_allowed"] = False
    D = FR.combine(fr, uk, nr)
    D.info.update(form="inputs", french_labels="none (F-Z only; labels after G4)",
                  n_french_rows=int(len(fr.samples)), n_uk_rows=int(len(uk.samples)), n_nrsa_rows=int(len(nr.samples)),
                  french_altitude_present=float(np.isfinite(fr.samples["altitude_m"].to_numpy(float)).mean())
                  if len(fr.samples) else 0.0,
                  # provenance (addendum_17): the codes file whose method-code entry filtered the French operations
                  codes_sha256=fr.info["method_codes"]["codes_sha256"], method_codes=fr.info["method_codes"])
    return D


def french_labels(S_fr: pd.DataFrame, analyses_dir: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """`fdata.Y_COLUMNS` of the French rows ``S_fr`` (§6.3, rules 1–11) from the unlocked chemistry. Requires G4."""
    F.assert_g4()
    d = Path(analyses_dir) if analyses_dir is not None else F.unlocked_dir() / "analyse_pc_unlocked"
    files = sorted(d.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no unlocked chemistry in {d}: run extract_locked(chemistry='full') after G4")
    A, drop = FL.clean_analyses((pd.read_parquet(f) for f in files), set(S_fr["station"].astype(str)))
    Y = FL.window_labels(S_fr[["station", "date"]], A)
    return Y.reindex(S_fr.index), {"dropped_by_rule": drop, "n_analyses_kept": int(len(A))}


def apply_units(D: FD.MADesign, unit: dict) -> FD.MADesign:
    """French rows: fold and region := region unit after the §4 merges. UK rows are unchanged."""
    S = D.samples.copy()
    fr = (S["source"] == "fr").to_numpy()
    S.loc[fr, "fold"] = S.loc[fr, "fold"].map(unit)
    if S.loc[fr, "fold"].isna().any():
        raise ValueError("a French row has a fold group outside the split file's units")
    S.loc[fr, "region"] = S.loc[fr, "fold"]
    return FD.MADesign(S, D.tokens, D.Y, {**D.info, "units_applied": True})


def build_dev(D_inputs: FD.MADesign, split_file: Path | None = None,
              analyses_dir: Path | None = None) -> tuple[FD.MADesign, dict]:
    """The labelled development design from the inputs design (after G4). Returns (design, report)."""
    F.assert_g4()
    F.assert_design_codes(D_inputs.info)                   # addendum_17: never from a stale inputs design
    sp = split_units(split_file)
    S = D_inputs.samples
    fr = S.index[(S["source"] == "fr").to_numpy()]
    if not set(FV.DELIVERED_COLS) <= set(S.columns):     # an inputs design built before addendum_11
        S = S.copy()
        S[list(FV.DELIVERED_COLS)] = np.nan
        S.loc[fr, list(FV.DELIVERED_COLS)] = delivered_indices(S.loc[fr]).to_numpy(float)
    Y, rep = french_labels(S.loc[fr], analyses_dir)
    # The UK-only targets of `fdata.TARGETS` (TON, alkalinity) have no French label rule, so `french_labels` has no
    # column for them: they stay missing on French rows (addendum_16; the post-G4 run of 2026-12-08 stopped here).
    rep["no_french_label_rule"] = [c for c in FD.Y_COLUMNS if c not in Y.columns]
    Y = Y.reindex(columns=list(FD.Y_COLUMNS))
    Yall = D_inputs.Y.copy()
    Yall.loc[fr, list(FD.Y_COLUMNS)] = Y[list(FD.Y_COLUMNS)].to_numpy(float)
    D = apply_units(FD.MADesign(S, D_inputs.tokens, Yall, {**D_inputs.info, "form": "labelled"}), sp["unit"])
    inv_fr = fr[S.loc[fr, "has_inv"].to_numpy(bool)]
    rep.update(units=sp["units"], final_targets=sp["final_targets"],
               n_labelled_french_invertebrate={c: int(np.isfinite(Yall.loc[inv_fr, c].to_numpy(float)).sum())
                                               for c in FD.Y_COLUMNS})
    return D, rep


__all__ = ["FDEV_DIR", "SHORT", "target_column", "split_units", "build_inputs", "french_labels", "apply_units",
           "build_dev", "delivered_indices", "INDEX_RECORD_COLS", "NRSA_TARGETS", "nrsa_rows"]
