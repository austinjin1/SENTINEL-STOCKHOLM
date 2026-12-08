# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M5-F French labels from Naïades chemistry (protocol §6.3, rules 1–11; same-station pairing of §3).

**When it may run.** Only after the lead's G4 stamp. The unlocked chemistry rows (≤ 2021-12-31) leave the locked
store through `ftrack.extract_locked(chemistry="full")`, which refuses before G4. This module reads those unlocked
rows; it never touches the locked store. The test rows' labels are built inside the look, by the same functions.

**Construction.** It is identical to the UK labels (`fdata._uk_labels`) wherever the protocol says so.
- **Rules 1–6 and 8:** `ftrack._rules_1_8`, the code the G3 availability counts used. They cover support 3; the
  parameter × fraction × unit whitelist; qualification; remark codes, with censored analyses entering at their
  reported value; and numeric results.
- **Rule 7:** exact duplicates (station, date, time, parameter, fraction, unit, value, remark, in-situ) are reduced to
  one. Every other analysis of a day enters as its own observation.
- **Units:** molar factors NO3→N 0.2259, NH4→N 0.7765, PO4→P 0.3261, NO2→N 0.3045. Units are never mixed or guessed.
- **Rule 10, windows:**
  - `pm30d` = [d − 30, d + 30], median, at least 1 analysis;
  - `p365` = [d − 365, d], arithmetic mean, at least 6 analyses counted as observations.
  - The number of distinct dates and the censored share are stored.
- **Rule 9:** plausibility bounds on the window statistic (`fdata.PLAUSIBLE`); outside them the label is missing.
- **Rule 11:** windows of unlocked rows are truncated at 2021-12-31.
- **Transform:** `fdata.transform` (log10 with the `fdata.TARGETS` floors), applied after the statistic, as for the UK.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sentinel.models.bioassess import fdata as FD
from sentinel.models.bioassess import ftrack as F

# SANDRE parameter -> (fdata target, {unit code: factor to the label unit})
PARAMS = {
    "1302": ("ph", {"264": 1.0}),
    "1303": ("log10_cond25_us_cm", {"147": 1.0}),
    "1337": ("log10_chloride_mg_l", {"164": 1.0, "162": 1.0}),
    "1340": ("log10_no3n_mg_l", {"173": FD.FR_FACTORS["no3_to_n"], "168": 1.0}),
    "1335": ("log10_nh4n_mg_l", {"169": FD.FR_FACTORS["nh4_to_n"], "168": 1.0}),
    "1433": ("log10_po4p_mg_l", {"176": FD.FR_FACTORS["po4_to_p"], "177": 1.0}),
    "1350": ("log10_tp_mg_l", {"177": 1.0}),
    "1305": ("log10_ss_mg_l", {"162": 1.0}),
    "1311": ("log10_do_mg_l", {"175": 1.0}),
    "1312": ("do_sat_pct", {"243": 1.0}),
    "1313": ("log10_bod5_mg_l", {"175": 1.0}),
    "1339": ("log10_no2n_mg_l", {"171": FD.FR_FACTORS["no2_to_n"], "168": 1.0}),
    "1319": ("log10_nkj_mg_l", {"168": 1.0}),
    "1301": ("temp_c", {"27": 1.0}),
}
CENSORED = ("2", "7", "10", "3")
UNLOCKED_TO = pd.Timestamp("2021-12-31")


def clean_analyses(pages, stations: set, codes: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Rules 1–8 over raw chemistry pages (text columns of `ftrack.CHEM_WHITELIST`). Returns the kept analyses
    (station, date, parameter, value in the label unit, censored flag) and the number dropped by each rule."""
    codes = codes or {"label_codes": F.PC_LABEL_CODES, "qualification": set(F.QUALIFICATION_KEEP),
                      "remark": set(F.REMARK_KEEP)}
    parts, drop = [], {}
    for b in pages:
        b = b.fillna("").astype(str).copy()              # stored fields are text; a missing field is empty
        kept, d = F._rules_1_8(b, stations, codes)
        for k, v in d.items():
            drop[k] = drop.get(k, 0) + int(v)
        parts.append(kept)
    if not parts:
        return pd.DataFrame(columns=["station", "date", "parameter", "value", "censored"]), drop
    A = pd.concat(parts, ignore_index=True)
    n0 = len(A)
    A = A.drop_duplicates()                                            # rule 7: exact duplicates
    drop["rule7_exact_duplicates"] = drop.get("rule7_exact_duplicates", 0) + int(n0 - len(A))
    fac = [PARAMS.get(p, (None, {}))[1].get(u, np.nan) for p, u in zip(A["code_parametre"], A["code_unite"])]
    A = A.assign(value=A["_v"].to_numpy(float) * np.asarray(fac, float),
                 censored=A["code_remarque"].isin(CENSORED).to_numpy())
    out = pd.DataFrame({"station": A["code_station"].to_numpy(), "date": pd.to_datetime(A["date_obs"]).to_numpy(),
                        "parameter": A["code_parametre"].to_numpy(), "value": A["value"].to_numpy(float),
                        "censored": A["censored"].to_numpy(bool)})
    return out[np.isfinite(out["value"].to_numpy())], drop


def window_labels(ops: pd.DataFrame, analyses: pd.DataFrame, *, truncate_at=UNLOCKED_TO) -> pd.DataFrame:
    """`fdata.Y_COLUMNS` labels for operations ``ops`` (index = row key; columns `station` = the paired chemistry
    station, `date`). Also the `n_obs`, `n_dates` and `censored_share` of each label, as `<col>__n_obs` etc."""
    out = pd.DataFrame(index=ops.index)
    A = analyses[analyses["date"] <= pd.Timestamp(truncate_at)] if truncate_at is not None else analyses
    A = A.sort_values(["station", "parameter", "date"], kind="stable")
    by = {k: g for k, g in A.groupby(["station", "parameter"])}
    d0 = pd.to_datetime(ops["date"]).to_numpy("datetime64[D]")
    for suf, (win, stat, min_n) in FD.WINDOWS.items():
        lo, hi = F.AVAILABILITY_WINDOWS[win]
        for p, (t, _) in PARAMS.items():
            col = f"{t}__{suf}"
            if col not in FD.Y_COLUMNS:
                continue
            vals = np.full(len(ops), np.nan)
            nobs, ndat, cens = np.zeros(len(ops), int), np.zeros(len(ops), int), np.full(len(ops), np.nan)
            for i, (s, d) in enumerate(zip(ops["station"].astype(str), d0)):
                g = by.get((s, p))
                if g is None:
                    continue
                dd = g["date"].to_numpy("datetime64[D]")
                m = (dd >= d + np.timedelta64(lo, "D")) & (dd <= d + np.timedelta64(hi, "D"))
                k = int(m.sum())
                nobs[i], ndat[i] = k, int(len(np.unique(dd[m])))
                if k >= min_n:
                    v = g["value"].to_numpy(float)[m]
                    vals[i] = float(np.median(v)) if stat == "median" else float(np.mean(v))
                    cens[i] = float(g["censored"].to_numpy(bool)[m].mean())
            if t in FD.PLAUSIBLE:                                       # rule 9, on the window statistic
                lo9, hi9 = FD.PLAUSIBLE[t]
                vals = np.where((vals < lo9) | (vals > hi9), np.nan, vals)
            _, how, floor = FD.TARGETS[t]
            out[col] = FD.transform(vals, how, floor)
            out[f"{col}__n_obs"], out[f"{col}__n_dates"], out[f"{col}__censored_share"] = nobs, ndat, cens
    return out


__all__ = ["PARAMS", "clean_analyses", "window_labels"]
