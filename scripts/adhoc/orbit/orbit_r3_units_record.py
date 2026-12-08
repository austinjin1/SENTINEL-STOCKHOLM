#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Round-3 record of lead rulings O14 / O15 (docs/preregistration/orbit_round3_lead_rulings_03.md), written from this
file.

**O14 — units.** AquaCorr ``rrs_*`` window medians are on the reflectance (ρ) scale. Atlas therefore uses them as ρ,
and MDN_B gets ρ / π. The evidence is recomputed here from keys and spectra of development rows only: the dev_v5m rows
with a view-A join, and per S2 band the median ratio of the AquaCorr median to Sen2Cor's 3 × 3 water median ``rw3``.

**O15 — fill values.** |ρ| > 2 is a missing band, for Atlas and for every comparator that reads those columns, at fit
and at prediction. The row lists every AquaCorr matchup with a value above 2 and the values found; the S2A SWIR2 values
of 9.97e36 are the netCDF default float fill.

No label is read; one registry row.

    python -B scripts/adhoc/orbit/orbit_r3_units_record.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.core.registry import log_result  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402

V6 = paths.RUNS_ROOT / "orbit" / "cache" / "dev_v6a"
PAIRS = ((0, "rw3_B02"), (1, "rw3_B03"), (2, "rw3_B04"), (3, "rw3_B8A"), (4, "rw3_B11"))


def main() -> int:
    va = pd.read_parquet(V6 / "view_a.parquet")
    acq = pd.read_parquet(V6 / "acq.parquet").set_index("matchup_id")
    dev = pd.read_parquet(paths.RUNS_ROOT / "orbit" / "cache" / "dev_v5m" / "table.parquet",
                          columns=["row_id"] + [b for _, b in PAIRS])
    d = dev.merge(va, on="row_id")
    a = acq.loc[d.matchup_id.to_numpy()]
    ratios = {}
    for k, b in PAIRS:
        x, y = d[b].to_numpy(float), a[f"med_{k}"].to_numpy(float)
        m = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
        ratios[b] = {"nominal_nm": int(a[f"nm_{k}"].dropna().iloc[0]), "n": int(m.sum()),
                     "median_aquacorr_over_sen2cor": round(float(np.median(y[m] / x[m])), 4),
                     "median_sen2cor": round(float(np.median(x[m])), 5), "median_aquacorr": round(float(np.median(y[m])), 5)}
    f = paths.PROCESSED / "aquacorr_global" / "aquacorr_matchups.parquet"
    rcols = [n for n in pq.ParquetFile(f).schema_arrow.names if re.match(r"rrs_\d+(_median|_mean)?$", n)]
    t = pq.read_table(f, columns=["matchup_id", "sensor", "date_insitu"] + rcols).to_pandas()
    big = t[(t[rcols].abs() > 2).any(axis=1)]
    over = [{"matchup_id": int(r["matchup_id"]), "sensor": r["sensor"], "date": str(r["date_insitu"]),
             "values": {c: float(r[c]) for c in rcols if abs(r[c]) > 2}} for r in big.to_dict("records")]
    in_pool = sorted(set(big.matchup_id) & set(acq.index))
    with TrainingRun("M2-orbit", "orbit_round3/atlas_input_units", config={"rule": "O14, O15"},
                     plan_ref="orbit_round3_lead_rulings_03.md O14, O15") as run:
        r = log_result(workstream="M2-orbit", experiment="orbit_round3/atlas_input_units", model="aquacorr_rrs_columns",
                       metric="n_rows_compared", value=float(len(d)), n=int(len(d)),
                       split="dev_v5m rows with a view-A join (development rows, no label read)",
                       notes="O14: AquaCorr rrs_* medians are on the reflectance scale (median AquaCorr / Sen2Cor ratio "
                             "0.69-0.85 in the visible; pi x value would be 2.2-2.7): Atlas uses them as rho, MDN_B "
                             "gets rho / pi. O15: |rho| > 2 is a missing band for Atlas and every comparator, at fit "
                             "and prediction.",
                       extra={"o14_ratios": ratios, "o15_rule": "|rho| > 2 -> missing band (atlas_data.RHO_MAX)",
                              "o15_matchups_over_2": over, "o15_over_2_in_dev_v6a_store": [int(i) for i in in_pool],
                              "ruling_file": "docs/preregistration/orbit_round3_lead_rulings_03.md",
                              "ruling_row": "85a9370eeb5b"})
        run.metric("n_rows_compared", len(d))
    print({"row": r["id"], "ratios": {b: v["median_aquacorr_over_sen2cor"] for b, v in ratios.items()},
           "n_over_2": len(over), "in_dev_v6a": in_pool})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
