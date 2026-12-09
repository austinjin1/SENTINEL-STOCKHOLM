# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M5-F French rows as a multi-assemblage design (protocol §3, §4, §9.1; deviation 01): biology inputs only.

Labels are not built here. Every chemistry-derived column of ``Y`` is missing; the label builder fills ``Y`` after
the lead's G4 stamp. No label, no chemistry value and no locked file is read.

**Rows.**
- One macroinvertebrate operation (support 13, station × date), keyed `fr:<station>:<date>:13` (`ftrack.row_key`).
- Diatom operations (support 10) are the second modality. They also stand alone as diatom-only training rows, keyed
  `fr:<station>:<date>:10`, with source `fr` and `has_inv` False. (`ftrack.training_ids` takes French training rows
  by source `fr`; `ftrack.test_ids` scores invertebrate rows only.)
- Abundances are summed over an operation's records and over several operations at one station and date.

**Records** (§3).
- Unlocked only: `taxons_unlocked`, dated 2007-01-01 to 2021-12-31.
- Result type 1 (count); qualification 2 ("Incorrecte") dropped.
- Names are matched by `ftaxa.match` (rules (a), (b), (b′), (c); deviation 01).
- At least 3 taxa after harmonisation; a metropolitan department; usable station coordinates.

**Tokens**, with the UK design's columns: `key`, `name`, LEVELS lineage, `mixed_otu`, `count`, `log_class`.
- `count` is the summed count. `log_class` = clip(floor(log10 count) + 1, 1, 5), BioSet's rule for count data, as for
  the UK diatom and NRSA count tokens.
- **`mixed_otu` follows the UK EA resolution, so that a French and a UK row share one tabular vocabulary** (comparator
  parity, F-Z transfer):
  - macroinvertebrates: the genus when the taxon's family is one of the UK's genus-consistent families (a `taxon_map`
    EA family with a genus-level OTU) and the name is identified to genus or finer; otherwise the family; a name
    coarser than family keeps its own name;
  - diatoms (algae): the genus, as for every algae source; a name coarser than genus keeps its own name.

**Protocol token.** `fr:<code_methode>`, the operation's most frequent method code (ties: the lowest code).

**Diatom attachment** (§3). The diatom operation nearest in time at the same station within ±90 days; ties go to the
nearer date, then the earlier. No diatom operation dated after the end of the row's pool is attached:
- design `"dev"`: rows ≤ 2017-12-31 attach diatoms ≤ 2017-12-31; rows dated 2018–2021 attach diatoms ≤ 2021-12-31;
- design `"test"`: every unlocked row attaches diatoms ≤ 2021-12-31.

**Context.**
- Altitude is `altitude_point_caracteristique` of the `station_pc` record with the same SANDRE code (unlocked
  `station_pc` table); otherwise it is missing, with its flag.
- Region = the fold group (`ftrack.fold_of`). The split file's merges are applied by the runner.
- `location_id` = 1-km clusters.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sentinel.core import paths
from sentinel.models.bioassess import fdata as FD
from sentinel.models.bioassess import ftaxa as FX
from sentinel.models.bioassess import ftrack as F

FROM, TO = "2007-01-01", "2021-12-31"
SUPPORT = {"invertebrate": "13", "diatom": "10"}
RANK_ORDER = {"kingdom": 0, "phylum": 1, "class": 2, "order": 3, "family": 4, "subfamily": 4.5, "tribe": 4.7,
              "genus": 5, "species": 6, "subspecies": 7, "variety": 7, "form": 7}
TOKEN_COLS = ["key", "name", "phylum", "class", "order", "family", "genus", "mixed_otu", "count", "log_class"]
RECORD_COLS = ["code_station_hydrobio", "date_prelevement", "code_support", "libelle_appel_taxon",
               "libelles_taxons_parents", "code_type_resultat", "resultat_taxon", "code_qualification", "code_methode"]
# The eligible method codes (protocol §3 L204-207, §6.3; lead rulings A1-A1d of 2026-12-08, rows ecbe4739dc25,
# 68fd30fde4a7, ddb51fd0e9c0, f77356df1b7f, 3b164cb3600a): the dated entry of the codes file stamped at G4. An
# operation's method is the modal code of its count records; an operation whose modal code is ineligible is dropped,
# for every design, model and pool. An absent code is code 0 ("Méthode inconnue") and takes the token "unknown".
METHOD_ENTRY = "method_codes_g4_20261208"
ABSENT_CODES = ("", "nan", "none", "<na>")


def method_rules(path=None) -> dict:
    """{(support, code_methode): protocol token, or None when ineligible} from the codes file's dated entry."""
    import json
    from pathlib import Path

    f = Path(path) if path is not None else paths.REPO_ROOT / F.CODES_FILE
    entry = json.loads(f.read_text()).get(METHOD_ENTRY)
    if not entry:
        raise ValueError(f"{f.name} has no '{METHOD_ENTRY}' entry: the eligible method codes are fixed at G4")
    out = {}
    for p in entry["pairs"]:
        if p["decision"] not in ("eligible", "ineligible"):
            raise ValueError(f"method code {p['support']}:{p['code_methode']} is not ruled ({p['decision']})")
        out[(str(p["support"]), str(p["code_methode"]))] = p["protocol_token"] if p["decision"] == "eligible" else None
    return out


def method_token(support: str, code, rules: dict) -> str | None:
    """The protocol token of one operation's modal method code; None if ineligible. A code outside the stamped list
    stops the build: every code present must be ruled first."""
    c = str(code).strip()
    c = "0" if c.lower() in ABSENT_CODES else c
    if (support, c) not in rules:
        raise ValueError(f"method code {c} of support {support} is not in the G4 list ('{METHOD_ENTRY}')")
    return rules[(support, c)]


def identification_ranks(group: str) -> pd.Series:
    """name_clean -> identification rank: `taxon_map.identification_rank` first, then the backbone's GBIF rank."""
    T = paths.processed("taxonomy_harmonised")
    tm = pd.read_parquet(T / "taxon_map.parquet", columns=["group", "name_clean", "identification_rank"])
    tm = tm[(tm["group"] == group) & tm["name_clean"].notna()].drop_duplicates("name_clean")
    bb = pd.read_parquet(T / "name_backbone.parquet", columns=["group", "name_clean", "rank"])
    bb = bb[(bb["group"] == group) & bb["name_clean"].notna() & ~bb["name_clean"].isin(set(tm["name_clean"]))]
    out = pd.concat([tm.set_index("name_clean")["identification_rank"].astype(str).str.lower(),
                     bb.drop_duplicates("name_clean").set_index("name_clean")["rank"].astype(str).str.lower()])
    return out


def uk_genus_families() -> set:
    """Families whose UK EA macroinvertebrate OTU is the genus (the genus-consistency rule of `taxonomy_harmonised`)."""
    tm = pd.read_parquet(paths.processed("taxonomy_harmonised") / "taxon_map.parquet",
                         columns=["dataset", "group", "h_family", "h_genus", "mixed_otu"])
    tm = tm[(tm["dataset"] == "ea_invertebrate") & (tm["group"] == "macroinvertebrate") & tm["h_genus"].notna()]
    return set(tm.loc[tm["mixed_otu"] == tm["h_genus"], "h_family"].dropna())


def otu(name: str, family, genus, rank: str, group: str, genus_families: set) -> str:
    """The `mixed_otu` of a matched French name, by the UK EA resolution (module docstring)."""
    r = RANK_ORDER.get(str(rank).lower(), -1)
    has_g = isinstance(genus, str) and bool(genus)
    if group == "algae":
        return genus if (has_g and r >= RANK_ORDER["genus"]) else name
    if has_g and family in genus_families and r >= RANK_ORDER["genus"]:
        return genus
    if isinstance(family, str) and family and r >= RANK_ORDER["family"]:
        return family
    return name


def operations(records: pd.DataFrame, modality: str, *, b_prime: bool = True, period: tuple = (FROM, TO),
               rules: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(tokens, operations) of one modality from SANDRE taxon records (`RECORD_COLS`).

    Tokens hold one row per (operation, matched name), with the counts summed. Operations hold station, date,
    protocol and the number of taxa; only operations with at least `MIN_TAXA` harmonised taxa and an eligible method
    code (`method_rules`, addendum_17) are kept. ``period``: the date range of the operations (default: the unlocked
    biology of §3)."""
    sup = SUPPORT[modality]
    rules = method_rules() if rules is None else rules
    lo, hi = period
    r = records[records["code_support"].astype(str).str.strip() == sup].copy()
    r = r[(r["code_type_resultat"].astype(str).str.strip() == "1")
          & (r["code_qualification"].astype(str).str.strip() != "2")]
    d = r["date_prelevement"].astype(str).str[:10]
    r = r[(d >= lo) & (d <= hi)].assign(date=d[(d >= lo) & (d <= hi)])
    r["n"] = pd.to_numeric(r["resultat_taxon"], errors="coerce")
    r = r[r["n"] > 0]
    m = FX.match_table(r, sup, b_prime=b_prime)
    m = m[m["rule"] != "c"]
    group = FX.GROUP[sup]
    ranks = identification_ranks(group)
    gfam = uk_genus_families() if group == "macroinvertebrate" else set()
    m["station"] = m["code_station_hydrobio"].astype(str).str.strip()
    m["key"] = [F.row_key(s, dd, sup) for s, dd in zip(m["station"], m["date"])]
    lin = m.drop_duplicates("name").set_index("name")
    otus = {nm: otu(nm, lin.at[nm, "family"], lin.at[nm, "genus"], ranks.get(nm, ""), group, gfam)
            for nm in lin.index}
    tok = m.groupby(["key", "name"], as_index=False).agg(count=("n", "sum"))
    for c in ("phylum", "class", "order", "family", "genus"):
        tok[c] = tok["name"].map(lin[c]).astype(object)
    tok["mixed_otu"] = tok["name"].map(otus)
    tok["log_class"] = np.clip(np.floor(np.log10(np.maximum(tok["count"].to_numpy(float), 1.0))) + 1.0, 1.0, 5.0)
    ntax = tok.groupby("key").size()
    keep = set(ntax.index[ntax >= FD.MIN_TAXA])
    meth = (m[m["key"].isin(keep)].assign(code_methode=lambda x: x["code_methode"].astype(str).str.strip())
            .groupby(["key", "code_methode"]).size().reset_index(name="k")
            .sort_values(["key", "k", "code_methode"], ascending=[True, False, True]).drop_duplicates("key"))
    code = meth.set_index("key")["code_methode"]
    token = {k: method_token(sup, c, rules) for k, c in code.items()}
    keep = {k for k in keep if token.get(k) is not None}      # ineligible method codes leave every design
    tok = tok[tok["key"].isin(keep)].reset_index(drop=True)
    ops = m[m["key"].isin(keep)].drop_duplicates("key")[["key", "station", "date"]].set_index("key")
    ops["protocol"] = [token[k] for k in ops.index]
    ops["method_code"] = code.reindex(ops.index).to_numpy(object)
    ops["n_taxa"] = ntax.reindex(ops.index).to_numpy()
    return tok[TOKEN_COLS], ops


def locked_test_operation_keys(records: pd.DataFrame | None = None, rules: dict | None = None) -> set:
    """Keys of the §3 invertebrate operations among the inputs of locked operations (count records, the qualification
    rule, at least `MIN_TAXA` harmonised taxa, an eligible method code): the lock list's own definition of an
    operation (protocol §2.3 item 6 (a); lead ruling A1d's test-key rule). Label-free; no fit uses it."""
    if records is None:
        records = pd.concat([pd.read_parquet(f, columns=RECORD_COLS)
                             for f in sorted((F.unlocked_dir() / "taxons_locked_inputs").glob("*.parquet"))])
    _, ops = operations(records, "invertebrate", period=(F.LOCK_FROM.isoformat(), "9999-12-31"), rules=rules)
    return set(ops.index)


def attach(inv: pd.DataFrame, dia: pd.DataFrame, design: str) -> pd.DataFrame:
    """Diatom attachment with the pool-end rule of §3 (module docstring)."""
    inv = inv.rename_axis(None).assign(date=pd.to_datetime(inv["date"]))
    dia = dia.rename_axis(None)
    dia = dia.assign(date=pd.to_datetime(dia["date"]), key=dia.index.astype(str))
    out = pd.DataFrame({"diatom_key": None, "diatom_offset_days": np.nan}, index=inv.index)
    if design == "dev":
        cut = pd.Timestamp(F.DEV_TRAIN_TO)
        early = inv["date"] <= cut
        parts = [(early, dia[dia["date"] <= cut]), (~early, dia[dia["date"] <= pd.Timestamp(TO)])]
    elif design == "test":
        parts = [(pd.Series(True, index=inv.index), dia[dia["date"] <= pd.Timestamp(TO)])]
    else:
        raise ValueError("design is 'dev' or 'test'")
    for mask, d in parts:
        sub = inv[mask.to_numpy()]
        if len(sub):
            a = FD.attach_nearest(sub[["station", "date"]], d[["station", "date", "key"]])
            out.loc[sub.index, ["diatom_key", "diatom_offset_days"]] = a[["diatom_key", "diatom_offset_days"]].to_numpy()
    return out


def build(design: str, records: pd.DataFrame | None = None, stations: pd.DataFrame | None = None,
          altitude: pd.Series | None = None, *, b_prime: bool = True) -> FD.MADesign:
    """The French unlocked rows as an `fdata.MADesign` (``Y`` all missing). ``records`` / ``stations`` /
    ``altitude`` default to the unlocked tables. They are parameters so that tests can pass synthetic tables."""
    from sentinel.models.bioassess.data import location_clusters

    if records is None:
        records = pd.concat([pd.read_parquet(f, columns=RECORD_COLS)
                             for f in sorted((F.unlocked_dir() / "taxons_unlocked").glob("*.parquet"))])
    if stations is None:
        stations = pd.concat([pd.read_parquet(f) for f in
                              sorted((F.unlocked_dir() / "stations_hydrobio").glob("*.parquet"))])
    st = stations.assign(code_station_hydrobio=stations["code_station_hydrobio"].astype(str).str.strip()) \
        .drop_duplicates("code_station_hydrobio").set_index("code_station_hydrobio")
    if altitude is None:
        files = sorted((F.unlocked_dir() / "station_pc").glob("*.parquet")) \
            if (F.unlocked_dir() / "station_pc").is_dir() else []
        pc = pd.concat([pd.read_parquet(f, columns=["code_station", "altitude_point_caracteristique"])
                        for f in files]) if files else pd.DataFrame(columns=["code_station",
                                                                              "altitude_point_caracteristique"])
        altitude = pd.to_numeric(pc.drop_duplicates("code_station").set_index("code_station")
                                 ["altitude_point_caracteristique"], errors="coerce")
    tok_i, ops_i = operations(records, "invertebrate", b_prime=b_prime)
    tok_d, ops_d = operations(records, "diatom", b_prime=b_prime)

    def frame(ops, source):
        f = pd.DataFrame({"source": source, "station": ops["station"], "date": pd.to_datetime(ops["date"])},
                         index=ops.index)
        s = st.reindex(f["station"])
        f["lat"] = pd.to_numeric(s["latitude"], errors="coerce").to_numpy(float)
        f["lon"] = pd.to_numeric(s["longitude"], errors="coerce").to_numpy(float)
        f["altitude_m"] = pd.to_numeric(altitude.reindex(f["station"]), errors="coerce").to_numpy(float)
        f["fold"] = [F.fold_of(d, c) for d, c in zip(s["code_departement"], s["code_commune"])]
        return f[f["lat"].notna() & f["lon"].notna() & f["fold"].notna()]

    fi, fd = frame(ops_i, "fr"), frame(ops_d, "fr")     # one French source: ftrack.training_ids takes source "fr"
    att = attach(fi, fd, design)
    fi = fi.assign(has_inv=True, inv_key=fi.index, diatom_key=att["diatom_key"],
                   diatom_offset_days=att["diatom_offset_days"].astype(float),
                   protocol_invertebrate=ops_i["protocol"].reindex(fi.index))
    fd = fd.assign(has_inv=False, inv_key=None, diatom_key=fd.index, diatom_offset_days=0.0,
                   protocol_invertebrate=None)
    S = pd.concat([fi, fd])
    S["protocol_diatom"] = ops_d["protocol"].reindex(S["diatom_key"].astype(object).where(S["diatom_key"].notna(),
                                                                                          "")).to_numpy(object)
    S["doy_sin"], S["doy_cos"] = FD.doy_features(S["date"])
    S["region"] = S["fold"]
    S["location_id"] = ["frL%d" % k for k in location_clusters(S["lat"].to_numpy(), S["lon"].to_numpy())]
    S["lock_role"], S["uk_allowed"] = None, False
    tok = {"invertebrate": tok_i[tok_i["key"].isin(set(fi.index))].reset_index(drop=True),
           "diatom": tok_d[tok_d["key"].isin(set(S["diatom_key"].dropna()))].reset_index(drop=True)}
    Y = pd.DataFrame(np.nan, index=S.index, columns=list(FD.Y_COLUMNS))
    info = {"design": design, "n_rows": int(len(S)), "n_invertebrate_rows": int(S["has_inv"].sum()),
            "n_diatom_rows": int((~S["has_inv"]).sum()),
            "n_invertebrate_rows_with_diatom": int((S["has_inv"] & S["diatom_key"].notna()).sum()),
            "labels": "none (built after G4)", "b_prime": bool(b_prime),
            "method_codes": {"entry": METHOD_ENTRY, "codes_sha256": F.codes_sha256(),
                             "invertebrate_protocols": ops_i["protocol"].value_counts().to_dict(),
                             "diatom_protocols": ops_d["protocol"].value_counts().to_dict()}}
    return FD.MADesign(S, tok, Y, info)


def combine(*designs: FD.MADesign) -> FD.MADesign:
    """One design of several (the French rows and the UK allowed rows, for F-A / F-T): samples, tokens and labels
    stacked; row keys must be unique across designs."""
    S = pd.concat([d.samples for d in designs])
    if not S.index.is_unique:
        raise ValueError("row keys collide across designs")
    tok = {m: pd.concat([d.tokens[m] for d in designs], ignore_index=True) for m in FD.MODALITIES}
    Y = pd.concat([d.Y.reindex(columns=list(FD.Y_COLUMNS)) for d in designs]).reindex(S.index)
    return FD.MADesign(S, tok, Y, {"parts": [d.info for d in designs], "n_rows": int(len(S))})


__all__ = ["build", "combine", "operations", "attach", "otu", "uk_genus_families", "identification_ranks",
           "TOKEN_COLS", "method_rules", "method_token", "locked_test_operation_keys", "METHOD_ENTRY"]
