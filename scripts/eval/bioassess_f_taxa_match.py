#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M5-F taxonomy match report before G4 (protocol §3 "Taxonomy"): counts only, unlocked biology only.

SANDRE taxon names of the unlocked pool (`taxons_unlocked`, operations dated ≤ 2021-12-31, result type 1 = count)
are matched to the existing `taxonomy_harmonised` table (`taxon_map` names, then the `name_backbone` names, same
group):
* (a) by the exact name after `bio_taxonomy.clean_name`;
* (b) failing that, by the lowest-rank name in `libelles_taxons_parents` that matches;
* (c) failing that, the record is dropped.

It reports the matched share of records and of individuals per source (support 13 / 10) and per fold. Protocol: "If
less than 90 % of the individuals of the unlocked pool match (counts only), the lead is told before G4".

**For the lead's decision only, never applied by this script:** the share an alternative fallback (b′) would reach.
(b′) derives the parent from the name itself: the infraspecific rank is stripped (var., f., subsp.), then the
binomial, then the genus. It is measured because `libelles_taxons_parents` is empty in the delivered records, so (b)
cannot apply.

No label, no chemistry and no locked file is read. Writes `round3/g4/taxa_match.json` and registry rows
(`bioassess_f/taxa_match`).
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.core import paths
from sentinel.core.registry import file_sha256, log_result
from sentinel.core.runlog import TrainingRun
from sentinel.data.bio_taxonomy import clean_name
from sentinel.models.bioassess import ftrack as F

OUT = paths.RUNS_ROOT / "bioassess" / "round3" / "g4"
EXPERIMENT = "bioassess_f/taxa_match"
GROUP = {"13": "macroinvertebrate", "10": "algae"}
_INFRA = re.compile(r"\s+(?:VAR\.|F\.|SUBSP\.|SSP\.|FO\.)\s+")


def name_chain(name) -> list[str]:
    """Rule (a) name, then the (b′) chain: infraspecific rank stripped, binomial, genus."""
    c = clean_name(name)
    if c is None:
        return []
    s = _INFRA.split(c)[0].strip()
    w = s.split()
    return list(dict.fromkeys([c, s] + ([" ".join(w[:2])] if len(w) >= 2 else []) + ([w[0]] if w else [])))


def parents_chain(parents) -> list[str]:
    """Rule (b): the names of `libelles_taxons_parents`, lowest rank first (the field lists them highest first)."""
    if parents is None or (isinstance(parents, float) and np.isnan(parents)) or not str(parents).strip():
        return []
    parts = [p for p in re.split(r"[|;,]", str(parents)) if p.strip()]
    return [c for c in (clean_name(p) for p in reversed(parts)) if c]


def main() -> int:
    F.assert_stamped()
    T = paths.processed("taxonomy_harmonised")
    tm = pd.read_parquet(T / "taxon_map.parquet", columns=["group", "name_clean"])
    bb = pd.read_parquet(T / "name_backbone.parquet", columns=["group", "name_clean"])
    st = pd.concat([pd.read_parquet(f) for f in sorted((F.unlocked_dir() / "stations_hydrobio").glob("*.parquet"))])
    st = st.drop_duplicates("code_station_hydrobio").set_index("code_station_hydrobio")
    cols = ["code_station_hydrobio", "date_prelevement", "code_support", "libelle_appel_taxon",
            "libelles_taxons_parents", "code_type_resultat", "resultat_taxon", "code_qualification"]
    t = pd.concat([pd.read_parquet(f, columns=cols)
                   for f in sorted((F.unlocked_dir() / "taxons_unlocked").glob("*.parquet"))])
    t = t[(t["code_type_resultat"].astype(str).str.strip() == "1")
          & (t["code_qualification"].astype(str).str.strip() != "2")
          & (t["date_prelevement"].astype(str).str[:10] >= "2007-01-01")]
    t["n"] = pd.to_numeric(t["resultat_taxon"], errors="coerce").fillna(0.0)
    sta = t["code_station_hydrobio"].astype(str)
    t["fold"] = [F.fold_of(d, c) for d, c in zip(sta.map(st["code_departement"]), sta.map(st["code_commune"]))]
    res = {"written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "counts_only": True,
           "script_sha256": file_sha256(Path(__file__)), "rule": "protocol §3 Taxonomy (a)-(c)", "by_support": {}}
    with TrainingRun("bioassess", EXPERIMENT, config={"script_sha256": res["script_sha256"]},
                     data=["naiades_f (unlocked biology)", "taxonomy_harmonised"],
                     plan_ref="bioassess_f_protocol.md §3 Taxonomy (report before G4)", iteration="g4",
                     artifacts_dir=str(OUT)) as run:
        for sup, grp in GROUP.items():
            s = t[t["code_support"].astype(str).str.strip() == sup]
            known = set(tm.loc[tm["group"] == grp, "name_clean"]) | set(bb.loc[bb["group"] == grp, "name_clean"])
            keys = s[["libelle_appel_taxon", "libelles_taxons_parents"]].astype(str).drop_duplicates()
            how = {}
            for nm, par in keys.itertuples(index=False):
                ch = name_chain(nm)
                if ch and ch[0] in known:
                    how[(nm, par)] = "a"
                elif any(p in known for p in parents_chain(par)):
                    how[(nm, par)] = "b"
                elif any(x in known for x in ch[1:]):
                    how[(nm, par)] = "b_prime_not_applied"
                else:
                    how[(nm, par)] = "c"
            lvl = pd.Series([how[(a, b)] for a, b in zip(s["libelle_appel_taxon"].astype(str),
                                                          s["libelles_taxons_parents"].astype(str))], index=s.index)
            rec_tot, ind_tot = float(len(s)), float(s["n"].sum())
            share = {k: {"records": float((lvl == k).sum()) / rec_tot, "individuals": float(s.loc[lvl == k, "n"].sum())
                         / ind_tot} for k in ("a", "b", "b_prime_not_applied", "c")}
            matched = {"records": share["a"]["records"] + share["b"]["records"],
                       "individuals": share["a"]["individuals"] + share["b"]["individuals"]}
            with_bp = {"records": matched["records"] + share["b_prime_not_applied"]["records"],
                       "individuals": matched["individuals"] + share["b_prime_not_applied"]["individuals"]}
            per_fold = {}
            for g, sg in s.assign(_l=lvl).groupby("fold"):
                per_fold[str(g)] = {"records": float(sg["_l"].isin(["a", "b"]).mean()),
                                    "individuals": float(sg.loc[sg["_l"].isin(["a", "b"]), "n"].sum() / sg["n"].sum())}
            res["by_support"][sup] = {"group": grp, "n_records": int(rec_tot), "n_individuals": ind_tot,
                                      "n_distinct_names": int(keys["libelle_appel_taxon"].nunique()),
                                      "parents_field_nonempty_share": float(
                                          (s["libelles_taxons_parents"].astype(str).str.strip() != "").mean()),
                                      "matched_stamped_rules": matched, "by_rule": share,
                                      "matched_if_b_prime_were_added": with_bp, "per_fold_stamped": per_fold,
                                      "below_90pct_individuals": matched["individuals"] < 0.90}
            for basis in ("records", "individuals"):
                log_result(workstream="bioassess", experiment=EXPERIMENT, model="none (taxonomy match counts)",
                           metric=f"matched_share_{basis}", value=matched[basis], split=f"M5-F unlocked pool, support {sup}",
                           n=int(rec_tot), data_manifests=["naiades_f_fetch", "taxonomy_harmonised"],
                           notes="Protocol §3 taxonomy rules (a)-(c), counts only; the (b′) share is for the lead's "
                                 "decision and is not applied.",
                           extra={"support": sup, "group": grp, "by_rule": share, "if_b_prime": with_bp[basis]})
            run.metric(f"matched_individuals_{sup}", matched["individuals"])
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "taxa_match.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: {"matched": v["matched_stamped_rules"], "with_b_prime": v["matched_if_b_prime_were_added"],
                          "parents_nonempty": v["parents_field_nonempty_share"]} for k, v in res["by_support"].items()},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
