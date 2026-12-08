#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Measurement behind deviation 01, rule (b′) (`docs/preregistration/bioassess_round3_deviations_01.md`). Counts only,
taxon names only.

On the unlocked French pool (`taxons_unlocked`: operations ≤ 2021-12-31, from 2007-01-01, result type 1, qualification
≠ 2), using `sentinel.models.bioassess.ftaxa`:
* the matched share of records and of individuals per support, under the stamped rules (a)–(c) and with (b′);
* a check that the stamped figures equal the rows registered by `bioassess_f_taxa_match.py`;
* the 20 residual unmatched names per support (rule (c), dropped), by individuals.

On the UK allowed rows (`ftrack.uk_allowed`), it shows that (b′) changes no UK token:
* every in-group UK taxon reaches the design through `taxon_map` by source taxon id;
* `ftaxa.match` returns each such taxon's own `name_clean` by rule (a).

No label, no chemistry value and no locked file is read. Writes `round3/g4/taxa_match_bprime.json` and registry rows
(`bioassess_f/taxa_match`, metrics `*_with_b_prime`, `uk_tokens_changed_by_b_prime`).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

from sentinel.core import paths
from sentinel.core.registry import file_sha256, log_result, read_registry
from sentinel.core.runlog import TrainingRun
from sentinel.models.bioassess import ftaxa as FX
from sentinel.models.bioassess import ftrack as F

OUT = paths.RUNS_ROOT / "bioassess" / "round3" / "g4"
EXPERIMENT = "bioassess_f/taxa_match"
STAMPED_ROWS = {("13", "records"): "1aafd2572a16", ("13", "individuals"): "ad1db7c06ba7",
                ("10", "records"): "f79b79af3dc9", ("10", "individuals"): "b5ef149603fa"}


def shares(m: pd.DataFrame, rules) -> dict:
    ok = m["rule"].isin(rules)
    return {"records": float(ok.mean()), "individuals": float(m.loc[ok, "n"].sum() / m["n"].sum())}


def main() -> int:
    F.assert_stamped()
    cols = ["code_support", "libelle_appel_taxon", "libelles_taxons_parents", "code_type_resultat", "resultat_taxon",
            "code_qualification", "date_prelevement"]
    t = pd.concat([pd.read_parquet(f, columns=cols)
                   for f in sorted((F.unlocked_dir() / "taxons_unlocked").glob("*.parquet"))])
    t = t[(t["code_type_resultat"].astype(str).str.strip() == "1")
          & (t["code_qualification"].astype(str).str.strip() != "2")
          & (t["date_prelevement"].astype(str).str[:10] >= "2007-01-01")]
    t["n"] = pd.to_numeric(t["resultat_taxon"], errors="coerce").fillna(0.0)
    reg = {r["id"]: r for r in read_registry() if r.get("experiment") == EXPERIMENT}
    res = {"written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "counts_only": True, "names_only": True,
           "script_sha256": file_sha256(Path(__file__)),
           "ftaxa_sha256": file_sha256(Path(FX.__file__)), "by_support": {}}
    with TrainingRun("bioassess", f"{EXPERIMENT}/b_prime", config={"script_sha256": res["script_sha256"],
                                                                  "ftaxa_sha256": res["ftaxa_sha256"]},
                     data=["naiades_f (unlocked biology)", "taxonomy_harmonised", "uk_ea_ecology"],
                     plan_ref="lead ruling 2026-12-08 (option 2: rule b′ as deviation 01)", iteration="g4",
                     artifacts_dir=str(OUT)) as run:
        for sup in ("13", "10"):
            s = t[t["code_support"].astype(str).str.strip() == sup][["libelle_appel_taxon", "libelles_taxons_parents",
                                                                      "n"]]
            m = FX.match_table(s, sup, b_prime=True)
            before, after = shares(m, ("a", "b")), shares(m, ("a", "b", "b_prime"))
            for basis in ("records", "individuals"):
                old = reg.get(STAMPED_ROWS[(sup, basis)], {}).get("value")
                if old is None or abs(float(old) - before[basis]) > 1e-9:
                    raise SystemExit(f"stamped-rule share {before[basis]} differs from row "
                                     f"{STAMPED_ROWS[(sup, basis)]} ({old}); stop")
            un = m[m["rule"] == "c"].groupby("libelle_appel_taxon")["n"].agg(["size", "sum"])
            top = un.sort_values(["sum", "size"], ascending=False).head(20)
            by_rule = m.groupby("rule")["n"].agg(["size", "sum"])
            res["by_support"][sup] = {
                "group": FX.GROUP[sup], "stamped_rules": before, "with_b_prime": after,
                "by_rule": {k: {"records": int(v["size"]), "individuals": float(v["sum"])} for k, v in by_rule.iterrows()},
                "residual_unmatched_top20": [{"name": k, "records": int(v["size"]), "individuals": float(v["sum"])}
                                             for k, v in top.iterrows()],
                "residual_unmatched_distinct": int(len(un)), "stamped_rows": {b: STAMPED_ROWS[(sup, b)]
                                                                              for b in ("records", "individuals")}}
            for basis in ("records", "individuals"):
                log_result(workstream="bioassess", experiment=EXPERIMENT, model="none (taxonomy match counts)",
                           metric=f"matched_share_{basis}_with_b_prime", value=after[basis],
                           split=f"M5-F unlocked pool, support {sup}", n=int(len(m)),
                           data_manifests=["naiades_f_fetch", "taxonomy_harmonised"],
                           notes="Deviation 01, rule (b′) (names only): matched share with (b′); the stamped-rule "
                                 "share is row " + STAMPED_ROWS[(sup, basis)] + ".",
                           extra={"support": sup, "stamped_rule_share": before[basis],
                                  "ftaxa_sha256": res["ftaxa_sha256"]})
        # UK: (b′) changes no token
        P = paths.processed("uk_ea_ecology")
        tm = pd.read_parquet(paths.processed("taxonomy_harmonised") / "taxon_map.parquet",
                             columns=["dataset", "group", "source_taxon_id", "name_clean"])
        allowed = F.uk_allowed()
        uk = {}
        for asm, ds, sup in (("invertebrate", "ea_invertebrate", "13"), ("diatom", "ea_diatom", "10")):
            grp = FX.GROUP[sup]
            ing = tm[(tm["dataset"] == ds) & (tm["group"] == grp)].assign(
                source_taxon_id=lambda x: x["source_taxon_id"].astype(str))
            c = pd.read_parquet(P / f"counts_{asm}.parquet", columns=["analysis_id", "taxon_list_item_key"])
            c = c[c["analysis_id"].astype(str).isin(allowed[asm])]
            names = ing.set_index("source_taxon_id")["name_clean"]
            used = names.reindex(c["taxon_list_item_key"].astype(str).unique()).dropna()
            known = set(FX.known_names(grp).index)
            changed = [n for n in used.unique() if FX.match(n, "", grp, known=known) != (n, "a")]
            other = int((~c["taxon_list_item_key"].astype(str).isin(set(ing["source_taxon_id"]))).sum())
            uk[asm] = {"in_group_taxa_used": int(used.nunique()), "taxa_not_returned_by_rule_a": len(changed),
                       "records_of_other_groups_excluded_as_before": other}
        res["uk"] = uk
        n_changed = sum(v["taxa_not_returned_by_rule_a"] for v in uk.values())
        log_result(workstream="bioassess", experiment=EXPERIMENT, model="none (taxonomy match counts)",
                   metric="uk_tokens_changed_by_b_prime", value=float(n_changed), split="UK allowed rows",
                   data_manifests=["uk_ea_ecology", "taxonomy_harmonised"],
                   notes="Deviation 01: every in-group UK taxon is returned by rule (a), so (b′) changes no UK token.",
                   extra=uk)
        run.metric("uk_tokens_changed", n_changed)
        OUT.mkdir(parents=True, exist_ok=True)
        out = OUT / "taxa_match_bprime.json"
        out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: {"stamped": v["stamped_rules"], "b_prime": v["with_b_prime"],
                          "residual_distinct": v["residual_unmatched_distinct"]} for k, v in res["by_support"].items()},
                     indent=1))
    print(json.dumps(res["uk"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
