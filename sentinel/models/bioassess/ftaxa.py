# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M5-F taxon-name matching: protocol §3 "Taxonomy" rules (a)–(c), with rule (b′) of
`bioassess_round3_deviations_01.md`.

**One rule for every data source and every model.** The design builders call `match`, and every model and comparator
reads the tokens they build.
* French development rows and, at the look, French test rows: their SANDRE names (`libelle_appel_taxon`,
  `libelles_taxons_parents`) go through `match`.
* UK rows: their taxa reach the design through `taxon_map` by source taxon id, and each in-group UK taxon's
  `name_clean` is itself a `taxon_map` name, so `match` returns it by rule (a). Rule (b′) therefore never changes a
  UK token. The deviation entry measures this.

**Rules, in this order; the first candidate that is a known name wins.** A known name is a `name_clean` of the same
group (support 13 → `macroinvertebrate`, support 10 → `algae`), looked up first in `taxon_map` (harmonised lineage),
then in `name_backbone`.
* **(a)** the full name after `bio_taxonomy.clean_name`;
* **(b)** the names of `libelles_taxons_parents`, lowest rank first;
* **(b′)** names derived from the name itself, in this order:
  1. the part before the first marker (`MARKERS`, or a word holding a digit such as "1" or "1_ATLAS_RÉUNION_2019");
  2. the binomial, i.e. the first two words of that part;
  3. the genus, i.e. its first word.

  A name holding "/" (two alternative taxa) gets no (b′) candidate.
* **(c)** otherwise the record is dropped.

**Abundance is carried up** to the matched name, as rule (b) does: the design builders sum the counts of an
operation's records that map to the same name.

**Explicit tie rules.**
* A candidate can only match a name of the support's own group, so homonyms across groups (one string naming an
  animal genus and an algal genus) never match across.
* Within a group, `name_clean` is unique in `name_backbone` (its key is group|name) and maps to a single harmonised
  lineage in `taxon_map`. That was measured on 2026-12-08 (0 conflicts of 3,166 / 3,631 names); `known_names`
  re-checks it and refuses if it ever changes.
* A name in both tables takes the `taxon_map` lineage.
* The fixed candidate order then makes the result a pure function of the name string and the two tables:
  deterministic and independent of record order.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pandas as pd

from sentinel.core import paths
from sentinel.data.bio_taxonomy import clean_name

GROUP = {"13": "macroinvertebrate", "10": "algae"}
LINEAGE = ("phylum", "class", "order", "family", "genus")
# Infraspecific ranks and qualifiers that end the usable part of a name. Found in the unmatched French names of the
# unlocked pool on 2026-12-08: VAR., F., FO., SUBSP., SSP., MORPHOTYPE, ABNORMAL, CF., SP., LATO-SENSU,
# STRICTO-SENSU, and words holding a digit. The others are their usual spellings.
MARKERS = frozenset({"VAR.", "VAR", "F.", "FO.", "FORMA", "FA.", "SUBSP.", "SUBSP", "SSP.", "SSP", "MORPHOTYPE",
                     "MORPH.", "MORPHE", "ABNORMAL", "TERATOLOGICAL", "CF.", "CF", "AFF.", "AFF", "SP.", "SP",
                     "SPP.", "SPP", "LATO-SENSU", "STRICTO-SENSU", "SENSU", "S.L.", "S.STR.", "GR.", "GR", "AGG.",
                     "AGG", "GROUPE", "COMPLEX", "TYPE"})
_DIGIT = re.compile(r"\d")


def b_prime_candidates(clean: str | None) -> list[str]:
    """The (b′) candidates of an already cleaned name, in order (part before the first marker, binomial, genus),
    without repeats and without the name itself."""
    if not clean or "/" in clean:
        return []
    words = clean.split()
    head = []
    for w in words:
        if w in MARKERS or _DIGIT.search(w):
            break
        head.append(w)
    out = []
    for cand in (" ".join(head), " ".join(head[:2]), " ".join(head[:1])):
        if cand and cand != clean and cand not in out:
            out.append(cand)
    return out


def parents_candidates(parents) -> list[str]:
    """Rule (b): the names of `libelles_taxons_parents`, lowest rank first. The field lists them highest first."""
    if parents is None or (isinstance(parents, float) and np.isnan(parents)) or not str(parents).strip():
        return []
    parts = [p for p in re.split(r"[|;,]", str(parents)) if p.strip()]
    return [c for c in (clean_name(p) for p in reversed(parts)) if c]


@lru_cache(maxsize=None)
def known_names(group: str) -> pd.DataFrame:
    """name_clean -> lineage of the group: `taxon_map` (harmonised h_* lineage) first, then `name_backbone`."""
    T = paths.processed("taxonomy_harmonised")
    tm = pd.read_parquet(T / "taxon_map.parquet", columns=["group", "name_clean", "h_phylum", "h_class", "h_order",
                                                           "h_family", "h_genus"])
    tm = tm[tm["group"] == group].rename(columns={f"h_{r}": r for r in LINEAGE}).drop(columns="group")
    tm = tm.dropna(subset=["name_clean"]).drop_duplicates()
    if tm["name_clean"].duplicated().any():
        raise ValueError(f"taxon_map has a name with two harmonised lineages in group {group}; the tie rule breaks")
    bb = pd.read_parquet(T / "name_backbone.parquet", columns=["group", "name_clean", *LINEAGE])
    bb = bb[(bb["group"] == group) & ~bb["name_clean"].isin(set(tm["name_clean"]))].drop(columns="group")
    bb = bb.dropna(subset=["name_clean"]).drop_duplicates()
    if bb["name_clean"].duplicated().any():
        raise ValueError(f"name_backbone has a duplicated name in group {group}; the tie rule breaks")
    out = pd.concat([tm.assign(table="taxon_map"), bb.assign(table="name_backbone")], ignore_index=True)
    return out.set_index("name_clean")


def match(name, parents, group: str, *, b_prime: bool = True, known: set | None = None) -> tuple[str | None, str]:
    """(matched name or None, rule) for one record. ``rule`` is "a", "b", "b_prime" or "c" (dropped)."""
    known = set(known_names(group).index) if known is None else known
    c = clean_name(name)
    if c and c in known:
        return c, "a"
    for p in parents_candidates(parents):
        if p in known:
            return p, "b"
    if b_prime:
        for p in b_prime_candidates(c):
            if p in known:
                return p, "b_prime"
    return None, "c"


def match_table(records: pd.DataFrame, support: str, *, b_prime: bool = True) -> pd.DataFrame:
    """Vectorised over the distinct (name, parents) pairs of ``records`` (columns `libelle_appel_taxon`,
    `libelles_taxons_parents`). Returns the records with `name` (matched name), `rule` and the lineage columns."""
    group = GROUP[str(support)]
    K = known_names(group)
    known = set(K.index)
    out = records.copy()
    out["_n"] = records["libelle_appel_taxon"].astype(str).to_numpy()
    out["_p"] = (records["libelles_taxons_parents"].fillna("").astype(str).to_numpy()
                 if "libelles_taxons_parents" in records else "")
    pairs = out[["_n", "_p"]].drop_duplicates()
    res = {(a, b): match(a, b, group, b_prime=b_prime, known=known) for a, b in pairs.itertuples(index=False)}
    keys = list(zip(out["_n"], out["_p"]))
    out["name"] = [res[k][0] for k in keys]
    out["rule"] = [res[k][1] for k in keys]
    lin = K[list(LINEAGE)].reindex(out["name"])
    for r in LINEAGE:
        out[r] = lin[r].to_numpy(object)
    return out.drop(columns=["_n", "_p"])


__all__ = ["GROUP", "LINEAGE", "MARKERS", "b_prime_candidates", "parents_candidates", "known_names", "match",
           "match_table"]
