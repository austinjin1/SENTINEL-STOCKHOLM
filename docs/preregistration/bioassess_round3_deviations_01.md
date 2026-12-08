# SENTINEL-Biota (registry `bioassess`): round-3 deviation 01, taxon-name rule (b′)

**What this is.**
- A deviation from protocol §3 ("Taxonomy", rules (a)–(c)), approved by the lead on 2026-12-08 (option 2 of the M5
  report of 2026-12-07 23:35 EST). It takes effect when the lead stamps this file.
- It is written before G4, from **taxon names only**. No label, no chemistry value and no locked file was read for it.
- **No French development number exists**, of any model.

## 1. Why

Protocol §3 matches SANDRE taxon names to `taxonomy_harmonised`:
- **(a)** by the exact name;
- **(b)** failing that, by the lowest-rank name in `libelles_taxons_parents`;
- **(c)** failing that, the record is dropped.

In the delivered records, `libelles_taxons_parents` is **empty in every record** (share non-empty 0.0, both supports),
so rule (b) can never apply. Under the stamped rules, diatoms match 80.3 % of individuals, below the protocol's 90 %
line ("the lead is told before G4"). Most misses are infraspecific or provisional names, such as "Eunotia incisa var.
incisa" or "Nitzschia 1_ATLAS_RÉUNION_2019". Their parent is written in the name itself.

## 2. The rule (deterministic)

Implemented in `sentinel/models/bioassess/ftaxa.py` (`match`, `match_table`, `b_prime_candidates`).

**Known names.** A known name is a `name_clean` of the record's own group:
- support 13 → `macroinvertebrate`;
- support 10 → `algae`.

It is looked up first in `taxon_map` (with its harmonised lineage `h_phylum` … `h_genus`), then in `name_backbone`
(lineage `phylum` … `genus`).

**Order.** The first candidate that is a known name wins:
1. **(a)** the full name after `bio_taxonomy.clean_name` (unchanged);
2. **(b)** the names of `libelles_taxons_parents`, lowest rank first (unchanged; inert while the field is empty);
3. **(b′), new.** Candidates derived from the cleaned name, in this order:
   1. the part before the first **marker**;
   2. the **binomial**, i.e. the first two words of that part;
   3. the **genus**, i.e. its first word.

   A candidate equal to the name itself, or already tried, is skipped.
4. **(c)** otherwise the record is dropped, for every model alike (unchanged).

**Markers** (a word that ends the usable part of the name).
- **Found in the unmatched names of the unlocked pool on 2026-12-08:** `VAR.`, `F.`, `FO.`, `SUBSP.`, `SSP.`,
  `MORPHOTYPE`, `ABNORMAL`, `CF.`, `SP.`, `LATO-SENSU`, `STRICTO-SENSU`, and any word holding a digit (provisional
  names such as `1`, `2`, `1_ATLAS_RÉUNION_2019`).
- **Their usual other spellings, listed so the rule is closed:** `VAR`, `FORMA`, `FA.`, `SUBSP`, `SSP`, `MORPH.`,
  `MORPHE`, `TERATOLOGICAL`, `CF`, `AFF.`, `AFF`, `SP`, `SPP.`, `SPP`, `SENSU`, `S.L.`, `S.STR.`, `GR.`, `GR`,
  `AGG.`, `AGG`, `GROUPE`, `COMPLEX`, `TYPE`.
- `clean_name` already strips these qualifiers when they end a name. (b′) handles them in the middle.

**Consequences, stated so nothing is implicit:**
- `cf.`, `aff.` and `sp.` are never promoted to a species. "Navicula cf. cryptocephala" goes to the genus
  "NAVICULA", not to "NAVICULA CRYPTOCEPHALA".
- A name holding `/` (two alternative taxa, e.g. "Baetis/Centroptilum") gets **no** (b′) candidate. It stays at
  (a), else (c).
- **Abundance is carried up** to the matched name, as rule (b) does. The design builders sum the counts of an
  operation's records that map to the same name.

**Ties and homonyms.**
- **Across groups.** A candidate can match only a name of the record's own group, so a string naming an animal genus
  and an algal genus never matches across groups.
- **Within a group, one lineage per name:**
  - `name_backbone` is keyed by group|name;
  - in `taxon_map`, no `name_clean` has two harmonised lineages. Measured 2026-12-08: 0 of 3,166 macroinvertebrate
    names and 0 of 3,631 algae names.
  - `ftaxa.known_names` re-checks both and **refuses** if this ever changes.
- **Name in both tables.** It takes the `taxon_map` lineage.
- **Result.** With the fixed candidate order, the result is a pure function of the name string and the two tables:
  deterministic and independent of record order (§5).

## 3. Scope: identical for every model and every data source

The design builders apply the rule once. Every model and every comparator then reads the same tokens.

| Source | Use |
|---|---|
| **French development rows** (unlocked, ≤ 2021) | `ftaxa.match` on `libelle_appel_taxon` / `libelles_taxons_parents` |
| **French test rows** (locked inputs, at the look) | The same function, in the look's design builder |
| **UK training rows** | UK taxa reach the design through `taxon_map` by source taxon id. Each in-group UK taxon's `name_clean` is returned by `ftaxa.match` through rule (a). **(b′) changes no UK token:** 0 of 1,872 invertebrate and 0 of 1,203 diatom in-group taxa (row `be91202006fc`). The UK design (`ukdev/design.pkl`) and every UK comparator unit are therefore unchanged. The 191,594 invertebrate-sample and 354 diatom-sample records of other groups (macrophytes, fish, other algae) stay excluded, as before |

## 4. Match rates on the unlocked pool

Operations ≤ 2021-12-31, from 2007-01-01; result type 1 (count); qualification ≠ 2.

| Support | Basis | Stamped rules (a)–(c) | Row | With (b′) | Row |
|---|---|---|---|---|---|
| 13, invertebrates | records | 91.77 % | `1aafd2572a16` | 94.99 % | `884aaf827fce` |
| 13, invertebrates | individuals | 95.96 % | `ad1db7c06ba7` | 98.22 % | `42d7271f859c` |
| 10, diatoms | records | 70.81 % | `f79b79af3dc9` | 95.70 % | `8e53bfa97156` |
| 10, diatoms | individuals | 80.30 % | `b5ef149603fa` | 98.20 % | `64032b6f5c3f` |

Records by rule:

| Support | (a) | (b′) | (c), dropped |
|---|---|---|---|
| 13 | 4,861,522 | 170,221 | 265,611 |
| 10 | 1,504,438 | 528,808 | 91,313 |

The (b′) script re-computes the stamped-rule shares with `ftaxa` and stops unless they equal the four stamped-rule
rows.

**Outputs:**
- `$RUNS/bioassess/round3/g4/taxa_match.json` (sha256 `c6c962e0…`, stamped rules);
- `$RUNS/bioassess/round3/g4/taxa_match_bprime.json` (sha256 `02c57020…`).

## 5. Residual unmatched names: rule (c), dropped for every model

These names are absent from the UK/US-built tables at every (b′) level, so they are dropped, as the stamped rule (c)
already does. Most are continental-European genera or recent diatom genera with no entry in the tables, or
subfamilies whose family cannot be read from the name string. They are about 1.8 % of individuals in each support.

**Support 13: top 20 by individuals (330 distinct names in all).**

| Name | Records | Individuals |
|---|---|---|
| Oligoplectrum | 5,043 | 939,238 |
| Dupophilus | 29,097 | 754,979 |
| Limnephilinae | 43,600 | 657,790 |
| Bythiospeum | 399 | 225,749 |
| Oligoplectrum maculatum | 635 | 178,591 |
| Euleuctra | 10,410 | 134,907 |
| Normandia | 7,047 | 109,163 |
| Euleuctra geniculata | 5,793 | 89,666 |
| Onychogomphus | 25,354 | 88,353 |
| Habroleptoides | 7,980 | 70,562 |
| Potamanthus | 6,081 | 67,437 |
| Atyaephyra | 2,886 | 65,871 |
| Torleya | 5,699 | 61,722 |
| Stenophylacini-chaetopterygini | 6,918 | 60,415 |
| Corixinae | 7,194 | 50,649 |
| Ecnomus | 5,421 | 48,382 |
| Bythinella | 3,397 | 45,707 |
| Agapetinae | 2,379 | 44,381 |
| Nemathelmintha | 13,796 | 44,141 |
| Drusinae | 5,319 | 40,634 |

**Support 10: top 20 by individuals (682 distinct names in all).**

| Name | Records | Individuals |
|---|---|---|
| Eolimna subminuscula | 12,889 | 140,198 |
| Platessa oblongella | 1,117 | 41,435 |
| Adlafia lange-bertalotii | 2,791 | 24,206 |
| Eolimna comperei | 1,344 | 13,346 |
| Abnormal diatom valve | 4,068 | 12,240 |
| Eolimna rhombelliptica | 1,326 | 9,308 |
| Platessa | 1,054 | 7,005 |
| Eolimna | 1,011 | 5,913 |
| Humidophila contenta | 1,318 | 5,677 |
| Bacillariophyta | 1,191 | 5,307 |
| Praestephanos triporus | 925 | 5,037 |
| Platessa bahlsii | 789 | 4,713 |
| Platessa hustedtii | 794 | 4,405 |
| Adlafia | 856 | 4,342 |
| Chamaepinnularia evanida | 989 | 4,148 |
| Parlibellus protractus | 1,273 | 3,473 |
| Platessa saxonica | 145 | 3,268 |
| Parlibellus protractoides | 936 | 2,803 |
| Pseudofallacia monoculata | 1,213 | 2,627 |
| Pantocsekiella costei | 223 | 2,433 |

No further fallback is added. A family, subfamily or synonym look-up would need a taxonomic source beyond the
stamped tables, and this deviation keeps to names and those tables only.

## 6. Tests

`tests/test_bioassess_f_taxa.py`: 14 tests, all passed on 2026-12-08 (`sentinel2`).
- **The candidate chain** on 11 cases: variety, forma with "abnormal", cf., sp. with a number, Réunion atlas number,
  trinomial, lato-sensu, subspecies with morphotype, one-word name, slash name, missing name.
- **The rule order and the group restriction.** (a) before (b) before (b′); (b′) is switched off by `b_prime=False`;
  a homonym of the other group never matches.
- **Determinism and order independence.** 400 synthetic records, 5 random permutations. Every record gets the same
  matched name and rule, and the per-operation token sums (abundance carried up) are identical.
- **The real tables keep one lineage per name** (the tie rule's premise).

## 7. Files (sha256 at writing)

| File | sha256 |
|---|---|
| `sentinel/models/bioassess/ftaxa.py` | `f0e9b25015cab3657a70e4b7c5b4e094c30d209519fc8c48167f26f942747dad` |
| `scripts/eval/bioassess_f_taxa_bprime.py` | `77e0d6f3d37075e3f6cdc7cdf75c7138cdcda4cda0bc0f47b3030c87b1babc06` |
| `scripts/eval/bioassess_f_taxa_match.py` | `59d9d9898022ca853b94ce2c3f5f5f8c7dee29271246e7916dc476f583c5f279` |
| `tests/test_bioassess_f_taxa.py` | `4ae24300cf34798a0285c76fde2fe5b0c3ae5084d7efd1dfaa0e25484280d716` |
| `$RUNS/bioassess/round3/g4/taxa_match.json` | `c6c962e04e51b1ebbf2347a4cc85ea9697ff68c451c3dd23a3deb4431f6c5ef5` |
| `$RUNS/bioassess/round3/g4/taxa_match_bprime.json` | `02c57020b2db0914de5e4ac3b2942683e75996a74236b8fa3a6d9f93c35938f0` |

These code files are also pinned in the next code-pin entry (addendum_03), which the French design builder will run
under.

Written 2026-12-08T04:43Z by the M5 workstream (bioassess).
