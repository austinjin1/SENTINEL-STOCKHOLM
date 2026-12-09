# I-05 independent review: the GEO extension, the candidate writer and the guard pins, as pinned in NEON pin `17109135a345`

**Times, all from `date -u`:**
- the review started at 22:59:39Z;
- the events checks ran after pin `17109135a345` (23:05:11Z) appeared;
- the body below was first written after `date -u` printed 23:19:25Z;
- two pieces were added later: the three-point confirmation in §4 (the coordinator's follow-up) and the ssb result, marked "added".

This file's final write time is its file-system time; no write time is claimed here.

**Reviewer:** the independent Claude agent that reviewed the NEON look path, its delta, the B-fixes, Y-1 and deviations 06.

**Mode:** read-only.
- No file was edited except this one, and no registry row was written. Nothing was fitted.
- The guard probes call protected entry points that refuse before reading anything.
- No NEON test-block row and no England label was read.
- Tests ran one at a time, at 4 threads, `nice -n 15`, `python -B`, with no pytest cache.

**What I-05 asks.**
- **Arch-v2 lead rulings, I-05:** before the freeze candidate, the look guard is extended and independently reviewed.
  - Claims are per look (`M3/test`, `M3/test_b`, the M3E look).
  - The freeze pins the amendment, the rulings file, the log, every stamped deviations file, `microbe_split_lodo_x001.json`, `microbe_ea_protocol.md`, both GEO tables, `sentinel/data/microbe_geo.py` and the GEO scorer code.
- **Round-3 rulings, M6:** the review covers the GEO extension of `microbe_final.py` and the candidate writer.
- **The coordinator's checks:**
  - the GEO extension implements the stamped protocol (arch-v2 amendment §7);
  - the candidate writer pins every artefact the look needs: plan v2, `seed_rule.py`, the event maps file and the rev1 N-3 label sentence;
  - the guards refuse a test read before the freeze;
  - `microbe_final.score_events` applies every comparator and the BSS reference exactly as the development run does.

## Verdicts

| Check | Verdict |
|---|---|
| 1. The GEO extension implements the stamped protocol | **FAIL** (one blocking item, I5-1) |
| 2. The candidate writer pins every artefact the look needs | **FAIL** (I5-2, I5-4, I5-6) |
| 3. The guards refuse a test read before the freeze | **PASS** (with I5-5: claims are not per look) |
| 4. `score_events` applies every comparator and the BSS reference as the development run does | **FAIL** (I5-3): the comparators and the BSS reference match; the development run's status, Holm and claim steps are not applied at test, and the site-unit results are lost |

**Overall: FAIL.** Every item is fixable before the FREEZE, and none needs a re-fit.
- Nothing here lets a test row be read early: check 3 passes.
- The failures would make the single pass incomplete or wrong, and none can be repaired after it, because the guard forbids reading labels again once scoring rows exist.

## Findings

### Blocking (fix before the FREEZE)

**I5-1 (High). The registered time-matched sensitivity analysis is not computed.**
- **The rule.** Protocol §2.2 (`microbe_protocol.md:63`): grab chemistry joined by the ±24 h fallback (`chem_match = 'time'`) is "excluded in a sensitivity analysis". Amendment §7.3 applies it to GEO: "25 of the holdout rows per target are time-matched … The registered sensitivity analysis without time-matched rows applies."
- **The code.** No NEON scorer refers to `chem_match` or to a sensitivity analysis. I grepped `microbe_final.py`, `geo_look.py`, `evaluate.py`, `sentinel/events/` and `events_microbe.py`.
- **No waiver.** No ruling or deviation waives it.
- **Why it is blocking.** After the single pass, `assert_no_scoring_rows` forbids re-reading the labels, so the analysis can never be made later.
- **Fix.** Inside `score` and `geo_look.score`, repeat the H-M3 grab-target and H-GEO comparisons on the rows with `chem_match != 'time'`, as descriptive rows. Add a test.

**I5-2 (High). The candidate never emits `event_maps`, which `score_events` reads.**
- `score_events` opens `fr["event_maps"]` (`microbe_final.py:278`).
- The candidate writer adds `microbe_event_maps.json` to `artifacts` when the file exists (`:266-267`), but never writes an `event_maps` key (`:337-375`).
- So unless the lead adds the key by hand, the look's event track fails on a `KeyError`. It is caught and recorded as "event track not run", and the track is lost for the single pass.
- **Fix.** Emit `"event_maps": "docs/preregistration/microbe_event_maps.json"` with its sha256. Have `score_events` (or the pre-claim check) refuse a freeze without it when the maps file exists.

**I5-3 (High). `score_events` does not do what the development run does after the comparisons, and it loses the site unit.**
- **The development run** (`events_microbe.py`):
  - it gives each event a status (inferential, borderline or descriptive) from `power_flag`;
  - it applies Holm across the inferential events per comparator and unit;
  - it makes a claim only when both units are Holm-rejected and ΔBrier < 0 (protocol §6, "Claim wording").
- **At test** (`microbe_final.py:273-317`):
  - none of the three is applied;
  - the registry row logs the paired ΔBrier of the domain unit only (`"paired": {c: v["domain"]["delta_brier"]}`);
  - the function returns only the event codes.
- So the site-unit paired results, which every claim needs, are not recorded anywhere, and no claim can be computed after the pass.
- **What matches.**
  - The comparator set is right: M\*, the concrete `tier0_best` model, `rf_clr`, the strongest community model, the L2-logistic climatology and the constant prevalence.
  - The BSS reference is right: the L2-logistic.
  - The frozen σ, Platt and climatology fits are right.
- **Fix.** Port the development run's status, Holm and claim steps, unchanged, into `score_events`. Log both units' paired ΔBrier and ΔAUPRC per comparator, and write the full record (for example into `SCORED.json`'s summary). Add a test.

**I5-4 (Medium). The rev1 N-3 label sentence is not in the NEON look or the candidate.**
- Deviations 06 §4 and ruling D6-4 say every label text, NEON and England, carries the sentence verbatim.
- England has it (`microbe_ea_final.LABEL_TEXT`). No NEON file does (grep of `sentinel/models/microbe/`, `microbe_final.py`, the candidate writer and `sentinel/events/`).
- **Fix.** Add it to the NEON label rows (`hm3_label_eligible`, the H-GEO rows) and the event rows. Let the candidate carry it, so the FREEZE pins the text.

**I5-6 (Low). `GOVERNING` misses stamped deviations files that I-05 names ("every stamped deviations file").**
- **Missing:**
  - `microbe_round3_deviations_03.md` and its lead rulings;
  - `microbe_round3_deviations_04.md` and its lead rulings;
  - `microbe_round3_deviations_05.md` (stamp row `59f169e2047d`; deviations 06 says "every other point of 05 stands");
  - the original no-TabPFN ruling, whose rule rev1 keeps.
- `stamp_rows` also lacks deviations 03 to 05.
- **Also.** The governing hashes are recorded in `governing_sha256` but not verified before the claim. `verify_artifacts` checks only `artifacts`. Verifying them, or moving them into `artifacts`, would make the pin enforceable.

### Non-blocking

**I5-5 (Medium). Claims are not per look.**
- `claim()` refuses when the registry holds any M3 test row of any look (`testlook.py:275-277`, `test_rows()` with no look).
- That refuses a premature or repeated read, which is the safe direction. But it also makes `M3/test_b` unclaimable once `M3/test` has run, although the candidate lists `M3/test_b` as a registered secondary look and I-05 says "claims are per look".
- **Fix.** Check `test_rows(look)` for the claimed look. If one test row per look must also be excluded, refuse only while another look's claim is open or unsealed. Add the guard test.

**Info.**
- `geo_look.py:36` still says the module does not compute the strongest-simple-baseline comparisons. It does (deviations 02).
- The reserve route is "descriptive" for GEO (§7.4), but GEO is not predicted on it at all. Record this, or add the descriptive report.
- The candidate writer silently drops any listed artefact that does not exist (`:268-269`). Only the power file and the event maps have pending entries. A pending entry for every missing listed file would be safer.
- `geo_look.score` skips a target with fewer than 10 finite labels (`:191`), which would shrink the Holm family. With 210–214 holdout labels per target this cannot happen.

## 1. The GEO extension against amendment §7: FAIL (I5-1; everything else holds)

| Protocol item | Code | Holds |
|---|---|---|
| §7.1 targets, transforms, floors | `microbe_geo.GEO`: every target, column, transform and floor as tabled | yes |
| §7.2 the development loader refuses protected ids; the protected file is read only by the scorer under the claim | `load_dev_targets` (refuses ids, and a leaked table); `load_protected_labels` (`require_claim_for_root`); `geo_look.scoring_labels` (sealed, unscored, not aborted, host and freeze sha) | yes |
| §7.2 the build reproduces the Appendix A.1 counts | `tests/test_microbe_archv2.py` (`A1_DEV`, `geo_counts.json`) | yes |
| §7.3 underpowered flags | `geo_look.underpowered()` from the pinned power file, on every row | yes |
| §7.3 sensitivity analysis without time-matched rows | absent | **no (I5-1)** |
| §7.4 H-GEO: beat `tier0_best` and the stronger RF/XGB genus model; B = 2,000; site and domain units; Holm across 8; every comparison; ≥ 2 targets | `geo_look.score:172-259`; refs by role (B-1); `n_pass >= 2` | yes |
| §7.4 a label needs the strongest simple baseline on both units | `ssb_compare` and the B4 seeds give `label_eligible` | yes |
| §7.4 reserve descriptive; all 8 targets reported | timeout only; reserve not reported (Info) | yes, with the note |
| §7.7 same look, sealed with H-M3 | `predict_and_seal` runs GEO inside the claim before `seal_predictions` | yes |
| §7.7 the code hash covers the GEO scorer; both GEO tables pinned | `geo_look.py` and `microbe_geo.py` are in `frozen_files()`; the `microbe_wq_geo` data pin covers `dev_targets.parquet`, `protected_labels.parquet` and `ids.json` | yes |
| §7.7 kill rule: a required G comparator unfinished | the candidate's pending item "family-G comparators without a full development table" | yes |

**Calls in `microbe_final.py`.**
- GEO labels are read once, before any scoring row (`:131-141`).
- The H-GEO rows follow the H-M3 rows.
- A GEO failure is recorded (`geo_family_not_scored`) and never fails the primary look (`:254-263`).

## 2. The candidate writer: FAIL (I5-2, I5-4, I5-6)

**Pinned in `artifacts`** (and so verified by `verify_artifacts` before the claim):
- both split files;
- both tier-0 choices;
- the GEO power file;
- `microbe_prefit.py`, `microbe_code_pin.py`, `microbe_prefit_close.py`, `prefit_look.py`;
- plan v1 and **plan v2**;
- `prefit_extra.py` and its script;
- **`seed_rule.py`**;
- the main and extra manifests;
- the closed record, when present;
- **the event maps file, when present.** Today it is absent, and it is a pending item.

**Also pinned.**
- **Data pins:** `microbe_wq`, `microbe_wq_v1`, `microbe_wq_geo` (both GEO tables).
- **The scoring-code hash:** the import closure of the scorer entry points, plus `sentinel/models/microbe/*.py`. It covers `geo_look.py`, `microbe_geo.py`, `seed_rule.py`, the events modules and `microbe_final.py`.

**Missing or unenforced:**
- the `event_maps` key (I5-2);
- the N-3 sentence (I5-4);
- several governing files, and no verification of the governing hashes (I5-6).

## 3. The guards: PASS (refusal before the freeze), with I5-5

**Probes** (each refuses before reading anything; 23:12:25Z):

| Call | Result |
|---|---|
| `load_freeze()` with no `FREEZE_microbe.json` | refused |
| `load_freeze()` of the candidate file | refused |
| `require_open_claim()` | refused |
| `load_design(allow_holdout=True)` | refused |
| `microbe_geo.load_protected_labels()` | refused |
| `geo_look.scoring_labels("M3/test", …)` | refused |
| `check_sealed("M3/test")` | refused |

- The real registry holds 0 M3 test rows, and there is no `test_looks/`.
- **How a read is gated.** A claim needs the lead-written FREEZE: `status FROZEN`, `authorised_by`, no candidate marker, the split and code hashes. Holdout access needs that process's open claim, and it closes at the seal. A synthetic root is exempt only under four strict conditions.
- **Raw readers** of `processed/microbe_wq/samples.parquet` outside the look use development rows only, or label-free columns only:
  - `fuse_tiers.micro_events`;
  - `events_feasibility_multi.microbe`.
- **Guard tests:** `test_microbe_testlook.py` and `test_microbe_geo_look.py` pass (within the 75 below).

## 4. `score_events` against the development run: FAIL (I5-3)

**The coordinator's three points all match the development run exactly.**
- **Every comparator.** The maps writer freezes, per event:
  - M\*;
  - §5.1(a), the concrete `tier0_best` model (its OOF checked equal to `tier0_best`'s);
  - §5.1(b), `rf_clr`;
  - §5.1(c), the strongest community model by the candidate writer's own rule;
  - §5.2, the L2-logistic climatology and the constant prevalence.

  `score_events` pairs M\* against each of them at both units.

  The development run also pairs against the other genus models (`rf_clr_tuned`, `xgb_clr`, `xgb_clr_tuned`). Holm is per comparator, so the protocol's set at test changes no comparator's family.
- **The |slope| > 20 rule.**
  - Development (`_platt_crossfit`, per domain) and test (`score_events`, on the frozen map) use the same test: if the Platt slope is non-finite or `|a| > PLATT_MAX_SLOPE` (20), or the intercept is non-finite, the raw probability is used.
  - `frozen_maps` stores the map unchanged, so the rule applies at test, as in development.
- **The BSS reference.** It is the L2-logistic climatology in both: `p_ref=clim` in development, `p_ref=pc["event_climatology"]` at test.

**What does not match**, which is I5-3: after the comparisons, the development run assigns the event status, applies Holm and decides the claims, and it keeps both units. The test pass does none of these, and records the domain unit only.

**The intermediate pin.** `72095345c247` (23:04:37Z) was superseded before use by `17109135a345` (23:05:11Z). It differs only in `scripts/eval/events_microbe.py` (the 4-thread cap, as the coordinator says). It was not verified.

| Step | Development (`events_microbe.py`) | Test (`score_events`) |
|---|---|---|
| Derived probabilities | LODO σ and cross-fitted Platt (protocol §4.1) | frozen σ and Platt from all development OOF (§4.1 "Frozen for the test"); the same degenerate-map rule | 
| Comparators | `tier0_best`, `rf_clr`, the genus models, the per-fold L2-logistic, the training-fold prevalence | the concrete `tier0_best` model, `rf_clr`, the strongest community model, the frozen L2-logistic, the constant development prevalence (lead approval; maps writer) |
| BSS reference | the L2-logistic climatology | the frozen L2-logistic |
| Rows | finite label, every probability and the climatology | finite label and every probability |
| Paired ΔBrier, ΔAUPRC | both units, B = 2,000 | both units, B = 2,000 (the default) |
| Status, Holm, claim | yes | **no** |
| Site-unit paired results recorded | yes | **no** |

**What matches.**
- The frozen climatology is the same pipeline as the per-fold one: C from {0.01, 0.1, 1, 10} by site-grouped inner CV, on the same context features.
- It is fitted on development rows only. Test step 1 checks that every context row it reads is a development row, and that changing the holdout rows changes nothing.
- The concrete tier-0 models of the event targets (`global_mean`, `context_ridge`) are among the sealed P models.

## Tests (current tree, pin `17109135a345`)

- **Quick group: 75 passed**, exit 0 (23:07:52Z–23:11:10Z). It covered:
  - `test_microbe_event_maps.py`, `test_microbe_dev06_neon.py`, `test_microbe_prefit_look.py`, `test_microbe_prefit_extra.py`;
  - the guard tests `test_microbe_testlook.py` and `test_microbe_geo_look.py`;
  - `test_events.py`.
- **The four event-maps tests fail on the previous code** (23:11:29Z–23:11:35Z): no `frozen_climatology`, and no maps writer.
- **`test_microbe_ssb_scoring.py`:** **5 passed**, exit 0 (23:11:41Z–23:24:18Z, from the log's `date` lines; added).

Scratch: `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/p24/`.
