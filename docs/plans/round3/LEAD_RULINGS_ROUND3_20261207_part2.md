# Round 3: lead rulings, part 2 (2026-12-07)

Part 1 (`LEAD_RULINGS_ROUND3_20261207.md`, sha256 `d27480bd…`) is frozen read-only. This file adds:
- rulings on the M2 and M7 plans;
- clarifications that arose from the phase-2 reports;
- the user's decisions of 2026-12-07.

Where the two conflict, this file governs.

## C. User decisions and directive (2026-12-07)

**C1. Pushes.** The user gives a standing OK for the lead to commit, and to push GitHub `v2-rebuild` plus the HF mirror,
at every freeze and milestone, with notice to the user each time. Freezes need no further user approval for the push.

**C2. TabPFN.**
- TabPFN-2.5 and 3.5 weights (non-commercial licences) are used as **comparators only**.
- **BioPFN is dropped.** No SENTINEL model, ensemble that SENTINEL is credited with, or Console feature may depend on
  non-commercial weights.
- TabPFN **v2** may stay an ensemble member only if the licence on its weights is verified as permissive and recorded
  in `docs/licenses.md`. Otherwise it too is comparator-only.

**C3. Optional items.**
- The NEON token already stored is valid (checked 2026-12-07), and the user OKs the NEON dissolved-gas download.
- The user is creating a Copernicus CDS account; its key goes in `~/.cdsapirc`, never in chat.
- The TRIDENT-2 PDF is optional: M4 settled D9 from TRIDENT-2's code.

**C4. User directive:** *"i need these models to be SOTA or competitive or first of its kind, best is the last type,
models that can use never before used ecological signatures."* Rule FIC implements it.

## FIC. The first-in-class route (new)

1. **The route is fixed at the stamp.** At the stamp, each labelled track gets one route:
   - **SOTA**, when a published method exists for the exact task under comparable evaluation. That method is then a
     mandatory comparator.
   - **First-in-class (§15.1)**, when a dated novelty check in `docs/novelty_checks/` finds none.
2. **The route never changes later.** It cannot change after any validation number on the track exists. A task is
   never redefined to escape a strong baseline (§15.5 item 3).
3. **The bar against baselines stays.** First-in-class still requires beating every applicable baseline with a CI
   excluding 0, including:
   - the tuned GBM given *the same inputs and the same new signal* (parity, A4);
   - the matched baseline-only ensemble control.

   The route removes only the published-method comparator, and only when none exists.
4. **Prefer new ecological signatures.** Each amendment names:
   - the ecological signature its candidate uses that no published method has used for the task;
   - why a GBM cannot exploit it;
   - the ablation that switches it off.

   Examples:
   - diel oxygen, temperature and conductance cycles;
   - whole multi-taxon assemblages;
   - ASV sequence information for unseen taxa;
   - a lake's multi-year, multi-sensor image history;
   - learned thermal-inertia physics;
   - the NOEC/LOEC dose-response bracket.
5. **The novelty check's form.** It is a dated file listing:
   - the queries, the databases and the date;
   - the closest prior art, with links;
   - why that prior art is not the same task under comparable evaluation.

   Sources must be ones someone actually opened (A6).

## D. Clarifications of part 1

**D1. Scope of A3.**
- A3 governs **new round-3 tracks and families only**, **per cell** (target × track). A cell whose MDE at icc 1.0 is
  above its committed effect is descriptive.
- Tracks stamped before round 3 keep their stamped criteria. For example, M3's H3 England track keeps them, plus the
  tightenings approved in part 1.

**D2. Erratum to A4.** The "lesson from M5-X" sentence is wrong. The M5 agent found that no target had more than
53,431 labelled training rows, so the 60k cap never bound a GBM or RF comparator. Only TabPFN's 6k cap bound
(registry `bioassess_round3/cap_counts`, e.g. `3404a8ce8330`). The A4 parity rule itself stands.

**D3. A5 and re-implementations.** If no published code that someone has opened can run on our inputs, a faithful
re-implementation counts as the published comparator, provided:
- it follows the paper's architecture and training recipe, with every deviation listed;
- an independent reviewer checks it before the first fit;
- any claim names it "re-implemented after <paper>".

**D4. Home GPUs.** As in part 1 A8, with M2 on GPU 3 and M7 on GPU 9. Idle GPUs may be borrowed for ≤ 2 h jobs.

## E. M2 SENTINEL-Orbit

**E1. R-07/R-08/B-02.**

| Change | Ruling |
|---|---|
| `MIN_COMMON_ROWS = 20` | Approved |
| `ScoreFloorError` | Approved |
| Per-stratum containment | Approved |
| All-or-nothing registration | Approved |
| `SKIP_VALUE = 0.0` | **Not approved.** A 0.0 MdSA row reads as a perfect score to any consumer. |

- A skipped cell is written as `value = NaN`, with an explicit `skipped: true` field and a reason. No skipped cell is
  ever written as 0.0.
- M2 makes this change, then regenerates the candidate under E2.

**E2. Import closure: option (i).**
- Add the look's full runtime import closure to the frozen set. It includes:
  - `sentinel/data/matchups.py`;
  - `sentinel/core/paths.py`;
  - `sentinel/core/registry.py`;
  - `sentinel/models/sonde/guard.py`;
  - every module imported at look time.
- The candidate is regenerated anyway for E1, so one regeneration and **one independent re-review** cover both changes.
  The lead commissions the re-review.
- M2 then writes one script-file binding row: selection ↔ candidate sha ↔ scoring-code sha. It cites `3c3cbefee051`
  as stale.
- M2 also writes one dry-run index row naming each of the three sets.

**E3. The headline v1 look is taken; it is not moot.**
- The round-3 amendment is stamped **before** the `M2/test` claim, as R-22 requires.
- v1 keeps its stamped comparator families. The expanded set is reported descriptively.

**E4. Test-L reserved now.** The reservation is in `docs/plans/round3/RESERVATIONS_ROUND3.md`.
`sota_campaign.md` is not edited: its sha256 is pinned by the M5-X freeze records and by the M4 and M6 round-3
amendments, and it is now read-only. The reservation:
- **Test-L itself:** AquaCorr Landsat rows of test-role US water bodies dated ≤ 2023, with the exclusions of M2 plan
  §7.1.
- **S2 exclusion:** every AquaCorr S2 row of a test-role lake dated ≤ 2023 is excluded from every training set.

**E5. Label eligibility.** H2-S Secchi on Test-S is a label-eligible scoped endpoint, as R-17, R-17a and R-18 say.

**E6. `dev_v6a` approved.** AquaCorr training rows, the stated label rule, a 5 GB derived cap and no imagery.

**E7. Atlas comparators.**
- Atlas faces the expanded parity set: MDN_B on ACOLITE, and the GBM with ACOLITE and history features.
- Route under FIC: Secchi and chl-a with a same-lake multi-date set context are first-in-class candidates only if the
  dated novelty check supports it. Otherwise SOTA against MDN_B and the MDN_B+GBM average (R-10).

**E8. Arms.**

| Arm | Ruling |
|---|---|
| A0 (3 GPU-h) | GO |
| A1 (16 GPU-h) | GO |
| SatWQ-Atlas (25–30 GPU-h) | GO |
| A2, A3, A4 | KILLED |
| Archive-SSL | Not funded this round |
| SceneRef | Stays gated |

**E9. W6 (WQP loader).** Do not edit the pinned `load_wqp`. Add a **new versioned function**, `load_wqp_v2`, that
excludes `_qc_rejects` and `_unmapped` files and de-duplicates same-day duplicate stations.
- New tracks (Atlas, Test-L, M7 TF25) use v2.
- Pinned tracks keep v1 until they are sealed.
- M2 implements it in a new module, the lead reviews it, and every consumer opts in by name.

## F. M7 SENTINEL-Lite

**F1. Allocation.**
- **GO** on the TF25 build (CPU) plus candidate 1 ANCHOR-CF, about 2.5 GPU-h on GPU 9.
- **GO** on candidate 2 WaterMAE (about 4.4 GPU-h) as a descriptive science test of the colour-preserving
  unlabelled-data signature.
- Candidates 3 (RiverLite) and 4 (DISTIL-Lite): gates and counts only.

**F2. TF25.**
- **(a) Allowed.** TF25 may use WQP rows dated 2024 onward under these conditions:
  - labels are read only inside M7's sealed look;
  - every M2 test-role water body is excluded;
  - no Sentinel-2-input model is scored on them;
  - **no workstream trains or tunes on any 2024+ WQP row until both the M2 headline look and the TF25 look are done.**

  The lead notifies M2, M1 and M6.
- **(b)** The spent 4-state test water bodies are excluded from the primary. Their new rows may form a descriptive
  stratum.
- **(c)** Test-N and `test_p2` water bodies are excluded.
- **(d)** The exclusion list and floors in §6.0 are pinned in the amendment.

**F3. Comparators and effects.**

| Item | Ruling |
|---|---|
| (a) Comparator rule | Per target, "both strongest" (published + simple), with Holm across targets |
| (b) S11 | An attribution control, not a gate |
| (c) Location-aware carrier | Yes: H1 includes the parity GBM for a location-aware carrier |
| (d) P3a learning-rate instability | A fixed, pre-declared schedule, with every run reported |
| (e) Re-implementations | P2a/P2b and P3a/P3b satisfy A5 under D3 above |
| (f) Committed effects | Secchi 3.5, turbidity 8, TSS 8 MdSA points, **accepted with the ordering disclosure**: they were set by a fixed 10%-relative principle, above measured noise, after the power estimates existed |

**F4. Selection unit.** The per-seed mean is approved as designed.

**F5. Caches and disk.**
- Delete the about 3.3 GB of superseded caches only if no stamp or freeze record pins them and they can be rebuilt.
  List them in a deletion record first.
- Derived caches do not count toward the 10 GB new-data cap. The 60 GB floor applies.

**F6. Code review.** The lead commissions an independent review of the `litev2` code paths before the first fit.

**F7. NAIP licence.**
- Record NAIP 2024–25 in `docs/licenses.md` as public domain (USDA FSA), citing the USDA statement someone actually
  opened.
- The Planetary Computer "proprietary" field is a catalogue label. Note it.

**F8. Other requests.**
- Reading the sealed Test-A artefacts for descriptive rows is OK. It is never a re-claim.
- RESULTS.md edits go through the A9 backlog file, not by editing RESULTS.md directly.
- The lead does all chmods.

## G. Other workstreams (answers to their phase-2 reports)

**G1. M1.**
- **RQ-1:** training on WY2008–2023 for SONDE-HX is approved. It amends L3 for this track only. No reserved, test-role
  or 2023-10-01+ rows are used.
- **RQ-2:** the 0.015 committed effect is approved.
- **RQ-4:** M1-N DV joins the single joint look as **descriptive** only, because it cannot be powered (16–24 HUC4).
  M1-H hourly carries the family.

**G2. M3.**
- **R3-A:** under D1 it is a new family and therefore descriptive. H3 England keeps its stamped criteria and stays
  M3's label route.
- **M\* tie:** confirmed; the tie goes to the primary track.
- **SILVA:**
  - verify its licence and record it in `docs/licenses.md`;
  - give its size;
  - download only within the 5 GB cap.
- **Event-track comparators:** ruled at the stamp of `microbe_round3_amendment.md`.

**G3. M4.**
- T8 is defined a priori: species with ≥ 5 rows, 40 % held out, *k* = 5, giving MDE 0.0463. This is accepted, because
  it is label-free and fixed before any fit. If the frozen draw misses 0.05, T8 reverts to descriptive.
- Build MMoE and the published arms now on GPUs 4–5.
- The C2 deviation record (`docs/records/chemtox_c2_deviation_2026-12-07.md`) is noted. The derived unit cut on T6
  is accepted.

**G4. M5.**
- A3 applies per cell (D1).
- TabPFN follows C2: v2 is an ensemble member only if its licence is verified as permissive. BioPFN is dropped.
- Under FIC, the route for "leave-region-out water chemistry from joint invertebrate + diatom assemblages" is
  first-in-class if the dated novelty check holds. Your plan reports none found.

**G5. M6.** Under FIC, δ-A2S-T zero-shot England transfer is first-in-class if the dated novelty check holds. Your plan
reports no prior art found.
