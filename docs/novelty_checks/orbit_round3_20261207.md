# Novelty check — SENTINEL-Orbit (M2), round 3, 2026-12-07

**Purpose.** The dated check that rule FIC (lead rulings round 3 part 2, §FIC item 5) requires before a route is
fixed at the stamp of `docs/preregistration/orbit_round3_amendment.md`.

It supplements three earlier files:
- `docs/novelty_checks/orbit_2026-10-24.md` (base targets);
- `docs/novelty_checks/orbit_trackN_2026-11-10.md` (TP, TN, DOC);
- `docs/plans/round3/M2_round3_plan.md` §4.

## How the check was done

| Item | Detail |
|---|---|
| Date | 2026-12-07, about 15:05–15:40 EST |
| Who | One literature helper of the M2 workstream, under the round-3 brief's one-helper rule. It used WebSearch and WebFetch. Its notes are in the session scratchpad `…/scratchpad/m2r3/lit/notes.md` |
| Databases | general web search; arXiv abstract pages; publisher pages (Frontiers, MDPI, NeurIPS / ICML virtual sites); NASA NTRS and NSF PAR full texts; GitHub; Zenodo; PANGAEA; EDI via DataONE (the EDI portal itself was blocked) |
| Blocked or not done | ScienceDirect, OpenReview (bot check) and the EDI portal were blocked. No Scholar, Scopus or Web of Science query was run. The session's search budget ran out partway; after that only known URLs were opened |
| Tags | **[V]**: the page, abstract or PDF was opened this session. **[U]**: snippet or secondary source only. Per A6, a [U] item supports no claim, kill or comparator |

**Query topics.** The exact strings were not logged; these are the helper's own topic descriptions.
- (a) set or attention models over a lake's other acquisitions for single-date retrieval (5 queries);
- (b) multi-sensor fusion (S2, Landsat 8/9, OLCI, HLS) for lake water quality (4);
- (c) atmospheric-correction-uncertainty or multi-processor inputs (4);
- (d) shoreline / land / adjacency context as learned inputs (2);
- (e) self-supervised pretraining on S2 water archives (4);
- (f) lake embeddings or meta-learning for unmonitored lakes (3);
- MDN updates for 2024–26 (MDN-STREAM, PACE);
- deep and foundation models for inland chl-a, TSS, turbidity and Secchi.

**Queries that returned nothing relevant:**
- set transformer or DeepSets combined with water quality;
- same-lake temporal attention for retrieval;
- AlphaEarth for chl-a or turbidity;
- named EO foundation models (Prithvi-EO-2.0, Clay, SatMAE, Galileo, Copernicus-FM, SSL4EO) on inland water quality
  (2 queries);
- distance-to-shore features; morphometry for unmonitored lakes;
- a 2025 S2 MDN paper; an MDN-PACE release;
- HLS combined with Secchi ML;
- end-to-end top-of-atmosphere-to-water-quality for S2 lakes.

## Closest prior art, and why it is not the same task under comparable evaluation

| Work (link) | Tag | What it does | Why it is not the same task under comparable evaluation |
|---|---|---|---|
| Pahlevan et al. 2022, RSE 270:112860, [doi:10.1016/j.rse.2021.112860](https://doi.org/10.1016/j.rse.2021.112860); code [STREAM-RS](https://github.com/STREAM-RS/STREAM-RS) | [V] | Multi-parameter MDN for MSI / OLI / OLCI. Leave-one-source-out MSI chl-a MdSA 48.3%. In-situ Rrs | Single-date, single-sensor input; no lake history, no AC views. **It is a published method for the chl-a and TSS retrieval task**, so those cells take the **SOTA** route, with MDN (retrained as MDN_B) as the mandatory comparator |
| Pahlevan et al. 2020, RSE 240:111604; [MDN-STREAM](https://github.com/STREAM-RS/MDN-STREAM) (GPL-3.0; in-situ-trained MSI / OLI / OLCI weights) | [V] | MDN for chl-a | As above |
| Smith et al. 2021, Front. Remote Sens. 1:623678, [doi:10.3389/frsen.2020.623678](https://doi.org/10.3389/frsen.2020.623678) | [V] | MDN_B on Landsat-8 satellite matchups (Rrs, ancillary data, Rayleigh-corrected ρs); random 50/50 split | Same task family on Landsat, so Test-L takes the **SOTA** route. Its ρs variant is the closest prior use of a less-processed radiometric input, but it is one processor, not two views |
| Saranathan et al. 2024, Front. Remote Sens. 5:1383147 | [V] | MDN vs BNN-MCD, with uncertainties; GLORIA and MSI matchups | Single date, single sensor |
| Werther et al. 2022, RSE 283:113295 | [V] abstract | BNN; uses its uncertainty to choose the atmospheric-correction (AC) processor per observation | Chooses one processor; it does not feed several processors' outputs as model inputs. Oligotrophic lakes; not lake-blocked against MDN_B |
| Prasad, Verma, Khan 2026, NeurIPS CCAI, [174697](https://neurips.cc/virtual/2026/174697) | [V] abstract | Spatiotemporal transformer for lake turbidity; lake / region / continent hold-outs; coordinate shortcut | The abstract does not say whether a lake's other dates are inputs, and the full text was blocked. **Treated as possible prior art for set context on turbidity**, which is a descriptive M2 target. It does not support a first-in-class claim for any multi-date cell |
| Lee et al. 2024, AquaSent-TMMAE (KDD DeepSpatial workshop), [PDF](https://deepspatial2024.github.io/papers/AquaSent-TMMAE.pdf) | [V] | Temporal multispectral MAE pretrained on 3.48 M S2 water images; fine-tuned for **binary** contaminant classes; state hold-out | Same-site temporal pairs appear only in pretraining. It is not optical chl-a / Secchi regression and was not compared with MDN |
| Arias-Rodriguez et al. 2023, Remote Sens. 15:1390 | [V] | HLS (L8+S2) → ELM/RF for chl-a, Secchi and turbidity | Random 80/20 split, not lake-blocked; harmonised bands, not SRF-aware tokens; no history; no AC views |
| Hanly, Webster, Soranno 2025, Sci. Data 12:1315, [doi:10.1038/s41597-025-05600-w](https://doi.org/10.1038/s41597-025-05600-w); code Zenodo 14164583 | [V] record and metadata; code not downloaded | RF per variable on Landsat 5/7/8 whole-lake medians; 13,756 US lakes; chl-a, Secchi, TSS, turbidity, DOC, colour | Not lake-blocked; one sensor family; no history set. **A published method for Landsat Secchi / chl-a / DOC**, so it is a Test-L comparator (re-implemented under part 2 D3) |
| Rubin et al. 2021, Remote Sens. 13:1434, [code](https://github.com/steeleb/Rubin_etal_repository) | [V] | Landsat Secchi RF with 10% of lakes held out (pseudo-R² 0.05) | Published lake-held-out Landsat Secchi method. Test-L Secchi takes the SOTA route |
| Willard et al. 2021, WRR (meta-transfer to unmonitored lakes) | [U] | Lake temperature | Another target; cannot support anything here |
| Jeong et al. 2026, Env. Model. Softw. 197:106817 | [V] abstract | SSL plus weak labels, S2 chl-a, two lakes | Two lakes; no unseen-lake test |
| EO foundation models (Prithvi-EO-2.0, Clay, SatMAE, Galileo, Copernicus-FM, AlphaEarth, SSL4EO) | [V] / [U] | — | No inland chl-a / TSS / turbidity / Secchi use found |

## Conclusions for the routes (applied in `docs/preregistration/orbit_round3_route.md`)

1. **chl-a, TSS and Secchi retrieval at unseen lakes from S2 (Test-S) and from Landsat (Test-L): SOTA route.**
   - Published methods exist for these tasks: the MDN family for chl-a and TSS on MSI and OLI; Landsat Secchi models
     (Hanly 2025, Rubin 2021) for Secchi.
   - That holds even though none was evaluated lake-blocked against our comparators.
   - Atlas's multi-date set context and its two AC views are a **new ecological signature for these tasks**. In this
     check, no published method was found that conditions a single-date retrieval on a set of the same lake's other
     acquisitions (topic a) or feeds two AC processors' outputs as model inputs (topic c).
   - The signature does not change the route, because the task already has published methods (§15.5 item 3: a task is
     not redefined to escape a baseline).
2. **TP and TN at unseen lakes from S2 (Track N): first-in-class route.**
   - No published S2 or Landsat TP or TN retrieval evaluated on held-out lakes in a multi-lake set was found, in either
     the 2026-11-10 check (six queries) or this one.
   - Every applicable baseline of amendment §2.5 stays mandatory (FIC item 3), including the trophic-chain OLS and the
     MDN_B + GBM average (R-10).
3. **DOC (Track N): SOTA route.**
   - Published continental DOC retrieval exists: Hanly 2025 (RF on Landsat), plus Harkort & Duan 2022, which is [U] and
     supports nothing.
   - The RF recipe after Hanly 2025 is re-implemented on our inputs as a published-method comparator (part 2 D3).
4. **Not claimable as first-in-class:** any turbidity cell (Prasad 2026 is possible prior art), and anything resting
   on a [U] source.

This check is valid for routes fixed at the round-3 stamp. A later check cannot move a route once any validation
number on the track exists (FIC item 2).
