# M2 SENTINEL-Orbit, round 3: lead ruling O40, the D3 re-implementations, Hanly 2025 and Rubin 2021 (2026-12-14)

**Source.** M2's recipe extraction of 2026-12-14. Neither authors' code can run on our inputs, so both comparators are re-implemented after their papers (D3). Their hyperparameters are fixed by the papers, so nothing is selected on validation.

| Q | Ruling |
|---|---|
| **Q1. Scope** | Amendment §3.6 governs. It reads "For Test-L and DOC, also the RF after Hanly 2025 … For Test-L Secchi, also the RF after Rubin 2021", where O25 said only "Hanly for chl-a".<br>**Hanly faces every Test-L claim target for which Hanly 2025 published a model**, by their paper or their released model objects. That means chl-a, and Secchi as well if they modelled it, so Secchi would then have both Hanly and Rubin.<br>M2 reports which targets Hanly 2025 modelled, with the source. A target they did not model gets no invented Hanly model.<br>DOC is not a Test-L claim target this round. |
| **Q2. Published row filters** | ACCEPTED. The filters apply to **fit rows only**: Hanly's negative-median rule; Rubin's SWIR2 > 0.025, red < 3 and IQR rules. Every locked Test-L row and every validation row is predicted and scored, as for every model. Missing predictors take a fixed imputation fitted on fit rows. |
| **Q3. Fit rows** | ACCEPTED. The fit rows are the fit cell's AquaCorr Landsat rows: role train, L5/7/8/9, ≤ 2023. Both RFs are scored on the Landsat validation cell, O24's K2 cell, for the record and for the §6.5 binding MDE. Nothing is selected there. |
| **Q4. Rubin's IQR rule** | APPLY it in the stated reading: drop fit rows whose Secchi (m, untransformed) lies outside [Q1 − 1.5·IQR, Q3 + 1.5·IQR] of the fit rows. It is listed as an interpretation of an unspecified rule. The choice is made now, by fidelity to the text, and not by any validation number. |
| **Q5. Hanly ratio with a denominator ≤ 0** | ACCEPTED. The ratio is NaN, then filled with the fit-row median. The count of such cells is recorded per split. |

**Further conditions:**
- **The R-to-sklearn mapping** is checked by the independent review against the randomForest source. That covers nodesize as the minimum size of a node that can be split (min_samples_split = nodesize + 1), mtry, bootstrap with replacement, and regression on log10(chl) as published.
- **Both are named** "re-implemented after <paper>", with the deviation list M2 gave, including the window-median ratios, which their paper found weaker.
- **Order:** code, tests, independent review, pin, then the fit. The O39 draw is written and pinned before any D3 fit.
