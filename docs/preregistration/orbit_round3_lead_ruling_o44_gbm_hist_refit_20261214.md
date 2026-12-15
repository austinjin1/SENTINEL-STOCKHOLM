# M2 SENTINEL-Orbit, round 3: lead ruling O44, the chl-a gbm_hist bag that failed exact parity (O41 Q2) (2026-12-14)

**The facts (M2's diagnosis, 2026-12-14, scratch only).** 11 of 12 objects reproduce:
- 5 GBM bags match exactly;
- 6 MDN fits match within 2e-8 log10.

The chl-a gbm_hist bag `v3gbm[pooled+hist|g08]` does not. It is the only selected l2 configuration.
- **Inputs:** early-stopping rounds are identical for all 9 seeds; the secchi history bag and the history MDN fit reproduce exactly. The inputs are therefore unchanged.
- **The 6-thread refit:** it does not reproduce itself. Repeated runs give different hashes: ulp-level for most seeds, up to 0.022 log10 for some.
- **K2's registered validation MdSA** for this comparator, 87.99216804599655, is reproduced to every printed digit by 6-thread refits.
- **num_threads 1 with deterministic=True** reproduces itself bit for bit (`bd4d90b0…`).
- No Test-L number exists.

## Ruling: option (A)

1. **The chl-a gbm_hist claim comparator is the deterministic refit.** It uses num_threads 1 and deterministic=True, with the same configuration, seeds, rows and early stopping. Its bag sha is `bd4d90b0…`. The chl-a R-10 average uses it.
2. **Its validation predictions on the K2 cell are registered,** with their sha and their MdSA, which is reported beside K2's 87.99.
3. **K2 is re-checked** against it before the freeze, by the K2 rule: every Atlas seed unit beats it on the K2 chl-a point estimate, and beats the re-formed R-10. If that fails, Test-L does not run.
4. **The O42 re-exam** for chl-a uses this bag.
5. **Disclosure:** "LightGBM l2 training at 6 threads is not bit-reproducible. K2's chl-a history-GBM bag was replaced by a deterministic single-thread refit with identical inputs and early-stopping rounds, and K2 was re-checked against it."
6. **The other 11 objects** are saved as matched under O41 Q2.
