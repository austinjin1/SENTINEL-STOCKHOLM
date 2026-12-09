# M7 SENTINEL-Lite, round 3: the lead's acceptance of D23-17 and D23-18 before the TF25 FREEZE (2026-12-08)

**Basis.** The focused check, `reviews/lite_tf25_focused_check_pin21_20261208.md`, written 23:56:08Z, verdict PASS. It covers candidate `359262d5d2dc` (sha `bbbe96270f9a8d2d5b678e7b08e2564fec3fb099534ff0e7f72d7d7c46a1791a`), on pin 21 `02db1681608d`.

**What is accepted:**
1. **D23-17.** The re-review fixes applied in pin 19, and the rev1 N-2 comparator replacement (Secchi's slot goes to S5, TSS's to S8). Holm stays at 6 tests.
2. **D23-18.** Each LightGBM model is fitted once in the look's process and reused, so the models validated before the claim are the models that predict TF25. For any non-LightGBM model, the stamped 0.01 tolerance decides a post-claim difference, and every difference is recorded.

**Rule for review item C3 (decided before the claim).** The tolerance check covers only the required refits and the S8 nested anchor. For every other model whose post-claim refit differs from its pre-claim fit (P1, P2a/P2b, S6 or any other), the recorded difference is compared with the same 0.01 tolerance at reporting time.
- If the difference exceeds 0.01, that model's TF25 rows carry no label. They are reported as descriptive, with the difference disclosed.
- Nothing is refused after the claim, because a refusal would spend TF25 for no benefit.

**Before the write-up:**
- **C5:** complete the R3 D3 tables. Add P3b's auxiliary KD head (weight 0.3) and its MLP; the per-band training normalisation; and AdamW with weight decay 1e-4, warm-up plus cosine, gradient clip 5 and AMP.
- **C6** (info): the 8 Secchi every-seed summary rows lack the N-3 sentence. Every Secchi score and comparison row carries it, and every Secchi label text must too.

**The deviations log.** `lite_round3_deviations.md` is stamped here at its current bytes and made read-only. Later entries go in `lite_round3_deviations_02.md`.
