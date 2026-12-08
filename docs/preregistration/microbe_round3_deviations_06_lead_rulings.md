# M3 SENTINEL-Microbe, round 3: lead stamp and rulings on deviations file 06 (2026-12-08)

**What is stamped.** `docs/preregistration/microbe_round3_deviations_06.md`, sha256 `53900213345e7d04f43b7da0124bba71300661d2de5d9c9d608f62d35bfaebcc`. The lead read it in full. No England label and no NEON test label had been read.

## Rulings

**D6-1. §1 and §2 are accepted.**
- Under rev1 N-2, the strongest non-TabPFN baseline of `log_doc` and of `log_no3` is `xgb_v4clr_context`. It is computed by the stamped rule from the registered development rows (row `7288aa7bf8bf`).
- England `log_no3` (TON, the registered head) and `log_doc` are label-eligible.

**D6-2. The NEON superseding approach of §3 is APPROVED.** It must be complete before the NEON pre-fit closes:
- The 114 P units of `xgb_v4clr_context` are superseded and re-fitted holding `log_doc`, `log_no3` and `log_chla`.
- The old states are archived, not deleted, and the manifests record each supersession and its reason.
- The rehearsal must show that the re-fitted `log_chla` predictions equal the archived ones, bitwise or within the stamped B-4 bound. Otherwise the re-fit is refused.

**D6-3. Module and candidate changes.**
- The look's descriptive list `("log_tn",)` and its baseline plan move into `seed_rule.py`. `prefit_extra.py` stays untouched.
- The freeze candidate is regenerated without TabPFN in `PARITY`.
- These changes, the Y-1 verify's N-1 (a GEO test of the writers' check) and its N-6 (a note on the bound near zero) go in ONE new NEON pin, which the same reviewer checks before the NEON FREEZE.

**D6-4.** Every label text uses rev1 N-3's sentence verbatim.
