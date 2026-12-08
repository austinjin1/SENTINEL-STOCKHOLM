# M6 SENTINEL-Hydro: erratum to the lead stamp of code-pin v7 (2026-12-08)

**What is wrong.** The lead stamped code-pin v7 (row `93de086ec460`, 21:07:35 UTC = 16:07:35 EST) on the verification `docs/preregistration/reviews/hydromet_r3_codepin_v7_verify_20261208.md`.
- That file was written at 16:07:12 EST, by its file time.
- Yet it states a review window of "16:03–16:25 EST" (line 3) and a hash check "at 16:10" (line 9). Both are later than the file itself, so the file cannot record those checks as stated.
- An independent second review found this (F1).
- The lead confirmed the file time on disk before writing this erratum.

**What is relied on instead.** The independent second review `docs/preregistration/reviews/hydromet_r3_codepin_v7_verify_20261208_second.md` (sha256 `6d2ca85dd81d97dafb1fecd24be4b8656a09effcd763c9f7c9c0208cd8b13b56`). Its verdict is PASS WITH FIXES, with no blocking finding on the code. It confirms that:
- all 163 pins match, and every v6 file is unchanged;
- `InstGBMTa` differs from the frozen class only in the third interaction column, with a block width of 17;
- the swap is restored on error and is built at one site;
- the wrapper checks the right pins;
- the tests pass.

**Ruling.**
- v7 is re-stamped on the second review together with this erratum. The new stamp row supersedes `93de086ec460`.
- The first review's time statements are not relied on.
- K2 counts G1c-Ta under the new stamp.
