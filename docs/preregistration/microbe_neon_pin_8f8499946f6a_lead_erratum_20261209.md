# M3 SENTINEL-Microbe, NEON: lead erratum to the stamp of pin 8f8499946f6a (2026-12-09)

**Corrects:** stamp row `d40b170f514d`, which stamped NEON code pin `8f8499946f6a` on the I-05 re-review PASS.

**The defect.** After that stamp, the reviewer found a crash in the look path; its probes ran from 00:42:59Z to 00:50:19Z.
- `seed_rule.time_match_sensitivity` returns a record without `r2` when a target has fewer than 10 labelled rows outside time matching.
- `microbe_final.score` and `geo_look.score` then log a NaN value, and `log_result` refuses it with a ValueError.
- In H-M3 the error comes before `hm3_targets_passing` and `hm3_label_eligible` and leaves `score`. GEO, events and `mark_scored` would then never run.

**Status.**
- **8f8499946f6a must NOT be used for any look.** Its stamp remains valid only for development rows, whose fit modules are unchanged.
- **The NEON freeze** waits for the R-1 pin. That pin must contain:
  - no non-finite rows;
  - every family computed and validated before its first row is written;
  - descriptive analyses that can never stop decision rows;
  - tests including the reviewer's probes A–C.
- **Before the freeze,** the R-1 pin needs a full synthetic look rehearsal and the reviewer's PASS.
