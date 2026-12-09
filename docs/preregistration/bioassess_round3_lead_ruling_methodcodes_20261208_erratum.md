# M5 SENTINEL-Biota, round 3: erratum to the method-code ruling A1 (2026-12-08)

**Corrects:** `bioassess_round3_lead_ruling_methodcodes_20261208.md` (row `ecbe4739dc25`), the sentence under "Source": "No French label was read, and no French fit has run".

**As written, the sentence is inaccurate.** The correct statement is:
- The original G4 (row `71ea17f96594`) authorised the post-G4 French chemistry extraction. That extraction had run (`naiades_f/EXTRACT_full.json`).
- The labelled-design build was in progress when the lead paused the run at 17:29.
- No French fit, GPU lane, reference or MEMLM fit had started.

**What the rulings used.**
- **A1–A1d:** SANDRE method records, plus code and key counts from code columns only. No label value informed them.
- **The re-derived split and power file:** the stamped per-key target-availability masks and the stamped power rule. No label value was used; the reviewer recomputed both without reading any locked chemistry (`reviews/bioassess_addenda17_17b_recheck_20261208.md`).
- **F-T nitrate-N's descriptive status:** this follows mechanically from that rule.

No ruling changes.
