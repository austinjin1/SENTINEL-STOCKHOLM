# M6 SENTINEL-Hydro, round 3: lead ruling on second-review finding M3, the K2 input manifest (2026-12-08)

**Source.** `reviews/hydromet_r3_codepin_v8postrun_v9_verify_20261208_second.md`, sha256 `903d880e…`, finding M3 (medium).
- K2 reads 54 `pred_scored.npz` inputs.
- Only C1-B, free head B and Pc-Q have recorded file hashes.
- The Pc rows (v2/v3) and R-TDc rows (v3–v6) carry no file hash, and neither `k2_ready` nor K2 checks any input file against a recorded hash.

**The ruling: option (b).** Before K2 runs, M6 registers an input manifest. K2 is a gate on what goes to England, so its inputs are fixed by hash before it reads them.

1. **The manifest script records, for each of the 54 K2 input files:**
   - its sha256;
   - the registry row it traces to;
   - the code-pin entry that row was made under;
   - its file mtime set against the row's timestamp.
   - **Hash check:** where a recorded hash exists (C1-B, free head B, Pc-Q), the manifest checks it.
   - **Late file:** any file whose mtime is later than its row's timestamp by more than the write window is flagged. M6 reports it to the lead before K2, and it is re-derived from its checkpoint under its pinned code, bitwise, or explained.
2. **K2 enforcement.** `k2_ready` (or K2 itself) refuses unless every input file matches the manifest.
3. **Entry v11.** v11 = v10 plus the manifest script and the `k2_ready`/K2 check, with tests that fail on v10. The reviewer verifies it, and the lead stamps it. K2 then verifies v11.
4. **Later entry.** The full-pool runners and C-2 move to v12.
5. **M4 (record).** The 0.7317 s/step "graphed frozen" figure includes the graph capture, because of the mode-label mismatch. The erratum goes in entry 09; no pass condition depends on it.
