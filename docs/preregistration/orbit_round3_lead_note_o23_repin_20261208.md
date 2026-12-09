# M2 SENTINEL-Orbit, round 3: lead note authorising one re-pin of the O23 selection script (2026-12-08)

**What happened** (M2's report; to be verified by the reviewer):
- The pinned script (pin row `396e36480175`, script `326b5665…`) started the kill stage, writing control row `96b17f3eec12` at 22:34:38Z.
- It refused in `assemble_atlas` with "differs from the first network in ['config_hash']".
- The order of execution was: the pin, the code map, the control row, the stamp, `load_freeze`, the v1 reference *byte-hash* check, then `assemble_atlas`.
- So the refusal came before `load_dev` and before any v1 prediction or label was read, and nothing was printed.

**The cause.** A check that is wrong for Atlas.
- `orbitv3_atlas.py` hashes each network's configuration after setting its own `unit` and `init`, so the 9 `config_hash` values differ by construction.
- The saved configurations differ only in `unit` and `init`.

**The authorisation.** One re-pin, after the fix:
- (i) for each network, the saved configuration with `unit` and `init` set back must reproduce that network's recorded `config_hash`;
- (ii) the configuration without `unit` and `init` must be identical across all 9 networks;
- (iii) a test refuses two networks that differ in any other configuration key.

**Conditions:**
- The independent reviewer verifies the fix and confirms from the code path that the refused run read no validation or label value.
- Only then does M2 re-pin, citing this note. The new pin supersedes `396e36480175`.
- The fresh run writes its own control row. Control row `96b17f3eec12` stays in the record as a refused attempt.
- No other change is allowed in this re-pin.
