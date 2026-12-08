# M2 SENTINEL-Orbit, round 3: lead note 04a, the O19 script path (2026-12-08)

**Correction to O19** (`orbit_round3_lead_rulings_04.md`, row `f81c867a13b3`): the water-body bootstrap sensitivity script moves.
- O19 named `scripts/eval/orbit_wb_sensitivity.py`.
- That path falls inside the frozen glob `scripts/eval/orbit_*.py` (review F-13; `orbit_v1_o19_verify_20261208.md`). Creating it there would change the frozen code hash and make the look refuse.

**New path:** `scripts/adhoc/orbit/orbit_wb_sensitivity.py`, outside every frozen path.

Everything else in O19 is unchanged:
- the script reads only the sealed files;
- it is tested on the sealed development dry run;
- its sha256 is registered before any claim.
