# M1 SENTINEL-Sonde, round 3: lead rulings 05, the S-4 budget (2026-12-08)

**The facts.** M1's entry-16 cost smoke re-projected the round-3 total under rulings 04 at about 330 GPU-h (range 220–540), against S-4's 170. Two causes:
- the four small networks wait on CPU batch building, at 1.2–1.8 h per fit against the amendment's 0.4–0.8;
- the Padrón TFT is compute-bound.

No CV fit and no Padrón fit had run.

## Rulings

**S5-1. S-4 is raised to 350 GPU-h.**
- S-4 stays a stop-and-ask cap: past 350, M1 stops and asks.
- It is a compute budget, not a statistical gate. Raising it before any fit keeps every comparator at full fidelity and full tuning parity. Cutting comparators is the alternative, and it would weaken the claims.

**S5-2. Background batch building.**
- Batches are built in a background worker while the GPU trains, and this applies to every arm equally.
- It must change no result. A test shows that the batches, the losses and one full epoch's parameters are bitwise identical with and without it, at fixed seeds.
- It goes in entry 17, with a re-check, before the first CV fit if ready in time, and otherwise in the first entry after.
- M1 re-measures and reports the saving.

**S5-3. Reporting.**
- M1 reports cumulative GPU-h at 25 %, 50 % and 75 % of the projection.
- If the measured trend projects past 350, M1 reports before then.
