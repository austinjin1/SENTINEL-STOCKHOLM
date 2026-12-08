# M1 SENTINEL-Sonde, round 3: lead rulings 04, Padrón cost (2026-12-08)

**The facts.** The entry-15 smoke measured the Padrón arms on GPU 1. As implemented, the Padrón TFT costs 15–39 GPU-h per fit, about 600–1,200 GPU-h in all, because its early stopping uses the paper's 15-day calendar in every one of 16 training years. The RNN-ED is cheap, at 1.5–3.6 GPU-h per fit. Padrón et al. 2025 early-stopped on one validation year (23 forecasts, about 1,240 samples). No Padrón fit and no CV row exist.

## Rulings

**S4-1. The Padrón arms early-stop on ONE validation year, WY2023, on the paper's calendar.**
- **Why WY2023:** it is the last pre-test year, inside the stamped training window of WY2008–WY2023.
- **Fidelity:** this matches the paper's recipe more closely than the 16-year calendar did. It is not a cut.
- **Scope:** it applies to the Padrón arms only. The other arms keep their stamped early stopping.

**S4-2. The TFT runs where it is the published comparator.**
- **Water temperature:** TFT P1 and P2 run, with both configurations kept for tuning parity. Padrón et al. 2025 is a stream-temperature method, and the SOTA cell's mandatory comparator (route file).
- **RNN-ED:** P1 and P2 run on all three targets.
- **TFT on the other two targets:** "not compared, reason: cost; the published TFT is a stream-temperature method". This is declared before any result.
  - Those cells keep the RNN-ED (Padrón's second published architecture) and the full comparator set: R-NH-hourly, LSTM-hourly, MF-LSTM-NWP, GBM-hourly and the Chronos arms.

**S4-3. fp32 is kept,** as in the paper. There is no fp16.

**S4-4. Budget.**
- **Re-projection:** M1 re-projects its total round-3 GPU-h under S4-1 and S4-2, for every arm, before any Padrón fit.
- **If it passes S-4's 170 GPU-h:** M1 reports to the lead before running. S-4 is a stop-and-ask cap, and the lead may raise it rather than cut a comparator's fidelity or its tuning parity.
- **Padrón line:** it still reports past 24 GPU-h (S2-3).
