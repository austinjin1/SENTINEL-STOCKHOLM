# M1 SENTINEL-Sonde, round 3: lead rulings 03 (2026-12-08)

**Context.** Three questions came with code-pin entry 11 (row `d7dc1295bb62`). They were decided before any Padrón or LSTM-hourly fit and before any CV row.

## Rulings

**S3-1. RNN-ED P2 is accepted:** hidden 128, 4 layers, the top of its Table S2 search range. This is the same rule as the TFT's P2 (rulings 02, S2-3): chosen before any fit, and the setting most favourable to the comparator.

**S3-2. The shared stage-2 GEFS fine-tune (D-P7) is kept for the Padrón arms, with a comparator-favouring safeguard.**
- Amendment §3 gives every hourly arm a stage 2: fine-tuning on the real GEFSv12 (re)forecasts at the learning rate divided by 3, at most 10 epochs, patience 3.
- Withholding it from Padrón would put the comparator behind on adapting to forecast inputs.
- **The safeguard.** The paper's recipe has no stage 2. So each Padrón arm's final checkpoint is the better of its stage-1 checkpoint (the paper's recipe) and its stage-2 checkpoint, judged on that arm's own early-stopping rows. This choice is given to the comparator only.
- **Claim wording:** "Padrón et al. 2025 TFT / RNN-ED, trained with the paper's recipe, plus the stage-2 GEFS fine-tune every arm receives when it improves the arm's early-stopping score."

**S3-3. LSTM-hourly's 14-day daily context is accepted, with its residual declared** (re-check R5e).
- §4.2 stamps LSTM-hourly as a sequence model over the 14-day hourly hindcast and the 72 forecast hours. Fix F4 gives each hindcast hour its day's daily row for days d−13 … d.
- The 365-day daily history in §2.8's information set is carried in the comparator family by two other arms:
  - R-NH-hourly, through its 365-day daily hindcast and state hand-off (§4.3);
  - GBM-hourly, through the V07 daily features (§4.1).
- LSTM-hourly's lack of daily history before d−13 is a declared property of its stamped architecture, not an information-set violation.

**Also approved.** The GPU smoke of the non-Padrón arms runs under entry 11, once a card is free. Its code path for those arms is unchanged from entry 10.
