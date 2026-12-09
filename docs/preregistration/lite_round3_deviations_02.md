# SENTINEL-Lite (M7): project Round 3 deviations log, part 2

*Opened 2026-12-08 18:59 EST (`date`: Tue 08 Dec 2026 06:59:20 PM EST). Part 1 (`lite_round3_deviations.md`, D23-1 to D23-19) is stamped at sha256
`86004b02…` and read-only. New entries go here.*

## D23-20. Record (not a deviation): the TF25 FREEZE

- **Focused check:** PASS on pin 21 (`02db1681608d`) and candidate `359262d5d2dc`
  (`docs/preregistration/reviews/lite_tf25_focused_check_pin21_20261208.md`).
- **Lead acceptance:** D23-17 and D23-18 stamped in row `ec531484497c`
  (`lite_tf25_lead_acceptance_d23_17_18_20261208.md`). C3 is set before the claim.
- **chmod (F15 runbook):** 0444 on the 103 files of `docs/plans/round3/M7_tf25_chmod_list_pin21_20261208.md`, at 18:58
  EST. All 176 pinned files are then read-only.
- **FREEZE:** `docs/preregistration/FREEZE_lite_tf25.json`, sha256
  `eed6e4d0d09865fe02aa54c001b8b8b7e3cdf659f4d339a8b01d998c6800647a`, 0444, registry row `6497796f3968`.
  - It was written by `freeze --expect-candidate bbbe9627…`, at 18:58 EST.
  - `--review` names the focused check, row `ec531484497c`, C3 and the lead's approvals.
- **C5 (needed before the write-up):** the three P3 details are added to `lite_tf25_D3_deviation_tables.md` as an
  addendum, rows 10–12.
  - The file is not pinned. Its reviewed lines 1–63 are byte-identical (sha256 `6bc590cc…`). The new sha256 is
    `087f15cb25135cfa540e96f86ae7df6277ee1c2b20bae9404163bc769a96dfc9`, at 19:03 EST.
  - Every value was checked against the `cfg` saved in the four P3 seed-0 checkpoints.
  - Two points go beyond C5's text:
    1. P3b has a hidden `Linear(1088 → 256)` + ReLU layer, so row 3's "no hidden layer" holds for P3a only.
    2. P3 was trained with AMP, and the look predicts it in FP32 (`lite_tf25_look.py:342`).
- **Not yet done:** no claim, no prediction pass, no TF25 label read. The look waits for the lead's commit, push and
  written go.
