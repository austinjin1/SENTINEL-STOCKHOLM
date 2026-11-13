
---

## Entry 5 — 2026-11-13, 15:31 EST

Written by the M6 architecture-v2 engineer (AI-assisted). Status: **draft for the lead; not appended, not stamped**;
lives in `docs/preregistration/hydromet_arch_v2_entry5_draft.md` until the lead appends it byte for byte and
stamps it. It records the D2 temperature-stage grid under the stop rule the lead required, and its outcome. It
releases nothing, and contains no `PIN CHANGE`, `CODE PIN CHANGE` or `D2 RELEASED` line.

Stamps before this entry: entry 4 appended from its draft (sha256
`a83fa6d46c17f9743a6790f23184dfcc98da8bf7bf195c7c67484a351100fe01`), stamp row `2db7ae265b5f`, deviations file
`1148d38e…` → `d0d25c6b158749aee5a7e1c20bf1d49db9d12a4f16f4d37b31f1afbc869841f9`. Every run below was made under that
row, pins `84958df5…`, code pin `574307a1…`, `code_changed_under_stamp` = the two entry-3 labels.

### 1. Authorisation and route (lead, 2026-11-13, by message; binding form in the lead's entry-5 rulings)

- The D2 grid was authorised on 2026-11-13 after the lead asked what it would cost and decide. Route **(i)**: the
  three grid points at seed 0 in the **grab form**, **selection by J, as D1's**, then everything else in the no-grab
  form. The lead chose (i) over a `PIN CHANGE` of `d2.yaml` (route (ii)) for comparability: D1's selection rested on
  grab-form J, and a D2 selected by no-grab J would have been selected by a different procedure. **The selection
  rests on grab-form J, as D1's did.**
- Why it was run at all, in the lead's words: the round's answer at that point was that **no arch-v2 arm adds skill
  over a stack of the references** (references-only stack with R-TD-W 0.10996, references-only stack 0.11129, D3
  0.11186, G2 no-grab 0.11865, D1 claim form 0.11998 — inner 3-seed means, stacks single); D2 was the only remaining
  novel architecture, and a measured negative on a physics-structured model is worth having. It was not run because
  the table suggested it would win.
- Condition of the authorisation: a stop rule declared in writing, with its arithmetic, **before the first fit**,
  derived from D1's own measured grid-to-claim relationship rather than chosen.

### 2. The stop rule (declared 2026-11-13 14:30 EST, confirmed by the lead ~14:35, written 14:39:10 before the launch)

Record: `sota_v2/d2/stop_rule.json`, sha256 `a7453d9bd68266b53dfe5c9901764b81a9e078a603aef74ed78dc04e637f05ba` (written once, with the release record).

- Claim bar: D2 is the ordered-first arm only if its claim-form (no-grab, 3-seed mean) J_sonde is below D1's claim
  form, **0.11998**.
- D1's measured translation from grid to claim form: D1's selected grid point at seed 0 (`d1_g1_s0`, grab form) had
  J_sonde **0.11717**; its claim form (abl_nograb, 3 seeds) 0.11998; ratio **1.024** (the measured cost of removing
  the grab rows and averaging over seeds; consistent with the gate's 2.05 % on 3-seed means). Translated bar:
  0.11998 / 1.024 = 0.11717.
- Uncertainty and leniency: the ratio rests on one measurement with seed uncertainty ≈ 2.1 % (numerator CV 2.04 %,
  denominator 0.46 %), i.e. ≈ ±0.0025 on the bar; a seed-0 value is one draw from a distribution with pooled seed CV
  1.48 % (RMS of D1 g1's 0.46 % and abl_nograb's 2.04 %). The bar was set one pooled seed-SD above the translated
  value: 0.11717 × (1 + 0.0148) = **0.11890** (k = 1).
- The three k values and their consequences, recorded so the choice is visible as a choice: k = 0 → 0.11717, an arm
  genuinely equal to D1 is stopped about one time in two; **k = 1 → 0.11890, an arm equal to D1 is stopped about
  16 % of the time and an arm 2 % worse than D1 continues about 16 % of the time (chosen, for that symmetry)**;
  k = 2 → 0.12064, an arm 3 % worse than D1 continues more often than not.
- The rule: after the three grid fits at seed 0, the arm continues only if **the point selected by J** has seed-0
  J_sonde ≤ 0.11890; otherwise it **stops at three fits** and is reported as stopped, with all three points in the
  table; no seed, ablation, no-grab variant or refit is then run.
- Reference marks on the grid scale: D1's `g1_s0` 0.11717; G2's no-grab 3-seed 0.11865 translated to **0.11587** —
  a point below it would have been the first physics-structured model to beat the best reference here.
- Prior recorded before the fits: about **one in five** that D2 clears the claim bar; the grid's best J_sonde
  expected in the **0.120–0.130** band.

### 3. The fits (campaign rule 7 as amended; one card at a time through the lock helper)

Launcher `launch/gpu_launch.sh`: at launch time (14:39:40–14:39:45 EST) it tested every card of the cap
0,1,3,4,5,6,7,8,9 on the three tests — no other compute process, ≥ 10,000 MiB free, project lock free under
`flock -n` and not held in the helper — found **0, 1, 5** passing (3, 4, 6, 7, 8, 9 each carried another process),
gave the helper that list, and the helper took **GPU 0**; it launches nothing when no card passes and never polls.
Configuration `configs/hydromet_sota/v2/d2.yaml` (pinned, unchanged, sha256
`11690637125659aaed5a373df503eef764d2f1c21a896cc7da5da86925982d2e`), network
`thermox/nets.py` `5e554c31…85d5` (the kill-rule state), 30 dynamic / 191 static inputs asserted, batch 256,
window 365, 200 steps per epoch, patience 6, min_delta 1e-4, grab share 0.5.

| Run | GPU | Wall clock (EST) | Process | s/step (median) | Params | Best epoch / epochs | J | J_sonde | J_grab |
|---|---|---|---|---|---|---|---|---|---|
| `d2_g1_s0` (residual cap 0, λ_Q 1) | 0 | 14:39:45–14:53:47 | 1, rc 0 | 0.104 | 62,997 | 10 / 17 | 0.15805 | 0.12029 | 0.30909 |
| `d2_g2_s0` (cap 1 °C, λ_Q 1) | 0 | 14:53:47–15:09:48 | 1, rc 0 | 0.110 | 63,062 | 10 / 17 | 0.17369 | 0.13976 | 0.30941 |
| `d2_g3_s0` (cap 1 °C, λ_Q 0.3) | 0 | 15:09:48–15:27:19 | 1, rc 0 | 0.112 | 63,062 | 15 / 22 | 0.15665 | 0.12439 | 0.28567 |

Rows `M6V2/inner_v1` `d2.g1_s0`, `d2.g2_s0`, `d2.g3_s0` (J, J_sonde, J_grab each); every process under the 2 h cap;
GPU time ≈ 0.8 hours against the 1.5–3 budgeted; CPU ≈ 1,150–1,390 s per fit. The kill-rule measurement (0.148
s/step at 183 inputs, entry 2 §1.6) was conservative: the released network ran at 0.10–0.11 s/step.

### 4. Selection and the stop rule's outcome

- **Selection by J, as D1's:** `select --arm d2` chose **g3** (lowest seed-0 J, 0.15665; `sota_v2/d2/selection.json`
  sha256 `bb8fd4623e4d95b4ca2a35eb072503c79f092afc4977a42bfee47eb2418ae437`, row `1571ad368d84`). As with D1 (where g2 had the lower J_sonde and J selected g1), the point with
  the lowest J_sonde (g1, 0.12029) is not the one J selects: the selection rule is J, not the reported metric.
- **Stop rule applied once, 15:28 EST: the selected point's seed-0 J_sonde is 0.12439 > 0.11890 → D2 STOPPED at
  three fits.** Even the grid's lowest J_sonde (0.12029) is above the bar, above D1's g1 (0.11717) and above the G2
  mark (0.11587): no reading of the grid would have continued the arm. Record `sota_v2/d2/stop_outcome.json`
  (sha256 `03f36e3d0e9369c936defaa4244bf669e10370bc009eeccf48e3026a948f52ce`, written once) and row `1458e5a6dc86` (`M6V2/decisions_v1`, model `d2`, metric
  `stop_rule_selected_seed0_J_sonde`, value 0.12439).
- The outcome lies inside the prior band recorded before the fits (0.120–0.130). It is a **measured negative** for
  the physics-structured temperature stage on this task, at one seed and three grid points; it is not a 3-seed
  claim-form number, which the rule did not spend. No seed, ablation, no-grab variant or refit of D2 was run; D3's
  membership is unchanged (D2 absent); the DO stage and gate G-DO stay closed and keep their own entry if ever
  opened; D2's learned depth and exchange scale are not reported (entry-2 rulings E-4).
- `table --rescore` rerun after the stop (15:29:45–15:36 EST, one CPU worker, rc 0): `sota_v2/inner_table.json` now
  holds 20 labels and 42 runs — the three D2 points as single-seed rows `d2_g1`, `d2_g2`, `d2_g3` — with every
  rescored number equal to the recorded one; nothing else in the table changed.

### 5. The round's answer, stated plainly

With D2 stopped, the arch-v2 arms of this round are D1 (claim form abl_nograb, 3-seed J_sonde 0.11998), D3
(SENTINEL-Stack over D1, R-TD published and G2 no-grab, 0.11186) and D2 (stopped at its grid). **No arch-v2 arm adds
skill over a stack of the references on the inner rows:** the references-only stack scores 0.11129 and the
references-only stack with R-TD-W 0.10996, both below D3; G2's no-grab form (0.11865) is below D1's claim form.
Gate G-D1a failed (0.0205 against 0.03), so every claim configuration is the no-grab variant. No validation-,
test-block or England number exists for any arch-v2 model; whether a validation go/no-go is scored at all is the
lead's decision (rulings §2.2, G-D1b), and nothing in this entry asks for it.

### 6. For the lead to decide with this entry

1. Acceptance of the stop as applied (the rule, the k = 1 bar and the outcome as recorded in §2 and §4).
2. Whether any validation-cell scoring of this round is opened at all, given §5 — not requested here.
