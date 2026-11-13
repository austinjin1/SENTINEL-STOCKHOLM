# M6 SENTINEL-Hydro — architecture v2 handoff

**Owner:** M6 architecture-v2 engineer. **Updated:** 2026-11-13 15:38 EST. AI-assisted.

## Where things stand
- **Amendment stamped (partial):** `docs/preregistration/hydromet_arch_v2_amendment.md` sha256 `a65e6eb5…e656`;
  rulings `hydromet_arch_v2_lead_rulings.md` sha256 `b144974a…79b0` (the rulings win).
- **Deviations entry 1 STAMPED:** `docs/preregistration/hydromet_arch_v2_deviations.md` sha256
  `65a1599aa604924aeb2dab5af841760983027c609f3454f24dccb9e40d02b048`, lead stamp row `e956ed69fd42`. Binding
  entry-1 rulings: `docs/preregistration/hydromet_arch_v2_entry1_lead_rulings.md` sha256 `0c20e003…3fe9e` (four
  decisions, findings F1–F12, order of work §3). Review: `docs/preregistration/reviews/arch_v2_20261110/M6e1_review.*`.
  **Never append to the deviations file** (any append closes the gate); never chmod it.
- **Pins written once:** `configs/hydromet_sota/v2/pins.json` sha256 `84958df5…bff1c5d9` (0444, 38 files), row
  `M6V2/pins_v1` `4a3779d5f227`. Pinned files must not be edited: `gso_mt/{data,grab,solar,constants}.py`,
  `thermox/physics.py`, `scripts/data/sota_hydromet_v2_build.py`, every file in `configs/hydromet_sota/v2/` (no new
  file there), lever `sites.py`, both reserved modules, data tables. Change route (decision 2): whole line
  `PIN CHANGE: <label> sha256 <sha>` in a stamped deviations entry; the first such entry also fixes last-line-wins in
  `gso_mt/data.py` and carries a line for `data.py` itself. No `PIN CHANGE` line exists.
- **Code pinned (decision 4):** `docs/preregistration/hydromet_arch_v2_code_pins.json` (0444, written once) sha256
  `574307a10dd417c03997890bf4022f6ac346be01de6e2a906acbfc1e350c0182`, 18 files, row `M6V2/pins_v1` `7744d6502add`.
  The 18 files (`gso_mt/{__init__,criterion,gates,gbm_ref,nets,runner,trainer}.py`, `stack/{__init__,build,convex}.py`,
  `thermox/{__init__,nets}.py`, the four train drivers, `scripts/eval/sota_hydromet_v2_inner.py`,
  `scripts/data/sota_hydromet_v2_pins.py`) **must not be edited**; proposed route: whole line
  `CODE PIN CHANGE: <label> sha256 <sha>` in a stamped entry (last line per label wins; also the only way to add a
  driver, evaluation or stack module). The lead confirmed the hashes (20:57 EST, 2026-11-10); the check of the
  step-1 batch against the entry-1 rulings §2 is with an independent reviewer. Tests and `gso_mt/synthetic.py` are
  not code-pinned.
- **Guard:** every non-smoke entry point calls `gso_mt.runner.assert_released` (five conditions: stamp; lead row with
  `extra.written_by == "lead"`, experiment exactly `hydromet_arch_v2/prereg_snapshot`, amendment sha unchanged and
  the current deviations sha, file 0444; `verify_pins`; pins sha in the stamped text; `verify_code_pins`). Every
  non-smoke run writes `release.json` and its registry rows carry the release fields; `assert_combinable` refuses
  runs of another pin state or code-pin sha. F4: only pinned config paths; F6: `D2 RELEASED` whole line.
- HOLD_VAL_SCORING stays. No validation-, test-block or England number on any arch-v2 model exists. Lever run
  directories, logs and `M6SOTA/inner_v1` values are not to be opened (none read).
- Frozen M6 code hash `5bd7d3292a29aa9beb46cd1da5e480ca58b3856eeb909dd7fd43b0e3561fd60b` unchanged (12:58 EST).

## Lead files of 2026-11-11 (both 0444; where they and a message differ, the file wins)
- `docs/preregistration/hydromet_arch_v2_batch_confirmation_20261111.md` sha256 `e2914a8d…8d60a`, row
  `68544edc55b5`: **B-1 batch confirmed, D1 grid / selection / G-D1a / stacks released**; B-2 four closure files
  bind like code pins from now (`sentinel/hydromet_sota/{gbm,data,runner,__init__}.py`, hashes in the file; add to
  `code_pin_targets()` and the record with entry 2; re-derive the closure then); B-3 `CODE PIN CHANGE` form accepted
  (examples use the literal `<sha256>`; malformed fails closed; a line for `gso_mt/runner.py` only after the lead
  read the diff); B-4 `code_changed_under_stamp` compared by file class — fit-code class label list sent to the lead
  13:19 EST for approval, implement with the first `CODE PIN CHANGE` entry; B-5 `synthetic.py` stays unpinned; B-6
  five dedicated tests — DONE 13:20 EST (guard test file 29 passed; full arch-v2 set 139 passed, 0 failed, 13:22 EST).
- `docs/preregistration/hydromet_arch_v2_cpu_lead_ruling_20261111.md` (see "What is running").

- **Lead answers of 2026-11-12 ~01:00 EST (binding versions go into the entry-3 rulings file):** (1) B-4 fit-code
  class approved as proposed incl. `criterion.py`; addition: same-kind runs must agree on the labels that decide
  their own output (stacks: `stack/*` + stack driver; gate evaluations: `gates.py`) — implement with the first
  `CODE PIN CHANGE` entry. (2) No registry row for killed GBM attempts; the resource facts go into the entry: 4 guard
  kills, 554 + 5,965 + 1,354 + 571 = 8,444 CPU s lost, member cached only on completion. (3) Start threshold load1
  ≤ 42 (stop 48) — in effect 00:59:45 EST 2026-11-12 via `worker_load42.sh`. (4) Ablation (b) as stamped over
  grab-form g1; the table text must say it is read against the no-grab claim configuration. (5) g1 grab-form refits
  NOT run; any table showing g1 grab form states the figures are early-stopped inner ones. G-D1a reported as failed,
  once, row `29ec9b38f6f1`; nobody re-reads the threshold. Entry-2 review: `append_with_lead_rulings`; items the
  lead's files assigned to entry 2 (P totals etc.) move to **entry 3** (lead writes). **On the lead's word for the
  append: run `launch/pause_queues.sh`, stop any launcher by PID, confirm to the lead that nothing is launching;
  restart workers from the `*.rest` queues after the new stamp.** Not yet triggered.

- **Entry-2 lead rulings** `docs/preregistration/hydromet_arch_v2_entry2_lead_rulings.md` (0444, sha256
  `1d4fe733…aff12`, row `129fa226305d`, 2026-11-12 01:07 EST): E-1 entry 2 appended as drafted, later obligations
  → entry 3; **E-2 B-2 enforced by a dedicated test, NOT by editing `gso_mt/runner.py`** (done:
  `test_b2_closure_files_bind_at_the_confirmed_hashes`, 140 passed 01:11 EST; the code-pin record is never
  rewritten); E-3 kill-rule record accepted, the 183-input cause is the normaliser fitted on the 20 smoke fit sites;
  E-4 D2 released with nominal ρ·c_p, page citation in entry 3 (NIST WebBook / IAPWS-95 read 01:09 EST; proposal: no
  pin change), learned depth / exchange scale never reported as physical; E-5 D2 grid only after the lead's written
  word and only on the **no-grab** set; E-6 nothing launches during the append window. **Sequence:** finish the
  no-grab seeds → stacks → `table --rescore` → tell the lead → `pause_queues.sh` + written confirmation → lead
  appends entry 2 and stamps → row id → resume queues → D2 grid opens (no-grab).
- **Entry-3 draft written** 01:11 EST: `docs/preregistration/hydromet_arch_v2_entry3_draft.md` (CPU ruling §3 quoted
  byte for byte, P chain figures, worker kills — five, 23,133 CPU s — and the 00:59:45 threshold change, B-6/B-2
  tests, B-4 class list, ρ·c_p citation, D1/G-D1a state, E-3/E-5). Lead's answers of 01:14 EST carried in:
  ρ·c_p stays 4.184e6, **nominal**, no pin change (NIST/IAPWS-95 citation, 20 °C product, 0–30 °C range, 0.18 %
  absorbed by learned `exchange_scale`/`depth_ref_m`; never reported as physical); the five-kill total 23,133 CPU s
  (~6.5 core-hours) stated next to C-2 — **a sixth kill is reported at once**; E-2 discharge by the B-2 test with
  the reason the four labels are NOT in `code_pin_targets()`. **Not final:** §9 (stacks, table) is filled when
  those runs end; then re-hash and send the sha256 to the lead for the independent review.

## Order of work (entry-1 rulings §3) — where we are
1. Batch of edits (F1, F4, F6, F9, release record, code-pin check) — DONE 2026-11-10 ~20:30 EST.
2. Tests 134 passed, 0 failed; code-pin record + row — DONE, sent 20:42 EST.
3. References (G1, G2, P, R-TD, R-TD-W both forms; inner rows only) — RUNNING since 20:44:36 EST, mostly done.
4. Lead confirmed the batch in writing — DONE 13:17 EST (B-1).
5. D1 grid → `select --arm d1` → seeds 1–2 → `abl_nograb` → `gate_d1a` (outcome to the registry first) → ablation
   (b) → refits → D3, `ref_stack`, `ref_stack_w` → `table --rescore`. RELEASED; D1 grid launcher started 13:18 EST
   (`launch/d1_launch.sh d1 q_d1a.txt`; relaunched 13:30:14 EST, launcher PID 2743974, after a void take of GPU 5 at
   13:26 — Lite's lock held the card before its process allocated; the helper waited, nothing started, killed by PID):
   **took GPU 1 at 13:50:33 EST**: `d1_g1_s0` lock-helper PID 2774147, driver PID 2774155, training loop since
   13:59:23 (350,183 params, 4.7 GB); the lead was told. The launcher waits for a card among GPUs 0, 1, 5 that
   carries no process AND is not held in the lock helper, then runs `launch/worker_gpu.sh` pinned to that card (`SENTINEL_GPUS=<k>`), queue `q_d1a.txt` = d1_g1_s0,
   d1_g2_s0, d1_g3_s0. Then by hand: `scripts/eval/sota_hydromet_v2_inner.py select --arm d1`, queue seeds 1–2 of the
   selected point (`--point <sel> --seed 1|2`), `abl_nograb` s0–2 (`--point abl_nograb --base <sel>`), `gate_d1a`,
   `abl_indep` s0–2, refits (`--refit`), stacks (`--stack d3|ref_stack|ref_stack_w`), `table --rescore`. Report the
   first D1 fit (job, GPU, PID, start) to the lead at once.
Not released: any validation/test/England number; the D2 grid; the DO stage; Powell; Tier 2; freeze; look.

## D1 progress (2026-11-11)
- Seed-0 grid on GPU 1: `d1_g1_s0` 13:50–14:14, `d1_g2_s0` 14:14–14:33, `d1_g3_s0` 14:33–15:01 EST (one process
  each, rc 0; ~0.16 s/step for hidden 192, 0.074 for hidden 128). 9 inner rows.
- **Selection written once 15:02 EST: `selected = g1`** (lowest seed-0 J; `sota_v2/d1/selection.json`, decisions
  row `ac5c0fb24f78`, combined under one state).
- Phase 2 queue `launch/q_d1b.txt` launched 15:03 EST through `d1_launch.sh d1b` (lock-aware; GPU 1 was free):
  `d1_g1_s1` 15:03–15:22, `d1_g1_s2` 15:22–15:42, `d1_abl_nograb_s{0,1,2}` 15:42–16:29 EST, all rc 0.
- **Gate G-D1a written once 16:30 EST: FAILED** (relative reduction 0.0205 < 0.03 on the 3-seed mean J_sonde, g1 vs
  abl_nograb; `sota_v2/gates/g_d1a.json`, decisions row `29ec9b38f6f1`). Claim configuration of every model = its
  no-grab variant: D1 `abl_nograb`, R-TD/R-TD-W `published`, G1/G2 `nograb`, P unchanged; stack `label_form` nograb.
- Phase 3 DONE 20:25 EST on GPU 1: `d1_abl_indep_s{0,1,2}` (16:31–18:27; ablation (b) as defined over g1) and
  `d1_abl_nograb_s{0,1,2}_refit` (18:27–20:25; claim-form refits), all rc 0. **D1 complete: 14 runs registered.** g1 grab-form refits not queued
  (not needed by a released step; lead asked). Then: stacks `d3`, `ref_stack`, `ref_stack_w` (need g1/g2 nograb
  s0–2 and P), `table --rescore`.

## Reference results as registered (M6V2/inner_v1, 36 rows at 12:58 EST 2026-11-11)
- R-TD fixed s0–s2 and published s0–s2: done (one process each, 14–21 min). `sota_v2/rtd/`.
- R-TD-W fixed s0–s2 and published s0–s2: done (one process each, 23–68 min, 9,637,604 params; the published recipe
  early-stops at epochs 0/3/4). `sota_v2/rtd_w/`.
- G1 and G2 seed 0 with selection (`sota_v2/g{1,2}/selection.json`, decisions_v1 rows `g1.sel`, `g2.sel`); inner
  rows J, J_sonde, J_grab. `sota_v2/g{1,2}/g{1,2}_sel_s0/`.
- P (`sota_v2/p/p_fixed`): DONE 20:57:51 EST, rc 0 (4 processes: 05:55–09:31, 09:31–12:56, 12:56–17:03,
  17:03–20:58; wall 15 h 02 min; CPU 56,345 + 53,940 s measured on processes 3–4, ≈ 91,000 s estimated for 1–2;
  ~3.6–3.8 cores average). The driver checks its 100-min deadline only before a member; a member = frozen
  `Air2StreamRegional` calibration (300 iterations, 4 threads, 3.3–4 h). Lead ruling C-1: the 2 h limit binds GPU
  processes only, so no deviation; figures sent to the lead 21:00 EST for entry 2. Rows: decisions `p.fixed`
  selection + inner `p.fixed_s0` J/J_sonde/J_grab.
- Pending: G1/G2 seeds 1–2 and no-grab forms (queued behind P in `launch/q_cpu.txt`); both reference stacks (after
  G-D1a). No failed run, no missing registry row.

## What is running (kill by PID only)
- First CPU worker `cpu` (PID 2491873) finished its queue with P at 20:57:51 EST and exited; the sampler
  (`p_cpu_sampler.sh`) exited with it (`launch/p_fixed_cpu.log` holds the CPU samples). Lead decision (a), 13:25 EST: P continues
  over the 2 h cap as an authorised deviation (recorded by the lead in entry 2 and the lead file); conditions: no
  edit of the driver/baseline, 300 iterations and 4 threads untouched, wall time of every process and the arm's CPU
  time reported. Read-only sampler `launch/p_cpu_sampler.sh` PID 2651516 writes CPU seconds of every worker child
  once a minute to `launch/p_fixed_cpu.log`. Process 1 05:55:19–09:31:25, process 2 09:31:25–12:56:36 (CPU time of
  those two not recorded; calibration wall times 12599.7 s and 11901.1 s).
- **Lead CPU ruling file** `docs/preregistration/hydromet_arch_v2_cpu_lead_ruling_20261111.md` (0444, sha256
  `0d21f6dfe13107e7b12df428648c7c0d5e14d620c3854ff9fe2bf5a810b37051`, row `a15c846c1d5f`): C-1 the 2 h limit binds
  GPU processes only (P's 3.5 h CPU processes exceed no stamped limit; logging conditions); C-2 authorised deviation:
  at most two M6 CPU jobs at once, ≤ 6 threads each, second worker only while load1 ≤ 48 (stops itself and its job
  by PID above), start/end/rc/CPU seconds logged, no entry twice, released work only (no D1, no selection, no stack).
- Second CPU worker `cpu2`: `launch/worker_load.sh cpu2 q_cpu2.txt`. First start 13:06:43 EST (worker PID 2668296,
  job PID 2668303); the load guard fired at 13:11:43 (load1 51.04 > 48): job killed by PID in its data load (rc 143,
  554 CPU s, nothing fitted, no registry row), worker stopped. Restarted by hand 13:21:03 EST at load1 37.6: worker
  PID 2729045, job `g1_sel_s1` python PID 2729052. Second guard stop 13:51:04 (load1 50.70): job killed after its
  features were built (5,965 CPU s lost — GBM members are cached only when a member completes; `members/` empty).
  Third start 13:59:54 EST, worker PID 2787718; **third guard stop 14:14:04** (job killed at the features stage
  again, 1,354 CPU s lost). Not restarted: three kills, ~8,000 CPU s lost, no GBM seed finished; the lead was asked
  (15:04 EST) whether to hold cpu2 until P ends or to allow a stricter start threshold. After the gate failed the
  no-grab GBM forms became the critical path (stack members), so cpu2 was restarted 16:31 EST at load1 35.7 (worker
  PID 2869325) within C-2 with `q_cpu2.txt` reordered: g1_nograb_s0–2, g2_nograb_s0–2, then g1/g2_sel_s1–2.
  **Fourth guard kill 16:36:25** (load1 48.06). Restarted 20:26:18 EST at load1 26.6, worker PID 2920899. `g1_nograb_s0` DONE 21:43 (77 min, 23,000 CPU s).
- Third worker `cpu3` (`worker_load.sh cpu3 q_cpu3.txt`, PID 2948677) started 21:44:40 at load1 14.5 under C-2 (two
  M6 CPU jobs at once now that P's worker is gone): G2 jobs g2_nograb_s0–2, g2_sel_s1–2; `q_cpu2.txt` cut at cpu2's
  consumed byte and now holds g1_nograb_s1–2, g1_sel_s1–2. Logs `launch/cpu2.log`, `launch/cpu3.log`.
- 2026-11-12 00:59 EST: g1_nograb s0–2 and g2_nograb_s0 done; cpu2 on `g1_sel_s1` (since 00:14), cpu3 on
  `g2_nograb_s1` (since 00:00). Both queues cut after the current job; chains `chain_cpu2b.sh` (PID 3007994 →
  `worker_load42.sh cpu2b q_cpu2b.txt`: g1_sel_s2, g2_sel_s2) and `chain_cpu3b.sh` (PID 3008000 → cpu3b
  `q_cpu3b.txt`: g2_nograb_s2, g2_sel_s1) start when the old workers exit. Then stacks + `table --rescore`.
- 01:06:22 **fifth guard kill** (cpu2, g1_sel_s1, load1 48.07, 14,689 CPU s lost; the stop rule at 48 is
  unchanged); cpu2 exited, chain started `cpu2b` (`worker_load42.sh`, start ≤ 42) on g1_sel_s2 at 01:07:03;
  g1_sel_s1 re-queued at the end of `q_cpu2b.txt`. cpu3 (PID 2948677) on g2_nograb_s1 since 00:00:12.
- 02:50 g1_sel_s2 done; 02:55 g2_nograb_s1 done (cpu3 queue finished); cpu2b on g2_sel_s2 since 02:50:34.
  **03:08:15 SIXTH guard kill** (cpu3b, g2_nograb_s2, load1 48.47, 1,627 CPU s; total 24,760). Not restarted —
  reported to the lead 03:10 with the proposal: kill cpu2b's grab-form job by PID and run g2_nograb_s2 as the one
  M6 CPU job (no second worker, no guard), then stacks and table. **Lead 03:13 EST: approved; ruling C-2
  WITHDRAWN** (delivered 5 of 6 no-grab seeds; cost 24,760 CPU s ≈ 6.9 core-hours; load premise lapsed, benefit
  nil). **Never start a second M6 CPU worker again without a new written ruling.** Executed 03:10:32: g2_sel_s2
  killed by PID (3081896; 3,155 CPU s), re-queued in `launch/q_cpu5_grab.txt` (g2_sel_s2, g2_sel_s1, g1_sel_s1 —
  start only after the append/resume, one at a time). Single unguarded worker `launch/worker.sh cpu4 q_cpu4.txt`
  started 03:11: g2_nograb_s2 → stack_d3 → stack_ref → stack_ref_w → table_rescore (logs `launch/cpu4.log`,
  `launch/<job>.out`). GPUs 0 and 1 are reserved for SENTINEL-Lite's comparator re-score: leave them alone.
- 06:18 **all six no-grab GBM seeds done.** 06:21:58 **BLOCKER: `stack_d3` failed before any fit** (no artefact, no
  row): code-pinned `stack/build.py` `load_member` raises when a member carries `inst` predictions (GBM no-grab
  members and P have 358 inner grab rows) while the no-grab stack's grab set is empty (n_grab_inner 0). Proposed
  one-condition fix (`if "inst" in z.files and n_grab_inner > 0:`), NOT applied: diff at
  `/tmp/claude-1016/-home-bcheng-STOCKHOLM/dbc009e4-477d-4528-910a-e89e964c5c0f/scratchpad/m6v2/stackfix/build.py.diff`,
  patched sha256 `47e9f277aaffda58bafc9d4b2da21e541787d0610106229466377e0bea8dc94c`. Needs the first
  `CODE PIN CHANGE` line (build.py, stack class; lead reads the diff), a ruling on B-4's "implemented with the
  first line" (proposal: defer the runner.py comparison), and the append order (entry 2+3 together, or stacks wait
  for entry 3). Sent 06:25 EST; **waiting for the lead.**
- 06:29:24 **`table --rescore` FAILED (second defect, code-pinned `gso_mt/trainer.py`):** the reported best epoch is
  `argmin(J)` (lines 300–301) while `best_state` is kept only on an improvement > min_delta 1e-4 (lines 271–273).
  Exactly one of 23 neural runs is affected: `d1_abl_indep_s2` (ablation (b) seed 2, reported only) — artefacts are
  epoch 2 (J 0.16367, J_sonde 0.11683, J_grab 0.35105), the three registry rows report epoch 8 (J 0.16359,
  J_sonde 0.12479, J_grab 0.31881; weights never saved). Gate, selection, references and stack members are not
  affected (replay of the gating on every history, 06:30 EST). Proposed: correction row + entry-3 record; trainer
  fix (report the saved-state epoch) under a `CODE PIN CHANGE` line with the stack fix; no `--rescore` until ruled.
  Sent 06:32 EST. No table written. Grab-form seeds (`q_cpu5_grab.txt`) wait.
- **Lead rulings S-1..S-5 (06:50 EST, by message; binding form to follow):** S-1 build.py line approved with a
  counted skip (`inst_ignored` in the stack's audit record) + two stack tests; S-2 B-4 comparison deferred until a
  code-pin line whose diff changes a fit, or the first runner.py entry (corrected wording), premise test required;
  S-3 trainer line approved on the 23-row before/after table + resumed-run demonstration, runs under it stay
  combinable; S-4 the three rows of d1.abl_indep_s2 superseded by the saved-state numbers (correction row
  `1ddb0d51985f` written 06:56); S-5 three entries: entry 2 (lead appends — I do NOT touch the file; confirmed
  with the lead), entry 3 small (lines + diffs + S-2 + S-4), entry 4 (stacks, table, former §9). `table` waits.
- **Entry-3 small draft written** `docs/preregistration/hydromet_arch_v2_entry3_small_draft.md` (sha256
  `9df1c212…a495`, 07:00 EST) with both live lines: build.py `e2272cf0…44eb` (counting version; the earlier
  47e9f277 is stale), trainer.py `08fbcb65…3e0d`; diffs in `scratchpad/m6v2/{stackfix,trainerfix}/`; demonstration
  tests `scratchpad/m6v2/test_fix_demo.py` (7 passed against pinned + patched). S-2(b) premise test added to the
  guard test file (passes). The earlier entry-3 draft (`hydromet_arch_v2_entry3_draft.md`) becomes entry 4.
- **Pause confirmed 06:55 EST** (nothing running or launching). **Entry 2 APPENDED AND STAMPED by the lead:
  row `12419170b007`** (supersedes `e956ed69fd42`); deviations file now sha256 `ef1807ee…edef7` (0444); the guard
  returns that row; D2 token present; code states {}. Entry-2 draft file stays as the reviewed copy.
- S-4 done the registry's way (07:02 EST): three field-based rows with `supersedes` — `86f5342a6c8c` (J),
  `e6cd443c8d83` (J_sonde), `e781d74d0ed2` (J_grab) — plus the narrative row `1ddb0d51985f`; the default frame now
  serves the saved-state numbers for `d1.abl_indep_s2`.
- **Entry 3 APPENDED AND STAMPED by the lead: row `c0cc484556f4`**, deviations sha `1148d38e…a042`;
  `stamped_code_states` returns both labels. §6 executed 07:48–07:50 EST: fixes applied (`stack/build.py`
  `e2272cf0…44eb`, `gso_mt/trainer.py` `08fbcb65…3e0d`; `verify_code_pins` lists both under
  `code_changed_under_stamp`), tests (i)–(ii) in the stack test file, (iii)–(iv) in the gso test file, S-2(b)
  premise test in the guard file; **145 passed, 0 failed**. Single worker `launch/worker.sh cpu6 q_cpu6.txt`
  (PID 3229769, started 07:50:40): stack_d3 → stack_ref → stack_ref_w → table_rescore → g2_sel_s2 → g2_sel_s1 →
  g1_sel_s1. Earlier entry-3 draft renamed `docs/preregistration/hydromet_arch_v2_entry4_draft.md` (header and
  stamps updated; §9 to fill with the stacks and the table). Campaign rule 7 addition (GPU card list = every card
  passing all three tests, else no launch) noted; no GPU work now.
- **08:02 three stacks DONE** (d3 / ref_stack / ref_stack_w, nograb, rows J + J_sonde; `inst_ignored` counted; both
  entry-3 labels in their release records); entry 4 §9 stacks part filled. **08:07 `table --rescore` FAILED again**
  on `d1_abl_indep_s2`: the pinned inner script reads `train_info.json`, not the registry, so the S-4 rows cannot
  reach it. Three remedies sent to the lead 08:09 (A: stamped rewrite of that run's `train_info.json` to what the
  fixed trainer would have written, old file kept beside it — recommended; B: a code-pin line for the inner script;
  C: re-run into a new directory). **Waiting for the ruling; no table exists.**
- Grab-form seeds: worker `cpu7` (08:08) was refused at 08:18 by the guard — g2_sel_s2's directory held a
  release.json of the killed 03:10 attempt (old code-pin state); likewise g1_sel_s1. Both void directories moved
  aside (`g2/g2_sel_s2.void_20261112T0819`, `g1/g1_sel_s1.void_20261112T0819`; no .done, no row, skipped by every
  reader). Single worker `launch/worker.sh cpu8 q_cpu5_grab.txt` (PID 3241864, since 08:20:01): g2_sel_s2 →
  g2_sel_s1 → g1_sel_s1, fresh directories. Lead informed 08:21. 14:10 EST: g2_sel_s2 DONE 11:23 (two
  processes, rows J/J_sonde/J_grab); g2_sel_s1 in its second process since 13:25; g1_sel_s1 next. Registry:
  102 `M6V2/inner_v1` rows, 7 `decisions_v1`. **15:56 EST: grab-form seeds DONE** (g2_sel_s1 14:14, g1_sel_s1
  15:56); worker cpu8 exited. **Every released run is complete and registered: 108 inner rows.** Nothing runs.
- **Lead ruling (A) for the table (16:xx EST), amending S-4 for this one derived summary:** the derived fields of
  `d1_abl_indep_s2/train_info.json` are recomputed programmatically from its preserved `history` with the stamped
  kept-epoch rule; old file kept as `train_info.json.epoch8`; both hashes + the script's in entry 4; diff shown;
  a test that the recomputation is deterministic and reproduces the other 22 files byte for byte; entry 4 states
  the amendment and its reason (the lead assumed the table read the registry). Void directories stay as they are.
  DONE 17:03 EST: script `scripts/data/hydromet_arch_v2_train_info_recompute.py` (sha256 `9ae0c06a…e804`; outside
  the pin records by name, deliberately — a one-off derivation tool); `--check` on all 23 runs: 22 byte-identical,
  1 differs; `--apply` on d1_abl_indep_s2: `train_info.json.epoch8` sha256 `31f932e7…0d07` (unmodified original),
  `train_info.json` sha256 `f92e7fe7…6c20`; only `best_epoch` (8→2), `best_J`, `best_j_sonde`, `best_j_grab` and
  `best_by_target` differ (five derived fields — `best_by_target` is the fifth, also derived from the epoch; the
  lead's condition named four), history and every other field identical. Test
  `test_train_info_recomputation_is_deterministic_and_reproduces_the_other_runs` in the gso test file (passes).
  **`table --rescore` DONE 17:10:03 EST, rc 0** (`sota_v2/inner_table.json`: 17 labels, 39 runs under one pin
  state, every rescored number equal to the recorded one). Full set **146 passed, 0 failed** (17:12). **Entry 4
  draft FINAL** (`docs/preregistration/hydromet_arch_v2_entry4_draft.md`): §9 complete (remedy (A) record with the
  three hashes, the diff, the S-4 amendment and its reason, the fifth derived field, the table's run); sha256 sent
  to the lead 17:13 EST for the independent review and stamp. **2026-11-13 14:09 EST: regenerated on the lead's
  reading** (sha256 `a83fa6d4…fe01`): a stale "Not yet run" drafting note in §9 deleted, the §9 defects note
  closed, §10 restated as the lead's rulings (P estimates accepted as marked; stack/table records accepted as
  filled), the part-estimated total marked. Lesson adopted: before sending any draft, read it against its own
  claims (pattern pass for forward-looking wording + by eye), not only its numbers against the registry.
  **Entry 4 APPENDED AND STAMPED: row `2db7ae265b5f`**, deviations file sha `d0d25c6b…41f9` (0444); released:
  nothing. **Nothing runs; clean stopping point.**
- 2026-11-13 14:12 EST: D2 cost/decision note sent to the lead (17 fits ≈ 7–15 GPU-hours on one card; the pinned
  grid is grab-form while E-5 wants the no-grab set — route (i) D1's pattern or (ii) a PIN CHANGE of d2.yaml, for
  the lead; claim bar: D2 no-grab 3-seed J_sonde < D1 claim form 0.11998 to be ordered first, and D3 with D2 below
  the references-only stacks 0.10996 to change the round's answer; honest prior ≈ 1 in 5). **D2 grid starts only on
  the lead's separate written word**, on an idle card per campaign rule 7 (every card passing all three tests in
  the list, else no launch), through the lock helper, ≤ 2 h per process.
- **Lead 14:2x EST: route (i) chosen (selection on grab-form J, as D1's — say so in the entry); D2 grid authorised
  on condition of a derived STOP RULE confirmed before the first fit.** Sent 14:30: bar **0.11890** on the selected
  point's seed-0 J_sonde (D1's measured claim/grid ratio 0.11998/0.11717 = 1.024 → translated bar 0.11717, plus one
  pooled seed-SD of 1.48 %; alternatives k=0 0.11717, k=2 0.12064; ratio uncertainty ≈ ±0.0025). Continue only if
  the selected point (lowest J) has seed-0 J_sonde ≤ 0.11890, else stop at 3 fits and report. Prior recorded: ≈ 1
  in 5; expected grid best J_sonde 0.120–0.130; a point below 0.11587 (G2 no-grab translated) would be the first
  physics-structured model to beat the best reference. **Lead confirmed 14:35 EST: bar 0.11890, k = 1; cards =
  the cap 0,1,3,4,5,6,7,8,9 filtered by rule 7 at launch time.** `sota_v2/d2/stop_rule.json` written 14:39 EST
  (rule, arithmetic, the three k values with their consequences, reference marks, prior, context, confirmation,
  release record). D2 grid launched 14:40 EST through `gpu_launch.sh d2a q_d2a.txt` (see `launch/d2a.log` for the
  card and `launch/d2_g1_s0.out` for the fit). **D2 GRID DONE 15:27 EST on GPU 0** (g1 14:39–14:53, g2 14:53–15:09,
  g3 15:09–15:27; ≈ 0.8 GPU-h). Seed-0 J_sonde: g1 0.12029, g2 0.13976, g3 0.12439; selection by J → **g3** (row
  `1571ad368d84`). **STOP RULE FIRED: 0.12439 > 0.11890 → D2 STOPPED at three fits** (even the grid minimum
  0.12029 is above the bar); outcome in `sota_v2/d2/stop_outcome.json` + a decisions row (15:29). No seed,
  ablation, no-grab variant or refit of D2; DO stage / G-DO closed. `table --rescore` rerun on worker `cpu10`
  (15:30) to show the three D2 points — DONE 15:36 (20 labels, 42 runs). Stop row `1458e5a6dc86`;
  `stop_outcome.json` sha `03f36e3d…52ce`. **Entry-5 draft written and sent 15:37 EST:**
  `docs/preregistration/hydromet_arch_v2_entry5_draft.md`, sha256 `f4b06106…3393` — do not edit; the lead
  appends and stamps. **Workstream at a stopping point: nothing runs, nothing on a GPU.** Still closed: the DO
  stage / G-DO, T-E, Tier 2, any validation-cell scoring or look (lead's decision, §6 item 2 of entry 5).
  Earlier plan text follows for the record: write `sota_v2/d2/stop_rule.json` (done), launch
  `launch/gpu_launch.sh d2a q_d2a.txt` with `ALLOWED="<cards>"` (rule 7: lists every card passing the three
  tests at launch time, launches nothing if none passes; worker_gpu.sh, lock helper, ≤ 2 h per process), report
  job/GPU/PID/start at once; after the 3 fits: `select --arm d2`, apply the stop rule, report; if continuing:
  seeds 1–2, abl_nodiel, abl_nomix, nograb (3 seeds each), refits of the no-grab form, stacks refreshed, table.
  After the entry-4 stamp: nothing of M6 is released beyond what exists — the D2 grid (no-grab set), the DO stage,
  T-E, Tier 2 and every look wait for the lead's written word. Note for the lead: the host's load oscillates 38–51 from other
  workstreams, so a stricter START threshold (e.g. ≤ 42) at the next restart would waste less; stop stays at 48. Queue: G1/G2 seeds 1–2 and no-grab forms (10 jobs). Log
  `launch/cpu2.log` (with `cpu_s` per process). If it stops on load (rc 6 in the log), restart it by hand when load1
  ≤ 48; it never runs a finished job twice (drivers return "already done").
- The three GPU workers finished their queues (rtd 22:25, rtdw_published 22:57, rtdw_fixed 00:15 EST). Nothing of
  mine on a GPU.
- Launcher: `sentinel_runs/hydromet/sota_v2/launch/worker.sh <worker> <queue>`; queue lines `gpu <job> <nn args>`
  (lock helper, `SENTINEL_GPUS=0,1,3,4,5,6,7,8,9`, `--min-free-mb 10000`) or `cpu <job> <script> <args>`; rc 75
  reruns; other rc stops the worker; stops under 65 GB free. Logs `launch/<worker>.log`, `launch/<job>.out`.
- **GPU state 2026-11-11:** another user holds GPUs 2, 3, 4, 6, 7, 8, 9; only 0, 1, 5 free. Check `nvidia-smi`
  immediately before every launch and take only an idle GPU (set `SENTINEL_GPUS` to the idle ones).

## Entry-2 draft (written, not appended)
`docs/preregistration/hydromet_arch_v2_entry2_draft.md`, sha256 `22f463e843edd3962504fbdd011eeff08e1bdbea71ca94cb0d1987f1eb1e8f27`
(2026-11-10 20:59 EST). Holds: the D2 temperature-stage entry (nets sha `5e554c31…85d5`, physics/constants/d2.yaml
shas, kill-rule record and row `afc1fbaebe0d`, bounded parameters and implementation constants, grab share 0.5),
corrections of entry 1 §8.1/§9.5/§9.8/§10, the code-pin record and the batch, the proposed `CODE PIN CHANGE` line,
the open points (compare `code_changed_under_stamp` or not; `synthetic.py` unpinned; kill-rule smoke ran with 183
static inputs), no `PIN CHANGE` line, and the one machine-read line `D2 RELEASED: … 5e554c31…85d5` at the end.
**Frozen at that byte state (lead, 13:25 EST): do not edit it; the lead commissions its independent review and adds
the two compute deviations (P over the 2 h cap; two CPU workers) himself. Any needed change: tell the lead first.**
The lead appends it byte for byte and stamps in the same step; the lead's expected ruling is that
`code_changed_under_stamp` is compared too — that is one key in `STATE_KEYS` of `gso_mt/runner.py`, to be changed
only under a stamped `CODE PIN CHANGE` line.

## Not written
Gate G-DO and the DO stage; the validation-cell scoring script (never run without the lead); co-scoring of lever
models. A new script under `scripts/{train,eval}/sota_hydromet_v2_*.py` fails `verify_code_pins` until stamped.

## Rules that bind every step
No git commit; kill by PID only; nothing installed into `sentinel2`; GPUs only through the lock helper, never GPU 2
or any GPU with another user's process; ≤ 2 h per process (`--resume`); one heavy CPU job at a time, ≤ 6 threads;
disk floor 60 GB (`df -h /` before every build); no England reading; no Powell row; Tier 1 only; reserved blocks
never read; frozen M6 code hash must not change; run `date` before writing any time; smoke J never tabulated.
