
---

## Entry 4 — 2026-11-12, 17:12 EST

Written by the M6 architecture-v2 engineer (AI-assisted). Status: **draft for the lead; not appended, not stamped**.
This text lives in `docs/preregistration/hydromet_arch_v2_entry4_draft.md` until the lead has had it reviewed,
appends it byte for byte and writes the new stamp row. The engineer does not touch the deviations file.

This entry discharges the obligations that the lead's files of 2026-11-11 assigned to "entry 2" and that entry-2
lead rulings E-1 moved to "entry 3" (entry 2 was frozen before those files were written and the physics arm was
still running); lead ruling S-5 of 2026-11-12 made entry 3 the small code-pin entry and moved these obligations,
the stacks and the rescored table here, to entry 4. It releases nothing by itself and contains no `PIN CHANGE`,
no `CODE PIN CHANGE` and no `D2 RELEASED` line. Any `CODE PIN CHANGE` example in this entry uses the literal
placeholder `<sha256>`.

Stamps since entry 1: entry 2 appended by the lead byte for byte from its reviewed draft (sha256 `22f463e8…8f27`),
stamp row `12419170b007`, deviations file `65a1599a…` → `ef1807ee0c735e36611a8f5e648c130f51acc8acac92dfac5554e6a68e0edef7`;
entry 3 (the two code-pin lines) appended from its draft (sha256 `89876999dd23af2d59049a6915398aca0c5f1ecb871d235b0d2919b337812dc2`),
stamp row `c0cc484556f4`, deviations file → `1148d38ea99e84200e004184174570c7276dd8ef5662d9842a52e36974b4a042`.
Both fixes were applied after that stamp (`stack/build.py` `e2272cf0…44eb`, `gso_mt/trainer.py` `08fbcb65…3e0d`;
`verify_code_pins` reports both under `code_changed_under_stamp`); tests (i)–(iv) and the S-2(b) premise test added;
full set 145 passed, 0 failed (07:50 EST); with the recomputation test of §9, **146 passed, 0 failed, 0 skipped**
(17:12 EST; `tests/test_hydromet_sota_v2_*.py` and `tests/test_reserved_loaders.py`, CPU, real registry and run
directories). Test files (unpinned, information): `test_hydromet_sota_v2_guard.py`
`28d52e9d79f9f92551bb905874afb872b5e2d3f438f52c5105fcba4596f301e4`, `test_hydromet_sota_v2_stack.py`
`1a8f31defd70c6e3485945bccc5d689861b4b0e725887803314c961ce5023415`, `test_hydromet_sota_v2_gso.py`
`fd1ace9fe204c034b701c9017b415aef02a898a28726101e21d6a17014a0843b`. The deviations sha256 is not a state key, so runs made under
`e956ed69fd42`, `12419170b007` and `c0cc484556f4` are one pin state; the code-pin map of runs made after the fixes
holds the two entry-3 labels, which S-2 and S-3 rule combinable with the earlier runs.

Files this entry cites and does not change:

| File | sha256 | Registry row |
|---|---|---|
| `docs/preregistration/hydromet_arch_v2_cpu_lead_ruling_20261111.md` | `0d21f6dfe13107e7b12df428648c7c0d5e14d620c3854ff9fe2bf5a810b37051` | `a15c846c1d5f` |
| `docs/preregistration/hydromet_arch_v2_batch_confirmation_20261111.md` | `e2914a8d6a361855438c23aef932af3ec58c30741b85e99f3523bb5b6428d60a` | `68544edc55b5` |
| `docs/preregistration/hydromet_arch_v2_entry2_lead_rulings.md` | `1d4fe733b5be990739f6d196eb303dd6e7a432dd30e6d11a3eab90f2578aff12` | `129fa226305d` |
| `docs/preregistration/hydromet_arch_v2_entry2_draft.md` (entry 2 as reviewed) | `22f463e843edd3962504fbdd011eeff08e1bdbea71ca94cb0d1987f1eb1e8f27` | — |
| `docs/preregistration/hydromet_arch_v2_entry1_lead_rulings.md` | `0c20e00354fa29b16c2f7798e335bf10203951a4e635b5ed02aada08f483fe9e` | — |
| `docs/preregistration/hydromet_arch_v2_code_pins.json` (never rewritten) | `574307a10dd417c03997890bf4022f6ac346be01de6e2a906acbfc1e350c0182` | `7744d6502add` |
| `configs/hydromet_sota/v2/pins.json` | `84958df5acf2e468a8ec926a5f59d779901f50a72375188b63723c71bff1c5d9` | `4a3779d5f227` |

### 1. The lead's CPU ruling of 2026-11-11 (C-1, C-2, C-3), quoted byte for byte from its §3

The ruling file is `docs/preregistration/hydromet_arch_v2_cpu_lead_ruling_20261111.md` (table above). Its §3 reads:

> ## 3. Rulings
>
> ### C-1 — the two-hour limit binds GPU processes, not the CPU physics chain (a reading, not a deviation)
>
> The "≤ 2 h per process (jobs stop at 110 min and resume)" of amendment §12 stands inside the bullet's GPU clause,
> between the lock-helper command and "never a GPU another process occupies"; the CPU clause of the same bullet sets
> "one heavy job at a time, ≤ 6 threads" and no time limit. The entry-1 compute bullet reads the same way: "at most
> 2 h per job" is qualified by "the lock helper for every GPU job", and its CPU clause is "at most 6 CPU threads per
> CPU job". **Ruling:** the two-hour per-process limit applies to GPU processes. The physics arm is CPU-only with 4
> threads, so its 3.5-hour processes exceed no stamped limit, and no deviation arises. P continues; it is not killed
> and not held.
>
> The lead's message to the engineer at 13:25 EST called this a deviation from a stamped resource limit. That
> characterisation was wrong and is corrected here: it is a reading of the stamped text, and this file is the
> binding form. The decision itself — P continues untouched — is unchanged.
>
> Conditions, which do not depend on the reading above: the code-pinned physics driver and the frozen baseline are
>   not edited; the 300 iterations, the 4 threads and every pinned constant stay as they are; the wall-clock start
>   and end and the CPU seconds of every process of the chain are logged, estimates are marked as estimates, and the
>   arm's totals are written into entry 2.
>
> ### C-2 — a second CPU worker: an authorised deviation, with a ceiling
>
> A second CPU worker running beside P does break stamped text: amendment §12 says "CPU: one heavy job at a time",
> and rule 5 of the campaign decisions says "keep CPU jobs sequential per workstream". This is a deviation and is
> recorded as one; it is not a reading.
>
> **Ruling:** the lead authorises, for the architecture-v2 round of M6 only, at most **two** CPU jobs of this
> workstream running at once, under all of the following, every one of which is a condition of the authorisation:
>
> - Each job uses at most 6 threads, so at most 12 threads in all for M6.
> - The second worker starts a job only while the one-minute load average is at most 48, and it stops itself and the
>   job it started — by PID, never by name — when the load average goes above 48.
> - The start time, end time, exit code and CPU seconds of every process of both workers are logged, and the figures
>   go into entry 2.
> - No queue entry is run twice: the first worker's queue is cut at the byte it had consumed, as the engineer
>   reports, and the second worker's queue holds only the G1 and G2 seeds 1-2 and the no-grab forms.
> - The second worker runs released work only. It runs no D1 grid fit, no selection on D1 and no stack: entry-1
>   rulings §3 step 4 is unchanged — "The first D1 grid fit, any selection, gate G-D1a and any stack wait for that
>   confirmation."
> - No recipe, seed, constant, bound, iteration count or thread count changes because of this ruling, and no pinned
>   file is touched.
>
> Reason for authorising it rather than refusing it: the machine has real headroom (load 29.2 of 48 cores, the
> physics arm using about 1.4 of them), 7 of the 10 GPUs carry another user's work so the queue cannot be moved to a
> GPU, and the alternative is about seven hours of idle waiting for work that is already released. The purpose of
> the stamped sentence is to keep a shared machine usable, not to cap throughput, and the load guard serves that
> purpose directly. Nothing about the scientific content of any arm changes.
>
> ### C-3 — everything else is unchanged
>
> - GPU rules stand in full: the lock helper for every GPU job, at most 2 h per GPU process, never a GPU that
>   carries another user's process. At the time of writing another user holds GPUs 2, 3, 4, 6, 7, 8 and 9, so only
>   0, 1 and 5 may be taken, and only after `nvidia-smi` is checked immediately before the launch.
> - The 60 GB free-disk floor stands; `df -h /` before every build or download.
> - The release gate is untouched. No D1 grid fit, no selection on it, no gate G-D1a and no stack before the lead's
>   written confirmation of the code batch.
> - This ruling expires with the architecture-v2 round of M6 and extends to no other workstream. Another workstream
>   that wants a second concurrent CPU job asks the lead for its own ruling.

### 2. The physics arm P: wall clock and CPU seconds of the chain (C-1 conditions)

Run `sota_v2/p/p_fixed`, configuration `p_fixed`, CPU only, `threads: 4` and 300 iterations as pinned in
`physics.yaml`; no file edited; members cached on completion (`member_<tag>_<kind>.joblib`). The driver checks its
100-minute deadline before a member starts, never inside one (entry 2 does not cover this; the lead's C-1 reads
the stamped 2 h limit as binding GPU processes only, so no deviation arises).

| Process | Wall clock (EST, 2026-11-11) | Member fitted | Calibration s | Donors | CPU s (user+sys) |
|---|---|---|---|---|---|
| 1 | 05:55:19–09:31:25 (3 h 36 min) | inner / site_cell | 12,599.7 | 1,056 of 1,064 | not sampled — **estimate** ≈ 47,000 |
| 2 | 09:31:25–12:56:36 (3 h 25 min) | refit / site_cell | 11,901.1 | 1,227 of 1,239 | not sampled — **estimate** ≈ 44,000 |
| 3 | 12:56:36–17:02:57 (4 h 06 min) | inner / basin_mean | 14,291.9 | 1,056 of 1,064 | **56,345** (measured) |
| 4 | 17:02:57–20:57:51 (3 h 55 min) | refit / basin_mean, then the scoring | 13,605.3 | 1,228 of 1,239 | **53,940** (measured) |

- Totals: wall clock 15 h 02 min 32 s over four processes (exit code 75 three times, 0 once); CPU seconds
  110,285 measured (processes 3–4) + ≈ 91,000 **estimated** (processes 1–2) ≈ 201,000 s ≈ 56 core-hours — a total
  that is part measured and part estimated, and is to be read as such wherever it is quoted.
- Measurement: a read-only sampler (`launch/p_cpu_sampler.sh`, started 13:01 EST) read `/proc/<pid>/stat` of the
  worker's child once a minute (`launch/p_fixed_cpu.log`); the figure of a process is its last sample, at most 60 s
  before its exit. Processes 1–2 ran before the sampler existed; their estimates are wall time × 3.64 cores, the
  ratio measured on processes 3–4 (56,345 / 14,781 s and 53,940 / 14,094 s), and are marked as estimates.
- Correction of the engineer's 13:00 EST message ("about 1.4 of 48 cores", repeated in the ruling's §2): that was a
  one-moment reading during data loading; over the calibration the process averaged 3.6–3.8 cores (4 torch threads
  plus numpy). The ruling's reasoning does not depend on the figure.
- Result rows: `M6V2/decisions_v1` `p.fixed` (member selection) and `M6V2/inner_v1` `p.fixed_s0` J, J_sonde,
  J_grab; `release.json` lists the four jobs, all under stamp row `e956ed69fd42`, pins `84958df5…`, code pin
  `574307a1…`, both change maps empty.

### 3. The second CPU worker (C-2 conditions) and the kills of its load guard

Implementation: `launch/worker_load.sh` (from 2026-11-12 00:59:45 EST `launch/worker_load42.sh`): CPU jobs only,
6 threads (`OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=6`, GBM `n_jobs: 6`), a job starts only while the one-minute load
average (`/proc/loadavg`, exact float compare) is at most the start threshold, the running job is killed by PID and
the worker exits when load1 > 48 (checked every 30 s); start, end, exit code and CPU seconds (last `/proc` sample
within 30 s of exit) of every process are logged in `launch/<worker>.log`. Queues were cut at the consumed byte of
the running worker's file descriptor before every split, so no entry ran twice and none was dropped.

**Kills by the load guard** (every one on `load1 > 48`; the GBM driver caches a member only when it completes, so a
kill during the 11–13-minute feature build or inside a member loses that work entirely; nothing partial was
registered and no registry row was written for a killed attempt — lead's answer of 2026-11-12, item 2):

| # | Kill time (EST) | Job | load1 | CPU s lost |
|---|---|---|---|---|
| 1 | 2026-11-11 13:11:43 | g1_sel_s1 | 51.04 | 554 |
| 2 | 2026-11-11 13:51:04 | g1_sel_s1 | 50.70 | 5,965 |
| 3 | 2026-11-11 14:13:24 | g1_sel_s1 | 50.02 | 1,354 |
| 4 | 2026-11-11 16:36:25 | g1_nograb_s0 | 48.06 | 571 |
| 5 | 2026-11-12 01:06:22 | g1_sel_s1 | 48.07 | 14,689 |
| 6 | 2026-11-12 03:08:15 | g2_nograb_s2 | 48.47 | 1,627 |

Total lost: **24,760 CPU s across six kills — about seven core-hours of repeated feature builds — the
cost of the C-2 authorisation**, stated next to it so that a reader sees that the second worker bought throughput
at that price. The host's load1 came from other workstreams and oscillated between about 25 and 51 during the day
of 2026-11-11. Kill 6 happened under the raised start threshold (the job had started at load1 ≈ 33) and was reported
to the lead at once (lead's answer 2 of 2026-11-12: a sixth kill triggers a reconsideration of the arrangement); the
worker was not restarted pending that word.

**Withdrawal of C-2 (lead, 2026-11-12 03:13 EST; binding form in the entry-3 rulings).** C-2 was authorised, used,
measured and then withdrawn on evidence. It did not fail: it delivered five of the six no-grab seeds in parallel
(`g1_nograb_s0–2`, `g2_nograb_s0–1`), faster than one worker would have. It cost 24,760 CPU s (about 6.9
core-hours) of repeated feature builds across six kills. It was withdrawn because its benefit was exhausted — with
one seed left on the critical path, concurrency bought nothing while the toll continued — and because the premise
it was granted on had lapsed: the lead authorised it at a load of about 29 of 48 cores, when a second worker would
have filled idle capacity, and other workstreams then consumed that capacity (the lead records this as the lead's
misjudgement, not the engineer's). Reverting to the stamped baseline removes a deviation rather than adding one, so
the direction needed no new authorisation; **no second M6 CPU worker starts again without a new written ruling,
whatever the load does.** Executed 2026-11-12 03:10:32 EST: the second worker's grab-form job `g2_sel_s2` (PID
3081896, 3,155 CPU s, not on the critical path) was killed by PID and re-queued; `g2_nograb_s2` then ran as the one
M6 CPU job (6 threads, no load guard), followed on the same single worker by the three stacks and the rescored
table (§9), and only afterwards by the remaining grab-form seeds one at a time.

**Change of the start threshold.** On the lead's answer of 2026-11-12 (item 3: start only while load1 ≤ 42, the
stop at 48 unchanged — more conservative than C-2, allowed without a new ruling), the threshold took effect at
**2026-11-12 00:59:45 EST**: the two running workers had their queues cut after their current jobs and
`worker_load42.sh` took the remaining lines as each exited. Kill 5 happened after that time under the unchanged
stop rule (the job had started at 00:14:51 under the old start rule).

**Processes of the second worker(s) that completed** (one process unless stated; CPU s as sampled):

| Job | Start–end (EST) | Exit | CPU s |
|---|---|---|---|
| g1_nograb_s0 | 2026-11-11 20:26:18–21:43:19 | 0 | 23,000 |
| g1_nograb_s1 | 21:43:19–23:08:50 | 0 | 26,339 |
| g1_nograb_s2 | 23:08:50–00:14:51 | 0 | 19,308 |
| g2_nograb_s0 | 21:44:40–23:25:41 (75), 23:25:41–00:00:12 (0) | 75, 0 | 28,159 + 8,241 |
| g1_sel_s2 | 2026-11-12 01:07:03–02:50:34 | 0 | 30,244 |
| g2_nograb_s1 | 00:00:12–02:07:44 (75), 02:07:44–02:55:44 (0) | 75, 0 | 38,104 + 11,326 |
| g2_nograb_s2 (single worker after the C-2 withdrawal) | 03:11:20–05:27:51 (75), 05:27:51–06:18:25 (0) | 75, 0 | not sampled (plain worker) |
| g2_sel_s2 (fresh directory; the 02:50 attempt's directory moved aside as `g2_sel_s2.void_20261112T0819`) | 08:20:01–10:28:43 (75), 10:28:43–11:23:25 (0) | 75, 0 | not sampled |
| g2_sel_s1 | 11:23:25–13:25:36 (75), 13:25:36–14:14:31 (0) | 75, 0 | not sampled |
| g1_sel_s1 (fresh directory; the killed attempts' directory moved aside as `g1_sel_s1.void_20261112T0819`) | 14:14:31–15:56:15 | 0 | not sampled |

Two workers ran at once from 2026-11-11 21:44:40 EST (after the physics worker had exited): at most two M6 CPU jobs,
12 threads in all, as C-2 allows.

### 4. B-6: the five dedicated tests, and the B-2 closure test (E-2)

- **B-6** (batch confirmation): five tests appended to `tests/test_hydromet_sota_v2_guard.py` on 2026-11-11, one per
  mutation of the reviewer's T1 — M05 `verify_code_pins` compares the whole sha256 (prefixes of 12, 32, 60 and 63
  characters refused); M12 `check_release` refuses 12-, 63- and 65-character and non-string values on every sha256
  key; M20 `assert_combinable` refuses runs whose `pins_sha256`, `code_pins_sha256` or `changed_under_stamp` agree
  only on a prefix (8, 32, 63); M25 `log_inner` refuses a smoke run and calls `log_result` zero times; M29 the pin
  script refuses to re-write an existing code-pin record before hashing anything and leaves its bytes and mode
  (0444) intact. Result: 5 passed; the full set `tests/test_hydromet_sota_v2_*.py` + `tests/test_reserved_loaders.py`
  **139 passed, 0 failed, 0 skipped** (2026-11-11 13:22 EST, CPU, real registry).
- **B-2 as enforced by E-2:** test `test_b2_closure_files_bind_at_the_confirmed_hashes` (same file, 2026-11-12
  01:08 EST) asserts the four hashes of the batch confirmation's B-2 table — `sentinel/hydromet_sota/gbm.py`
  `e97af854…9126`, `data.py` `75ffc6ea…742d`, `runner.py` `751d2c71…15b8`, `__init__.py` `04b4b42c…4d56` — and
  that none of the four labels has entered `code_pin_targets()`. Result: 1 passed; full set **140 passed, 0 failed, 0 skipped**
  (2026-11-12 01:11 EST). This test is what discharges E-2. **The four labels did not enter `code_pin_targets()`,
  and must not be added there by a later reader as a "fix":** `code_pin_targets()` lives in `gso_mt/runner.py`,
  which is code-pinned and in the fit-code class of B-4, so editing it would need `CODE PIN CHANGE` lines and would
  make every later run non-combinable with the 36 reference fits (E-2). They enter `code_pin_targets()` only under
  the first entry that must change `gso_mt/runner.py` for an independent reason, with the lead's reading of that
  diff. `gso_mt/runner.py` is not edited; the code-pin record is not rewritten.
- Test file `tests/test_hydromet_sota_v2_guard.py` sha256 `da0c220d7bdb4a4daee68ea657f2648e63d96a30ae5c41c9abc50132c8a04e05`
  (not code-pinned; stored here as information). No code-pinned, pinned, lever or frozen file was touched since the
  code-pin record was written; `verify_code_pins` and `verify_pins` pass with empty change maps; the frozen M6 code
  hash is `5bd7d3292a29aa9beb46cd1da5e480ca58b3856eeb909dd7fd43b0e3561fd60b`.

### 5. The fit-code class of ruling B-4 (approved by the lead on 2026-11-12, item 1) — recorded, not implemented

Labels exactly as `code_pin_targets()` names them, plus the four B-2 files (which stay outside
`code_pin_targets()` under E-2):

- **Fit-code class (equality required to combine fit runs):** `sentinel/hydromet_sota/gso_mt/__init__.py`,
  `sentinel/hydromet_sota/gso_mt/criterion.py` (J selects the early-stopping epoch, hence which weights are the
  model), `sentinel/hydromet_sota/gso_mt/gbm_ref.py`, `sentinel/hydromet_sota/gso_mt/nets.py`,
  `sentinel/hydromet_sota/gso_mt/runner.py`, `sentinel/hydromet_sota/gso_mt/trainer.py`,
  `sentinel/hydromet_sota/thermox/__init__.py`, `sentinel/hydromet_sota/thermox/nets.py`,
  `scripts/train/sota_hydromet_v2_nn.py`, `scripts/train/sota_hydromet_v2_gbm.py`,
  `scripts/train/sota_hydromet_v2_physics.py`; and `sentinel/hydromet_sota/gbm.py`, `sentinel/hydromet_sota/data.py`,
  `sentinel/hydromet_sota/runner.py`, `sentinel/hydromet_sota/__init__.py`.
- **Recorded for combining fit runs, but binding within their own kind** (lead's addition): `sentinel/hydromet_sota/gso_mt/gates.py`
  (two gate evaluations combine only if equal), `sentinel/hydromet_sota/stack/__init__.py`, `stack/build.py`,
  `stack/convex.py` and `scripts/train/sota_hydromet_v2_stack.py` (two stack runs combine only if all four are
  equal), `scripts/eval/sota_hydromet_v2_inner.py`, `scripts/data/sota_hydromet_v2_pins.py`.
- Implemented and tested together with the first entry that must change `gso_mt/runner.py` for an independent
  reason (E-2), with the lead's reading of that diff (B-3) and the B-2 labels, all in one entry. Today every
  `code_changed_under_stamp` map is empty, so the current rule and this rule give the same answer for every run.

### 6. ρ·c_p of water: page citation (E-4) — the value stays nominal

- Pinned value: `RHO_CP_WATER = 4.184e6 J m⁻³ K⁻¹` in `gso_mt/constants.py` (sha256 `fc668307…4712d7`), used by
  `thermox/physics.py` as `RHO_CP`, only in the D2 relaxation rate `k_day = exchange_scale · K · 86 400 / (RHO_CP · D)`.
- Source read on 2026-11-12 (01:09 EST): NIST Chemistry WebBook, SRD 69, "Isobaric Properties for Water", P = 1 atm,
  data from the IAPWS-95 formulation (Wagner, W. and Pruß, A., *J. Phys. Chem. Ref. Data* 31(2):387–535, 2002;
  IAPWS R6-95(2016)), URL `https://webbook.nist.gov/cgi/fluid.cgi?Action=Load&ID=C7732185&Type=IsoBar&P=1&PUnit=atm&TLow=0&THigh=30&TInc=5&TUnit=C&DUnit=kg%2Fm3`.
  Values as printed: at 20.01 °C density 998.21 kg m⁻³ and c_p 4.1840 J g⁻¹ K⁻¹ → ρ·c_p = 4.1765·10⁶ J m⁻³ K⁻¹;
  over 0.01–30.01 °C the product runs from 4.2187·10⁶ (0.01 °C: 999.84 × 4.2194) to 4.1616·10⁶ (30.01 °C:
  995.65 × 4.1798).
- Reading, ruled by the lead on 2026-11-12 (answer 1 to this draft; binding form in the entry-3 rulings): the
  pinned 4.184·10⁶ equals c_p at 20 °C times a density of exactly 1000 kg m⁻³; it is 0.18 % above the source
  product at 20 °C and lies inside the range the source gives over stream temperatures. The source gives a
  temperature-dependent range, not one other figure, so under E-4 **the pinned value does not change**; its status
  word is **nominal**, with this citation. The 0.18 % offset is absorbed by the learned `exchange_scale` and
  `depth_ref_m` and does not appear in the fitted temperature. The E-4 condition stands and is the more important
  half of that ruling: D2's learned depth and exchange scale are never reported as physical estimates, in any
  table, figure or write-up.
- The equilibrium-temperature concept (Edinger, Duttweiler & Geyer 1968) keeps status *secondary*: no copy was read.

### 7. State of the released work at the time of writing (all under stamp row `e956ed69fd42`)

- **D1 complete, 14 runs:** grid `d1_g1_s0`, `d1_g2_s0`, `d1_g3_s0` (2026-11-11 13:50–15:01 EST, GPU 1);
  selection written once 15:02 EST — **g1** (lowest seed-0 J, no tie; `sota_v2/d1/selection.json`, row
  `ac5c0fb24f78`); `d1_g1_s1`, `d1_g1_s2`; ablation (a) `d1_abl_nograb_s0–2`; ablation (b) `d1_abl_indep_s0–2`;
  refits `d1_abl_nograb_s0–2_refit` (claim form; E = best epoch + 1 on fit + inner rows). Every GPU process under
  2 h (longest 91 min); the lock helper for every job; the grid on GPU 1 throughout; no card another process held.
- **Gate G-D1a, evaluated once, FAILED:** relative reduction of the 3-seed mean J_sonde, g1 against abl_nograb,
  **0.0205** against the threshold 0.03; `sota_v2/gates/g_d1a.json`, row `29ec9b38f6f1` (2026-11-11T21:30:17Z),
  written before any other model's variant. Consequence (amendment §8): every model's claim configuration is its
  no-grab variant — D1 `abl_nograb`, R-TD and R-TD-W `published`, G1 and G2 `nograb`, P unchanged (one form);
  stack label form `nograb`. The grab-form runs keep their rows and their place in every table. Nobody re-reads the
  threshold.
- **Ablation (b)** is, as stamped in `d1.yaml`, an ablation of the grab-form point g1; it is read against a claim
  configuration that is now the no-grab variant, and every table that shows it says so (lead's answer item 4).
- **The g1 grab-form refits were not run** (lead's answer item 5): no released step needs them; every table that
  reports g1 in its grab form states that its figures are the early-stopped inner ones.
- **References:** R-TD and R-TD-W, both forms, seeds 0–2 (12 runs); G1 and G2 seed 0 with selection (`g1.sel`
  `g2.sel` rows); P (§2); G1 no-grab seeds 0–2; G2 no-grab seed 0 (§3); the rest in §9.
- Registry at 2026-11-12 15:57 EST, every released run complete: `M6V2/inner_v1` 108 rows (R-TD 15, R-TD-W 15,
  G1 18, G2 18, P 3, D1 33 — of which `d1.abl_indep` 12 = 9 + the 3 superseding rows of §5-of-entry-3 —, stacks 6);
  `M6V2/decisions_v1` 7 rows (kill rule, g1.sel, g2.sel, d1 selection, G-D1a, p.fixed, the S-4 narrative
  correction); `M6V2/pins_v1` 2 rows. The grab-form GBM seeds `g2_sel_s2` and `g1_sel_s1` ran in fresh directories
  after the guard refused the directories of their killed attempts (a run never spans two code-pin states); those
  directories were moved aside with the suffix `.void_20261112T0819`, not deleted, and hold no `.done` and no row. No validation-, test-block or England number exists for any
  arch-v2 model; `M6SOTA/inner_v1` rows and lever run directories were not opened.

### 8. The kill-rule sentence of entry 2 §1.6 (E-3), and E-5

- E-3 is the correct reading: the 183 static inputs of the kill-rule smoke arose *because the frozen normaliser is
  fitted on the 20 fit sites of the smoke subset (entry 1 §2.1)* — a static column is kept only if it has more than
  one distinct value and at most 50 % missing at the fit sites, and 8 rare StreamCat columns were constant across
  those 20 sites — not because the smoke loader left out the new USGS sites. The record (row `afc1fbaebe0d`,
  183 inputs, 61,973 parameters, `thermox/nets.py` `5e554c31…85d5`) is accepted as the measurement and not repeated.
- E-5: the D2 grid runs only on the **no-grab** label set, after the lead's written word; the `D2 RELEASED` line of
  entry 2 removes the code refusal and nothing else. No D2 point, ablation or variant has run.

### 9. Stacks and the inner table

**Stacks (2026-11-12, after the entry-3 stamp and the two fixes; one CPU worker, no load guard; label form
`nograb` from `sota_v2/gates/g_d1a.json`; 20 inner basin groups cross-fitted, 0 labelled inner rows dropped):**

| Stack | Run | Wall clock (EST) | Members (seed means of 3) | Absent | `inst_ignored` per member (n_runs) | Rows |
|---|---|---|---|---|---|---|
| D3 SENTINEL-Stack | `sota_v2/d3/d3_fixed` | 07:50:40–07:54:20 | d1 (`abl_nograb`), rtd (`published`), g2 (`nograb`) | d2 (not released for a grid run) | d1 0, rtd 0, g2 3 | `d3.fixed_s0` J, J_sonde |
| references-only control | `sota_v2/ref_stack/ref_stack_fixed` | 07:54:20–07:58:07 | rtd, g1, g2 | — | rtd 0, g1 3, g2 3 | `ref_stack.fixed_s0` J, J_sonde |
| references-only with R-TD-W (L11.5) | `sota_v2/ref_stack_w/ref_stack_w_fixed` | 07:58:07–08:01:43 | rtd, rtd_w, g1, g2 | — | rtd 0, rtd_w 0, g1 3, g2 3 | `ref_stack_w.fixed_s0` J, J_sonde |

In the no-grab form no J_grab exists and the inst endpoints take the daily weights (entry 1 §9.4); the counted
skips are the GBM members' reported-only hour-resolved predictions (S-1). Every stack's `release.json` holds
`code_changed_under_stamp` with the two entry-3 labels; `combined_runs` records the member runs' state. The weights
per endpoint are in each `weights.json`. `sota_v2/d3/d3_fixed/log.txt` also holds the lines of the void attempt of
06:21 (before the fix; no release record, no row).

**The rescored inner table — and the remedy that made it possible (lead ruling (A) of 2026-11-12, which amends
S-4 for one derived summary).**

- First run, 08:01:43–08:07:31 EST: `table --rescore` FAILED on `d1_abl_indep_s2` ("rescored 0.11683 differs from
  the registered 0.12479"). Cause: the table does not read the registry; `read_info` in the code-pinned
  `scripts/eval/sota_hydromet_v2_inner.py` reads each run's `train_info.json`, so the three superseding rows of
  entry 3 §5 (which correct the registry's default view) could not reach it, and that file still held the epoch-8
  summary the pinned trainer had written. No table was written. The engineer put three remedies to the lead.
- **Ruling (A)**, with its reason: (B) a code-pin line making `read_info` prefer the registry was refused because
  the table would then depend on registry state instead of run artefacts and stop being reproducible from the run
  directories alone — a permanent change to how every future table is derived, taken to fix one run; (C) a re-run
  needs GPU time the lead cannot allocate and an artefact moved anyway. (A): the derived summary of that one file
  is **recomputed programmatically** from its preserved `history` with the stamped kept-epoch rule — not
  hand-edited. The history is the preserved primary record; `best_epoch` and the `best_*` fields are a derived
  summary of it whose derivation was wrong; recomputing a derived summary from a preserved input with the corrected,
  stamped rule is not altering a record.
- **S-4's "run artefacts untouched" is amended by this ruling.** Reason: S-4 was written when the lead believed the
  registry correction would reach the table, and it did not — the lead assumed the table read the registry; the
  engineer found that it reads the file. The amendment is narrow: this one derived summary, in this one run, by
  recomputation. It is not a licence to edit run artefacts generally.
- Execution, 2026-11-12 17:03 EST: script `scripts/data/hydromet_arch_v2_train_info_recompute.py`, sha256
  `9ae0c06a13f7da059924debe4ea13d8a243f34ea91a7155aece96a72bc77e804` (kept; by name outside the two pin records on
  purpose — a one-off derivation tool, recorded here). Its rule is the stamped trainer's: the kept epochs are the
  first finite J and every J below the best so far by more than `min_delta` (read from the run's `config.json`,
  1e-4); the reported epoch is the last kept one; the file is written with the drivers' own writer. `--check` on all
  23 finished early-stopped runs: 22 reproduce their existing `train_info.json` **byte for byte**, `d1_abl_indep_s2`
  differs. `--apply` on that run: the original kept unmodified as `train_info.json.epoch8`, sha256
  `31f932e78ca27a310dcf47ac1105c1a21e0e8775e0cb5fe87bc8bfaf175f0d07`; the new `train_info.json`, sha256
  `f92e7fe73ef689713c67f5c751d2d63010da3b741d121ff79fba7afddbd66c20`. Diff of the two (history and every other field
  identical; same byte length, 14,354):

```text
 "best_epoch": 8 -> 2
 "best_J": 0.16359480996374398 -> 0.16367329855912616
 "best_j_sonde": 0.12479218561202288 -> 0.1168285422027111
 "best_j_grab": 0.31880530737062845 -> 0.35105232398478636
 "best_by_target": {temp_c_mean 0.05346 -> 0.05791, temp_c_7dadm 0.06510 -> 0.06863,
                    do_mgl_mean 0.19595 -> 0.17264, do_mgl_min 0.18465 -> 0.16814}
```

  Five derived fields changed, not four: `best_by_target` (the per-target terms of the best epoch) is derived from
  the same epoch index and had to follow it, or the file would be internally inconsistent; the engineer reports this
  as a deviation from the ruling's wording "the four derived fields", in its spirit.
- Test (ruling condition 4): `test_train_info_recomputation_is_deterministic_and_reproduces_the_other_runs`
  (`tests/test_hydromet_sota_v2_gso.py`, unpinned): the recomputation is deterministic, changes nothing outside the
  derived fields, leaves refit summaries untouched, and reproduces every other finished run's `train_info.json`
  byte for byte against the real run directories.
- **Second run, 17:04:03–17:10:03 EST, one CPU worker, rc 0:** `table --rescore` recomputed J_sonde and J_grab of
  every model from its `inner_pred.npz` with the shared criterion code on the pinned pool's inner rows and found
  every recomputed number equal to the recorded one (tolerance 1e-4 relative). `sota_v2/inner_table.json`:
  17 labels (d1_g1/g2/g3, d1_abl_nograb, d1_abl_indep, rtd_fixed, rtd_published, rtd_w_fixed, rtd_w_published,
  g1_sel, g1_nograb, g2_sel, g2_nograb, p_fixed, d3_fixed, ref_stack_fixed, ref_stack_w_fixed), 39 runs combined
  under one pin state (`code_changed_under_stamp` empty for runs before the entry-3 fixes, the two entry-3 labels
  for the stacks), `rescored: true`, split "inner (train-role inner groups × train block)". The table reports
  d1_abl_indep (ablation (b)) as an ablation of the grab-form point g1 read against a claim configuration that is
  the no-grab variant, and g1_sel / d1_g1 grab-form figures as early-stopped inner numbers (no refits were run) —
  lead's answers 4 and 5 of 2026-11-12. No validation-, test-block or England number exists.

_Two defects found on 2026-11-12 when this step was first run, both reported to the lead at once and both in
code-pinned files; neither produced a row or an artefact: (a) 06:21:58 `stack_d3` refused the no-grab GBM members
(`stack/build.py` `load_member` aligns a member's hour-resolved predictions to the stack's grab set, which is empty
in the no-grab form); (b) 06:29:24 `table --rescore` found that `d1_abl_indep_s2` registers the numbers of epoch 8
while its saved state is epoch 2 (`gso_mt/trainer.py` reports `argmin(J)`, but keeps `best_state` only on an
improvement above min_delta = 1e-4; the two epochs differ by 8e-5 in J). Replaying the gating on every finished
neural run (23) shows this one run affected and no other; the gate, the selection, the references and the stack
members are unaffected. The lead's rulings on both (S-1 to S-5 of 2026-11-12) and the two code-pin lines they
required are entry 3 (stamp row `c0cc484556f4`); the stacks and the table above ran after those fixes were applied._

### 10. Decisions of this entry, as ruled by the lead on 2026-11-13 (binding form in the entry-4 rulings)

1. §2, the estimated CPU seconds of P's processes 1–2: **accepted as marked** — the method is stated (wall clock ×
   3.64 cores), the ratio is measured on processes 3–4, the sampler's start time is the reason the two could not be
   measured, and both figures carry the word *estimate*; the totals that include them say so wherever they appear.
2. §9, the stack and table records: **accepted as filled**, including the amendment of S-4 for the one derived
   summary and its reason, and the fifth derived field (`best_by_target`) handled in the spirit of the ruling's
   wording ("the four derived fields"), which was incomplete.
(§6 ρ·c_p and §3 the five kills were answered by the lead on 2026-11-12 and are recorded above as ruled; nothing
in this entry is left for the lead to decide.)

Regenerated 2026-11-13 14:09 EST from the version the lead read (sha256
`2645520fc7dba2c8cbe07abef4a035376fb31dc85125354e6accb4e98df694d1`) with three edits the lead required: a stale
drafting note in §9 deleted, the defects note of §9 closed, §10 resolved and the part-estimated totals marked.
