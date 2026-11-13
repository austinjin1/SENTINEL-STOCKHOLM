# SENTINEL-Sonde (M1) architecture-v2 package — follow-up 02: card entry after the CPU build; a memory allowance from the first complete run; the peak check on both passes; the first complete fit recorded

Written by the M1 workstream, 2026-11-13 00:38 EST (time from `date` in the command that wrote this file). Second dated,
append-only follow-up to the package `docs/preregistration/sonde_arch_v2_deviations_v2.md` (sha256
`a534fc7517ea3ff078068a7c2ed11f2bc16c152b28be950195af61d9ce75b657`, 0444, not edited) and to follow-up 01
(`docs/preregistration/sonde_arch_v2_deviations_v2_followup_01.md`, sha256
`e3e1bb5c4dcb50e83e3348a2db1cdd1e1faea6ad2fddaa98cd6b41a298a1a35a`, 0444, not edited), both stamped by the lead's
row `98a9e9cd0bc3` (`code_sha256 929e6778920e86fadec1d6be061edbd82455583c040152b3b6c2d91a5e470845`). The guard
reads the `CODE-SHA256` block of every file matching `sonde_arch_v2_deviations_v2*.md` in name order, a later file
overriding an earlier one (`parity.py:81-92`); §6 carries the complete list for the code after this follow-up, and
the lead pins this file by a new stamp row carrying the sha256 of all three files and the `code_sha256` of §6.
Rulings in force: `sonde_arch_v2_f03_lead_rulings.md` (`e240cf72…`), addendum 01 F-4 (`efd519a8…`), addendum 02
F-5 (`b6845454…`), and the lead's three rulings on this follow-up of 2026-11-12 (evening), applied in §0 and §3.

**This file replaces an earlier, unstamped draft of itself under the same name** (sha256
`abcd766a9f422dabcbe13e0b74812107b8eefac2f520366fd8b599615e6149d0`, 184 lines, written 2026-11-12 ~17:27 EST,
withdrawn on the lead's ruling the same evening). The draft derived its memory allowance from a TRAINING-epoch peak
(4,607 MiB) and placed its peak check inside the training loop only; the first complete run then peaked at
8,167 MiB in its PREDICTION pass — 36 % above that allowance and in a phase the draft's check did not cover (§3).
**Why withdrawal rather than a third file: append-only protects STAMPED records, not every read-only file.** The
integrity property is that a record someone has relied on cannot change underneath them. Nothing relied on the
draft: no stamp row names it, no run was made under it, no number was produced beneath it. Leaving a superseded,
never-true file permanently inside the guard's glob would put a file that was wrong on the day it was written into
every future stamp row. A file the lead has stamped is never withdrawn or edited; an unstamped draft of the
workstream's own may be — this is that case and the only such case. (Repository commit `84e2fc9`, made by the
lead, carries the draft's five code files; the regenerated files of §6 supersede them.)

**This is an infrastructure change. It changes no model, no data, no metric and no row set.** The reorder of §2(a)
changes WHEN a card is acquired and nothing about WHAT is computed: the same cube, the same product with the same
`pp_sha256`, the same tensors, rows and parity record, built before the lock instead of after it. The prediction
batch size of §2(d) changes how many rows are forwarded at once, not the result of any row (asserted by test). The
entry threshold and the peak checks decide only whether a job starts on a card and whether it stops on memory.


## 1. The first complete fit of this workstream (record)

SONDE-HF C1, seed 0, step 1 (train-role sites × train block; fold 0 held out; 15 % of in-fold basin groups for
early stopping; `hourly=True`), under stamp row `98a9e9cd0bc3`, four processes, one card at a time, every launch
after an immediate re-check of the three tests of amended rule 7 (no other user's compute process, free memory,
project lock free under `flock -n`), every stop by PID (`step1_hf_launch.log`):

| process | pid | card | locked | result |
|---|---|---|---|---|
| 1 | 3238145 | GPU 3 | 2026-11-12 08:08:27 EST | cube 86 s, product 294 s, first allocation 08:16:20, epoch 1 at 08:18:19 (ES 0.36933); another user's job (6,199 MiB) arrived ~08:18, card at 10,806 / 11,019 MiB → stopped 08:19:27 at ~200 MiB headroom; checkpoint kept |
| 2 | 3242554 | GPU 4 | 08:22:54 | another user's job (→ 5,707 MiB) arrived during the CPU build → stopped 08:28:28 before any allocation |
| 3 | 3249850 | GPU 9 | 08:52:17 | same, job → 5,739 MiB at ~08:56:50 → stopped 08:57:31 before any allocation |
| 4 | 3377664 | GPU 0 | 17:04:47 (cards 0, 1, 5 clean) | resumed at epoch 1 at 17:12:31; **training complete 17:30:51**: 11 epochs, early stop by patience 4, best early-stopping loss **0.34547 at epoch 7**; prediction of the held-out rows complete 17:33:05; exit 0 |

Fit: 3,244,449 training rows; 30,000 early-stopping rows (of `es_max_samples`); perfect-prog product
`pp 232be7b72e73` identical in all four processes. Early-stopping loss by epoch: 0.36933, 0.37052, 0.37258,
0.35424, 0.37751, 0.34878, 0.34547, 0.35154, 0.34864, 0.35144, 0.34733 (`history.json`). Output
`sentinel_runs/sonde/v2_step1/pred_hf.npz`: **272,439 held-out rows × 3 horizons (3, 5, 7) × 2 variables × 19
levels**, 208 held-out sites. Counts only (no label value): temperature forecasts finite on 271,175 rows (207 of
208 sites); DO forecasts finite on 96,036 rows (66 sites — those that observe DO); every row has a forecast for at
least one decision variable; a row without a forecast from either arm is dropped and counted by the `eval` phase
(V06). GPU time: ~11 min on GPU 3 (process 1) + ~21 min on GPU 0 (process 4, 17:12-17:33); processes 2 and 3 held
a lock but never allocated. The step-1 GBM comparator and the `eval` phase had not run when this file was written.

**Two facts about the F-03 work, recorded here because follow-up 01 is read-only (the lead's instruction).** Step 1
is built from the train block only, so in it `window_ends_in_train_block == has_climatology` for every
site-variable: this fit **does not exercise the F-1 correction** (its pooled floors and `m_<v>` / `logs_<v>`
constants equal the pre-fix ones; the first number F-1 changes is in CV). It **does exercise the F-5-corrected
hourly path** on real hourly-tier sites for the first time. A step-1 result is no evidence that the F-1 fix was
harmless — it is simply not tested there.


## 2. Why the drivers change: the lock sat in the wrong place, and the threshold was ours

**The pattern, as fact.** The other user's scheduler places on the emptiest card, which is by construction the card
that has just passed the three tests, and it does not see `.gpu_locks`; four observed clean windows lasted about a
minute each. **The binding constraint was ours** (the lead's analysis, confirmed by the code): the stamped drivers
called `gpu_budget.widen(10000)` and `runner.setup_gpu` — an entry test of 10,000 of 11,019 MiB free — and they
took the lock BEFORE the ~8-minute CPU build (`sonde_v2_step1.py:144-147`, `sonde_v2_cv.py:501-505` of the stamped
code), during which nothing needs CUDA. **Is the build cacheable?** Not as the code stands (no `np.save`, `savez`,
`to_parquet` or cache in `prep.py`, `products.py`, `nwp.py`; `products.build` recomputes the bias map, error model
and seeded perfect-prog sample each process); it could be, by key (`pp_sha256` is deterministic). It is NOT cached
by this follow-up: a cache adds a stale-input hazard caught only after the fact by the `eval` phase's `pp_sha256`
check, whereas the reorder removes the exposure with no new on-disk state.

(a) **Card acquisition after the CPU build, non-waiting, in both drivers.** New module
`sentinel/models/sonde_v2/gpu_entry.py`, `acquire_card(name, prefer, allowance_mib, headroom_mib)`: permitted list
= `SENTINEL_GPUS` ∩ the lead's cap file (through the frozen `gpu_budget.widen`, unedited), the shared helper's
three tests (`sentinel/core/gpu.py` `acquire_gpu`, unedited) with **`wait=False`**: no card passes → `NoCardError`,
the driver stops and reports; it never polls. Step-1 HF runs `setup()` (cube, product), `V2Tensors`, the rows and
`parity.record` first and acquires the card immediately before `TV.train`; the CV driver acquires inside `run_net`
immediately before stage 1 and inside `run_chronos` immediately before `load_pipeline`, after `load_data`,
`P.build`, the tensors, rows and the record; the pre-build `widen(10000)` / `setup_gpu` pair is removed from both.
A refused card in CV is re-raised before the `run_failed` handler: not a failed run, no registry row. The GBM
references already acquired after the build (`GBMProcess.start`) and are unchanged. Exposure: from ~8 minutes to
the seconds between `acquire_card` and the first allocation.

(b) **The entry threshold, derived from the complete-process measurement (lead ruling 2).** `MEASURED_PEAK_MIB =
8167`: the peak reserved by process 4 — the only complete run in existence — read by `nvidia-smi` by PID; its
training phase peaked at `TRAINING_PEAK_MIB = 4609` and was flat over epochs 2-11 (+2 MiB; process 1's epoch 1:
4,607), and its prediction pass peaked at 8,167 (§3). `GROWTH_FACTOR = 1.0` — a judgement, not a measurement: a
complete, non-growing process was observed, so the margin is the round-up to 100 MiB plus the headroom.
`ALLOWANCE_MIB` = **8,200**; `HEADROOM_MIB = 1500` (the standing rule); `ENTRY_FREE_MIB` = **9,700 MiB free** on an
11,019 MiB card. Worked checks (asserted by test): an empty card (11,014 free) passes with 2,814 MiB of headroom;
9,048 free is refused; any neighbour above 1,319 MiB is refused. This is nearly the empty-card requirement again,
set deliberately: an allowance that under-provisions is a crash, one that over-provisions is a delay, and the lead
takes the delay. **It is expected to fall sharply once the prediction batch size is fixed (§2(d)) and will be
revised DOWNWARD from the first complete run under that fix** — the authorised measurement process of §5 — by a
further dated follow-up; never upward from a guess.

(c) **The headroom rule in code, on BOTH passes (lead ruling 3).** Entry: `accepts(free) ⇔ free ≥ allowance +
headroom`, applied by the shared helper through `min_free_mb`. Running: `train_v2.train` records
`torch.cuda.max_memory_reserved()` (MiB) after EVERY epoch in the history (`peak_reserved_mib`; None off the GPU) and
raises `PeakOverAllowance` with the figure if it exceeds `peak_allowance_mib` — the epoch's `last.pt` is already
written; and `train_v2.predict` performs the same check after its pass (a prediction is recomputable). The drivers
pass `ALLOWANCE_MIB` to every `train` and `predict` call when `DEVICE` is CUDA and None otherwise (tests). An
arrival of another job AFTER entry is not detected by the code; it stays with the workstream's external watch and
the standing rule (stop by PID), as today.

(d) **Prediction at the training batch size.** `train_v2.predict` took `bs=1024` (training: `cfg.batch_size` = 256)
in float32 without autocast, on top of the allocator cache left by training — the cause of the 8,167 MiB peak. It
now defaults `bs` to `cfg.batch_size` and calls `torch.cuda.empty_cache()` before the pass. The result is per row
in eval mode and does not depend on `bs`; the test of §4 asserts the quantiles at the default, at 1,024 and at 7
rows per batch are equal to float32 rounding (`rtol = atol = 1e-5`) with identical NaN patterns.

(e) **Record.** The HF parity record's `extra` gains `card_entry` = {allowance, headroom, entry, measured peak}.
Nothing else in any record changes; the record is written before the card is taken, exactly as its content was
before.

**Not changed:** `sentinel/core/gpu.py`, `sentinel/models/sonde/gpu_budget.py`, `sentinel/models/sonde/runner.py`
(frozen / shared; the §0 second table as restated in follow-up 01 §4 holds), every other file of the code list,
every configuration, every seed, every row rule, every metric.


## 3. The withdrawn draft's two defects, stated plainly

1. **The allowance was derived from the wrong phase.** The draft took the training-epoch peak (4,607 MiB) as the
   process's lower bound and set the allowance at 6,000 MiB. The process's peak is set by prediction: process 4
   reached 8,167 MiB there — **36 % above the draft's allowance**. The entry of 7,500 MiB free would have admitted a
   card that then ran out of memory during prediction beside a 3,500 MiB neighbour.
2. **The check lived only in the training loop.** The draft's `PeakOverAllowance` was raised from `train()` after
   each epoch; `predict()` was not checked. **A check that misses the phase where the peak occurs is not a check**:
   the draft's guard would have passed a run that then exceeded its allowance by 36 %. The regenerated code checks
   both passes (§2(c)); the test of §4 raises the exception from the prediction pass.

Both were found by the workstream from the measurement of its own first complete run, before any stamp, and
reported with the request to hold the stamp; the lead ruled withdrawal (§0), the allowance from the measurement
(§2(b)) and the extended check (§2(c)).


## 4. Tests

Four tests in `tests/test_sonde_v2.py` (the CPU rehearsal fixture additionally patches `gpu_entry.acquire_card`, as
it already patched `runner.setup_gpu`, so both drivers run end to end on synthetic data):

- `test_fu02_card_entry_threshold_is_derived_and_acquire_never_waits`: the constants and their arithmetic (8167,
  4609, 1.0, 8200, 1500, 9700) and the worked checks of §2(b); the shared helper is called with `wait=False` and
  `min_free_mb=9700` after `widen(9700)`; the 2-thread cap only after a card is taken; a refusal is a
  `NoCardError`; a second acquisition in one process is refused.
- `test_fu02_trainer_stops_when_peak_crosses_the_allowance`: with the peak reader patched to 6,500 MiB, `train`
  raises after epoch 1 with the figure AFTER writing `last.pt`/`best.pt` (history holds the peak), and `predict`
  raises "after the prediction pass" with the same figure; with no allowance nothing is checked; off the GPU the
  reader returns None.
- `test_fu02_predict_is_per_row_and_defaults_to_the_training_batch_size`: quantiles at the default batch size, at
  1,024 and at 7 are equal to float32 rounding with identical NaN patterns (§2(d)).
- `test_fu02_drivers_lock_the_card_after_the_cpu_build_and_never_wait`: in both drivers' source the only network /
  Chronos acquisition is `GE.acquire_card`, after `setup()` / the parity record and before `TV.train` (Chronos:
  before `load_pipeline`); `widen(10000)` and `runner.setup_gpu(` are gone; every `train` and `predict` call carries
  the allowance (step 1: 1 + 1; CV `run_net`: 2 + 2); the CV `NoCardError` branch precedes the `run_failed` handler.

Suite on exactly the files of §6, CPU only (`CUDA_VISIBLE_DEVICES=""`), `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=4`,
one suite at a time, in the scratch copy in which the change was developed: 67 passed, 0 failed, rc 0 (67 collected: 63 of follow-up 01 plus the 4 of §4).


## 5. What the lead authorised to run next, and what remains

**One measurement process** (lead, 2026-11-12 evening), AFTER the stamp of this file: `sonde_v2_step1.py --phase
hf` under the pinned code of §6 — training is `DONE`, so the process rebuilds the inputs and re-predicts the same
272,439 rows at the training batch size, overwriting `pred_hf.npz`; **its sha256 is taken before and after and must
be byte-identical** (determinism across a batch-size change proved, not asserted; the re-prediction then has no
consequence). Permitted cards: the lead's cap `0,1,3,4,5,6,7,8,9` filtered by amended rule 7 (every card passing
all three tests; no launch if none passes); memory figure **8,200 MiB**. Its complete-process peak gives the
allowance of the next follow-up. The step-1 GBM phase waits for the lead's word after that measurement is settled.
The reordered drivers apply to every process from the stamp on; nothing of process 4 is re-run or changed by this
file except the re-prediction above.


## 6. Code list after this follow-up (replaces the lists of §6 of the package and §5 of follow-up 01 for the guard)

Four files changed and one added against the stamped state (row `98a9e9cd0bc3`; `numstat` against the stamped
versions, verified by hash); the other 17 are byte-identical to the list of follow-up 01:

| File | sha256 stamped (`98a9e9cd0bc3`) | sha256 now | numstat |
|---|---|---|---|
| `sentinel/models/sonde_v2/gpu_entry.py` | — (new) | `870f420c27847711674e9ef8bc2965ab6903e23fb3b9c7b284a2c3ab17cdb496` | 82 lines |
| `sentinel/models/sonde_v2/train_v2.py` | `8f0a5dca1ffdb62440440282af395c3cc0598e09ea212bb9a4c2e0e517dff74f` | `d08b084a3a5517510b1909d8ada0d3368bddce92e2fc434aa302170d0a0f2781` | +38 −6 |
| `scripts/train/sonde_v2_step1.py` | `1a0151c640800f284d80e5efcb7d2ca5bbc068a524346735cffe60a4bbdcd92e` | `baef381be2d212ed0e610bec5f05143001585ef0e56da097cfa54470e7f05704` | +13 −7 |
| `scripts/train/sonde_v2_cv.py` | `ec86d78e0662aaaca35a91ff1a73b394f104be43251188e98a2baa1e3e67b971` | `1077a839b89736d6d23a1ac3ccf7d84fb5b5bc485d4c233e721628dfc8ee3d66` | +19 −9 |
| `tests/test_sonde_v2.py` | `a8396ad029cc33149abf067c8977856edacf85c9534f56785890bc14f9920b3c` | `2c24940bdcd67ea2b00b3d04bc1af2c204840eba578f1bd094be80ae8418ca13` | +119 −0 |

<!-- CODE-SHA256-BEGIN -->
```
9b660f8f70c4cf40d6beb8e592f79093c019fe96591bb5506400bee4a944d88f  scripts/train/sonde_v2_counts.py
1077a839b89736d6d23a1ac3ccf7d84fb5b5bc485d4c233e721628dfc8ee3d66  scripts/train/sonde_v2_cv.py
193f0439f742eecf50c984028f6a72188168b74d116f0144dcaf591eb8814f50  scripts/train/sonde_v2_gbm_timing.py
bd885d4761a3a89939e4df27ee21d6b6fe84a636e0f7a5fc202e5cde06c3a95f  scripts/train/sonde_v2_smoke.py
baef381be2d212ed0e610bec5f05143001585ef0e56da097cfa54470e7f05704  scripts/train/sonde_v2_step1.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  sentinel/models/sonde_v2/__init__.py
47f79a1142ad133c635adbee2cac4544e0d5a59ce3f21c3f63bf6373905d33e3  sentinel/models/sonde_v2/chronos_cov.py
a54fa37eeea1a8d969740e439a35f49b468c2ccd07cc09d4c26aa0c59e841d3a  sentinel/models/sonde_v2/data_v2.py
b2079072b81b995d4ac4e1c6b7c43ea48b702c24a810d1611d3f8ad5c038d3df  sentinel/models/sonde_v2/declared.py
83963935baaf03d80d5a8669d9e9abbc3d255e973075b31250a32bde2fcdd497  sentinel/models/sonde_v2/ensemble.py
2ce2ca461d4cdb58618f7b3dbfe27a5e8bc414747f4889249e94491591c2d3e9  sentinel/models/sonde_v2/gbm_nwp.py
392d03da0d447d8b46d19b45484c75958ff65a4694b114bdc3da59220c1f9c91  sentinel/models/sonde_v2/gbm_resume.py
870f420c27847711674e9ef8bc2965ab6903e23fb3b9c7b284a2c3ab17cdb496  sentinel/models/sonde_v2/gpu_entry.py
a76fd98bbf624d833ab1b58cf9703ac9b87d28e79328b2c384107cdf9036a58b  sentinel/models/sonde_v2/hourly.py
15e3bb7c12e6eed85481d54108b827ab822c6826e88d3094f01e0352d5190254  sentinel/models/sonde_v2/nets.py
922881b06b2477ee1a2494c524b72366f0db5aa5bf8d49d4f386bc7bbe8d3834  sentinel/models/sonde_v2/nwp.py
21c84591183c4624560cd546a9ae693e260e597dadc33505cb1eb781feffb8fb  sentinel/models/sonde_v2/parity.py
e46ca5116af51a49826bdfe44ece765369cebdfe99367e3b0345d0429d34b36c  sentinel/models/sonde_v2/physics_features.py
cf34b936dd1b2eb3460517f56afffb29c1386a5980514d157bac12d8e2add605  sentinel/models/sonde_v2/prep.py
d881f63e9df252e5f8bc2727869573c3509218fb8d9c313d39ec137e69b25d5f  sentinel/models/sonde_v2/products.py
d08b084a3a5517510b1909d8ada0d3368bddce92e2fc434aa302170d0a0f2781  sentinel/models/sonde_v2/train_v2.py
2c24940bdcd67ea2b00b3d04bc1af2c204840eba578f1bd094be80ae8418ca13  tests/test_sonde_v2.py
```
<!-- CODE-SHA256-END -->

`code_sha256` = `820b5258c9bd2a8da2367a306220e56fa9e6325a5c4449c478915db7992b6e35` = sha256 of the UTF-8 text of the 22 lines above (`<sha256>`, two spaces, `<path>`,
sorted by path, joined by a single line feed, no line feed after the last line; `parity.py:77`), recomputed as
`parity.code_snapshot_sha256()` when this file was written. The sha256 of this file cannot be written inside it and
is sent to the lead with the path.
