# SENTINEL-Sonde (M1) architecture-v2 package — follow-up 02: card entry after the CPU build, a measured memory threshold, the headroom rule in code

Written by the M1 workstream, 2026-11-12 17:27 EST (time from `date` in the command that wrote this file). Second dated,
append-only follow-up to the package `docs/preregistration/sonde_arch_v2_deviations_v2.md` (sha256
`a534fc7517ea3ff078068a7c2ed11f2bc16c152b28be950195af61d9ce75b657`, 0444, not edited) and to follow-up 01
(`docs/preregistration/sonde_arch_v2_deviations_v2_followup_01.md`, sha256
`e3e1bb5c4dcb50e83e3348a2db1cdd1e1faea6ad2fddaa98cd6b41a298a1a35a`, 0444, not edited), both stamped by the lead's
row `98a9e9cd0bc3` with `code_sha256 929e6778920e86fadec1d6be061edbd82455583c040152b3b6c2d91a5e470845`. The
guard reads the `CODE-SHA256` block of every file matching `sonde_arch_v2_deviations_v2*.md` in name order, a
later file overriding an earlier one (`parity.py:81-92`); §5 therefore carries the complete list for the code
after this follow-up, and the lead pins this file by a new stamp row carrying the sha256 of all three files and the
`code_sha256` of §5. Rulings in force on this round: `sonde_arch_v2_f03_lead_rulings.md` (`e240cf72…`), addendum
01 F-4 (`efd519a8…`), addendum 02 F-5 (`b6845454…`); the lead's plan approval of this follow-up was given in the
brief of 2026-11-12 (evening) reproduced in substance in §2.

**This is an infrastructure change. It changes no model, no data, no metric and no row set.** The reorder of §2(a)
changes WHEN a card is acquired and nothing about WHAT is computed: the same cube, the same product with the same
`pp_sha256`, the same tensors, rows and parity record, built before the lock instead of after it. The entry
threshold of §2(b) and the headroom rule of §2(c) decide only whether a job starts on a card and whether it stops
on memory; a prediction, score, row or normaliser is touched by none of them.


## 1. Why: three launches, three stops, 11 minutes of GPU time, one epoch

Record of the first SONDE-HF C1 step-1 fit of this workstream (`step1_hf_launch.log` in the workstream's scratch
directory; every stop by PID, every launch after an immediate re-check of the three tests of amended rule 7 —
no other user's compute process, free memory, project lock free under `flock -n`):

| process | pid | card | locked | what happened | stopped |
|---|---|---|---|---|---|
| 1 | 3238145 | GPU 3 | 08:08:27 EST | cube 86 s, product 294 s, first memory on card 08:16:20, **epoch 1 at 08:18:19**; another user's job (6,199 MiB) arrived ~08:18; card at 10,806 / 11,019 MiB | 08:19:27, ~200 MiB headroom |
| 2 | 3242554 | GPU 4 | 08:22:54 | another user's job (→ 5,707 MiB) arrived ~08:27 during the CPU build, before any CUDA allocation | 08:28:28, pre-CUDA |
| 3 | 3249850 | GPU 9 | 08:52:17 | another user's job (→ 5,739 MiB) arrived ~08:56:50 during the CPU build | 08:57:31, pre-CUDA |
| 4 | 3377664 | GPU 0 | 17:04:47 | three cards clean (0, 1, 5); resumed at epoch 1 at 17:12:31, `pp 232be7b72e73` as in process 1 | running at the time of writing (§6) |

GPU time consumed by the three stopped attempts: about 11 minutes (process 1, GPU 3); processes 2 and 3 held a
lock but never allocated. Product: one epoch (`last.pt` / `best.pt` of 08:18:19, train 0.32446, ES 0.36933),
resumed by process 4. The lead confirmed all three stops and adopted the rule under which the second and third
were made as the standing rule of this workstream: continue while the card leaves ≥ 1,500 MiB over both jobs and
the job's own peak stays under the allowance; stop by PID and report otherwise.

**The pattern, as fact.** The other user's scheduler places on the emptiest card, which is by construction the card
that has just passed the three tests, and it does not see `.gpu_locks`; four observed clean windows lasted about a
minute each. **The binding constraint was ours** (the lead's analysis, confirmed by the code): the pinned drivers
called `gpu_budget.widen(10000)` and `runner.setup_gpu` — an entry test of 10,000 of 11,019 MiB free, 2.2× the
measured need — and they took the lock BEFORE the ~8-minute CPU build (`sonde_v2_step1.py:144-147` and
`sonde_v2_cv.py:501-505` of the stamped code), during which nothing needs CUDA. A card like GPU 0 at 9,048 MiB
free was refused by the 10,000 test while leaving ~4,400 MiB of headroom over the measured peak.

**Is the build cacheable?** It is not cached as the code stands (no `np.save`, `savez`, `to_parquet` or cache in
`prep.py`, `products.py`, `nwp.py`; `products.build` recomputes the bias map, error model and seeded perfect-prog
sample each process) and it could be, by key (`pp_sha256` is deterministic). It is NOT cached by this follow-up: a
cache adds a stale-input hazard that only the `pp_sha256` equality check of the `eval` phase would catch after the
fact, whereas the reorder of §2(a) removes the exposure without any new on-disk state.


## 2. What changes (approved in plan by the lead)

(a) **Card acquisition after the CPU build, non-waiting, in both drivers.** New module
`sentinel/models/sonde_v2/gpu_entry.py`, function `acquire_card(name, prefer, allowance_mib, headroom_mib)`:
permitted list = `SENTINEL_GPUS` ∩ the lead's cap file (through the frozen `gpu_budget.widen`, unedited), the
shared helper's three tests (`sentinel/core/gpu.py` `acquire_gpu`, unedited) with **`wait=False`**: no card passes →
`NoCardError`, the driver stops and reports; it never polls. The step-1 HF phase now runs `setup()` (cube,
product), `V2Tensors`, the rows and `parity.record` first and acquires the card immediately before `TV.train`
(`sonde_v2_step1.py`, `phase_hf`); the CV driver acquires inside `run_net` immediately before stage 1 and inside
`run_chronos` immediately before `load_pipeline`, after `load_data`, `P.build`, the tensors, rows and the record;
the pre-build `widen(10000)` / `setup_gpu` pair is removed from both. A refused card in CV is re-raised before the
`run_failed` handler: it is not a failed run and writes no registry row. The GBM references were already acquiring
after the build (`GBMProcess.start`) and are unchanged. Exposure window: from ~8 minutes to the seconds between
`acquire_card` and the first allocation (`model.to(device)`).

(b) **The entry threshold, derived from the measurement.**
`MEASURED_PEAK_MIB = 4607` — the peak reserved by process 1 on GPU 3, read by `nvidia-smi` by PID, over ONE epoch
(a lower bound on the full run); process 4 read 4,609 MiB over epochs 2-3 at the time of writing.
`GROWTH_FACTOR = 1.3` — **a judgement for a one-epoch lower bound, not a measurement**: allocator growth over more
epochs and across batches of different composition has not been observed yet. `ALLOWANCE_MIB` = 4,607 × 1.3 =
5,989.1, rounded up to 100 MiB = **6,000**. `HEADROOM_MIB = 1500` (the standing rule). Entry:
`ENTRY_FREE_MIB` = 6,000 + 1,500 = **7,500 MiB free** on an 11,019 MiB card. Worked checks (asserted by the
test): 9,048 free (GPU 0 that morning) passes with 3,048 MiB of headroom; a 6,200 MiB neighbour (4,819 free) is
refused; a 3,500 MiB neighbour (7,519 free) is accepted. **The CV allowance is revised from the first COMPLETE
run** (its `peak_reserved_mib` history, §2(c)), not from this figure.

(c) **The headroom rule in code.** Entry: `accepts(free) ⇔ free ≥ allowance + headroom`, applied by the shared
helper through `min_free_mb` (the same card that passes leaves ≥ 1,500 MiB over both jobs at that instant). Running:
`train_v2.train` gains `peak_allowance_mib`; after EVERY epoch — the epoch's `last.pt` is already written — it
records `torch.cuda.max_memory_reserved()` in MiB in the history entry (`peak_reserved_mib`; None off the GPU)
and raises `PeakOverAllowance` with the figure if it exceeds the allowance. The drivers pass `ALLOWANCE_MIB` when
`DEVICE` is CUDA and None otherwise (tests). An arrival of another job AFTER entry is not detected by the code;
it stays with the workstream's external watch and the standing rule (stop by PID), as today.

(d) **Record.** The HF parity record's `extra` gains `card_entry` = {allowance, headroom, entry, measured peak}.
Nothing else in any record changes; the record is written before the card is taken, exactly as its content was
before.

**Not changed:** `sentinel/core/gpu.py`, `sentinel/models/sonde/gpu_budget.py`, `sentinel/models/sonde/runner.py`
(frozen / shared; the §0 second table as restated in follow-up 01 §4 holds), every other file of the code list,
every configuration, every seed, every row rule, every metric.


## 3. Tests

Three tests added to `tests/test_sonde_v2.py`; the CPU rehearsal fixture additionally patches
`gpu_entry.acquire_card` (as it already patched `runner.setup_gpu`), so both drivers still run end to end on
synthetic data:

- `test_fu02_card_entry_threshold_is_derived_and_acquire_never_waits`: the constants and their arithmetic
  (4607, 1.3, 6000, 1500, 7500) and the worked checks of §2(b); the shared helper is called with `wait=False` and
  `min_free_mb=7500` after `widen(7500)`; the CPU cap (2 threads) is applied only after a card is taken; a refusal
  is a `NoCardError`; a second acquisition in one process is refused.
- `test_fu02_trainer_stops_when_peak_crosses_the_allowance`: with the peak reader patched to 6,500 MiB the trainer
  raises `PeakOverAllowance` "6500 MiB > allowance 6000 MiB after epoch 1" AFTER writing `last.pt` and `best.pt`
  (the history holds the peak); with no allowance nothing is checked; off the GPU the reader returns None.
- `test_fu02_drivers_lock_the_card_after_the_cpu_build_and_never_wait`: in both drivers' source the only network /
  Chronos acquisition is `GE.acquire_card`, placed after `setup()` / the parity record and before `TV.train` (CV:
  before `load_pipeline` for Chronos); `widen(10000)` and `runner.setup_gpu(` are gone; the CV `NoCardError` branch
  precedes the `run_failed` handler.

Suite on exactly the files of §5, CPU only (`CUDA_VISIBLE_DEVICES=""`), `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=4`,
one suite at a time, in the scratch copy in which the change was developed (the repository's pinned files stayed
byte-identical to stamp row `98a9e9cd0bc3` until this file was installed, so that process 4, which passed
`require_stamp` under that row, could resume or evaluate under it): 66 passed, 0 failed, rc 0 (66 collected: 63 of follow-up 01 plus the 3 of §3), 497.9 s.


## 4. Two facts about the F-03 work, recorded here because follow-up 01 is read-only (the lead's instruction)

Step 1 is built from the train block only, so in it `window_ends_in_train_block == has_climatology` for every
site-variable: **the step-1 fit does not exercise the F-1 correction** (its pooled floors and `m_<v>` / `logs_<v>`
constants equal the pre-fix ones; the first number F-1 changes is in CV). **It does exercise the F-5-corrected
hourly path** (`hourly=True`, SONDE-HF C1) on real hourly-tier sites for the first time. A step-1 result is
therefore no evidence that the F-1 fix was harmless — it is simply not tested there.


## 5. Code list after this follow-up (replaces the lists of §6 of the package and §5 of follow-up 01 for the guard)

Four files changed and one added; the other 17 are byte-identical to the list of follow-up 01 (`numstat`
against the stamped files):

| File | sha256 stamped (`98a9e9cd0bc3`) | sha256 now | numstat |
|---|---|---|---|
| `sentinel/models/sonde_v2/gpu_entry.py` | — (new) | `2ea6cdd9a7a801369e7e5a0d796bb198a816f7814b6e407704a8af5c77e7ec9d` | 75 lines |
| `sentinel/models/sonde_v2/train_v2.py` | `8f0a5dca1ffdb62440440282af395c3cc0598e09ea212bb9a4c2e0e517dff74f` | `834c1b4b907d16455fba6162da1e91ec4cb0dddba38c3d7fbb299e0bf1f0b714` | +24 −4 |
| `scripts/train/sonde_v2_step1.py` | `1a0151c640800f284d80e5efcb7d2ca5bbc068a524346735cffe60a4bbdcd92e` | `e6e1005041a882961622fae343f58dec2a30a2dd4854c0a854ed29fb84bf5d5e` | +11 −6 |
| `scripts/train/sonde_v2_cv.py` | `ec86d78e0662aaaca35a91ff1a73b394f104be43251188e98a2baa1e3e67b971` | `e38f65a08e8383cb2bce51931ed714877d243010310d61c52ebd3a080e0ac9eb` | +16 −7 |
| `tests/test_sonde_v2.py` | `a8396ad029cc33149abf067c8977856edacf85c9534f56785890bc14f9920b3c` | `05d9716c33a34cbe9f671cb0b9c0441a4c23bd84e3a2744d711baf18e6ff287e` | +89 −0 |

<!-- CODE-SHA256-BEGIN -->
```
9b660f8f70c4cf40d6beb8e592f79093c019fe96591bb5506400bee4a944d88f  scripts/train/sonde_v2_counts.py
e38f65a08e8383cb2bce51931ed714877d243010310d61c52ebd3a080e0ac9eb  scripts/train/sonde_v2_cv.py
193f0439f742eecf50c984028f6a72188168b74d116f0144dcaf591eb8814f50  scripts/train/sonde_v2_gbm_timing.py
bd885d4761a3a89939e4df27ee21d6b6fe84a636e0f7a5fc202e5cde06c3a95f  scripts/train/sonde_v2_smoke.py
e6e1005041a882961622fae343f58dec2a30a2dd4854c0a854ed29fb84bf5d5e  scripts/train/sonde_v2_step1.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  sentinel/models/sonde_v2/__init__.py
47f79a1142ad133c635adbee2cac4544e0d5a59ce3f21c3f63bf6373905d33e3  sentinel/models/sonde_v2/chronos_cov.py
a54fa37eeea1a8d969740e439a35f49b468c2ccd07cc09d4c26aa0c59e841d3a  sentinel/models/sonde_v2/data_v2.py
b2079072b81b995d4ac4e1c6b7c43ea48b702c24a810d1611d3f8ad5c038d3df  sentinel/models/sonde_v2/declared.py
83963935baaf03d80d5a8669d9e9abbc3d255e973075b31250a32bde2fcdd497  sentinel/models/sonde_v2/ensemble.py
2ce2ca461d4cdb58618f7b3dbfe27a5e8bc414747f4889249e94491591c2d3e9  sentinel/models/sonde_v2/gbm_nwp.py
392d03da0d447d8b46d19b45484c75958ff65a4694b114bdc3da59220c1f9c91  sentinel/models/sonde_v2/gbm_resume.py
2ea6cdd9a7a801369e7e5a0d796bb198a816f7814b6e407704a8af5c77e7ec9d  sentinel/models/sonde_v2/gpu_entry.py
a76fd98bbf624d833ab1b58cf9703ac9b87d28e79328b2c384107cdf9036a58b  sentinel/models/sonde_v2/hourly.py
15e3bb7c12e6eed85481d54108b827ab822c6826e88d3094f01e0352d5190254  sentinel/models/sonde_v2/nets.py
922881b06b2477ee1a2494c524b72366f0db5aa5bf8d49d4f386bc7bbe8d3834  sentinel/models/sonde_v2/nwp.py
21c84591183c4624560cd546a9ae693e260e597dadc33505cb1eb781feffb8fb  sentinel/models/sonde_v2/parity.py
e46ca5116af51a49826bdfe44ece765369cebdfe99367e3b0345d0429d34b36c  sentinel/models/sonde_v2/physics_features.py
cf34b936dd1b2eb3460517f56afffb29c1386a5980514d157bac12d8e2add605  sentinel/models/sonde_v2/prep.py
d881f63e9df252e5f8bc2727869573c3509218fb8d9c313d39ec137e69b25d5f  sentinel/models/sonde_v2/products.py
834c1b4b907d16455fba6162da1e91ec4cb0dddba38c3d7fbb299e0bf1f0b714  sentinel/models/sonde_v2/train_v2.py
05d9716c33a34cbe9f671cb0b9c0441a4c23bd84e3a2744d711baf18e6ff287e  tests/test_sonde_v2.py
```
<!-- CODE-SHA256-END -->

`code_sha256` = `4ab0840353686dc7d11661b92c2e2ee630deebd29e79a7c72d71e42768932989` = sha256 of the UTF-8 text of the 22 lines above (`<sha256>`, two spaces, `<path>`,
sorted by path, joined by a single line feed, no line feed after the last line; `parity.py:77`), recomputed as
`parity.code_snapshot_sha256()` when this file was written. The sha256 of this file cannot be written inside it and
is sent to the lead with the path.


## 6. State when this file was written, and what the new code applies to

Process 4 (pid 3377664, GPU 0, under stamp row `98a9e9cd0bc3`) was alive, training (17:27:15 [train] epoch 9 train 0.25099 es 0.34864 best 0.34547; peak reserved by PID 4,609 MiB; no other process on GPU 0). The reordered drivers apply to
the NEXT process (a resume of HF if process 4 ends with exit 75, the step-1 GBM phase after the lead's word, every
CV process); nothing of process 4 is re-run or changed by this file. GBM waits for the lead's word after HF
reports. No fit, row or result was produced by the work recorded here.
