# SENTINEL-Orbit (M2): independent review of the arch-v2 arm code (the A0 path) and its 36 trained networks

**Reviewer:** independent reviewer (AI-assisted), commissioned by the lead. I did not contact the M2 agent.
**Opened:** 2026-12-09 06:22:04Z. **Completed:** 2026-12-09 06:31:30Z. Both times are from `date -u`.
**Repo:** branch `v2-rebuild`, HEAD `81a0697`.

**Rules kept.**
- Read-only on the repo and the runs.
- No validation number was computed, and no label was read.
- Tests ran on synthetic data only, at nice 15 with 4 threads.
- No GPU was used. The CUDA resume test (`tests/test_orbit_v2_resume_cuda.py`) was therefore **not** run by me.

**Authority:**
- `orbit_arch_v2_amendment.md` §3.1–§3.3;
- `orbit_arch_v2_lead_rulings.md` R-17, R-19, R-20 and C-3 to C-7;
- `orbit_round3_amendment.md` §2.1, the A0 base block;
- `orbit_round3_lead_rulings_02.md` and `03.md`.

## Verdict: **PASS**

The A0 path implements arch-v2 §3.3 and the v1 recipe, and its leakage controls are correct. Every saved configuration matches its arm file.
- **36 networks:** A0, c1, c2 and c3, 9 each.
- **One segment each.** Every network finished in a single segment with no resume.
- **Seeds** follow R-17.
- **Pretraining** comes from one shared, key-checked SSL network per seed.

I found no defect that changes a trained network. Three items, all low, go to the record (§4).

## 1. Files and pins

The static import closure of `scripts/train/orbitv2_arm.py` and `scripts/train/orbitv2_arm_queue.py` (my AST scan) is 47 files plus the arm configs. Every file is byte-identical to HEAD and to pin `d48a0d370d66` (2026-12-08 23:07:06Z). Key files:

| File | sha256 (12) |
|---|---|
| `scripts/train/orbitv2_arm.py` | `9fed032c66fe` |
| `scripts/train/orbitv2_arm_queue.py` | `e79f0d16bd86` |
| `sentinel/models/orbit_v2/arm.py` | `542fcea55832` |
| `sentinel/models/orbit_v2/train.py` | `05dcde68bee1` (the resume fix) |
| `sentinel/models/orbit_v2/lakeset.py` | `bcd574db1631` |
| `configs/orbit_v2/{a0, a1_c1, a1_c2, a1_c3}.yaml` | `0acd6e7c`, `9fa65fb2`, `7c0c129b`, `afce76e4` |
| `configs/orbit/satwq.yaml` | `3d1bda14db0b` |

- **Timing.**
  - The queue started the networks at 2026-12-08 18:13 EST (23:13Z), after pin `d48a0d370d66`. The `TRAINING_LOG` entries give 36 `…_part0` runs, all with script `orbitv2_arm.py`.
  - The DONE times run from 18:29:56 to 20:45:45 EST.
  - `orbitv2_arm.py` calls `codepin.require_code_pin(ARM_ENTRY)` before reading data (`orbitv2_arm.py:66-70`).
- **Pin history.** Across pins `d9a02a…` → `d48a0d…`, the files that differ are:
  - the arm configs: the base fill at 22:53Z, before any arm started;
  - `orbitv2_arm.py`: it changed in `d48a0d`. Its comment attributes the change to the code-pin call (base-block verify R-1);
  - `orbit_v2/train.py`: the resume fix at 12:56Z;
  - the Atlas files.

  `arm.py`, `satwq.py`, `ssl.py`, `pipeline.py` and `seed.py` are identical in every round-3 pin.

## 2. Evidence

**Audit of all 36 networks** (`audit_arms.py`; output `audit_arms.json`, sha `ea09ccd2…`). Per network:
- the saved `config`, minus `unit` and `init`, equals `arm.resolve_config(<arm file>)` today;
- the v1 sub-configuration equals the saved config of `satwq_v5_noaug_ssl3_s0`, ignoring seed, seed list, version and paths;
- seed checks;
- `part_*.json` count;
- the queue-log lines;
- checkpoint state;
- the pretraining key and the cache file.

The result was **0 problems in 36**:
- 36 of 36 configs equal their arm file, with the same `arm_file_sha256`.
- 36 of 36 v1 recipes equal the `ssl3` record: SSL on (mask 0.3, 2,000,000 pixels, pixel set `bf8f6bde…`, the same set as v1's 5 seeds), GLORIA off, `p_rgbn = p_band_drop = 0`, and fine-tuning 80 epochs, lr 5e-4, batch 128, patience 15, select targets chl-a and Secchi.
- 36 of 36 have `fit_scheme = base`, selection row `cd8afa764afb` and candidate `3a7eab0b305f`.
- All carry the same dev_v5m table hash, `12d687efc948`.
- **Seeds.** For 36 of 36, the network seed equals `network.json` equals the checkpoint `meta.seed` equals 100 × unit + init: 0, 1, 2, 100, 101, 102, 200, 201, 202 (R-17).
- **No resume.**
  - 36 of 36 have exactly one `part_0.json`, one GPU request in the queue log, and 0 "resumed from" lines.
  - The checkpoint is `stopped = True` at epoch = best epoch + 16, which is the patience-15 early stop. Best epochs run from 26 to 66.
  - No network reached the 105-minute budget; the longest took 2,195 s.
- **Shared pretraining.**
  - The 9 cache files in `v2/pretrain` map one-to-one to the 9 seeds, and each key is used by exactly 4 networks, one per arm (§3.1, C-6).
  - All 36 networks *read* their pretrained network (`reused = true`).
  - The cache files were written on 2026-12-08 between 06:02 and 09:01Z by the Atlas jobs. The SSL code they ran (`arm.pretrained_v1`, `ssl.py`, `satwq.py`) is identical in every pin.
  - The cache key (`arm.pretrain_key`) covers the architecture, the SSL and pretraining configuration, the fit-cell target mean and SD, the seed and the fit scheme.

**Tests**, run on the real tree with temporary roots, nice 15 and 4 threads, CPU:
- `tests/test_orbit_v2_arm.py`: 19 passed. It includes `test_time_budget_stops_with_a_checkpoint_and_the_same_call_continues`, where a resumed run equals an uninterrupted one within 1e-6.
- `tests/test_orbit_v2_model.py`: 18 passed. It includes `test_checkpoint_resume_is_bit_identical`: 7 one-epoch segments give the same history, best epoch and weights as one run.
- `tests/test_orbit_v2_arm_codepin.py`: 3 passed.

## 3. Per-item verdicts

### 3.1 Fidelity to arch-v2 §3.3 and the v1 recipe: **PASS**
- **The A0 model** is v1's `SatWQNet` with v1's architecture (`arm.py` `build_v1`). Its batches come from v1's `pipeline.make_set` (`make_set`, satwq_v1 branch). It has four base targets and refuses any other head list.
- **The v1 recipe** is inherited from `configs/orbit/satwq.yaml` plus the `base.set` overrides, with the file's sha256 checked (`resolve_config`). No blend is allowed. The overrides equal the `ssl3` run record (§2).
- **Same initialisation as v1.**
  - `pretrained_v1` seeds with `seed_everything(seed)` immediately before building the network, then runs `ssl.pretrain_ssl(...)` with v1's arguments (compare `scripts/train/orbit_satwq.py:72-104`).
  - GLORIA pretraining is off, as in `ssl3`.
- **The fine-tuning loop** is `train.run_epochs_ema`. It matches v1's `satwq.run_epochs` line for line: AdamW with wd 1e-4, the same OneCycle formula, grad clip 1.0, the last partial batch dropped, the inner criterion (mean MdSA over chl-a and Secchi with ≥ 30 rows), and patience semantics `ep − best > patience`. It differs only by the stamped additions:
  - EMA 0.999, started from the initial weights and used for the inner criterion and for inference (§3.2);
  - fp16 AMP (C-7). v1 trained without AMP, so every A0 − v1 attribution must name AMP; `units.attribution` does.
  - The loss for A0 is v1's masked NLL (`mixture_loss` with `cens` and `weights` None).
- **Normalisation.** `fit_norm("a0")` is fitted on the dev_v5 fit rows. `train_network` refuses if the arm's base-target statistics differ from the dev_v5 ones.

### 3.2 Leakage: **PASS**
- **Fit rows.** Fit = `fit_and_inner(df, "base")`, which is cell `trainxtrain`: train role and years ≤ 2021 (`split.YEAR_BLOCKS`), non-buffer, minus the inner blocks. For A0 also `~added`, the dev_v5 rows (`arm.cells`).
- **Inner rows.** Inner = inner blocks of the train role ∩ the fit cell ∩ `~added`, for both arms (C-3). Early stopping uses the inner rows only (`run_epochs_ema` inner set).
- **No validation or test label** enters fitting, normalisation, early stopping or pretraining:
  - Validation-role and later rows are only *predicted* (`preds.npz` over `~fit_cell_all`).
  - Data come through `devm.load(training=True)` and `data.load_dev(training=True)`, whose guards refuse any protected row.
  - The SSL pixel set is v1's frozen set (`bf8f6bde…`), which is train-role ≤ 2021 per protocol §11.6.
- A1 (for completeness):
  - Fit = fit-cell rows with any head label, and censored values enter through the CDF.
  - Context chips are same-role images with no label (`context.assert_no_labels`, R-7).
  - The base-target statistics are asserted equal to dev_v5's.

### 3.3 Seed units, EMA and pretrained-network reuse: **PASS**
- `network_seed = 100 × unit + init` (`train.py:36-38`). `train_network` refuses a unit or init outside 0–2.
- `run_epochs_ema` seeds `numpy` and `torch` with the network seed. The batch order and augmentation are therefore the same whether the pretrained network was computed or read from the cache.
- The EMA is a copy of the model at the first fine-tuning step, updated after every optimiser step. The best inner epoch's EMA weights are kept and loaded at the end (`train.py:120`, 179, 188-189, 210).
- **Reuse.** One cached SSL network per seed is shared by A0, c1, c2 and c3 (the same key in all 4). A1 transfers the encoder and pooling by name (`lakeset.load_v1_encoder`).

### 3.4 Resume: **PASS (no resume happened; the code is equivalent by test)**
- **The fix.**
  - `torch.load(ckpt, map_location="cpu")` (`train.py:131`) keeps the RNG states as CPU ByteTensors and AdamW's step counters on the CPU.
  - `load_state_dict` moves the weights and moments to the device.
  - The restored state is: model, EMA, optimiser, scheduler, GradScaler, numpy RNG, torch CPU RNG, CUDA RNG (when present), best (score, EMA state, epoch), history and epoch.
  - A checkpoint whose `meta` (epochs, lr, batch, seed, n_train) differs is refused, and a stopped checkpoint is only restored.
- **Evidence.** Two CPU tests show that resumed equals uninterrupted (§2). On a card, the same state is restored, so any remaining difference could come only from non-deterministic CUDA kernels. That affects precision, not the method.
- **No resume occurred** in any of the 36 networks (§2). The bug fixed on 2026-12-08 cannot have touched them.

### 3.5 Saved configs against the arm files: **PASS** (36 of 36; §2)

### 3.6 Queue (`orbitv2_arm_queue.py`): **PASS**
- **Jobs and threads.** The jobs are A0 then c3, c2, c1, 9 each. Each worker runs with 4 threads and a fresh `PYTHONPYCACHEPREFIX`. GPU 2 is refused.
- **Exit codes.** Exit 75 re-runs the same command; any other non-zero exit stops the job.
- **Claim files.** A claim file holds the pid.
- **Race (low).** The claim is written after `Popen`. Two queue processes started at the same moment could both launch one job, and they would then share a run folder. The logs show one queue and one segment per job, so it did not happen.

## 4. Items for the record (none changes a trained network)

| # | Severity | Item | Action |
|---|---|---|---|
| A-1 | Low | The 9 pretrained SSL networks in `sentinel_runs/orbit/v2/pretrain` were written by Atlas jobs. Atlas file versions differed across those pins, but the SSL code they ran did not. Their content is pinned by no row or freeze; the A0 weights themselves are pinned in `model.pt`. | Record the 9 files' sha256 in the M2S freeze candidate as provenance: `5d568709f9a1` (seed 0), `ae6ca3410b29` (1), `36b241e069e4` (2), `372fe37bee9d` (100), `6cce0de733af` (101), `028fd3f12eb4` (102), `d38ded68c2f0` (200), `b061e0e28a6d` (201) and `08980e6ee31d` (202). These are 12-character prefixes from `audit_arms.json`. |
| A-2 | Low | I did not run the CUDA resume test (no GPU, by the rules of this review). It is moot for these 36, which never resumed. | None for these networks. Run it before any future resumed arm run counts. |
| A-3 | Low | The queue's claim race (§3.6) | None now. Write the claim before `Popen`, or use an O_EXCL lock, in any future queue. |

**Disclosures already ruled** (C-6, C-7), restated so they travel with any A0 − v1 sentence: A0 differs from v1 by
- seed units with EMA early stopping;
- fp16 AMP;
- for A1 − A0 only, the added rows.

**Artefacts:** `/tmp/claude-1016/-home-bcheng-STOCKHOLM/4c0df831-a4a3-41a8-a0fd-040c4840b90f/scratchpad/orbit_arm_review/`, containing `audit_arms.py`, `audit_arms.json` (sha `ea09ccd2…`), `closure.py`, `closure_rows.json` and `pins.jsonl`.
