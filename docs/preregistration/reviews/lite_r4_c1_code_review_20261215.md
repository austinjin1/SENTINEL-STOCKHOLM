# Independent code review — SENTINEL-Lite round 4, candidate C1 HistLite training-time code (stamp condition 6)

VERDICT: FAIL

*Reviewer: independent (AI-assisted), 2026-12-15. Not the author of the code under review.*

**Scope.** `sentinel/models/litev2/r4c1.py` (sha256 `a4f4ace7f3a62b2c921dcc087228414cebea6ff576d2367168e470ed4cb754bc`, 488 lines)
and `scripts/train/lite_r4_c1_train.py` (sha256 `6ac05029bb0a4249a53219c2e58c2d5a7a91d0b8b17c94a4908240f333a4d16d`, 396 lines),
read in full, against `docs/preregistration/lite_round4_amendment.md` §24.6–§24.9 (0444, sha256 verified below),
`sentinel/models/litev2/r4hist.py` (pinned extraction half), and the `r3dec_cf` reference implementation
(`fit.py`, `nets.py`, `lite/model.py`, `scripts/train/lite_r3dec_train.py`, `rows.py`, `harness.py`,
`scripts/eval/lite_r4_valpm7.py`, `scripts/eval/lite_tf25_look.py`, `anchor_store.py`).

**Stamp context verified from the registry, not from a docstring.** Row `a3d966ccd489` exists
(`workstream=lite`, `experiment=lite/prereg_snapshot`, `metric=round4_entry24_amendment_stamp`,
`extra.written_by=lead`, 2026-12-15T02:52:55Z); its `extra.sha256` map matches
`docs/preregistration/lite_round4_amendment.md` on disk byte for byte, so the §24.8 text reviewed here is the
stamped text. The stamp's own note numbers five conditions; the sixth ("the C1 training-time code gets its own pin
and review before any C1 fit") is recorded in `docs/plans/round4/M7_results_backlog.md:163-164` (R4-7). Code pin 06
(`docs/preregistration/lite_r4_codepin_06.json`, row `43aae4d797e1`) does **not** list either file under review, so
`codepin(require_own=True)` correctly refuses a fit today.

**TabPFN report (asked for explicitly).** Neither file under review mentions TabPFN, S10, or any PFN model
(`grep -in tabpfn` over both files: no match). The round-4 comparator set is clean: §24.5 lists no TabPFN and carries
the N-3 exclusion sentence, and `scripts/eval/lite_r4_valpm7.py:185-189` (`FAMILY`, `G3_COMPARATORS`) contains no
`S10`. One indirect reference exists but is **not reached** by this code: `harness.COMPARATORS`
(`sentinel/models/litev2/harness.py:44`) still contains `"S10_tabpfn"`, and `harness.require_gate` would demand a
registered `litev2_S10_tabpfn` row for both v2 blocks — the C1 script never calls `require_gate` (see finding 14),
so no TabPFN dependency is introduced. No action is needed on TabPFN; finding 14 is about the missing gate call,
not about TabPFN.

**Summary.** The channel construction, band mapping, cycle selection, warm start and model surgery are right, and
several of them I confirmed by execution rather than by reading. Three things make the code unfit to run a C1 fit
as it stands: the radiometric augmentation is applied to one side of a difference whose other side is standardised
by un-augmented statistics, which corrupts the very channel C1's claim rests on (finding 1); the labelled-chip
validity mask is computed *after* augmentation, so the §24.8 outside-image masking is defeated at training time and
restored at evaluation time (finding 2); and nothing refuses to build the history inputs from an incomplete chip
store, which today is 56 % extracted (finding 3). Findings 1 and 2 change the fitted model. Finding 4 is about the
condition-6 gate itself being self-attested.

---

## Findings

### 1. BLOCKING — the radiometric augmentation corrupts the difference channel; the DOQQ statistics are not mapped through the augmentation

`r4c1.py:403` applies `FT.radiometric(dn, cfg)` to the labelled chip, and `r4c1.py:270` then standardises the
*augmented* DN by the labelled chip's **un-augmented** DOQQ statistics `hb["mean"] / hb["std"]`
(`load_history`, `r4c1.py:240-242`, from `rows.scene_table`). The history median (`hb["med"]`) is not perturbed at
all. The difference channel at `r4c1.py:273` is therefore `standardise(f(DN)) − median`, where `f` is the gain /
offset / gamma map, instead of `standardise_under_f(f(DN)) − median`.

`fit.py` itself shows the correct treatment for the C0 arm: the augmentation's map is pushed through every scene
statistic that the network sees (`fit.scene_under_map`, `fit.py:191-200`, with `_band_map` at `fit.py:185-188`
mapping mean → f(mean) and std → (f(m+s) − f(m−s))/2). C1 calls `scene_under_map` on `[s, c]` (`r4c1.py:404`) but
not on the DOQQ mean/std it uses for the image input — and in `context_free` `[s, c]` is discarded anyway
(`use_context=False`, `film=None`, `r4c1.py:336-337, 348`), so the only consequential statistics are exactly the
ones left unmapped.

Measured, not argued. With a chip set to its own DOQQ mean in every band (median CONUS DOQQ statistics from
`/shared/data03/bcheng/lite_r4/history/naip_scene_stats.parquet`: red 102.9/32.1, green 119.1/27.0, blue
106.7/20.7, NIR 137.7/43.6), the true standardised value is 0 and the true difference is 0. After one draw of
`FT.radiometric` with the frozen `BASE_CFG` constants (4096 chips, seed 0):

| channel | clean mean &#124;x&#124; | augmented mean &#124;x&#124; | augmented p95 &#124;x&#124; |
|---|---|---|---|
| labelled (0:4) | 0.0000 | 0.3837 | 0.9447 |
| difference (8:12) | 0.0000 | 0.3837 | 0.9447 |

One DN of real inter-cycle change is 0.023–0.048 standardised units in these bands. The augmentation therefore
injects a spurious per-chip, per-band difference equivalent to **12–41 DN**, an order of magnitude larger than any
plausible multi-year change in water colour — and it is present only during training, never at prediction
(`predict` → `_forward(train=False)`, `r4c1.py:474`). §24.8's stated purpose for the standardisation ("This removes
per-scene vendor/cycle colour balance before any comparison") is exactly inverted at training time: the
augmentation re-introduces a per-scene colour shift and the statistics are not updated to remove it.

The module docstring's defence (`r4c1.py:34-36`: "the radiometric transform is applied to the labelled DN only, as
in `r3dec_cf` — the history median is already per-DOQQ standardised and carries no vendor colour balance to
perturb") is the wrong argument. The problem is not that perturbing the median would be harmful; it is that
perturbing one side of a difference without re-deriving the other side's reference frame makes the difference
meaningless. Asked to say whether this is defensible under §24.8: **it is not.** G4 is specified as "removing the
arm's new information costs ≥ 1.0"; here the new information is trained on while buried under an artefact ~8× its
own scale, so both a G3 pass and a G4 pass would be uninterpretable.

**What it should do instead.** Either (a) derive the augmented statistics with the existing helper — replace
`hb["mean"]` by `FT._band_map(mean, p)` and `hb["std"]` by `0.5 * (_band_map(mean+std, p) − _band_map(mean−std, p))`
for the labelled channel (the `scene_under_map` rule, applied to the image input), or (b) standardise the labelled
chip *before* augmenting and apply the augmentation in standardised space to the labelled and median channels
jointly, or (c) disable the radiometric augmentation for C1 and register that as a counted deviation from
"otherwise exactly `r3dec_cf`". (a) is the smallest change and keeps the arm faithful to the frozen recipe.

### 2. BLOCKING — the labelled chip's validity mask is computed from the augmented DN, so outside-image pixels are unmasked at training and masked at evaluation

`r4c1.py:269`: `lab_valid = (dn > 0).any(1, keepdim=True).float()`, where `dn` is the output of
`FT.radiometric` (`r4c1.py:403`). `FT.radiometric` adds `aug_offset_dn=3.0 · randn` per band and
`aug_noise_dn=1.5 · randn` per pixel before clamping to `[0, 255]` (`fit.py:171-174`), so an outside-image pixel
(0 in every band, the store's own convention, `r4c1.py:94-96`) becomes non-zero in at least one band with high
probability. Executed check: for a chip whose outer 3/4 is outside-image, **100 %** of the originally outside-image
pixels are counted valid after one augmentation draw (sample augmented pixel: `[3.325, 0.0, 0.132, 0.0]`).

Consequences: §24.8's "Outside-image pixels stay masked (0 after standardisation, with a validity channel)" holds
at evaluation (`train=False`, no augmentation) but is defeated during training; the labelled channel at
`r4c1.py:271` and the difference at `r4c1.py:273` are left unmasked in training and masked in prediction, so the
network is fitted on an input distribution it never sees at eval; and because the draw is random per step the mask
is not even stable across epochs. This interacts with finding 1: the two together mean the augmented chip's
"outside image" region is standardised as if it were imagery, at a value of roughly `−mean/std ≈ −3.2`.

**What it should do instead.** Compute the mask from the pre-augmentation DN — capture
`lab_valid = (dn > 0).any(1, keepdim=True)` in `_forward` at `r4c1.py:397-398`, before the augmentation block at
`r4c1.py:399-404`, and pass it into `stack_channels` — or, equivalently, carry it in `Tensors`/`HistInputs` so it is
identical in train and eval. (The same mask must also be rotated/flipped by `FT.geometric` with the other maps.)

### 3. BLOCKING — nothing refuses to build the C1 history inputs from an incomplete chip store; today it is 56 % extracted

`build_history` (`r4c1.py:134-215`) reads the store index (`r4c1.py:148-154`), filters to `status == "ok"`, and for
every requested cycle that is not in the store simply counts `cycles_not_extracted` and continues
(`r4c1.py:173-175`). A row with no extracted cycle falls through to `continue` at `r4c1.py:188-189` and keeps
`has_hist = 0` and zero channels. The counts are written into the registry row (`lite_r4_c1_train.py:231`), which
is good, but **no threshold refuses the build**, and `stage_history` then treats the directory as final forever
(`lite_r4_c1_train.py:211-215`: "`uid.json` exists → not rebuilt" unless `--rebuild`).

Measured from disk now (read-only; the pin-06 extraction job is live):

* `/shared/data03/bcheng/lite_r4/history/store/index/part-*.parquet`: 12,288 rows, all `status == "ok"`, no
  duplicate `request_key`;
* `requests.parquet`: 22,039 requests → **9,751 (44 %) not yet extracted**;
* of the 11,010 labelled chips in `pairs_dev.parquet`, only 6,183 have ≥ 1 extracted cycle; the per-chip count of
  *available* cycles is `{0: 4827, 1: 1365, 2: 1379, 3: 1106, 4: 2333}`.

So if `history --config C1a` were run at this moment, 44 % of chips would silently get `has_hist = 0` and most of
the rest fewer than the four cycles §24.8 fixes ("at most the 4 most recent such years"), the fit would proceed, and
the G3 / G4 numbers would describe an arm that is not the specified arm. The registered plan already records the
intended coverage (`/shared/data03/bcheng/lite_r4/history/plan.json`: chip share 0.808 / 0.813 / 0.840 for train /
national_val / VAL-PM7, `g2_pass: true`), so the comparison is available and cheap.

**What it should do instead.** `build_history` should refuse (or `stage_history` should refuse before calling it)
unless every request in `pairs_dev.parquet` for these rows is resolved in the store index — i.e.
`cycles_not_extracted == 0`, or the realised `rows_with_history` / `cycles_used` match `plan.json`'s coverage within
a declared tolerance. A silent-degradation path on the arm's defining input is exactly the failure mode condition 6
is meant to catch.

### 4. BLOCKING — condition-6 self-enforcement can be satisfied without any independent act, and the PASS test is unsound in both directions

`require_review` (`lite_r4_c1_train.py:94-104`) and `codepin` (`lite_r4_c1_train.py:76-91`) are the whole of the
gate. Four separate weaknesses:

1. **The review is not bound to the code it reviewed.** `require_review` returns
   `{"review": name, "review_sha256": ...}` and checks nothing else. It does not require the review record to name
   the sha256 of `r4c1.py` / `lite_r4_c1_train.py`, nor the pin it reviewed. Edit either file, register pin 07, and
   this review record still satisfies the gate — the code pin check at `lite_r4_c1_train.py:82-85` only proves the
   files match *the pin*, never that the reviewed bytes are the pinned bytes.
2. **The pin is not bound to the registry.** `codepin` takes `sorted(glob("lite_r4_codepin_*.json"))[-1]`
   (`lite_r4_c1_train.py:78-81`) and verifies the hashes inside it. Writing a `lite_r4_codepin_07.json` listing the
   two files at their current hashes satisfies `require_own` with no registry row and no `written_by` check. The
   same file contains the counter-example of how to do this properly:
   `scripts/eval/lite_r4_valpm7.require_stamp` (`lite_r4_valpm7.py:198-208`) reads the registry and demands the
   exact row id, `workstream == "lite"`, the exact metric and `extra.written_by == "lead"`. `require_review` does
   none of that, yet the script's docstring claims these are "Rules this script enforces, not assumes"
   (`lite_r4_c1_train.py:13`).
3. **The PASS test is a substring test.** `lite_r4_c1_train.py:101-102`:
   `head = "\n".join(txt.splitlines()[:40]).upper(); if "PASS" not in head or "FAIL" in head`. Any word containing
   `PASS` satisfies it — `BYPASS`, `PASSES`, `SURPASSED`, and most damagingly the plain English sentence "this code
   does not pass" (contains `PASS`, contains no `FAIL`) is accepted as a pass. In the other direction, an honest
   PASS-with-concerns review that happens to use "fails", "failure" or "failing" anywhere in its first 40 lines is
   rejected. The convention has to be smuggled into the review's prose, which is why the deliverable instruction for
   this very review had to tell the reviewer which words to avoid. A sound check is an exact line match, e.g. a line
   equal to `VERDICT: PASS` or `VERDICT: PASS WITH CONCERNS`, anchored with `re.match(r"^VERDICT: (PASS...)$", ...)`
   per line.
4. **Newest-by-name.** `sorted(...)[-1]` for both the pin (`:78`) and the review (`:96`) relies on zero-padded,
   date-ordered names; a review named `..._20261215b.md` or a tenth pin would still sort correctly, but a review
   with any other suffix convention could shadow or be shadowed. Minor next to (1)–(3), but it is the same
   `sorted(...)[-1]` idiom carrying a gate.

Taken together: the only external artefact the gate requires is a Markdown file written by anyone, containing the
four letters `PASS` somewhere in its first 40 lines, with no cryptographic tie to the code. That is not the "own
code pin *and* a passed independent review" the stamp condition asks for.

### 5. CONCERN — `row_pairs` does not itself enforce "one item per year"; `pairs_dev.parquet` is unpinned and unverified

`row_pairs` (`r4c1.py:118-131`) sorts by `["naip_chip_id", "naip_year_hist", "naip_date"]` descending and takes
`.groupby("naip_chip_id").head(max_cycles)`. This reproduces `r4hist.history_pairs`' ordering **only because**
`history_pairs` already deduplicated to one row per `(naip_chip_id, naip_year_hist)`
(`r4hist.py:94-96`); `row_pairs` has no `drop_duplicates(["naip_chip_id", "naip_year_hist"])` of its own. The sort
is stable over an already one-per-year frame, so today the selection is correct, and I verified it on disk:
`pairs_dev.parquet` has 30,276 rows, **0** duplicate `(naip_chip_id, naip_year_hist)` and **0** duplicate
`(naip_chip_id, item_id)`, with per-chip cycle counts `{4: 4291, 3: 2126, 2: 2141, 1: 2452}` — never more than 4.
C1b's `head(2)` over that frame gives the two most recent years, as §24.8 requires.

The exposure is that the guarantee lives entirely in a file the training code neither pins nor checks:
`pairs_dev.parquet` is **not** in `lite_r4_codepin_06.json`, its sha256 is not in the registered plan (only
`requests_sha256` is, `build_lite_r4_history.py:81`), and `build_history` reads it unverified
(`r4c1.py:150`). The same is true of `naip_scene_stats.parquet` (`r4c1.py:149`), which defines §24.8's radiometric
handling and is **being appended to right now** by the live extraction (mtime 2026-12-15 16:28). Add
`drop_duplicates(["naip_chip_id", "naip_year_hist"])` in `row_pairs` so the invariant is enforced where it is
relied on, and pin / hash-check both parquet files in the C1 code pin.

### 6. CONCERN — `anchors_of` bypasses the anchor store's alignment guards for VAL-PM7, and `build_tensors` does not check row counts

`anchors_of` (`lite_r4_c1_train.py:172-187`) does the right thing on the substance — I verified it, see finding 11 —
but for VAL-PM7 it reads the parquet and does `a = pd.read_parquet(f).set_index("uid"); a = a.loc[rows["uid"]...]`
(`:183-184`). Compare `anchor_store.load_table` (`anchor_store.py:175-179`), which explicitly refuses a duplicated
index, a uid not covered, or a length mismatch. A duplicated `uid` in `S6_anchor.parquet` would make `.loc` return
more rows than `rows`, and `fit.build_tensors` (`fit.py:124-128`) checks only that the anchors are finite, never
that `len(anchors) == len(rows)` — the oversized anchor tensor would be indexed by `idx` without error and every
row would silently get the wrong anchor. Today the file is clean (843 rows, 0 duplicate uid, all six `p_<target>`
columns present), so this is a latent hazard rather than a live wrong answer, but it is a *silent* one. Mirror
`load_table`'s three assertions.

### 7. CONCERN — the history memmaps are read with random fancy indexing every step; a 1.9 h segment may not finish a seed, and a timed-out fit is unrecoverable

`batch_inputs` (`r4c1.py:251-256`) does `np.asarray(hi.med[j], dtype=np.float32)` with `j` a permuted index array
into a `float16 (N, 4, 256, 256)` memmap — 524 kB per row, ~16.8 MB of scattered reads per step. For the v2 training
rows (10,679 national `train` + 145 `train_p2`) that is a 5.7 GB file, `tr.n // 32 = 338` steps per epoch and 40
epochs = 13,520 steps, i.e. ~227 GB of random reads from `/shared/data03` (ext4 on `/dev/sdc1`) per seed. §24.8
budgets ≈ 3 GPU-h for three seeds.

If the budget is missed, nothing is salvaged: `budget()` (`lite_r4_c1_train.py:117-126`) arms **one** `SIGALRM` for
the whole invocation, not per seed, so `fit --seeds 0 1 2` gives all three seeds 1.9 h between them and the later
ones die mid-fit; `C1.train` raises `TimeoutError` rather than checkpointing (`r4c1.py:460-462`, "a C1 fit is run in
one segment and is not resumed mid-fit"); and `stage_fit`'s resume logic is checkpoint-existence only
(`lite_r4_c1_train.py:243`), so the lost seed restarts from epoch 1 and burns the GPU hours again. Also note
`stage_fit` never passes `deadline=` to `C1.train` even though the parameter exists, so the only stop is the signal
mid-step. Recommend: measure one epoch before committing, pin the batch loader to a pre-faulted or per-epoch-ordered
read, restrict `--seeds` to one value per invocation, and arm the alarm per seed.

### 8. CONCERN — the ablation and the main arm share one registry `model` name, and `eval` can be re-run without limit

`arm_config` sets `arm = f"r4_c1_histlite_{config}"` (`r4c1.py:361`) and the ablation does **not** change it; only
the run directory gets the `_ablation` suffix (`r4c1.py:481-483`). Every registry row for the ablation is therefore
written with the same `model=` as the main arm (`lite_r4_c1_train.py:271, 347`), distinguishable only by
`extra.ablation_zero_history`. §24.6 requires that "Every configuration is counted and registered"; a configuration
that cannot be selected by its model name in the registry is poorly counted. The checkpoint identity check at
`lite_r4_c1_train.py:312-313` (`d["cfg"]["arm"] != cfg["arm"]`) is correspondingly blind to the ablation flag — it
passes for an ablation checkpoint loaded as the main arm and vice versa; only the directory separation prevents the
mix-up. Add the suffix to `arm`, or at least compare `cfg["zero_history"]` too.

Separately, `lite_r3dec_train.stage_eval` refuses a second evaluation ("cf_mt was evaluated already; it is evaluated
once", `lite_r3dec_train.py:162-163`); `stage_eval` here has no such guard, so repeated `eval` runs append fresh
validation rows for the same arm each time.

### 9. CONCERN — the per-seed G3 numbers are not registered as rows, only as `extra` fields

G3 (§24.7) is "per-seed mean … and every seed better". `stage_eval` registers one row per target for the
**ensemble** (`lite_r4_c1_train.py:347-359`) and carries the per-seed values inside
`extra.per_seed` / `extra.per_seed_mean` (`:356`). `lite_r3dec_train.py:199-201` instead writes real per-seed rows
into `X.PER_SEED_EXPERIMENT[b]`, which is how the registered C0 per-seed numbers that
`lite_r4_valpm7.ARM_SEEDS_NATIONAL` (`lite_r4_valpm7.py:193-194`) reads by row id came to exist. If the G3 scorer is
to treat C1 the way it treats C0 on national validation, C1 needs the same per-seed rows; as written the scorer
would have to parse `extra`. Also: the registered national-val value for the arm is the ensemble score, while G3
compares per-seed means — two different quantities under one row.

### 10. CONCERN — `assert_disjoint`, the v2 stamp guard and the comparators-first gate are applied to the history stage only

`R4.assert_disjoint` is called once, in `stage_history` (`lite_r4_c1_train.py:217`). `stage_fit` (`:253`) and
`stage_eval` (`:306`) load their frames with no disjointness assertion. In practice the frames are safe —
`RW.train_rows()` admits only `train`/`train_p2` (`rows.py:106-107`), `RW.eval_rows("national_val")` passes through
`stamp.guard_roles` (`rows.py:116`) and `rows.check` refuses any protected role (`rows.py:71-73`), and
`valpm7_rows()` runs `R4.assert_disjoint` itself (`lite_r4_valpm7.py:120`) plus three sha256 integrity checks on the
label table, the split and lock 03 (`:106-110`) — but the amendment's own discipline is "Every site table passes
`r4.assert_disjoint`" (§24.8) and one line per stage would cost nothing. Note also that `load_history`'s `uid.json`
equality check (`r4c1.py:235-237`) is what actually ties the fit's rows to an asserted frame; that is a real
safeguard and it works, but it is indirect.

Unlike `lite_r3dec_train.py:250`, this script never calls `stamp.require_stamp`, and unlike
`scripts/train/litev2_train.py:436` it never calls `harness.require_gate` (the A4 ruling: "no candidate fit and no
candidate evaluation starts before every comparator validation row of BOTH blocks is in the registry"). The A4
ruling is neither satisfied nor explicitly set aside in a comment. See the TabPFN note above for why calling
`require_gate` as-is would be awkward; the point is that the divergence is undocumented.

### 11. NOTE (verified correct) — channel construction, band order, geometry, ablation, warm start, anchors

These were checked and are right; recording them so the next reviewer does not redo the work.

* **Band order is correct, not transposed.** `r4c1.BANDS = ("red","green","blue","nir")` (`r4c1.py:59`) is indexed
  against array axis 0 at `r4c1.py:97` (`mean.reshape(4,1,1)`). `/shared/data03/bcheng/lite_r4/history/store/layers.json`
  is `["R","G","B","NIR"]` (written from `data/naip.py:30 NAIP_LAYERS`), and `stac.naip_scene_stats`
  (`stac.py:1018-1021`) emits `{band}_mean/_std` by `enumerate(NAIP_BANDS)` with
  `NAIP_BANDS = ("red","green","blue","nir")` (`stac.py:127`) over the same axis. The mapping is consistent end to
  end. `band_mean_std` additionally refuses a missing DOQQ (`r4c1.py:83-85`) and a non-positive std (`:88-89`);
  on disk the statistics table has 6,291 DOQQs, 0 duplicate `naip_item_id`, 0 NaN means and 0 non-positive stds.
* **13 channels in the specified order** `labelled | median | difference | validity` (`r4c1.py:274`), median over
  valid pixels only (`r4c1.py:192-194`), difference = standardised labelled − median zeroed where no cycle is valid
  (`:273`), outside-image 0 (`:98`, and `:196` for the median).
* **`np.nanmedian` over an all-invalid pixel is handled.** `Xm` is NaN where invalid (`:192`); a pixel invalid in
  every cycle yields NaN, and `:195-196` sets exactly those pixels (`~any_valid`) to 0. Verified the index sets
  coincide. (Cosmetic: `np.errstate` at `:193` does not suppress numpy's "All-NaN slice" `RuntimeWarning`, which is a
  `warnings.warn`, so the log may fill with them; use `warnings.catch_warnings` if that matters.)
* **Geometry.** `crop_resize` (`r4c1.py:102-115`) crops the **history** chip (`x` comes from `standardise` of
  `store.load`, `:176-182`), guards `0 < gsd ≤ FOOTPRINT_M/OUT_PX = 1.0` (`:105-106`), and the guard is never
  tripped by real data: every `gsd_m` in `labels_national2b.parquet` and in the P2 index is ≤ 1.0 (max 1.0, 0 rows
  above). Crop sides and centring: gsd 1.0 → n=256, o=0, centre 128.0; 0.6 → n=154, o=51, centre 128.0; 0.5 → n=128,
  o=64, centre 128.0; 0.3 → n=77, o=89, centre 127.5. So the footprint is right to 0.4 m (`round(256·0.6)=154` px
  for 153.6 m, a 0.26 % scale error) and odd crop sides carry a 0.5 m centring offset — both far inside NAIP's
  metre-level inter-cycle horizontal accuracy, which §24.8 already accepts. Validity is bilinearly resized and
  thresholded at `VALID_FRAC = 0.999` (`:111-115, 64`), which erodes validity by ~1 history pixel at every
  outside-image boundary: conservative, and consistent between the channel and its mask. I did **not** verify that
  the labelled chip store's own 256-px footprint is centred on the site by the same convention as the history chip
  (see "not checked").
* **Missing history.** `build_history` skips every non-`national` row *before* any lookup (`r4c1.py:163-164`), so
  P2 (river) rows get zeros and `has_hist = 0` as §24.8 requires, and the documented national/P2 chip-id collision
  (`rows.py:11`) cannot inject history into a P2 row. The zeros come for free from
  `np.lib.format.open_memmap(mode="w+")` (`:143-144`), which zero-fills. The indicator reaches only the residual
  head: `parts.append(has_hist.float().view(-1,1))` at `r4c1.py:349`, with `n_ctx` widened by exactly 1 at
  `r4c1.py:290`; the image branch never sees it. (The per-pixel validity channel *is* in the image branch, which
  §24.8 explicitly specifies.)
* **Stem widening and warm start.** `_stem` (`r4c1.py:294-299`) is safe in practice: instantiated on CPU, the
  MobileNetV4-S encoder has 45 `Conv2d` modules and **exactly one** with `in_channels == 13`, `conv_stem`
  (32 out, 3×3). `load_leader` (`:301-328`) finds exactly one 4-in-channel 4-D weight in the real leader checkpoint
  (`encoder.conv_stem.weight`, (32,4,3,3)) and raises otherwise (`:312-313`). After the call the stem is
  (32,13,3,3) with blocks 0:4 and 4:8 bit-identical to the leader and 8:12, 12 exactly zero; `x_mean`/`x_std` pad to
  13 as claimed (`[0.2901,0.3467,0.3471,0.1523,0,…]` / `[0.1505,0.1482,0.1255,0.2014,1,…]`) and are unused.
  Replacing `self.student` after `super().__init__` is safe because `AnchorLite.decoder` is a **method** that
  dereferences `self.student` per call (`nets.py:151-158`), not a bound sub-module; I confirmed the widened student
  is the one used. With all nine history channels zero the decoder output equals the 4-channel leader's **exactly**
  (max |Δ| = 0.0). With the median equal to the labelled chip the decoder differs by only 3.7e-3, because the stem
  conv is followed by BatchNorm, which absorbs most of the doubling in train mode — so the docstring's "starts
  exactly at the leader's function" (`r4c1.py:25-26`) overstates the case on two counts (the median block is
  initialised non-zero by design, and the input is DOQQ-standardised rather than `(DN/255 − x_mean)/x_std`) but the
  practical consequence is small. For the record, the two normalisations differ by roughly a 0.9-σ shift and a 1.2×
  scale: the leader's statistics correspond to DN mean/std ≈ [74.0, 88.4, 88.5, 38.8] / [38.4, 37.8, 32.0, 51.4],
  against median DOQQ [102.9, 119.1, 106.7, 137.7] / [32.1, 27.0, 20.7, 43.6]. The docstrings should be corrected;
  the code follows §24.8.
* **Ablation.** `HistInputs.zero_history` → `batch_inputs` (`r4c1.py:257-258`) zeroes `med`, `valid` and `has`;
  `stack_channels` then gives median = 0, difference = `(lab − 0) · 0 · lab_valid` = 0 and validity = 0, i.e. all
  nine channels, while `hb["mean"]/["std"]` are untouched so the labelled block stays DOQQ-standardised — §24.8's
  "this ablation is not C0" is honoured. Zeroing `has` as well goes slightly beyond the literal text ("median,
  difference and validity channels zeroed") but is the right reading: leaving the indicator live would let the head
  keep part of the information G4 is supposed to remove.
* **Anchors are the comparators' anchors, to the bit.** `anchors_of` (`lite_r4_c1_train.py:179-182`) checks
  `S6_anchor.parquet` against `SHA256SUMS.json` of the pin-06 pass before use. In `lite_tf25_look.py`,
  `a_s6 = T.predict_parity(AS.load_model(), feats["X"])` (`:376-377`) is written out as `S6_anchor.parquet`
  (`:392`) **and** is the anchor tensor fed to `r3dec_cf` at VAL-PM7 (`tens_s6`, `:325`, used at `:351`). On disk
  `S6_anchor.parquet` is identical to `S6_gbm_parity.parquet` on all six `p_` columns. So C1, the C0 arm's VAL-PM7
  predictions and the "own anchor alone" comparator share one anchor. For `national_val`, `AS.load_table` is the
  same call `litev2_train.load_anchor_table` (`litev2_train.py:106-108`) used for `r3dec_cf`. uid alignment is
  correct (843 rows, no duplicates, same `valpm7_rows()` ordering).
* **Feature store and prediction layout match the comparators.** `HR.feature_store(rows, "valpm7_03", chips)`
  (`lite_r4_c1_train.py:192`) is the same cache key the pin-06 pass wrote (`lite_r4_valpm7.py:145`), and the cache
  asserts the uid list (`harness.py:63-65`). Predictions go through `HR.save_predictions` (`:320, 327`) and
  `FT.ensemble` (`:324`), exactly as `lite_r3dec_train.py:185-190`. VAL-PM7 is deliberately not scored here
  (`:330-333`), which is right: §24.7 reserves G3 for `lite_r4_valpm7.py`.
* **Training-loop faithfulness.** Line-by-line against `fit.train` (`fit.py:465-520`): identical `torch.manual_seed`
  / `np.random.seed` (`r4c1.py:418-419`), `AdamW(FT._param_groups(...), weight_decay=cfg["wd"])` (`:425`),
  `spe = max(1, tr.n // cfg["batch"])` (`:426`), `LambdaLR(FT._lr_lambda(cfg, spe))` (`:427`), AMP + `GradScaler`
  (`:428-429`), one `torch.Generator().manual_seed(seed)` (`:430`), per-epoch `torch.randperm(tr.n, generator=gen)`
  (`:435`), the same `unscale_` → `clip_grad_norm_(cfg["grad_clip"])` → `step` → `update` → `sched.step()` order
  (`:443-449`), the same `FloatingPointError` on a non-finite step loss (`:441-442`), the same `FT.loss_event`
  recording into `info["loss_events"]` (`:454-457`), and the same epoch record. The augmentation draws are consumed
  in the same order: `randint(0,4)` then `randint(0,2)` on `gen`, then `FT.radiometric` on the global RNG
  (`r4c1.py:400-403` vs `fit.py:443-446`); `FT.geometric` consumes no randomness and takes the same five maps
  (C1 substitutes `hb["med"], hb["valid"]` for C0's `cm, ww`, which are `None` in `context_free`). `cfg` is
  `FT.arm_config("context_free")` with only C1 fields added (`r4c1.py:360-364`), so epochs 40, batch 32,
  lr 1e-3 / 5e-4, wd 1e-4, 2 warm-up epochs + cosine, clip 5.0, KD 0 are the C0 values; `train` refuses a non-zero
  KD weight (`:414-415`). The only model-affecting divergences are the input construction (findings 1, 2) and the
  input normalisation mandated by §24.8. The extra module allocations in `HistLite.__init__` (`r4c1.py:288-291`)
  shift the global RNG stream relative to `fit.build_model`, so the new head's random init differs from C0's — this
  is unavoidable and harmless, since the student's random init is entirely overwritten by `load_leader` and the
  ablation is specified as not-C0.

### 12. NOTE — storage, disk and threads

The memmaps go to `C1.ROOT = /shared/data03/bcheng/lite_r4/c1` (`r4c1.py:58`, `lite_r4_c1_train.py:198`), per §24.9;
`/shared/data03` has 1.4 TB free. Sizes: `float16 (N,4,256,256)` is 524 kB/row, so ≈ 5.7 GB (train) + 1.1 GB
(national_val) + 0.44 GB (VAL-PM7) ≈ 7.2 GB per config, ≈ 14.4 GB for C1a + C1b — 2.5× the extraction's own 5.78 GB
(`plan.json`). This duplicates one site's history once per labelled chip; acceptable, but worth knowing before the
`--config C1b` build. The 65 GB floor on `/` is checked (`lite_r4_c1_train.py:129-137`) and `/` currently has 79 GB
free, i.e. 14 GB of headroom; checkpoints and prediction parquets land on `/` via `paths.run_dir`
(`paths.py:53-54`) but are small. `disk_ok()` is called before each block (`:218`) and each seed (`:259`). CPU
threads are set by `os.environ.setdefault` before the numpy import (`:39-42`, correct order) and by
`torch.set_num_threads(4)` in `require_one_gpu` (`:113`) — note the CPU-only `history` stage never calls
`torch.set_num_threads`, unlike `lite_r3dec_train.py:31`'s `R.cpu_threads(4)` at import; harmless for
`np.nanmedian`, but inconsistent. `nice -n 10` is documentation (`:6`), not enforcement — same as the C0 script.

### 13. NOTE — GPU guard is narrower than the project's own helper, and C1's hours are not in the ledger

`require_one_gpu` (`lite_r4_c1_train.py:107-114`) hard-codes `v.strip() == "2"` rather than using
`launch.FORBIDDEN_GPUS = ("2",)` (`launch.py:202`), and it verifies only the shape of `CUDA_VISIBLE_DEVICES` — a
process that exports `CUDA_VISIBLE_DEVICES=3` by hand and never takes the `flock` in `sentinel/core/gpu.py` passes
it. It is no weaker than `lite_r3dec_train.require_one_gpu` (`lite_r3dec_train.py:71-75`, which does not even
exclude GPU 2), so this is not a regression. Separately, the script does not register its GPU hours in
`launch.LEDGER` the way `litev2_train.py` does (`litev2_train.py:29, 415`), so C1's consumption is not counted
against §24.9's ≤ 16.6 h ceiling except by hand. It does correctly cap the segment via
`min(a.max_hours, LA.JOB_CAP_H)` (`:119`) with `JOB_CAP_H = 2.0`.

### 14. NOTE — no tests accompany the new code

`tests/test_lite_r4.py` (pinned in 06, "10 tests pass") covers the lock, the guards and
`r4hist.resample_to_grid` (`test_history_resample_to_common_grid`), but nothing in it references `r4c1`,
`HistLite`, `stack_channels`, `crop_resize`, `row_pairs` or `load_leader` — I grepped for all of them. For a file
whose whole purpose is to be pinned and reviewed under condition 6, the C1 pin should add tests for at least:
the 13-channel order and the ablation zeroing; `crop_resize` footprint arithmetic at gsd 0.3 / 0.6 / 1.0 and its
`gsd > 1.0` refusal; `row_pairs` returning ≤ N items and one per year (including a deliberately duplicated-year
input); `load_leader`'s stem layout; and the train/eval identity of the labelled validity mask (finding 2) and of
the difference channel under augmentation (finding 1), which are the two defects a test would have caught.

### 15. NOTE — leakage and discipline: clean on the substance

No FRESH-S label value is read anywhere in either file; `R4.load_lock()` and `R4.keys_path()` are never called by
them. No test role can be loaded: `rows.check` refuses `L.TEST_ROLES` and `test_p2` (`rows.py:71-73`) and the three
blocks are `train`, `national_val`, `valpm7_03` (`lite_r4_c1_train.py:160`). The history builder reads no label
column — it touches only `naip_chip_id`, `track`, `gsd_m`, `uid` (`r4c1.py:158-160, 210`). Nothing here selects,
freezes, claims or scores on a test block; VAL-PM7 scoring is explicitly refused (`:330-333`). Every registry row
carries `extra.pre_review = True`, `code_pin`, `code_pin_sha256`, `stamp_row = "a3d966ccd489"` and
`label_values_read: False` (`:232-233, 283-284, 357-359`), plus the review name and sha256 from `require_review`
for the fit and eval stages. `ci_method` reports "cluster bootstrap over water bodies (B=2000, …)"
(`:350`), which matches `lite/evaluate.N_BOOT = 2000` (`evaluate.py:14`) — correct, not a copied string.
`log_result`'s keyword signature (`registry.py:95-116`) accepts every argument used.

For context, not as a finding: C0 and `r3dec_cf_mt` have already recorded `passes_G3_available = 0.0` (rows
`b83ff2708502`, `819199302746`) and B4's binding MDE is 160.586 (row `bde99c398c6a`), so under the stamped text
FRESH-S is already descriptive and carries no label. C1's G3 result cannot change that; it is a development number.

---

## What I did NOT check

1. **I did not run any part of the pipeline end to end.** No `history`, `fit` or `eval` stage was executed, no GPU
   was touched, and no file in the repo or under `/shared/data03/bcheng/lite_r4` was written. My experiments were
   CPU-only, in my own scratch directory, and consisted of: instantiating `HistLite` and `AnchorLite` and loading
   the real leader checkpoint; calling `crop_resize`, `stack_channels` and `FT.radiometric` on synthetic arrays; and
   read-only pandas reads of `pairs_dev.parquet`, `requests.parquet`, `naip_scene_stats.parquet`, the store index,
   `S6_anchor.parquet`, `labels_national2b.parquet` (key columns only), the P2 index and the split file.
2. **The labelled chip's footprint convention.** I confirmed `D.CHIP_SIZE = 256` and that every `gsd_m` ≤ 1.0, so
   `256 · gsd_m ≤ 256` m, but I did not trace the national chip builder to confirm that the labelled chip's 256 px
   are centred on the site with the same sub-pixel convention as `r4hist`'s 256 m / 1.0 m history grid. A systematic
   half-pixel or one-pixel origin difference between the two grids would bias the difference channel everywhere and
   would not be visible in anything I ran.
3. **Co-registration in fact.** §24.8 asserts NAIP's inter-cycle horizontal accuracy is metre-level. I did not
   measure the realised registration between any labelled chip and its history chips, so I cannot say what fraction
   of the difference channel is misregistration rather than change. This matters for interpreting G4 and should be
   measured on a sample before the arm is credited.
4. **`r4hist.py` and `scripts/data/build_lite_r4_history.py` themselves.** They are pinned (pin 03/06) and out of
   scope; I read `r4hist` only far enough to check the storage conventions `r4c1` consumes and to confirm that
   `history_pairs` supplies the one-item-per-year guarantee `row_pairs` relies on. I did not audit
   `naip.sites_in_items`' "most interior DOQQ" rule, `S.read_naip_chips`, `resample_to_grid`'s box filter, or
   `naip_scene_stats`' 1/16 decimation.
5. **Numerical effect of the float16 median store.** `r4c1.py:197` casts the standardised median to `float16`
   (~3 significant digits near 1.0, resolution ≈ 1e-3, i.e. ≈ 0.02–0.05 DN). I reasoned about the range (no
   overflow: |(DN − mean)/std| stays well under 65504) but did not quantify the precision loss in the difference
   channel against the real signal.
6. **The parity twins (S5-hist, S8-hist, P3b-hist) of §24.8**, the S12 comparator, the G2 counting code, the B4
   draw code and `lite_tf25_look.py`'s refit machinery — none is in these two files.
7. **Whether the 2-h segment actually suffices.** Finding 7 is an estimate from file sizes and step counts, not a
   timing measurement; I did not run an epoch.
8. **Registry-wide multiplicity.** I did not count how many C1 configurations the round has now committed to against
   §24.6's cap of "≤ 2", nor audit the GPU-hour total against §24.9's 16.6 h.
9. **The remaining four stamp conditions.** Only condition 6 (the pin-and-review gate) was in scope; I took
   conditions 1–5 as satisfied per `M7_results_backlog.md` R4-7 without re-verifying them.

I fixed nothing. No file in the repository was modified by this review except this record.
