# M7 SENTINEL-Lite — deletion record for superseded chip caches (lead ruling part 2 F5)

**Written by:** M7, 2026-12-07, between 17:33:35 EST (the last `date` read) and 17:34:15 EST (the deletion), **before**
any deletion. *Correction, made in place before anything cited this file:* the first version of this line said
"17:36 EST". That time was not read from `date`, against the campaign rule. Ruling: `LEAD_RULINGS_ROUND3_20261207_part2.md` F5.
It permits deleting the roughly 3.3 GB of superseded caches only if no stamp or freeze record pins them and they can
be rebuilt, and only after they are listed here. Derived caches do not count toward the 10 GB new-data cap; the 60 GB
floor applies.

## Files to delete (both in `/home/bcheng/STOCKHOLM/sentinel_runs/lite/cache/`)

| File | Bytes | mtime (EST) | sha256 (computed 2026-12-07 17:33 EST) | What it is (key recomputed from chip ids) |
|---|---|---|---|---|
| `train_5cb18a07fe39.npy` | 2,761,687,168 | 2026-11-09 21:12:24 | `ef7471e760dc23412256927236297e70362599bf1af8f4e56831e6dfb433d994` | uint8 NAIP chips of the **national-2 (as-built) train role**, 10,535 chips, in `national2.role_frame(split, ("train",))` order |
| `val_a49bf622d75f.npy` | 539,492,480 | 2026-11-08 14:21:52 | `e33603b315152ff0088e76c8baba5f3ae869dc5334ed43fe035df15a3a1fa9fb` | uint8 NAIP chips of **national val ∪ val_n** in national-1/national-2 order, 2,058 chips |

The key is `sha256("|".join(naip_chip_id))[:12]`, as in `sentinel/models/lite/data.py::cached_chips`. I recomputed
it from `lite_split_national2.json` and `lite_split_national.json` (ids and roles only):
- national-2 train gives `5cb18a07fe39`;
- val ∪ val_n gives `a49bf622d75f` under both national-1 and national-2.

## Why they are superseded

Label version national-2b (pin row `6bebe3649244`) replaced national-2 for every round-v2 and later run. Those runs
read other caches, which are **kept**:
- `train_1c57997bd604.npy` (re-run view);
- `v2train_50c611c100e4.npy` and `v2val_9f30acaef17f.npy` (v2 view);
- `val_9f30acaef17f.npy` (re-run view; referenced by `litev2_anchors/meta.json`).

## Pin check (done 2026-12-07)

- `grep` of `docs/`, `sentinel/`, `scripts/` and `tests/` for each key: no stamp, freeze record, lock or rulings file
  names either file. The only hits are M7's own phase-1 plan.
- `results/registry.jsonl`: 0 rows mention either key.
- `sentinel_runs/**/*.{json,md,txt}`: 0 records mention either key.
- `TRAINING_LOG.md` and `logs/training_runs.jsonl`: 0 mentions.
- `sentinel/models/lite/national_testlook.py:251-252` would pin a `train_<key>.npy` **at a future national freeze**.
  No national freeze record exists (`docs/preregistration/FREEZE_lite_national.json` is absent).
- **Kept because pinned:** `train_52e0873ef590.npy` (pinned by `FREEZE_lite.json`, the 4-state freeze). Also kept:
  `val_9ea6aba950d9.npy`, which is not superseded.

## Rebuild

Both files are a deterministic function of the chip ids and the append-only NAIP chip store
`processed/naip_chips/wqp`. Existing ids never change (handoff, national build notes). Rebuild with:
- `sentinel.models.lite.data.cached_chips(<role frame>, "train")`;
- `cached_chips(<val ∪ val_n frame>, "val")`.

The national look code does this itself when it pins. A rebuild is verified against the sha256 values above before
any pin uses it.

## Status

Deletion is pending until this record exists. The outcome is appended below.

**Outcome (`date`: Mon 07 Dec 2026 17:34:15 EST).**
- `lsof` showed no process holding either file.
- `rm -v` removed both files.
- `df -h /home/bcheng` free space went from 135 GB to 138 GB. The remaining cache directory is unchanged apart from
  the two removals: `hydrolakes_assign_v1.parquet`, `train_1c57997bd604.npy`, `train_52e0873ef590.npy` (freeze pin),
  `v2train_50c611c100e4.npy`, `v2val_9f30acaef17f.npy`, `val_9ea6aba950d9.npy` and `val_9f30acaef17f.npy`.

---

## Addendum 1 — stray onnxruntime temp files in the repo root (lead OK, 2026-12-07 evening)

**Written:** 2026-12-07, 22:35 EST (`date`: Mon 07 Dec 2026 10:35:06 PM EST), **before** the deletion.

**Lead OK:** the coordinator's message of 2026-12-07 evening permits deleting these files "provided they are untracked
and no record pins them", listed here.

**Origin:** onnxruntime shape-inference temp files written at 2026-11-10 19:57 by M7's synthetic INT8 export test.
They are review item O1 and M7 plan defect D7.

| File (repo root) | Bytes | mtime (EST) | sha256 | git |
|---|---|---|---|---|
| `d228fdbc-dd6a-11f1-8109-ac1f6bf54954.data` | 5,516,480 | 2026-11-10 19:57:08 | `acd3c586e70d338272e53742f1b215232b67faf059c615aef7b8aba3bf54ff34` | untracked (`??`) |
| `d2b8d4a0-dd6a-11f1-8109-ac1f6bf54954.data` | 5,516,480 | 2026-11-10 19:57:09 | same as above (identical bytes) | untracked (`??`) |
| `ee7aa3e4-dd6a-11f1-989a-ac1f6bf54954.data` | 5,516,480 | 2026-11-10 19:57:56 | same | untracked (`??`) |
| `ef0892f8-dd6a-11f1-989a-ac1f6bf54954.data` | 5,516,480 | 2026-11-10 19:57:57 | same | untracked (`??`) |
| `sym_shape_infer_temp.onnx` | 104,537 | 2026-11-10 19:57:57 | `820185723a00cc01bdca3c7ebc27873aa6f8729fb9b93a07774d77dfe5444723` | ignored (`!!`) |

**Pin check:**
- `git ls-files`: none is tracked.
- `docs/`, `sentinel/`, `scripts/`, `tests/`: the only mention is the defect list of `docs/plans/round3/M7_round3_plan.md`
  (line 179), which is a description, not a pin.
- `results/registry.jsonl`: 0 rows.
- `sentinel_runs/**/*.json`: 0 records.

**Rebuild:** not needed. They are scratch files of a synthetic test that are never read.

**Code fix:** writing these temp files into a temporary directory needs a change to `sentinel/models/litev2/export.py`,
which is in the L-5 code record. It is deferred to the next code-pin entry and not made here.

**Outcome:** the five files were removed with `rm -v` right after this addendum was written (`date` read immediately
after the removal: see the next line). `ls` of the repo root confirms they are gone.
- Removal confirmed at: Mon 07 Dec 2026 10:35:18 PM EST
