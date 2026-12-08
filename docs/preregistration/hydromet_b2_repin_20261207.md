# M6 SENTINEL-Hydro: lead re-pin of B-2 closure file `gbm.py` (2026-12-07)

**Authority:** `docs/preregistration/hydromet_round3_lead_rulings.md`, H7(a). Round-3 stamp row `db6424d853f4`.

## What changed

- `sentinel/hydromet_sota/gbm.py` moves from `e97af8545638ff398b6c12325bf4478aa8e9d1be7361c0c5e9f3fa5b23a99126` (git
  `9b4293e`) to `be352230cebfc2546a47a7fbaa9aae3999020ac7ba29d64cfa3ec23dc2258b9d` (git `92e528c`).
- The lead read the diff (`git diff 9b4293e 92e528c -- sentinel/hydromet_sota/gbm.py`; 45 lines added, 6 removed).
  - It adds `QStack.fit_oof(stop_on=...)`.
  - The default `"inner"` path computes what the old code computed.
  - `"fit_holdout"` is the clean stop authorised by stamp `e5204edddc21` (2026-11-14).
- The default path is byte-identical in 16 of 16 fixture cases: Q̂ bytes, booster text and the shared info fields
  (registry `ab31e9602941`, script `scripts/eval/hydromet_r3_b2_identity.py`).
- The Q̂ artefacts built by the unsaved first edit (seeds 0 and 1) are void. They were moved aside as
  `*.void_20261207T1612` and regenerated under `be352230` with `stop_on="fit_holdout"`.

## The re-pin

- `tests/test_hydromet_sota_v2_guard.py`: `B2_HASHES["sentinel/hydromet_sota/gbm.py"]` now holds `be352230…`, with a
  comment that cites this ruling. The test passes.
- The test file's sha256 is now `cf6a392ddd271b098b032146839d448b67777e6b5e6204827e03b77bad6f072f`.
- The earlier records of its hash (`28d52e9d…`, in `hydromet_arch_v2_deviations.md` and
  `hydromet_arch_v2_entry4_draft.md`) are historical. They describe the file as it was then.
- The other three B-2 files (`data.py`, `runner.py`, `__init__.py`) are unchanged and still match.
