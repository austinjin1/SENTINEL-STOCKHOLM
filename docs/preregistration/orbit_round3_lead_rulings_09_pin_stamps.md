# M2 SENTINEL-Orbit, round 3: lead rulings 09, the U-1 ruling and the stamps of the round-3 code pins (O29) (2026-12-09)

## O37. U-1: Atlas's "geometry" input

**The ruling: reading (a).** "Geometry" in amendment §2.3 means the sun and view angles plus the sensor one-hot, as coded.
- The text is ambiguous, and AquaCorr-only rows carry no Sen2Cor metadata (AOT), so the coded reading is a reasonable one.
- **The kill result stands** (rows `82fe5c7982bc`, `e40a85f7ce77`, `e1f42e0a773e`). Atlas would have needed a further 6.03 points on chl-a and 2.03 on Secchi to pass.
- The choice is disclosed beside the kill result: v1's AOT, shore-distance and water-pixel-count inputs were not given to Atlas.
- This reading keeps a negative result, so it inflates no claim.

## O38. The stamps of the round-3 code pins

The pins below are stamped on the reviews named; every review file is included in this stamp. Rows made under these pins count, subject to each review's conditions.

| Pins | Review(s) | Verdict |
|---|---|---|
| `d9a02a0476b8`, `66c8c10d89f9`, `34a3c3803342`, `d992c229a6da`, `0633a2764357`, `a16492685007` (Atlas, dev_v6a, SSL, train.py resume fix) | `orbit_r3_atlas_code_review_20261209.md`; `orbit_r3_arm_code_review_20261209.md` (train.py, resume) | PASS WITH CONCERNS (U-1, ruled in O37); PASS |
| `25de586cecbc` (`--reverse` in `orbitv3_comparators.py`) | `orbit_r3_atlas_code_review_20261209.md` (Atlas comparators, leakage) | PASS |
| `e96cd6320937`, `d48a0d370d66` (A0/A1 arms and queue; 76 files) | `orbit_v2_arm_baseblock_verify_20261208.md`, `orbit_v2_arm_r1_verify_20261208.md`, `orbit_r3_arm_code_review_20261209.md` | PASS |
| `b472c113eef3` (arch-v2 comparator closure, 51 files) | `orbit_r3_comparator_code_review_20261209.md`, `orbit_v2_cmp_code_freeze_verify_20261209.md` | PASS WITH FIXES (rulings 08) |
| `0fdd15efefb9` (O19 water-body sensitivity) | `orbit_v1_o19_verify_20261208.md` | PASS |
| `7bd4ec1a8253` (Atlas selection, K2) | `orbit_atlas_selection_k2_verify2_20261208.md` | PASS |

**Conditions carried forward:**
- The next M2S freeze pins the sha256 of the 9 cached SSL networks.
- Select and finalize follow rulings 08 (O32–O36).
- K2's rows count once registered under `7bd4ec1a8253`.
