# M6 SENTINEL-Hydro — architecture v2: deviations and required entries

Append-only file of dated, numbered entries (lead rulings §3 L2). It belongs to
`docs/preregistration/hydromet_arch_v2_amendment.md` (sha256
`a65e6eb578f5bebe001dada100cd8ea49f2383b80987cd3927014f759696e656`, stamp row `b37a0319964c`,
2026-11-10T19:52:24Z) and `docs/preregistration/hydromet_arch_v2_lead_rulings.md` (sha256
`b144974a96c2140c933ccbe1e8d3247d9a1ffa0ad6663ee958237e33eb4179b0`). Neither file is edited. Each entry is checked
and stamped by the lead with its own registry row (`M6-hydromet`, `hydromet_arch_v2/prereg_snapshot`, carrying the
amendment sha256 unchanged and the sha256 of this file) before the run it affects. The engineer writes no stamp row
and does not change the mode of this file.

Code reads two kinds of line in this file, exactly as written, and only in the state the lead has stamped:
`PIN CHANGE: <label> sha256 <sha256>` (entry 1 §8.2) and `D2 RELEASED: sentinel/hydromet_sota/thermox/nets.py sha256
<sha256>` (entry 1 §8.3). Entry 1 contains neither line.

---

## Entry 1 — 2026-11-10, 19:12 EST

Written by the M6 architecture-v2 engineer (AI-assisted). Status: **submitted to the lead, not stamped**. Until the
lead's row exists, no non-smoke entry point runs (the guard of §8.1 refuses).

**What this entry asks to release when stamped** (rulings §4): the pin check; the references G1, G2, P, R-TD and
R-TD-W (both label forms each); then the D1 grid, selection, seeds, ablation (a), gate G-D1a, ablation (b) and
refits; the stacks when their members exist. Inner rows only (train-role inner groups × train block).
**Not released by this entry:** any validation-, test-block or England number; D2 grid runs and the DO stage (own
entries, L4); any Powell-derived row or prior; Tier 2; a freeze or a look.

### 1. (a) Shared constants module

- Path `sentinel/hydromet_sota/gso_mt/constants.py`, sha256 `fc668307b97a5299373d47bf3649b7255d2a1d6e0d5bdd127e6089f7eb4712a7` (a pinned file).
- `sentinel/hydromet_sota/gso_mt/solar.py` and `sentinel/hydromet_sota/thermox/physics.py` import every number from
  it and hold no numeric literal of their own; the unit test checks this.
- Unit tests: `tests/test_hydromet_sota_v2_constants.py` — 7 tests, all pass (2026-11-10 19:08 EST, pins in place). The tests compare each value with the
  printed text, recompute the worked examples of FAO-56 (Examples 2, 3, 8, 9, 14) and check the derived values.
- Status words: *verified* = read in the source itself on 2026-11-10; *secondary* = read in a paper that reprints the
  formula; *definition* = exact definition or unit identity; *nominal* = rounded textbook value, no page checked.

| Constant | Value | Source and place | Status | Used by |
|---|---|---|---|---|
| Solar constant G_sc | 0.0820 MJ m⁻² min⁻¹ | FAO-56 (Allen et al. 1998) ch. 3, eq. 21 | verified | 4 solar channels |
| Earth–Sun distance amplitude | 0.033 | FAO-56 eq. 23 | verified | solar channels |
| Declination amplitude, phase | 0.409 rad, 1.39 rad | FAO-56 eq. 24 | verified | solar channels |
| Days per year in eq. 23, 24 | 365 | FAO-56 eq. 23, 24 | verified | solar channels |
| Clear-sky coefficients | 0.75, 2·10⁻⁵ m⁻¹ | FAO-56 eq. 37 | verified | solar channels |
| Saturation vapour pressure | 0.6108 kPa, 17.27, 237.3 °C | FAO-56 eq. 11 | verified | G2 equilibrium temperature |
| Slope of the curve | 4098 | FAO-56 eq. 13 | verified | G2 equilibrium temperature |
| Psychrometric coefficient | 0.665·10⁻³ °C⁻¹ | FAO-56 eq. 8 | verified | G2 equilibrium temperature |
| Ratio of molecular weights ε | 0.622 | FAO-56 eq. 8 (symbols) | verified | vapour pressure from specific humidity |
| Wind profile 10 m → 2 m | 4.87, 67.8, 5.42 | FAO-56 eq. 47 | verified | G2 equilibrium temperature |
| Wind measurement height | 10 m | gridMET variable definition (Abatzoglou 2013) | definition | G2 equilibrium temperature |
| Penman wind function | 6.43 (1 + 0.536 U) MJ m⁻² d⁻¹ kPa⁻¹ | Shuttleworth 2007, HESS 11:210–244, eq. 1, p. 211 | verified | G2 equilibrium temperature |
| Clear-sky emissivity | 1.24 (e/T)^(1/7) | Brutsaert 1975, **via** Crawford & Duchon 1999, J. Appl. Meteorol. 38(4):474–480, eq. 16, p. 476 | secondary (original not read) | G2 equilibrium temperature |
| Emissivity of water | 0.97 | Jobson 1978, USGS OFR 78-1026, eq. 9 (PDF p. 34); McMahon et al. 2013, HESS 17:1331, Table 2, p. 1340 | verified | G2 equilibrium temperature |
| Albedo of open water | 0.08 | McMahon et al. 2013 supplement, Table S3 (PDF p. 143), Sect. S4 (PDF p. 27) | verified | G2 equilibrium temperature |
| Stefan–Boltzmann σ | 5.670374419·10⁻⁸ W m⁻² K⁻⁴ | NIST CODATA 2018 (exact) | verified | G2 equilibrium temperature |
| 1 atm, Celsius offset, hPa per kPa, s per day, degrees per hour | 101.325 kPa, 273.15 K, 10, 86 400, 15 | definitions | definition | unit conversions |
| ρ·c_p of water | 4.184·10⁶ J m⁻³ K⁻¹ | none (1000 kg m⁻³ × 4184 J kg⁻¹ K⁻¹) | **nominal, no page checked** | D2 only — not released |

Formulas (no new number): sunset hour angle, extraterrestrial radiation and daylight hours — FAO-56 eq. 25, 21, 34,
verified; cloud fraction and all-sky emissivity — Crawford & Duchon 1999 eq. 3 (p. 475) and eq. 11 (p. 476),
verified; vapour pressure from specific humidity — definition.

Stated limits:
- **Equilibrium temperature and exchange coefficient** (Edinger, Duttweiler & Geyer 1968, WRR 4(5):1137–1143): only
  the abstract was read. Status *secondary*. The G2 feature is built from the verified terms above.
- **DO saturation** and **barometric pressure**: the frozen routines `sentinel.models.hydromet.physics.do_sat_mgl`
  (Benson & Krause 1984; table test in `tests/test_hydromet.py`) and `pressure_atm_from_elevation` are imported, not
  copied. I did not re-read Benson & Krause on 2026-11-10. The frozen pressure routine uses a standard atmosphere at
  15 °C; FAO-56 eq. 7 uses 20 °C (81.5 against 81.8 kPa at 1800 m, 0.4 %). One formula is kept: the frozen one.
- **Shuttleworth 1993** (Handbook of Hydrology) was not read; the wind function is cited from Shuttleworth 2007.
- **Gas exchange.** Raymond et al. 2012 Table 2 eq. 1 is **NOT VERIFIED** (publisher HTTP 403). The Schmidt-number
  polynomial for O₂ is *secondary* (read in the LakeMetabolizer source, not in the paper). Neither is in the
  constants module and nothing released uses them (DO stage only; own entry, L4).
- The prior parameters of the G2 equilibrium-temperature input (shade 0.3, wind shelter 0.6; `gbm.yaml` `te_prior`)
  are implementation constants fixed before any fit, not physical constants. They have no literature source.

### 2. (b) Pins, licences, lever table

**2.1 `configs/hydromet_sota/v2/pins.json`** — sha256 `84958df5acf2e468a8ec926a5f59d779901f50a72375188b63723c71bff1c5d9`, mode 0444, written once at
2026-11-11T00:06:02Z (19:06 EST on 2026-11-10) by `scripts/data/sota_hydromet_v2_pins.py`; 38 files pinned by sha256. Record row (not a
stamp): registry `M6V2/pins_v1`, id `4a3779d5f227`.

It holds: the sha256 of every file returned by `gso_mt.data.pin_targets()` — the v2 pool tables and
`build_report.json`, `lever_sites.parquet`, the three upstream-forcing tables, the WQP national forcing, station and
StreamCat tables, `forcings_daily.parquet`, `streamcat_sites.parquet`, `sites.parquet`, the FINAL split
`sonde_split.json`, the track-N role table, `sonde_newsites_list.json`, the frozen reference's `data_info.json`,
`sites.py`, both reserved modules, `gso_mt/{grab,data,solar,constants}.py`, `thermox/physics.py`, the v2 build script
and every file in `configs/hydromet_sota/v2/` (D2, stack, GBM, P and `schema_variant.yaml` included); the values
pinned by content (`pin_values()`: the sha256 and the count, 42, of the `COMMON_STATIC` names); and the fingerprint and counts of the
pool in both label forms.

Pool as pinned (counts are binding, rulings §2.3):

| Count | With grab rows | No-grab form |
|---|---|---|
| Locations | 6,060 | 2,157 |
| USGS sonde sites (of them new) | 2,157 (445) | 2,157 (445) |
| Fit sites / inner sites / FINAL train-role fit sites | 1,901 / 256 / 1,456 | 1,901 / 256 / 1,456 |
| Grab stations, fit / inner | 3,545 / 358 | 0 / 0 |
| Hour-resolved rows, fit: T / DO | 256,636 / 231,089 | 0 / 0 |
| Hour-resolved rows, inner: T / DO | 25,299 / 19,503 | 0 / 0 |
| Sites with hourly sonde series | 421 | 421 |

Daily label cells (both forms): T mean 3,189,176; T max 3,471,588; T min 3,472,149; T 7-DADMax 3,370,246; DO mean
909,336; DO min 949,165; DO max 950,515; log Q 6,499,598; specific conductance 1,708,823; turbidity 469,869; nitrate
61,806. Dates 2005-10-01 .. 2021-09-30 (5,844 days), 22 forcing channels, 191 statics. Daily site tables: 2,157
files, 238,075,886 bytes, digest `1b8d15b5…bfd4`, tier `sonde_daily_refresh_20261108`. Pool fingerprint (11 component
hashes per label form) is in `pins.json` (`pool`, `pool_nograb`). A dry run at 2026-11-10T23:51:04Z produced the
fingerprint; the pin run reproduced it exactly. The pin script also wrote the data manifest `hydromet_sota_v2`
(sha256 `1c1fbfda60fc…`, recorded in `pins.json`).

- `upstream_forcing_sota.parquet` sha256 `925a21ecf6e3678eaaf824179e09e453851030673418aefa1285ddeea026984f` (the
  lever engineer's statement of 14:58 EST: complete and final). The pin script asserted this value.
- The pool is pinned with the 445 new USGS fit sites as built (lead, 15:00 EST). No reduced pool exists.
- **Two forcing-only keys.** 445 of the 447 keys of that table are fit sites. The other two (rule-1b
  `reserved_comid` sites) carry forcing rows only. The loader selects by fit-site key and stops if a forcing-only key
  reaches a frame (`N_FORCING_ONLY = 2` is asserted; `forcing_only_keys_excluded: 2` in the pool record; two unit
  tests in `tests/test_hydromet_sota_v2_guard.py`). The two site numbers are not written in any run record or in this file's
  pins.
- **Provisional gridMET values** (after 2026-09-09): the loader asserts that the last date used is not after the
  date filter. The pool ends 2021-09-30.
- **StreamPULSE:** the pool loader asserts zero StreamPULSE rows (`streampulse_rows: 0`). **Powell:** no arch-v2 code
  reads a Powell row. **England:** no arch-v2 code has read an England reading.
- **Track-N role table:** `pins.json` pins the file sha256 (`d4ee6dd2…f697d`). The lever pins record the content
  hash stored inside the file (`ffb41471…20e2d0`). Both are in `pins.json`; the pin script checked the content hash
  against `docs/preregistration/hydromet_sota_lever_pins.json`, together with `lever_sites.parquet`,
  `sonde_split.json` and `sonde_newsites_list.json`.
- **Sonde-tier site list:** enforced through the pool fingerprint (site keys, roles and label counts of the pool),
  which `verify_pins` callers compare at load time, and through the pinned `sites.parquet`.
- **Static inputs.** The pin script asserted 30 dynamic and 191 static inputs on the full pool before anything was
  written (scales from the 1,456 FINAL train-role fit sites; elevation missing at 0 locations). Smoke subsets gave 183 statics, because the frozen normaliser keeps a static column only if
  it is at most 50 % missing and not constant at the fit sites of the subset. Non-smoke neural runs assert 30 / 191.
- **Not pinned by file:** `runner.py`, `nets.py`, `trainer.py`, `criterion.py`, `gbm_ref.py`, `gates.py`, `stack/*`,
  the train and evaluation drivers and the pin script. Rulings §2.3 does not list them. Each run record stores the
  sha256 of its config; the look freeze records the import closure (rulings §2.3, look guards). If the lead wants
  these pinned as well, it needs a new pins file under a later entry — say so before the first fit.
- `ea_data.py` is the lever engineer's living file. `COMMON_STATIC` is pinned by content (sha256 of the 42 names); the file's
  sha256 is recorded for information only. The file pin follows in the T-E entry.

**2.2 Licence rows.** Appended to `docs/licenses.md` on 2026-11-10 (9 rows, from the row beginning "Water Quality Portal — M6 use" to the row beginning "Powell Center stream-metabolism estimates"): WQP with M6 use;
gridMET; ERA5 through Open-Meteo (existing rows of `forcings_daily` for 156 sites outside the gridMET domain; this
round makes no Open-Meteo call); EPA StreamCat; NHDPlus V2.1 (catchments, VAA, NLDI basins); EA sonde archive (not
read); HydroATLAS / RiverATLAS (column names only; no value read); UWWTR table (not read); Powell estimates (not
read). The USGS NWIS row already lists M6. **Limit:** the licence terms are those of the data manifests and of the
lever protocol. I did not re-check a provider page on 2026-11-10; each row says so. The licence statement of the
HydroShare copy of the NHDPlus VAA is marked "[verify]".

### 3. (c) Metadata G and G_eff of every T-B and N2 endpoint

Counts only; no label value, prediction or score was read. Rule (rulings Q5): claim endpoint needs G ≥ 15 groups and
G_eff = (Σ n_g)² / Σ n_g² ≥ 8, with n_g the number of sites (stations) of basin group g in the cell. The same function
(`gso_mt.gates.min_groups`) is used inside the look on the realised cell.

**T-B** (FINAL test-role sites, 564, block `test_b` 2025-10-01 .. 2026-09-30). "With the variable" = site-registry
flag `has_temp` / `has_do`. "Expected in WY2026" = also registry series end ≥ 2025-10-01 (377 sites).

| Endpoint | With the variable: G / G_eff / sites | Expected in WY2026: G / G_eff / sites | Metadata result |
|---|---|---|---|
| temp_c_mean | 41 / 14.32 / 554 | 39 / 13.06 / 373 | claim endpoint |
| temp_c_7dadm | 41 / 14.32 / 554 | 39 / 13.06 / 373 | claim endpoint |
| do_mgl_mean | 28 / 10.27 / 264 | 23 / 9.05 / 204 | claim endpoint (close to the floor) |
| do_mgl_min | 28 / 10.27 / 264 | 23 / 9.05 / 204 | claim endpoint (close to the floor) |
| heatwave RMSE, temp_c_mean | 41 / 14.32 / 554 | 39 / 13.06 / 373 | claim endpoint (upper bound) |
| heatwave RMSE, temp_c_7dadm | 41 / 14.32 / 554 | 39 / 13.06 / 373 | claim endpoint (upper bound) |

All 564 test-role sites: G 42, G_eff 14.08 (the amendment's 42 / 14.1).

**N2** (track-N test-role stations, 5,046). "With the variable" = any eligibility row of the variable. "Expected" =
at least 8 sample days of the variable in the role table's `test` block (WY2024–2025), used as a sign that the station
is still sampled.

| Endpoint | With the variable: G / G_eff / stations | Expected: G / G_eff / stations | Metadata result |
|---|---|---|---|
| T (hour-resolved) | 38 / 7.94 / 4,824 | 38 / 7.55 / 3,014 | **below the G_eff floor → descriptive, p = 1** |
| DO (hour-resolved) | 36 / 7.90 / 4,423 | 36 / 7.70 / 2,724 | **below the G_eff floor → descriptive, p = 1** |

**Result, stated plainly: both N2 endpoints fail G_eff ≥ 8 on metadata.** The number of groups is sufficient (36–38);
the stations are concentrated in a few groups. By the stamped rule (Q5, Q6, §2.2) the floor is never lowered, the
endpoints stay in the N2 family with p = 1, and N2 is reported as descriptive. The realised cell is checked again
inside the look. For the lead to decide: gate G-D1b says "N2: both endpoints"; I read it as still applying as a
go/no-go on the validation cell (it is not a claim), but the wording of an N2 result changes to "descriptive".

Limits of the metadata check:
- `wq_end` is one date per site, not per parameter. A site may have stopped one parameter earlier.
- 7-DADMax needs a daily maximum; heatwave endpoints need at least 10 window days. Neither is known from metadata.
  The counts for these endpoints are upper bounds.
- T-B DO endpoints have G_eff 9.05 on metadata. A few sites without WY2026 data can put the realised cell below 8.
- Sites that start in WY2026 are not counted (they are in no role).

Inputs (sha256): `sonde_split.json` `fd4bb14f…e06a80`; `sites.parquet` `0e280071…fd3a44`; track-N role table
`d4ee6dd2…f697d`; track-N `eligibility.parquet` `5fc2a3ee…f05aa4`; `stations.parquet` `2b8d3de2…d2ea21`.

### 4. (d) Joint look (Q7) and the lever models

- **Deviation recorded.** The v1 protocol planned a separate `M6/test_b` look for the v1 models. Under the stamped
  amendment (§9.2) and rulings Q7 there is **one joint look** after 2027-06-30: the v1 models and the arch-v2 claim
  model are frozen together. The v1 models are analysed exactly as frozen in `hydromet_protocol.md` (same models,
  Holm family, comparators, every-seed rule) and are reported as secondary with no new label. The arch-v2 families
  are additional. There is no earlier, separate v1 `test_b` freeze.
- **Lever models are SECONDARY** (lead relay 15:00 EST). No lever model is or will be a claim candidate (lever
  protocol sha256 `9848790ae242f8f6c5dfbc8e2e91a6270c1c5392e663e5054ff429be32fd3bd1`, snapshot row `71bdf660366f`,
  2026-11-10T19:57:20Z). Every lever configuration with 3 seeds at the joint freeze is co-scored by the same code
  and rows. The necessary condition stands: the claim model's point estimate must be better than that of every v1
  and lever model.
- The co-scoring of lever models is not written yet. It is done at the joint freeze on the lead's order.

### 5. (e) Lever inner rows and declarations

- Lever inner rows in the registry (`M6SOTA/inner_v1`), counted by experiment name only, values not read:
  **16** at 2026-11-11T00:06:02Z (19:06 EST on 2026-11-10) (the time `pins.json` was written). At 14:58 EST the lever engineer reported
  2 (`cc4ae2da6f60`, `9772f206ad93`, both C2a seed 0).
- Lever engineer's declaration (relayed by the lead): "I have read lever inner numbers today (C2a s0 scored; C1a/C1b
  log lines)".
- **My declaration:** I have read no lever inner number, before or after the v2 configs were pinned. I have not
  opened a lever run directory, a lever log or the value of an `M6SOTA/inner_v1` row.
- What I did see, for completeness: train-only smoke of my own arms on a small subset (grid point 1 of each arm,
  rule SMOKE-J). The neural smoke logs print the train-only criterion of the smoke subset per epoch. These numbers
  were not tabulated, not compared between arms and not used for any setting. No arch-v2 inner number exists.

### 6. (f) Corrections of the amendment text (L5)

- "[194 → …]" in §6.1 and §6.2 reads "[191 → …]". Statics = 188 of the frozen `ealstm_ws` reference + 3 NHDPlus VAA
  = **191**; dynamic inputs = 26 + 4 solar = **30**. Non-smoke neural runs assert 30 / 191.
- "39 RiverATLAS statics" in §3 reads "40". The T-E static set is `ea_data.COMMON_STATIC`: lat, lon and 40
  RiverATLAS attributes = 42 columns (`schema_variant.yaml`, status on hold).
- Amendment §5 gives R-TD "hidden 256". This is replaced by L11 below (hidden 100).

### 7. Lead ruling L11, verbatim

Received 2026-11-10T20:11:06Z (15:11 EST). The lead's note of 18:26 EST: the time "15:15 EST" written in the ruling
was approximate, the message was sent about 15:10 EST; the binding time is the stamp of this entry.

> Lead ruling on the R-TD recipe (15:15 EST, 2026-11-10): neither A alone nor B alone — BOTH published recipes are run as comparators. Thank you for flagging that A was in your own favour; that is the right call to escalate.
>
> Reason: Willard et al. 2024 does give hidden sizes and dropouts, so "where that paper gives none" does not strictly apply, and a 100-unit one-layer net alone would be a weaker comparator than the stamped text points at. A larger 4-layer net alone could also be the weaker one on our row count. I cannot know which is stronger without a validation number, and no comparator choice may depend on one. So the bar is raised, not chosen. This amends rulings §2.2 "No other value is run / one configuration" in the conservative direction only. Record it verbatim as lead ruling **L11** in entry 1 of `hydromet_arch_v2_deviations.md` (the stamped rulings file is not edited); I stamp it with entry 1.
>
> **L11 (binding).**
> 1. **R-TD** (the form described in amendment §5; unchanged name): one LSTM layer, hidden 100, dropout 0.5 — Rahmani, Lawson et al. 2021 (ERL 16 024025) Supplementary Table S2, and Rahmani, Shen et al. 2021 (Hydrol. Process. 35 e14400). Cite page and table in entry 1.
> 2. **R-TD-W** (new comparator, not a candidate): the configuration listed first in Willard et al. 2024 Table S6 — hidden size, number of layers and dropout from that row (as you read them: 570 / 4 / 2.2e-5), nothing else. The row is fixed now, before any fit; it is not chosen among the five on any number. Before `rtd.yaml`/`rtd_w.yaml` is pinned, the three values are checked visually against the arXiv PDF (not the flattened HTML) and the check is recorded in entry 1 with page and table. If the PDF shows different values for the first row, the PDF values are used and the difference is recorded. Whether Table S6 is rank-ordered is stated in entry 1 as read; the rule "first row listed" holds either way.
> 3. Everything else is identical for both recipes and is that of the amendment (§5 and §7): 365-day windows, inputs, heads, auxiliary targets, observation operator, label pool, AdamW with the common recipe (lr, weight decay, batch, steps, epochs, patience, clipping), inner rows, 3 seeds, grab share 0.5, both label forms (with grab rows and the no-grab published form). Willard's sequence length, batch size, learning rate and weight decay are NOT taken; say so in entry 1. Dropout in the multi-layer recipe is applied between LSTM layers; any further unstated detail is recorded in entry 1 before the first fit.
> 4. **Wherever the amendment or the rulings name R-TD as a comparator, both recipes are meant**: every IUT comparator set, every gate (the "≥ 0 on 3 of 4 endpoints" go/no-go applies against R-TD and against R-TD-W), every table, T-E, and the no-grab variant rule. The claim model must clear both.
> 5. **Stacks.** D3's member list is unchanged: its R-TD member is the one-layer R-TD of item 1. The mandatory control {R-TD, G1, G2} is unchanged. A second references-only stack {R-TD, R-TD-W, G1, G2} is also built by the same code and is in the comparator set whenever D3 is the claim model.
> 6. **Counting.** R-TD-W is a comparator and is counted outside the cap of 12, as one fixed configuration; no candidate slot is added or freed. Labels state: "R-TD was run in two published configurations (Rahmani 2021; Willard 2024, first row of Table S6); neither was tuned here."
> 7. No other R-TD value is run. Neither recipe is changed after its first fit. If an R-TD-W job cannot finish inside the 2 h job limit it continues with `--resume`; it is never shrunk. If it does not fit in GPU memory at batch 256, stop and report to me before changing anything.
> 8. R-TD and R-TD-W fits follow L8 (references first, with parity). Both gate on entry 1 (or a later stamped entry) like the R-TD transcription did.
>
> Noted for entry 1, no action from me: Raymond 2012 eq. 1 stays NOT VERIFIED and is used by nothing released (DO stage only); the Brutsaert 1975 secondary citation is acceptable if labelled as via Crawford and Duchon eq. 16.
>
> Continue with constants, pins code, G/G_eff and drivers; send me the entry-1 path and sha256 when ready.

**7.1 Transcription record (L11 items 1–3).**

- **R-TD** (`rtd.yaml`): hidden 100, one LSTM layer, dropout 0.5.
  - Rahmani, Lawson, Ouyang, Appling, Oliver & Shen 2021, Environ. Res. Lett. 16 024025, Supplementary Table S2
    (supplement `erlabd501supp1.pdf`, PDF p. 6 of 7), row "Final value": epochs 2000 / hidden 100 / rho 365 /
    batch 59 / dropout 0.5. Main text Sect. 3.3: "100 hidden units".
  - Rahmani, Shen, Oliver, Lawson & Appling 2021, Hydrol. Process. 35(11) e14400, Methods: hidden 100, rho 365,
    2000 epochs, batch = half the sites, dropout 0.5. Read in the **accepted manuscript**
    (`https://par.nsf.gov/servlets/purl/10299543`, PDF p. 9 of 55). The version of record was not read. The optimiser
    is not stated there.
- **R-TD-W** (`rtd_w.yaml`): hidden 570, 4 LSTM layers, dropout 2.216e-05.
  - Willard, Ciulla, Weierbach, Kumar & Varadharajan 2024, arXiv:2410.19865v1, Table S6 "Top 5 Hyperparameter
    Combinations for LSTM", **PDF p. 75**, checked visually on the rendered page on 2026-11-10 (PDF sha256
    `ad51e8d6cd12c5aaaf4679406d8b2a6bcceb35aab54c6a1548a3ded4d5cbc905`).
  - Columns: batch_size | n_hidden | num_layers | weight_decay | dropout. Rows as printed:
    496 | 570 | 4 | 4.128e-06 | 2.216e-05; 236 | 594 | 3 | 4.753e-07 | 0.0138; 521 | 699 | 5 | 2.974e-07 | 0.0883;
    201 | 760 | 3 | 9.684e-06 | 0.0518; 489 | 764 | 5 | 2.005e-04 | 0.0145.
  - The PDF shows the same values as the HTML reading. The first row is used: **570 / 4 / 2.216e-05** (the ruling's
    "2.2e-5" with the digits as printed).
  - **Rank order: not stated.** The caption says only "Top 5". The rows are in ascending order of n_hidden, so the
    table is probably sorted by hidden size and not by score. The rule "first row listed" is applied as ruled.
- **Not taken from Willard et al.** (their Sect. 3.2.3 and Table S6): sequence length 200 d, batch size 496, learning
  rate 0.001, weight decay 4.128e-06, patience 300 epochs. **Not taken from Rahmani et al.:** 2000 epochs, batch 59 /
  half the sites. Both recipes use the amendment's common recipe (`common.yaml`).
- Unstated details, fixed here before the first fit:
  - R-TD-W: dropout acts between the LSTM layers only (`torch.nn.LSTM(dropout=…)`), not on the last layer's output.
  - R-TD (one layer): dropout 0.5 acts on the LSTM output before the heads. The dropout placement of the authors'
    `hydroDL` code (inside the recurrent cell) is not reproduced.
  - Both: statics concatenated to the inputs at every step; independent heads for the daily targets; amplitude and
    phase heads feed the observation operator for grab and hourly rows only; `static_noise: 0.5` and
    `attr_dropout: 0.0`; the published form has `grab_share: 0` and no grab row.
- **Smoke (train-only, subset; SMOKE-J):** R-TD 0.069 s/step, 1.4 GB allocated, 129,244 parameters. R-TD-W
  0.661 s/step, 6.85 GB allocated (7.43 GB reserved), 9,619,364 parameters: it fits at batch 256. One epoch is about
  132 s of steps plus scoring; a full R-TD-W fit can pass the 2 h job limit and then continues with `--resume`
  (L11.7). It is not shrunk.

### 8. Guard, pin changes, releases

**8.1 Guard (L10).** Every non-smoke entry point (neural, GBM, P, stack, inner evaluation) calls
`gso_mt.runner.assert_released`, which requires: (i) `assert_stamped`; (ii) a lead-written
`M6-hydromet` `hydromet_arch_v2/prereg_snapshot` row that carries the amendment sha256 unchanged **and** the current
sha256 of this file, with this file read-only; rows written by a script whose name contains `sota_hydromet_v2` are
never accepted as a stamp; (iii) `verify_pins`; (iv) the sha256 of `pins.json` appears in the stamped text of this
file (it does: §2.1). Tests: `tests/test_hydromet_sota_v2_guard.py`.

**8.2 Later change of a pinned file — proposed route, for the lead to accept or reject.** `pins.json` is written
once. Without a route, the D2 entry (which may change `d2.yaml`) or an edit of `sites.py` by the lever engineer would
block every arch-v2 entry point for good. The code therefore accepts a pinned **code or config** file (label starting
with `sentinel/`, `scripts/` or `configs/`) whose sha256 differs from its pin **only if** this file, in the state the
lead has stamped, contains the exact line `PIN CHANGE: <label> sha256 <new sha256>`. Values pinned by content use the
label `configs/hydromet_sota/v2/pins.json#values`. Data tables, the split, the role tables and the pool fingerprint
have **no** change route. Every such line is a counted change under rulings §2.3 ("needs a stamped deviation") and is
listed in the run record (`changed_under_stamp`). If the lead rejects the route, I remove it before the first fit
(`data.py` is pinned, so that removal is itself the first use of a new pins file).

**8.3 D2.** `assert_arm_released` refuses every non-smoke D2 run until this file, as stamped, contains the line
`D2 RELEASED: sentinel/hydromet_sota/thermox/nets.py sha256 <sha256>`. That line belongs to the D2 entry (L4). D2's
torch code goes into the new file `thermox/nets.py`; the pinned `thermox/physics.py` is not edited.

### 9. Further details that the amendment and the rulings leave to the code (fixed before any fit)

1. **Cube reader.** The lever loader reads the daily site tables through the name
   `sentinel.models.hydromet.data.load_cube` (frozen code), which reads a site table whole and then re-indexes. To
   apply the date filter inside the file scan (rulings §2.3) without editing a frozen or lever **file**, the v2
   loader replaces that module attribute by its own `scan_cube` in memory for the duration of that one call and
   restores it afterwards. No file changes and the frozen code hash is unchanged, but it is a run-time substitution
   of a frozen routine and I state it as such. Tests: `scan_cube` equals the frozen reader on the train block and
   never materialises a later row; the name is replaced for one call only. Alternative, if the lead prefers: the
   lever engineer adds a `cube_loader=` parameter to the lever loader.
2. **P (physics-family reference).** One label form (P reads no grab row) and no seeds (deterministic). Member per
   primary endpoint = lowest standardised inner-sonde MSE among the site-cell and basin-mean members (ties: the
   earlier). Hour-resolved rows: per variable the member with the lowest term of J_grab; P's daily mean is its
   hour-resolved value ("daily-mean baseline"). The every-seed rule compares each claim-model seed with this one
   model.
3. **GBM selection** as in rulings §2.2; the hour-resolved model per variable is the grid point with the lowest term
   of J_grab (30-day station cap). Choices go to the registry (`M6V2/decisions_v1`) before any validation number.
4. **Stacks** (`stack.yaml`): weights per endpoint on the simplex, least squares on the members' 3-seed-mean
   early-stopped inner predictions; exact active-set solver. Hour-resolved endpoints use the J_grab row weights. In
   the no-grab label form the hour-resolved endpoints take the daily-mean weights. A member that does not exist is
   left out and reported (this can only be D2). A member is never averaged over fewer seeds than it has. An endpoint
   with fewer than 200 common inner rows is not stacked. The seed-k stack applies the one weight set to the seed-k
   refits. The cross-fit leaves one inner basin group out (one fold per inner group of the pinned pool).
5. **D2 grab share** 0.5 at every grid point; D2's physical parameters are in code (`thermox/physics.py`), not in
   YAML. Both are part of the D2 entry.
6. **G-D1a** is the plain comparison `relative reduction ≥ 0.03` on the 3-seed means of J_sonde in floating point.
   No tolerance is added.
7. **Registry experiments of this round:** `M6V2/inner_v1` (inner numbers), `M6V2/decisions_v1` (selections, gate
   outcomes, `variant_of`), `M6V2/pins_v1` (the pin record). None of them is a stamp. Smoke rows are refused by the
   inner-result logger.
8. **Not written yet:** gate G-DO; the validation-cell scoring script (never run without the lead); the D2 nets
   (`thermox/nets.py`) and the D2 kill-rule smoke; the co-scoring of lever models.

### 10. Tests and state at the time of writing

- `tests/test_hydromet_sota_v2_*.py` and `tests/test_reserved_loaders.py`: 105 collected, 104 passed, 1 skipped (the skipped test waits for `thermox/nets.py`), 2026-11-10 19:08 EST, with `pins.json` in place.
- Frozen M6 scoring code: `scoring_code_sha256()` = `5bd7d3292a29aa9beb46cd1da5e480ca58b3856eeb909dd7fd43b0e3561fd60b` (unchanged).
- No non-smoke entry point has been run. No validation-, test-block or England number exists for any arch-v2 model.

### 11. For the lead to decide with this entry

1. N2: both endpoints are below the G_eff floor on metadata (§3). Confirm "descriptive, p = 1", and whether gate
   G-D1b still requires both N2 endpoints on the validation cell.
2. The `PIN CHANGE` route (§8.2): accept or reject.
3. The `scan_cube` substitution (§9.1): accept, or ask the lever engineer for a parameter.
4. Whether driver, trainer, net and stack code must also be pinned by file (§2.1, last-but-one point).

---

## Entry 2 — 2026-11-10, 20:57 EST

Written by the M6 architecture-v2 engineer (AI-assisted). Status: **draft for the lead; not appended, not stamped**.
This text lives in `docs/preregistration/hydromet_arch_v2_entry2_draft.md` until the lead has had it reviewed, appends
it to this file byte for byte and writes the new stamp row (entry-1 lead rulings §4). The engineer does not touch
this file.

Files this entry refers to and does not change: the amendment (sha256
`a65e6eb578f5bebe001dada100cd8ea49f2383b80987cd3927014f759696e656`); the lead rulings (sha256
`b144974a96c2140c933ccbe1e8d3247d9a1ffa0ad6663ee958237e33eb4179b0`); this file with entry 1 only (sha256
`65a1599aa604924aeb2dab5af841760983027c609f3454f24dccb9e40d02b048`, lead stamp row `e956ed69fd42`); the entry-1 lead
rulings `docs/preregistration/hydromet_arch_v2_entry1_lead_rulings.md` (sha256
`0c20e00354fa29b16c2f7798e335bf10203951a4e635b5ed02aada08f483fe9e`); `configs/hydromet_sota/v2/pins.json` (sha256
`84958df5acf2e468a8ec926a5f59d779901f50a72375188b63723c71bff1c5d9`, 38 files, row `4a3779d5f227`).

**What this entry asks for when stamped.**
1. The D2 entry of rulings L4 for the **temperature stage** of D2 ThermOx-T (§1). The line of §9 removes the code
   refusal of non-smoke D2 runs. It does not start anything: the first D2 grid run still waits for the lead's word
   (lead message of 2026-11-10: "Still not released: … the D2 grid"), and D2's no-grab variant waits for the outcome
   of gate G-D1a in the registry (rulings Q2).
2. A ruling on the line format for a later change of a code-pinned file (§4), on the rule for combining runs (§4.3)
   and on `gso_mt/synthetic.py` (§4.4).
3. The corrections of entry 1 §8.1, §9.5, §9.8 and §10 (§2).

**Not asked for and not released by this entry:** any validation-, test-block or England number; the DO stage of D2
and gate G-DO; track T-E (own entries, L4); any Powell-derived row or prior; Tier 2; a freeze or a look.

**This entry contains no `PIN CHANGE` line and no `CODE PIN CHANGE` line.** Every file of `pins.json` and every file
of the code-pin record has its recorded sha256. The only machine-read line of this entry is the `D2 RELEASED` line of
§9.

### 1. D2 ThermOx-T, temperature stage (rulings L4, L6)

**1.1 Files.**

| File | sha256 | Pinned by |
|---|---|---|
| `sentinel/hydromet_sota/thermox/nets.py` (the network) | `5e554c3129fba9edefa22b6e5d7cfda7bae6780a8329d675d23fe2f3c33785d5` | code-pin record (§3) |
| `sentinel/hydromet_sota/thermox/physics.py` (energy balance) | `50126467d85823a56c49d54edb0ffff77aca58c7a724a70d6b04d79b26648692` | `pins.json`, unchanged |
| `sentinel/hydromet_sota/gso_mt/constants.py` (every physical number) | `fc668307b97a5299373d47bf3649b7255d2a1d6e0d5bdd127e6089f7eb4712a7` | `pins.json`, unchanged |
| `configs/hydromet_sota/v2/d2.yaml` | `11690637125659aaed5a373df503eef764d2f1c21a896cc7da5da86925982d2e` | `pins.json`, unchanged |

`thermox/nets.py` has not changed since the kill-rule measurement of §1.6 (the record holds the same sha256), so
the measurement is not repeated (entry-1 lead rulings, F7). The trainer, the loss, the criterion and the stack code
are those of D1 (`gso_mt/trainer.py`, `criterion.py`, `nets.py`; hashes in §3).

**1.2 What the network computes** (amendment §6.2; details in the module docstring of `thermox/nets.py`).
1. Static MLP [191 → 128 → 64 → 32], input noise σ = 0.5 in training, → 13 bounded static parameters (§1.4). The
   last layer starts near zero with its bias at the prior median of each parameter.
2. GRU (hidden 64) on the 30 dynamic inputs and the static embedding → daily latents: log discharge (standardised;
   supervised by the auxiliary discharge label with weight λ_Q), snowmelt share m ∈ [0, 1), groundwater modifier
   ∈ [0.5, 2], residual r ∈ [−c, c] °C with c = `residual_cap` of the grid point (0 or 1 °C).
3. Daily physics over the whole 365-day window: equilibrium temperature Te and exchange coefficient K from the
   surface energy balance (4 Newton steps, Te clamped to [−5, 45] °C) with seasonal shade and wind sheltering, for
   the site cell and for the upstream-basin forcings; source mixing T* = Σ w_i T_i over atmosphere, groundwater
   (exponential kernel of air temperature plus an offset), reservoir (exponential kernel of Te) and upstream (upstream
   Te lagged by a travel time), then melt water at 0 °C, T* ← (1 − m) T*, T* not below 0 °C; exact exponential
   integrator with k = s_K · K · 86 400 / (ρ c_p D) per day and depth D = D_ref (Q/Q̄)^b.
4. Diel sub-model on the decoded days: hourly anomaly of the equilibrium temperature from the short-wave anomaly and
   the air-temperature anomaly, linearised around the daily state, integrated over 2 periodic cycles × 24 steps; the
   second cycle with its mean removed is the 24-point curve. Daily maximum, minimum, 7-DADMax and the grab operator
   come from the curve through the routines D1 uses.
5. **DO.** The DO mean and DO diel curve are plain statistical heads on the same GRU features. There is no oxygen
   mass balance, no gas exchange and no K600 in this stage. D2 as released here is a physics model of temperature
   only; any text that describes it says so. The DO stage keeps its own entry (L4) and gate G-DO is not written.
6. **No Powell-derived prior** (rulings §2.3). `powell_prior: false` in `d2.yaml`; `make_net` raises on `true`.

**1.3 Constants of the energy balance.** D2 calls `thermox.physics.surface_drivers`, `equilibrium_temperature`,
`heat_flux` and `pressure_kpa` (the frozen pressure routine, re-exported). It holds no second copy of a formula: the
sensitivity ∂H/∂Ta of the diel sub-model is a central difference of `heat_flux`. Every number comes from
`gso_mt/constants.py`; sources and status words are those of entry 1 §1 and are not repeated with new claims.

| Constant (name in `thermox/physics.py`) | Value | Status in entry 1 §1 |
|---|---|---|
| Stefan–Boltzmann σ (`SIGMA`) | 5.670374419·10⁻⁸ W m⁻² K⁻⁴ | verified |
| Emissivity of water (`EMIS_WATER`) | 0.97 | verified |
| Albedo of open water (`ALBEDO_WATER`) | 0.08 | verified |
| Penman wind function (`WIND_FN_A`, `WIND_FN_B`) | 74.4213 W m⁻² kPa⁻¹ (= 6.43 MJ m⁻² d⁻¹ kPa⁻¹ ÷ 86 400 s), 0.536 per m s⁻¹ of 2 m wind | verified |
| Saturation vapour pressure, slope, psychrometric coefficient, ε, wind profile 10 m → 2 m | as entry 1 §1 | verified |
| Clear-sky emissivity 1.24 (e/T)^(1/7); cloud fraction and all-sky emissivity | as entry 1 §1 | secondary (Brutsaert 1975 not read); verified |
| 1 atm (`KPA_PER_ATM`), seconds per day | 101.325 kPa, 86 400 | definition |
| ρ·c_p of water (`RHO_CP`) | 4.184·10⁶ J m⁻³ K⁻¹ | **nominal, no page checked** |
| Equilibrium temperature and exchange coefficient (Edinger et al. 1968) | formula | **secondary** (abstract only) |

Two limits stay as entry 1 states them and now concern a released arm:
- ρ·c_p is a rounded textbook value with no page checked. It enters D2 only in the relaxation rate
  k = s_K · K · 86 400 / (ρ c_p D), where the scale s_K ∈ [0.3, 3] and the depth D are learned per reach. A relative
  error of ρ·c_p therefore shifts those two learned parameters and not the fitted temperature. Consequence: the
  learned depth and exchange scale of D2 are **not** reported as physical estimates.
- The equilibrium-temperature concept is cited from a paper of which only the abstract was read. D2 builds it from
  the verified terms above by Newton iteration on `heat_flux`; no number is taken from that paper.

**1.4 Implementation constants** (no literature source; fixed before any D2 fit; all in `thermox/nets.py`, none in
YAML except where stated). Bounded static parameters, `PARAMS`:

| Parameter | Lower | Upper | Prior median | Scale |
|---|---|---|---|---|
| `depth_ref_m` (depth at the window's geometric-mean discharge) | 0.05 | 5.0 | 0.5 | log |
| `depth_exp` (b in D = D_ref (Q/Q̄)^b) | 0.0 | 0.6 | 0.3 | linear |
| `shade_max` | 0.0 | 0.95 | 0.3 | linear |
| `leaf_on_doy` | 60 | 180 | 120 | linear |
| `leaf_off_doy` | 240 | 330 | 290 | linear |
| `wind_shelter` | 0.05 | 1.0 | 0.6 | linear |
| `gw_odds` (groundwater weight, odds against the atmospheric term) | 0.0 | 2.0 | 0.10 | linear |
| `gw_tau_d` | 10 | 365 | 90 | log |
| `gw_offset_c` | −3.0 | 5.0 | 1.0 | linear |
| `res_odds` (reservoir weight) | 0.0 | 2.0 | 0.02 | linear |
| `res_tau_d` | 5 | 120 | 30 | log |
| `up_odds` (upstream weight) | 0.0 | 2.0 | 0.20 | linear |
| `exchange_scale` (s_K) | 0.3 | 3.0 | 1.0 | log |

Other constants of the module: `LEAF_OFF_FRACTION` 0.5 (shade without leaves as a fraction of the maximum);
`LEAF_WIDTH_D` 10 d (logistic leaf-on and leaf-off transitions); `AIR_PEAK_HOUR` 15 h local solar time;
`TRAVEL_SPEED_KM_D` 43.2 km d⁻¹ (0.5 m s⁻¹; travel time of the upstream term = √(watershed area) ÷ speed);
`MAX_LAG_D` 5 d; `DEFAULT_LAG_D` 1 d (watershed-area input absent); `GW_MOD_LOG_RANGE` ln 2 (groundwater modifier
in [0.5, 2]); `Q_EXP_CLAMP` 3.0 (|ln(Q/Q̄)| in the depth relation); `DTA` 0.5 K (half-width of the central
difference); a 365-day calendar for the leaf dates. From `thermox/physics.py` (pinned): `TE_RANGE` (−5, 45) °C,
`N_NEWTON` 4, `PRIOR` {shade 0.3, wind sheltering 0.6}. The prior medians of shade and wind sheltering equal those of
the G2 equilibrium-temperature input (`gbm.yaml` `te_prior`); `make_net` raises if `d2.yaml` gives other values or
another `te_range`.

None of these numbers was chosen with a validation-, test-block or England value, and none was tuned on inner rows:
they were written before any D2 fit other than the train-only smoke of §1.6, whose J is not recorded in this file
and was not used to set anything. A later change to any of them is a change of `thermox/nets.py` (a counted
configuration, §4).

**1.5 Config** (`d2.yaml`, pinned, unchanged since `pins.json`).
- Grab share **0.5** at every grid point (not stated in the amendment; fixed before any fit, as R-TD's; never tuned).
- Net: `static_hidden [128, 64]`, `static_emb 32`, `static_noise 0.5`, `gru_hidden 64`, `n_newton 4`,
  `te_range [-5, 45]`, diel `{enabled, cycles 2, steps 24, days: rule}`, `mixing full`, `warmup_epochs 3` (residual
  held at 0), `powell_prior false`, `prior {shade 0.3, wind_shelter 0.6}`.
- Grid at seed 0: g1 `{residual_cap 0.0, lambda_q 1.0}` (always reported), g2 `{1.0, 1.0}`, g3 `{1.0, 0.3}`.
- Ablations on the selected point: `abl_nodiel`, `abl_nomix` (atmosphere only). Label-set variant `nograb` (closed
  list, Q1; not counted).
- Counted configurations of D2: 5. `do_stage: {enabled: false}`.
- Training settings are those of `common.yaml` shared with D1 (window 365, batch 256, 200 steps per epoch, at most
  60 epochs, patience 6). Non-smoke runs assert 30 dynamic and 191 static inputs (L5).

**1.6 Kill-rule measurement** (amendment §8; rulings L6; entry-1 lead rulings F7). Record
`sota_v2/d2/kill_rule.json`; registry row `afc1fbaebe0d` (`M6V2/decisions_v1`, metric `d2_kill_rule_s_per_step`,
written 2026-11-11T00:41:38Z, before the entry-1 stamp; it stands as a train-only timing record and releases
nothing).

| Item | Value |
|---|---|
| Run | train-only smoke `d2_g1_s0` (grid point g1), diel sub-model on every loss day, GPU 0 |
| Step time | median 0.1484 s per step (epochs: 0.1609, 0.1484) against the limit of 0.5 s |
| GPU memory | 1767.8 MB allocated at most, 2712.0 MB reserved at most |
| Size | 61 973 parameters; batch 256; window 365; 2 epochs; 50 train-role locations (the log reports 20 dense and 20 grab fit locations) |
| Decision | `all_days` — step 2 (June–September only) was not needed and was not run |
| `nets_sha256` in the record | `5e554c3129fba9edefa22b6e5d7cfda7bae6780a8329d675d23fe2f3c33785d5` (= §1.1) |

Stated as they are:
- The smoke run was made **before** `pins.json` existed (its record holds no pin hash) and with the smoke loader
  call that leaves out the lever pool's new USGS fit sites. It therefore had **183 static inputs, not 191**. The
  released network has 8 × 128 = 1024 more weights in the first layer of the static MLP (62 997 parameters). I did
  not re-measure the step time with 191 inputs. The static MLP runs once per sequence and the margin to the limit is
  a factor 3.4; I expect no change of the decision but this is an expectation, not a measurement (§8 item 4).
- The smoke run raises on a non-finite loss and on a non-finite gradient norm at every step (`assert_finite`); it
  did not raise.
- The driver reads the decision from the record for every non-smoke D2 run and refuses to run if the record was
  measured on another state of `thermox/nets.py`.
- A second smoke directory exists (`smoke/d2_g2_s0`: grid point g2 on the **synthetic** pool of 50 locations, a code
  check of the residual head; it read no real row). Neither smoke run is an inner row; no number of either is in
  the registry other than the timing row.

### 2. Corrections of entry 1 (entry-1 lead rulings, F2). Entry 1 is not edited; these paragraphs replace the named text.

**2.1 Entry 1 §9.8 now reads:** *Not written yet:* gate G-DO and the DO stage of D2; the validation-cell scoring
script (never run without the lead); the co-scoring of lever models. *Written since entry 1:* the D2 network
(`thermox/nets.py`, 19:12–19:39 EST) and the D2 kill-rule smoke (§1.6).

**2.2 Entry 1 §10 now reads:**
- Entry 1 was written with 105 tests collected (104 passed, 1 skipped, 19:08 EST). The lead ran 125 tests, all
  passed, at 19:51–19:52 EST before the stamp. After the batch of §3: `tests/test_hydromet_sota_v2_*.py` and
  `tests/test_reserved_loaders.py`, **134 passed, 0 failed, 0 skipped**, 2026-11-10 20:40–20:42 EST, CPU, with
  `pins.json` and the code-pin record in place and the real registry.
- Frozen M6 scoring code: `scoring_code_sha256()` = `5bd7d3292a29aa9beb46cd1da5e480ca58b3856eeb909dd7fd43b0e3561fd60b`
  (unchanged).
- Non-smoke entry points have run since 2026-11-10 20:44:36 EST, references only (§6). No validation-, test-block
  or England number exists for any arch-v2 model.

**2.3 Entry 1 §8.1 (guard) is superseded by the code of §3.** `assert_released` now requires five conditions:
(i) `assert_stamped`; (ii) a lead row — workstream `M6-hydromet`, experiment **exactly**
`hydromet_arch_v2/prereg_snapshot`, `extra.written_by == "lead"`, written by a script whose name does not contain
`sota_hydromet_v2` — that carries the amendment sha256 unchanged and the current sha256 of this file, with this file
read-only (the last such row is the one recorded); (iii) `verify_pins`; (iv) the sha256 of `pins.json` in the stamped
text of this file; (v) `verify_code_pins` (§3). The marker `written_by` is not proof of authorship; the control of
record is the lead's list of stamp-row ids (entry-1 lead rulings, F1), and every non-smoke run record stores the id.

**2.4 Entry 1 §9.5 is made exact:** D2's physical constants are in `gso_mt/constants.py` and `thermox/physics.py`;
its bounded parameters and implementation constants are in `thermox/nets.py` (§1.4). `d2.yaml` repeats `n_newton`,
`te_range` and the two prior medians; the code raises if `te_range` or the prior medians differ from
`thermox/physics.py`.

### 3. Code-pin record and the batch of edits (entry-1 lead rulings §3 steps 1 and 2; decision 4)

**3.1 Record.** `docs/preregistration/hydromet_arch_v2_code_pins.json`, read-only (0444), written once at
2026-11-11T01:40:12Z, sha256 **`574307a10dd417c03997890bf4022f6ac346be01de6e2a906acbfc1e350c0182`**, 18 files;
registry row `7744d6502add` (`M6V2/pins_v1`, model `code_pins`, metric `n_code_pinned_files`; the existing pin row
`4a3779d5f227` has metric `n_pinned_files`). The hashes were sent to the lead at about 20:42 EST, before any
fit was launched (first launch 20:44:36 EST). The lead re-hashed the record and its 18 files at 20:57 EST (hash check
only; the check of the batch against the entry-1 lead rulings §2 is a separate step).

**3.2 Files of the record.** "Batch" = edited in the one batch of step 1 (after the entry-1 stamp, before the
record); the other files are as they were at the entry-1 stamp.

| File | sha256 | Batch |
|---|---|---|
| `sentinel/hydromet_sota/gso_mt/__init__.py` | `a5eca79f9ea0a2685afcfb13f6eb999af8fbd3d80cd78f48e269b1516d88d7cb` | no |
| `sentinel/hydromet_sota/gso_mt/criterion.py` | `f5e3d1fd6124c739fb63e8be6233dc4e35e370e7390f2cace5dfc52995c15a74` | no |
| `sentinel/hydromet_sota/gso_mt/gates.py` | `80931f9c9f7a7a105eb8ed91864826f146ba241357af36ddefa575934bb4a0b3` | no |
| `sentinel/hydromet_sota/gso_mt/gbm_ref.py` | `fe6ab323b27d1949f70c35097150bb420cae4f0d4d6c50c8684a347acf2b7e9a` | no |
| `sentinel/hydromet_sota/gso_mt/nets.py` | `2978a534829cdb6e65078c9f8f3cdc4f53c17feaf67cee2eabbe3d541cf1e599` | no |
| `sentinel/hydromet_sota/gso_mt/runner.py` | `69f16a2ec57cac614c6c4f0c2a0023df9b351bbbb772f4b93d07189f47bdf705` | yes |
| `sentinel/hydromet_sota/gso_mt/trainer.py` | `f7569366d81ec466642d75e9bf65402a3a9096ccb456493b6745866e53f93fab` | no |
| `sentinel/hydromet_sota/stack/__init__.py` | `32aff60c075be3263f87a60a4f1f2b1d17c711e9dc3663787b2c5cdb03703290` | no |
| `sentinel/hydromet_sota/stack/build.py` | `8a6bf15422ac24b16d455f490a29255184774d974c2c7ba0caa0f4b53d83d9ee` | yes |
| `sentinel/hydromet_sota/stack/convex.py` | `baf78635105954a496c7fc1f162f19dee4abdfc150ed25ba3af348dd0007c20a` | no |
| `sentinel/hydromet_sota/thermox/__init__.py` | `1cb0b698e385559b4667a0aebf363b0fcddc534182c2a3ed76f60f100687a6f8` | no |
| `sentinel/hydromet_sota/thermox/nets.py` | `5e554c3129fba9edefa22b6e5d7cfda7bae6780a8329d675d23fe2f3c33785d5` | no |
| `scripts/train/sota_hydromet_v2_gbm.py` | `11dbee4b82bd547902cd9b94bf9ad7b602c18e1373c4386b18929b35142992d7` | yes |
| `scripts/train/sota_hydromet_v2_nn.py` | `ac25f97aae571d1a4ca67d070b801a159bf9b3627d17e25f575bdd8d47ceac99` | yes |
| `scripts/train/sota_hydromet_v2_physics.py` | `8a058f909d8cdfc0571cfeea57df417aaf9cedfe7281a40b46d278e51b9c207e` | yes |
| `scripts/train/sota_hydromet_v2_stack.py` | `6aebbe4e6e23289f1dbb0e1ba1b94fd6b141897188cc384f594156cfa61aa6fe` | yes |
| `scripts/eval/sota_hydromet_v2_inner.py` | `25475442de0593e2e0f6219aeaaa5a799a793403fcac946b2de1f0d9749d4f99` | yes |
| `scripts/data/sota_hydromet_v2_pins.py` | `4b49fa08348238f0a36491ea1dd0a9b90e37ae9fc59023c25f3297b23e333d47` | yes |

Tests edited in the same batch (not code-pinned; hashes stored in the record as information):
`tests/test_hydromet_sota_v2_guard.py` `dc8016fabbbc6c18d1a138c27813319d87306e840369dcfcfef831e7593cfb6f`,
`tests/test_hydromet_sota_v2_stack.py` `41de414f9758a20c301ff3f87a336be52ba2be490a789cc088e5fe9bd62e4ed7`,
`tests/test_hydromet_sota_v2_gso.py` `039e9a2ca8cf4ab9f2e3aa5638f1c515753fbf886adc138e354d9056fb501b1f`.
No pinned file, no config and no lever or frozen file was touched.

**3.3 What the batch changed.**
- **F1.** Stamp rows are accepted only with `extra.written_by == "lead"` and the experiment exactly
  `hydromet_arch_v2/prereg_snapshot` (`gso_mt/runner.py`).
- **F4.** A non-smoke run refuses a `--config` path that is not a pinned file of `configs/hydromet_sota/v2/`
  (`pinned_config_path`; unit test).
- **F6.** The `D2 RELEASED` line is matched as a whole line.
- **F9.** The docstring of the guard states the conditions as they are.
- **Release record (F1; decision 2 condition 3; decision 3; the pin hash in every run record).** Every non-smoke
  run directory holds `release.json` and every non-smoke registry row holds: the amendment and deviations sha256 with
  the ids of the lead rows that released the run, `pins_sha256`, `changed_under_stamp` as `verify_pins` returned it,
  `code_pins_sha256`, `code_changed_under_stamp`, and the name of the reader of the pool. GBM, P and stack runs store
  it as the neural runs do. A run that reads the pool must have read it through
  `load_v2_train(require_pins=True)` (`assert_pool_read`).
- **Code pin (decision 4).** `verify_code_pins` in every non-smoke entry point; the pin script writes the record
  once (`--code-pins`) and passes the entry conditions (i)–(iv) only, since the record cannot verify itself before
  it exists. The inner evaluation (`select`, `gate_d1a`, `table`) and the stacks refuse to combine runs without a
  release record or made under another state (`assert_combinable`, §4.3).
- **Resume.** A run resumed across processes must be in the state of its first job (pin record, pinned files
  changed under a stamp, code pin, code files changed under a stamp); otherwise it is refused and is repeated in a
  new run directory. The deviations sha256 and stamp-row id of each job are listed in `release.json` (`jobs`), so a
  run that spans the stamp of a later entry is visible as such (§7).

### 4. Later change of a code-pinned file — proposed line, for the lead to rule on (decision 4)

**4.1 Line.** The code accepts a code-pinned file whose sha256 differs from the record **only if** this file, in the
state the lead has stamped, contains a whole line of the form `CODE PIN CHANGE: <label> sha256 <new sha256>`
(`<label>` = the repository path as in §3.2; nothing else on the line). One state per label: from the first such
line for a label onward only the sha256 of the **last** line for that label is valid; the recorded hash and every
earlier line are void. This is enforced in code (`stamped_code_states`) and tested. The line is not read as a
`PIN CHANGE` line and the reverse (both readers compare whole lines).

**4.2 Scope.** The code-pin targets are the 18 files of §3.2 plus every file that matches
`sentinel/hydromet_sota/stack/*.py`, `scripts/train/sota_hydromet_v2_*.py` or `scripts/eval/sota_hydromet_v2_*.py`
at run time. A new driver, evaluation script or stack module therefore blocks every non-smoke entry point until a
stamped line names it; this is the only route to add one (for example the validation-cell scoring script, which
does not exist). The entry that carries a line names the file, the new sha256 and each run that is repeated because
of it. Every line is a counted change.

**4.3 Combining runs.** `assert_combinable` requires every combined run directory to hold a release record with
the same `pins_sha256`, the same `changed_under_stamp` and the same `code_pins_sha256` as the combining process.
`code_changed_under_stamp` (the map of `CODE PIN CHANGE` states) is **recorded** for every run and listed in the
audit record of each combination, but it is **not compared**. Reason: a stamped line that changes, say, the stack
script would otherwise void every reference fit although the fit code is unchanged, and the entry that carries the
line already names the runs repeated. If the lead prefers the strict rule (any difference of
`code_changed_under_stamp` refuses the combination), it is one comparison key in `gso_mt/runner.py`, to be made
under the first `CODE PIN CHANGE` line (§8 item 2). Until then no `CODE PIN CHANGE` line exists and the two rules
give the same answer.

**4.4 `gso_mt/synthetic.py` is not code-pinned** (sha256
`b138ea5ca8f63e673a37e66b3295184648dd8f652e7c12f2f578c4e6fbd0daf0`, stored in the record as information). It is
imported only under `--synthetic`, which every driver refuses without `--smoke`; no non-smoke path imports it
(decision 4: "if any non-smoke path imports it"). A static test checks the two import sites.

### 5. `PIN CHANGE` (decision 2)

This entry needs no `PIN CHANGE` line: `d2.yaml` and every other file of `pins.json` equal their pins
(`verify_pins` passes with an empty `changed_under_stamp` in every run record so far). The fix of decision 2
condition 2 (last line of a label wins in `gso_mt/data.py`) is therefore **not** made here; it stays owed to the
first entry that carries a `PIN CHANGE` line, together with the `PIN CHANGE` line for `gso_mt/data.py` itself and
the lead's reading of that diff (condition 5). Until then the route is inert.

### 6. State at the time of writing (2026-11-10 20:57 EST)

- Entry-1 lead rulings §3: steps 1 and 2 done and sent; step 3 running since 20:44:36 EST; steps 4 and 5 wait for
  the lead's confirmation of the code-pin sha256. No D1 fit, selection, gate or stack has been started.
- Running under stamp row `e956ed69fd42`, pin record `84958df5…`, code pin `574307a1…`, both change maps empty:
  R-TD seed 0 (grab form), R-TD-W seed 0 in both label forms, G1 seed 0. Queued behind them: the other R-TD and
  R-TD-W seeds and forms, G2, P, the GBM seeds and no-grab forms. GPUs through the lock helper only, never GPU 2;
  at most 6 CPU threads per job.
- Registry rows of this round at 20:57 EST: 0 `M6V2/inner_v1` (no fit has finished); 1 `M6V2/decisions_v1` (the
  timing row of §1.6); 2 `M6V2/pins_v1` (`4a3779d5f227`, `7744d6502add`). No row of an experiment starting `M6EA`
  or `M6/test_b` was written by this workstream.
- Not written: gate G-DO and the DO stage; the validation-cell scoring script; the co-scoring of lever models.

### 7. Note for the append of this entry

- The guard hashes this file as it is on disk. Between the append and the new stamp row every arch-v2 launch is
  refused. A job that is already running is not affected. A job (or the next 100-minute process of a resumed fit)
  that **starts** in that interval stops at the guard before it reads any data; it writes no registry row and no
  result, and its queue worker stops. I restart such a worker by hand; a word from the lead before the append lets
  me hold the queues instead.
- A fit resumed after the new stamp continues in the same run directory: the pin record, both change maps and the
  code pin are unchanged by this entry, and `release.json` lists the deviations sha256 and stamp-row id of every
  process of the run. Runs made before and after this entry's stamp are combinable under §4.3.
- This entry changes no code. If the lead's review asks for a code change before the stamp, that change needs a
  `CODE PIN CHANGE` line in this entry and the reference fits made on the changed file are named and repeated.

### 8. For the lead to decide with this entry

1. The line format and scope of §4.1 and §4.2.
2. §4.3: keep "recorded, not compared" for `code_changed_under_stamp`, or make it a comparison key.
3. §4.4: `gso_mt/synthetic.py` outside the code pin.
4. §1.6: accept the kill-rule measurement made with 183 static inputs, or have the train-only smoke repeated with
   191 before the first D2 grid run (about 10 minutes on one GPU; both measurements would be reported and the
   record `kill_rule.json` and a second timing row written).
5. §1.3: D2 is released with ρ·c_p as a nominal value and the equilibrium-temperature concept on secondary status,
   with the stated consequence that D2's learned depth and exchange scale are not reported as physical estimates.
6. When the D2 grid may start, relative to gate G-D1a (the line of §9 removes the code refusal only).

### 9. Machine-read line of this entry

D2 RELEASED: sentinel/hydromet_sota/thermox/nets.py sha256 5e554c3129fba9edefa22b6e5d7cfda7bae6780a8329d675d23fe2f3c33785d5

---

## Entry 3 — 2026-11-12, 07:00 EST

Written by the M6 architecture-v2 engineer (AI-assisted). Status: **draft for the lead; not appended, not stamped**.
Small and immediate (lead ruling S-5): it carries the two code-pin change lines that the no-grab stacks and the
rescored table need, with both diffs, the deferral of S-2 with its bounds, and the correction of S-4. Nothing in it
depends on a stack. Everything the lead's files of 2026-11-11 assigned to "entry 2" (the CPU ruling's text, the P
figures, the second worker's figures and the withdrawal of C-2, the B-6 and B-2 test results, the ρ·c_p citation, the
B-4 class list) and the stacks, the rescored table and the former §9 go to **entry 4**, whose draft already exists
(`docs/preregistration/hydromet_arch_v2_entry3_draft.md` is renamed to entry 4 when this entry is stamped).

Entry 2 was appended by the lead byte for byte from its reviewed draft (sha256
`22f463e843edd3962504fbdd011eeff08e1bdbea71ca94cb0d1987f1eb1e8f27`) and stamped with row **`12419170b007`**
(superseding `e956ed69fd42`); this file hashed `65a1599aa604924aeb2dab5af841760983027c609f3454f24dccb9e40d02b048`
before and `ef1807ee0c735e36611a8f5e648c130f51acc8acac92dfac5554e6a68e0edef7` after the append, 0444 throughout.
Entry 2's status paragraph ("draft for the lead; not appended, not stamped") describes the draft's state at drafting
time and is superseded by the act of appending, as the stamp row records — in the same way entry 2 §2 supersedes
named text of entry 1 without editing it. Runs made under row `e956ed69fd42` and under `12419170b007` are the same
state (the deviations sha256 is not a state key; pins `84958df5…` and the code pin `574307a1…` are unchanged).

Files cited and not changed: entry-2 lead rulings `docs/preregistration/hydromet_arch_v2_entry2_lead_rulings.md`
(sha256 `1d4fe733b5be990739f6d196eb303dd6e7a432dd30e6d11a3eab90f2578aff12`, row `129fa226305d`); the batch
confirmation (sha256 `e2914a8d6a361855438c23aef932af3ec58c30741b85e99f3523bb5b6428d60a`, row `68544edc55b5`); the
code-pin record (sha256 `574307a10dd417c03997890bf4022f6ac346be01de6e2a906acbfc1e350c0182`, row `7744d6502add`, never
rewritten); `configs/hydromet_sota/v2/pins.json` (sha256 `84958df5acf2e468a8ec926a5f59d779901f50a72375188b63723c71bff1c5d9`).
The lead's rulings S-1 to S-5 of 2026-11-12 (by message; binding form in the entry-3 rulings file) are applied here.

### 1. Why: two defects in code-pinned files, found on 2026-11-12 when the last released step was first run

- **(a) 06:21:58 EST, `stack_d3`** (label form `nograb`, as gate G-D1a determined): `stack/build.py` `load_member`
  aligns a member's hour-resolved inner predictions (`inst`) to the stack's inner grab set and raises on a size
  mismatch. In the no-grab form the stack's pool is loaded without grab rows (n_grab_inner = 0), while the GBM
  no-grab members (`g1_nograb_s0–2`, `g2_nograb_s0–2`) and P carry `inst` on the 358 inner grab rows (the GBM driver
  scores J_grab in every form, reported only; P has one form). The run stopped before any fit: no artefact, no row.
  The D1 and R-TD no-grab members carry no `inst` and pass. No stack in the no-grab form had been exercised before
  the gate failed; the synthetic smoke ran the grab form.
- **(b) 06:29:24 EST, `table --rescore`**: for `d1_abl_indep_s2` the J_sonde recomputed from the saved inner
  predictions (0.11683) differs from the registered value (0.12479). `gso_mt/trainer.py` keeps `best_state` only on
  an improvement of J above `min_delta` = 1e-4 (lines 271–273) but reports `best_epoch` as the bare `argmin(J)`
  (lines 300–301). In this run epoch 8 improved J by 8e-5 over the saved epoch 2, so the weights of epoch 2 were
  saved (`.pt`, `inner_pred.npz`) while `train_info.json` and the three registry rows report epoch 8's numbers,
  which belong to weights that were never saved. No table was written.

Both were reported to the lead at once with diffs on scratch copies; no pinned file was touched before this entry.

### 2. Code-pin change 1 — `sentinel/hydromet_sota/stack/build.py` (lead ruling S-1, diff read by the lead)

Change: in `load_member`, a member's `inst` is aligned and used only when the stack has an inner grab set
(n_grab_inner > 0); in the no-grab form it is ignored, and the skip is **counted, never silent**: the audit record
that every stack writes (`combined_runs` in `stack_info.json` and `weights.json`) gains `inst_ignored` with the
number and names of the member runs whose `inst` was ignored and the stack's `n_grab_inner`. The grab-form check
(`int(z["n_grab_inner"]) != n_grab_inner` → raise) is untouched.

```diff
--- a/sentinel/hydromet_sota/stack/build.py
+++ b/sentinel/hydromet_sota/stack/build.py
@@ -53,16 +53,23 @@
     if len(done) != len(dirs):
         raise RuntimeError(f"{len(done)} of {len(dirs)} seeds are complete under {Path(dirs[0]).parent}")
     combined = VR.assert_combinable(done, release, what)
-    daily, inst = [], []
+    daily, inst, ignored = [], [], []
     for d in done:
         z = np.load(Path(d) / "inner_pred.npz")
         if int(z["n_inner"]) != n_inner or str(z["date_start"]) != date_start:
             raise RuntimeError(f"{d}: inner predictions are not on the pinned pool's inner rows")
         daily.append(z["daily"].astype("float64"))
         if "inst" in z.files:
-            if int(z["n_grab_inner"]) != n_grab_inner:
-                raise RuntimeError(f"{d}: hour-resolved inner predictions are not on the inner grab set")
-            inst.append(z["inst"].astype("float64"))
+            if n_grab_inner == 0:
+                # no-grab label form: the stack has no inner grab set to align to, so a member's reported-only
+                # hour-resolved predictions (GBM, P) are ignored and the inst endpoints take the daily weights
+                # (stack.yaml inst_weights_nograb; entry 1 §9.4). The skip is counted, never silent (lead ruling S-1).
+                ignored.append(Path(d).name)
+            else:
+                if int(z["n_grab_inner"]) != n_grab_inner:
+                    raise RuntimeError(f"{d}: hour-resolved inner predictions are not on the inner grab set")
+                inst.append(z["inst"].astype("float64"))
+    combined["inst_ignored"] = {"n_runs": len(ignored), "runs": ignored, "n_grab_inner_of_stack": int(n_grab_inner)}
     if inst and len(inst) != len(daily):
         raise RuntimeError(f"{Path(dirs[0]).parent}: some seeds lack hour-resolved inner predictions")
     return {"daily": np.mean(daily, axis=0), "inst": np.mean(inst, axis=0) if inst else None, "n_seeds": len(done),
```

Evidence on the real members (patched copy, nothing written): no-grab form, `g2_nograb_s0–2`: daily (256, 5844, 7),
inst None, audit n_runs 3; grab form (358): inst (358, 5844, 2), audit n_runs 0; wrong grab set (100): raises as
before; `d1_abl_nograb_s0–2`, no-grab form: inst None, audit n_runs 0. Tests added to
`tests/test_hydromet_sota_v2_stack.py` (unpinned) with the fix: (i) a no-grab stack ignores a member's `inst` and
records the count; (ii) a grab-form stack still raises on a mismatched non-zero grab set.

New sha256 of the file: `e2272cf03224d30362a66b20c084861639fe0589aad7d7b3ffdda32ee1f744eb`. Runs repeated because of this line: **none** (no stack
has run; `stack_d3` left no artefact and no row). Class under B-4: stack (recorded for combining fit runs; binding
among stack runs).

CODE PIN CHANGE: sentinel/hydromet_sota/stack/build.py sha256 e2272cf03224d30362a66b20c084861639fe0589aad7d7b3ffdda32ee1f744eb

### 3. Code-pin change 2 — `sentinel/hydromet_sota/gso_mt/trainer.py` (lead ruling S-3, diff read by the lead)

Change: the epoch whose weights are kept is marked in the history (`h["kept"] = True`, inside the existing
`min_delta` branch, where `best_state` is overwritten), and the reported best epoch is the **last kept epoch**
instead of the bare `argmin(J)`. The resume path restores the history, and with it the flags, from the checkpoint.
No training step, loss, datum, seed or saved weight changes.

```diff
--- a/sentinel/hydromet_sota/gso_mt/trainer.py
+++ b/sentinel/hydromet_sota/gso_mt/trainer.py
@@ -271,6 +271,7 @@
                 if jv < best - cfg.min_delta or not np.isfinite(best):
                     best, bad = jv, 0
                     best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
+                    h["kept"] = True                         # the state written to disk is this epoch's
                 else:
                     bad += 1
                     if bad >= cfg.patience:
@@ -297,8 +298,10 @@
                 log(f"[v2.{cfg.arm}] job budget {job_minutes} min used after epoch {epoch}; resume checkpoint written")
                 raise ResumeNeeded(str(resume_path))
         self.state = best_state or {k: v.detach().cpu() for k, v in net.state_dict().items()}
-        js_hist = [h.get("J") if h.get("J") is not None else np.inf for h in self.history]
-        kb = int(np.argmin(js_hist)) if js_hist and not refit else len(self.history) - 1
+        # the reported best epoch is the epoch whose weights were kept (an improvement above min_delta), never a later
+        # epoch whose J is lower by less than min_delta and whose weights were not saved
+        kept = [i for i, h in enumerate(self.history) if h.get("kept")]
+        kb = kept[-1] if kept and not refit else len(self.history) - 1
         self.info.update({"arm": cfg.arm, "n_params": n_params(net), "epochs": len(self.history), "refit_epochs": refit_epochs,
                           "best_epoch": None if refit else kb, "best_J": None if refit else self.history[kb].get("J"),
                           "best_j_sonde": None if refit else self.history[kb].get("j_sonde"),
```

**S-3 table — every finished early-stopped neural run (23), reported best epoch and numbers before and after the
change, replayed from each run's own history with min_delta = 1e-4** (refits have no best epoch and are not listed;
the refits read `best_epoch + 1` from the early-stopped run of the same point and seed):

| Run | best epoch before | after | best_J before | after | best_j_sonde before | after | best_j_grab before | after | |
|---|---|---|---|---|---|---|---|---|---|
| `d1_abl_indep_s0` | 6 | 6 | 0.16064 | 0.16064 | 0.12137 | 0.12137 | 0.31773 | 0.31773 | same |
| `d1_abl_indep_s1` | 11 | 11 | 0.15107 | 0.15107 | 0.11689 | 0.11689 | 0.28781 | 0.28781 | same |
| `d1_abl_indep_s2` | 8 | 2 | 0.16359 | 0.16367 | 0.12479 | 0.11683 | 0.31881 | 0.35105 | **changed** |
| `d1_abl_nograb_s0` | 7 | 7 | 0.11723 | 0.11723 | 0.11723 | 0.11723 | None | None | same |
| `d1_abl_nograb_s1` | 13 | 13 | 0.12076 | 0.12076 | 0.12076 | 0.12076 | None | None | same |
| `d1_abl_nograb_s2` | 5 | 5 | 0.12194 | 0.12194 | 0.12194 | 0.12194 | None | None | same |
| `d1_g1_s0` | 13 | 13 | 0.15465 | 0.15465 | 0.11717 | 0.11717 | 0.30461 | 0.30461 | same |
| `d1_g1_s1` | 8 | 8 | 0.15494 | 0.15494 | 0.11814 | 0.11814 | 0.30213 | 0.30213 | same |
| `d1_g1_s2` | 5 | 5 | 0.15050 | 0.15050 | 0.11724 | 0.11724 | 0.28353 | 0.28353 | same |
| `d1_g2_s0` | 6 | 6 | 0.15645 | 0.15645 | 0.11427 | 0.11427 | 0.32519 | 0.32519 | same |
| `d1_g3_s0` | 17 | 17 | 0.15480 | 0.15480 | 0.12043 | 0.12043 | 0.29230 | 0.29230 | same |
| `rtd_fixed_s0` | 34 | 34 | 0.15568 | 0.15568 | 0.12204 | 0.12204 | 0.29022 | 0.29022 | same |
| `rtd_fixed_s1` | 27 | 27 | 0.15459 | 0.15459 | 0.11974 | 0.11974 | 0.29397 | 0.29397 | same |
| `rtd_fixed_s2` | 22 | 22 | 0.15807 | 0.15807 | 0.12076 | 0.12076 | 0.30735 | 0.30735 | same |
| `rtd_published_s0` | 25 | 25 | 0.11952 | 0.11952 | 0.11952 | 0.11952 | None | None | same |
| `rtd_published_s1` | 9 | 9 | 0.12853 | 0.12853 | 0.12853 | 0.12853 | None | None | same |
| `rtd_published_s2` | 6 | 6 | 0.12672 | 0.12672 | 0.12672 | 0.12672 | None | None | same |
| `rtd_w_fixed_s0` | 17 | 17 | 0.15592 | 0.15592 | 0.12447 | 0.12447 | 0.28171 | 0.28171 | same |
| `rtd_w_fixed_s1` | 8 | 8 | 0.15344 | 0.15344 | 0.12152 | 0.12152 | 0.28111 | 0.28111 | same |
| `rtd_w_fixed_s2` | 8 | 8 | 0.15163 | 0.15163 | 0.12475 | 0.12475 | 0.25917 | 0.25917 | same |
| `rtd_w_published_s0` | 0 | 0 | 0.12383 | 0.12383 | 0.12383 | 0.12383 | None | None | same |
| `rtd_w_published_s1` | 3 | 3 | 0.12342 | 0.12342 | 0.12342 | 0.12342 | None | None | same |
| `rtd_w_published_s2` | 4 | 4 | 0.12031 | 0.12031 | 0.12031 | 0.12031 | None | None | same |

22 of 23 runs report the same epoch and the same three numbers after the change; the refit epochs of every refitted
run (`d1_abl_nograb_s0–2`) are unchanged. The one changed run, `d1_abl_indep_s2`, was never refitted (the g1 and
abl_indep refits are not run — lead's answer 5 of 2026-11-12). Nothing is retroactive.

Tests added to `tests/test_hydromet_sota_v2_gso.py` (unpinned) with the fix: (iii) a run whose later epoch improves J
by less than min_delta reports the kept epoch and its numbers, and its saved state equals that epoch's; (iv) a run
resumed across processes (the live path: `g2_nograb_s0`, `g2_nograb_s1`, `g2_nograb_s2` each resumed once) reports
the kept epoch. **Demonstrated on 2026-11-12 06:59 EST** against the patched and the pinned modules (scratch file
`scratchpad/m6v2/test_fix_demo.py`, 7 passed): with a scripted J sequence 0.30, 0.20, 0.19995, 0.21 (epoch 2 improves
by 5e-5 < min_delta; patience 2), the pinned trainer reports best epoch 2 and the patched trainer epoch 1; in both the
saved state is bit-identical to a run of the same seed stopped after epoch 1; resumed after every epoch
(`job_minutes` 1e-9, 4 processes), the patched trainer reports epoch 1 with history flags kept = [T, T, F, F] and the
pinned one epoch 2. The stack tests (i) and (ii) likewise: pinned raises in the no-grab form, patched returns daily
only with `inst_ignored` n_runs 3; both raise on a mismatched grab set of 100 and both accept 358.

New sha256 of the file: `08fbcb6538d268fcba3eea04822b14808ee042142c9a9a809fa1035d79843e0d`. Runs repeated: **none**. Class under B-4: fit-code.
Lead ruling S-3: runs made under this line **stay combinable** with the earlier ones, because the change alters no
training step, loss, data, seed or saved weight and the saved state is bit-identical — a ruling about this diff
only, not a precedent for the next fit-code line.

CODE PIN CHANGE: sentinel/hydromet_sota/gso_mt/trainer.py sha256 08fbcb6538d268fcba3eea04822b14808ee042142c9a9a809fa1035d79843e0d

### 4. The B-4 comparison is deferred (lead ruling S-2), bounded, premise machine-checked

- `build.py` is not a state key of a run record, and **no stack has run**: there are zero earlier stack runs that a
  missing `code_changed_under_stamp` comparison could let a later stack be wrongly combined with. The lead defers a
  protection whose risk does not yet exist, not one whose risk is live; the distinction is recorded here in those
  terms. E-2 stands: `gso_mt/runner.py` is not touched for this.
- Bounds (S-2 as corrected by the lead on 2026-11-12): (a) the comparison is implemented with the first code-pin
  line **whose diff changes a fit** — any line that alters a training step, a loss, data, a seed, a saved weight or
  a row set — or with the first `runner.py` entry, whichever comes first. Neither line of this entry is such a line:
  the `build.py` line is stack class and not a state key, and the trainer line is reporting-only with the saved
  state bit-identical (S-3); so neither triggers the bound, the stacks may run, and `runner.py` stays untouched.
  (b) a test (`tests/test_hydromet_sota_v2_guard.py`, unpinned) asserts that the `code_changed_under_stamp` map of
  every non-smoke run record under `sota_v2/` is `{}` except for the two labels of this entry at their new hashes,
  so the premise of the deferral fails loudly the moment it stops being true.

### 5. Correction of three registered numbers (lead ruling S-4)

The three `M6V2/inner_v1` rows of `d1.abl_indep_s2` — `e53f6337eccf` (J 0.16359), `ddfba2a8fa81` (J_sonde 0.12479),
`c1f219b579e1` (J_grab 0.31881), 2026-11-11T23:27:01Z — report epoch 8, whose weights were never saved; they are
wrong, not stale, and are **superseded** by the saved state's numbers: epoch 2, J 0.16367, J_sonde 0.11683,
J_grab 0.35105. Four rows record this (lead's answer on S-4, 2026-11-12 07:00 EST): the narrative row
`1ddb0d51985f` (`M6V2/decisions_v1`, model `d1.abl_indep_s2`, metric `correction_saved_state_J_sonde`, 06:56 EST)
names the three superseded ids and explains the mechanism in prose; and three field-based rows written 07:02 EST
under `M6V2/inner_v1`, model `d1.abl_indep_s2`, each with the registry's own `supersedes` field — `86f5342a6c8c`
(J 0.16367, supersedes `e53f6337eccf`), `e6cd443c8d83` (J_sonde 0.11683, supersedes `ddfba2a8fa81`),
`e781d74d0ed2` (J_grab 0.35105, supersedes `c1f219b579e1`) — so that the registry's default view
(`registry_frame`, which drops superseded rows) serves the saved-state numbers, while the append-only file keeps
the wrong rows visible for anyone auditing the sequence. Verified after writing: the default frame lists exactly
the three new rows for `d1.abl_indep_s2`. Run artefacts untouched. The affected run
is ablation (b) seed 2, reported only; the gate G-D1a, the selection, every reference and every stack member were
checked by replaying the gating on every history (§3 table) and agree between saved state and reported epoch.

### 6. After this entry is stamped (order ruled in S-5)

1. The two fixes are applied to the two files so that they hash to the shas above; the four tests of §2–§3 and the
   premise test of §4 are added; the full test set runs; `verify_code_pins` reports both files under
   `code_changed_under_stamp`.
2. The three stacks (`d3`, `ref_stack`, `ref_stack_w`, label form nograb) and `table --rescore` run on one CPU worker;
   then the grab-form GBM seeds `g2_sel_s2`, `g2_sel_s1`, `g1_sel_s1`, one at a time. No second CPU worker without a
   new written ruling.
3. Entry 4 carries the stacks, the table and the obligations listed at the top.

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
