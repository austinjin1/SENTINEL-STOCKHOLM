# Addendum 01 to the shared-residual diagnostic — the eight covariate columns, named before the verdict

**Written by the lever engineer:** 2026-11-13, time from `date` immediately before writing (§5). Required by the
lead's ruling of 2026-11-13 ("a dated addendum to the diagnostic rule, as a new file beside it rather than an edit").

**The rule file is not edited.** `docs/preregistration/hydromet_sota_residual_diagnostic.md` keeps its bytes, its
sha256 `1414b7e3a2231c80710cd2deca81a20e8673c7b0b37e7f5454d30ad5a686d9be` and its mtime 2026-11-13 16:44:08 EST, and
remains 0444. This file stands beside it, as entry 19 did for M7.

**State of the computation at writing.** No verdict, no statistic and no covariate value exists.
`residual_diag_v1/` contains one prediction-stage file, `cache/_cell.npz` (16:52:24), which holds the inner-cell
observations, site ids, dates, basin groups and the approved-observation mask — **no covariate, no residual, no
statistic**. There is no `summary.json` and no `per_endpoint.csv`. The prediction caches now being written contain
model predictions only; covariates enter solely in the analyse stage, which has not run and will not run before the
lead holds this file's hash.

## 1. The eight columns, and what each one is

Rule §5 names: "catchment area, baseflow index, upstream reservoir/dam storage, snow fraction, urban/effluent
fraction, canopy cover, elevation, mean annual air temperature". Eight declared variables, eight columns used, one
column each. All come from the pinned pool (StreamCat watershed accumulations of NLCD 2019 and PRISM 1991–2020, plus
the site elevation already in the static set). Nothing was downloaded for this and no England layer is touched.

| # | declared variable | column used | source layer | status |
|---|---|---|---|---|
| 1 | catchment area | `wsareasqkm`, log10 | StreamCat watershed area | **declared variable** (monotone transform) |
| 2 | baseflow index | `bfiws` | StreamCat BFI, watershed | **declared variable** |
| 3 | upstream reservoir / dam storage | `damnidstorws`, log1p | StreamCat NID dam storage, watershed | **declared variable** (monotone transform) |
| 4 | snow fraction | `tmin9120ws` | StreamCat PRISM 1991–2020 mean daily minimum air temperature, watershed | **PROXY** — a correlate of snow, not a measure of it |
| 5 | urban / effluent fraction | `pctimp2019ws` | StreamCat NLCD 2019 percent impervious, watershed | **operationalisation of the urban half**; the effluent half has no US layer in the pinned pool |
| 6 | canopy cover | `pctdecid2019ws + pctconif2019ws + pctmxfst2019ws` | StreamCat NLCD 2019 forest classes, watershed | **operationalisation** — forest fraction, not canopy density or shading geometry |
| 7 | elevation | `elev_m` | site static set | **declared variable** |
| 8 | mean annual air temperature | `tmean9120ws` | StreamCat PRISM 1991–2020 mean air temperature, watershed | **declared variable** |

Five are the declared variable itself (1, 2, 3, 7, 8 — two with a monotone transform chosen before the computation
and stated here). Two are operationalisations (5, 6). One is a proxy (4). The log10 and log1p transforms were not
specified in the rule; they are declared here, before any number, and are monotone, so they change no ordering.

**No covariate is added after a number is seen.** If the set turns out to be inadequate, that is reported as an
inadequacy, not repaired by adding columns.

## 2. The substitution is not direction-neutral, and this is its direction

A proxy correlates less well with the residual structure than the true variable would, and an operationalisation that
covers half of a declared variable (impervious cover for "urban/effluent") carries less signal than the full variable.
Both **lower R²_cv**.

In the verdict rule, R²_cv appears in exactly two places:

- **"Shared and structured"** requires S ≥ 0.50 **and** K ≥ 0.50 **and** R²_cv ≥ 0.20. A lower R²_cv makes this
  **harder** to reach.
- **"Idiosyncratic / no headroom"** is reached by S < 0.50, **or** by K < 0.33 **and** R²_cv < 0.10. A lower R²_cv
  makes the second route **easier** to reach.

**So the weakened covariate set biases the diagnostic toward "no headroom" and away from "wrong architecture".** That
is the same direction as the expectation I wrote down in advance for temperature, which is exactly the circumstance in
which a bias has to be named before the computation rather than noticed after it.

## 3. What follows for the reading, fixed here

- If an endpoint returns **"idiosyncratic / no headroom" by the R²_cv route** (K < 0.33 and R²_cv < 0.10), it is
  reported as **"no headroom detectable with the covariates available"** — never as "no headroom". The wording travels
  with the number into every table and write-up.
- If an endpoint returns "idiosyncratic / no headroom" because **S < 0.50**, the covariates played no part in that
  verdict: the surviving error is not shared across families, and R²_cv is irrelevant to it. That reading is reported
  plainly.
- If an endpoint returns **"shared and structured" despite the weakened covariates**, the reading is **strengthened**,
  and may be stated as such: the structure was found with a proxy standing in for one declared variable and half of
  another.
- **Indeterminate stands as indeterminate.** It is not resolved by trying other covariates.
- The route that produced each verdict is recorded in the output (`verdict_route`), so the reading above is applied
  from the file rather than from memory.

## 4. What this addendum does not change

Thresholds (S ≥ 0.50, K ≥ 0.50, R²_cv ≥ 0.20; S < 0.50 or K < 0.33 with R²_cv < 0.10), the three-way verdict with an
explicit *indeterminate*, the families, the endpoints read separately, the inner-rows-only scope, the ≥ 60 days and
≥ 15 groups requirements, the bootstrap over basin groups at B = 2,000, my stated expectation (DO shared and
structured, temperature idiosyncratic or indeterminate), and §8's bound that discharge has only ever been an auxiliary
target and never an input — all unchanged. The diagnostic still licenses nothing, writes no registry row, and G-DO
stays closed whatever it returns.

## 5. Times

Written 2026-11-13 16:53 EST; the filesystem mtime of this file is authoritative and is reported to the lead with its
sha256. The file is set read-only (0444) at creation. The lead checks it against the mtime of the first analyse-stage
output (`summary.json` / `per_endpoint.csv`), neither of which exists at writing.
