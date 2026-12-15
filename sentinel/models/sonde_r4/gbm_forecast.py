# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""E1: the forecast-only CPU GBM path (round-4 amendment §9, §10 step 1). **Supersedes entry 24 for round 4.**

STAGED FOR INDEPENDENT REVIEW (2026-12-15): pinned by the round-4 code-pin entry, NOT yet reviewed, NOT yet stamped.

Entry 24 reached a forecast only after calling ``fit_var_lead`` for every unit, which rebuilds the **fit and
early-stopping feature matrices** and hashes them, because a booster's key covers them. On fold-1 segment 7 that cost
about 71 minutes for 0 boosters fitted and 285 loaded (entry-24 review note 1), leaving room for about two chunks per
segment and holding a GPU throughout. E1 removes that: a forecast needs the boosters, the fitted column list and the
quantile mode, all of which are already on disk, and needs **nothing** from the fit or ES rows.

What E1 changes, and nothing else:

1. **Forecast-only load** (:func:`load_forecast_only`). Each unit is reconstructed from ``unit__<config>.json`` plus
   the booster model files in its directory. ``labelled_rows``, ``features.table`` and ``booster_key`` are never
   called, so neither matrix is built and no key is recomputed. A unit recorded as skipped stays skipped and its rows
   forecast as NaN, exactly as entry 24 left them.
2. **Per-configuration store sha** (:func:`config_store_sha`, entry-24 review note 2). Entry 24's
   ``gbm_store_sha`` hashed *every* booster record in the fold store, so fitting LS boosters between two segments of
   a Q19 forecast invalidated the saved Q19 chunks and needed a manual reset. It failed safe, not silently, but it
   failed. This sha covers exactly the files ``predict_all`` reads for THIS configuration: each unit's record and,
   for a unit that is not skipped, the booster model shas in the order the forecast stacks them.
3. **Zero-progress stop** (:class:`ZeroProgress`, entry-24 review note 1). A segment that reaches its budget having
   written no chunk raises :class:`ZeroProgress` instead of :class:`gbm_resume.ProcessBudgetReached`, so the launcher
   stops and reports rather than relaunching forever. Entry 24 could livelock whenever the build cache could not be
   written.
4. **It holds no GPU lock.** Nothing here imports the GPU helper or touches CUDA. The forecast is CPU LightGBM.

Chunks stay ≤ 2 h with exit-75 resume, and the chunk records keep entry 24's atomic write, refusal-on-mismatch and
byte-identical concatenation.

**Known limit, disclosed: location-scale (LS) units cannot be loaded forecast-only.** ``gbm_hourly._fit_unit``
derives ``res_q`` — the standardised residual quantiles — from the early-stopping rows at fit time (line 672) and
writes it nowhere; the unit record keeps ``scale_floor`` but not ``res_q``. A forecast of an LS unit therefore cannot
be reconstructed from the store, and :func:`load_forecast_only` REFUSES such a unit rather than guessing. Quantile
configurations (Q19, Q) are unaffected, and they are what A1 and §10 step 2 need. See :data:`LS_LIMIT` and the note in
the round-4 follow-up record; it needs a lead ruling before A2, because ``gbm_hourly.py`` is pinned in the stamped
round-3 entries and E1 may not edit it.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

LS_LIMIT = ("a location-scale unit cannot be loaded forecast-only: gbm_hourly._fit_unit computes res_q from the "
            "early-stopping rows and never persists it, so the forecast cannot be reconstructed from the store. "
            "Quantile configurations (Q19, Q) are unaffected. This needs a lead ruling before the A2 LS forecasts; "
            "gbm_hourly.py is pinned in the stamped round-3 entries and E1 does not edit it.")


class ForecastLoadRefused(RuntimeError):
    """The store does not support a forecast-only load of this unit, or does not match what was asked for."""


class ZeroProgress(RuntimeError):
    """Entry-24 review note 1: this segment reached its budget having written no chunk. The launcher STOPS and
    reports; it does not relaunch. Relaunching on no progress is how entry 24 could livelock."""


# --------------------------------------------------------------------------------------- the store, read only
def unit_record_path(store_root, v: str, lead: int, config: str) -> Path:
    from sentinel.models.sonde_r3.gbm_hourly import unit_dir

    return unit_dir(store_root, v, lead) / f"unit__{config}.json"


def unit_record(store_root, v: str, lead: int, config: str) -> dict:
    """The unit's recorded state for ``config``. Refuses a missing record: a forecast must never invent a unit."""
    p = unit_record_path(store_root, v, lead, config)
    if not p.is_file():
        raise ForecastLoadRefused(f"{p}: no unit record for configuration {config!r}; refusing to forecast a unit "
                                  "that was never fitted for it")
    rec = json.loads(p.read_text())
    if rec.get("config") != config:
        raise ForecastLoadRefused(f"{p}: records configuration {rec.get('config')!r}, not {config!r}")
    return rec


def booster_names(rec: dict) -> list[str]:
    """The booster files ``predict_all`` reads for this unit, in the order it stacks them. Empty when skipped.

    The order is the fitted order, because the quantile path stacks the boosters and only then sorts within a row;
    a permuted list would still produce 19 numbers, so the order is part of the contract, not a detail."""
    from sentinel.models.sonde_v2.gbm_nwp import QLEVELS, qname
    from sentinel.models.sonde_r3.gbm_hourly import QUANTILES

    if rec.get("skipped"):
        return []
    mode = rec.get("quantile_mode")
    if mode == "location_scale":
        raise ForecastLoadRefused(LS_LIMIT)
    if mode != "quantile":
        raise ForecastLoadRefused(f"unit record has quantile_mode {mode!r}; expected 'quantile' or 'location_scale'")
    levels = QUANTILES if int(rec.get("quantile_levels", 19)) == 19 else QLEVELS
    return [qname(a) for a in levels]


def units_of(variables=None, leads=None) -> list[tuple[str, int]]:
    """The (variable, lead) units of the stamped order, as ``predict_all`` iterates them."""
    from sentinel.models.sonde_r3.hx_data import LEADS_H, PRIMARY

    vs = tuple(PRIMARY) if variables is None else tuple(variables)
    ls = tuple(LEADS_H) if leads is None else tuple(int(x) for x in leads)
    return [(v, int(ld)) for ld in ls for v in vs]


def _file_sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def config_store_sha(store_root, config: str, *, variables=None, leads=None) -> str:
    """Entry-24 review note 2: a sha over EXACTLY the files this configuration's forecast reads.

    The record is a sorted list of ``[relative path, sha256]`` covering, per unit, its ``unit__<config>.json`` and the
    ``model_sha256`` of each booster the forecast stacks. Boosters of other configurations in the same
    ``variable/lead`` directory are not covered, so fitting LS between two Q19 segments no longer invalidates the
    saved Q19 chunks.

    Every booster named by the record must have its ``.json`` and the recorded model file, or the sha is refused:
    a store sha computed over a partially written unit would otherwise hash whatever happened to be there."""
    from sentinel.models.sonde_r3.gbm_hourly import unit_dir

    root = Path(store_root)
    recs: list[list[str]] = []
    for v, lead in units_of(variables, leads):
        rp = unit_record_path(root, v, lead, config)
        rec = unit_record(root, v, lead, config)
        recs.append([str(rp.relative_to(root)), _file_sha(rp)])
        d = unit_dir(root, v, lead)
        for name in booster_names(rec):
            jf, mf = d / f"{name}.json", d / f"{name}.txt"
            if not jf.is_file():
                raise ForecastLoadRefused(f"{jf}: the unit record names booster {name!r} but it has no record")
            meta = json.loads(jf.read_text())
            sha = meta.get("model_sha256")
            if not sha:
                raise ForecastLoadRefused(f"{jf}: no model_sha256")
            if not mf.is_file():
                raise ForecastLoadRefused(f"{mf}: booster record present but the model file is missing")
            recs.append([str(mf.relative_to(root)), sha])
    return hashlib.sha256(json.dumps(sorted(recs)).encode()).hexdigest()


def load_forecast_only(gbm, store_root, config: str, *, variables=None, leads=None, verify_model_sha: bool = True,
                       log=print) -> dict:
    """Populate ``gbm.units`` for every unit of ``config`` from the store alone, building NO matrix and hashing NO
    feature frame. Returns a brief. Raises :class:`ForecastLoadRefused` on anything the store cannot support.

    ``verify_model_sha`` re-hashes each model file against its record (the default). It is the only cost here beyond
    LightGBM's own load, and it is what makes "the boosters the chunk record names" mean the bytes on disk."""
    import lightgbm as lgb

    from sentinel.models.sonde_r3.gbm_hourly import unit_dir

    root = Path(store_root)
    loaded, skipped, n_boost = [], [], 0
    for v, lead in units_of(variables, leads):
        rec = unit_record(root, v, lead, config)
        if rec.get("skipped"):
            gbm.units[(v, lead)] = {"skipped": True}
            skipped.append((v, lead))
            continue
        cols = rec.get("columns")
        if not cols:
            raise ForecastLoadRefused(f"unit {(v, lead)} record has no fitted column list; a forecast cannot check "
                                      "the table's columns against it")
        d = unit_dir(root, v, lead)
        boosters = []
        for name in booster_names(rec):
            jf, mf = d / f"{name}.json", d / f"{name}.txt"
            if not jf.is_file() or not mf.is_file():
                raise ForecastLoadRefused(f"unit {(v, lead)}: booster {name!r} is missing from the store")
            if verify_model_sha:
                meta = json.loads(jf.read_text())
                if _file_sha(mf) != meta.get("model_sha256"):
                    raise ForecastLoadRefused(f"{mf}: the model file is not the recorded one")
            boosters.append(lgb.Booster(model_file=str(mf)))
        n_boost += len(boosters)
        gbm.units[(v, lead)] = {"mode": "quantile", "boosters": boosters, "columns": list(cols)}
        loaded.append((v, lead))
    log(f"[e1] forecast-only load: {len(loaded)} units ({n_boost} boosters), {len(skipped)} skipped, "
        f"config {config}; no fit or ES matrix was built")
    return {"config": config, "units_loaded": len(loaded), "units_skipped": len(skipped), "boosters": n_boost,
            "store_sha256": config_store_sha(root, config, variables=variables, leads=leads)}


# --------------------------------------------------------------------------------------- the chunked forecast
CHUNK_ROWS = 100_000
FIRST_CHUNK_S = 30 * 60.0


def forecast_chunked(predict, si, ti, chunk_dir, proc, store_sha: str, *, log=print, chunk_rows: int | None = None,
                     zero_progress_stop: bool = True) -> np.ndarray:
    """``predict(si, ti)`` over the rows in chunks, resumable, byte-identical to one pass (entry 24, kept).

    Differences from entry 24, both from its review:
    - ``store_sha`` is the per-configuration sha of :func:`config_store_sha`, not the whole-store one;
    - a segment that reaches its budget having written NO chunk raises :class:`ZeroProgress`, so the launcher stops
      instead of relaunching. A segment that wrote at least one chunk still raises ``ProcessBudgetReached`` (exit 75)
      and the next segment resumes.
    """
    from sentinel.models.sonde_v2 import gbm_resume as GR

    n = int(np.asarray(si).size)
    size = int(chunk_rows or CHUNK_ROWS)
    chunk_dir = Path(chunk_dir)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    longest, parts, written = None, [], 0
    for i, a in enumerate(range(0, max(n, 1), size)):
        z = min(a + size, n)
        rows_sha = GR.array_sha(np.asarray(si[a:z], np.int64), np.asarray(ti[a:z], np.int64))
        f, rec = chunk_dir / f"c{i:05d}.npy", chunk_dir / f"c{i:05d}.json"
        if rec.exists():
            meta = json.loads(rec.read_text())
            if meta.get("rows_sha256") != rows_sha or meta.get("store_sha256") != store_sha \
                    or meta.get("start") != a or meta.get("stop") != z:
                raise SystemExit(f"GBM forecast chunk {rec}: other rows or boosters; refused")
            raw = f.read_bytes()
            if hashlib.sha256(raw).hexdigest() != meta.get("array_sha256"):
                raise SystemExit(f"GBM forecast chunk {f}: not the recorded array; refused")
            parts.append(np.load(f, allow_pickle=False))
            continue
        need = FIRST_CHUNK_S if longest is None else GR.FACTOR * longest
        try:
            proc.require_room(f"GBM forecast chunk {i} (rows {a}-{z})")          # the 105-min forecast start
            if proc.clock.elapsed() + need > GR.PROCESS_LIMIT_S:
                raise GR.ProcessBudgetReached(
                    f"GBM forecast chunk {i}: process is {proc.clock.elapsed() / 60:.1f} min old, a chunk needs "
                    f"{need / 60:.1f} min of room, limit {GR.PROCESS_LIMIT_S / 60:.0f} min")
        except GR.ProcessBudgetReached as e:
            if zero_progress_stop and written == 0:
                raise ZeroProgress(
                    f"this segment wrote no forecast chunk before its budget ran out ({e}). Entry-24 review note 1: "
                    "a forecast segment that makes no progress STOPS and reports instead of relaunching. Check the "
                    "build cache and the load cost before launching another segment.") from e
            raise
        t = time.time()
        q = np.asarray(predict(si[a:z], ti[a:z]))
        wall = time.time() - t
        longest = wall if longest is None else max(longest, wall)
        tmp = f.with_name(f.name + f".tmp{os.getpid()}.npy")
        np.save(tmp, q, allow_pickle=False)
        os.replace(tmp, f)
        meta = {"start": a, "stop": z, "rows_sha256": rows_sha, "store_sha256": store_sha,
                "array_sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "wall_s": round(wall, 1)}
        tmp = rec.with_name(rec.name + f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(meta))
        os.replace(tmp, rec)
        written += 1
        log(f"[e1] forecast chunk {i} (rows {a}-{z}) in {wall / 60:.1f} min")
        parts.append(q)
    return np.concatenate(parts, axis=0) if n else parts[0][:0]


# --------------------------------------------------------------------------------------- the diagnosis row rule
MIN_SCORED_ROWS = 30


def diagnosis_sites(scored_rows, *, min_rows: int = MIN_SCORED_ROWS):
    """The stamped ≥ 30-scored-rows site rule (amendment §3, non-blocking item 8).

    ``scored_rows`` maps a site to its number of scored rows. Returns the sites that qualify, sorted. The rule is
    ``>= min_rows``, the same bound the gate statistic uses, so a site is in the diagnosis exactly when it would be
    in the statistic."""
    return sorted(s for s, n in dict(scored_rows).items() if int(n) >= int(min_rows))


# --------------------------------------------------------------------------------------- the S-1 parity test
S1_ROWS = ("46e0308b51c8", "457d184a5b32", "a81eae81b9ec")   # amendment §3; one per primary variable
S1_METRIC = "mean_over_leads_median_site_crps_skill"


def live_rows(ids, registry_path=None) -> dict:
    """The named registry rows, **with superseded ids excluded first**.

    A row is superseded when some other row names it in ``supersedes``. Comparing against a superseded row is how a
    stale number gets treated as current, so the exclusion happens before any comparison, never after. A requested id
    that is superseded, or absent, is refused by name rather than silently dropped: a parity test that quietly
    compares fewer rows than it was asked for is a test that passes by finding nothing."""
    from sentinel.core import paths

    p = Path(registry_path) if registry_path else paths.REPO_ROOT / "results" / "registry.jsonl"
    want = set(ids)
    found, superseded = {}, set()
    with open(p) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("supersedes"):
                superseded.add(r["supersedes"])
            if r.get("id") in want:
                found[r["id"]] = r
    missing = sorted(want - set(found))
    if missing:
        raise ForecastLoadRefused(f"registry rows not found: {missing}")
    dead = sorted(want & superseded)
    if dead:
        raise ForecastLoadRefused(f"registry rows {dead} are superseded by a later row; the S-1 parity test must "
                                  "compare against live rows only")
    return found


def s1_per_lead(row: dict) -> dict:
    """``{lead (int): median_site_skill (float)}`` from an S-1 row's ``extra.per_lead``."""
    pl = (row.get("extra") or {}).get("per_lead")
    if not pl:
        raise ForecastLoadRefused(f"row {row.get('id')} has no extra.per_lead")
    return {int(k): float(v["median_site_skill"]) for k, v in pl.items()}


def s1_parity(computed: dict, registry_path=None, rows=S1_ROWS) -> dict:
    """Exact parity of a fold-1 diagnosis against S-1 (amendment §3, non-blocking item 8).

    ``computed`` maps target -> {lead: median_site_skill}. Every S-1 target and lead must be present and **equal
    exactly** — not within a tolerance, because this re-runs the same computation on the same rows and any
    difference at all means the diagnosis is not the statistic. Returns a brief; raises on any mismatch.

    It runs on fold 1 only. Fold 1 is development design data, so this is a development check, never a G-0 input."""
    live = live_rows(rows, registry_path)
    want = {r["target"]: s1_per_lead(r) for r in live.values()}
    bad, checked = [], 0
    for tgt in sorted(want):
        if tgt not in computed:
            bad.append(f"{tgt}: absent from the computed diagnosis")
            continue
        for lead in sorted(want[tgt]):
            if lead not in computed[tgt]:
                bad.append(f"{tgt} lead {lead}: absent from the computed diagnosis")
                continue
            checked += 1
            if float(computed[tgt][lead]) != want[tgt][lead]:
                bad.append(f"{tgt} lead {lead}: computed {computed[tgt][lead]!r} != S-1 {want[tgt][lead]!r}")
    if bad:
        raise ForecastLoadRefused("S-1 parity failed:\n  " + "\n  ".join(bad))
    if checked == 0:
        raise ForecastLoadRefused("S-1 parity compared nothing; a check that passes by finding nothing is refused")
    return {"targets": sorted(want), "values_compared": checked, "rows": sorted(live), "metric": S1_METRIC}
