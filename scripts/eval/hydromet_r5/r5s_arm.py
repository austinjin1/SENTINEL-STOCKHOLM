#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round 5, D4: the R5-S arm — the frozen G1c recipe on an EXPANDED static description.
(Development evidence only; US LORO-dev cells; no England value read; no claim.)

    python -B scripts/eval/hydromet_r5/r5s_arm.py --config base40   --fold R3_midwest_greatlakes   # the GATE
    python -B scripts/eval/hydromet_r5/r5s_arm.py --config expanded --fold R1_northeast

**No frozen code is modified, and none needs to be.** ``r3.schema_gbm.schema_featureset`` builds the static block as
``static[[c for c in static.columns if c != "elev_m"]]`` — every column it is given. So handing the frozen ``g1c``
variant a pool whose ``.static`` carries 40 + 44 columns runs the frozen recipe on the expanded description with no
edit to any pinned or frozen file. The arm IS the frozen recipe; only its site description changes, which is the
whole hypothesis of round 5.

**REPRODUCE BEFORE YOU REPORT (ruling of 2026-12-15, generalised after the X-KNN erratum ``e8c2c99778e4``).**
``--config base40`` is not a result, it is the gate: fitted with the stamped 40 columns it must reproduce round-3
G1c's registered ``pred_scored.npz`` for that fold, to the tolerance round 4 measured for this very code path:

* **values**, symmetric across both endpoints: max |Δ| ≤ 0.15 °C **and** RMS |Δ| ≤ 0.02 °C, with identical
  finite-cell masks. Adopted by lead ruling ``8de28ef452ef``, calibrated from the refit-noise distribution measured
  over **all six** folds rather than from the one fold that failed (deviations entry 03). The margin is 1.353× over
  the largest observed max |Δ| and 1.439× over the largest observed RMS, and the smallest *real* recipe change
  measured — the frozen recipe plus two input columns, which is exactly what R5-S does — is 33× the noise floor and
  23× the threshold, so the threshold cannot admit a change of that kind;
* **member configuration**, identical to round-3 G1c's candidate records for the same fold. A configuration
  difference is a hard failure at any value tolerance, because comparing values alone cannot tell numerics from a
  code change while comparing the configuration can.

**The offset against round-3's stored predictions is DETERMINISTIC, not run-to-run noise** (deviations entry 04,
which corrects an earlier "general non-determinism" account this file once carried). Two independent runs in this
environment agree to every recorded digit on all six folds and both endpoints, so the per-fold pattern —
``temp_c_mean`` affected in R1, R3, R5; ``temp_c_7dadm`` in R2; neither in R4, R6; no fold both — is a stable
property of this path versus that artefact. **The cause is not established** and the record cannot settle it, because
no round-3 or round-4 run pinned its interpreter or library versions; this script therefore records
:func:`env_versions` on every run so a later round is not left guessing. Round 4's weighted-grab-rows hypothesis is
contradicted: the weighted member's endpoint reproduces bit-exactly in five folds of six. Because the path is
deterministic here, any future difference in this environment is a real code change rather than noise.

**The threshold is a reproduction-gate threshold and never a claim threshold** (ruling condition 3): no claim,
margin, gate decision or label may cite it.

A run that fails the gate writes its comparison and **exits non-zero without writing predictions**. An ``expanded`` or
``expanded_subset`` run refuses to start until a passing gate record exists for its fold, so no new number can be
produced by a code path that has not first reproduced a known one.

**Configurations** (lead ruling 01: the D4 split is not re-unified).

* ``base40`` — the stamped 40. The gate.
* ``expanded_subset`` — 40 + 17 (12 monthly soil-water + 5 upstream storage). **Primary**, because D4 found the
  subset beats all 44 on ridge.
* ``expanded`` — 40 + 44. The **sensitivity**, and what a distance-based donor metric needs.

Jobs stay inside ``--budget-min`` and resume: the frozen ``MemberCache`` caches members and the script exits 75 to be
re-run, as round 4's lanes did.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

EXIT_RESUME = 75
THREADS = 4
# Reproduction-gate threshold, SYMMETRIC across both endpoints. Adopted by lead ruling 8de28ef452ef from the
# measured refit-noise distribution over all six folds (deviations entry 03; calibration record sha256
# 51e351db...fbcfba), NOT from the one fold that failed. Margin 1.353x over the largest observed max |d|
# (0.110889 C) and 1.439x over the largest observed RMS (0.013895 C).
#
# THIS IS A REPRODUCTION-GATE THRESHOLD AND NEVER A CLAIM THRESHOLD (ruling condition 3). No claim, margin, gate
# decision or label may cite it. It answers one question: is this code path the same recipe as the one that produced
# a known quantity.
TOL_MAX = 0.15             # max |d|, C, both endpoints
TOL_RMS = 0.02             # RMS |d|, C, both endpoints
# Fields compared for member-configuration identity. A configuration difference is a HARD failure at any value
# tolerance: comparing values alone cannot tell numerics from a code change, comparing the configuration can.
MEMBER_FIELDS = ("n_train", "n_inner", "best_iteration", "n_columns", "refit_rows", "grab_row_weight",
                 "max_rows_per_site", "grab_share")
# The three temperature members of the frozen G1c recipe, and the round-3 candidate file that records each.
MEMBER_REFS = (("inst", "T|1000|0.25", "derived_1000_0.25.json"),
               ("amp", "T|1000", "derived_1000_0.25.json"),
               ("direct", "T_mean|1000", "direct_1000.json"))
REFIT_OFFSET_DISCLOSURE = (
    "This code path's predictions differ from round-3 G1c's STORED predictions by a fixed, reproducible per-fold "
    "offset. It is NOT run-to-run non-determinism: two independent runs in this environment agree to every recorded "
    "digit on all six folds and both endpoints (deviations entry 04). The pattern - temp_c_mean affected in R1, R3 "
    "and R5, temp_c_7dadm in R2, neither in R4 and R6, and no fold showing both - is therefore a stable property of "
    "this path versus that artefact and will reproduce on every run here. THE CAUSE IS NOT ESTABLISHED: a library or "
    "interpreter version change since round 3 (2026-12-07/08), a platform or threading difference, and a benign "
    "code-path difference the 17 compared member fields do not capture are all consistent with it, and no round-3 or "
    "round-4 run record pins the interpreter or library versions, so the record cannot settle it. Round 4's "
    "weighted-grab-rows hypothesis (R4-D13) is contradicted: the weighted member's endpoint reproduces bit-exactly "
    "in five folds of six. The recipe itself is verified unchanged by member-configuration identity across 17 fields "
    "on all six folds. Because the path is deterministic here, any FUTURE difference in this environment is a real "
    "code change rather than noise.")


# The expanded attribute sets. RESTORED after an edit on 2026-12-16 deleted them along with the disclosure block they
# sat beside; see deviations entry 04. Lead ruling 01: the subset is PRIMARY and the 44-column set its sensitivity,
# and the two are not re-unified.
EXTRA = (["swc_pc_c%02d" % m for m in range(1, 13)]
         + ["tmp_dc_c%02d" % m for m in range(1, 13)]
         + ["riv_tc_usu", "riv_tc_csu", "lkv_mc_usu", "ria_ha_usu", "ria_ha_csu",
            "dis_m3_pmn", "dis_m3_pmx", "DIST_UP_KM", "DIST_DN_KM",
            "inu_pc_umn", "inu_pc_umx", "inu_pc_ult",
            "gla_pc_use", "wet_pc_ug2", "swc_pc_uyr", "cly_pc_cav", "slt_pc_uav", "soc_th_cav",
            "ele_mt_cmn", "ele_mt_cmx"])
SUBSET = ["swc_pc_c%02d" % m for m in range(1, 13)] + ["riv_tc_usu", "riv_tc_csu", "lkv_mc_usu",
                                                       "ria_ha_usu", "ria_ha_csu"]
CONFIGS = ("base40", "expanded", "expanded_subset")

def env_versions() -> dict:
    """Interpreter and key library versions, recorded on every run so a later round is not left guessing.

    Deviations entry 04: the differences against round-3's stored artefacts could not be attributed, because no
    round-3 or round-4 run record pins what was installed when those members were fitted."""
    import platform
    import sys

    out = {"python": sys.version.split()[0], "platform": platform.platform(),
           "executable": sys.executable}
    for mod in ("lightgbm", "numpy", "pandas", "scipy", "sklearn"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception as e:                      # noqa: BLE001 - reported, never swallowed
            out[mod] = f"<unavailable: {type(e).__name__}>"
    return out


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cpu_hours() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return (r.ru_utime + r.ru_stime) / 3600


def _write_atomic(path, obj) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str))
    os.replace(tmp, path)
    return _sha(path)


def expanded_static(r, cols_wanted, paths, log=print):
    """A copy of the pool's static frame with ``cols_wanted`` appended from the US RiverATLAS extract.

    The join resolves the pool's bare USGS numbers against the extract's site-registry keys and REFUSES a partial
    join: a partial one would silently bias the expanded description toward the sites that happen to match."""
    import pandas as pd

    atlas = pd.read_parquet(paths.PROCESSED / "hydromet_sota" / "riveratlas_us_sites.parquet")
    atlas = atlas.drop_duplicates("site_key").set_index("site_key")
    ak = set(atlas.index.astype(str))

    def _resolve(s):
        for c in (s, "USGS-" + s, "USGS-0" + s):
            if c in ak:
                return c
        return None

    mapped = [_resolve(str(s)) for s in r.sites]
    if any(m is None for m in mapped):
        raise SystemExit("the RiverATLAS extract does not join every pool site; refusing a partial join")
    missing = [c for c in cols_wanted if c not in atlas.columns]
    if missing:
        raise SystemExit(f"RiverATLAS columns absent: {missing}")
    add = atlas.reindex(pd.Index(mapped))[list(cols_wanted)].astype("float64")
    add.index = r.static.index
    dup = [c for c in cols_wanted if c in r.static.columns]
    if dup:
        raise SystemExit(f"column(s) already in the stamped static block: {dup}")
    out = r.static.copy()
    for c in cols_wanted:
        out[c] = add[c].to_numpy()
    log(f"[r5s] static block {r.static.shape[1]} -> {out.shape[1]} columns (+{len(cols_wanted)})")
    return out


def member_identity(members, fold, paths, log=print) -> dict:
    """Compare this run's member configuration with round-3 G1c's candidate records for the SAME fold.

    This is the half of the gate that distinguishes numerics from a code difference, and it is a hard failure at any
    value tolerance. Only fields recorded on BOTH sides are compared, and the count of compared fields is reported so
    the denominator is explicit rather than implied."""
    cdir = paths.RUNS_ROOT / "hydromet" / "round3" / "loro" / "g1c" / fold / "s0" / "cand"
    out = {"reference_dir": str(cdir), "members": {}, "n_fields_compared": 0, "passed": True}
    for grp, key, fname in MEMBER_REFS:
        fp = cdir / fname
        if not fp.is_file():
            out["members"][f"{grp}/{key}"] = {"status": "reference file absent", "passed": False}
            out["passed"] = False
            continue
        ref = (json.loads(fp.read_text()).get("members", {}).get(grp, {}) or {}).get(key)
        mine = (members.get(grp, {}) or {}).get(key)
        if ref is None or mine is None:
            out["members"][f"{grp}/{key}"] = {"status": f"member absent (ref={ref is not None}, "
                                                        f"run={mine is not None})", "passed": False}
            out["passed"] = False
            continue
        shared = [f for f in MEMBER_FIELDS if f in ref and f in mine]
        diffs = {f: {"reference": ref[f], "run": mine[f]} for f in shared if ref[f] != mine[f]}
        out["members"][f"{grp}/{key}"] = {"fields_compared": shared, "n_fields_compared": len(shared),
                                          "differences": diffs, "passed": not diffs,
                                          "reference_file": fname}
        out["n_fields_compared"] += len(shared)
        if diffs:
            out["passed"] = False
        log(f"[r5s] member {grp}/{key}: {len(shared)} field(s) compared -> "
            f"{'identical' if not diffs else f'DIFFER {list(diffs)}'}")
    return out


def gate_compare(pred, members, fold, paths, log=print) -> dict:
    """Compare a base40 refit with round-3 G1c's registered predictions AND configuration for the fold.

    The gate passes only if BOTH hold: every endpoint within the symmetric value tolerance, and the member
    configuration identical."""
    ref_p = paths.RUNS_ROOT / "hydromet" / "round3" / "loro" / "g1c" / fold / "s0" / "pred_scored.npz"
    man = json.loads((paths.RUNS_ROOT / "hydromet" / "round3" / "gates" / "k2_input_manifest.json").read_text())
    want = {(f["model"], f["fold"]): f["sha256"] for f in man["files"]}
    got = _sha(ref_p)
    if got != want[("g1c", fold)]:
        raise SystemExit(f"{ref_p}: sha256 differs from the K2 input manifest")
    z = np.load(ref_p)
    out = {"reference": str(ref_p), "reference_sha256": got,
           "tolerances": {"max_abs_diff_c": TOL_MAX, "rms_abs_diff_c": TOL_RMS, "symmetric": True,
                          "authority": "lead ruling 8de28ef452ef, calibrated from the six-fold refit-noise "
                                       "distribution (deviations entry 03)",
                          "is_a_claim_threshold": False,
                          "never_cited_by": "any claim, margin, gate decision or label (ruling condition 3)"},
           "refit_offset_disclosure": REFIT_OFFSET_DISCLOSURE, "env_versions": env_versions()}
    values_ok = True
    for key in ("tw", "d7"):
        a, b = np.asarray(pred[key], "float64"), np.asarray(z[key], "float64")
        if a.shape != b.shape:
            raise SystemExit(f"{key}: shape {a.shape} vs reference {b.shape}")
        m = np.isfinite(a) & np.isfinite(b)
        d = np.abs(a[m] - b[m])
        mx = float(d.max()) if d.size else float("nan")
        rms = float(np.sqrt((d ** 2).mean())) if d.size else float("nan")
        same_mask = bool((np.isfinite(a) == np.isfinite(b)).all())
        passed = (mx <= TOL_MAX + 1e-12) and (rms <= TOL_RMS + 1e-12) and same_mask
        values_ok &= passed
        out[key] = {"n_compared": int(m.sum()), "max_abs_diff_c": mx, "rms_abs_diff_c": rms,
                    "finite_masks_identical": same_mask, "passed": bool(passed)}
        log(f"[r5s] gate {key}: max|d| {mx:.6g} C (<= {TOL_MAX}), RMS {rms:.6g} C (<= {TOL_RMS}), "
            f"masks identical {same_mask} -> {'PASS' if passed else 'FAIL'}")
    mi = member_identity(members, fold, paths, log=log)
    out["member_identity"] = mi
    out["values_passed"] = bool(values_ok)
    out["passed"] = bool(values_ok and mi["passed"])
    log(f"[r5s] gate: values {'PASS' if values_ok else 'FAIL'}, member configuration "
        f"{'identical' if mi['passed'] else 'DIFFERS'} ({mi['n_fields_compared']} fields) -> "
        f"{'PASS' if out['passed'] else 'FAIL'}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, choices=CONFIGS)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget-min", type=float, default=105.0, help="<= 2 h per job; exit 75 to resume")
    a = ap.parse_args()

    t0 = time.time()
    import yaml

    from sentinel.core import paths
    from sentinel.hydromet_sota.gso_mt import data as VD
    from sentinel.hydromet_sota.gso_mt import gbm_ref as G
    from sentinel.hydromet_sota.gso_mt import runner as VR
    from sentinel.hydromet_sota.r3 import gbm_c as GC
    from sentinel.hydromet_sota.r3 import rtd as RT
    from sentinel.hydromet_sota.r4 import pigbm as PG
    from sentinel.hydromet_sota.r5 import pins as P5

    entry_sha, _, entry_row = P5.verify_entry(must_pin=[P5.rel_of(__file__)])
    rdir = paths.RUNS_ROOT / "hydromet" / "round5" / "loro" / a.config / a.fold / f"s{a.seed}"
    rdir.mkdir(parents=True, exist_ok=True)
    gate_dir = paths.RUNS_ROOT / "hydromet" / "round5" / "loro" / "base40" / a.fold / f"s{a.seed}"

    # reproduce-before-you-report: an expanded run needs a PASSING gate for its own fold first
    if a.config != "base40":
        gp = gate_dir / "gate_repro.json"
        if not gp.is_file():
            raise SystemExit(f"no reproduction gate for {a.fold}: run --config base40 --fold {a.fold} first "
                             "(reproduce-before-you-report; erratum e8c2c99778e4)")
        if not json.loads(gp.read_text()).get("passed"):
            raise SystemExit(f"the reproduction gate for {a.fold} did not pass: refusing to produce a new number "
                             "from a code path that has not reproduced a known one")
        print(f"[r5s] reproduction gate for {a.fold}: PASSED (record {gp})", flush=True)

    base = yaml.safe_load((VR.CFG_DIR / "gbm.yaml").read_text())
    lcfg = G.lgbm_config(base["lgbm"], n_jobs=THREADS)
    print(f"[r5s] config {a.config}, fold {a.fold}, seed {a.seed}; loading the pinned round-3 pool", flush=True)
    r = RT.load_r3_v2()
    print(f"[r5s] pool loaded, {time.time()-t0:.0f}s", flush=True)

    n_base = r.static.shape[1]
    if a.config == "expanded":
        r.static = expanded_static(r, EXTRA, paths)
    elif a.config == "expanded_subset":
        r.static = expanded_static(r, SUBSET, paths)

    v2f, es_idx, scored = RT.fold_v2(r, a.fold, "fixed")
    fs, _ = GC.variant_featureset("g1c", r, v2f, lcfg, a.seed, te_prior=base.get("te_prior"))
    T = len(r.v2.data.dates)
    scales = VD.fit_scales(v2f)
    cache = G.MemberCache(rdir / "cache", deadline=t0 + a.budget_min * 60)
    try:
        ref = G.GBMRef(f"r5.{a.config}", lcfg, grid=GC.GRID3, seed=a.seed, fixed=PG.temp_fixed())
        ref.fit(v2f, fs, scales, log=lambda m: print(m, flush=True), cache=cache)
    except G.ResumeNeeded:
        print(f"[r5s] budget reached; exit {EXIT_RESUME} to resume", flush=True)
        return EXIT_RESUME
    p = GC.predict_scored(ref, fs, scored, T)

    info = {"pre_review": True, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
            "config": a.config, "fold": a.fold, "seed": a.seed, "lgbm_threads": THREADS,
            "n_static_columns": int(r.static.shape[1]), "n_static_columns_stamped": int(n_base),
            "n_feature_columns": len(fs.columns()), "frozen_recipe": "r3.gbm_c variant g1c, pigbm.temp_fixed()",
            "no_frozen_code_modified": True, "refit_offset_disclosure": REFIT_OFFSET_DISCLOSURE, "env_versions": env_versions(), "cpu_h": cpu_hours(), "wall_h": (time.time() - t0) / 3600,
            **G.strip_scores(ref.info)}

    if a.config == "base40":
        gate = gate_compare(p, G.strip_scores(ref.info).get("members", {}) or ref.info.get("members", {}),
                            a.fold, paths)
        gate.update({"config": a.config, "fold": a.fold, "seed": a.seed,
                     "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
                     "n_feature_columns": len(fs.columns()), "cpu_h": info["cpu_h"]})
        gsha = _write_atomic(gate_dir / "gate_repro.json", gate)
        print(f"[r5s] gate record {gate_dir/'gate_repro.json'} sha256 {gsha}", flush=True)
        if not gate["passed"]:
            print("[r5s] REPRODUCTION GATE FAILED: no prediction is written and no expanded run may proceed.",
                  file=sys.stderr, flush=True)
            return 2
        print("[r5s] reproduction gate PASSED", flush=True)

    dates = np.asarray(r.v2.data.dates.values.astype("datetime64[D]"))
    np.savez_compressed(rdir / "pred_scored.npz", sites=np.array([r.sites[i] for i in scored]), dates=dates,
                        tw=p["tw"], d7=p["d7"])
    info["pred_sha256"] = _sha(rdir / "pred_scored.npz")
    _write_atomic(rdir / "info.json", info)
    print(f"[r5s] done: {rdir}  cpu_h {info['cpu_h']:.2f}  columns {info['n_feature_columns']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
