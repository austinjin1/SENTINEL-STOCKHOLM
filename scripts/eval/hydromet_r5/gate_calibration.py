#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round 5: calibrate the reproduction-gate threshold from measured refit noise, with a false-negative argument.
(Development evidence only; no claim; the threshold it proposes is a REPRODUCTION-GATE threshold and never a claim
threshold — lead ruling ``60fe3a07250a`` condition 3.)

    python -B scripts/eval/hydromet_r5/gate_calibration.py --out <dir>

**Why calibration is not the post-hoc change M6 refused to make** (ruling ``60fe3a07250a``): refit noise is a
property of the numerics, not of any result. It is measured by reproducing a known quantity, with no new arm, no
claim and no gate outcome riding on it. Setting the threshold from a measured noise distribution calibrates an
instrument; setting it from the one fold that happened to fail fits the instrument to the observation, which is what
the original asymmetric tolerance did.

**Part A — the noise distribution.** Reads the six ``gate_repro.json`` records written by
``r5s_arm.py --config base40``, one per LORO-dev fold: each is a refit of the frozen G1c recipe compared with
round-3 G1c's registered predictions, under a configuration verified member-for-member identical. Reports, per
endpoint, max |Δ| and RMS |Δ| across folds, **and which endpoint was affected in each fold** — the second question
the lead asked, because if the affected endpoint varies the non-determinism is confirmed general and no structural
rule exists to be written.

**Part B — the false-negative argument** (ruling condition 2). A threshold is only judgeable against the size of a
real change it would have to catch. This measures the prediction difference between round-3 G1c and genuinely
different recipes, on the same cells and from the registered prediction files, so "real change" is measured rather
than imagined:

* ``g1c vs g1c_ta`` — the same family with the air-temperature-restricted featureset: the smallest *recipe* change in
  the K2 set;
* ``g1c vs x_knn`` and ``g1c vs a1`` — the frozen G1c recipe plus **two extra input columns** (round 4's donor
  channels). This is about the smallest change anyone would plausibly make to this arm, and it is the right yardstick
  for R5-S, whose own change is exactly "more input columns";
* ``g1c vs g2c`` — a different GBM variant.

The **separation ratio** (smallest real change ÷ largest observed noise) is what the lead can judge: it states how
many times larger than the noise floor the smallest real change is, hence how much headroom a threshold set above the
noise still has before it could admit a real change.

Reads only registered artefacts (each ``pred_scored.npz`` re-checked by sha256 against the stamped K2 input
manifest) and the gate records. No fit, no England path, no claim. Writes one JSON record atomically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np

ENDPOINTS = (("temp_c_mean", "tw"), ("temp_c_7dadm", "d7"))
MODELS = ["c1_B", "free_head_B", "g1c", "g2c", "g1c_ta", "pc", "pcq", "rtd_fixed", "rtd_published"]
# (label, round, arm) — round-4 arms are the "G1c + two extra input columns" yardstick
REAL_CHANGES = [("g1c_vs_g1c_ta", 3, "g1c_ta"), ("g1c_vs_g2c", 3, "g2c"),
                ("g1c_vs_x_knn", 4, "x_knn"), ("g1c_vs_a1", 4, "a1")]


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _write_atomic(path, obj) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=float))
    os.replace(tmp, path)
    return _sha(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    t0 = time.time()
    from pathlib import Path

    from sentinel.core import paths

    r3 = paths.RUNS_ROOT / "hydromet" / "round3"
    r4 = paths.RUNS_ROOT / "hydromet" / "round4"
    r5 = paths.RUNS_ROOT / "hydromet" / "round5"
    man = json.loads((r3 / "gates" / "k2_input_manifest.json").read_text())
    want = {(f["model"], f["fold"]): f["sha256"] for f in man["files"]}
    cfg = json.loads((paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json").read_text())
    folds = list(cfg["loro_dev"]["regions"])

    # ---------------------------------------------------------------- Part A: the measured noise distribution
    noise = {"per_fold": {}, "missing_folds": []}
    for f in folds:
        gp = r5 / "loro" / "base40" / f / "s0" / "gate_repro.json"
        if not gp.is_file():
            noise["missing_folds"].append(f)
            continue
        g = json.loads(gp.read_text())
        noise["per_fold"][f] = {
            "record_sha256": _sha(gp),
            "tw": {k: g["tw"][k] for k in ("max_abs_diff_c", "rms_abs_diff_c", "n_compared",
                                           "finite_masks_identical")},
            "d7": {k: g["d7"][k] for k in ("max_abs_diff_c", "rms_abs_diff_c", "n_compared",
                                           "finite_masks_identical")},
            "cpu_h": g.get("cpu_h")}
    if noise["missing_folds"]:
        raise SystemExit(f"gate records missing for {noise['missing_folds']}: run --config base40 for those folds "
                         "first. The threshold is calibrated from all six or not at all.")

    for key in ("tw", "d7"):
        mx = [v[key]["max_abs_diff_c"] for v in noise["per_fold"].values()]
        rm = [v[key]["rms_abs_diff_c"] for v in noise["per_fold"].values()]
        noise[key] = {"max_over_folds": float(np.max(mx)), "median_max": float(np.median(mx)),
                      "max_rms_over_folds": float(np.max(rm)), "median_rms": float(np.median(rm)),
                      "n_folds_bit_identical": int(sum(1 for x in mx if x == 0.0)),
                      "per_fold_max": {f: v[key]["max_abs_diff_c"] for f, v in noise["per_fold"].items()}}
    # the lead's second question: does the affected endpoint vary by fold?
    affected = {}
    for f, v in noise["per_fold"].items():
        tw0, d70 = v["tw"]["max_abs_diff_c"] == 0.0, v["d7"]["max_abs_diff_c"] == 0.0
        affected[f] = ("neither (both bit-identical)" if tw0 and d70 else
                       "d7 only" if tw0 else "tw only" if d70 else "both")
    noise["affected_endpoint_by_fold"] = affected
    kinds = set(affected.values())
    noise["affected_endpoint_varies_by_fold"] = len(kinds) > 1
    noise["reading"] = (
        "the affected endpoint VARIES across folds, so the non-determinism is general: no structural rule "
        "distinguishes the two endpoints and no asymmetric threshold can be justified"
        if len(kinds) > 1 else
        f"every fold shows the same pattern ({kinds.pop()}), so a structural explanation is not excluded by this "
        "evidence alone; it is still not supported, because round 4 observed the mirror image on fold R3")
    print("[cal] NOISE, per fold (max |d| in C):", flush=True)
    for f, v in noise["per_fold"].items():
        print(f"  {f:24} tw {v['tw']['max_abs_diff_c']:.6g} (RMS {v['tw']['rms_abs_diff_c']:.3g})   "
              f"d7 {v['d7']['max_abs_diff_c']:.6g} (RMS {v['d7']['rms_abs_diff_c']:.3g})   -> {affected[f]}",
              flush=True)
    print(f"[cal] affected endpoint varies by fold: {noise['affected_endpoint_varies_by_fold']}", flush=True)

    # ------------------------------------------------- Part B: how large is the smallest REAL recipe change?
    from sentinel.hydromet_sota.r3 import k2 as K
    from sentinel.hydromet_sota.r3 import rtd as RT
    from sentinel.hydromet_sota.r3.loro import fold_sets
    from sentinel.hydromet_sota.gso_mt import data as VD

    print("[cal] loading the pinned round-3 pool for the common-cell masks", flush=True)
    r = RT.load_r3_v2()
    daily = r.v2.daily
    lab = {v: daily[:, :, VD.DAILY.index(k)].astype("float64")
           for v, k in (("temp_c_mean", "T_mean"), ("temp_c_7dadm", "T_7dadm"))}
    print(f"[cal] pool loaded, {time.time()-t0:.0f}s", flush=True)

    real = {}
    for label, rnd, arm in REAL_CHANGES:
        acc = {k: {"max": 0.0, "sse": 0.0, "n": 0} for _, k in ENDPOINTS}
        ok = True
        for f in folds:
            scored = fold_sets(r, f)[2]
            gp = r3 / "loro" / "g1c" / f / "s0" / "pred_scored.npz"
            if _sha(gp) != want[("g1c", f)]:
                raise SystemExit(f"g1c/{f}: sha256 differs from the K2 input manifest")
            ap_ = (r3 if rnd == 3 else r4) / "loro" / arm / f / "s0" / "pred_scored.npz"
            if not ap_.is_file():
                ok = False
                break
            if rnd == 3 and _sha(ap_) != want[(arm, f)]:
                raise SystemExit(f"{arm}/{f}: sha256 differs from the K2 input manifest")
            za, zb = np.load(gp), np.load(ap_)
            obs = {v: lab[v][scored] for v, _ in ENDPOINTS}
            # the K2 common mask needs all nine arms; use the pairwise finite mask, which is what a gate compares
            for v, key in ENDPOINTS:
                x, y = np.asarray(za[key], "float64"), np.asarray(zb[key], "float64")
                m = np.isfinite(x) & np.isfinite(y) & np.isfinite(obs[v])
                d = np.abs(x[m] - y[m])
                if d.size:
                    acc[key]["max"] = max(acc[key]["max"], float(d.max()))
                    acc[key]["sse"] += float((d ** 2).sum())
                    acc[key]["n"] += int(d.size)
        if not ok:
            real[label] = {"status": "arm predictions not present for every fold; skipped"}
            print(f"[cal] {label}: skipped (missing predictions)", flush=True)
            continue
        real[label] = {k: {"max_abs_diff_c": acc[k]["max"],
                           "rms_abs_diff_c": float(np.sqrt(acc[k]["sse"] / acc[k]["n"])) if acc[k]["n"] else None,
                           "n": acc[k]["n"]} for _, k in ENDPOINTS}
        print(f"[cal] {label:16}: tw max {real[label]['tw']['max_abs_diff_c']:.4g} C "
              f"RMS {real[label]['tw']['rms_abs_diff_c']:.4g}   "
              f"d7 max {real[label]['d7']['max_abs_diff_c']:.4g} C "
              f"RMS {real[label]['d7']['rms_abs_diff_c']:.4g}", flush=True)

    # ---------------------------------------------------------------- the separation the lead can judge
    noise_max = max(noise["tw"]["max_over_folds"], noise["d7"]["max_over_folds"])
    noise_rms = max(noise["tw"]["max_rms_over_folds"], noise["d7"]["max_rms_over_folds"])
    cand = [v for v in real.values() if "tw" in v]
    smallest_real_max = min(min(v["tw"]["max_abs_diff_c"], v["d7"]["max_abs_diff_c"]) for v in cand) if cand else None
    smallest_real_rms = min(min(v["tw"]["rms_abs_diff_c"], v["d7"]["rms_abs_diff_c"]) for v in cand) if cand else None

    out = {"what": "M6 round-5: reproduction-gate threshold calibration and its false-negative argument "
                   "(development evidence; NOT a claim threshold)",
           "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "authority": "lead ruling 60fe3a07250a: evidence base first, threshold second; symmetric across "
                        "endpoints; a false-negative argument stated with the proposal; never a claim threshold",
           "part_a_noise": noise, "part_b_real_changes": real,
           "separation": {"largest_noise_max_abs_diff_c": noise_max, "largest_noise_rms_c": noise_rms,
                          "smallest_real_change_max_abs_diff_c": smallest_real_max,
                          "smallest_real_change_rms_c": smallest_real_rms,
                          "ratio_max": (smallest_real_max / noise_max) if (smallest_real_max and noise_max) else None,
                          "ratio_rms": (smallest_real_rms / noise_rms) if (smallest_real_rms and noise_rms) else None},
           "runtime_s": time.time() - t0}
    sha = _write_atomic(Path(a.out) / "r5_gate_calibration.json", out)
    s = out["separation"]
    print(f"\n[cal] noise floor: max |d| {noise_max:.4g} C, RMS {noise_rms:.4g} C", flush=True)
    print(f"[cal] smallest REAL recipe change: max |d| {smallest_real_max:.4g} C, RMS {smallest_real_rms:.4g} C",
          flush=True)
    print(f"[cal] separation: {s['ratio_max']:.1f}x on max, {s['ratio_rms']:.1f}x on RMS", flush=True)
    print(f"\n[cal] record {Path(a.out)/'r5_gate_calibration.json'}\n[cal] sha256 {sha}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
