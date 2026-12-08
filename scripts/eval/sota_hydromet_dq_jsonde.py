#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Discharge-input step 1: the bar-facing claim-form J_sonde, produced by **the code and rows that produced G1's
figure** (discharge-entry lead ruling 2 of 2026-11-14; ``stop_rule.json`` "computed_by": NOT by M6).

    python -B scripts/eval/sota_hydromet_dq_jsonde.py --reproduce                    # anyone: a check, no new number
    python -B scripts/eval/sota_hydromet_dq_jsonde.py --score --i-am-the-lead [--register]   # the lead only

Path (identical to ``scripts/eval/sota_hydromet_v2_inner.py table --rescore``, imported read-only):
``gso_mt.runner.assert_released`` → ``gso_mt.data.load_v2_train(grab=True, require_pins=True)`` →
``fit_scales`` → ``standardise_labels`` → ``gso_mt.criterion.j_sonde`` on the pinned pool's 256 inner sonde sites.

* ``--reproduce`` recomputes two REGISTERED values from their saved ``inner_pred.npz`` — G1 (``g1.sel_s0``, row
  ``bb41e4263398``) and P (``p.fixed_s0``, row ``bf99badf22c4``) — and refuses unless both agree to 1e-4 relative
  (the ``table --rescore`` tolerance). It writes nothing and produces no new number.
* ``--score`` (refused without ``--i-am-the-lead``) places the construction-(b) member predictions of
  ``discharge_input_v1/dq_members_b`` into the DAILY layout (temperature endpoints from the air2stream member, DO
  endpoints from its DO-ratio member), first repeats the reproduction check, then computes J_sonde for the unscaled
  pathway and for the flow-scaled pathway of each Q̂ seed (0, 1, 2), compares the 3-seed mean with the bar read from
  ``stop_rule.json`` and, with ``--register``, writes the rows the stop rule requires.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

REPRO = {"g1.sel_s0": ("g1/g1_sel_s0", "bb41e4263398", 0.10800033514476627),
         "p.fixed_s0": ("p/p_fixed", "bf99badf22c4", 0.1454423467807805)}
TRAVEL = ("the inner split is a DEVELOPMENT cell in which every compared model - ours and every reference - is fitted "
          "and selected; no number from it estimates generalisation for any of them")


def _js(C, sc, Yd, ii, daily):
    return C.j_sonde((daily[:, :, :7] - sc.label_mean[:7]) / sc.label_std[:7], Yd[ii][:, :, :7], sc.crit_factor())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reproduce", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--i-am-the-lead", action="store_true")
    ap.add_argument("--register", action="store_true")
    a = ap.parse_args()
    if a.score and not a.i_am_the_lead:
        raise SystemExit("stop_rule.json: the claim-form J_sonde is computed by the lead's scorer, not by M6")
    from sentinel.core import paths
    from sentinel.core.registry import file_sha256, log_result
    from sentinel.core.runlog import TrainingRun
    from sentinel.hydromet_sota import runner as SR
    from sentinel.hydromet_sota.gso_mt import criterion as C
    from sentinel.hydromet_sota.gso_mt import data as VD
    from sentinel.hydromet_sota.gso_mt import runner as VR
    from sentinel.models.hydromet import evaluate as E

    stamp = VR.assert_released("discharge-input claim-form J_sonde")
    rel = VR.release_fields(stamp, reader=VR.POOL_READER)
    v2 = VD.load_v2_train(grab=True, require_pins=True)
    VR.assert_pool_read({"_release": rel}, v2)
    sc = VD.fit_scales(v2)
    Yd, _inst, _ = VD.standardise_labels(v2, sc)
    ii = v2.inner_idx
    rep = {}
    for label, (rel_dir, rid, want) in REPRO.items():
        z = np.load(VR.ROOT / rel_dir / "inner_pred.npz")
        if int(z["n_inner"]) != len(ii) or str(z["date_start"]) != str(v2.data.dates[0].date()):
            raise SystemExit(f"{label}: inner predictions are not on the pinned pool's inner rows")
        got = _js(C, sc, Yd, ii, z["daily"])["j_sonde"]
        ok = abs(got - want) <= 1e-4 * max(1.0, abs(want))
        rep[label] = {"row": rid, "registered": want, "recomputed": got, "agrees": ok}
        print(f"[repro] {label} (row {rid}): registered {want:.6f} recomputed {got:.6f} agrees {ok}")
    if not all(r["agrees"] for r in rep.values()):
        raise SystemExit("reproduction failed: this path is not the one that produced G1's figure; stop")
    if not a.score:
        return 0
    root = SR.ROOT / "discharge_input_v1"
    sr = json.loads((root / "stop_rule.json").read_text())
    bar = float(sr["bar"]["value"])
    pdir = root / "dq_members_b" / "predictions"
    T = len(v2.data.dates)
    allt = np.arange(T)

    def daily_of(temp_member, do_member):
        out = np.full((len(ii), T, len(VD.DAILY)), np.nan, dtype="float64")
        for v, key in VD.PRIMARY.items():
            pf = E.load_predictions(pdir / f"{temp_member if v.startswith('temp') else do_member}__inner.npz")
            if sorted(pf["sites"]) != sorted(v2.data.sites[i] for i in ii):
                raise SystemExit("member inner sites differ from the pinned pool's inner sites")
            out[:, :, VD.DAILY.index(key)] = E.align_predictions(pf, v2.data, ii, allt)[v]
        return out

    res = {"bar": bar, "reproduction": rep, "travelling_sentence": TRAVEL, "release": rel, "pathways": {}}
    with TrainingRun("M6-hydromet", "M6SOTA/discharge_input_v1 claim-form J_sonde (lead)", config={"bar": bar},
                     data=["hydromet_sota_v2 pinned pool"], plan_ref="discharge-entry lead ruling 2 (2026-11-14)",
                     iteration="round3", artifacts_dir=str(root)) as run:
        js_u = _js(C, sc, Yd, ii, daily_of("dq_air2stream_regional_ws", "dq_dosat_ratio[air2stream_regional]_ws"))
        res["pathways"]["unscaled"] = js_u
        seeds = {}
        for k in (0, 1, 2):
            seeds[k] = _js(C, sc, Yd, ii, daily_of(f"dq_air2stream_q_regional_ws_s{k}",
                                                    f"dq_dosat_ratio[air2stream_q_regional]_ws_s{k}"))
        res["pathways"]["flow_scaled"] = seeds
        mean3 = float(np.mean([seeds[k]["j_sonde"] for k in (0, 1, 2)]))
        res["flow_scaled_3seed_mean"], res["bar_met"] = mean3, bool(mean3 <= bar)
        run.metric("flow_scaled_3seed_j_sonde", mean3)
        (root / "claim_form_jsonde.json").write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps({k: res[k] for k in ("bar", "flow_scaled_3seed_mean", "bar_met")}, indent=1))
        if a.register:
            ex = {"qhat_provenance": "qhat_clean_stop", "bar": bar, "bar_met": res["bar_met"],
                  "entry_sha256": file_sha256(paths.REPO_ROOT / sr["entry"]["file"]),
                  "stop_rule_sha256": file_sha256(root / "stop_rule.json"), "prereg_snapshot_row": "e5204edddc21",
                  "reproduction": rep, "release": rel, "travelling_sentence": TRAVEL}
            common = dict(workstream="M6-hydromet", experiment="M6SOTA/discharge_input_v1", metric="J_sonde",
                          split="inner (train-role inner groups x train block)", artifacts=[str(root)])
            log_result(**common, model="dq_unscaled (construction b)", value=js_u["j_sonde"], notes=TRAVEL,
                       extra={**ex, "by_target": js_u["by_target"], "n_cells": js_u["n_cells"]})
            for k in (0, 1, 2):
                log_result(**common, model=f"dq_flow_scaled_s{k} (construction b)", value=seeds[k]["j_sonde"],
                           notes=TRAVEL, extra={**ex, "seed": k, "by_target": seeds[k]["by_target"],
                                                "n_cells": seeds[k]["n_cells"]})
            log_result(**common, model="dq_flow_scaled 3-seed mean (construction b): claim form", value=mean3,
                       notes=f"bar {bar}; met {res['bar_met']}. {TRAVEL}", extra=ex)
    return 0


if __name__ == "__main__":
    sys.exit(main())
