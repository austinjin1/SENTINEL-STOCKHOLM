# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""D7 decision rule and look orchestration (lead ruling D7-4, 2026-11-12).

Every test here kills a mutant the independent pre-test review found surviving: the seed rule dropped, the interval
rule dropped, the Holm rule dropped, `claim_met` taken from the pooled decision, a fit on train + val + test, the
seal removed, the abort removed, and MSST dropped from either comparator family. The two that would manufacture a
positive result on this track — the pooled decision and a missing MSST — are tested first.
"""
import json

import numpy as np
import pandas as pd
import pytest

import sentinel.core.runlog as RL
from sentinel.models.downstream import common as C
from sentinel.models.downstream import troutrefuge as TT
from sentinel.models.downstream import troutrefuge_test as TE
from sentinel.models.downstream import troutrefuge_transfer as TX

SIX = ["rf_occupancy_incumbent", "mast_rule", "msst_rule", "airwater_rule", "feature_matched_rf", "x_simple"]


def _p(diff, lo, hi, p, seeds=(0.01, 0.02, 0.03)):
    return {"diff": diff, "ci_low": lo, "ci_high": hi, "p_value": p, "per_seed_diff": list(seeds)}


def _all_winning():
    return {b: _p(0.05, 0.02, 0.08, 0.0) for b in SIX}


# --------------------------------------------------------------------------- _decide: the claim rule
def test_a_clean_win_is_a_claim():
    d = TE._decide(_all_winning(), SIX)
    assert d["claim_met"] and d["label"] == "beats incumbents"
    assert d["holm_ok"] and d["all_ci_exclude_zero"] and d["seed_rule_ok"]
    assert d["alpha"] == 0.025 and d["m"] == 6


def test_the_seed_rule_is_not_optional():
    """Mutant: the per-seed condition dropped. One seed with the wrong sign must sink the claim."""
    paired = _all_winning()
    paired["msst_rule"] = _p(0.05, 0.02, 0.08, 0.0, seeds=(0.03, -0.001, 0.02))
    d = TE._decide(paired, SIX)
    assert not d["seed_rule_ok"] and not d["claim_met"]
    assert d["label"] == "competitive"                     # not a loss either: no comparator is significantly better


def test_the_interval_rule_is_not_optional():
    """Mutant: the 'CI excludes 0' condition dropped. A p-value alone must not carry a claim."""
    paired = _all_winning()
    paired["rf_occupancy_incumbent"] = _p(0.02, -0.001, 0.05, 0.0)
    d = TE._decide(paired, SIX)
    assert d["holm_ok"] and not d["all_ci_exclude_zero"] and not d["claim_met"]


def test_the_holm_correction_is_not_optional():
    """Mutant: Holm dropped. Six nominally significant p-values must not all survive at 2.5 %."""
    paired = {b: _p(0.05, 0.02, 0.08, 0.02) for b in SIX}   # each p = 0.02 < 0.05 but Holm's first step is 0.025/6
    d = TE._decide(paired, SIX)
    assert not d["holm_ok"] and not d["claim_met"]
    assert d["p_values"]["msst_rule"] == 0.02


def test_the_family_is_tested_at_two_and_a_half_percent_not_five():
    """Bonferroni over the two tracks (lead ruling 2): a family that would pass at 5 % must fail at 2.5 %."""
    paired = {b: _p(0.05, 0.02, 0.08, 0.006) for b in SIX}   # Holm's first step: 0.05/6 = 0.0083 passes, 0.025/6 = 0.0042 does not
    assert TE.ALPHA == 0.025
    from sentinel.eval import bootstrap as B
    at5 = B.holm_bonferroni({b: v["p_value"] for b, v in paired.items()}, alpha=0.05)
    assert all(at5.values())                               # the same family passes at 5 %
    assert not TE._decide(paired, SIX)["claim_met"]        # and fails on this track's budget


# --------------------------------------------------------------------------- _decide: the losing verdict (D7-3)
def test_a_comparator_significantly_better_is_a_negative_not_competitive():
    paired = _all_winning()
    paired["msst_rule"] = _p(-0.023, -0.078, -0.004, 0.02, seeds=(-0.02, -0.03, -0.02))
    d = TE._decide(paired, SIX)
    assert d["label"] == "negative"
    assert d["comparators_significantly_better"] == ["msst_rule"]
    assert d["comparators_ahead_on_every_seed"] == ["msst_rule"]
    assert not d["claim_met"]


def test_a_loss_is_never_harder_to_declare_than_a_win():
    """The losing direction is deliberately not Holm-corrected: p = 0.02 would not survive Holm at 2.5 %."""
    paired = {b: _p(0.05, 0.02, 0.08, 0.02) for b in SIX}
    paired["rf_occupancy_incumbent"] = _p(-0.03, -0.06, -0.002, 0.02)
    d = TE._decide(paired, SIX)
    # Holm at 2.5 % rejects nothing here (its first step is 0.0042), so a corrected loss would go unsaid; uncorrected
    # it is said.
    assert not any(d["reject"].values()) and not d["holm_ok"]
    assert d["label"] == "negative" and d["comparators_significantly_better"] == ["rf_occupancy_incumbent"]


def test_the_observed_transfer_pattern_is_competitive_not_a_claim():
    """The real validation numbers: MSST ahead on the point estimate but its interval spans 0."""
    paired = {"rf_occupancy_incumbent": _p(0.0198, -0.0091, 0.0509, 0.111),
              "mast_rule": _p(0.0208, -0.0327, 0.0634, 0.387),
              "msst_rule": _p(-0.0231, -0.0782, 0.0276, 0.308, seeds=(-0.0239, -0.0272, -0.024)),
              "airwater_rule": _p(0.1031, 0.0496, 0.1587, 0.0),
              "feature_matched_rf": _p(0.0159, -0.0131, 0.0477, 0.213),
              "x_simple": _p(0.1270, 0.0541, 0.1905, 0.0)}
    d = TE._decide(paired, SIX)
    assert not d["claim_met"] and d["label"] == "competitive"
    assert d["comparators_significantly_better"] == []
    assert d["comparators_ahead_on_every_seed"] == ["msst_rule"]      # recorded even where the interval spans 0
    assert sum(d["reject"].values()) == 2


# --------------------------------------------------------------------------- the comparator families (D7-4)
def test_msst_cannot_be_dropped_from_either_family():
    """Mutant: MSST removed. It is the comparator that actually beats the challenger on the transfer track."""
    pred = _fake_pred()
    main = TE.score_main(pred, mode="dryrun", split_sha="x", manifests=())
    tr = TE.score_transfer(pred, mode="dryrun", split_sha="x", manifests=())
    for got in (main["comparators"], tr["comparators"]):
        assert "msst_rule" in got
        assert len(got) == 6 and len(set(got)) == 6
        for must in ("rf_occupancy_incumbent", "mast_rule", "airwater_rule", "feature_matched_rf"):
            assert must in got
    assert main["comparators"][-1] == TE.MAIN_SIMPLE == "location_knn"
    assert tr["comparators"][-1] == TE.TRANSFER_SIMPLE == "logistic_geo"


# --------------------------------------------------------------------------- run(): orchestration
MODELS = ("gbm_challenger", "rf_occupancy_incumbent", "feature_matched_rf", "logistic_challenger", "logistic_geo",
          "ecoregion_rate", "location_knn", "airwater_rule", "mast_rule", "msst_rule")


def _fake_pred(n=120):
    rs = np.random.default_rng(0)
    y = (rs.random(n) < 0.4).astype(float)
    eco = rs.choice(["AAA", "BBB", "CCC"], n)
    base = {"visit_id": [f"v{i}" for i in range(n)], "y_cold": y, "ag_eco9": eco,
            "huc4": rs.choice([f"{1000 + i}" for i in range(14)], n), "huc8": [f"{i:08d}" for i in range(n)],
            "newloc": rs.random(n) < 0.5, "y_temp_c": np.nan,
            **{f"s_{m}": y * 0.4 + rs.random(n) for m in MODELS},
            **{f"s_gbm_seed{s}": y * 0.4 + rs.random(n) for s in (0, 1, 2)}}
    main = pd.DataFrame({**base, "track": "main", "held_out_eco": ""})
    tr = pd.DataFrame({**base, "track": "transfer", "held_out_eco": eco})
    return pd.concat([main, tr], ignore_index=True)


@pytest.fixture
def stub(monkeypatch, tmp_path):
    """run() with the fitting and scoring replaced, so the orchestration itself is what is under test."""
    calls = {}

    class _Run:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def metric(self, *a, **k):
            pass

    monkeypatch.setattr(RL, "TrainingRun", lambda *a, **k: _Run())
    monkeypatch.setattr(C, "run_dir", lambda app, name: tmp_path / name)
    (tmp_path / "phase1").mkdir()
    (tmp_path / "phase1" / "phase1_results.json").write_text(json.dumps(
        {"split_sha256": "SHA", "primary_challenger": "gbm_challenger",
         "selection": {k: {"params": {}} for k in ("gbm_challenger", "rf_occupancy_incumbent", "feature_matched_rf",
                                                   "logistic_challenger")}}))
    u = pd.DataFrame({"visit_id": ["a"], "huc8": ["00000000"], "role": ["train"]})
    monkeypatch.setattr(TT, "build_frame", lambda include_test=False, split_sha=None: (u, {}))
    monkeypatch.setattr(C, "assert_no_test", lambda *a, **k: None)

    def fake_main(u, blocks, sel, *, fit_roles, eval_role):
        calls["main"] = {"fit_roles": tuple(fit_roles), "eval_role": eval_role}
        return _fake_pred()[lambda d: d["track"] == "main"](), {}

    def fake_tr(u, blocks, sel, *, fit_roles, eval_role, fit_predict=None):
        calls["transfer"] = {"fit_roles": tuple(fit_roles), "eval_role": eval_role,
                             "fit_predict": getattr(fit_predict, "__name__", None)}
        d = _fake_pred()
        return d[d["track"] == "transfer"].reset_index(drop=True), {}

    monkeypatch.setattr(TE, "main_track_predictions",
                        lambda u, blocks, sel, *, fit_roles, eval_role: (
                            calls.setdefault("main", {"fit_roles": tuple(fit_roles), "eval_role": eval_role}),
                            _fake_pred().pipe(lambda d: d[d["track"] == "main"].reset_index(drop=True)))[1:] + ({},))
    monkeypatch.setattr(TE, "transfer_predictions", fake_tr, raising=False)
    monkeypatch.setattr(TX, "transfer_predictions", fake_tr)
    monkeypatch.setattr(TE, "numeric_predictions",
                        lambda u, blocks, *, fit_roles, eval_role: (pd.DataFrame(), {"cqr_margin_c": 1.0}))
    monkeypatch.setattr(TE, "score_numeric", lambda pred, margin: {"n": 0})
    return calls, tmp_path


def test_run_fits_on_train_and_val_for_the_look_and_never_on_test(stub, monkeypatch):
    """Mutant: a fit on train + val + test. The fitting roles are the protocol's, per mode."""
    calls, _ = stub
    monkeypatch.setattr(TE, "score_main", lambda pred, **k: {"comparators": SIX, "sets": {
        "test_newloc": {"decision": {"claim_met": False, "label": "competitive"}}}})
    monkeypatch.setattr(TE, "score_transfer", lambda pred, **k: {"decision": {"claim_met": False, "label": "competitive"},
                                                                 "decision_pooled_secondary": {"claim_met": True}})
    from sentinel.models.downstream import troutrefuge_guard as G
    monkeypatch.setattr(G, "pre_claim", lambda sha: None)
    monkeypatch.setattr(G, "claim", lambda sha: {"pid": 1})
    monkeypatch.setattr(G, "seal", lambda sha, pred: {"sha256": "x", "n_rows": len(pred)})
    monkeypatch.setattr(G, "mark_scored", lambda summary: None)
    res = TE.run("test", {}, "SHA")
    assert res["fit_roles"] == ["train", "val"] and res["eval_role"] == "test"
    assert calls["transfer"]["fit_roles"] == ("train", "val") and calls["transfer"]["eval_role"] == "test"
    assert calls["transfer"]["fit_predict"] == "fit_predict_deterministic"
    res2 = TE.run("dryrun", {}, "SHA")
    assert res2["fit_roles"] == ["train"] and res2["eval_role"] == "val"


def test_run_takes_the_transfer_verdict_from_the_within_ecoregion_decision(stub, monkeypatch):
    """Mutant: claim_met read from the pooled decision — the metric the lead rejected on 2026-11-12 at 01:11."""
    calls, _ = stub
    monkeypatch.setattr(TE, "score_main", lambda pred, **k: {"comparators": SIX, "sets": {
        "dryrun_val_newloc": {"decision": {"claim_met": False, "label": "competitive"}}}})
    monkeypatch.setattr(TE, "score_transfer", lambda pred, **k: {
        "decision": {"claim_met": False, "label": "negative"},                  # within-ecoregion: we lost
        "decision_pooled_secondary": {"claim_met": True, "label": "beats incumbents"}})   # pooled: looks like a win
    res = TE.run("dryrun", {}, "SHA")
    assert res["claim_met"]["transfer_within_eco"] is False
    assert res["track_labels"]["transfer_within_eco"] == "negative"
    assert res["label"] == "negative"                      # the app label follows the primary metric, not the pooled


def test_run_labels_the_app_negative_when_either_track_loses(stub, monkeypatch):
    calls, _ = stub
    monkeypatch.setattr(TE, "score_main", lambda pred, **k: {"comparators": SIX, "sets": {
        "dryrun_val_newloc": {"decision": {"claim_met": False, "label": "negative"}}}})
    monkeypatch.setattr(TE, "score_transfer", lambda pred, **k: {"decision": {"claim_met": False, "label": "competitive"},
                                                                 "decision_pooled_secondary": {"claim_met": False}})
    assert TE.run("dryrun", {}, "SHA")["label"] == "negative"


def test_run_seals_before_scoring_and_aborts_on_failure(stub, monkeypatch):
    """Mutants: the seal removed, the abort removed. Both are observable in the call order."""
    calls, _ = stub
    order = []
    from sentinel.models.downstream import troutrefuge_guard as G
    monkeypatch.setattr(G, "pre_claim", lambda sha: order.append("pre_claim"))
    monkeypatch.setattr(G, "claim", lambda sha: (order.append("claim"), {"pid": 1})[1])
    monkeypatch.setattr(G, "seal", lambda sha, pred: (order.append("seal"), {"sha256": "x", "n_rows": len(pred)})[1])
    monkeypatch.setattr(G, "mark_scored", lambda summary: order.append("mark_scored"))
    monkeypatch.setattr(G, "abort", lambda sha, why: order.append("abort"))
    monkeypatch.setattr(TE, "score_main", lambda pred, **k: (order.append("score"), {"comparators": SIX, "sets": {
        "test_newloc": {"decision": {"claim_met": False, "label": "competitive"}}}})[1])
    monkeypatch.setattr(TE, "score_transfer", lambda pred, **k: {"decision": {"claim_met": False, "label": "competitive"},
                                                                 "decision_pooled_secondary": {"claim_met": False}})
    TE.run("test", {}, "SHA")
    assert order == ["pre_claim", "claim", "seal", "score", "mark_scored"]

    order.clear()
    monkeypatch.setattr(TX, "transfer_predictions",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("fit died")))
    with pytest.raises(RuntimeError, match="fit died"):
        TE.run("test", {}, "SHA")
    assert order == ["pre_claim", "claim", "abort"]        # no seal, no scoring row, the look is spent


def test_run_refuses_an_unexpected_primary_challenger(stub, monkeypatch):
    _, tmp_path = stub
    p = tmp_path / "phase1" / "phase1_results.json"
    p.write_text(json.dumps({"split_sha256": "SHA", "primary_challenger": "logistic_challenger",
                             "selection": {"gbm_challenger": {"params": {}}}}))
    with pytest.raises(RuntimeError, match="unexpected frozen primary challenger"):
        TE.run("dryrun", {}, "SHA")


def test_run_refuses_phase1_results_of_another_split(stub):
    with pytest.raises(RuntimeError, match="another split"):
        TE.run("dryrun", {}, "A DIFFERENT SPLIT")


def test_the_thread_count_is_pinned_by_the_run(stub, monkeypatch):
    """A 4-thread and a 6-thread run of identical code agreed only to ~1e-13; the look pins its own count."""
    calls, _ = stub
    monkeypatch.setattr(TE, "score_main", lambda pred, **k: {"comparators": SIX, "sets": {
        "dryrun_val_newloc": {"decision": {"claim_met": False, "label": "competitive"}}}})
    monkeypatch.setattr(TE, "score_transfer", lambda pred, **k: {"decision": {"claim_met": False, "label": "competitive"},
                                                                 "decision_pooled_secondary": {"claim_met": False}})
    import os
    monkeypatch.setenv("OMP_NUM_THREADS", "4")             # a caller tries to change it
    res = TE.run("dryrun", {}, "SHA")
    assert res["threads"] == TE.PINNED_THREADS == 6
    assert os.environ["OMP_NUM_THREADS"] == "6"            # the run pinned it back


# --------------------------------------------------------------------------- containment (lead ruling 2026-11-13)
def test_a_secondary_track_may_never_abort_a_primary_one():
    """The rule itself: `contained` refuses to be used on a claim-bearing track."""
    assert TE.PRIMARY_TRACKS == ("main", "transfer") and TE.SECONDARY_TRACKS == ("numeric",)
    res = {}
    for track in TE.PRIMARY_TRACKS:
        with pytest.raises(AssertionError, match="primary track"):
            TE.contained(track, "anything", lambda: 1, res)


def test_contained_records_a_failure_and_keeps_going():
    res = {}
    ok, rec = TE.contained("numeric", "predictions", lambda: 1 / 0, res)
    assert ok is False and rec["status"] == "failed" and "ZeroDivisionError" in rec["error"]
    assert res["secondary_track_failures"]["numeric/predictions"]["contained"]
    ok, val = TE.contained("numeric", "predictions", lambda: 42, res)
    assert ok is True and val == 42


def test_containment_does_not_swallow_an_interrupt():
    """A KeyboardInterrupt is not a defect in the track: it must still reach the look and spend/stop it."""
    res = {}
    for exc in (KeyboardInterrupt, SystemExit):
        with pytest.raises(exc):
            TE.contained("numeric", "predictions", lambda: (_ for _ in ()).throw(exc()), res)
    assert "secondary_track_failures" not in res


def test_an_empty_numeric_evaluation_set_is_a_declared_skip_not_an_exception():
    """The defect that spent the first look: on the test cycle the mask selected no row and LightGBM raised."""
    u = pd.DataFrame({"role": ["train"] * 6 + ["test"] * 4,
                      "date": pd.to_datetime(["2013-07-15"] * 6 + ["2023-10-02"] * 4),   # no Jul-Aug on the test cycle
                      "temp_field_degc": [11.0] * 6 + [12.0] * 4,
                      "visit_id": [f"v{i}" for i in range(10)], "ag_eco9": ["NAP"] * 10,
                      "huc4": ["0101"] * 10, "huc8": ["01010101"] * 10, "msst_c": 1.0, "mast_c": 2.0})
    n = len(u)
    blocks = {"geo": pd.DataFrame({"lat": np.arange(n, dtype=float)}),
              "streamcat": pd.DataFrame({"tmax9120ws": np.arange(n, dtype=float)}),
              "wx": pd.DataFrame({"wx_jja_tmax_3y": np.arange(n, dtype=float)}),
              "wx7": pd.DataFrame({"wx_tmax_mean_7d": np.arange(n, dtype=float)})}
    frame, diag = TE.numeric_predictions(u, blocks, fit_roles=("train",), eval_role="test")
    assert frame.empty and diag["status"] == "skipped"
    assert diag["counts"]["eval_rows"] == 0 and diag["counts"]["eval_cycle_rows"] == 4
    assert diag["cqr_margin_c"] is None
    assert TE.score_numeric(pd.DataFrame({"track": ["main"]}), None)["status"] == "skipped"


def test_the_look_completes_and_reports_both_primary_tracks_when_the_numeric_track_fails(stub, monkeypatch):
    """The containment ruling, end to end: a raising secondary track costs a line of output, not the look."""
    calls, _ = stub
    monkeypatch.setattr(TE, "numeric_predictions",
                        lambda u, blocks, *, fit_roles, eval_role: (_ for _ in ()).throw(ValueError("boom")))
    monkeypatch.setattr(TE, "score_main", lambda pred, **k: {"comparators": SIX, "sets": {
        "dryrun_val_newloc": {"decision": {"claim_met": False, "label": "competitive"}}}})
    monkeypatch.setattr(TE, "score_transfer", lambda pred, **k: {"decision": {"claim_met": False, "label": "negative"},
                                                                 "decision_pooled_secondary": {"claim_met": False}})
    res = TE.run("dryrun", {}, "SHA")
    assert res["label"] == "negative"                       # the primary verdict still reaches the output
    assert res["sealed_rows"]["numeric"] == 0 and res["tracks_sealed"] == ["main", "transfer"]
    assert res["numeric_diag"]["status"] == "failed" and "boom" in res["numeric_diag"]["error"]
    assert res["secondary_tracks"]["numeric"] in ("failed", "skipped")
    assert "numeric/predictions" in res["secondary_tracks"]["failures"]


def test_a_failing_numeric_SCORING_step_is_contained_too(stub, monkeypatch):
    calls, _ = stub
    monkeypatch.setattr(TE, "numeric_predictions",
                        lambda u, blocks, *, fit_roles, eval_role: (pd.DataFrame(), {"status": "skipped", "cqr_margin_c": None}))
    monkeypatch.setattr(TE, "score_numeric", lambda pred, margin: (_ for _ in ()).throw(RuntimeError("score boom")))
    monkeypatch.setattr(TE, "score_main", lambda pred, **k: {"comparators": SIX, "sets": {
        "dryrun_val_newloc": {"decision": {"claim_met": False, "label": "competitive"}}}})
    monkeypatch.setattr(TE, "score_transfer", lambda pred, **k: {"decision": {"claim_met": False, "label": "competitive"},
                                                                 "decision_pooled_secondary": {"claim_met": False}})
    res = TE.run("dryrun", {}, "SHA")
    assert res["label"] == "competitive"
    assert res["numeric"]["status"] == "failed" and "score boom" in res["numeric"]["error"]
    assert "numeric/scoring" in res["secondary_tracks"]["failures"]


def test_a_failing_PRIMARY_track_still_aborts_the_look(stub, monkeypatch):
    """Containment must not leak to the claim-bearing tracks."""
    calls, _ = stub
    order = []
    from sentinel.models.downstream import troutrefuge_guard as G
    monkeypatch.setattr(G, "pre_claim", lambda sha: order.append("pre_claim"))
    monkeypatch.setattr(G, "claim", lambda sha: (order.append("claim"), {"pid": 1})[1])
    monkeypatch.setattr(G, "seal", lambda sha, pred: (order.append("seal"), {"sha256": "x", "n_rows": len(pred)})[1])
    monkeypatch.setattr(G, "abort", lambda sha, why: order.append(f"abort:{why[:20]}"))
    monkeypatch.setattr(TX, "transfer_predictions",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("primary died")))
    with pytest.raises(RuntimeError, match="primary died"):
        TE.run("test", {}, "SHA")
    assert order == ["pre_claim", "claim", "abort:RuntimeError: primar"]


def test_an_empty_primary_track_is_refused(stub, monkeypatch):
    calls, _ = stub
    monkeypatch.setattr(TE, "main_track_predictions",
                        lambda u, blocks, sel, *, fit_roles, eval_role: (pd.DataFrame(columns=["track"]), {}))
    with pytest.raises(RuntimeError, match="primary track main produced no row"):
        TE.run("dryrun", {}, "SHA")


def test_every_result_carries_the_spent_look_sentence(stub, monkeypatch):
    """Condition (e): the sentence travels with every D7 number."""
    calls, _ = stub
    monkeypatch.setattr(TE, "score_main", lambda pred, **k: {"comparators": SIX, "sets": {
        "dryrun_val_newloc": {"decision": {"claim_met": False, "label": "competitive"}}}})
    monkeypatch.setattr(TE, "score_transfer", lambda pred, **k: {"decision": {"claim_met": False, "label": "competitive"},
                                                                 "decision_pooled_secondary": {"claim_met": False}})
    note = TE.run("dryrun", {}, "SHA")["first_look_note"]
    for must in ("aborted before the seal", "produced no result of any kind", "second look",
                 "e522eacac72d", "fb05a7371d68"):
        assert must in note, must
