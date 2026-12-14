# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The NEON look's frozen event artefacts (events protocol §3, §5.2, §6; lead approvals of 2026-12-08):
- the §5.2 L2-logistic climatology and the constant prevalence, frozen on all development rows;
- the maps file;
- the look's scoring of both climatology comparators, with the L2-logistic as the BSS reference.

SYNTHETIC samples and predictions only; registry and repo root under tmp_path."""

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentinel.core import paths
from sentinel.events import microbe as ME
from sentinel.models.microbe import features as F
from tests.microbe_synth import make_design

REPO = Path(__file__).resolve().parents[1]
MSTAR = "ens_ridge_v4clr+xgb_v4clr"


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def S():
    d, _ = make_design(seed=9, n_domains=5, sites_per_domain=3, per_site=10, n_units=30)
    s = d.samples.copy()
    rng = np.random.default_rng(0)
    doy = pd.to_datetime(s["collect_date"]).dt.dayofyear.to_numpy(float)
    s["raw_tp_mgl"] = 10 ** (-1.0 + 0.3 * np.sin(2 * np.pi * doy / 365.25) + rng.normal(0, 0.3, len(s)))
    s["log_tp"] = np.log10(s["raw_tp_mgl"])
    return s


def test_step1_frozen_climatology_is_the_l2_logistic_on_development_rows_only(S, monkeypatch):
    """The same model as the per-fold one (shared pipeline), fitted on development rows only. Every context row it
    reads is a development row, and altering every holdout row leaves the record unchanged."""
    ids = S.index.to_numpy()
    dev, hold = ids[: 3 * len(ids) // 4], ids[3 * len(ids) // 4:]
    seen = []
    real = F.context_features

    def spy(s, i, fill=None):
        seen.append(set(map(str, i)))
        return real(s, i, fill)

    monkeypatch.setattr(F, "context_features", spy)
    rec = ME.frozen_climatology(S, dev, "E5b")
    monkeypatch.setattr(F, "context_features", real)
    assert seen and all(x <= set(map(str, dev)) for x in seen)
    assert rec["kind"] == "l2_logistic" and rec["C"] in (0.01, 0.1, 1.0, 10.0)
    y = ME.labels(S.loc[dev], "E5b")
    ok = np.isfinite(y)
    X, fill = real(S, dev)
    m = ME._clim_pipeline(S.loc[dev, "site_id"].astype(str).to_numpy()[ok], X[ok], y[ok])
    Xh, _ = real(S, hold, fill)
    np.testing.assert_allclose(ME.climatology_from_frozen(rec, S, hold), m.predict_proba(Xh)[:, 1], atol=1e-6)
    S2 = S.copy()
    S2.loc[hold, ["latitude", "longitude", "elevation"]] = 999.0
    S2.loc[hold, "raw_tp_mgl"] = 5.0
    assert ME.frozen_climatology(S2, dev, "E5b") == rec


def test_step2_the_constant_development_prevalence_is_frozen_too(S):
    dev = S.index[:40]
    rec = ME.frozen_climatology(S, dev, "E5b")
    assert rec["prevalence"] == pytest.approx(np.nanmean(ME.labels(S.loc[dev], "E5b")))
    s0 = S.copy()
    s0["raw_tp_mgl"] = 0.01                                          # no positive: the logistic is not fitted
    r0 = ME.frozen_climatology(s0, s0.index, "E5b")
    assert r0["kind"] == "constant" and r0["prevalence"] == 0.0
    assert (ME.climatology_from_frozen(r0, s0, s0.index[:5]) == 0.0).all()


def _dev_run(S, tmp_path):
    rng = np.random.default_rng(1)
    names = [MSTAR, "tier0_best", "rf_clr", "rf_clr_tuned", "xgb_clr", "xgb_clr_tuned"]
    oof = {n: pd.DataFrame({"log_tp": S["log_tp"] + rng.normal(0, 0.2 + 0.05 * i, len(S))}, index=S.index)
           for i, n in enumerate(names)}
    od = tmp_path / "oof"
    od.mkdir()
    oof["tier0_best"].to_parquet(od / "tier0_best.parquet")
    oof["tier0_best"].to_parquet(od / "context_ridge.parquet")       # the concrete tier-0 model of log_tp
    dev = {"model": MSTAR, "comparators": names[1:],
           "frozen_maps": {"E5b": {n: ME.frozen_maps(S, oof[n], "E5b") for n in names}},
           "frozen_climatology": {"E5b": ME.frozen_climatology(S, S.index, "E5b")}}
    return dev, od, oof


def test_step3_the_maps_file_carries_every_method_and_both_climatology_comparators(S, tmp_path):
    EMAP = _load("microbe_event_maps_t", "scripts/eval/microbe_event_maps.py")
    dev, od, _ = _dev_run(S, tmp_path)
    strongest = {"log_tp": {"model": "xgb_clr_tuned", "r2": 0.3, "row": "r0"}}
    rec = EMAP.build(dev, MSTAR, {"log_tp": "context_ridge"}, strongest, od)
    e = rec["events"]["E5b"]
    assert set(e["models"]) == {MSTAR, "context_ridge", "rf_clr", "xgb_clr_tuned"}
    assert e["climatology"]["kind"] == "l2_logistic" and e["prevalence"] == dev["frozen_climatology"]["E5b"]["prevalence"]
    assert e["roles"]["bss_reference"].startswith("climatology")
    out = tmp_path / "maps.json"
    EMAP.write_once(rec, out)
    assert (os.stat(out).st_mode & 0o777) == 0o444
    with pytest.raises(FileExistsError):
        EMAP.write_once(rec, out)
    with pytest.raises(SystemExit, match="not the candidate"):
        EMAP.build(dev, "xgb_v4clr", {"log_tp": "context_ridge"}, strongest, od)
    pd.DataFrame({"log_tp": np.zeros(len(S))}, index=S.index).to_parquet(od / "global_mean.parquet")
    with pytest.raises(SystemExit, match="cannot be renamed"):
        EMAP.build(dev, MSTAR, {"log_tp": "global_mean"}, strongest, od)


def test_step4_the_look_scores_both_climatology_comparators_with_the_l2_as_bss_reference(S, tmp_path, monkeypatch):
    FIN = _load("microbe_final_ev_t", "scripts/eval/microbe_final.py")
    monkeypatch.setattr(paths, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    dev, od, oof = _dev_run(S, tmp_path)
    EMAP = _load("microbe_event_maps_t2", "scripts/eval/microbe_event_maps.py")
    rec = EMAP.build(dev, MSTAR, {"log_tp": "context_ridge"}, {"log_tp": {"model": "rf_clr"}}, od)
    (tmp_path / "maps.json").write_text(json.dumps(rec, default=float))
    d = tmp_path / "pred"
    d.mkdir()
    test_ids = S.index[-40:]
    for n in (MSTAR, "context_ridge", "rf_clr"):
        src = "tier0_best" if n == "context_ridge" else n
        oof[src].loc[test_ids].to_parquet(d / f"timeout__{n}.parquet")
    fr = {"model": {"name": MSTAR, "comparators": ["context_ridge", "rf_clr"]}, "event_maps": "maps.json",
          "_sha256": "f" * 64}
    out = FIN.score_events(fr, "M3/test", d, S)
    assert out["status"] == "scored" and list(out["events"]) == ["E5b"]
    ev = out["events"]["E5b"]
    assert {"event_climatology", "train_prevalence", "context_ridge", "rf_clr"} == set(ev["paired"])
    rows = [json.loads(x) for x in paths.REGISTRY_PATH.read_text().splitlines()]
    brier = [r for r in rows if r["metric"] == "E5b_brier"][0]["extra"]
    assert np.isfinite(brier["bss_vs_climatology"]["domain"]["point"])       # the L2-logistic is the BSS reference


def test_i5_3_the_look_takes_the_development_runs_status_holm_and_claim_steps(S, tmp_path, monkeypatch):
    """I-05 review I5-3 (failing before the fix): at test, each event gets its status, Holm runs across the
    inferential events per comparator and unit, a claim needs both units, and both units' paired ΔBrier and ΔAUPRC
    are logged per comparator under the look, with the label text."""
    from sentinel.events import microbe as ME
    from sentinel.models.microbe import testlook as TL

    FIN = _load("microbe_final_ev_t3", "scripts/eval/microbe_final.py")
    monkeypatch.setattr(paths, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    dev, od, oof = _dev_run(S, tmp_path)
    EMAP = _load("microbe_event_maps_t3", "scripts/eval/microbe_event_maps.py")
    rec = EMAP.build(dev, MSTAR, {"log_tp": "context_ridge"}, {"log_tp": {"model": "rf_clr"}}, od)
    (tmp_path / "maps.json").write_text(json.dumps(rec, default=float))
    d = tmp_path / "pred"
    d.mkdir()
    for n in (MSTAR, "context_ridge", "rf_clr"):
        oof["tier0_best" if n == "context_ridge" else n].to_parquet(d / f"timeout__{n}.parquet")
    fr = {"model": {"name": MSTAR, "comparators": ["context_ridge", "rf_clr"]}, "event_maps": "maps.json",
          "_sha256": "f" * 64}
    out = FIN.score_events(fr, "M3/test", d, S)["events"]["E5b"]
    assert out["status"] == "inferential" and out["power_flag"]
    for c, pr in out["paired"].items():
        assert {"holm_reject", "delta_brier", "delta_auprc"} <= set(pr["domain"]) and "holm_reject" in pr["site"]
        want = bool(pr["domain"]["holm_reject"] and pr["site"]["holm_reject"] and pr["domain"]["delta_brier"]["diff"] < 0)
        assert pr["claim"] is want
    rows = [json.loads(x) for x in paths.REGISTRY_PATH.read_text().splitlines()]
    paired = [r for r in rows if r["metric"].startswith("E5b_delta_brier_vs_")]
    assert len(paired) == 4 and all(r["experiment"] == "M3/test" for r in rows)
    for r in paired:
        for u in ("domain", "site"):
            assert {"delta_brier", "delta_auprc", "holm_reject"} <= set(r["extra"][u])
        assert r["extra"]["label_text"] == TL.LABEL_TEXT and "claim" in r["extra"]
    # the same step as development: ME.holm_and_claims on a copy gives the same flags
    copy = json.loads(json.dumps({"E5b": out}, default=float))
    ME.holm_and_claims(copy)
    assert {c: v["claim"] for c, v in copy["E5b"]["paired"].items()} == {c: v["claim"] for c, v in out["paired"].items()}


def test_r1_a_non_finite_event_row_is_a_status_and_the_decision_row_is_written(S, tmp_path, monkeypatch):
    """I-05 re-review R-1 for the event family (fails on 8f8499946f6a: ``log_result`` refused the NaN row after the
    Brier row and the earlier paired rows were written, and the family stopped part way). A paired ΔBrier that is not
    finite in the LAST comparator is never logged. It is listed on the family's decision row (``events_claims``),
    which is always written, and every other row is logged."""
    from sentinel.events import microbe as ME

    FIN = _load("microbe_final_ev_r1", "scripts/eval/microbe_final.py")
    monkeypatch.setattr(paths, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    dev, od, oof = _dev_run(S, tmp_path)
    EMAP = _load("microbe_event_maps_r1", "scripts/eval/microbe_event_maps.py")
    rec = EMAP.build(dev, MSTAR, {"log_tp": "context_ridge"}, {"log_tp": {"model": "rf_clr"}}, od)
    (tmp_path / "maps.json").write_text(json.dumps(rec, default=float))
    d = tmp_path / "pred"
    d.mkdir()
    for n in (MSTAR, "context_ridge", "rf_clr"):
        oof["tier0_best" if n == "context_ridge" else n].to_parquet(d / f"timeout__{n}.parquet")
    fr = {"model": {"name": MSTAR, "comparators": ["context_ridge", "rf_clr"]}, "event_maps": "maps.json",
          "_sha256": "f" * 64}
    real = ME.holm_and_claims
    hit = {}

    def late_fault(out):
        real(out)
        hit["c"] = list(out["E5b"]["paired"])[-1]
        out["E5b"]["paired"][hit["c"]]["domain"]["delta_brier"]["diff"] = float("nan")

    monkeypatch.setattr(ME, "holm_and_claims", late_fault)
    out = FIN.score_events(fr, "M3/test", d, S)
    rows = [json.loads(x) for x in paths.REGISTRY_PATH.read_text().splitlines() if x.strip()]
    assert all(np.isfinite(r["value"]) for r in rows)
    names = [r["metric"] for r in rows]
    assert f"E5b_delta_brier_vs_{hit['c']}" not in names and "E5b_brier" in names
    assert sum(m.startswith("E5b_delta_brier_vs_") for m in names) == len(out["events"]["E5b"]["paired"]) - 1
    dec = [r for r in rows if r["metric"] == "events_claims"]
    assert len(dec) == 1 and f"E5b_delta_brier_vs_{hit['c']}" in dec[0]["extra"]["rows_not_logged"]
    assert set(dec[0]["extra"]["claims"]["E5b"]) == set(out["events"]["E5b"]["paired"])


def test_r1_probe_d_an_event_with_no_scorable_test_row(S, tmp_path, monkeypatch):
    """Reviewer probe D (scratch r1probe/test_r1_probe_events.py), adopted; fails on 8f8499946f6a. Two events are
    frozen the way the maps writer freezes them (E4a on log_chla, E5b on log_tp; sorted keys, so E4a comes first).
    At test every E5b label is missing, so E5b has n = 0 and its Brier point is NaN. Before the fix, ``log_result``
    refused E5b_brier after E4a's rows were written, leaving a partial event family. Now nothing non-finite is
    logged, E4a is complete, E5b is recorded as a status on the decision row, and the family completes."""
    FIN = _load("microbe_final_probe_d", "scripts/eval/microbe_final.py")
    EMAP = _load("microbe_event_maps_probe_d", "scripts/eval/microbe_event_maps.py")
    monkeypatch.setattr(paths, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    S = S.copy()
    S["raw_chla_ugl"] = 10 ** S["log_chla"]
    names = [MSTAR, "tier0_best", "rf_clr", "rf_clr_tuned", "xgb_clr", "xgb_clr_tuned"]
    rng = np.random.default_rng(1)
    oof = {n: pd.DataFrame({t: S[t] + rng.normal(0, 0.2 + 0.05 * i, len(S)) for t in ("log_tp", "log_chla")},
                           index=S.index) for i, n in enumerate(names)}
    od = tmp_path / "oof"
    od.mkdir()
    oof["tier0_best"].to_parquet(od / "tier0_best.parquet")
    oof["tier0_best"].to_parquet(od / "context_ridge.parquet")
    codes = ("E4a", "E5b")
    dev = {"model": MSTAR, "comparators": names[1:],
           "frozen_maps": {c: {n: ME.frozen_maps(S, oof[n], c) for n in names} for c in codes},
           "frozen_climatology": {c: ME.frozen_climatology(S, S.index, c) for c in codes}}
    rec = EMAP.build(dev, MSTAR, {"log_tp": "context_ridge", "log_chla": "context_ridge"},
                     {"log_tp": {"model": "rf_clr"}, "log_chla": {"model": "rf_clr"}}, od)
    EMAP.write_once(rec, tmp_path / "maps.json")                   # as the maps writer: sorted keys, E4a first
    d = tmp_path / "pred"
    d.mkdir()
    test_ids = S.index[-40:]
    for n in (MSTAR, "context_ridge", "rf_clr"):
        oof["tier0_best" if n == "context_ridge" else n].loc[test_ids].to_parquet(d / f"timeout__{n}.parquet")
    St = S.copy()
    St.loc[test_ids, ["raw_tp_mgl", "log_tp"]] = np.nan              # E5b: no scorable test row
    fr = {"model": {"name": MSTAR, "comparators": ["context_ridge", "rf_clr"]}, "event_maps": "maps.json",
          "_sha256": "f" * 64}
    out = FIN.score_events(fr, "M3/test", d, St)                    # the family completes: nothing raises
    rows = [json.loads(x) for x in paths.REGISTRY_PATH.read_text().splitlines() if x.strip()]
    assert all(np.isfinite(r["value"]) for r in rows), "a non-finite value was logged"
    names_logged = [r["metric"] for r in rows]
    assert "E4a_brier" in names_logged and not [m for m in names_logged if m.startswith("E5b_")]
    assert out["events"]["E5b"]["n"] == 0
    dec = [r for r in rows if r["metric"] == "events_claims"]
    assert len(dec) == 1 and "E5b_brier" in dec[0]["extra"]["rows_not_logged"]
    assert dec[0]["extra"]["status"]["E5b"] == out["events"]["E5b"]["status"]
    assert not any(dec[0]["extra"]["claims"]["E5b"].values())                    # no claim without a scorable row
