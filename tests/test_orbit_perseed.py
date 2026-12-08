# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Per-seed rule of the v1 look (R-5; protocol §1 H1; RESEARCH_PLAN §15.1(iii)), added after the pre-flight of
2026-12-08 found that the frozen scorer sealed only the seed ensemble. Synthetic sealed cells only."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]


def _ot():
    spec = importlib.util.spec_from_file_location("orbit_test_perseed", REPO / "scripts" / "eval" / "orbit_test.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_seed_mixtures_recover_each_network():
    mod = _ot()
    from sentinel.models.orbit.satwq import mixture_quantiles

    rng = np.random.default_rng(0)
    S, N, T, K = 3, 40, 4, 5
    parts = []
    for _ in range(S):
        w = rng.dirichlet(np.ones(K), size=(N, T))
        parts.append((w, rng.normal(1, 0.5, (N, T, K)), rng.uniform(0.1, 0.4, (N, T, K))))
    ens = (np.concatenate([p[0] / S for p in parts], -1), np.concatenate([p[1] for p in parts], -1),
           np.concatenate([p[2] for p in parts], -1))
    got = mod.seed_mixtures(*ens, S)
    for (w, mu, sg), (gw, gmu, gsg) in zip(parts, got):
        a = mixture_quantiles(w[:, 0], mu[:, 0], sg[:, 0], (0.5,))
        b = mixture_quantiles(gw[:, 0], gmu[:, 0], gsg[:, 0], (0.5,))
        assert np.allclose(a, b, atol=1e-9)
    with pytest.raises(ValueError):
        mod.seed_mixtures(*ens, 4)                      # 15 components do not split over 4 networks


def _cell(tmp_path, *, seed_offsets=(0.10, 0.12, 0.60), n=80, sealed_seeds=None, seed=1, d=None, nan_rows=None):
    """A synthetic sealed cell. ``nan_rows``: {comparator: k} makes that claim comparator NaN on its first k rows."""
    rs = np.random.default_rng(seed)
    y = rs.normal(1.0, 0.4, n)
    out = {"row_id": [f"r{i}" for i in range(n)], "block": [f"b{i % 20}" for i in range(n)],
           "waterbody": [f"L{i % 10}" for i in range(n)], "dist_train_km": rs.uniform(0, 40, n),
           "turbidity_unit_class": "NTU", "lake_area_km2": 5.0,
           "y|chla": y, "y|tss": np.nan, "y|turbidity": np.nan, "y|secchi": np.nan}
    for m, sd in (("SENTINEL", 0.15), ("SENTINEL_mixture_median", 0.15), ("mdn_b[mdn_b12_5k_lin]", 0.3),
                  ("gbm_imagery_context[gbm_imagery_context#v6]", 0.33), ("location_knn[location_knn]", 0.5)):
        out[f"pred|chla|{m}"] = y + rs.normal(0, sd, n)
    for m, k in (nan_rows or {}).items():
        out[f"pred|chla|{m}"][:k] = np.nan
    for s, sd in enumerate(seed_offsets):
        if sealed_seeds is not None and s not in sealed_seeds:
            continue
        out[f"seed|chla|{s}|pred"] = y + rs.normal(0, sd, n)
    d = Path(d) if d is not None else tmp_path / "predictions"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_parquet(d / "cell_headline.parquet", index=False)
    (d / "cells.json").write_text(json.dumps({"headline": n}))
    (d / "events_status.json").write_text(json.dumps({"headline": "not run: test"}))
    (d / "seeds.json").write_text(json.dumps({"checkpoints": [f"/x/net_s{s}/model.pt" for s in range(len(seed_offsets))],
                                              "n_seeds": len(seed_offsets), "blend_with": None}))
    return d


def test_per_seed_rule_counts_every_network_and_registers_finite_rows(tmp_path):
    mod = _ot()
    d = _cell(tmp_path)
    tab, sk = mod.score_seeds(d, label="SENTINEL")
    assert not sk and set(tab.seed) == {0, 1, 2} and set(tab.comparator) == {
        "mdn_b[mdn_b12_5k_lin]", "gbm_imagery_context[gbm_imagery_context#v6]", "location_knn[location_knn]"}
    summ = mod.seed_summary(tab)
    knn = summ[summ.comparator == "location_knn[location_knn]"].iloc[0]
    mdn = summ[summ.comparator == "mdn_b[mdn_b12_5k_lin]"].iloc[0]
    assert knn.n_seeds == 3 and mdn.n_seeds_better == 2 and not mdn.all_seeds_better   # seed 2 is the weak network
    res, pr, ev, evp, st, sk2 = mod.score_sealed(d, n_boot=50, events_art=None, label="SENTINEL")
    written = []
    mod.register(res, pr, ev, evp, experiment="x", label="SENTINEL", note="t", version="v", extra={},
                 ev_status=st, stratum_skips=sk2, n_boot=50, seed_table=tab, seed_skips=sk,
                 log_result=lambda **kw: written.append(kw))
    per = [w for w in written if w["model"].startswith("SENTINEL:seed") and w["metric"].startswith("mdsa_diff_vs_")]
    assert len(per) == 9 and all(np.isfinite(w["value"]) and w.get("ci_low") is None for w in per)
    cnt = [w for w in written if w["model"] == "SENTINEL:seeds"]
    assert len(cnt) == 3 and all(w["extra"]["n_seeds"] == 3 for w in cnt)
    assert {w["extra"]["all_seeds_better"] for w in cnt} >= {False}


def test_confirmatory_statistics_do_not_change_with_seed_columns(tmp_path):
    mod = _ot()
    a = _cell(tmp_path / "a")
    b = _cell(tmp_path / "b", sealed_seeds=())                # same rows and predictions, no seed columns
    r1, p1, *_ = mod.score_sealed(a, n_boot=50, events_art=None, label="SENTINEL")
    r2, p2, *_ = mod.score_sealed(b, n_boot=50, events_art=None, label="SENTINEL")
    pd.testing.assert_frame_equal(r1, r2)
    pd.testing.assert_frame_equal(p1, p2)


def test_a_missing_seed_column_is_a_declared_skip(tmp_path):
    mod = _ot()
    d = _cell(tmp_path, sealed_seeds=(0, 1))
    tab, sk = mod.score_seeds(d, label="SENTINEL")
    assert set(tab.seed) == {0, 1} and sk and all(s["kind"] == "per_seed_not_sealed" for s in sk)
    assert not mod.seed_summary(tab).all_seeds_better.any() or (mod.seed_summary(tab).n_seeds < 3).all()


def test_predict_cells_seals_each_network():
    src = (REPO / "scripts" / "eval" / "orbit_test.py").read_text()
    pc = src[src.index("def predict_cells("):src.index("def _claim_models(") if "def _claim_models(" in src else None]
    assert "seed_mixtures(w, mu, sg, len(ckpts))" in src and 'seed|{t}|{s_}|pred' in src and "seeds.json" in src


# ----------------------------------------------------------------------------------------------------------------------
# N-2 (per-seed re-review 2026-12-08; lead ruling O21): tests that fail under each surviving mutation.
#   M2 drop the ">= 3 networks" condition; M3 score a network on rows other than the confirmatory paired rows;
#   M4 seal the ensemble median as every network's prediction; M6 main never passes score_seeds to registration.
# ----------------------------------------------------------------------------------------------------------------------
def _seed_table(n_seeds, better):
    return pd.DataFrame([{"cell": "headline", "target": "chla", "stratum": "all", "comparator": "mdn_b[m]", "seed": s,
                          "checkpoint": f"net_s{s}", "n": 50, "n_confirmatory_rows": 50, "mdsa_seed": 10.0,
                          "mdsa_comparator": 12.0 if b else 8.0, "diff": -2.0 if b else 2.0, "better": b}
                         for s, b in zip(range(n_seeds), better)])


def test_m2_two_networks_both_better_are_not_all_seeds_better():
    """Protocol §1 H1: the gain must hold for each of >= 3 seeds. Two networks, both better, is not enough."""
    mod = _ot()
    two = mod.seed_summary(_seed_table(2, [True, True])).iloc[0]
    assert two.n_seeds == 2 and two.n_seeds_better == 2 and not bool(two.all_seeds_better)
    three = mod.seed_summary(_seed_table(3, [True, True, True])).iloc[0]
    assert bool(three.all_seeds_better)                                    # positive control
    assert not bool(mod.seed_summary(_seed_table(3, [True, True, False])).iloc[0].all_seeds_better)


def test_m3_each_network_is_scored_on_exactly_the_confirmatory_paired_rows(tmp_path):
    """A claim comparator missing on some rows removes those rows from EVERY claim comparison (claim-common rows), so
    every per-seed comparison has the n of the confirmatory pair, never the rows its own two models share."""
    mod = _ot()
    d = _cell(tmp_path, nan_rows={"location_knn[location_knn]": 15})
    tab, sk = mod.score_seeds(d, label="SENTINEL")
    _, pr, *_ = mod.score_sealed(d, n_boot=30, events_art=None, label="SENTINEL")
    conf = pr[(pr.stratum == "all") & pr.claim_comparator.astype(bool)].set_index("comparator")
    assert not sk and len(conf) == 3 and set(tab.comparator) == set(conf.index)
    for r in tab.itertuples():
        assert r.n == conf.loc[r.comparator, "n"] == 80 - 15, (r.comparator, r.n)
        assert r.n_confirmatory_rows == conf.loc[r.comparator, "n"]
    # the per-seed point estimates are computed on those rows: recompute one by hand
    P = pd.read_parquet(d / "cell_headline.parquet")
    keep = np.ones(len(P), bool)
    for c in [c for c in P.columns if c.startswith("pred|chla|") and ("[" in c or c.endswith("SENTINEL")
                                                                      or c.endswith("_mixture_median"))]:
        keep &= np.isfinite(P[c].to_numpy(float))
    from sentinel.models.orbit import evaluate as E

    y = P["y|chla"].to_numpy(float)
    r0 = tab[(tab.seed == 0) & (tab.comparator == "mdn_b[mdn_b12_5k_lin]")].iloc[0]
    want = E.mdsa_log10(P["seed|chla|0|pred"].to_numpy(float)[keep] - y[keep]) - \
        E.mdsa_log10(P["pred|chla|mdn_b[mdn_b12_5k_lin]"].to_numpy(float)[keep] - y[keep])
    assert r0["diff"] == pytest.approx(want, abs=1e-12)


def _stub_predict_inputs(mod, monkeypatch, n=60, n_nets=3, seed=4):
    """predict_cells with every external input stubbed: a 3-network ensemble mixture whose networks differ, no
    comparator, no event artifact. Returns (df, pix, networks)."""
    from sentinel.events import orbit as EO

    rs = np.random.default_rng(seed)
    T, K = len(mod.D.TARGETS), 4
    nets = []
    for s in range(n_nets):
        w = rs.dirichlet(np.ones(K), size=(n, T))
        mu = rs.normal(1.0 + 0.4 * s, 0.3, (n, T, K))          # networks centred apart: their medians differ
        nets.append((w, mu, rs.uniform(0.1, 0.3, (n, T, K))))
    ens = (np.concatenate([w / n_nets for w, _, _ in nets], -1), np.concatenate([m for _, m, _ in nets], -1),
           np.concatenate([g for _, _, g in nets], -1))
    monkeypatch.setattr(EO, "satwq_mixture_embedding",
                        lambda ckpts, df, pix, device="cpu": (ens, np.zeros((n_nets, n, 2))))
    monkeypatch.setattr(mod.F, "image_features", lambda df, pix: pd.DataFrame(index=range(len(df))))
    monkeypatch.setattr(mod.B, "location_season_matrix", lambda df: pd.DataFrame(index=range(len(df))))
    monkeypatch.setattr(mod, "nearest_distance_km", lambda *a: np.zeros(n))
    monkeypatch.setattr(mod, "lake_area_km2", lambda wb: np.full(len(wb), 5.0))
    monkeypatch.setattr(mod, "baseline_predict", lambda name, t, fitted, df, Ximg, Xctx: np.zeros(len(df)))
    df = pd.DataFrame({"row_id": [f"r{i}" for i in range(n)], "block": [f"b{i % 7}" for i in range(n)],
                       "waterbody": [f"L{i % 9}" for i in range(n)], "lat": 40.0, "lon": -75.0,
                       "turbidity_unit_class": "NTU", **{t: rs.uniform(1, 30, n) for t in mod.D.TARGETS}})
    return df, {"x": np.zeros((n, 1))}, nets


def test_m4_predict_cells_seals_each_networks_own_mixture_not_the_ensemble(tmp_path, monkeypatch):
    mod = _ot()
    from sentinel.models.orbit.satwq import mixture_quantiles

    df, pix, nets = _stub_predict_inputs(mod, monkeypatch)
    mod.predict_cells({"c": np.ones(len(df), bool)}, df, pix, ckpts=["n0", "n1", "n2"], fitted={}, comparators={},
                      blend_with=None, events_art=None, dev_train=pd.DataFrame({"lat": [0.0], "lon": [0.0]}),
                      device="cpu", pred_dir=tmp_path / "p", log=lambda *_: None)
    P = pd.read_parquet(tmp_path / "p" / "cell_c.parquet")
    assert json.loads((tmp_path / "p" / "seeds.json").read_text())["n_seeds"] == 3
    qs = mod.INTERVAL_QS
    for j, t in enumerate(mod.D.TARGETS):
        ens_pred = P[f"pred|{t}|SENTINEL"].to_numpy(float)
        for s, (w, mu, sg) in enumerate(nets):
            want = mixture_quantiles(w[:, j], mu[:, j], sg[:, j], qs)
            for k, q in enumerate(qs):
                assert np.allclose(P[f"seed|{t}|{s}|q{q:g}"].to_numpy(float), want[:, k], atol=1e-9), (t, s, q)
            got = P[f"seed|{t}|{s}|pred"].to_numpy(float)
            assert np.allclose(got, want[:, qs.index(0.5)], atol=1e-9), (t, s)
            assert np.mean(np.abs(got - ens_pred)) > 0.05, (t, s)    # a network's own median, not the ensemble's


def test_m6_main_passes_the_per_seed_table_to_registration(tmp_path, monkeypatch):
    """main(), dry-run path, on a stubbed sealed directory: the table score_seeds computes from the sealed files is the
    one plan_registration receives (and the per-seed CSVs are written)."""
    import sys

    from sentinel.core import paths as P_

    mod = _ot()
    monkeypatch.setattr(P_, "RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(mod.PL, "load_dev", lambda v: (pd.DataFrame({"role": ["train", "val"]}), {}, None,
                                                       {mod.PL.PRIMARY_CELL: np.array([False, True])}))
    monkeypatch.setattr(mod, "_install_handlers", lambda: None)

    def fake_predict_and_seal(a, freeze, root, pred_dir, *rest):
        _cell(tmp_path, d=pred_dir)
        mod.TL.seal_predictions(a.look, pred_dir, root=root, freeze=freeze, register=False)

    monkeypatch.setattr(mod, "_predict_and_seal", fake_predict_and_seal)
    seen = {}
    orig = mod.plan_registration

    def spy(*args, **kw):
        seen.update(kw)
        return orig(*args, **kw)

    monkeypatch.setattr(mod, "plan_registration", spy)
    cj = tmp_path / "comparators.json"
    cj.write_text("{}")
    monkeypatch.setattr(sys, "argv", ["orbit_test.py", "--dry-run-dev", "--satwq", "x", "--baselines", "b",
                                      "--comparators-json", str(cj), "--label", "m6", "--skip-precheck",
                                      "--n-boot", "30", "--version", "m6test"])
    assert mod.main() == 0
    look = mod.TL.look_dir("M2/test", f"{mod.TL.DRYRUN_ROOT}/m6")
    want, want_sk = mod.score_seeds(look / "predictions", label="SENTINEL")
    assert len(want) == 9 and seen.get("seed_table") is not None
    pd.testing.assert_frame_equal(seen["seed_table"].reset_index(drop=True), want.reset_index(drop=True))
    assert seen.get("seed_skips") == want_sk
    assert len(pd.read_csv(look / "scores" / "per_seed.csv")) == 9
    assert len(pd.read_csv(look / "scores" / "per_seed_summary.csv")) == 3
