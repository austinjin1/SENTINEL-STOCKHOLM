# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""DG-A of R3-A (sentinel/models/microbe_r3/dga.py; round-3 deviations 03 and 04; R3-A review F1, F5, F6, F13).
SYNTHETIC designs only; CPU."""

import pickle

import numpy as np
import pandas as pd
import pytest

from sentinel.models.microbe import prefit as PF
from sentinel.models.microbe_ea.rdp import seq_windows
from sentinel.models.microbe_r3 import dga as DG
from sentinel.models.microbe_r3 import embed as EM
from sentinel.models.microbe_r3 import gates as GT
from sentinel.models.microbe_r3 import hamming as H
from sentinel.models.microbe_r3 import residual as RS
from tests.microbe_synth import make_design

TARGETS = ["log_sc", "ph"]


@pytest.fixture(scope="module")
def world():
    d, _ = make_design(seed=21, n_domains=6, sites_per_domain=2, per_site=8, n_units=50)
    t150 = GT.view150(d)
    ab = t150.groupby("w150")["count"].sum()
    wins = list(ab.index)
    cid = H.greedy_clusters(wins, ab.to_numpy(), 4)
    cluster_of = dict(zip(wins, cid.tolist()))
    pca = EM.fit_pca(wins, dim=64)
    phi_of = dict(zip(wins, EM.embed(wins, pca)))
    seq_cluster = t150.drop_duplicates("seq_id").set_index("seq_id")["w150"].map(cluster_of)
    return d, t150, cluster_of, phi_of, seq_cluster


def _split(d, g):
    dom = d.samples["domain_id"].astype(str)
    return d.samples.index[(dom != g).to_numpy()].to_numpy(), d.samples.index[(dom == g).to_numpy()].to_numpy()


def _kw(world, tr, te, **extra):
    d, t150, cluster_of, phi_of, seq_cluster = world
    return dict(tokens150=t150, seq_cluster=seq_cluster, cluster_of=cluster_of, phi_of=dict(phi_of), targets=TARGETS,
                train_ids=tr, test_ids=te, n_jobs=1, **extra)


def test_the_outer_domain_never_enters_an_inner_fit(world, monkeypatch):
    d = world[0]
    monkeypatch.setattr(RS, "MAX_EPOCHS", 15)
    g = sorted(d.samples["domain_id"].astype(str).unique())[0]
    tr, te = _split(d, g)
    seen = []

    def spy(name, design, ids, **kw):
        seen.append((name, set(map(str, ids))))
        return PF.fit_state(name, design, ids, **kw)

    out = DG.run_unit(d, g, 0, **_kw(world, tr, te, fit_fn=spy))
    held = set(map(str, te))
    assert len(seen) == 2 * 5 + 1 + 3                     # 5 inner (ridge + XGB seed 0), outer ridge, outer XGB 0-2
    assert all(not (ids & held) for _, ids in seen)       # the held-out domain never enters any fit
    assert all(not (set(map(str, s)) & held) for s in out["inner_sets"])
    for s in DG.SEEDS:
        assert out["r3a"][s].index.equals(pd.Index(te, name="sample_id")) and out["s"][s] in RS.S_GRID
        assert np.isfinite(out["xgb_nn"][s].to_numpy(float)).all()


def test_a_leaking_inner_fit_would_be_caught(world):
    d = world[0]
    g = sorted(d.samples["domain_id"].astype(str).unique())[0]
    tr, te = _split(d, g)
    seen = []

    def spy(name, design, ids, **kw):
        seen.append(set(map(str, ids)))
        return PF.fit_state(name, design, ids, **kw)

    DG.inner_oof(d, np.concatenate([tr, te]), TARGETS, fit_fn=spy, n_jobs=1)     # deliberately wrong input
    assert any(ids & set(map(str, te)) for ids in seen)


def _cold_clear():
    """Clear every id-keyed NEON feature cache directly (independent of the code under test)."""
    from sentinel.models.microbe import baselines as B
    from sentinel.models.microbe import features as F
    from sentinel.models.microbe import niche as NI
    from sentinel.models.microbe import v4mr as VM

    for c in (B._V4_CACHE, B._SE_CACHE, F._GC_CACHE, NI._UT_CACHE, VM._RC_CACHE, VM._X_CACHE, VM._STACK_CACHE,
              VM._MO_CACHE):
        c.clear()


def test_f1_back_to_back_units_equal_a_cold_recomputation(world, monkeypatch):
    """R3-A review F1 (failing on code pin 742af654ad9f). The id()-keyed feature caches let a design be scored with
    another design's counts once a freed table's address was reused. Units run back to back through the public
    ``run_unit``; the outer states are captured by a ``fit_fn`` spy; every anchor and V4-XGB-nn output must equal a
    recomputation from those states with cleared caches."""
    from sentinel.models.microbe_r3 import nn_tables as NN

    d, _, cluster_of, _, seq_cluster = world
    monkeypatch.setattr(RS, "MAX_EPOCHS", 3)
    doms = sorted(d.samples["domain_id"].astype(str).unique())[:3]
    runs = []
    for g in doms:
        tr, te = _split(d, g)
        for dd in DG.DRAWS:
            fits = []

            def spy(name, design, ids, _fits=fits, **kw):
                st = PF.fit_state(name, design, ids, **kw)
                _fits.append((name, kw.get("seed"), len(ids), st))
                return st

            out = DG.run_unit(d, g, dd, **_kw(world, tr, te, fit_fn=spy))
            runs.append((tr, te, dd, out, [f for f in fits if f[2] == len(tr)]))
    bad = []
    for tr, te, dd, out, outer in runs:
        ridge = next(st for n, _, _, st in outer if n == "ridge_v4clr")
        xgb = {sd: st for n, sd, _, st in outer if n == "xgb_v4clr"}
        red = DG.reduce_training(d, tr, seq_cluster, DG.removed_clusters(list(cluster_of.values()), dd))
        nn_design, _ = NN.reassign_tokens(red, tr, te)
        for s in DG.SEEDS:
            _cold_clear()
            a = (PF.predict_state(ridge, red, te) + PF.predict_state(xgb[s], red, te)) / 2
            _cold_clear()
            nn = PF.predict_state(xgb[s], nn_design, te)
            if not np.array_equal(out["anchor"][s].to_numpy(float), a[TARGETS].to_numpy(float)):
                bad.append(("anchor", dd, s))
            if not np.array_equal(out["xgb_nn"][s].to_numpy(float), nn[TARGETS].to_numpy(float)):
                bad.append(("xgb_nn", dd, s))
    _cold_clear()
    assert bad == [], f"{len(bad)} of {2 * len(runs) * len(DG.SEEDS)} outputs differ from a cold recomputation"


def test_f1_part_b_builds_no_reassigned_design(world, monkeypatch):
    d = world[0]
    monkeypatch.setattr(RS, "MAX_EPOCHS", 3)
    g = sorted(d.samples["domain_id"].astype(str).unique())[1]
    tr, te = _split(d, g)
    keep = {}
    out = DG.run_unit(d, g, None, keep=keep, **_kw(world, tr, te))
    assert keep["nn_design"] is None and out["xgb_nn"] == {} and out["removed"] == 0


def test_f6_residual_fits_see_no_held_out_label_and_bags_lose_removed_clusters(world, monkeypatch):
    """R3-A review F6: spies on fit_g and select_s, the bags of the training samples, the NN target windows and the
    seed pairing."""
    d, t150, cluster_of, _, seq_cluster = world
    monkeypatch.setattr(RS, "MAX_EPOCHS", 3)
    g = sorted(d.samples["domain_id"].astype(str).unique())[2]
    tr, te = _split(d, g)
    held = set(map(str, te))
    calls = []
    real_fit, real_sel = RS.fit_g, RS.select_s

    def fit_spy(bags, samples, train_ids, resid, **kw):
        calls.append(("fit_g", set(map(str, train_ids)), resid))
        return real_fit(bags, samples, train_ids, resid, **kw)

    def sel_spy(bags, samples, train_ids, resid, anchor_oof, y, **kw):
        calls.append(("select_s", set(map(str, train_ids)), resid, y))
        return real_sel(bags, samples, train_ids, resid, anchor_oof, y, **kw)

    monkeypatch.setattr(RS, "fit_g", fit_spy)
    monkeypatch.setattr(RS, "select_s", sel_spy)
    keep = {}
    out = DG.run_unit(d, g, 1, keep=keep, **_kw(world, tr, te))
    for c in calls:
        assert not (c[1] & held)
        for frame in c[2:]:
            assert not np.isfinite(frame.reindex(pd.Index(te)).to_numpy(float)).any()
    rem = set(keep["removed_clusters"].tolist())
    bags = keep["bags"]
    trows = bags.rows(tr)
    sub = bags.pi[trows]
    assert not any(bags.cluster[c] in rem for c in np.unique(sub.indices))    # training bags lose removed clusters
    w_red = seq_windows(keep["red"])
    tr_win = set(keep["red"].tokens.loc[keep["red"].tokens["sample_id"].isin(set(tr)), "seq_id"].map(w_red).dropna())
    nn = keep["nn_design"]
    w_nn = seq_windows(nn)
    te_tok = nn.tokens[nn.tokens["sample_id"].isin(held)]
    orig_te = set(d.tokens.loc[d.tokens["sample_id"].isin(held), "seq_id"])
    moved = te_tok.loc[~te_tok["seq_id"].isin(orig_te), "seq_id"]
    assert moved.map(w_nn).dropna().isin(tr_win).all()                        # NN targets are reduced-vocabulary windows
    for s in DG.SEEDS:                                                        # seeds paired, anchor and nn
        DG.clear_feature_caches()
        a = (PF.predict_state(keep["outer"]["ridge"], keep["red"], te) +
             PF.predict_state(keep["outer"]["xgb"][s], keep["red"], te)) / 2
        np.testing.assert_array_equal(out["anchor"][s].to_numpy(float), a[TARGETS].to_numpy(float))


def test_reduction_drops_only_training_tokens_of_removed_clusters(world):
    d, t150, cluster_of, _, seq_cluster = world
    g = sorted(d.samples["domain_id"].astype(str).unique())[1]
    tr, te = _split(d, g)
    rem = DG.removed_clusters(list(cluster_of.values()), 0)
    assert len(rem) == round(0.3 * len(set(cluster_of.values())))
    red = DG.reduce_training(d, tr, seq_cluster, rem)
    assert len(d.tokens[d.tokens["sample_id"].isin(set(te))]) == len(red.tokens[red.tokens["sample_id"].isin(set(te))])
    kept_tr = red.tokens[red.tokens["sample_id"].isin(set(tr))]
    assert not kept_tr["seq_id"].map(seq_cluster).isin(set(rem.tolist())).any()


# ------------------------------------------------------------------------------------------------ F5 / F13 fixtures
def _pairs(diffs):
    keys = [f"d{d}s{s}" for d in DG.DRAWS for s in DG.SEEDS]
    return {k: {"r3a": v, "xgb_nn": 0.0} for k, v in zip(keys, diffs)}           # exact differences, no rounding


def test_f5_gate_a_is_the_mean_over_the_nine_pairs_at_0_02():
    assert DG.aggregate_a(_pairs([0.02] * 9))["pass"] is True
    assert DG.aggregate_a(_pairs([0.0199] * 9))["pass"] is False
    dom = _pairs([0.27] + [0.0] * 8)                      # one dominating pair: the mean passes; a median would not
    r = DG.aggregate_a(dom)
    assert r["mean_diff"] == pytest.approx(0.03) and r["pass"] is True and np.median([0.27] + [0.0] * 8) < 0.02
    with pytest.raises(ValueError):
        DG.aggregate_a({k: v for k, v in list(_pairs([0.1] * 9).items())[:8]})   # all 9 pairs are required


def test_f5_gate_b_is_the_mean_over_seeds_at_minus_0_01():
    ok = {f"s{s}": {"r3a": -0.0100, "anchor": 0.0} for s in DG.SEEDS}
    bad = {f"s{s}": {"r3a": -0.0101, "anchor": 0.0} for s in DG.SEEDS}
    assert DG.aggregate_b(ok)["pass"] is True and DG.aggregate_b(bad)["pass"] is False


def test_f5_gate_a_pools_over_domains_and_gate_b_uses_r2():
    rng = np.random.default_rng(0)
    ids = [f"x{i}" for i in range(60)]
    dom = np.repeat([0, 1, 2], 20)
    y = pd.DataFrame({t: dom * 10.0 + rng.normal(size=60) for t in TARGETS}, index=ids)
    # within each domain the prediction is anti-correlated with y, but the domain offsets carry it: pooled ρ > 0
    p = pd.DataFrame({t: dom * 10.0 - (y[t] - dom * 10.0) for t in TARGETS}, index=ids)
    flat = pd.DataFrame(0.0, index=ids, columns=TARGETS)
    units = {(f"D{k}", dd): {"r3a": {s: p.iloc[k * 20:(k + 1) * 20] for s in DG.SEEDS},
                             "xgb_nn": {s: flat.iloc[k * 20:(k + 1) * 20] + rng.normal(size=(20, 2)) for s in DG.SEEDS},
                             "anchor": {s: flat.iloc[k * 20:(k + 1) * 20] + rng.normal(size=(20, 2)) for s in DG.SEEDS},
                             "s": {s: 0.0 if k == 0 else 0.5 for s in DG.SEEDS}}
             for k in range(3) for dd in DG.DRAWS}
    ga = DG.gate_a(y, units, TARGETS)
    from scipy.stats import spearmanr

    per_domain = np.mean([spearmanr(y.iloc[k * 20:(k + 1) * 20, 0], p.iloc[k * 20:(k + 1) * 20, 0]).correlation
                          for k in range(3)])
    assert per_domain < 0 < ga["pairs"]["d0s0"]["r3a"]    # pooled over domains, not averaged per domain
    assert ga["share_units_s0"] == pytest.approx(1 / 3)
    assert set(ga["pairs"]["d1s2"]) == {"r3a", "xgb_nn", "anchor_only", "r3a_minus_anchor"}
    mono = y ** 3                                          # same ranks as y, different R²
    ub = {(f"D{k}", None): {"r3a": {s: y.iloc[k * 20:(k + 1) * 20] for s in DG.SEEDS},
                            "anchor": {s: mono.iloc[k * 20:(k + 1) * 20] for s in DG.SEEDS}} for k in range(3)}
    gb = DG.gate_b(y, ub, TARGETS)
    assert gb["mean_diff"] > 0.01                          # R², not Spearman (which would give 0)


def test_f13_a_target_without_a_finite_pooled_value_refuses():
    y = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [1.0, 2.0, 3.0, 4.0]}, index=list("wxyz"))
    p = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [np.nan] * 4}, index=list("wxyz"))
    with pytest.raises(ValueError, match="F13"):
        DG._mean_over_targets(DG._pooled(DG._spearman, y, p, ["a", "b"]), "arm")


def test_f2_a_resumed_unit_gives_the_same_seed_outputs(world, monkeypatch):
    """R3-A review F2: a unit stopped after its preparation resumes from the saved nested targets, inner sets and
    outer anchor, and every seed step equals the uninterrupted one."""
    d = world[0]
    monkeypatch.setattr(RS, "MAX_EPOCHS", 3)
    g = sorted(d.samples["domain_id"].astype(str).unique())[3]
    tr, te = _split(d, g)
    kw = _kw(world, tr, te)
    first = DG.prepare_unit(d, g, 2, **kw)
    saved = pickle.loads(pickle.dumps({"outer": first["outer"], "oof": first["oof"], "inner_sets": first["inner_sets"]}))
    calls = []
    kw2 = _kw(world, tr, te, fit_fn=lambda *a, **k: calls.append(a) or PF.fit_state(*a, **k))
    again = DG.prepare_unit(d, g, 2, outer_anchor=saved["outer"], oof=saved["oof"], inner_sets=saved["inner_sets"],
                            **kw2)
    assert calls == []                                    # nothing is refitted on resume
    for s in (0, 2):
        a = DG.run_seed(first, d.samples, tr, te, TARGETS, s)
        b = DG.run_seed(again, d.samples, tr, te, TARGETS, s)
        for k in ("r3a", "anchor", "xgb_nn"):
            np.testing.assert_array_equal(a[k].to_numpy(float), b[k].to_numpy(float))
        assert a["s"] == b["s"]
