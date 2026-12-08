# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""DG-A of R3-A (sentinel/models/microbe_r3/dga.py; round-3 deviations 03). SYNTHETIC designs only; CPU."""

import numpy as np
import pandas as pd
import pytest

from sentinel.models.microbe import prefit as PF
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


def test_the_outer_domain_never_enters_an_inner_fit(world, monkeypatch):
    d, t150, cluster_of, phi_of, seq_cluster = world
    monkeypatch.setattr(RS, "MAX_EPOCHS", 15)
    g = sorted(d.samples["domain_id"].astype(str).unique())[0]
    tr, te = _split(d, g)
    seen = []

    def spy(name, design, ids, **kw):
        seen.append((name, set(map(str, ids))))
        return PF.fit_state(name, design, ids, **kw)

    out = DG.run_unit(d, g, 0, tokens150=t150, seq_cluster=seq_cluster, cluster_of=cluster_of, phi_of=dict(phi_of),
                      targets=TARGETS, train_ids=tr, test_ids=te, fit_fn=spy, n_jobs=1)
    held = set(map(str, te))
    assert len(seen) == 2 * 5 + 1 + 3                     # 5 inner (ridge + XGB seed 0), outer ridge, outer XGB 0-2
    assert all(not (ids & held) for _, ids in seen)       # the held-out domain never enters any fit
    assert all(not (set(map(str, s)) & held) for s in out["inner_sets"])
    inner_doms = [set(d.samples.loc[list(s), "domain_id"].astype(str)) for s in out["inner_sets"]]
    assert all(len(x) < len(set(d.samples.loc[tr, "domain_id"].astype(str))) for x in inner_doms)  # grouped by domain
    for s in DG.SEEDS:
        assert out["r3a"][s].index.equals(pd.Index(te, name="sample_id")) and out["s"][s] in RS.S_GRID
        assert np.isfinite(out["xgb_nn"][s].to_numpy(float)).all()


def test_a_leaking_inner_fit_would_be_caught(world):
    d, *_ = world
    g = sorted(d.samples["domain_id"].astype(str).unique())[0]
    tr, te = _split(d, g)
    seen = []

    def spy(name, design, ids, **kw):
        seen.append(set(map(str, ids)))
        return PF.fit_state(name, design, ids, **kw)

    DG.inner_oof(d, np.concatenate([tr, te]), TARGETS, fit_fn=spy, n_jobs=1)     # deliberately wrong input
    assert any(ids & set(map(str, te)) for ids in seen)   # the check above would fail on such a call


def test_reduction_drops_only_training_tokens_of_removed_clusters(world):
    d, t150, cluster_of, _, seq_cluster = world
    g = sorted(d.samples["domain_id"].astype(str).unique())[1]
    tr, te = _split(d, g)
    rem = DG.removed_clusters(list(cluster_of.values()), 0)
    assert len(rem) == round(0.3 * len(set(cluster_of.values())))
    red = DG.reduce_training(d, tr, seq_cluster, rem)
    te_before = d.tokens[d.tokens["sample_id"].isin(set(te))]
    te_after = red.tokens[red.tokens["sample_id"].isin(set(te))]
    assert len(te_before) == len(te_after)
    kept_tr = red.tokens[red.tokens["sample_id"].isin(set(tr))]
    assert not kept_tr["seq_id"].map(seq_cluster).isin(set(rem.tolist())).any()
    assert (DG.removed_clusters(list(cluster_of.values()), 0) == rem).all()


def test_gate_statistics_follow_deviations_03():
    ids = [f"s{i}" for i in range(60)]
    rng = np.random.default_rng(0)
    y = pd.DataFrame({"a": rng.normal(size=60), "b": rng.normal(size=60)}, index=ids)
    good = y + rng.normal(scale=0.3, size=y.shape)
    bad = pd.DataFrame(rng.normal(size=y.shape), index=ids, columns=y.columns)
    units = {(f"D{k}", dd): {"r3a": {s: good.iloc[k * 20:(k + 1) * 20] for s in DG.SEEDS},
                             "xgb_nn": {s: bad.iloc[k * 20:(k + 1) * 20] for s in DG.SEEDS}}
             for k in range(3) for dd in DG.DRAWS}
    ga = DG.gate_a(y, units)
    assert ga["pass"] and len(ga["pairs"]) == 9 and ga["mean_diff"] > 0.5
    ub = {(f"D{k}", None): {"r3a": {s: bad.iloc[k * 20:(k + 1) * 20] for s in DG.SEEDS},
                            "anchor": {s: good.iloc[k * 20:(k + 1) * 20] for s in DG.SEEDS}} for k in range(3)}
    gb = DG.gate_b(y, ub)
    assert not gb["pass"] and gb["mean_diff"] < -0.01
