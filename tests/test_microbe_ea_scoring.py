# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Scoring of the England transfer look (sentinel/models/microbe_ea/scoring.py). SYNTHETIC numbers only."""

import numpy as np
import pandas as pd

from sentinel.models.microbe_ea import scoring as SC


def _toy(seed=0, n_groups=22, per=30, strength=(0.9, 0.0)):
    rng = np.random.default_rng(seed)
    ids = [f"S{i:04d}" for i in range(n_groups * per)]
    g = pd.Series(np.repeat([chr(65 + k) for k in range(n_groups)], per), index=ids)
    y = pd.Series(rng.normal(size=len(ids)), index=ids)
    good = y * strength[0] + rng.normal(scale=0.3, size=len(ids))
    bad = y * strength[1] + rng.normal(scale=1.0, size=len(ids))
    return y, g, good, bad


def test_spearman_handles_missing_and_constant():
    assert np.isnan(SC.spearman([1, 2, np.nan], [1, np.nan, 3]))
    assert np.isnan(SC.spearman([1, 2, 3, 4], [5, 5, 5, 5]))
    assert abs(SC.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12


def test_holm_steps_down_and_ignores_nan():
    r = SC.holm({"a": 0.001, "b": 0.02, "c": 0.04, "d": np.nan})
    assert r == {"a": True, "b": True, "c": True, "d": False}
    r = SC.holm({"a": 0.001, "b": 0.03, "c": 0.04})
    assert r["a"] and not r["b"] and not r["c"]


def test_a_clearly_better_candidate_claims_and_a_tie_does_not():
    y, g, good, bad = _toy()
    labels = pd.DataFrame({"h1": y, "h2": y})
    pred = {"cand": pd.DataFrame({"h1": good, "h2": bad}), "ref": pd.DataFrame({"h1": bad, "h2": bad})}
    seeds = {"cand": {0: pred["cand"]}, "ref": {0: pred["ref"]}}
    res = SC.score_heads(labels, g, "cand", pred, seeds, {"h1": ["ref"], "h2": ["ref"]}, ["h1", "h2"], n_boot=300)
    assert res["h1"]["claim"] and res["h1"]["vs"]["ref"]["ci_low"] > 0
    assert not res["h2"]["claim"]                        # identical predictions: no gain


def test_a_descriptive_head_never_claims():
    y, g, good, bad = _toy()
    labels = pd.DataFrame({"h1": y})
    pred = {"cand": pd.DataFrame({"h1": good}), "ref": pd.DataFrame({"h1": bad})}
    seeds = {"cand": {0: pred["cand"]}, "ref": {0: pred["ref"]}}
    res = SC.score_heads(labels, g, "cand", pred, seeds, {"h1": ["ref"]}, [], n_boot=200)
    assert res["h1"]["vs"]["ref"]["diff"] > 0 and not res["h1"]["claim"]


def test_every_seed_must_beat_every_seed_of_the_comparator():
    y, g, good, bad = _toy()
    labels = pd.DataFrame({"h1": y})
    pred = {"cand": pd.DataFrame({"h1": good}), "ref": pd.DataFrame({"h1": bad})}
    seeds = {"cand": {0: pd.DataFrame({"h1": good}), 1: pd.DataFrame({"h1": bad * 0.0 + np.arange(len(bad))})},
             "ref": {0: pred["ref"]}}
    res = SC.score_heads(labels, g, "cand", pred, seeds, {"h1": ["ref"]}, ["h1"], n_boot=200)
    assert not res["h1"]["vs"]["ref"]["seeds_ok"] and not res["h1"]["claim"]


def test_group_centred_r2_removes_group_offsets():
    y, g, good, _ = _toy()
    offs = g.map({k: 10.0 * i for i, k in enumerate(sorted(g.unique()))})
    a = SC.group_centred_r2(y + offs, good, g)
    b = SC.group_centred_r2(y, good, g)
    assert abs(a - b) < 1e-9


def test_candidate_per_head_and_row_bootstrap_reported():
    y, g, good, bad = _toy()
    labels = pd.DataFrame({"h1": y, "h2": y})
    pred = {"m1": pd.DataFrame({"h1": good, "h2": bad}), "m2": pd.DataFrame({"h1": bad, "h2": good}),
            "ref": pd.DataFrame({"h1": bad, "h2": bad})}
    seeds = {k: {0: v} for k, v in pred.items()}
    res = SC.score_heads(labels, g, {"h1": "m1", "h2": "m2"}, pred, seeds, {"h1": ["ref"], "h2": ["ref"]},
                         ["h1", "h2"], n_boot=200)
    assert res["h1"]["candidate"] == "m1" and res["h2"]["candidate"] == "m2"
    assert res["h1"]["claim"] and res["h2"]["claim"]
    rb = res["h1"]["vs"]["ref"]["row_bootstrap"]
    assert rb["diff"] == res["h1"]["vs"]["ref"]["diff"] and rb["ci_low"] > 0
    assert res["h1"]["ci_low"] <= res["h1"]["rho"] <= res["h1"]["ci_high"]


def test_registered_analysis_holms_across_model_and_comparator_pairs():
    y, g, good, bad = _toy()
    pred = {"mstar": pd.DataFrame({"t": good}), "sec": pd.DataFrame({"t": bad}),
            "r1": pd.DataFrame({"t": bad}), "r2": pd.DataFrame({"t": bad * 0.5})}
    seeds = {k: {0: v} for k, v in pred.items()}
    res = SC.score_registered(y, g, ["mstar", "sec"], pred, seeds, ["r1", "r2"], "t", n_boot=200)
    assert res["n_tests"] == 4
    assert res["models"]["mstar"]["label"] and res["models"]["mstar"]["vs"]["r1"]["better_than"]
    assert not res["models"]["sec"]["label"]                 # only the primary model can carry the label
    assert not res["models"]["sec"]["vs"]["r1"]["better_than"]


def test_e1_a_seed_whose_ci_includes_zero_blocks_the_claim_even_above_by_point():
    """England review E1 (failing before the fix): every candidate seed is above the comparator by point estimate,
    but seed 1's gain is tiny, so its cluster CI includes 0 and the claim must fail."""
    y, g, good, bad = _toy(seed=4)
    rng = np.random.default_rng(9)
    near = pd.Series(rng.normal(size=len(y)), index=y.index) + 0.08 * y   # weak signal, independent of `bad`
    labels = pd.DataFrame({"h1": y})
    pred = {"cand": pd.DataFrame({"h1": (good + near) / 2}), "ref": pd.DataFrame({"h1": bad})}
    seeds = {"cand": {0: pd.DataFrame({"h1": good}), 1: pd.DataFrame({"h1": near})}, "ref": {0: pred["ref"]}}
    assert SC.seeds_all_above(y.to_numpy(), {s: f["h1"].to_numpy() for s, f in seeds["cand"].items()},
                              {0: bad.to_numpy()})                   # the old point-estimate rule would pass
    res = SC.score_heads(labels, g, "cand", pred, seeds, {"h1": ["ref"]}, ["h1"], n_boot=300)
    v = res["h1"]["vs"]["ref"]
    assert v["seed_pairs"]["1|0"]["ci_low"] <= 0 and v["seeds_ok"] is False and res["h1"]["claim"] is False
    assert v["seed_pairs"]["0|0"]["holm_reject"] is True
