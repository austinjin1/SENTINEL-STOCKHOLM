# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Tests of the round-3 folds, the CV driver's configuration rules and its out-of-fold scoring (synthetic)."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sentinel.models.sonde_r3 import folds_r3 as F
from sentinel.models.sonde_r3 import hx_data as HD

REPO = Path(__file__).resolve().parents[1]


def _driver():
    spec = importlib.util.spec_from_file_location("sonde_r3_cv", REPO / "scripts" / "train" / "sonde_r3_cv.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["sonde_r3_cv"] = m
    spec.loader.exec_module(m)
    return m


class FakeData:
    def __init__(self, n=60, seed=0):
        r = np.random.default_rng(seed)
        self.sites = [f"T{i:04d}" for i in range(n)]
        self.roles = np.array(r.choice(["train", "val", "test"], n, p=[0.6, 0.2, 0.2]))
        self.split = SimpleNamespace(basin_group={s: f"G{i // 3}" for i, s in enumerate(self.sites)})

    def site_idx(self, roles):
        return np.flatnonzero(np.isin(self.roles, list(roles)))


def test_folds_partition_whole_groups_and_are_deterministic():
    d = FakeData()
    has = np.ones(len(d.sites), bool)
    has[::7] = False                                                   # sites without an hourly table stay out
    rec, rec2 = F.make_folds(d, has), F.make_folds(d, has)
    assert rec["sha256"] == rec2["sha256"] and rec["k"] == 3 and rec["seed"] == 20261207
    pool = {d.sites[i] for i in d.site_idx(["train", "val"]) if has[i]}
    oof_all = [s for f in rec["folds"].values() for s in f["oof"]]
    assert sorted(oof_all) == sorted(pool)                             # every pool site is scored exactly once
    grp = d.split.basin_group
    for f in rec["folds"].values():
        parts = [set(f[k]) for k in ("fit", "es", "oof")]
        assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
        gsets = [{grp[s] for s in p} for p in parts]
        assert not (gsets[0] & gsets[1] or gsets[0] & gsets[2] or gsets[1] & gsets[2])   # groups never split
        assert len(f["es"]) > 0


def test_configuration_rules():
    m = _driver()
    with pytest.raises(SystemExit):
        m._cfg("rnh_hourly", "R1")                                      # single-target needs --target
    with pytest.raises(SystemExit):
        m._cfg("sonde_hx", "C1", target=0)                              # multi-task takes no --target
    assert m._cfg("sonde_hx", "C1").targets == tuple(range(len(HD.HX_VARS)))
    assert m._cfg("sonde_hx", "A3", target=2).targets == (2,)           # ablation A3: one network per variable
    p1 = m._cfg("padron_tft", "P1", target=0)
    assert (p1.batch, p1.max_epochs, p1.patience, p1.lr, p1.optimizer, p1.amp) == (64, 200, 60, 0.0033, "adam", False)
    p2 = m._cfg("padron_tft", "P2", target=0)
    assert (p2.batch, p2.max_epochs, p2.patience) == (256, 30, 4)       # the shared schedule
    for arm, cfgs in m.CONFIGS.items():
        selectable = [c for c in cfgs if not c.startswith("A")]
        assert len(selectable) == 2, arm                                 # tuning parity: 2 configurations


def test_task_weights_are_inverse_pooled_sd():
    m = _driver()
    r = np.random.default_rng(3)
    y = np.stack([r.normal(scale=s, size=(5000, 5)) for s in (0.5, 2.0, 1.0, 1.0, 4.0)], -1)
    y[::7, :, 1] = np.nan

    class H:
        def hourly_targets(self, si, ti):
            return {"yh": y[si]}
    w = m.task_weights(H(), (np.arange(5000), np.zeros(5000, np.int64)), n_max=4000)
    assert np.allclose(w, (2.0, 0.5, 1.0, 1.0, 0.25), rtol=0.05)


def _oof(path, n, q_shift, targets, seed=0):
    r = np.random.default_rng(seed)
    V = len(HD.HX_VARS)
    ym = (10 + r.normal(size=(n, 5, V))).astype(np.float32)
    ym[:, :, 1] = np.log(400.0) + 0.1 * r.normal(size=(n, 5))         # SC model space
    ym[:, :, 2] = 8 + r.normal(size=(n, 5))
    lv = np.linspace(-1.64, 1.64, 19)
    qm = np.stack([ym[:, :, t, None] + q_shift + lv for t in targets], 2).astype(np.float32)
    np.savez(path, si=np.arange(n), ti=np.zeros(n, np.int64), qm=qm, ym=ym,
             sites=np.array([f"T{i % 8:04d}" for i in range(n)]), targets=np.asarray(targets))   # ≥ MIN_ROWS per site
    return path


def test_score_oof_parity_and_direction(tmp_path, monkeypatch):
    m = _driver()
    monkeypatch.setattr(HD, "site_meta", lambda s: pd.DataFrame({"huc4": [f"H{int(x[1:]) % 8}" for x in s]},
                                                                  index=list(s)))
    c = _oof(tmp_path / "c.npz", 400, 0.0, [0, 1, 2])
    per_var = {v: _oof(tmp_path / f"r{j}.npz", 400, 0.8, [HD.HX_VARS.index(v)]) for j, v in enumerate(HD.PRIMARY)}
    res = m.score_oof(c, per_var, 1)
    assert set(res) == set(HD.PRIMARY) and all(res[v]["s1"] > 0.05 for v in res)   # biased reference loses
    worse = m.score_oof(_oof(tmp_path / "w.npz", 400, 0.8, [0, 1, 2]), c, 1)
    assert all(worse[v]["s1"] < -0.05 for v in worse)
    bad = _oof(tmp_path / "b.npz", 399, 0.0, [0, 1, 2])
    with pytest.raises(RuntimeError):
        m.score_oof(c, bad, 1)                                         # different rows: parity error
