# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Entry 24 (lead-approved 2026-12-15): chunked, resumable GBM-hourly forecast for folds 2 and 3.
- The chunked forecast is byte-identical to a single pass on the same boosters: with a fake row-wise predictor,
  and with one real CPU-fitted unit.
- It resumes after a budget exit (75) without recomputing finished chunks.
- A saved chunk for other rows or boosters, or with a changed array, is refused.
- A chunk starts only if elapsed + 1.5 x the longest chunk so far (30 min before the first) fits in 115 min, and
  not after the 105-min forecast start. Every chunk thus ends within the 2-h segment.
These tests fail on entry 23's code."""

import numpy as np
import pytest

from sentinel.models.sonde_r3 import gbm_hourly as G
from sentinel.models.sonde_v2 import gbm_resume as GR
from test_sonde_r3_chronos_sites import _driver
from test_sonde_r3_gbm import _cfg, _quiet, world  # noqa: F401  (the module fixture)


class Proc:
    def __init__(self, ages=None):
        self.ages = list(ages or [])
        self.clock = self
        self.calls = 0

    def elapsed(self):
        return self.ages.pop(0) if self.ages else 0.0

    def require_room(self, what):
        self.calls += 1


def fake_predict(si, ti):
    """Row-wise and deterministic, shaped like predict_all: (n, 5, 3, 19)."""
    base = (np.asarray(si, np.float64)[:, None] * 1.37 + np.asarray(ti, np.float64)[:, None] * 0.011
            + np.arange(19)[None, :] * 0.1).astype(np.float32)
    return np.repeat(np.repeat(base[:, None, None, :], 5, 1), 3, 2)


def _rows(n=1003, seed=0):
    r = np.random.default_rng(seed)
    return r.integers(0, 50, n), r.integers(0, 4000, n)


def test_chunked_equals_single_pass_bytewise(tmp_path):
    m = _driver()
    si, ti = _rows()
    q = m.gbm_predict_chunked(fake_predict, si, ti, tmp_path / "c", Proc(), "B", log=_quiet, chunk_rows=97)
    one = fake_predict(si, ti)
    assert q.dtype == one.dtype and q.shape == one.shape and q.tobytes() == one.tobytes()
    assert len(list((tmp_path / "c").glob("c*.npy"))) == 11                 # ceil(1003 / 97)


def test_one_real_unit_chunked_equals_single_pass(world, tmp_path):  # noqa: F811
    m = _driver()
    cfg = _cfg("Q19")
    g = G.GBMHourly(G.HourlyFeatures(world.hxt, world.extra, cfg=cfg), cfg)
    fit, es, held = world.rows
    g.fit_var_lead("temp_c_mean", 6, fit_rows=fit, es_rows=es, use="real", store_root=tmp_path / "s", config="Q19",
                   log=_quiet)
    si = np.concatenate([fit[0], es[0], held[0]])
    ti = np.concatenate([fit[1], es[1], held[1]])

    def unit(s_, t_):
        return g.predict("temp_c_mean", 6, s_, t_, use="real")
    q = m.gbm_predict_chunked(unit, si, ti, tmp_path / "c", Proc(), m.gbm_store_sha(tmp_path / "s"), log=_quiet,
                              chunk_rows=max(1, si.size // 7))
    one = unit(si, ti)
    assert np.isfinite(one).any() and q.tobytes() == one.tobytes()


def test_resume_after_a_budget_exit_and_refusals(tmp_path):
    m = _driver()
    si, ti = _rows(500)
    d = tmp_path / "c"
    proc = Proc(ages=[0.0, 0.0, GR.PROCESS_LIMIT_S])                       # the third chunk has no room
    with pytest.raises(GR.ProcessBudgetReached):
        m.gbm_predict_chunked(fake_predict, si, ti, d, proc, "B", log=_quiet, chunk_rows=100)
    assert len(list(d.glob("c*.npy"))) == 2
    seen = []

    def counting(s_, t_):
        seen.append(len(s_))
        return fake_predict(s_, t_)
    q = m.gbm_predict_chunked(counting, si, ti, d, Proc(), "B", log=_quiet, chunk_rows=100)
    assert seen == [100, 100, 100] and q.tobytes() == fake_predict(si, ti).tobytes()   # only the missing chunks
    with pytest.raises(SystemExit, match="other rows or boosters"):
        m.gbm_predict_chunked(fake_predict, si, ti, d, Proc(), "OTHER", log=_quiet, chunk_rows=100)
    with pytest.raises(SystemExit, match="other rows or boosters"):
        m.gbm_predict_chunked(fake_predict, si[::-1], ti[::-1], d, Proc(), "B", log=_quiet, chunk_rows=100)
    arr = np.load(d / "c00001.npy")
    arr[0, 0, 0, 0] += 1
    np.save(d / "c00001.npy", arr)
    with pytest.raises(SystemExit, match="not the recorded array"):
        m.gbm_predict_chunked(fake_predict, si, ti, d, Proc(), "B", log=_quiet, chunk_rows=100)


def test_a_chunk_starts_only_with_room(tmp_path):
    m = _driver()
    si, ti = _rows(10)
    late = GR.PROCESS_LIMIT_S - m.GBM_PREDICT_FIRST_S + 1                   # 30 min would cross 115 min
    with pytest.raises(GR.ProcessBudgetReached):
        m.gbm_predict_chunked(fake_predict, si, ti, tmp_path / "c", Proc(ages=[late]), "B", log=_quiet)
    p = Proc()
    m.gbm_predict_chunked(fake_predict, si, ti, tmp_path / "d", p, "B", log=_quiet, chunk_rows=5)
    assert p.calls == 2                                                      # the 105-min start, before every chunk
    assert GR.PROCESS_LIMIT_S <= 115 * 60 and GR.PREDICT_LATEST_S <= 105 * 60
