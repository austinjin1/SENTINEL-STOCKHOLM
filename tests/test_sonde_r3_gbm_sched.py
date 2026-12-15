# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Entry 23 (lead-approved 2026-12-15): GBM-hourly scheduling only.
- The per-fold CPU build cache leaves every booster's inputs identical: the booster keys hash the feature
  matrices, fit and ES labels, columns, params and seed, and the fit and ES rows are hashed too. They are compared,
  not the boosters (GPU LightGBM is not refit-reproducible; lead ruling 59ef15b99591).
- The cache is keyed (fold, data, pins, code), written atomically, and refused on any mismatch.
- The start-room rule counts only boosters the process fitted itself. The 115-min limit, the 119-min abort and the
  105-min forecast start are unchanged, so every segment still ends within 2 h.
These tests fail on entry 22's code."""


import json
from types import SimpleNamespace

import numpy as np
import pytest

from sentinel.models.sonde_r3 import gbm_hourly as G
from sentinel.models.sonde_v2 import gbm_resume as GR
from test_sonde_r3_chronos_sites import _driver
from test_sonde_r3_gbm import _cfg, _quiet, world  # noqa: F401  (the module fixture)

ORIG_BOOSTER_KEY = GR.booster_key                                          # wrapped afresh per call
PARTS = dict(fold=1, folds_sha256="f" * 64, snapshot_sha256="s" * 64, listing_sha256="l" * 64)


def _key(m, **over):
    a = {**PARTS, **over}
    return m.gbm_cache_key(a["fold"], {"codepin_row": "ROW", "verify": {"x": {"sha256": "v"}}}, a["folds_sha256"],
                           a["snapshot_sha256"], a["listing_sha256"])


def _booster_inputs(w, hxt, extra, store, monkeypatch):
    """Every booster key (and parts) a unit's fit computes, plus the unit's fit/ES row hashes."""
    seen = []
    orig = ORIG_BOOSTER_KEY

    def rec(params, **kw):
        key, parts = orig(params, **kw)
        seen.append((key, json.dumps(parts, sort_keys=True, default=str)))
        return key, parts
    monkeypatch.setattr(GR, "booster_key", rec)
    cfg = _cfg("Q19")
    m = G.GBMHourly(G.HourlyFeatures(hxt, extra, cfg=cfg), cfg)
    fit, es, _ = w.rows
    out = m.fit_var_lead("temp_c_mean", 6, fit_rows=fit, es_rows=es, use="real", store_root=store, config="Q19",
                         log=_quiet)
    return seen, (out.get("fit_rows_sha256"), out.get("es_rows_sha256"))


def test_the_cache_leaves_every_booster_input_identical(world, tmp_path, monkeypatch):  # noqa: F811
    m = _driver()
    monkeypatch.setattr(m, "RUN", tmp_path)
    monkeypatch.setattr(m, "GBM_CACHE_MIN_FREE_GB", 0)               # tmp is on / (the floor is tested below)
    key, parts = _key(m)
    b = {"hxt": world.hxt, "rows": {"fit": world.rows[0], "es": world.rows[1]}}
    assert m.gbm_cache_save(key, parts, {"b": b, "extra": world.extra}, log=_quiet)
    got = m.gbm_cache_load(key, parts)
    direct = _booster_inputs(world, world.hxt, world.extra, tmp_path / "s1", monkeypatch)
    cached = _booster_inputs(world, got["b"]["hxt"], got["extra"], tmp_path / "s2", monkeypatch)
    assert len(direct[0]) == 19 and direct == cached                       # 19 quantile boosters: identical inputs
    for k in ("fit", "es"):
        assert all(np.array_equal(x, y) for x, y in zip(b["rows"][k], got["b"]["rows"][k]))


def test_the_cache_is_keyed_atomic_and_refused_on_any_mismatch(tmp_path, monkeypatch):
    m = _driver()
    monkeypatch.setattr(m, "RUN", tmp_path)
    monkeypatch.setattr(m, "GBM_CACHE_MIN_FREE_GB", 0)
    key, parts = _key(m)
    for over in ({"fold": 2}, {"folds_sha256": "g" * 64}, {"snapshot_sha256": "t" * 64}, {"listing_sha256": "m" * 64}):
        assert _key(m, **over)[0] != key                                    # every part is in the key
    assert m.gbm_cache_load(key, parts) is None                             # no entry: build
    assert m.gbm_cache_save(key, parts, {"b": {"a": np.arange(5)}, "extra": None}, log=_quiet)
    assert not m.gbm_cache_save(key, parts, {"b": {}, "extra": None}, log=_quiet)   # written once
    assert not list(m._gbm_cache_dir().glob("*.tmp*"))                     # atomic: no partial file left
    assert np.array_equal(m.gbm_cache_load(key, parts)["b"]["a"], np.arange(5))
    _, pk, side = m._gbm_cache_paths(key, 1)
    bad = {**parts, "codepin_row": "OTHER"}
    with pytest.raises(SystemExit, match="key differs"):
        m.gbm_cache_load(key, bad)                                          # the record's parts must match
    raw = bytearray(pk.read_bytes())
    raw[-3] ^= 1
    pk.write_bytes(bytes(raw))
    with pytest.raises(SystemExit, match="not the recorded one"):
        m.gbm_cache_load(key, parts)                                        # a changed payload is refused
    key2, parts2 = _key(m, fold=3)
    monkeypatch.setattr(m, "GBM_CACHE_MIN_FREE_GB", 150)
    monkeypatch.setattr(__import__("shutil"), "disk_usage", lambda d: SimpleNamespace(free=10e9))
    assert not m.gbm_cache_save(key2, parts2, {"b": {}, "extra": None}, log=_quiet)   # < 150 GB free: not written


class _Proc:
    def __init__(self):
        self.fitted, self.clock = [], GR.ProcessClock(t0=0.0, now=lambda: self.now)
        self.now = 0.0


def test_the_start_room_counts_only_this_processs_fits():
    m = _driver()
    p = _Proc()
    c = m.r3_start_clock(p)
    c._now = lambda: p.now
    c.seen(3682.0)                                                          # a loaded booster's time: ignored
    assert c.need() == GR.FIRST_ALLOWANCE_S
    p.now = 30 * 60.0
    assert c.may_start()                                                     # 30 + 40 <= 115 min
    p.fitted.append(["u", "q05", 300.0])
    assert c.need() == GR.FACTOR * 300.0
    p.now = GR.PROCESS_LIMIT_S - GR.FACTOR * 300.0 + 1
    assert not c.may_start()                                                 # the 115-min limit is unchanged
    assert GR.PROCESS_LIMIT_S <= 115 * 60 and GR.ABORT_AT_S <= 120 * 60 and GR.PREDICT_LATEST_S <= 105 * 60
    p.now = 0.0
    entry22 = GR.ProcessClock(t0=0.0, now=lambda: p.now)                    # entry 22's rule, for contrast
    entry22.seen(3682.0)
    assert entry22.need() == GR.FACTOR * 3682.0                             # 92 min: one booster per segment




def test_phase_gbm_builds_once_then_reads_the_cache(tmp_path, monkeypatch):
    m = _driver()
    monkeypatch.setattr(m, "RUN", tmp_path)
    (tmp_path / "folds.json").write_text(json.dumps({"sha256": "f" * 64}))
    from sentinel.models.sonde_r3 import guard as Gd
    from sentinel.models.sonde_r3 import hx_data as HD
    monkeypatch.setattr(Gd, "require_development", lambda what="", **k: {"codepin_row": "ROW", "verify": {}})
    gates = []
    monkeypatch.setattr(m, "snapshot_gate", lambda g, manifest=None: gates.append("snap") or "s" * 64)
    monkeypatch.setattr(m, "check_folds_row", lambda fr, registry_path=None: gates.append("folds") or "row")
    monkeypatch.setattr(HD, "merged_hourly_dir", lambda *a, **k: (tmp_path, {"listing_sha256": "l" * 64}))
    monkeypatch.setattr(m, "GBM_CACHE_MIN_FREE_GB", 0)
    builds = []
    rows = {k: (np.arange(6), np.arange(6)) for k in ("fit", "es", "oof")}

    def build(fold, smoke=False, g=None):
        builds.append(fold)
        return {"rows": rows, "data": {"sites": np.array(["S"] * 6)}, "utc": {}, "hxt": None, "folds_sha256": "f" * 64}
    monkeypatch.setattr(m, "build", build)
    monkeypatch.setattr(G, "load_hourly_extra", lambda *a, **k: {"extra": 1})
    monkeypatch.setattr(G, "HourlyFeatures", lambda *a, **k: None)
    calls = []

    class FakeGBM:
        def __init__(self, feats, cfg):
            pass

        def fit_var_lead(self, v, ld, **kw):
            calls.append((v, ld, kw["fit_rows"], kw["es_rows"], kw["use"], kw["config"]))
            raise GR.ProcessBudgetReached("stop after one unit")
    monkeypatch.setattr(G, "GBMHourly", FakeGBM)

    class P:
        def __init__(self):
            self.fitted, self.clock, self.end = [], GR.ProcessClock(), None

        def finish(self):
            return None
    monkeypatch.setattr(GR.GBMProcess, "start", staticmethod(lambda *a, **k: P()))
    assert m.phase_gbm("Q19", 1) == GR.EXIT_RESUME and builds == [1]           # built and cached
    assert m.phase_gbm("Q19", 1) == GR.EXIT_RESUME and builds == [1]           # read from the cache
    assert gates.count("snap") == 2 and gates.count("folds") == 2               # the gates run either way
    a, b = calls
    assert a[:2] == b[:2] and a[4:] == b[4:]
    for i in (2, 3):
        assert all(np.array_equal(x, y) for x, y in zip(a[i], b[i]))
