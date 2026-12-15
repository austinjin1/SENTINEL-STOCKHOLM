# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Entry 22 (lead-approved 2026-12-14): `--phase gbm --units` fits only the selected GBM-hourly units.
- The selected path calls exactly the per-unit code of the sequential run: the same function and the same
  GBMHourly.fit_var_lead call with identical arguments.
- Each unit keeps its own seed derivation, store directory and lock. Those live inside fit_var_lead and gbm_resume,
  which do not change.
- The selected path writes no out-of-fold file. It skips a unit another process holds.
- The sequential run waits for a held unit, within its process budget (exit 75).
These tests fail on entry 21's code. Fakes only, CPU."""

from types import SimpleNamespace

import numpy as np
import pytest

from sentinel.models.sonde_r3 import gbm_hourly as GH
from sentinel.models.sonde_r3 import guard as G
from sentinel.models.sonde_r3 import hx_data as HD
from sentinel.models.sonde_v2 import gbm_resume as GR
from test_sonde_r3_chronos_sites import _driver

ALL = [(v, ld) for v in HD.PRIMARY for ld in HD.LEADS_H]


class Proc:
    def __init__(self):
        self.end, self.rooms = None, []
        self.fitted, self.clock = [], GR.ProcessClock()                      # entry 23: the start-room clock

    def require_room(self, what):
        self.rooms.append(what)

    def summary(self):
        return {"gpu": 0}

    def finish(self):
        return None


@pytest.fixture
def env(tmp_path, monkeypatch):
    m = _driver()
    monkeypatch.setattr(m, "RUN", tmp_path)
    monkeypatch.setattr(G, "require_development", lambda what="", **k: {"codepin_row": "ROW"})
    (tmp_path / "folds.json").write_text('{"sha256": "f"}')                 # entry 23: read before the build
    monkeypatch.setattr(m, "snapshot_gate", lambda g, manifest=None: "s")
    monkeypatch.setattr(m, "check_folds_row", lambda fr, registry_path=None: "row")
    monkeypatch.setattr(m, "GBM_CACHE_MIN_FREE_GB", 10 ** 9)                # these fakes do not pickle: no cache
    n = 12
    rows = {k: (np.arange(n), np.arange(n)) for k in ("fit", "es", "oof")}
    z = (lambda si: np.zeros((si.size, 5, 5)))
    hxt = SimpleNamespace(hourly_targets=lambda si, ti: {"yh": z(si), "yh_cm": z(si),
                                                          "yh_cs": np.ones((si.size, 5, 5))})
    b = {"rows": rows, "data": SimpleNamespace(sites=np.array(["S"] * n)), "utc": {}, "hxt": hxt,
         "folds_sha256": "f", "prod": SimpleNamespace(info={}), "hourly_dir_record": {}, "same_sensor": {}}
    monkeypatch.setattr(m, "build", lambda fold, smoke=False, g=None: b)
    monkeypatch.setattr(GH, "load_hourly_extra", lambda *a, **k: None)
    monkeypatch.setattr(GH, "HourlyFeatures", lambda *a, **k: None)
    monkeypatch.setattr(HD, "merged_hourly_dir", lambda *a, **k: (tmp_path, {"listing_sha256": "l"}))
    calls, procs = [], []

    class FakeGBM:
        busy = set()

        def __init__(self, feats, cfg):
            pass

        def fit_var_lead(self, v, ld, **kw):
            if (v, ld) in FakeGBM.busy:
                raise GR.UnitBusy(f"{v}|{ld}")
            calls.append((v, ld, kw))
            return {"n_fit": 1, "n_es": 1, "skipped": False}

        def predict_all(self, si, ti, use):
            return np.zeros((si.size, 5, 3, 19), np.float32)

    monkeypatch.setattr(GH, "GBMHourly", FakeGBM)

    def start(*a, **k):
        p = Proc()
        procs.append(p)
        return p
    monkeypatch.setattr(GR.GBMProcess, "start", staticmethod(start))
    return SimpleNamespace(m=m, b=b, calls=calls, procs=procs, gbm=FakeGBM, tmp=tmp_path)


def _same(c_full, c_sel, proc_full, proc_sel):
    (v1, l1, k1), (v2, l2, k2) = c_full, c_sel
    assert (v1, l1) == (v2, l2) and set(k1) == set(k2)
    for k in k1:
        if k == "process":
            assert k1[k] is proc_full and k2[k] is proc_sel                 # each run's own GPU process
        elif k == "log":
            continue
        else:
            assert k1[k] is k2[k] or k1[k] == k2[k], k                       # the same rows, store, use, config


def test_units_parse_in_the_stamped_order():
    m = _driver()
    assert m.gbm_units(None) == ALL
    assert m.gbm_units("do_mgl_mean:72,temp_c_mean:48") == [("do_mgl_mean", 72), ("temp_c_mean", 48)]
    for bad in ("temp_c_mean:7", "ph:6", "temp_c_mean"):
        with pytest.raises(SystemExit):
            m.gbm_units(bad)


def test_selected_units_call_exactly_the_sequential_per_unit_code(env):
    assert env.m.phase_gbm("Q19", 1) == 0                                    # the sequential run
    full = list(env.calls)
    assert [(v, ld) for v, ld, _ in full] == ALL
    oof = env.tmp / "fold1" / "gbm_hourly_Q19" / "oof_gbm_hourly_Q19.npz"
    assert oof.exists()
    oof.unlink()
    env.calls.clear()
    sel = "do_mgl_mean:72,temp_c_mean:48"
    assert env.m.phase_gbm("Q19", 1, sel) == 0                               # a lane
    assert [(v, ld) for v, ld, _ in env.calls] == [("do_mgl_mean", 72), ("temp_c_mean", 48)]
    for c in env.calls:
        _same(full[ALL.index((c[0], c[1]))], c, env.procs[0], env.procs[1])
    assert not oof.exists()                                                  # a lane predicts nothing
    rec = (env.tmp / "fold1" / "parity.jsonl").read_text().splitlines()[-1]
    assert '"phase": "units"' in rec and "do_mgl_mean|72" in rec


def test_a_lane_skips_a_held_unit_and_the_sequential_run_waits(env, monkeypatch):
    env.gbm.busy = {("temp_c_mean", 48)}
    assert env.m.phase_gbm("Q19", 1, "temp_c_mean:48,spcond_uscm_mean:6") == 0
    assert [(v, ld) for v, ld, _ in env.calls] == [("spcond_uscm_mean", 6)]   # the held unit is skipped
    env.calls.clear()
    waits = []

    def sleep(s):                                                            # the other process finishes meanwhile
        waits.append(s)
        env.gbm.busy = set()
    monkeypatch.setattr(env.m.time, "sleep", sleep)
    env.gbm.busy = {("temp_c_mean", 48)}
    assert env.m.phase_gbm("Q19", 1) == 0
    assert [(v, ld) for v, ld, _ in env.calls] == ALL and waits == [env.m.GBM_UNIT_WAIT_S]
    assert any("temp_c_mean|48" in r for r in env.procs[-1].rooms)          # the budget is checked before waiting


def test_the_wait_respects_the_process_budget(env, monkeypatch):
    env.gbm.busy = {("temp_c_mean", 6)}

    def no_room(self, what):
        raise GR.ProcessBudgetReached(what)
    monkeypatch.setattr(Proc, "require_room", no_room)
    assert env.m.phase_gbm("Q19", 1) == GR.EXIT_RESUME
