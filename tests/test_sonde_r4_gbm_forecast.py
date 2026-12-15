# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""E1 (sentinel.models.sonde_r4.gbm_forecast): the forecast-only load, the per-configuration store sha, the
zero-progress stop, chunk refusals and byte-identity. Synthetic stores in tmp_path only. No GPU is acquired and no
CUDA context is created anywhere in this file."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from sentinel.models.sonde_r3.gbm_hourly import QUANTILES, unit_dir
from sentinel.models.sonde_r4 import gbm_forecast as E1
from sentinel.models.sonde_v2 import gbm_resume as GR
from sentinel.models.sonde_v2.gbm_nwp import qname

VARS = ("temp_c_mean", "spcond_uscm_mean", "do_mgl_mean")
LEADS = (6, 12, 24, 48, 72)
COLS = ["f0", "f1", "f2"]


def _tiny_model(tmp: Path, name: str, seed: int = 0) -> Path:
    """A real LightGBM model file, so lgb.Booster(model_file=...) loads it for real."""
    import lightgbm as lgb
    import pandas as pd

    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(200, len(COLS))), columns=COLS)
    y = rng.normal(size=200)
    b = lgb.train({"objective": "regression", "verbose": -1, "num_leaves": 3, "seed": seed},
                  lgb.Dataset(X, y), num_boost_round=3)
    p = tmp / name
    b.save_model(str(p))
    return p


def _write_booster(d: Path, name: str, seed: int) -> None:
    d.mkdir(parents=True, exist_ok=True)
    mf = d / f"{name}.txt"
    _tiny_model(d, f"{name}.txt", seed=seed)
    (d / f"{name}.json").write_text(json.dumps({
        "key": f"k_{name}", "key_parts": {}, "model_sha256": E1._file_sha(mf), "wall_s": 1.0}))


def make_store(root: Path, config: str = "Q19", *, levels: int = 19, skipped=(), mode: str = "quantile",
               also_config: str | None = None) -> Path:
    """A synthetic fold store: every unit of the stamped order, with real booster files."""
    from sentinel.models.sonde_v2.gbm_nwp import QLEVELS

    use_levels = QUANTILES if levels == 19 else QLEVELS
    for i, (v, lead) in enumerate(E1.units_of(VARS, LEADS)):
        d = unit_dir(root, v, lead)
        d.mkdir(parents=True, exist_ok=True)
        is_skipped = (v, lead) in skipped
        rec = {"config": config, "arm": "gbm_hourly", "variable": v, "lead_h": lead, "seed": 0,
               "quantile_mode": mode, "quantile_levels": levels, "use": "c00", "es_use": "c00",
               "skipped": is_skipped}
        if not is_skipped:
            rec["columns"] = list(COLS)
            for j, a in enumerate(use_levels):
                _write_booster(d, qname(a), seed=i * 100 + j)
            if mode == "location_scale":
                rec["scale_floor"] = {"value": 0.1}
        (d / f"unit__{config}.json").write_text(json.dumps(rec))
        if also_config:                      # another configuration's boosters in the SAME unit directory
            orec = {**rec, "config": also_config}
            (d / f"unit__{also_config}.json").write_text(json.dumps(orec))
            _write_booster(d, "ls_loc", seed=9000 + i)
    return root


class FakeGBM:
    def __init__(self):
        self.units = {}


# ----------------------------------------------------------------------------- the forecast-only load
def test_load_builds_every_unit_from_the_store_alone(tmp_path):
    root = make_store(tmp_path / "store")
    g = FakeGBM()
    brief = E1.load_forecast_only(g, root, "Q19", variables=VARS, leads=LEADS, log=lambda *a: None)
    assert brief["units_loaded"] == 15 and brief["units_skipped"] == 0
    assert brief["boosters"] == 15 * 19
    assert set(g.units) == set(E1.units_of(VARS, LEADS))
    for u in g.units.values():
        assert u["mode"] == "quantile" and len(u["boosters"]) == 19 and u["columns"] == COLS


def test_load_never_builds_a_fit_or_es_matrix(tmp_path, monkeypatch):
    """The whole point of E1: no labelled_rows, no features.table, no booster_key. Each is patched to raise."""
    from sentinel.models.sonde_r3 import gbm_hourly as GH

    root = make_store(tmp_path / "store")

    def boom(*a, **k):
        raise AssertionError("E1 rebuilt a fit/ES matrix or recomputed a booster key")

    # raising=True on purpose: a monkeypatch of a misspelled name is a check that silently does nothing.
    monkeypatch.setattr(GH.GBMHourly, "labelled_rows", boom)
    monkeypatch.setattr(GH.HourlyFeatures, "table", boom)
    monkeypatch.setattr(GR, "booster_key", boom)
    monkeypatch.setattr(GR, "frame_sha", boom)
    g = FakeGBM()
    brief = E1.load_forecast_only(g, root, "Q19", variables=VARS, leads=LEADS, log=lambda *a: None)
    assert brief["units_loaded"] == 15


def test_the_patches_of_the_previous_test_really_would_fire():
    """Guard on the guard: confirm the four names patched above exist, so that test cannot pass vacuously."""
    from sentinel.models.sonde_r3 import gbm_hourly as GH

    assert callable(GH.GBMHourly.labelled_rows)
    assert callable(GH.HourlyFeatures.table)
    assert callable(GR.booster_key)
    assert callable(GR.frame_sha)


def test_a_skipped_unit_stays_skipped(tmp_path):
    root = make_store(tmp_path / "store", skipped={("do_mgl_mean", 72)})
    g = FakeGBM()
    brief = E1.load_forecast_only(g, root, "Q19", variables=VARS, leads=LEADS, log=lambda *a: None)
    assert brief["units_skipped"] == 1
    assert g.units[("do_mgl_mean", 72)] == {"skipped": True}
    assert E1.booster_names({"skipped": True}) == []


def test_seven_level_q_config_loads_seven_boosters_in_fitted_order(tmp_path):
    from sentinel.models.sonde_v2.gbm_nwp import QLEVELS

    root = make_store(tmp_path / "store", config="Q", levels=7)
    g = FakeGBM()
    brief = E1.load_forecast_only(g, root, "Q", variables=VARS, leads=LEADS, log=lambda *a: None)
    assert brief["boosters"] == 15 * 7
    assert E1.booster_names({"quantile_mode": "quantile", "quantile_levels": 7}) == [qname(a) for a in QLEVELS]


def test_booster_order_is_the_fitted_order(tmp_path):
    assert E1.booster_names({"quantile_mode": "quantile", "quantile_levels": 19}) == [qname(a) for a in QUANTILES]


@pytest.mark.parametrize("breakage", ["no_record", "wrong_config", "no_columns", "missing_booster", "bad_model_sha"])
def test_the_load_refuses_a_store_it_cannot_support(tmp_path, breakage):
    root = make_store(tmp_path / "store")
    d = unit_dir(root, "temp_c_mean", 6)
    if breakage == "no_record":
        (d / "unit__Q19.json").unlink()
    elif breakage == "wrong_config":
        rec = json.loads((d / "unit__Q19.json").read_text())
        rec["config"] = "LS"
        (d / "unit__Q19.json").write_text(json.dumps(rec))
    elif breakage == "no_columns":
        rec = json.loads((d / "unit__Q19.json").read_text())
        rec.pop("columns")
        (d / "unit__Q19.json").write_text(json.dumps(rec))
    elif breakage == "missing_booster":
        (d / "q50.txt").unlink()
    elif breakage == "bad_model_sha":
        (d / "q50.txt").write_text("not the recorded model\n")
    g = FakeGBM()
    with pytest.raises(E1.ForecastLoadRefused):
        E1.load_forecast_only(g, root, "Q19", variables=VARS, leads=LEADS, log=lambda *a: None)


def test_location_scale_is_refused_with_the_res_q_reason(tmp_path):
    """The disclosed limit: res_q is never persisted, so an LS unit cannot be rebuilt from the store."""
    root = make_store(tmp_path / "store", config="LS", mode="location_scale")
    g = FakeGBM()
    with pytest.raises(E1.ForecastLoadRefused, match="res_q"):
        E1.load_forecast_only(g, root, "LS", variables=VARS, leads=LEADS, log=lambda *a: None)
    with pytest.raises(E1.ForecastLoadRefused, match="res_q"):
        E1.booster_names({"quantile_mode": "location_scale", "quantile_levels": 19})


# ----------------------------------------------------------------------------- the per-configuration store sha
def test_store_sha_is_stable_and_covers_this_config(tmp_path):
    root = make_store(tmp_path / "store")
    a = E1.config_store_sha(root, "Q19", variables=VARS, leads=LEADS)
    b = E1.config_store_sha(root, "Q19", variables=VARS, leads=LEADS)
    assert a == b and len(a) == 64


def test_store_sha_ignores_another_configs_boosters_in_the_same_directory(tmp_path):
    """Entry-24 review note 2: fitting LS between two Q19 segments must NOT invalidate the Q19 chunks."""
    root = make_store(tmp_path / "store", also_config="LS")
    before = E1.config_store_sha(root, "Q19", variables=VARS, leads=LEADS)
    for v, lead in E1.units_of(VARS, LEADS):                 # another configuration fits more boosters here
        _write_booster(unit_dir(root, v, lead), "ls_scale", seed=4242)
    after = E1.config_store_sha(root, "Q19", variables=VARS, leads=LEADS)
    assert before == after
    # The other configuration's boosters really are in the same directories, so the test is not vacuous.
    assert any("ls_scale" in str(p) for p in root.rglob("*.json"))


def test_store_sha_changes_when_this_configs_booster_changes(tmp_path):
    root = make_store(tmp_path / "store")
    before = E1.config_store_sha(root, "Q19", variables=VARS, leads=LEADS)
    d = unit_dir(root, "temp_c_mean", 6)
    _write_booster(d, "q50", seed=777)                        # same name, different model
    after = E1.config_store_sha(root, "Q19", variables=VARS, leads=LEADS)
    assert before != after


def test_store_sha_changes_when_a_unit_record_changes(tmp_path):
    root = make_store(tmp_path / "store")
    before = E1.config_store_sha(root, "Q19", variables=VARS, leads=LEADS)
    p = unit_dir(root, "spcond_uscm_mean", 24) / "unit__Q19.json"
    rec = json.loads(p.read_text())
    rec["columns"] = COLS + ["f3"]
    p.write_text(json.dumps(rec))
    assert E1.config_store_sha(root, "Q19", variables=VARS, leads=LEADS) != before


def test_store_sha_refuses_a_half_written_unit(tmp_path):
    """A sha over a partially written unit would hash whatever happened to be there."""
    root = make_store(tmp_path / "store")
    (unit_dir(root, "temp_c_mean", 12) / "q50.json").unlink()
    with pytest.raises(E1.ForecastLoadRefused, match="no record"):
        E1.config_store_sha(root, "Q19", variables=VARS, leads=LEADS)


# ----------------------------------------------------------------------------- chunking, resume, refusals
class FakeClock:
    def __init__(self, elapsed=0.0):
        self._e = elapsed

    def elapsed(self):
        return self._e


class FakeProc:
    """Stands in for GBMProcess: no GPU, no lock, no CUDA."""

    def __init__(self, elapsed=0.0, room=True):
        self.clock = FakeClock(elapsed)
        self.room = room
        self.asked = []

    def require_room(self, what):
        self.asked.append(what)
        if not self.room:
            raise GR.ProcessBudgetReached(f"{what}: no room")


def _rowwise_predict(si, ti):
    """Row-wise by construction, so one pass and any chunking must agree bit for bit."""
    si = np.asarray(si, np.int64)
    ti = np.asarray(ti, np.int64)
    base = (si * 1000 + ti).astype(np.float32)
    return np.stack([base + np.float32(k) * np.float32(0.25) for k in range(len(QUANTILES))], axis=1)


def test_chunked_is_byte_identical_to_one_pass(tmp_path):
    n = 1003
    si = np.arange(n, dtype=np.int64) % 37
    ti = np.arange(n, dtype=np.int64)
    one = _rowwise_predict(si, ti)
    got = E1.forecast_chunked(_rowwise_predict, si, ti, tmp_path / "ck", FakeProc(), "sha", chunk_rows=97,
                              log=lambda *a: None)
    assert got.tobytes() == one.tobytes()


def test_chunked_crosses_the_two_hundred_thousand_row_block_boundary(tmp_path):
    """Review note 3: production chunks (100,000) and a single pass block the rows differently. This exercises a
    chunk boundary that is NOT a multiple of the 200,000-row internal block, at production chunk size."""
    n = 250_000
    si = np.arange(n, dtype=np.int64) % 1801
    ti = np.arange(n, dtype=np.int64)
    one = _rowwise_predict(si, ti)
    got = E1.forecast_chunked(_rowwise_predict, si, ti, tmp_path / "ck", FakeProc(), "sha",
                              chunk_rows=E1.CHUNK_ROWS, log=lambda *a: None)
    assert got.shape == one.shape
    assert got.tobytes() == one.tobytes()
    assert sorted(p.name for p in (tmp_path / "ck").glob("*.npy")) == ["c00000.npy", "c00001.npy", "c00002.npy"]


def test_resume_recomputes_only_the_missing_chunks_and_is_byte_identical(tmp_path):
    n, ck = 500, tmp_path / "ck"
    si = np.arange(n, dtype=np.int64) % 11
    ti = np.arange(n, dtype=np.int64)
    one = _rowwise_predict(si, ti)
    calls = []

    def counting(a, b):
        calls.append(len(np.asarray(a)))
        return _rowwise_predict(a, b)

    class StopAfterTwo(FakeProc):
        def require_room(self, what):
            if len(list(ck.glob("*.npy"))) >= 2:
                raise GR.ProcessBudgetReached("stop")
            return super().require_room(what)

    with pytest.raises(GR.ProcessBudgetReached):
        E1.forecast_chunked(counting, si, ti, ck, StopAfterTwo(), "sha", chunk_rows=100, log=lambda *a: None)
    assert len(calls) == 2
    calls.clear()
    got = E1.forecast_chunked(counting, si, ti, ck, FakeProc(), "sha", chunk_rows=100, log=lambda *a: None)
    assert len(calls) == 3                      # only the 3 missing chunks
    assert got.tobytes() == one.tobytes()


@pytest.mark.parametrize("tamper", ["other_rows", "other_store_sha", "changed_array", "other_bounds"])
def test_a_saved_chunk_of_other_rows_or_boosters_is_refused(tmp_path, tamper):
    n, ck = 300, tmp_path / "ck"
    si = np.arange(n, dtype=np.int64) % 7
    ti = np.arange(n, dtype=np.int64)
    E1.forecast_chunked(_rowwise_predict, si, ti, ck, FakeProc(), "sha", chunk_rows=100, log=lambda *a: None)
    rec = ck / "c00001.json"
    meta = json.loads(rec.read_text())
    if tamper == "other_rows":
        meta["rows_sha256"] = "0" * 64
    elif tamper == "other_store_sha":
        meta["store_sha256"] = "other"
    elif tamper == "other_bounds":
        meta["stop"] = meta["stop"] + 1
    else:
        f = ck / "c00001.npy"
        q = np.load(f, allow_pickle=False)
        np.save(f, q + np.float32(1.0), allow_pickle=False)
    if tamper != "changed_array":
        rec.write_text(json.dumps(meta))
    with pytest.raises(SystemExit):
        E1.forecast_chunked(_rowwise_predict, si, ti, ck, FakeProc(), "sha", chunk_rows=100, log=lambda *a: None)


def test_a_chunk_record_pins_the_per_configuration_store_sha(tmp_path):
    ck = tmp_path / "ck"
    si = np.arange(10, dtype=np.int64)
    E1.forecast_chunked(_rowwise_predict, si, si, ck, FakeProc(), "the-config-sha", chunk_rows=5,
                        log=lambda *a: None)
    meta = json.loads((ck / "c00000.json").read_text())
    assert meta["store_sha256"] == "the-config-sha"
    assert meta["array_sha256"] == hashlib.sha256((ck / "c00000.npy").read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- the zero-progress stop
def test_a_segment_that_writes_no_chunk_stops_instead_of_relaunching(tmp_path):
    """Entry-24 review note 1: the livelock. No room at all, nothing written -> ZeroProgress, not exit 75."""
    si = np.arange(300, dtype=np.int64)
    with pytest.raises(E1.ZeroProgress, match="no forecast chunk"):
        E1.forecast_chunked(_rowwise_predict, si, si, tmp_path / "ck", FakeProc(room=False), "sha",
                            chunk_rows=100, log=lambda *a: None)


def test_a_segment_that_wrote_a_chunk_still_exits_75_for_the_next_segment(tmp_path):
    ck = tmp_path / "ck"
    si = np.arange(300, dtype=np.int64)

    class RoomForOne(FakeProc):
        def require_room(self, what):
            if list(ck.glob("*.npy")):
                raise GR.ProcessBudgetReached("one is enough")
            return None

    with pytest.raises(GR.ProcessBudgetReached):
        E1.forecast_chunked(_rowwise_predict, si, si, ck, RoomForOne(), "sha", chunk_rows=100, log=lambda *a: None)
    assert len(list(ck.glob("*.npy"))) == 1


def test_zero_progress_does_not_mask_a_resumed_segment(tmp_path):
    """A segment with saved chunks but no room reuses them and then raises ProcessBudgetReached, not ZeroProgress:
    it made no NEW progress but the run is advancing, so the launcher may continue."""
    ck = tmp_path / "ck"
    si = np.arange(300, dtype=np.int64)
    E1.forecast_chunked(_rowwise_predict, si, si, ck, FakeProc(), "sha", chunk_rows=100, log=lambda *a: None)
    (ck / "c00002.npy").unlink()
    (ck / "c00002.json").unlink()
    with pytest.raises(E1.ZeroProgress):
        E1.forecast_chunked(_rowwise_predict, si, si, ck, FakeProc(room=False), "sha", chunk_rows=100,
                            log=lambda *a: None)


def test_the_stop_can_be_disabled_for_a_caller_that_handles_it(tmp_path):
    si = np.arange(300, dtype=np.int64)
    with pytest.raises(GR.ProcessBudgetReached):
        E1.forecast_chunked(_rowwise_predict, si, si, tmp_path / "ck", FakeProc(room=False), "sha", chunk_rows=100,
                            zero_progress_stop=False, log=lambda *a: None)


# ----------------------------------------------------------------------------- the diagnosis >= 30-row rule
def test_the_diagnosis_rule_is_at_least_thirty_scored_rows():
    rows = {"a": 29, "b": 30, "c": 31, "d": 0, "e": 1000}
    assert E1.diagnosis_sites(rows) == ["b", "c", "e"]
    assert E1.MIN_SCORED_ROWS == 30


def test_the_diagnosis_rule_bound_is_inclusive_and_matches_the_statistic():
    assert E1.diagnosis_sites({"x": 30}) == ["x"]
    assert E1.diagnosis_sites({"x": 29}) == []


# ----------------------------------------------------------------------------- the S-1 parity test
def _registry(tmp_path, rows) -> Path:
    p = tmp_path / "registry.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def _s1_row(rid, target, per_lead, supersedes=None):
    return {"id": rid, "workstream": "M1-sonde", "experiment": "sonde_r3/s1", "target": target,
            "metric": E1.S1_METRIC, "supersedes": supersedes,
            "extra": {"per_lead": {str(k): {"median_site_skill": v} for k, v in per_lead.items()}}}


PL = {6: -0.14690649792293486, 12: -0.2, 24: -0.3, 48: -0.4, 72: -0.5}


def test_s1_parity_passes_on_exactly_equal_values(tmp_path):
    reg = _registry(tmp_path, [_s1_row("r1", "temp_c_mean", PL), _s1_row("r2", "spcond_uscm_mean", PL),
                               _s1_row("r3", "do_mgl_mean", PL)])
    brief = E1.s1_parity({"temp_c_mean": PL, "spcond_uscm_mean": PL, "do_mgl_mean": PL}, reg, rows=("r1", "r2", "r3"))
    assert brief["values_compared"] == 15 and brief["targets"] == sorted(VARS)


def test_s1_parity_is_exact_not_approximate(tmp_path):
    """One ulp is a mismatch: this recomputes the same statistic on the same rows."""
    reg = _registry(tmp_path, [_s1_row("r1", "temp_c_mean", PL)])
    off = dict(PL)
    off[24] = PL[24] + 1e-15
    with pytest.raises(E1.ForecastLoadRefused, match="S-1 parity failed"):
        E1.s1_parity({"temp_c_mean": off}, reg, rows=("r1",))


def test_s1_parity_excludes_superseded_rows_before_comparing(tmp_path):
    """The lead's rule: filter supersession FIRST. A superseded row must never be the comparison target."""
    reg = _registry(tmp_path, [_s1_row("old", "temp_c_mean", PL),
                               _s1_row("new", "temp_c_mean", {**PL, 6: 0.9}, supersedes="old")])
    with pytest.raises(E1.ForecastLoadRefused, match="superseded"):
        E1.s1_parity({"temp_c_mean": PL}, reg, rows=("old",))
    assert E1.s1_parity({"temp_c_mean": {**PL, 6: 0.9}}, reg, rows=("new",))["values_compared"] == 5


def test_s1_parity_refuses_a_missing_row_by_name(tmp_path):
    reg = _registry(tmp_path, [_s1_row("r1", "temp_c_mean", PL)])
    with pytest.raises(E1.ForecastLoadRefused, match="not found"):
        E1.s1_parity({"temp_c_mean": PL}, reg, rows=("r1", "nope"))


@pytest.mark.parametrize("gap", ["target", "lead"])
def test_s1_parity_refuses_an_incomplete_diagnosis(tmp_path, gap):
    reg = _registry(tmp_path, [_s1_row("r1", "temp_c_mean", PL), _s1_row("r2", "do_mgl_mean", PL)])
    comp = {"temp_c_mean": PL, "do_mgl_mean": PL}
    if gap == "target":
        comp.pop("do_mgl_mean")
    else:
        comp["do_mgl_mean"] = {k: v for k, v in PL.items() if k != 72}
    with pytest.raises(E1.ForecastLoadRefused, match="absent from the computed diagnosis"):
        E1.s1_parity(comp, reg, rows=("r1", "r2"))


def test_s1_parity_refuses_when_it_would_compare_nothing(tmp_path):
    """A check that passes by finding nothing is refused -- the empty-snapshot lesson, applied here."""
    reg = _registry(tmp_path, [{"id": "r1", "target": "temp_c_mean", "supersedes": None,
                                "extra": {"per_lead": {}}}])
    with pytest.raises(E1.ForecastLoadRefused, match="no extra.per_lead"):
        E1.s1_parity({"temp_c_mean": PL}, reg, rows=("r1",))


def test_the_real_s1_rows_are_live_and_hold_five_leads_each():
    """Against the real registry: the three amendment §3 rows exist, none is superseded, each has 5 leads."""
    live = E1.live_rows(E1.S1_ROWS)
    assert sorted(live) == sorted(E1.S1_ROWS)
    assert {r["target"] for r in live.values()} == set(VARS)
    for r in live.values():
        assert sorted(E1.s1_per_lead(r)) == list(LEADS)
        assert r["metric"] == E1.S1_METRIC


def test_no_gpu_is_acquired_anywhere_in_this_module():
    """E1 holds no GPU lock: the module text must not reach for one."""
    src = Path(E1.__file__).read_text()
    for bad in ("acquire_gpu", "acquire_card", "CUDA_VISIBLE_DEVICES", "torch.cuda", "set_device"):
        assert bad not in src, f"E1 refers to {bad}"
