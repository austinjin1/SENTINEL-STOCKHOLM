# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""TF25 look module: statistics, selection, rows and the single-look guards (review F1, F4–F11, F17).

Synthetic data only. Registry writes go to a temporary file, and no TF25 file is read."""

from __future__ import annotations

import json
import os
import signal

import numpy as np
import pandas as pd
import pytest

from sentinel.core import paths
from sentinel.models.litev2 import tf25_look as TL
from sentinel.models.litev2 import tf25_stats as ST


# --------------------------------------------------------------------------- statistics (F1, F12)
def _frame(n_units=30, rows_per=3, seed=0, shift_a=0.0, shift_b=0.0):
    rng = np.random.default_rng(seed)
    g = np.repeat([f"wb{i}" for i in range(n_units)], rows_per)
    y = rng.normal(0.5, 0.4, g.size)
    pa = y + rng.normal(shift_a, 0.05, g.size)
    pb = y + rng.normal(shift_b, 0.05, g.size)
    return y, pa, pb, g


def test_a2_identical_and_better_and_deterministic():
    y, pa, pb, g = _frame(shift_b=0.3)
    r0 = ST.a2_compare(y, pa, pa, g, n_boot=300)
    assert r0["diff"] == 0.0 and r0["n_units"] == 30
    r1, r2 = ST.a2_compare(y, pa, pb, g, n_boot=500), ST.a2_compare(y, pa, pb, g, n_boot=500)
    assert r1 == r2 and r1["diff"] < 0 and r1["ci_excludes_0_better"]


def test_a2_weights_units_equally():
    g = np.array(["big"] * 100 + [f"u{i}" for i in range(20)])
    y = np.zeros(g.size)
    pa, pb = np.where(g == "big", 0.5, 0.0), np.where(g == "big", 0.0, 0.2)
    r = ST.a2_compare(y, pa, pb, g, n_boot=100)
    want = np.array([100 * (10 ** 0.5 - 1)] + [-(100 * (10 ** 0.2 - 1))] * 20).mean()
    assert r["diff"] == pytest.approx(want)


@pytest.mark.parametrize("t,alias", [("turb_fnu", "turbidity"), ("ssc", "tss")])
def test_fnu_and_ssc_are_scored_as_validation(t, alias):
    """F1: FNU and SSC take the MdSA family of their alias over every class; no KeyError, no balanced accuracy."""
    assert ST.metric_target(t) == alias
    sc = np.array(["river_stream", "lake_reservoir", "estuary_coastal"])
    assert ST.population_mask(t, sc).all() and ST.population_name(t) == "all"
    y, pa, pb, g = _frame(shift_b=0.3)
    r = ST.compare_pair(t, y, pa, pb, g, n_boot=200)
    assert r["row_weighted"]["metric"] == "mdsa" and "a2" in r and r["same_sign"] is True


def test_secchi_and_chla_keep_the_lake_population():
    sc = np.array(["river_stream", "lake_reservoir"])
    assert ST.population_mask("secchi", sc).tolist() == [False, True]
    assert ST.population_mask("chla", sc).tolist() == [False, True]
    assert ST.population_mask("turbidity", sc).all()


def test_n2_holm_every_seed():
    assert ST.n2_flags(9, 9, paired=False)["interpretable"] is False
    assert ST.n2_flags(10, 4, paired=True)["interpretable"] is False
    out = {}
    for k, t in enumerate(("secchi", "turbidity", "tss")):
        y, pa, pb, g = _frame(seed=k, shift_b=0.3)
        out[t] = ST.compare_pair(t, y, pa, pb, g, n_boot=300)
    ST.holm_family(out, "a2")
    assert all(r["a2"]["reject"] for r in out.values())
    es = ST.every_seed({0: out["secchi"], 1: out["turbidity"], 2: out["tss"]})
    assert es["every_seed_better"] and es["n_better"] == 3


# --------------------------------------------------------------------------- selection (§23.9; no TabPFN)
def _reg_rows():
    vals = {"r3dec_cf": {"secchi": (34.47, 35.06, 34.72), "turbidity": (83.19, 86.58, 81.07),
                         "tss": (94.82, 89.75, 93.54)},
            "r3dec_cf_mt": {"secchi": (34.42, 33.67, 34.44), "turbidity": (85.60, 83.53, 92.11),
                            "tss": (86.78, 87.30, 87.51)}}
    rows, n = [], 0
    for arm, pat in TL.ARMS.items():
        for t, vs in vals[arm].items():
            for s, v in enumerate(vs):
                n += 1
                rows.append({"id": f"r{n}", "timestamp": f"2026-12-08T00:00:{n:02d}",
                             "experiment": "lite_r3dec/val_national_per_seed", "model": pat.format(s=s), "target": t,
                             "value": v})
    fixed = {"0675c6c5e811": 34.646, "3e3ae4cdd305": 36.092, "93e3c739c1d4": 84.333, "1ceb961a4c60": 87.451,
             "5db544bd7f98": 89.528, "afbf6a22414f": 78.064, "d882e58fe100": 46.7401, "50741018fe5e": 112.2931,
             "9d7cfb00c01c": 102.3647, "41d666b6c7a0": 36.511, "6a6139dd97ba": 90.373}
    rows += [{"id": i, "timestamp": "2026-11-11T00:00:00", "experiment": "x", "model": "x", "target": None,
              "value": v} for i, v in fixed.items()]
    return rows


def test_selection_with_n2_comparators_fence_and_tie():
    """rev1 N-2 (R8): S10's slots go to S5 (Secchi) and S8 (TSS); the fence needs BOTH fixed comparators (M24)."""
    assert TL.FIXED == {"secchi": {"S5_gbm_ctx": "41d666b6c7a0", "P3b_densenet_parity_lr1e-4": "3e3ae4cdd305"},
                        "turbidity": {"S8_gbm_parity_mt": "93e3c739c1d4", "P3a_densenet_lr3e-4": "1ceb961a4c60"},
                        "tss": {"S8_gbm_parity_mt": "6a6139dd97ba", "P3b_densenet_parity_lr1e-4": "afbf6a22414f"}}
    sel = TL.selection(_reg_rows())
    assert "S10_tabpfn" not in json.dumps(sel["fixed_comparators"])
    assert sel["fence"]["r3dec_cf"]["passes_on"] == ["secchi", "turbidity"]
    assert sel["fence"]["r3dec_cf_mt"]["passes_on"] == ["secchi"]       # TSS: beats S8 but not P3b -> no pass
    assert sel["passing_fence"] == ["r3dec_cf", "r3dec_cf_mt"]
    assert sel["tie"] is True and sel["selected"] == "r3dec_cf"
    assert sum(len(v) for v in TL.FIXED.values()) == 6                  # the carrier's Holm family is 6 again


def test_secchi_sentence_is_rev1_n3_text_verbatim():
    assert TL.SECCHI_SENTENCE == ("Comparisons are against the published methods for this task and the stamped "
                                  "baselines; TabPFN, a general-purpose tabular model not used for this task, was "
                                  "excluded by project decision.")
    assert TL.SENTENCE_TARGETS == ("secchi",)


# --------------------------------------------------------------------------- reproduction (F11)
def _rep(cells=None, s8=True):
    cells = cells if cells is not None else {
        f"{n}/national_val/t{i}": {"diff": 0.0} for n, k in TL.REQUIRED_REFITS.items() for i in range(k)}
    return {"cells": cells, "s8_nested": {b: {"exact": s8} for b in ("national_val", "val_p2")}}


def test_reproduction_requires_presence_tolerance_and_exact_s8():
    assert TL.check_reproduction(_rep())["pass"]
    cells = _rep()["cells"]
    drop = {k: v for k, v in cells.items() if not k.startswith("S9_gbm_parity_aft")}
    assert not TL.check_reproduction(_rep(drop))["pass"]                    # a required refit missing
    off = dict(cells)
    off[next(k for k in off if k.startswith("S8_gbm_parity_mt"))] = {"diff": 0.02}
    assert not TL.check_reproduction(_rep(off))["pass"]                     # tolerance 0.01
    assert not TL.check_reproduction(_rep(s8=False))["pass"]                # S8 nested exact
    assert TL.REFIT_TOL == 0.01 and "S10_tabpfn" not in TL.REQUIRED_REFITS


# --------------------------------------------------------------------------- rows (F5, F17, dt_label_days)
@pytest.fixture()
def tf25_dir(tmp_path, monkeypatch):
    """A synthetic TF25 output directory, chip index and exclusion list; the module's pinned shas are patched."""
    d = tmp_path / "tf25"
    store = tmp_path / "store"
    d.mkdir()
    store.mkdir()
    pairs = pd.DataFrame({
        "site_id": ["s1", "s1", "s2", "s3", "s4", "s5"], "item_id": ["i1", "i1", "i2", "i3", "i4", "i5"],
        "target": ["secchi", "tss", "secchi", "secchi", "secchi", "secchi"], "dt_days": [3, -1, 0, 2, 1, 0],
        "lat": [40.0] * 6, "lon": [-90.0] * 6, "state": ["x"] * 6, "huc8": ["h"] * 6,
        "site_class": ["lake_reservoir"] * 6, "wb": ["wA", "wA", "wB", "wR", "wD", "wM"], "hylak_id": [1] * 6,
        "stratum": ["test_tf25", "test_tf25", "known_tf25", "dev_tf25", "dropped_reserved", "dropped_m2"],
        "naip_date": ["2024-07-01", "2024-07-01", "2025-06-01", "2025-06-02", "2025-06-03", "2025-06-04"],
        "naip_year": [2024, 2024, 2025, 2025, 2025, 2025], "gsd": [0.6] * 6})
    pairs.to_parquet(d / "pairs_locked.parquet")
    keys = [f"{s}|{i}" for s, i in zip(pairs["site_id"], pairs["item_id"])]
    pd.DataFrame({"request_key": sorted(set(keys)), "eligible": True}).to_parquet(d / "eligibility.parquet")
    pd.DataFrame({"request_key": sorted(set(keys)), "chip_id": [f"c{i}" for i in range(len(set(keys)))],
                  "status": "ok", "lat": 40.0, "lon": -90.0, "naip_date": "2025-06-01", "gsd_m": 0.6,
                  "naip_item_id": "it", "chip_crs": "EPSG:5070", "chip_left": 0.0, "chip_top": 0.0,
                  "shard": "s0"}).to_parquet(store / "index.parquet")
    lock = tmp_path / "lock.json"
    lock.write_text("{}")
    excl = tmp_path / "excl.json"
    excl.write_text(json.dumps({"water_bodies": ["wR"]}))
    monkeypatch.setattr(TL.TF, "out_dir", lambda: d)
    monkeypatch.setattr(TL.TF, "chip_store", lambda: store)
    monkeypatch.setattr(TL.TF, "LOCK_FILE", lock)
    monkeypatch.setattr(TL, "LOCK_SHA", TL.sha_file(lock))
    monkeypatch.setattr(TL, "PAIRS_SHA", TL.sha_file(d / "pairs_locked.parquet"))
    monkeypatch.setattr(TL, "EXCLUSION_FILE", excl)
    monkeypatch.setattr(TL, "EXCLUSION_SHA", TL.sha_file(excl))
    return d


def test_look_rows_strata_exclusion_s2_and_dt(tf25_dir):
    rows = TL.look_rows()
    assert set(rows["role"]) == {"test_tf25", "known_tf25"}              # dropped strata never enter (M5a/b)
    assert "wR" not in set(rows["water_body"])                          # F5: reserved water body excluded
    assert rows["s2_chip_id"].isna().all()                              # F17
    s1 = rows[rows["site_id"] == "s1"].iloc[0]
    assert s1["dt_label_days"] == -1.0                                  # nearest locked key (|−1| < 3), from keys
    assert s1["targets_keyed"] == "secchi,tss"
    assert rows[[c for c in rows.columns if c.startswith("y_")]].isna().all().all()


def test_exclusion_list_is_hash_checked(tf25_dir, monkeypatch):
    monkeypatch.setattr(TL, "EXCLUSION_SHA", "0" * 64)
    with pytest.raises(TL.LookError):
        TL.look_rows()


def test_s2_guard_and_feature_guard():
    with pytest.raises(TL.LookError):
        TL.s2_guard(pd.DataFrame({"s2_chip_id": [None, "s2:1"]}))
    cols = list(TL.T.parity_columns())
    X = pd.DataFrame(np.zeros((1, 98)), columns=cols)
    cy = pd.DataFrame(np.zeros((1, 30)), columns=[f"cy_{i}" for i in range(30)])
    sc = pd.DataFrame(np.zeros((1, 56)), columns=[f"s{i}" for i in range(56)])
    tab = pd.concat([pd.DataFrame({"uid": ["u"]}), X, cy, sc.add_prefix("sc__")], axis=1)
    TL.feature_guard({"X": X, "cyfi": cy, "sc": sc, "table": tab})
    with pytest.raises(TL.LookError):
        TL.feature_guard({"X": X, "cyfi": cy, "sc": sc, "table": tab.assign(tmu_secchi=1.0)})   # a teacher column


# --------------------------------------------------------------------------- environment and device (F7)
def test_environment_and_device_check(monkeypatch):
    env = {"python": "3", "torch_cuda": "11.8", "cudnn": 1, "packages": {p: "1" for p in TL.VERSION_PACKAGES},
           "gpu_uuid": "GPU-aaa", "gpu_name": "x", "driver": "470"}
    monkeypatch.setattr(TL, "environment", lambda device: dict(env))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "9")
    TL.verify_environment(env, device=True)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with pytest.raises(TL.LookError):
        TL.verify_environment(env, device=True)                         # GPU 9 only (M25)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "9")
    with pytest.raises(TL.LookError):
        TL.verify_environment({**env, "gpu_uuid": "GPU-bbb"}, device=True)
    with pytest.raises(TL.LookError):
        TL.verify_environment({**env, "packages": {**env["packages"], "lightgbm": "0"}}, device=False)


# --------------------------------------------------------------------------- registry-backed guards
@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    reg = tmp_path / "results" / "registry.jsonl"
    reg.parent.mkdir(parents=True)
    reg.write_text("")
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    look = tmp_path / "look"
    look.mkdir()
    monkeypatch.setattr(TL, "look_dir", lambda: look)
    monkeypatch.setattr(TL, "FREEZE_FILE", tmp_path / "docs" / "preregistration" / "FREEZE_lite_tf25.json")

    def fake_log(**kw):
        rec = {"id": f"x{len(reg.read_text().splitlines())}", **kw}
        with reg.open("a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        return rec

    import sentinel.core.registry as REG
    monkeypatch.setattr(REG, "log_result", fake_log)
    return tmp_path, reg, fake_log


def _freeze(tmp_path, status="FROZEN"):
    f = tmp_path / "docs" / "preregistration" / "FREEZE_lite_tf25.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"status": status, "candidate": status != "FROZEN", "candidate_sha256": "c",
                             "code_sha256": "k", "files_sha256": {"pinned.txt": "0" * 64}, "environment": {"x": 1},
                             "code_pin": "lite_r3dec_codepin_99.json"}))
    return TL.load_frozen() if status == "FROZEN" else None


def test_load_frozen_refuses_candidate(sandbox):
    tmp, _, _ = sandbox
    _freeze(tmp, "CANDIDATE")
    with pytest.raises(TL.LookError):
        TL.load_frozen()


def test_authorisation_is_lead_only(sandbox):
    tmp, _, log = sandbox
    fr = _freeze(tmp)
    rel = "docs/preregistration/FREEZE_lite_tf25.json"
    log(experiment=TL.AUTH_EXP, extra={"written_by": "M7", "sha256": {rel: fr["_sha256"]}},
        code={"script": "/x/scripts/lead/stamp_prereg.py"})
    with pytest.raises(TL.LookError):
        TL.require_authorisation(fr)                                    # not the lead
    log(experiment=TL.AUTH_EXP, extra={"written_by": "lead", "sha256": {rel: fr["_sha256"]}},
        code={"script": "/x/scripts/eval/lite_tf25_look.py"})
    with pytest.raises(TL.LookError):
        TL.require_authorisation(fr)                                    # not the lead's tool
    log(experiment=TL.AUTH_EXP, extra={"written_by": "lead", "sha256": {rel: "0" * 64}},
        code={"script": "/x/scripts/lead/stamp_prereg.py"})
    with pytest.raises(TL.LookError):
        TL.require_authorisation(fr)                                    # another FREEZE
    log(experiment=TL.AUTH_EXP, extra={"written_by": "lead", "sha256": {rel: fr["_sha256"]}},
        code={"script": "/x/scripts/lead/stamp_prereg.py"})
    assert TL.require_authorisation(fr)


def test_verify_pins_detects_any_change(sandbox):
    tmp, _, _ = sandbox
    (tmp / "a.txt").write_text("a")
    fr = {"files_sha256": {"a.txt": TL.sha_file(tmp / "a.txt")}}
    TL.verify_pins(fr)
    (tmp / "a.txt").write_text("b")
    with pytest.raises(TL.LookError):
        TL.verify_pins(fr)


def test_claim_refused_by_registry_rows_alone(sandbox):
    tmp, _, log = sandbox
    fr = _freeze(tmp)
    log(experiment=TL.SEALED_EXP, extra={})                             # a look row, no marker file (M7)
    with pytest.raises(TL.LookError):
        TL.claim(fr)
    assert not TL.marker().exists()


def test_open_claim_is_bound_to_pid_and_host(sandbox):
    tmp, _, _ = sandbox
    fr = _freeze(tmp)
    TL.claim(fr)
    assert TL.open_claim(fr["_sha256"])
    rec = json.loads(TL.marker().read_text())
    os.chmod(TL.marker(), 0o644)
    TL.marker().write_text(json.dumps({**rec, "pid": rec["pid"] + 1}))
    assert not TL.open_claim(fr["_sha256"])                             # another process (M9)


def _sealed(tmp):
    fr = _freeze(tmp)
    TL.claim(fr)
    d = TL.pred_dir()
    d.mkdir(parents=True)
    (d / "m.parquet").write_bytes(b"abc")
    TL.seal(fr)
    return fr, d


def test_seal_once_and_tamper_checks(sandbox):
    tmp, _, _ = sandbox
    fr, d = _sealed(tmp)
    assert oct(os.stat(d / "m.parquet").st_mode)[-3:] == "444" and TL.check_sealed(fr) == d
    with pytest.raises(TL.LookError):
        TL.seal(fr)
    (d / "extra.parquet").write_bytes(b"x")
    with pytest.raises(TL.LookError):
        TL.check_sealed(fr)                                             # unlisted file (M19)
    os.remove(d / "extra.parquet")
    os.chmod(d / "m.parquet", 0o644)
    (d / "m.parquet").write_bytes(b"abd")
    with pytest.raises(TL.LookError):
        TL.check_sealed(fr)


def test_rescore_refused_by_scored_json_alone(sandbox):
    tmp, _, _ = sandbox
    fr, d = _sealed(tmp)
    TL.mark_scored({"n": 0})
    with pytest.raises(TL.LookError, match="SCORED"):
        TL.check_sealed(fr)                                             # M3c


def test_rescore_refused_by_registry_rows_alone(sandbox):
    tmp, _, log = sandbox
    fr, d = _sealed(tmp)
    log(experiment=TL.SCORE_EXP, extra={})
    with pytest.raises(TL.LookError, match="registry"):
        TL.check_sealed(fr)                                             # M3b


def test_scoring_lock_and_failure_record(sandbox):
    tmp, reg, _ = sandbox
    fr, d = _sealed(tmp)
    TL.start_scoring(fr)
    with pytest.raises(TL.LookError):
        TL.start_scoring(fr)                                            # a second attempt fails closed
    with pytest.raises(TL.LookError):
        TL.check_sealed(fr)                                             # the started row is a scoring row
    TL.mark_score_failed(fr, ValueError("x"), {"n_rows": 0})
    assert (TL.look_dir() / "SCORE_FAILED.json").exists()
    assert any(json.loads(x)["experiment"] == TL.SCORE_FAILED_EXP for x in reg.read_text().splitlines())


def test_abort_marks_the_look_spent(sandbox):
    tmp, _, _ = sandbox
    fr = _freeze(tmp)
    TL.claim(fr)
    TL.mark_aborted(fr, "boom")
    assert not TL.open_claim(fr["_sha256"])
    assert any(r["experiment"] == TL.ABORT_EXP for r in TL.registry_entries())


@pytest.fixture()
def restore_signals():
    saved = {sg: signal.getsignal(sg) for sg in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    yield
    for sg, h in saved.items():
        signal.signal(sg, h)


def test_signals_blocked_defers_a_signal_across_a_gil_release_with_threads_alive(restore_signals):
    """R1: with a second thread alive, SIGTERM inside the section around a GIL-releasing call is deferred to the
    section's end (a thread mask fails this: the other thread takes the signal and the handler runs inside)."""
    import threading
    import time

    TL.install_handlers()
    stop = threading.Event()
    t = threading.Thread(target=stop.wait, daemon=True)
    t.start()
    reached = []
    try:
        with pytest.raises(SystemExit) as ei:
            with TL.signals_blocked():
                os.kill(os.getpid(), signal.SIGTERM)
                time.sleep(0.3)                                          # releases the GIL
                reached.append("end of section")
        assert reached == ["end of section"] and ei.value.code == 128 + signal.SIGTERM
    finally:
        stop.set()


def test_signals_outside_a_section_raise_at_once(restore_signals):
    import time

    TL.install_handlers()
    with pytest.raises(KeyboardInterrupt):
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.3)


def test_anchor_files_hashes_and_freezes(tmp_path):
    f = tmp_path / "r.json"
    f.write_text("{}")
    out = TL.anchor_files([f])
    assert out == {"r.json": TL.sha_file(f)} and not os.access(f, os.W_OK)


# --------------------------------------------------------------------------- precheck (F6; R2 N15, N15b)
def test_precheck_scene_coverage_band_medians_and_layers(tmp_path, monkeypatch):
    d, store = tmp_path / "tf", tmp_path / "store"
    d.mkdir()
    (store / "shards").mkdir(parents=True)
    (store / "shards" / "s0").write_bytes(b"")
    cols = {f"{b}_p50": [10.0, 12.0] for b in ("red", "green", "blue", "nir")}
    pd.DataFrame({"naip_item_id": ["it1", "it2"], **cols}).to_parquet(d / "naip_scene_stats.parquet")
    pd.DataFrame({"chip_id": ["c1", "c2"], "status": "ok", "shard": "s0"}).to_parquet(store / "index.parquet")
    monkeypatch.setattr(TL.TF, "out_dir", lambda: d)
    monkeypatch.setattr(TL.TF, "chip_store", lambda: store)

    class Store:
        layers = list(TL.D.NAIP_BANDS)

        def __init__(self, *_):
            pass

        def close(self):
            pass

    import sentinel.data.chips as CH
    monkeypatch.setattr(CH, "ChipStore", Store)
    rows = pd.DataFrame({"naip_item_id": ["it1", "it2"], "naip_chip_id": ["c1", "c2"]})
    assert TL.precheck(rows)["rows"] == 2
    with pytest.raises(TL.LookError, match="scene"):
        TL.precheck(rows.assign(naip_item_id=["it1", "it9"]))           # scene coverage (N15)
    pd.DataFrame({"naip_item_id": ["it1", "it2"], **{**cols, "nir_p50": [10.0, float("nan")]}}).to_parquet(
        d / "naip_scene_stats.parquet")
    with pytest.raises(TL.LookError, match="medians"):
        TL.precheck(rows)                                               # band medians (N15b)


# --------------------------------------------------------------------------- tf25_precheck (F3; R5)
def test_presence_results_keep_presence_only(tmp_path, monkeypatch):
    """The label-free frame holds no label-side number: value and detection limit are 1.0 / NaN (R5)."""
    from sentinel.data import wqp_v2 as V2
    from sentinel.models.litev2 import tf25_precheck as PC

    part = tmp_path / "variable=secchi"
    part.mkdir()
    pd.DataFrame({"site_id": ["A", "A", "B"], "characteristic": ["Depth, Secchi disk depth"] * 3,
                  "value": [1.7, None, 2.2], "detection_limit": [None, 0.3, None], "censored": [False, True, False],
                  "activity_start_date": ["2025-06-01"] * 3, "unit": ["m"] * 3, "depth_m": [None] * 3,
                  "lat": [45.0] * 3, "lon": [-93.0] * 3}).to_parquet(part / "data.parquet")
    monkeypatch.setattr(V2, "_root", lambda root=None: tmp_path)
    monkeypatch.setattr(V2, "_target_names", lambda: {t: (["Depth, Secchi disk depth"] if t == "secchi" else ["x"])
                                                      for t in ("secchi", "turbidity", "tss", "ssc", "chla")})
    monkeypatch.setattr(V2, "target_partitions", lambda targets, r: {"secchi": ["secchi"]})
    out = PC.presence_results(["A"])
    assert out["site_id"].tolist() == ["A", "A"]                             # site filter
    assert out["value"].tolist()[0] == 1.0 and np.isnan(out["value"].tolist()[1])
    assert np.isnan(out["detection_limit"].tolist()[0]) and out["detection_limit"].tolist()[1] == 1.0
    assert set(out["date"]) == {"2025-06-01"} and set(out["target"]) == {"secchi"}
