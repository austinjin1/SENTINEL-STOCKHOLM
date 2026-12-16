# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Addendum_22 (M5-F round 3): the replicate seeds 1 and 2 of the confirmatory candidates and their B1 members
(protocol §9.3, §7). Seed 0 is development and its stored files are never touched. Each test fails on addendum_21a.
Synthetic data only; the runner fixture sandboxes the registry."""
from __future__ import annotations

import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from test_bioassess_f_fdev_runner import R, _designs, _label, _split  # noqa: E402,F401

SHA = "f" * 64
T1 = "ph__pm30d"
UNITS8 = ("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8")
REPLICATE_SEEDS_REAL = (1, 2)


def _ns(**kw):
    base = dict(track="F-A", models="", targets="", units="", threads=1, max_minutes=60.0, codepin_sha=SHA, seed=0,
               candidates=False, log_registry=False, recipe="", time_only=0, cpu=True, chunk_epochs=1, phase="combos")
    return types.SimpleNamespace(**{**base, **kw})


# ------------------------------------------------------------------------------------------------ the seed rule
def test_a22_only_the_candidate_and_its_members_run_seeds_1_and_2(R):
    from sentinel.models.bioassess import fdev as FV

    assert R.REPLICATE_SEEDS == (1, 2)
    assert R.REPLICATE_MA == {"F-A": ("ma_full",), "F-Z": ("ma_zs",)}
    assert R.REPLICATE_REFS["F-A"] == FV.MEMBERS_F and R.REPLICATE_REFS["F-Z"] == FV.MEMBERS_B2
    R.check_seed(0, "F-A", ["wapls2", "ma_inv", "anything"], "refs")             # seed 0: development, unrestricted
    R.check_seed(1, "F-A", list(FV.MEMBERS_F), "refs")
    R.check_seed(2, "F-T", list(FV.MEMBERS_F), "refs")
    R.check_seed(1, "F-Z", list(FV.MEMBERS_B2), "refs")
    R.check_seed(1, "F-A", ["ma_full"], "ma")
    R.check_seed(2, "F-Z", ["ma_zs"], "ma")
    for seed, track, models, kind, msg in (
            (3, "F-A", ["ma_full"], "ma", "replicate seeds"),
            (-1, "F-A", ["ma_full"], "ma", "replicate seeds"),
            (1, "F-A", ["ma_inv"], "ma", "not the confirmatory candidate"),      # an ablation: seed 0 only
            (1, "F-A", ["ma_full_rc"], "ma", "not the confirmatory candidate"),  # #3 failed G7
            (1, "F-Z", ["ma_full"], "ma", "not the confirmatory candidate"),     # wrong track
            (1, "F-A", ["wapls2"], "refs", "not the confirmatory candidate"),    # a comparator: deterministic
            (1, "F-A", ["b2_rf_zs"], "refs", "not the confirmatory candidate"),  # an F-Z member on F-A
            (1, "F-A", ["f_rf_member", "wapls2"], "refs", "not the confirmatory candidate")):
        with pytest.raises(SystemExit, match=msg):
            R.check_seed(seed, track, models, kind)


def test_a22_a_timing_run_is_seed_0_only(R, monkeypatch, tmp_path):
    monkeypatch.setattr(R, "guard", lambda a: SHA)
    with pytest.raises(SystemExit, match="timing run"):
        R.stage_ma(_ns(track="F-Z", recipe="ma_zs", seed=1, time_only=2))


# ------------------------------------------------------------------------------------------------ seed 0 is safe
def test_a22_a_replicate_never_touches_a_stored_seed_0_file(R, tmp_path):
    """The safety property: a seed-1 run writes under seed1/ and leaves every seed-0 file byte-identical."""
    _, D = _designs(R)
    _label(R, D, _split(tmp_path / "split.json", units=UNITS8))
    m = "f_rf_member"
    assert R.stage_refs(_ns(track="F-A", models=m, units="G1", targets=T1)) == 0        # seed 0: the stamped file
    f0 = R.pred_file("F-A", m, "G1")
    before = (f0.read_bytes(), f0.with_suffix(".json").read_bytes())
    assert R.stage_refs(_ns(track="F-A", models=m, units="G1", targets=T1, seed=1)) == 0
    assert (f0.read_bytes(), f0.with_suffix(".json").read_bytes()) == before            # untouched
    f1 = R.pred_file("F-A", m, "G1", 1)
    assert f1.exists() and f1 != f0 and "seed1" in str(f1)
    assert json.loads(f1.with_suffix(".json").read_text())["seed"] == 1
    assert json.loads(f0.with_suffix(".json").read_text())["seed"] == 0
    p0 = pd.read_parquet(f0)[T1].to_numpy(float)
    p1 = pd.read_parquet(f1)[T1].to_numpy(float)
    assert len(p1) == len(p0) and not np.array_equal(p0, p1)        # a replicate is a different fit of the same model
    assert R.stored("F-A", m, ["G1"], [T1], 1) is not None and R.stored("F-A", m, ["G1"], [T1]) is not None


# ------------------------------------------------------------------------------------------------ the manifest
def test_a22_the_replicate_manifest_lists_the_seeds_the_members_and_the_ensemble_rule(R, monkeypatch, tmp_path):
    from sentinel.models.bioassess import fdev as FV
    from sentinel.models.bioassess import ftrack as F

    _, D = _designs(R)
    _label(R, D, _split(tmp_path / "split.json", units=UNITS8))
    monkeypatch.setattr(F, "assert_g4", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(R, "track_targets", lambda k, form: [T1])
    m = "f_rf_member"
    assert R.stage_refs(_ns(track="F-A", models=m, targets=T1)) == 0                    # every unit, seed 0
    assert R.stage_replicates(_ns(track="F-A")) == 0
    doc = json.loads((R.OUT / "replicates_F-A.json").read_text())
    assert doc["seeds"] == [0, 1, 2] and doc["candidate_ma"] == "ma_full"
    assert doc["members"] == list(FV.MEMBERS_F)
    assert doc["complete"][m] == {"0": True, "1": False, "2": False}
    assert doc["complete"]["ma_full"] == {"0": False, "1": False, "2": False}
    assert f"{m}:seed1" in doc["missing"] and f"{m}:seed0" not in doc["missing"]
    assert "mean of its members at seed s" in doc["ensemble_rule"] and "ens_f = mean(ma_full" in doc["ensemble_rule"]
    assert "ablations run seed 0" in doc["seed_rule"]
    assert doc["pre_review"] is True and doc["d4_disclosure"] == R.D4_DISCLOSURE


# --------------------------------------------------------------------- the REAL stored seed-0 files are untouched
REAL = Path("/home/bcheng/STOCKHOLM/sentinel_runs/bioassess/f_track/fdev_r3/pred")


# The recorded fingerprint of the stamped seed-0 prediction set (the file list, each file's size and the sha256 of
# every file under 2 MB), taken at addendum_22 before any replicate fit. The invariant: a replicate adds files under
# `seed1` / `seed2` and changes nothing under `seed0`, so this value does not move. Recompute it ONLY by a dated entry.
SEED0_FINGERPRINT = "7b8b98af1acffadd7ccbf2657a99fcb9354eb185083663ac96bdfbe6dafa6c58"   # 786 files, recorded 2026-12-15 before any replicate fit


def _seed0_fingerprint():
    import hashlib

    digest = hashlib.sha256()
    for f in sorted(REAL.glob("*/*/seed0/*")):
        digest.update(str(f.relative_to(REAL)).encode())
        digest.update(str(f.stat().st_size).encode())
        if f.stat().st_size < 2_000_000:
            digest.update(f.read_bytes())
    return digest.hexdigest()


@pytest.mark.skipif(not REAL.is_dir(), reason="the real development predictions are not on this host")
def test_a22_the_stamped_seed_0_set_matches_its_recorded_fingerprint():
    """The lead's and the reviewer's condition, as an INVARIANT against the REAL files: the stamped seed-0 set is
    byte-for-byte what it was when addendum_22 was written, compared with a RECORDED value, and no replicate path
    collides with a seed-0 path. A replicate only adds files under seed1 / seed2."""
    files = sorted(REAL.glob("*/*/seed*/*"))
    assert files, "no stored development predictions found"
    stray = sorted({f.parent.name for f in files} - {f"seed{s}" for s in (0,) + REPLICATE_SEEDS_REAL})
    assert not stray, stray                                   # no seed directory outside 0, 1, 2
    assert _seed0_fingerprint() == SEED0_FINGERPRINT          # the stamped set is unchanged
    for s in REPLICATE_SEEDS_REAL:                            # and a replicate never lands in the seed-0 tree
        for f in REAL.glob(f"*/*/seed{s}/*"):
            assert f.parent.name == f"seed{s}" and "/seed0/" not in str(f)


@pytest.mark.skipif(not REAL.is_dir(), reason="the real development predictions are not on this host")
def test_a22_the_real_runner_puts_every_replicate_under_its_own_seed_directory(R):
    """`pred_file` is the only writer of a prediction path, and the seed is a directory level, so a replicate can
    never resolve to a stamped seed-0 file. Checked on the real track, model and unit names."""
    import json as _json

    names = sorted({(f.parts[-4], f.parts[-3]) for f in REAL.glob("*/*/seed0/*.parquet")}) if REAL.is_dir() else []
    assert names, "no stored development predictions found"
    for track, model in names:
        for unit in ("G1", "all"):
            f0 = R.pred_file(track, model, unit, 0)
            for s in (1, 2):
                fs = R.pred_file(track, model, unit, s)
                assert fs != f0 and fs.parent.name == f"seed{s}" and f0.parent.name == "seed0"
                assert not str(fs).startswith(str(f0.parent) + "/")
    sidecars = list(REAL.glob("*/*/seed0/*.json"))[:20]
    for f in sidecars:                                   # every stamped sidecar records seed 0
        d = _json.loads(f.read_text())
        got = d.get("seed", d.get("parts", [{}])[0].get("seed", 0))
        assert got in (0, None), (f, got)



# --------------------------------------------------------------------------------- the stage_ma replicate path
def test_a22_the_ma_replicate_path_carries_the_seed_to_the_tree_the_fit_and_the_split(R, monkeypatch, tmp_path):
    """The reviewer's condition: `stage_ma` itself is exercised, so a hardcoded seed-0 checkpoint tree (S6) or a fit
    that drops the seed (S10) fails. Nothing is fitted: the fit and the prediction are captured."""
    from sentinel.models.bioassess import bioset_ma as MA

    seen = {}
    monkeypatch.setattr(R, "guard", lambda a: SHA)
    monkeypatch.setattr(R, "load_design", lambda k: (types.SimpleNamespace(samples=pd.DataFrame()), "labelled"))
    monkeypatch.setattr(R, "units_of", lambda S: ["G1"])
    monkeypatch.setattr(R, "ma_primary", lambda name, track: ["ph__pm30d"])
    monkeypatch.setattr(R.FS, "split_units", lambda *a, **k: {"units": ["G1"], "k_of": {"G1": 0}})
    monkeypatch.setattr(R, "paths_split", lambda: tmp_path / "nope.json")
    monkeypatch.setattr(MA, "recipe", lambda name, **over: {"modalities": ("invertebrate",), "inner_val_frac": 0.15,
                                                            "inner_block_km": 50.0})

    def fake_fit(a, run, D, cfg, name, g, gt, gg, primary, cols, ck, device, sha, seed, deadline):
        seen["fit_seed"] = seed
        seen["ck"] = str(ck)
        Path(ck).parent.mkdir(parents=True, exist_ok=True)
        Path(ck).write_text("x")
        return 0

    monkeypatch.setattr(R, "_fit_unit", fake_fit)
    monkeypatch.setattr(R, "_predict_unit", lambda *a, **k: seen.__setitem__("predict_seed", a[-1]))
    for seed in (0, 1, 2):
        seen.clear()
        assert R.stage_ma(_ns(track="F-A", recipe="ma_full", seed=seed, chunk_epochs=1)) == 0
        assert seen["fit_seed"] == seed                                   # S10: the fit takes the replicate seed
        assert seen["predict_seed"] == seed                               # and so does the prediction
        assert f"/seed{seed}/" in seen["ck"] + "/", seen["ck"]            # S6: one checkpoint tree per seed
        assert ("/seed0/" in seen["ck"] + "/") == (seed == 0)             # a replicate never writes the seed-0 tree
    # the inner split is reseeded too (lead ruling of 2026-12-15, row 8d14a3f87acc)
    src = (ROOT / "scripts/eval/bioassess_f_fdev.py").read_text()
    assert "inner_block_km\"]), seed=seed)" in src and "8d14a3f87acc" in src
    assert "inner_block_km\"]), seed=0)" not in src


# ------------------------------------------------- S10 / S16: _fit_unit ITSELF carries the seed, and so does the row
def test_a22_fit_unit_itself_passes_the_replicate_seed_to_the_fit_and_the_inner_split(R, monkeypatch, tmp_path):
    """The lead's condition: exercise `_fit_unit` itself, not a stub, and capture the seed that reaches `MA.fit_ma`
    and the inner split inside it. Only the heavy internals are replaced; the body of `_fit_unit` runs.

    Mutation S10 (the fit reverts to seed 0) and a reverted inner split both fail here."""
    import pandas as pd
    from sentinel.models.bioassess import bioset_ma as MA
    from sentinel.models.bioassess import ftrack as F

    seen = {}
    ids = pd.Index([f"r{i}" for i in range(10)])

    class _Fitted:                                   # the attributes `_fit_unit` reports on, nothing else
        n_params = 1
        epochs = 1
        best_epoch = 1
    monkeypatch.setattr(MA, "select_columns", lambda cfg, cols, primary: list(cols))
    monkeypatch.setattr(F, "training_ids", lambda S, t, g, d: ids)
    monkeypatch.setattr(MA, "usable_ids", lambda S, tr, mods: ids)
    monkeypatch.setattr(F, "assert_fit_ids", lambda *a, **k: None)
    monkeypatch.setattr(MA, "inner_split", lambda S, pool, frac, km, seed=0:
                        (seen.__setitem__("split_seed", seed), (ids[:8], ids[8:]))[1])
    monkeypatch.setattr(MA, "MAFeaturizer", lambda cfg: types.SimpleNamespace(
        fit=lambda D, pool: types.SimpleNamespace(transform=lambda D, i: {"n": len(i)})))
    monkeypatch.setattr(MA, "fit_ma", lambda *args, **kw: seen.__setitem__("fit_seed", kw.get("seed")) or _Fitted())
    monkeypatch.setattr(MA, "fit_ma_chunk", lambda *args, **kw:           # the production path is the chunked one
                        (seen.__setitem__("fit_seed", kw.get("seed")), (_Fitted(), {"epoch": 1, "chunks": [1],
                                                                                   "done": True}))[1])
    monkeypatch.setattr(MA, "load_fit_state", lambda *a, **k: {"epoch": 3, "chunks": [1, 2]})   # a resume point
    monkeypatch.setattr(MA, "save_fit_state", lambda *a, **k: None)
    monkeypatch.setattr(MA, "save_checkpoint", lambda *a, **k: Path(a[0]).write_text("ck"))
    monkeypatch.setattr(R, "log_result", lambda **k: seen.setdefault("rows", []).append(k))
    D = types.SimpleNamespace(samples=pd.DataFrame(index=ids),
                              Y=pd.DataFrame({"ph__pm30d": np.arange(10, dtype=float)}, index=ids))
    cfg = {"modalities": ("invertebrate",), "inner_val_frac": 0.15, "inner_block_km": 50.0, "max_epochs": 1}
    run = types.SimpleNamespace(metric=lambda *a, **k: None, note=lambda *a, **k: None)
    for seed in (0, 1, 2):
        seen.clear()
        ck = tmp_path / f"seed{seed}" / "G1.pt"
        ck.parent.mkdir(parents=True, exist_ok=True)
        Path(str(ck).replace(".pt", ".resume.pt")).write_text("resume")       # so the resume-point row is written
        rc = R._fit_unit(_ns(track="F-A", recipe="ma_full", seed=seed, chunk_epochs=1), run, D, cfg, "ma_full", "G1",
                         "F-A", "G1", ["ph__pm30d"], ["ph__pm30d"], ck, "cpu", SHA, seed, time.monotonic() + 600)
        assert rc == 0, rc
        assert seen["fit_seed"] == seed, seen                 # S10: the fit itself takes the replicate seed
        assert seen["split_seed"] == seed, seen               # and so does the inner split (row 8d14a3f87acc)
        side = json.loads(ck.with_suffix(".json").read_text())
        assert side["seed"] == seed, side                     # the checkpoint's own provenance record (the reviewer
        assert side["unit"] == "G1" and side["recipe"] == "ma_full"        # found this line executed but unchecked)
        assert Path(side and str(ck)).parent.name == f"seed{seed}"         # and it matches the tree it sits in
        resumes = [r for r in seen.get("rows", []) if r.get("metric") == "resume_epoch"]
        assert resumes and all(r["extra"]["seed"] == seed for r in resumes), resumes   # S21: the resume-point row


def test_a22_a_replicate_ma_registry_row_reports_its_own_seed(R, monkeypatch, tmp_path):
    """S16: a replicate's `ma` registry row must report its own seed, not 0. The row's config is captured as
    `TrainingRun` would receive it."""
    import pandas as pd
    from sentinel.models.bioassess import bioset_ma as MA

    seen = {}

    class _Run:
        def __init__(self, *a, **kw):
            seen["experiment"] = a[1] if len(a) > 1 else kw.get("experiment")
            seen["config"] = kw.get("config")

        def __enter__(self):
            return types.SimpleNamespace(metric=lambda *a, **k: None, note=lambda *a, **k: None)

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(R, "TrainingRun", _Run)
    monkeypatch.setattr(R, "guard", lambda a: SHA)
    monkeypatch.setattr(R, "load_design", lambda k: (types.SimpleNamespace(samples=pd.DataFrame()), "labelled"))
    monkeypatch.setattr(R, "units_of", lambda S: ["G1"])
    monkeypatch.setattr(R, "ma_primary", lambda name, track: ["ph__pm30d"])
    monkeypatch.setattr(R, "paths_split", lambda: tmp_path / "nope.json")
    monkeypatch.setattr(MA, "recipe", lambda name, **over: {"modalities": ("invertebrate",), "inner_val_frac": 0.15,
                                                            "inner_block_km": 50.0})
    monkeypatch.setattr(R, "_predict_unit", lambda *a, **k: None)
    # D-CKSTUB (row 932b1be59c03 item 4): `_fit_unit`'s parameters are
    # (a, run, D, cfg, name, g, guard_track, guard_g, primary, cols, ck, device, sha, seed, deadline), so the
    # checkpoint is a[10]; a[11] is `device`, whose value is the string "cpu". The stub wrote a file named `cpu`
    # into the cwd instead of the checkpoint, and that debris reappeared after every suite run.
    monkeypatch.setattr(R, "_fit_unit", lambda *a, **k: Path(a[10]).write_text("ck") and 0 or 0)
    for seed in (0, 1, 2):
        seen.clear()
        assert R.stage_ma(_ns(track="F-A", recipe="ma_full", seed=seed, chunk_epochs=1)) == 0
        assert seen["config"]["seed"] == seed, seen["config"]          # S16: the row carries the replicate's seed
        assert seen["config"]["recipe"] == "ma_full" and seen["config"]["pre_review"] is True


def test_a22_predict_unit_refuses_a_replicate_seed_on_a_route_that_cannot_carry_one(R, monkeypatch, tmp_path):
    """The lead's addition (2026-12-15), the reviewer's forward-looking note: the multi-output RF route, bio.infer
    and the +rd / +aux blocks cannot carry a seed. None is reachable from today's allow-list, so this changes no
    behaviour; it turns a future allow-list change from three identical replicates reported as three seeds (the S10
    class) into a loud refusal."""
    from sentinel.models.bioassess import fdev as FV

    _, D = _designs(R)
    Dl = _label(R, D, _split(tmp_path / "split.json", units=UNITS8))
    S = Dl.samples
    TB = FV.TaxonBlocks(Dl)
    tr, te = R.pool_and_test(S, "F-A", "G1", "f_rf_member")
    a = _ns(track="F-A", threads=1)
    seedless = [next(iter(FV.MO_RF_SPECS)), "bioinfer", "rf__cctx+rd", "rf__cctx+aux"]
    for model in seedless:
        for seed in (1, 2):
            with pytest.raises(SystemExit, match="would silently repeat"):
                R.predict_unit(a, model, Dl, TB, tr, te, [T1], "G1", seed=seed)
    called = {}
    monkeypatch.setattr(R, "_mo_rf_unit", lambda *args, **kw: called.setdefault("mo_rf", True) or ({}, {}))
    monkeypatch.setattr(R, "_bioinfer_unit", lambda *args, **kw: called.setdefault("bioinfer", True) or ({}, {}))
    for model in seedless[:2]:                       # seed 0 is development and still runs those routes
        R.predict_unit(a, model, Dl, TB, tr, te, [T1], "G1", seed=0)
    assert called == {"mo_rf": True, "bioinfer": True}
    for model in R.REPLICATE_REFS["F-A"]:            # and no allow-listed replicate model is refused
        R.check_seed(1, "F-A", [model], "refs")
        assert model not in FV.MO_RF_SPECS and not FV.is_variant(model)
