# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Pre-claim checks of the pinned NEON states (sentinel/models/microbe/prefit_look.py; review of 2026-12-07, fixes
R1–R6 and R8). SYNTHETIC designs and states only. The runs root, data root and registry are patched to tmp_path."""

import importlib.util
import json
import os
import signal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentinel.core import paths
from sentinel.models.microbe import archv2 as AV
from sentinel.models.microbe import prefit as PF
from sentinel.models.microbe import prefit_look as PLK
from sentinel.models.microbe.design import TARGET_NAMES, Design
from tests.microbe_synth import make_design

REPO = Path(__file__).resolve().parents[1]
DOMS = ["D01", "D02"]


@pytest.fixture(scope="module")
def synth():
    d, _ = make_design(seed=4, n_domains=3, sites_per_domain=2, per_site=8, n_units=40)
    S = d.samples.copy()
    S["domain_id"] = S["domain_id"].astype(str).map({k: f"D0{i + 1}" for i, k in enumerate(sorted(
        S["domain_id"].astype(str).unique()))})
    return Design(S, d.tokens, d.sequences, d.holdout_rule, False)


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(paths, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(paths, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    (tmp_path / "runs" / "microbe" / "prefit").mkdir(parents=True)
    return tmp_path


def _fr(models=("ens_ridge_clr+global_mean",), comps=()):
    # every strongest simple baseline a main model, so no deviations-02 unit is required here
    return {"model": {"name": models[0], "comparators": list(comps), "track": "lodo",
                      "strongest_simple_baseline": {t: {"model": "global_mean"} for t in TARGET_NAMES}},
            "prefit": {"dir": "microbe/prefit", "manifests": {}}}


def _manifests(fr, doms=DOMS, drop=None, seeds=None, params=None):
    req = PLK.required_units(fr, doms)
    mans = {}
    for part, units in req.items():
        fam, route = part.split(":")
        u = {}
        for (g, x), spec in units.items():
            for s in (seeds or {}).get(x, spec["seeds"]):
                if drop == (part, g, x):
                    continue
                u[f"{part}|{g}|{x}|{s}"] = {"family": fam, "route": route, "domain": g, "model": x, "seed": s,
                                           "targets": spec["targets"], "params": (params or spec["params"])}
        mans[part] = {"units": u}
    return mans


def test_coverage_is_checked_by_key_seed_set_and_definition():
    fr = _fr(("ens_ridge_v4clr+xgb_v4clr",), ("global_mean",))
    assert PLK.check_coverage(fr, _manifests(fr), DOMS)["parts"] == ["P:reserve", "P:timeout"]
    fr_x = {**fr, "model": {**fr["model"], "strongest_simple_baseline": {"log_sc": {"model": "xgb_v4clr_3000"}}}}
    with pytest.raises(PLK.PrefitCheckError, match="extra"):       # deviations 02 units are required too
        PLK.check_coverage(fr_x, _manifests(fr), DOMS)
    with pytest.raises(PLK.PrefitCheckError, match="seeds"):
        PLK.check_coverage(fr, _manifests(fr, drop=("P:reserve", "D02", "ridge_v4clr")), DOMS)
    with pytest.raises(PLK.PrefitCheckError, match="seeds"):
        PLK.check_coverage(fr, _manifests(fr, seeds={"xgb_v4clr": (0, 1)}), DOMS)
    with pytest.raises(PLK.PrefitCheckError, match="params"):
        PLK.check_coverage(fr, _manifests(fr, params={"descriptors": True}), DOMS)
    assert AV.stochastic("xgb_v4clr") and not AV.stochastic("ridge_v4clr")


def test_g_family_is_required_only_when_model_geo_is_frozen(monkeypatch):
    from sentinel.models.microbe import geo_look as GEO

    fr = _fr()
    assert PLK.required_parts(fr) == PLK.P_PARTS
    fr["model_geo"] = {"name": "xgb_v4mr", "track": "lodo", "strongest_simple_baseline": {"ph": {"model": "xgb_v4mr"}}}
    monkeypatch.setattr(GEO, "tier0_choice", lambda track: {})
    monkeypatch.setattr(GEO, "model_names", lambda mg, choice: ["xgb_v4mr", "global_mean"])
    req = PLK.required_units(fr, DOMS)
    assert set(req) == {"P:timeout", "P:reserve", "G:timeout"} and req["G:timeout"][("D01", "xgb_v4mr")]["seeds"] == \
        (0, 1, 2)
    with pytest.raises(PLK.PrefitCheckError, match="no manifest"):
        PLK.check_coverage(fr, _manifests(_fr()), DOMS)


def _pin_row(rid, files, data):
    return json.dumps({"id": rid, "workstream": "M3-microbe", "experiment": PLK.CODE_PIN_EXPERIMENT,
                       "extra": {"files": files, "data_content_sha256": data}}) + "\n"


def test_pins_tie_every_state_to_the_fit_code_and_the_data(sandbox):
    from sentinel.models.microbe import testlook as TL

    g = paths.DATA_ROOT / "processed" / "microbe_wq_geo"
    g.mkdir(parents=True)
    (g / "dev_targets.parquet").write_bytes(b"dev")
    (g / "ids.json").write_text("{}")
    geo = TL.content_pin("processed/microbe_wq_geo", ["dev_targets.parquet", "ids.json"])
    files = {f: PLK.sha_file(REPO / f) for f in (*PLK.FIT_MODULES, *getattr(PLK, "EXTRA_FIT_MODULES", ()))}
    data = {"microbe_wq": "w" * 64, "microbe_wq_geo_dev": geo}
    bad = dict(files, **{"sentinel/models/microbe/prefit.py": "0" * 64})
    paths.REGISTRY_PATH.write_text(_pin_row("aaa", files, data) + _pin_row("bbb", files, data)
                                   + _pin_row("ccc", bad, data))
    fr = {"prefit": {"code_pin_row": "aaa"}, "data_snapshots": {"microbe_wq": {"content_sha256": "w" * 64}}}
    mans = {"P:timeout": {"units": {"k1": {"code_pin_row": "aaa"}, "k2": {"code_pin_row": "bbb"}}}}
    assert PLK.check_pins(fr, mans, repo=REPO)["rows"] == ["aaa", "bbb"]
    with pytest.raises(PLK.PrefitCheckError, match="fit/transform"):
        PLK.check_pins(fr, {"P:timeout": {"units": {"k3": {"code_pin_row": "ccc"}}}}, repo=REPO)
    with pytest.raises(PLK.PrefitCheckError, match="name a registered"):
        PLK.check_pins({**fr, "prefit": {}}, mans, repo=REPO)
    with pytest.raises(PLK.PrefitCheckError, match="microbe_wq differs"):
        PLK.check_pins({**fr, "data_snapshots": {"microbe_wq": {"content_sha256": "x" * 64}}}, mans, repo=REPO)
    (g / "ids.json").write_text('{"changed": 1}')
    with pytest.raises(PLK.PrefitCheckError, match="GEO development"):
        PLK.check_pins(fr, mans, repo=REPO)


def test_b3_the_wa_pls_and_baseline_states_are_tied_to_their_code(sandbox):
    """NEON delta review B-3 (failing before the fix). R2 did not tie the deviations-02 states (WA-PLS and the 13
    baselines) to ``wa.py`` and ``prefit_extra.py``. Main units, fitted under rows older than prefit_extra.py, stay
    valid; a unit under a row whose wa.py differs, or an extra unit under a row whose prefit_extra.py differs, is
    refused."""
    from sentinel.models.microbe import testlook as TL

    g = paths.DATA_ROOT / "processed" / "microbe_wq_geo"
    g.mkdir(parents=True)
    (g / "dev_targets.parquet").write_bytes(b"dev")
    (g / "ids.json").write_text("{}")
    data = {"microbe_wq": "w" * 64,
            "microbe_wq_geo_dev": TL.content_pin("processed/microbe_wq_geo", ["dev_targets.parquet", "ids.json"])}
    wa, px = "sentinel/models/microbe/wa.py", "sentinel/models/microbe/prefit_extra.py"
    full = {f: PLK.sha_file(REPO / f) for f in {*PLK.FIT_MODULES, wa, px}}
    paths.REGISTRY_PATH.write_text(
        _pin_row("aaa", full, data) + _pin_row("old", {k: v for k, v in full.items() if k != px}, data)
        + _pin_row("xpx", dict(full, **{px: "0" * 64}), data) + _pin_row("xwa", dict(full, **{wa: "0" * 64}), data))
    fr = {"prefit": {"code_pin_row": "aaa"}, "data_snapshots": {"microbe_wq": {"content_sha256": "w" * 64}}}
    ok = {"P:timeout": {"units": {"k1": {"code_pin_row": "old"}}},
          "extra|P:timeout": {"units": {"x1": {"code_pin_row": "aaa"}}}}
    assert PLK.check_pins(fr, ok, repo=REPO)["rows"] == ["aaa", "old"]
    with pytest.raises(PLK.PrefitCheckError, match="prefit_extra"):
        PLK.check_pins(fr, {"extra|P:timeout": {"units": {"x1": {"code_pin_row": "xpx"}}}}, repo=REPO)
    with pytest.raises(PLK.PrefitCheckError, match="wa.py"):
        PLK.check_pins(fr, {"P:timeout": {"units": {"k1": {"code_pin_row": "xwa"}}}}, repo=REPO)


def test_training_rows_are_recomputed_route_aware(synth):
    S = synth.samples.copy()
    v1 = S.index[:6]
    S.loc[v1, "source_product"] = "DP1.20141.001"
    S.loc[v1, "collect_date"] = pd.Timestamp("2018-05-01")
    d = Design(S, synth.tokens, synth.sequences, synth.holdout_rule, False)
    g = "D03"
    t_x = PLK.train_ids(d, g, "timeout", "lodo_x001")
    r_x = PLK.train_ids(d, g, "reserve", "lodo_x001")
    t_l = PLK.train_ids(d, g, "timeout", "lodo")
    assert set(r_x) == set(t_l) and set(t_x) - set(t_l) == set(v1) - set(S.index[S["domain_id"] == g])
    fr = {"model": {"track": "lodo"}}
    h, _ = PLK.ids_hashes(t_l)
    ok = {"P:timeout": {"units": {"k": {"domain": g, "train_ids_sha256": h, "n_train": len(t_l)}}}}
    PLK.check_training_rows(fr, ok, {"P": d})
    ok["P:timeout"]["units"]["k"]["n_train"] += 1
    with pytest.raises(PLK.PrefitCheckError, match="training ids"):
        PLK.check_training_rows(fr, ok, {"P": d})


def test_the_order_hash_is_the_one_fit_state_writes(synth):
    tr = PLK.train_ids(synth, "D01", "timeout", "lodo")
    st = PF.fit_state("global_mean", synth, tr, targets=list(TARGET_NAMES))
    assert st.meta["train_ids_sha256"] == PLK.ids_hashes(tr)[0]


def _pinned(synth, sandbox):
    """Two models x two domains pinned in a P:timeout manifest, plus development OOF files made by archv2."""
    base = paths.RUNS_ROOT / "microbe" / "prefit"
    units, oof = {}, {}
    for x in ("ridge_clr", "global_mean"):
        for g in DOMS:
            tr = PLK.train_ids(synth, g, "timeout", "lodo")
            st = PF.fit_state(x, synth, tr, targets=list(TARGET_NAMES), seed=0, n_jobs=1)
            rel = f"P/timeout/domain={g}/{x}__seed0.pkl"
            units[f"P|timeout|{g}|{x}|0"] = {"path": rel, "sha256": PF.save_state(st, base / rel), "family": "P",
                                             "route": "timeout", "domain": g, "model": x, "seed": 0,
                                             "train_ids_sha256": st.meta["train_ids_sha256"], "n_train": len(tr)}
            own = PLK.own_rows(synth, g, "timeout", "lodo")
            oof.setdefault(x, []).append(AV.fit_predict(x, synth, tr, own, targets=list(TARGET_NAMES), seed=0,
                                                        n_jobs=1))
    cv = paths.RUNS_ROOT / "microbe" / "cv" / "lodo"
    cv.mkdir(parents=True)
    for x, parts in oof.items():
        pd.concat(parts).to_parquet(cv / f"{x}.parquet")
    man = base / "prefit_manifest_P_timeout.json"
    man.write_text(json.dumps({"units": units}))
    fr = {"model": {"track": "lodo"}, "prefit": {"dir": "microbe/prefit", "manifests": {
        "P:timeout": {"path": "microbe/prefit/prefit_manifest_P_timeout.json", "sha256": PLK.sha_file(man)}}}}
    return fr, cv


def test_rehearsal_loads_every_state_and_matches_the_development_oof(synth, sandbox):
    fr, cv = _pinned(synth, sandbox)
    mans = PLK.load_parts(fr, ("P:timeout",))
    table, rep = PLK.rehearse(fr, mans, {"P": synth})
    assert rep["units"] == 4 and rep["max_abs_diff_vs_oof"] <= PLK.TOL_OOF and not rep["oof_gaps"]
    assert set(rep["libraries"]) == {"python", "numpy", "pandas", "scipy", "sklearn", "xgboost"}
    assert PLK.compare_rehearsals(table, table.copy()) == 0.0
    moved = table.copy()
    moved.loc[0, "value"] += 1e-6
    with pytest.raises(PLK.PrefitCheckError, match="moved"):
        PLK.compare_rehearsals(table, moved)
    f = cv / "ridge_clr.parquet"
    o = pd.read_parquet(f)
    o.iloc[0, 0] += 1e-3
    o.to_parquet(f)
    with pytest.raises(PLK.PrefitCheckError, match="development OOF"):
        PLK.rehearse(fr, mans, {"P": synth})


def test_b5_the_rehearsal_predicts_from_empty_feature_caches(synth, sandbox, monkeypatch):
    """NEON delta review B-5 (failing before the fix). A table left in an id()-keyed featuriser cache by an earlier
    design must be gone before a family's first state predicts in the rehearsal (defence in depth; the fit modules are
    not edited)."""
    from sentinel.models.microbe import niche as NI
    from sentinel.models.microbe import v4mr as VM

    fr, _ = _pinned(synth, sandbox)
    mans = PLK.load_parts(fr, ("P:timeout",))
    stale = ("stale-table", 0)
    NI._UT_CACHE[stale] = "another design's table"
    VM._MO_CACHE[stale] = "another design's table"
    seen = []
    real = PF.predict_state

    def spy(st, design, ids, *a, **k):
        seen.append(stale in NI._UT_CACHE or stale in VM._MO_CACHE)
        return real(st, design, ids, *a, **k)

    monkeypatch.setattr(PF, "predict_state", spy)
    try:
        PLK.rehearse(fr, mans, {"P": synth}, compare_oof=False)
    finally:
        NI._UT_CACHE.pop(stale, None)
        VM._MO_CACHE.pop(stale, None)
    assert seen and not any(seen)


def test_b2_the_looks_prediction_half_runs_before_the_claim(synth, sandbox, monkeypatch):
    """NEON delta review B-2 (failing before the fix). The claim's writers (``seed_rule.write_p``: every seed beside
    the seed mean, the strongest simple baselines' seeds; ``predict_pinned_seeds``; ``predict_baselines``) first ran
    inside the claim. ``rehearse_writers`` runs them on development folds and checks every written frame against the
    rehearsal; a writer that drops or alters a seed is refused before the claim."""
    from sentinel.models.microbe import seed_rule as SR

    fr, _ = _pinned(synth, sandbox)
    fr["model"].update({"name": "ens_ridge_clr+global_mean", "comparators": ["ridge_clr"],
                        "strongest_simple_baseline": {t: {"model": "global_mean"} for t in TARGET_NAMES}})
    mans = PLK.load_parts(fr, ("P:timeout",))
    table, _ = PLK.rehearse(fr, mans, {"P": synth}, compare_oof=False)
    out = sandbox / "writers"
    rep = PLK.rehearse_writers(fr, mans, {"P": synth}, table, out)
    assert rep["routes"] == ["timeout"] and rep["frames_checked"] >= 6
    for nm in ("ens_ridge_clr+global_mean", "ridge_clr", "ssb"):
        assert (out / f"timeout__{nm}__seed0.parquet").is_file() and (out / f"timeout__{nm}.parquet").is_file()
    sch = [t for t, (k, _) in SR.baseline_source(fr, "P").items() if k != "descriptive"]
    assert sch and set(pd.read_parquet(out / "timeout__ssb__seed0.parquet").columns) == set(sch)
    real = SR.predict_pinned_seeds

    def shifted(*a, **k):                      # a writer bug: one seed's frame altered
        mean, per = real(*a, **k)
        return mean, {s: (f + 1e-3 if s == 0 else f) for s, f in per.items()}

    monkeypatch.setattr(SR, "predict_pinned_seeds", shifted)
    with pytest.raises(PLK.PrefitCheckError, match="B-2"):
        PLK.rehearse_writers(fr, mans, {"P": synth}, table, sandbox / "writers2")
    monkeypatch.setattr(SR, "predict_pinned_seeds", real)
    real_b = SR.predict_baselines
    monkeypatch.setattr(SR, "predict_baselines", lambda *a, **k: (lambda m, bs, sd: (m, {}, sd))(*real_b(*a, **k)))
    with pytest.raises(PLK.PrefitCheckError, match="not written"):
        PLK.rehearse_writers(fr, mans, {"P": synth}, table, sandbox / "writers3")


def test_b4_the_oof_bound_scales_with_float32_resolution(synth, sandbox):
    """NEON delta review B-4 (failing before the fix). References stored in float32 differ from a float64 rehearsal
    by tens of float32 ulps, which an absolute 1e-5 refuses at large magnitudes. Per value, the bound is now
    1e-5 + 128 ulp32(|ref|): a gap of 1e-5 + 64 ulps passes, one of 1e-5 + 256 ulps is refused."""
    fr, cv = _pinned(synth, sandbox)
    mans = PLK.load_parts(fr, ("P:timeout",))
    f = cv / "ridge_clr.parquet"
    o = pd.read_parquet(f)
    a = o.to_numpy(float)
    i, j = np.unravel_index(np.nanargmax(np.abs(a)), a.shape)
    ulp = float(np.spacing(np.float32(abs(a[i, j]))))
    o.iloc[i, j] = a[i, j] + 1e-5 + 64 * ulp
    o.to_parquet(f)
    _, rep = PLK.rehearse(fr, mans, {"P": synth})
    assert rep["max_abs_diff_vs_oof"] > 1e-5 and rep["max_share_of_oof_bound"] <= 1.0 and rep["max_ulps_vs_oof"] > 64
    o.iloc[i, j] = a[i, j] + 1e-5 + 256 * ulp
    o.to_parquet(f)
    with pytest.raises(PLK.PrefitCheckError, match="development OOF"):
        PLK.rehearse(fr, mans, {"P": synth})


def test_y1_the_writers_are_compared_with_the_stamped_b4_bound(synth, sandbox, monkeypatch):
    """NEON re-check Y-1 (failing before the fix). With float32 member predictions, the writer averages an ensemble
    in float32, while the rehearsal table (float64 once it also holds float64 units) averages the same values in
    float64. The two differ by up to half a float32 ulp, which the 1e-9 comparison refused although nothing was
    wrong. Under the stamped B-4 bound the writers pass, and a real error is still refused."""
    from sentinel.models.microbe import seed_rule as SR

    real = PF.predict_state
    monkeypatch.setattr(PF, "predict_state", lambda *a, **k: real(*a, **k).astype(np.float32))   # float32 members
    fr, _ = _pinned(synth, sandbox)
    fr["model"].update({"name": "ens_ridge_clr+global_mean", "comparators": ["ridge_clr"],
                        "strongest_simple_baseline": {t: {"model": "global_mean"} for t in TARGET_NAMES}})
    mans = PLK.load_parts(fr, ("P:timeout",))
    table, _ = PLK.rehearse(fr, mans, {"P": synth}, compare_oof=False)
    table["value"] = table["value"].astype("float64")       # as when float32 and float64 units share the table
    out = sandbox / "w_f32"
    rep = PLK.rehearse_writers(fr, mans, {"P": synth}, table, out)
    w = pd.read_parquet(out / "timeout__ens_ridge_clr+global_mean__seed0.parquet")
    assert (w.dtypes == np.float32).all()                   # the writer's ensemble really is float32
    assert 0 < rep["max_share_of_b4_bound"] <= 1.0
    real_s = SR.predict_pinned_seeds
    monkeypatch.setattr(SR, "predict_pinned_seeds",
                        lambda *a, **k: (lambda m, p: (m, {s: f + 1e-3 for s, f in p.items()}))(*real_s(*a, **k)))
    with pytest.raises(PLK.PrefitCheckError, match="B-4 bound"):
        PLK.rehearse_writers(fr, mans, {"P": synth}, table, sandbox / "w_f32_shifted")


def test_n1_the_geo_branch_of_the_writers_is_checked(synth, sandbox, monkeypatch):
    """Y-1 verify N-1: the GEO branch of ``rehearse_writers`` (``geo_look.predict`` before the claim). The setup is
    a G family with a deterministic candidate, a tier-0 role and a stochastic genus reference, beside the P family.
    The writers pass; a G seed altered by 1e-3 is refused."""
    from sentinel.data.microbe_geo import GEO_TARGETS
    from sentinel.models.microbe import geo_look as GEO
    from sentinel.models.microbe import seed_rule as SR

    rng = np.random.default_rng(3)
    S = synth.samples.copy()
    for t in GEO_TARGETS:
        S[t] = rng.normal(size=len(S))
    dg = Design(S, synth.tokens, synth.sequences, synth.holdout_rule, False)
    fr, _ = _pinned(synth, sandbox)
    fr["model"].update({"name": "ens_ridge_clr+global_mean", "comparators": ["ridge_clr"],
                        "strongest_simple_baseline": {t: {"model": "global_mean"} for t in TARGET_NAMES}})
    fr["model_geo"] = {"name": "ridge_clr", "track": "lodo",
                       "pass_refs": {t: ["tier0_best", "xgb_clr"] for t in GEO_TARGETS},
                       "strongest_simple_baseline": {t: {"model": "global_mean"} for t in GEO_TARGETS}}
    monkeypatch.setattr(GEO, "tier0_choice", lambda track: {t: {"model": "global_mean"} for t in GEO_TARGETS})
    base = paths.RUNS_ROOT / "microbe" / "prefit"
    units = {}
    for x, seeds in (("ridge_clr", (0,)), ("global_mean", (0,)), ("xgb_clr", (0, 1, 2))):
        for g in DOMS:
            tr = PLK.train_ids(dg, g, "timeout", "lodo")
            for s in seeds:
                st = PF.fit_state(x, dg, tr, targets=list(GEO_TARGETS), seed=s, n_jobs=1)
                rel = f"G/timeout/domain={g}/{x}__seed{s}.pkl"
                units[f"G|timeout|{g}|{x}|{s}"] = {"path": rel, "sha256": PF.save_state(st, base / rel), "family": "G",
                                                  "route": "timeout", "domain": g, "model": x, "seed": s,
                                                  "train_ids_sha256": st.meta["train_ids_sha256"], "n_train": len(tr)}
    man = base / "prefit_manifest_G_timeout.json"
    man.write_text(json.dumps({"units": units}))
    fr["prefit"]["manifests"]["G:timeout"] = {"path": "microbe/prefit/prefit_manifest_G_timeout.json",
                                              "sha256": PLK.sha_file(man)}
    mans = PLK.load_parts(fr, ("P:timeout", "G:timeout"))
    designs = {"P": synth, "G": dg}
    table, _ = PLK.rehearse(fr, mans, designs, compare_oof=False)
    out = sandbox / "w_geo"
    rep = PLK.rehearse_writers(fr, mans, designs, table, out)
    assert rep["geo"] is True and rep["max_share_of_b4_bound"] <= 1.0
    for f in (f"{GEO.PREFIX}xgb_clr__seed2.parquet", f"{GEO.PREFIX}ridge_clr.parquet", f"{GEO.PREFIX}ssb__seed0.parquet",
              GEO.IDS):
        assert (out / f).is_file(), f
    real = SR.predict_pinned_seeds

    def g_shift(fr_, family, *a, **k):                         # a G writer fault: seed 1 altered
        mean, per = real(fr_, family, *a, **k)
        return mean, {s: (f + 1e-3 if family == "G" and s == 1 else f) for s, f in per.items()}

    monkeypatch.setattr(SR, "predict_pinned_seeds", g_shift)
    with pytest.raises(PLK.PrefitCheckError, match="B-4 bound"):
        PLK.rehearse_writers(fr, mans, designs, table, sandbox / "w_geo_shifted")


def test_a_manifest_must_hash_to_its_pin_and_parts_are_loaded_alone(synth, sandbox):
    fr, _ = _pinned(synth, sandbox)
    assert set(PLK.load_parts(fr, ("P:timeout",))) == {"P:timeout"}
    with pytest.raises(PLK.PrefitCheckError, match="no pre-fit manifest"):
        PLK.load_parts(fr, ("G:timeout",))
    man = paths.RUNS_ROOT / "microbe" / "prefit" / "prefit_manifest_P_timeout.json"
    man.write_text(man.read_text() + " ")
    with pytest.raises(PLK.PrefitCheckError, match="differs from its pin"):
        PLK.load_parts(fr, ("P:timeout",))


def test_the_closed_record_must_be_read_only_and_agree(synth, sandbox):
    fr, _ = _pinned(synth, sandbox)
    with pytest.raises(PLK.PrefitCheckError, match="no closed"):
        PLK.closed_record(fr)
    base = paths.RUNS_ROOT / "microbe" / "prefit"
    rec = base / PLK.CLOSED_NAME
    rec.write_text(json.dumps({"manifests": {"P:timeout": fr["prefit"]["manifests"]["P:timeout"]["sha256"]}}))
    fr["prefit"]["closed"] = {"sha256": PLK.sha_file(rec)}
    with pytest.raises(PLK.PrefitCheckError, match="read-only"):
        PLK.closed_record(fr)
    os.chmod(rec, 0o444)
    with pytest.raises(PLK.PrefitCheckError, match="not read-only"):
        PLK.closed_record(fr)                       # the manifest itself is still writable
    os.chmod(base / "prefit_manifest_P_timeout.json", 0o444)
    assert PLK.closed_record(fr)["manifests"]


def test_a_signal_during_the_look_reaches_the_abort_path():
    spec = importlib.util.spec_from_file_location("microbe_final_sig", REPO / "scripts/eval/microbe_final.py")
    fin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fin)
    old = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGHUP)}
    try:
        fin.install_signal_abort()
        for s in (signal.SIGTERM, signal.SIGHUP):
            with pytest.raises(SystemExit):
                os.kill(os.getpid(), s)
                np.zeros(1)                             # give the interpreter a bytecode boundary
    finally:
        for s, h in old.items():
            signal.signal(s, h)
