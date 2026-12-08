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
    files = {f: PLK.sha_file(REPO / f) for f in PLK.FIT_MODULES}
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
