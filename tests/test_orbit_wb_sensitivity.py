# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Post-look water-body sensitivity script of the v1 looks (lead ruling O19; O20 / N-1; re-review C-4, N-6):
``scripts/adhoc/orbit/orbit_wb_sensitivity.py``. Synthetic sealed looks only, built by the frozen scorer's own dry-run
path with its inputs stubbed; nothing here reads a protected row or writes the real registry."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ot():
    return _load("orbit_test_wbs", "scripts/eval/orbit_test.py")


def _wbs():
    return _load("orbit_wb_sensitivity_t", "scripts/adhoc/orbit/orbit_wb_sensitivity.py")


def _write_cell(d: Path, *, n=120, n_frozen=5, sealed=None, offsets=None, seed=3):
    """A sealed-look cell with chl-a and Secchi, three claim comparators each, ``n_frozen`` networks named in
    seeds.json of which ``sealed`` have columns."""
    rs = np.random.default_rng(seed)
    offsets = offsets or [0.10] * n_frozen
    sealed = range(n_frozen) if sealed is None else sealed
    out = {"row_id": [f"r{i}" for i in range(n)], "block": [f"b{i % 24}" for i in range(n)],
           "waterbody": [f"L{i % 40}" for i in range(n)], "dist_train_km": rs.uniform(0, 40, n),
           "turbidity_unit_class": "NTU", "lake_area_km2": 5.0, "y|tss": np.nan, "y|turbidity": np.nan}
    for t in ("chla", "secchi"):
        y = rs.normal(1.0, 0.4, n)
        out[f"y|{t}"] = y
        for m, sd in (("SENTINEL", 0.15), ("SENTINEL_mixture_median", 0.15), ("mdn_b[mdn_b12]", 0.3),
                      ("gbm_imagery_context[gbm_imagery_context]", 0.33), ("location_knn[location_knn]", 0.5)):
            out[f"pred|{t}|{m}"] = y + rs.normal(0, sd, n)
        for s in sealed:
            out[f"seed|{t}|{s}|pred"] = y + rs.normal(0, offsets[s], n)
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_parquet(d / "cell_headline.parquet", index=False)
    (d / "cells.json").write_text(json.dumps({"headline": n}))
    (d / "events_status.json").write_text(json.dumps({"headline": "not run: test"}))
    (d / "seeds.json").write_text(json.dumps({"checkpoints": [f"/x/net_s{s}/model.pt" for s in range(n_frozen)],
                                              "n_seeds": n_frozen, "blend_with": None}))


@pytest.fixture
def stub_look(tmp_path, monkeypatch):
    """A complete development look (claim marker, sealed predictions, scores, SCORED.json) written by the frozen
    scorer's own ``main --dry-run-dev`` in a temporary runs root, B = 30."""
    from sentinel.core import paths as P_

    mod = _ot()
    monkeypatch.setattr(P_, "RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(mod.PL, "load_dev", lambda v: (pd.DataFrame({"role": ["train", "val"]}), {}, None,
                                                       {mod.PL.PRIMARY_CELL: np.array([False, True])}))
    monkeypatch.setattr(mod, "_install_handlers", lambda: None)

    def fake_predict_and_seal(a, freeze, root, pred_dir, *rest):
        _write_cell(Path(pred_dir))
        mod.TL.seal_predictions(a.look, pred_dir, root=root, freeze=freeze, register=False)

    monkeypatch.setattr(mod, "_predict_and_seal", fake_predict_and_seal)
    cj = tmp_path / "comparators.json"
    cj.write_text("{}")
    monkeypatch.setattr(sys, "argv", ["orbit_test.py", "--dry-run-dev", "--satwq", "x", "--baselines", "b",
                                      "--comparators-json", str(cj), "--label", "wb", "--skip-precheck",
                                      "--n-boot", "30", "--version", "wbtest"])
    assert mod.main() == 0
    root = f"{mod.TL.DRYRUN_ROOT}/wb"
    return mod, root, mod.TL.look_dir("M2/test", root)


def test_end_to_end_reproduces_the_look_and_adds_the_water_body_ci(stub_look, tmp_path, capsys):
    mod, root, look = stub_look
    W = _wbs()
    res = W.run(look="M2/test", root=root, n_boot=30, freeze=None, out=tmp_path / "out", register=False, ot=mod)
    assert res["n_reproduced_pairs"] == 6 and res["n_written"] == 0
    sk = json.loads((tmp_path / "out" / "skips.json").read_text())        # TSS and turbidity carry no label here
    assert res["n_skips"] == 2 and {(s["kind"], s["target"]) for s in sk} == {
        ("target_below_label_floor", "tss"), ("target_below_label_floor", "turbidity")}
    tab = pd.read_csv(tmp_path / "out" / "comparisons.csv")
    look_pr = pd.read_csv(look / "scores" / "paired.csv")
    look_pr = look_pr[look_pr.stratum == "all"].set_index(["target", "comparator"])
    for r in tab.itertuples():
        lp = look_pr.loc[(r.target, r.comparator)]
        assert r.diff == pytest.approx(lp["diff"], abs=1e-12) and r.wb_diff == pytest.approx(r.diff, abs=1e-12)
        assert r.n == lp["n"] and r.n_blocks == lp["n_clusters"] == 24 and r.n_waterbodies == 40
        assert np.isfinite([r.wb_ci_low, r.wb_ci_high, r.wb_p]).all() and r.wb_ci_low <= r.diff <= r.wb_ci_high
    iut = pd.read_csv(tmp_path / "out" / "iut.csv")
    assert set(iut.target) == {"chla", "secchi"} and (iut.n_comparisons == 3).all()
    hol = pd.read_csv(tmp_path / "out" / "h2_holm.csv")
    assert set(hol.target) == {"tss", "turbidity", "secchi"} and len(hol) == 6      # 3 targets x 2 units
    assert not hol[hol.target != "secchi"].in_family.any() and not hol[hol.target != "secchi"].h2_pass.any()
    o20 = pd.read_csv(tmp_path / "out" / "o20.csv")
    assert len(o20) == 6 and (o20.n_frozen == 5).all() and (o20.all_seeds_better_o20 == o20.all_seeds_better).all()
    out = capsys.readouterr().out
    assert "reproduced role-block pairs: 6" in out


def test_a_different_bootstrap_is_refused_before_anything_is_shown(stub_look, tmp_path, capsys):
    mod, root, _ = stub_look
    W = _wbs()
    capsys.readouterr()
    with pytest.raises(W.SensitivityError, match="differs from the look"):
        W.run(look="M2/test", root=root, n_boot=31, freeze=None, out=tmp_path / "out", register=False, ot=mod)
    assert not (tmp_path / "out").exists() and "wb_ci" not in capsys.readouterr().out


def test_a_modified_sealed_file_or_an_unsealed_extra_is_refused(stub_look, tmp_path):
    mod, root, look = stub_look
    W = _wbs()
    W.verify_seal(look)                                         # intact
    extra = look / "predictions" / "cell_extra.parquet"
    extra.write_bytes(b"x")
    with pytest.raises(W.SensitivityError, match="unsealed"):
        W.verify_seal(look)
    extra.unlink()
    f = look / "predictions" / "cell_headline.parquet"
    os.chmod(f, 0o644)
    f.write_bytes(f.read_bytes() + b"\0")
    with pytest.raises(W.SensitivityError, match="modified"):
        W.verify_seal(look)


def test_o20_fewer_scored_than_frozen_networks_is_never_all_seeds_better(tmp_path):
    """N-1: 5 frozen networks, 3 sealed and all better. The frozen seed_summary counts the 3 it scored and says True;
    O20, applied here, says False. With all 5 sealed and better, both say True."""
    mod, W = _ot(), _wbs()
    _write_cell(tmp_path / "three", sealed=(0, 1, 2), offsets=[0.02] * 5)
    s3 = mod.seed_summary(mod.score_seeds(tmp_path / "three", label="SENTINEL")[0])
    assert (s3.n_seeds == 3).all() and s3.all_seeds_better.all()            # the frozen code, as the review showed
    assert not W.o20_table(s3, n_frozen=5).all_seeds_better_o20.any()
    _write_cell(tmp_path / "five", offsets=[0.02] * 5)
    s5 = mod.seed_summary(mod.score_seeds(tmp_path / "five", label="SENTINEL")[0])
    assert W.o20_table(s5, n_frozen=5).all_seeds_better_o20.all()


def test_h2_holm_keeps_a_family_of_three():
    mod, W = _ot(), _wbs()
    iut = pd.DataFrame([
        {"cell": "headline", "target": "tss", "iut_p_roleblock": 0.010, "iut_p_waterbody": 0.020,
         "all_diffs_negative": True},
        {"cell": "headline", "target": "secchi", "iut_p_roleblock": 0.020, "iut_p_waterbody": 0.200,
         "all_diffs_negative": True},
    ])                                                     # turbidity has no IUT p-value: it enters with p = 1
    h = W.h2_holm(iut, ["headline"], mod.holm).set_index(["unit", "target"])
    assert h.loc[("roleblock", "tss"), "holm_p"] == pytest.approx(0.030)       # 3 x 0.010
    assert h.loc[("roleblock", "secchi"), "holm_p"] == pytest.approx(0.040)    # 2 x 0.020
    assert h.loc[("roleblock", "turbidity"), "holm_p"] == pytest.approx(1.0)
    assert h.loc[("roleblock", "tss"), "h2_pass"] and h.loc[("roleblock", "secchi"), "h2_pass"]
    assert not h.loc[("roleblock", "turbidity"), "h2_pass"] and not h.loc[("roleblock", "turbidity"), "in_family"]
    assert not h.loc[("waterbody", "secchi"), "h2_pass"]                       # 2 x 0.200 = 0.4
    iut.loc[0, "all_diffs_negative"] = False                                   # a significant loss is not a pass
    assert not W.h2_holm(iut, ["headline"], mod.holm).set_index(["unit", "target"]).loc[("roleblock", "tss"), "h2_pass"]


def test_the_pin_must_precede_the_claim(tmp_path, monkeypatch):
    from sentinel.core import paths as P_

    W = _wbs()
    monkeypatch.setattr(P_, "REPO_ROOT", tmp_path)
    (tmp_path / "results").mkdir()
    reg = tmp_path / "results" / "registry.jsonl"

    def rows(*rs):
        reg.write_text("".join(json.dumps(r) + "\n" for r in rs))

    pin = lambda ts, sha="a" * 64: {"id": "p1", "experiment": W.PIN_EXPERIMENT, "timestamp": ts,  # noqa: E731
                                    "extra": {"sha256": sha}}
    claim = {"id": "c1", "experiment": "orbit_TEST_v", "metric": "look_claimed",
             "timestamp": "2026-12-09T12:00:00+00:00"}
    rows(pin("2026-12-09T11:00:00+00:00"), claim)
    assert W.require_pinned_before_claim("a" * 64, "orbit_TEST_v")["pin_row"] == "p1"
    rows(pin("2026-12-09T13:00:00+00:00"), claim)
    with pytest.raises(W.SensitivityError, match="not before the claim"):
        W.require_pinned_before_claim("a" * 64, "orbit_TEST_v")
    rows(pin("2026-12-09T11:00:00+00:00", sha="b" * 64), claim)
    with pytest.raises(W.SensitivityError, match="not registered"):
        W.require_pinned_before_claim("a" * 64, "orbit_TEST_v")
    rows(pin("2026-12-09T11:00:00+00:00"), claim, {**claim, "id": "c2"})
    with pytest.raises(W.SensitivityError, match="look_claimed rows"):
        W.require_pinned_before_claim("a" * 64, "orbit_TEST_v")


def test_a_non_finite_water_body_ci_is_a_declared_skip_not_a_row():
    mod, W = _ot(), _wbs()
    tab = pd.DataFrame([{"cell": "headline", "target": "chla", "comparator": c, "family": c.split("[")[0], "n": 50,
                         "diff": -1.0, "rb_ci_low": -2.0, "rb_ci_high": -0.5, "rb_p": 0.01, "n_blocks": 30,
                         "wb_diff": -1.0, "wb_ci_low": (np.nan if c.startswith("mdn") else -2.5),
                         "wb_ci_high": -0.2, "wb_p": 0.03, "n_waterbodies": 60, "n_input": 50}
                        for c in ("mdn_b[m]", "gbm_imagery_context[g]", "location_knn[k]")])
    iut = W.iut_table(tab, mod.H1_FAMILIES, [])
    planned, skips = W.plan_rows(tab, iut, W.h2_holm(iut, ["headline"], mod.holm),
                                 W.o20_table(pd.DataFrame(), 5), [], mod, experiment="x_wbsens", version="v",
                                 extra={}, n_boot=30)
    mod.validate_planned(planned)
    assert planned[0]["metric"] == mod.SKIP_METRIC and planned[0]["value"] == 1.0
    assert [s["kind"] for s in skips] == ["comparison_undefined"]
    wb_rows = [p for p in planned if p["metric"].endswith("_wbci")]
    assert len(wb_rows) == 2 and all(np.isfinite([p["ci_low"], p["ci_high"]]).all() for p in wb_rows)
