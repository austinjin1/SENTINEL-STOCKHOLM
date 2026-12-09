# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Atlas §2.3 selection (kill rule) and K2 script of lead ruling O23 (rulings 06: O24-O26):
``scripts/adhoc/orbit/orbit_r3_atlas_selection.py``. Synthetic networks, members and rows only; nothing here reads a
validation value or writes the registry."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]


def _sel():
    spec = importlib.util.spec_from_file_location("orbit_r3_atlas_selection_t",
                                                  REPO / "scripts" / "adhoc" / "orbit" / "orbit_r3_atlas_selection.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TARGETS = ["chla", "secchi", "tss", "turbidity"]            # Atlas's head order (not data.TARGETS's)


def _networks(root: Path, *, n_dev=60, n_aq=50, shift=None, seed=0, break_=None, other_cfg=None, bad_hash=None):
    """9 synthetic main networks: log10 mixtures centred on ``truth + shift[(u, i)]``, each with a ``model.pt`` holding
    its configuration and a ``network.json`` config_hash of that configuration (unit and init included, as
    orbitv3_atlas.py writes it). ``other_cfg``: (u, i) whose configuration differs in one more key; ``bad_hash``: (u, i)
    whose network.json hash is not its configuration's. Returns the truth arrays."""
    import torch

    from sentinel.models.orbit_v2 import arm as V2ARM

    rs = np.random.default_rng(seed)
    kinds = np.array(["dev"] * n_dev + ["aq"] * n_aq)
    keys = np.array([f"d{k:04d}" for k in range(n_dev)] + [f"a{k:04d}" for k in range(n_aq)])
    truth = rs.normal(1.0, 0.5, (len(keys), len(TARGETS)))
    for u in range(3):
        for i in range(3):
            d = root / "main" / f"u{u}i{i}"
            d.mkdir(parents=True)
            off = 0.0 if shift is None else shift.get((u, i), 0.0)
            K = 5
            w = rs.dirichlet(np.ones(K), size=(len(keys), len(TARGETS))).astype(np.float32)
            mu = truth[..., None] + off + rs.normal(0, 0.02, (len(keys), len(TARGETS), K))
            sg = np.full_like(mu, 0.05)
            order = rs.permutation(len(keys))                  # each network stores its rows in its own order
            np.savez_compressed(d / "preds.npz", kind=kinds[order], key=keys[order], w=w[order], mu=mu[order],
                                sg=sg[order], targets=np.array(TARGETS))
            cfg = {"lr": 1e-3, "band_mode": "lambda", "v1": {"epochs": 80}, "unit": u, "init": i}
            if other_cfg == (u, i):
                cfg["v1"] = {"epochs": 81}
            torch.save({"config": cfg, "state_dict": {}}, d / "model.pt")
            meta = {"variant": "main", "unit": u, "init": i, "seed": 100 * u + i, "targets": TARGETS,
                    "selectable": True, "config_hash": "0" * 64 if bad_hash == (u, i) else V2ARM.config_hash(cfg),
                    "smoke": False, "dev_v6a_build_row": "b", "n_prediction_rows": len(keys)}
            if break_ == (u, i):
                meta["seed"] = 999
            (d / "network.json").write_text(json.dumps(meta))
            (d / "DONE").write_text("x")
    return kinds, keys, truth


def test_assemble_atlas_aligns_rows_and_refuses_inconsistent_networks(tmp_path):
    S = _sel()
    kinds, keys, truth = _networks(tmp_path / "a")
    asm = S.assemble_atlas(tmp_path / "a", kind="dev")
    assert len(asm["row_id"]) == 60 and set(asm["row_id"]) == set(keys[kinds == "dev"])
    from sentinel.models.orbit_v2 import units as U

    med = U.point_predictions(asm, levels=("arm",))["arm"][1]
    want = truth[kinds == "dev"][pd.Index(keys[kinds == "dev"]).get_indexer(asm["row_id"])]
    assert np.abs(med - want).max() < 0.05                           # rows of all 9 networks were aligned
    _networks(tmp_path / "b", break_=(1, 2))
    with pytest.raises(S.SelectionError, match="does not describe"):
        S.assemble_atlas(tmp_path / "b")
    _networks(tmp_path / "c")
    (tmp_path / "c" / "main" / "u2i2" / "DONE").unlink()
    with pytest.raises(S.SelectionError, match="not complete"):
        S.assemble_atlas(tmp_path / "c")


def _kill_inputs(tmp_path, atlas_shift, v1_err):
    S = _sel()
    kinds, keys, truth = _networks(tmp_path / "k", n_dev=200, n_aq=5,
                                   shift={(u, i): atlas_shift for u in range(3) for i in range(3)})
    asm = S.assemble_atlas(tmp_path / "k", kind="dev")
    dev = kinds == "dev"
    rs = np.random.default_rng(5)
    base_df = pd.DataFrame({"row_id": keys[dev], "block": [f"b{k % 25}" for k in range(dev.sum())]})
    for j, t in enumerate(TARGETS):
        base_df[t] = 10 ** truth[dev, j]
    masks = {"valxval_lake": np.ones(dev.sum(), bool)}
    err = v1_err if isinstance(v1_err, dict) else {t: v1_err for t in TARGETS}
    v1 = {t: pd.Series(truth[dev, j] + rs.normal(0, err.get(t, 0.2), dev.sum()), index=keys[dev])
          for j, t in enumerate(TARGETS)}
    return S, asm, base_df, masks, v1


def test_kill_rule_uses_the_stamped_functions_and_both_targets(tmp_path):
    S, asm, base_df, masks, v1 = _kill_inputs(tmp_path, 0.0, 0.2)       # Atlas near-perfect, v1 noisy
    res = S.kill_stage(asm, base_df, masks, v1, n_boot=40)
    assert res["rule"]["passed"] and res["cell"] == "valxval_lake"
    assert all(res["rule"]["gain_points"][t] >= 2.0 for t in ("chla", "secchi"))
    assert set(res["units"]["chla"]) == {"unit0", "unit1", "unit2"}
    rows = S.plan_rows(res, extra={}, n_boot=40)
    assert [r["metric"] for r in rows] == ["mdsa_diff_vs_v1", "mdsa_diff_vs_v1", "kill_rule_passed"]
    assert rows[-1]["value"] == 1.0


def test_kill_rule_fails_when_the_gain_is_below_two_points(tmp_path):
    S, asm, base_df, masks, v1 = _kill_inputs(tmp_path, 0.0, 0.002)     # v1 as good as Atlas: no 2-point gain
    res = S.kill_stage(asm, base_df, masks, v1, n_boot=40)
    assert not res["rule"]["passed"] and S.plan_rows(res, extra={}, n_boot=40)[-1]["value"] == 0.0


def test_landsat_cell_is_val_landsat_to_2023_in_lake_not_buffered():
    S = _sel()
    df = pd.DataFrame({"kind": ["aq", "aq", "aq", "aq", "aq", "aq", "dev", "aq"],
                       "sensor": ["L8", "L5", "S2A", "L9", "L7", "L8", "L8", "L8"],
                       "role": ["val", "val", "val", "test", "val", "val", "val", "val"],
                       "date": ["2023-12-31", "1999-06-01", "2023-01-01", "2020-01-01", "2024-01-01", "2010-01-01",
                                "2020-01-01", "2015-05-05"],
                       "in_lake": [True, True, True, True, True, False, True, True],
                       "buffer_excluded": [False, False, False, False, False, False, False, True]})
    assert S.landsat_cell(df).tolist() == [True, True, False, False, False, False, False, False]


def test_per_sensor_composite_takes_each_rows_own_sensor_group():
    S = _sel()
    p89 = {"chla": np.array([1.0, np.nan, 3.0, np.nan])}
    p57 = {"chla": np.array([np.nan, 2.0, np.nan, 4.0])}
    got = S.per_sensor_composite(p89, p57, ["L8", "L5", "L9", "L7"])["chla"]
    assert got.tolist() == [1.0, 2.0, 3.0, 4.0]
    assert np.isnan(S.per_sensor_composite(p89, p57, ["S2A", "L5", "L9", "L7"])["chla"][0])


def test_selection_is_the_stamped_rule_and_a_partial_member_is_not_selectable():
    S = _sel()
    y = {"chla": np.array([1.0, 1.2, 0.8, 1.1, 0.9, 1.0])}
    cell = np.array([True, True, True, True, False, False])
    good = {"chla": y["chla"] + 0.01}
    better_but_partial = {"chla": np.where(np.arange(6) == 2, np.nan, y["chla"])}
    worse = {"chla": y["chla"] + 0.2}
    fams = {"gbm_pooled": [("v3gbm[pooled|g00]", worse), ("v3gbm[pooled|g01]", good)],
            "gbm_viewA": [("v3gbm[v1+viewA|g00]", worse)], "gbm_hist": [("v3gbm[pooled+hist|g00]", worse)],
            "mdn_b_acolite": [("m_partial", better_but_partial), ("m_ok", worse)], "mdn_b_hist": [("m_hist", good)]}
    sel = S.select_families(fams, y, cell, targets=("chla",))["chla"]
    assert sel["gbm_pooled"]["member"] == "v3gbm[pooled|g01]"
    assert sel["mdn_b_acolite"]["member"] == "m_ok" and sel["mdn_b_acolite"]["n_scorable"] == 1
    assert sel["r10_mdn_b"]["member"] == "m_hist" and sel["r10_gbm"]["member"] == "v3gbm[pooled|g01]"


def test_k2_needs_every_unit_below_every_comparator_on_both_endpoints():
    S = _sel()
    rs = np.random.default_rng(2)
    n = 80
    y = {t: rs.normal(1, 0.4, n) for t in ("chla", "secchi")}
    cell = np.ones(n, bool)
    units = {t: {f"unit{u}": y[t] + rs.normal(0, 0.05, n) for u in range(3)} for t in y}
    comps = {t: {"gbm_pooled": y[t] + rs.normal(0, 0.3, n), "r10": y[t] + rs.normal(0, 0.25, n)} for t in y}
    assert S.k2_rule(units, comps, y, cell)["passed"]
    units["secchi"]["unit1"] = y["secchi"] + rs.normal(0, 0.6, n)       # one unit loses on one endpoint
    r = S.k2_rule(units, comps, y, cell)
    assert not r["passed"] and r["targets"]["chla"]["passed"] and not r["targets"]["secchi"]["passed"]


def test_k2_stage_refits_the_selected_gbm_as_a_nine_seed_bag(monkeypatch):
    S = _sel()
    rs = np.random.default_rng(3)
    n = 60
    df = pd.DataFrame({"kind": ["aq"] * n, "key": [f"a{k}" for k in range(n)], "sensor": ["L8"] * n,
                       "role": ["val"] * n, "date": ["2020-01-01"] * n, "in_lake": True, "buffer_excluded": False})

    class Tab:
        pass

    tab = Tab()
    tab.df, tab.targets = df, ["chla", "secchi"]
    tab.y_log = rs.normal(1, 0.4, (n, 2))
    yv = {t: tab.y_log[:, j] for j, t in enumerate(tab.targets)}
    mk = lambda sd: {t: yv[t] + rs.normal(0, sd, n) for t in yv}  # noqa: E731
    fams = {"gbm_pooled": [("v3gbm[pooled|g03]", mk(0.3))], "gbm_viewA": [("v3gbm[v1+viewA|g00]", mk(0.31))],
            "gbm_hist": [("v3gbm[pooled+hist|g05]", mk(0.32))], "mdn_b_acolite": [("m1", mk(0.3))],
            "mdn_b_hist": [("m2", mk(0.33))]}
    calls = []

    def refit(fs, j, t):
        calls.append((fs, j, t))
        return yv[t] + rs.normal(0, 0.3, n)

    units = {t: {f"unit{u}": yv[t] + rs.normal(0, 0.05, n) for u in range(3)} for t in yv}
    monkeypatch.setattr(S, "unit_predictions", lambda asm, d, targets=S.K2_TARGETS: units)
    res = S.k2_stage(tab, None, None, {"meta": {"row_kind": "aq"}}, fams, refit=refit)
    assert sorted(set(calls)) == sorted({("pooled", 3, t) for t in yv} | {("v1+viewA", 0, t) for t in yv}
                                        | {("pooled+hist", 5, t) for t in yv})
    assert res["selection"]["chla"]["gbm_pooled"]["comparator"] == "v3gbm[pooled|g03]#9seed"
    assert res["k2"]["passed"] and res["cell"]["n_rows"] == n and res["n_gbm_bags"] == 6
    rows = S.plan_k2_rows(res, extra={})
    assert rows[-1]["metric"] == "k2_passed" and rows[-1]["value"] == 1.0


def test_a_real_run_refuses_without_the_pin_before_reading_anything(tmp_path, monkeypatch):
    from sentinel.core import paths as P_

    S = _sel()
    monkeypatch.setattr(P_, "REPO_ROOT", tmp_path)
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "registry.jsonl").write_text("")
    with pytest.raises(S.SelectionError, match="not registered"):
        S.main(["--stage", "kill"])
    with pytest.raises(S.SelectionError, match="not registered"):
        S.main(["--stage", "k2"])


# ---------------------------------------------------------------------------------------------------------------------
# Review 2026-12-08 R-1: the six surviving mutations (S12, S13, S13b, S13c, S8, S10) and the optional S17, S18
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("noisy", ["chla", "secchi"])
def test_kill_needs_both_endpoints_one_gaining_is_not_enough(tmp_path, noisy):
    """S12: Atlas gains >= 2 points on one endpoint only (v1 noisy there, near-exact on the other): not carried."""
    other = "secchi" if noisy == "chla" else "chla"
    S, asm, base_df, masks, v1 = _kill_inputs(tmp_path, 0.0, {noisy: 0.2, other: 0.002})
    res = S.kill_stage(asm, base_df, masks, v1, n_boot=40)
    assert res["rule"]["gain_points"][noisy] >= 2.0 and res["rule"]["gain_points"][other] < 2.0
    assert not res["rule"]["passed"] and S.plan_rows(res, extra={}, n_boot=40)[-1]["value"] == 0.0


@pytest.mark.parametrize("atlas,passed", [(18.0, True), (18.01, False), (17.5, True)])
def test_kill_threshold_is_two_points_inclusive(tmp_path, monkeypatch, atlas, passed):
    """S13 / S13b / S13c: gains of exactly 2.0, 1.99 and 2.5 points give pass, fail, pass (v1 MdSA 20.0)."""
    S, asm, base_df, masks, v1 = _kill_inputs(tmp_path, 0.0, 0.2)

    def fixed(rows, cell, target, a, b, n_boot=0):
        return {"diff": atlas - 20.0, "ci_low": atlas - 21.0, "ci_high": atlas - 19.0, "p_value": 0.01, "n": 100,
                "n_clusters": 25, "n_input": 100, "n_dropped_nonfinite": 0, "mdsa_a": atlas, "mdsa_b": 20.0,
                "a": a, "b": b}

    monkeypatch.setattr(S.U, "paired", fixed)
    res = S.kill_stage(asm, base_df, masks, v1, n_boot=20)
    assert res["rule"]["passed"] is passed
    assert S.plan_rows(res, extra={}, n_boot=20)[-1]["value"] == (1.0 if passed else 0.0)


def test_k2_one_endpoint_failing_fails_whichever_it_is():
    """S8: chl-a fails and Secchi passes must not pass (the last target must not decide)."""
    S = _sel()
    rs = np.random.default_rng(4)
    n = 80
    y = {t: rs.normal(1, 0.4, n) for t in ("chla", "secchi")}
    units = {t: {f"unit{u}": y[t] + rs.normal(0, 0.05, n) for u in range(3)} for t in y}
    comps = {t: {"gbm_pooled": y[t] + rs.normal(0, 0.3, n), "r10": y[t] + rs.normal(0, 0.25, n)} for t in y}
    units["chla"]["unit0"] = y["chla"] + rs.normal(0, 0.6, n)          # chl-a fails, Secchi passes
    r = S.k2_rule(units, comps, y, np.ones(n, bool))
    assert not r["targets"]["chla"]["passed"] and r["targets"]["secchi"]["passed"] and not r["passed"]


def test_k2_a_tie_is_not_a_win():
    """S10: a comparator whose MdSA equals a unit's (here: the unit itself) does not lose to it."""
    S = _sel()
    rs = np.random.default_rng(6)
    n = 80
    y = {t: rs.normal(1, 0.4, n) for t in ("chla", "secchi")}
    units = {t: {f"unit{u}": y[t] + rs.normal(0, 0.05 + 0.01 * u, n) for u in range(3)} for t in y}
    comps = {t: {"gbm_pooled": y[t] + rs.normal(0, 0.3, n), "tie": units[t]["unit2"].copy()} for t in y}
    r = S.k2_rule(units, comps, y, np.ones(n, bool))
    assert r["targets"]["chla"]["comparators"]["tie"] == r["targets"]["chla"]["units"]["unit2"]
    assert not r["targets"]["chla"]["units_beat"]["tie"] and not r["passed"]


@pytest.mark.parametrize("field,value", [("smoke", True), ("selectable", False)])
def test_a_smoke_or_non_selectable_network_is_refused(tmp_path, field, value):
    """S17."""
    S = _sel()
    _networks(tmp_path / "n")
    f = tmp_path / "n" / "main" / "u1i1" / "network.json"
    meta = json.loads(f.read_text())
    meta[field] = value
    f.write_text(json.dumps(meta))
    with pytest.raises(S.SelectionError, match="smoke or non-selectable"):
        S.assemble_atlas(tmp_path / "n")


def test_v1_predictions_read_the_sentinel_column(tmp_path):
    """S18: v1 is the SENTINEL column of the validation predictions, one value per row id."""
    S = _sel()
    pd.DataFrame({"target": ["chla", "chla", "secchi"], "row_id": ["r1", "r1", "r1"], "SENTINEL": [0.5, 0.5, 0.7],
                  "mdn_b[x]": [9.0, 9.0, 9.0]}).to_parquet(tmp_path / "val_row_preds.parquet", index=False)
    v1 = S.v1_predictions(tmp_path)
    assert v1["chla"].to_dict() == {"r1": 0.5} and v1["secchi"].to_dict() == {"r1": 0.7}


# ---------------------------------------------------------------------------------------------------------------------
# Review 2026-12-08 R-2, R-3, L-1, L-2
# ---------------------------------------------------------------------------------------------------------------------
def test_the_code_map_must_match_every_imported_file(monkeypatch):
    """R-2: the pin's code map is compared with the import closure on disk; one changed file refuses."""
    S = _sel()
    from sentinel.models.orbit_v3 import codepin as CP

    want = {S.SCRIPT_REL: "a" * 64, "sentinel/models/orbit_v2/units.py": "b" * 64}
    monkeypatch.setattr(CP, "pin_map", lambda entries: dict(want))
    assert S.require_code_map({"code_sha256": dict(want)})["units_py_sha256"] == "b" * 64
    with pytest.raises(S.SelectionError, match="differ from the pin"):
        S.require_code_map({"code_sha256": {**want, "sentinel/models/orbit_v2/units.py": "c" * 64}})
    with pytest.raises(S.SelectionError, match="no code map"):
        S.require_code_map({"code_sha256": {}})


def test_a_real_run_writes_its_control_row_before_it_reads(tmp_path, monkeypatch):
    """R-3: after the pin and code checks, the control row is written before any data access; a read that came first
    would show up before it in the event list."""
    from sentinel.core import paths as P_

    S = _sel()
    events = []
    own = S.sha256_file(Path(S.__file__))
    monkeypatch.setattr(S, "require_pin", lambda sha: {"pin_row": "p1", "pin_timestamp": "t", "code_sha256": {}})
    monkeypatch.setattr(S, "require_code_map", lambda pin: {"n_code_files": 1, "units_py_sha256": "u"})

    def fake_log(**kw):
        events.append(("log", kw["metric"], kw["extra"].get("stage")))
        return {"id": "c1", "timestamp": "t"}

    import sentinel.core.registry as REG

    monkeypatch.setattr(REG, "log_result", fake_log)

    def no_read(*a, **k):
        events.append(("read",))
        raise RuntimeError("stop after the first read")

    monkeypatch.setattr(S, "assemble_atlas", no_read)
    monkeypatch.setattr(S, "main_k2", lambda a, own_, pin: events.append(("k2", pin["control_row"])) or 0)
    from sentinel.models.orbit import guard
    from sentinel.models.orbit_v3 import stamp as ST3

    monkeypatch.setattr(ST3, "require_round3_stamp", lambda what: {"row_id": "s"})
    monkeypatch.setattr(guard, "load_freeze", lambda: {"satwq_checkpoints": [f"/x/{n}/model.pt" for n in S.V1_NETWORKS],
                                                       "blend_with": None, "_sha256": "f"})
    monkeypatch.setattr(S, "check_v1_reference", lambda fz, d: {})
    with pytest.raises(RuntimeError, match="first read"):
        S.main(["--stage", "kill"])
    assert events[:2] == [("log", "run_started", "kill"), ("read",)]
    events.clear()
    assert S.main(["--stage", "k2"]) == 0 and events == [("log", "run_started", "k2"), ("k2", "c1")]
    assert own == S.sha256_file(Path(S.__file__))


def test_the_v1_reference_is_checked(tmp_path):
    """L-1: the frozen networks are row 903323f1393c's, there is no blend, and the predictions file has the fixed hash."""
    S = _sel()
    good = {"satwq_checkpoints": [f"/x/{n}/model.pt" for n in S.V1_NETWORKS], "blend_with": None}
    (tmp_path / "val_row_preds.parquet").write_bytes(b"not the fixed file")
    with pytest.raises(S.SelectionError, match="not the fixed"):
        S.check_v1_reference(good, tmp_path)
    with pytest.raises(S.SelectionError, match="names networks"):
        S.check_v1_reference({**good, "satwq_checkpoints": good["satwq_checkpoints"][:4]}, tmp_path)
    with pytest.raises(S.SelectionError, match="has a blend"):
        S.check_v1_reference({**good, "blend_with": "gbm_imagery_context"}, tmp_path)


def test_k2_refuses_a_labelled_row_without_every_prediction():
    """L-2: O26 scores every labelled row of the cell; a comparator missing one is refused, not dropped."""
    S = _sel()
    rs = np.random.default_rng(8)
    n = 60
    y = {t: rs.normal(1, 0.4, n) for t in ("chla", "secchi")}
    units = {t: {f"unit{u}": y[t] + rs.normal(0, 0.05, n) for u in range(3)} for t in y}
    comps = {t: {"gbm_pooled": y[t] + rs.normal(0, 0.3, n)} for t in y}
    comps["secchi"]["gbm_pooled"][7] = np.nan
    with pytest.raises(S.SelectionError, match="lack a unit or comparator"):
        S.k2_rule(units, comps, y, np.ones(n, bool))


# ---------------------------------------------------------------------------------------------------------------------
# Lead note orbit_round3_lead_note_o23_repin_20261208.md (row 046b9ae75b13): the configuration check of assemble_atlas
# ---------------------------------------------------------------------------------------------------------------------
def test_networks_whose_hashes_differ_only_by_unit_and_init_are_one_configuration(tmp_path):
    """Every network.json config_hash differs (unit and init are hashed in), yet the 9 networks are accepted."""
    S = _sel()
    _networks(tmp_path / "ok")
    hashes = {json.loads((tmp_path / "ok" / "main" / f"u{u}i{i}" / "network.json").read_text())["config_hash"]
              for u in range(3) for i in range(3)}
    assert len(hashes) == 9 and len(S.assemble_atlas(tmp_path / "ok")["row_id"]) == 60


def test_a_configuration_differing_in_any_other_key_is_refused(tmp_path):
    """(ii) and (iii): u2i1 differs in one nested key; its own hash is consistent, so only (ii) can refuse it."""
    S = _sel()
    _networks(tmp_path / "d", other_cfg=(2, 1))
    with pytest.raises(S.SelectionError, match="other than unit and init"):
        S.assemble_atlas(tmp_path / "d")


def test_a_saved_configuration_that_does_not_reproduce_its_hash_is_refused(tmp_path):
    """(i): network.json's config_hash must be the hash of model.pt's configuration with the folder's unit and init."""
    S = _sel()
    _networks(tmp_path / "h", bad_hash=(1, 0))
    with pytest.raises(S.SelectionError, match="does not reproduce"):
        S.assemble_atlas(tmp_path / "h")
