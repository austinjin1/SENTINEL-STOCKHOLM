# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""England lists and units (microbe_ea/plan.py), the write-once state store (store.py) and the manifest pins
(look.py). SYNTHETIC freeze dicts and states only; everything is written under tmp_path."""

import json

import pytest

from sentinel.core import paths
from sentinel.models.microbe_ea import look as LK
from sentinel.models.microbe_ea import plan as PL
from sentinel.models.microbe_ea import store


def _fr(cand="ens_ridge_v4clr+xgb_v4clr", geo="xgb_v4mr", ssb_ph="wa_pls", roles_ph=("tier0_best", "xgb_clr_tuned")):
    pr = {h: ["context_ridge", "rf_clr", "xgb_clr_tuned", "ens_ridge_clr+xgb_clr"] for h in PL.P_HEADS}
    ssb = {h: {"model": "ridge_v4clr"} for h in PL.P_HEADS}
    ssb["do"] = {"model": "xgb_clr_context"}
    prg = {h: list(roles_ph) for h in PL.G_HEADS}
    ssbg = {h: {"model": "rf_clr_tuned"} for h in PL.G_HEADS}
    ssbg["ph"] = {"model": ssb_ph}
    return {"model": {"name": cand, "track": "lodo", "pass_refs": pr, "strongest_simple_baseline": ssb},
            "model_geo": {"name": geo, "track": "lodo", "pass_refs": json.dumps(prg),
                          "strongest_simple_baseline": ssbg}}


def test_lists_follow_the_route_file_items():
    lst = PL.lists(_fr())
    p = lst["P"]["comparators"]["do"]
    assert p[:4] == list(PL.M.WARREN) and {"rf_clr", "xgb_clr_tuned", "global_mean", "ridge_doy", "wa_pls",
                                           "xgb_clr_context", "xgb_v4clr_tuned", PL.MATCHED} <= set(p)
    assert "context_ridge" not in p and len(p) == len(set(p))
    g = lst["G"]["comparators"]["ph"]
    assert "xgb_v4mr_tuned" in g and PL.MATCHED not in g and g.count("wa_pls") == 1
    assert lst["P"]["secondary"] == ["xgb_v4clr_150"] and lst["P"]["runner_up"]["slot"] == "empty"


def test_the_candidate_never_compares_with_itself_and_xgb_v4mr_joins_when_not_geo():
    lst = PL.lists(_fr(geo="xgb_v4clr", ssb_ph="xgb_v4clr"))
    assert "xgb_v4clr" not in lst["G"]["comparators"]["ph"]
    assert "xgb_v4mr" in lst["P"]["secondary"] and "xgb_v4mr" in lst["G"]["secondary"]


def test_unfittable_or_missing_entries_are_refused():
    with pytest.raises(PL.PlanError):
        PL.lists(_fr(ssb_ph="niche_s"))
    fr = _fr()                                   # a primary head without a frozen genus-CLR role (E2: G always has four)
    fr["model"]["pass_refs"]["do"] = ["context_ridge"]
    with pytest.raises(PL.PlanError):
        PL.lists(fr)


def test_units_expand_ensembles_and_follow_the_seed_rule():
    lst = PL.lists(_fr())
    units = PL.core_units(lst)
    p = {(u["model"], u["seed"]) for u in units if u["family"] == "P"}
    assert {("ridge_v4clr", 0), ("xgb_v4clr", 0), ("xgb_v4clr", 2), ("ridge_clr", 0), ("xgb_clr", 1)} <= p
    assert ("ridge_v4clr", 1) not in p and not any(m in PL.M.WARREN for m, _ in p)
    assert all(u["targets"] == list(PL.G_HEADS) for u in units if u["family"] == "G")


def test_warren_heads_and_searches_follow_the_cost_rule():
    h = PL.warren_heads("P", PL.P_HEADS, ["log_sc"])
    assert h["log_no3"] == "ton" and h["log_sc"] == "search" and h["log_tp"] == "ton_untuned"
    assert h["log_no3:nitrate"] == "nitrate" and "log_no3:nitrate" not in PL.warren_heads("G", PL.G_HEADS, [])
    lst = PL.lists(_fr())
    assert len(PL.search_units(lst, ["log_sc", "ph"])) == 2 * len(PL.M.WARREN)
    assert len(PL.warren_units(lst, [])) == 2 * len(PL.M.WARREN) * 3


def test_store_is_write_once_and_refuses_a_changed_or_foreign_state(tmp_path):
    f = tmp_path / "s.pkl.gz"
    h = store.save({"x": 1}, f, model="m", seed=0, family="P")
    with pytest.raises(store.StoreError):
        store.save({"x": 2}, f, model="m", seed=0, family="P")
    assert store.load(f, h, model="m", seed=0, family="P") == {"x": 1}
    for kw in ({"model": "n", "seed": 0, "family": "P"}, {"model": "m", "seed": 1, "family": "P"},
               {"model": "m", "seed": 0, "family": "G"}):
        with pytest.raises(store.StoreError):
            store.load(f, h, **kw)
    f.write_bytes(f.read_bytes() + b"\0")
    with pytest.raises(store.StoreError):
        store.load(f, h, model="m", seed=0, family="P")


def test_manifest_pins_are_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS_ROOT", tmp_path)
    base = tmp_path / "microbe" / "ea_prefit"
    rel = "core/P/m__seed0.pkl.gz"
    h = store.save({"x": 1}, base / rel, model="m", seed=0, family="P")
    man = base / "ea_prefit_manifest_core_P.json"
    man.write_text(json.dumps({"stage": "core", "family": "P",
                               "units": {"P|m|seed0": {"path": rel, "sha256": h, "family": "P", "model": "m", "seed": 0}}}))
    block = {"dir": "microbe/ea_prefit", "manifests": {"core:P": {"path": man.name, "sha256": store.sha_file(man)}}}
    assert LK.verify_pinned(block) == {"manifests": 1, "states": 1, "inputs": 0}
    assert [e["model"] for e in LK.units_of(LK.load_manifests(block), "P", "m")] == ["m"]
    with pytest.raises(LK.PinError):
        LK.load_manifests({**block, "manifests": {"core:G": block["manifests"]["core:P"]}})
    (base / rel).write_bytes((base / rel).read_bytes() + b"\0")
    with pytest.raises(LK.PinError):
        LK.verify_pinned(block)


def test_e2_every_geo_head_gets_both_genus_clr_learners():
    """England review E2 (failing before the fix): a GEO head had only its single H-GEO genus role."""
    lst = PL.lists(_fr())
    for h, c in lst["G"]["comparators"].items():
        assert {"rf_clr", "rf_clr_tuned"} & set(c) and {"xgb_clr", "xgb_clr_tuned"} & set(c)
        assert set(PL.GENUS_CLR) <= set(c)
    assert {"rf_clr", "xgb_clr_tuned"} <= set(lst["P"]["comparators"]["do"])      # P keeps its frozen roles


def test_dev06_a_tabpfn_baseline_is_refused_and_its_replacement_used():
    """No TabPFN anywhere, and no head loses label eligibility (ruling rev1 N-1/N-2; deviations 06). A frozen TabPFN
    baseline is refused (the freeze must carry its non-TabPFN replacement); the replacement is an ordinary comparator,
    and no TabPFN model is fittable. Failing before the change: the TabPFN baseline was listed as a comparator."""
    fr = _fr()
    fr["model"]["strongest_simple_baseline"]["log_no3"] = {"model": "tabpfn_clr"}
    with pytest.raises(PL.PlanError, match="TabPFN"):
        PL.lists(fr)
    fr["model"]["strongest_simple_baseline"]["log_no3"] = {"model": "xgb_v4clr_context"}     # its replacement
    fr["model"]["strongest_simple_baseline"]["log_doc"] = {"model": "xgb_v4clr_context"}
    lst = PL.lists(fr)
    for h in ("log_no3", "log_doc"):
        assert "xgb_v4clr_context" in lst["P"]["comparators"][h]
    assert not any(PL.is_tabpfn(x) for c in lst["P"]["comparators"].values() for x in c)
    assert not PL._fittable("tabpfn_clr") and not PL._fittable("ens_tabpfn_v4clr+ridge_clr")
