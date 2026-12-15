# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Synthetic tests of the M2L binding MDE (orbit_round3_amendment.md §6.5; lead ruling O41 Q5):
scripts/adhoc/orbit/orbit_r3_m2l_power.py. No real row, label or prediction is read; every input is synthetic and every
output path is a tmp path (the registry too).

Covered: the formula (z_0.9875, 0.8416, SD_block = SE x sqrt(B_val), B_test 245 / 229); the SE as the SD of the look's
own paired role-block bootstrap (B = 10,000, seed 0, recorded); the maximum over EVERY O41 Q1 claim comparator; the
confirmatory threshold per target (5.0 / 3.5, inclusive); the refusals (bundle, D3, Atlas, second run, code pin,
modes, scratch, cell rows); the control-row-first order, the 0444 write-once record and the registry rows.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sentinel.core import paths  # noqa: E402
from sentinel.models.orbit_v2 import claims as CL  # noqa: E402
from sentinel.models.orbit_v3 import claims_l as CLL  # noqa: E402
from sentinel.models.orbit_v3 import cmp_bundle_l as BL  # noqa: E402

SCRIPT = REPO / "scripts" / "adhoc" / "orbit" / "orbit_r3_m2l_power.py"
Z0_9875 = 2.241402727604947          # scipy.stats.norm.ppf(0.9875), checked below
Z0_80 = 0.8416                       # §6.5 writes 0.8416
O44_SHA = "bd4d90b099c0883c1697a97b9754a0999cc758726fe7c1b8ba9bdb39d6448ab2"      # O44's chl-a gbm_hist bag


REAL_REGISTRY = Path(paths.REGISTRY_PATH)                     # captured before any test redirects it
REAL_OUT_DIR = Path(paths.RUNS_ROOT) / "orbit" / "v3" / "m2l_power"


@pytest.fixture(scope="module")
def M():
    spec = importlib.util.spec_from_file_location("_m2l_power_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _real_state():
    st = REAL_REGISTRY.stat() if REAL_REGISTRY.exists() else None
    return {"registry_size": st.st_size if st else None, "out_dir": REAL_OUT_DIR.exists()}


@pytest.fixture(autouse=True)
def _isolate(M, monkeypatch, tmp_path):
    """Every test, and every mutant of the script, sees only tmp paths: RUNS_ROOT, the registry (so log_result and
    read_registry default there), and each import-time path constant of the script. After the test, the real
    registry holds no new row of this experiment and the real output folder does not exist."""
    before = _real_state()
    runs, reg = tmp_path / "_runs", tmp_path / "_registry.jsonl"
    monkeypatch.setattr(paths, "RUNS_ROOT", runs)
    monkeypatch.setattr(paths, "REGISTRY_PATH", reg)
    monkeypatch.setattr(M, "OUT_DIR", runs / "orbit" / "v3" / "m2l_power")
    monkeypatch.setattr(M, "OUT_FILE", runs / "orbit" / "v3" / "m2l_power" / M.OUT_NAME)
    monkeypatch.setattr(M, "BUNDLE_DIR", runs / "orbit" / "v3" / "comparators_L")
    monkeypatch.setattr(M, "D3_ROOT", runs / "orbit" / "v3" / "d3rf")
    monkeypatch.setattr(M, "ATLAS_ROOT", runs / "orbit" / "v3" / "atlas")
    yield {"runs": runs, "registry": reg}
    after = _real_state()
    assert not after["out_dir"], f"a test wrote {REAL_OUT_DIR}"
    if before["registry_size"] is not None and after["registry_size"] != before["registry_size"]:
        with REAL_REGISTRY.open("rb") as fh:                     # other workstreams may append meanwhile
            fh.seek(before["registry_size"])
            new = fh.read().decode("utf-8", "replace")
        assert "m2l_binding_mde" not in new, "a test registered a row in the real registry"


def test_isolation_is_in_force(M, tmp_path):
    assert Path(paths.RUNS_ROOT).is_relative_to(tmp_path) and Path(paths.REGISTRY_PATH).is_relative_to(tmp_path)
    for name in ("OUT_DIR", "OUT_FILE", "BUNDLE_DIR", "D3_ROOT", "ATLAS_ROOT"):
        assert Path(getattr(M, name)).is_relative_to(tmp_path), name
    assert M.d3_path("chla", "hanly").is_relative_to(tmp_path)


def _data(n=300, nb=30, seed=1, noise=None):
    """Synthetic log10 labels, an arm and every chl-a / Secchi claim comparator."""
    rng = np.random.default_rng(seed)
    blocks = np.array([f"b{i:03d}" for i in rng.integers(0, nb, n)])
    y = rng.normal(size=n)
    arm = y + rng.normal(scale=0.2, size=n)
    names = sorted(set(CLL.CLAIM_COMPARATORS["chla"]) | set(CLL.CLAIM_COMPARATORS["secchi"]))
    noise = noise or {}
    comps = {c: y + rng.normal(scale=noise.get(c, 0.3), size=n) for c in names}
    return y, arm, comps, blocks


def _comps(t, comps):
    return {c: comps[c] for c in CLL.CLAIM_COMPARATORS[t]}


def _independent_draws(y, pa, pb, groups, n_boot, seed):
    """A re-implementation of the role-block cluster bootstrap of MdSA(a) − MdSA(b) (not the script's code)."""
    _, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(inv.max() + 1)]
    rs = np.random.default_rng(seed)
    ea, eb = np.abs(pa - y) * np.log(10), np.abs(pb - y) * np.log(10)
    out = np.empty(n_boot)
    for k in range(n_boot):
        ix = np.concatenate([members[g] for g in rs.integers(0, len(members), len(members))])
        out[k] = 100 * (np.exp(np.median(ea[ix])) - 1) - 100 * (np.exp(np.median(eb[ix])) - 1)
    return out


# ------------------------------------------------------------------------------------------------ constants
def test_ruling_constants(M):
    from scipy.stats import norm

    assert M.N_BOOT == 10_000 and M.SEED == 0                       # O41 Q5 (b)
    assert CLL.N_BOOT == 10_000 and CLL.SEED == 0
    assert math.isclose(CLL.Z_ALPHA, float(norm.ppf(0.9875)), rel_tol=0, abs_tol=1e-12)
    assert math.isclose(CLL.Z_ALPHA, Z0_9875, rel_tol=0, abs_tol=1e-15)
    assert CLL.Z_POWER == Z0_80
    assert dict(CLL.B_TEST) == {"chla": 245, "secchi": 229}         # O41 Q5 (c)
    assert dict(CLL.EFFECTS) == {"chla": 5.0, "secchi": 3.5}        # §6.5
    assert M.N_LABELLED == {"chla": 14_632, "secchi": 33_421}       # O41 Q5 (a)
    assert M.TARGETS == ("chla", "secchi")
    assert M.SE_DDOF == 1


def test_method_records_b_seed_and_holm(M):
    m = M.method()
    assert m["n_boot"] == 10_000 and m["seed"] == 0 and m["se_ddof"] == 1
    assert m["holm_divisor"] == 2
    assert m["b_test"] == {"chla": 245, "secchi": 229}
    assert m["committed_effects"] == {"chla": 5.0, "secchi": 3.5}
    assert m["z_alpha"] == CLL.Z_ALPHA and m["z_power"] == 0.8416


def test_claim_comparators_are_o41_q1():
    base = ["gbm_pooled", "gbm_viewA", "gbm_hist", "mdn_b_acolite", "mdn_b_hist", "r10"]
    assert sorted(CLL.CLAIM_COMPARATORS["chla"]) == sorted(base + ["hanly"])
    assert sorted(CLL.CLAIM_COMPARATORS["secchi"]) == sorted(base + ["hanly", "rubin"])


# ------------------------------------------------------------------------------------------------ the formula
@pytest.mark.parametrize("target", ["chla", "secchi"])
def test_mde_formula_per_row(M, target):
    y, arm, comps, blocks = _data(seed=3)
    rows = M.target_rows(target, y, arm, _comps(target, comps), blocks, n_boot=300)
    nv = len(np.unique(blocks))
    bt = {"chla": 245, "secchi": 229}[target]
    assert [r["comparator"] for r in rows] == list(CLL.CLAIM_COMPARATORS[target])
    for r in rows:
        assert r["n_blocks_val"] == nv and r["b_test"] == bt and r["n_rows"] == len(y)
        assert math.isclose(r["sd_block"], r["se"] * math.sqrt(nv), rel_tol=1e-12)
        want = (Z0_9875 + 0.8416) * r["se"] * math.sqrt(nv) / math.sqrt(bt)
        assert math.isclose(r["mde80"], want, rel_tol=1e-12)
        assert math.isclose(r["mde80"], CLL.mde80(r["se"], nv, bt), rel_tol=0, abs_tol=0)
        assert r["se"] > 0


def test_se_is_sd_of_the_looks_paired_bootstrap_default_b_and_seed(M):
    """Default B = 10,000 and seed 0: the SE is the ddof-1 SD of an independent re-implementation of the draws, and
    the point difference and interval are claims.paired's."""
    y, arm, comps, blocks = _data(n=120, nb=12, seed=5)
    rows = M.target_rows("chla", y, arm, _comps("chla", comps), blocks)
    for r in rows:
        assert r["n_boot"] == 10_000 and r["seed"] == 0
        d = _independent_draws(y, arm, comps[r["comparator"]], blocks, 10_000, 0)
        assert math.isclose(r["se"], float(d.std(ddof=1)), rel_tol=1e-9)
        pr = CL.paired(y, arm, comps[r["comparator"]], blocks, n_boot=10_000, seed=0)
        assert (r["val_diff"], r["ci_low"], r["ci_high"], r["p_value"]) == \
            (pr["diff"], pr["ci_low"], pr["ci_high"], pr["p_value"])
        assert math.isclose(r["val_diff"], r["mdsa_atlas"] - r["mdsa_comparator"], rel_tol=1e-12)


def test_seed_changes_the_se(M):
    y, arm, comps, blocks = _data(n=120, nb=12, seed=6)
    a = M.target_rows("chla", y, arm, _comps("chla", comps), blocks, n_boot=400)
    b = M.target_rows("chla", y, arm, _comps("chla", comps), blocks, n_boot=400, seed=1)
    assert any(x["se"] != z["se"] for x, z in zip(a, b))
    assert all(x["val_diff"] == z["val_diff"] for x, z in zip(a, b))


def test_paired_with_se_refuses_foreign_draws(M):
    y, arm, comps, blocks = _data(n=120, nb=12, seed=7)
    d_other = M.boot_draws(y, arm, {"x": comps["hanly"]}, blocks, 300, 1)["x"]
    with pytest.raises(M.PowerError, match="does not reproduce"):
        M.paired_with_se(y, arm, comps["hanly"], blocks, d_other, 300, 0)
    d_ok = M.boot_draws(y, arm, {"x": comps["hanly"]}, blocks, 300, 0)["x"]
    r = M.paired_with_se(y, arm, comps["hanly"], blocks, d_ok, 300, 0)
    assert r["se"] == float(d_ok.std(ddof=1))
    with pytest.raises(M.PowerError):
        M.paired_with_se(y, arm, comps["hanly"], blocks, d_ok[:-1], 300, 0)


def test_b_val_counts_role_blocks_not_rows(M):
    y, arm, comps, blocks = _data(n=200, nb=10, seed=8)
    rows = M.target_rows("secchi", y, arm, _comps("secchi", comps), blocks, n_boot=100)
    assert {r["n_blocks_val"] for r in rows} == {len(set(blocks))}
    assert len(set(blocks)) < len(y)


# ------------------------------------------------------------------------------------------------ max over comparators
@pytest.mark.parametrize("target,worst", [("chla", "hanly"), ("secchi", "rubin"), ("secchi", "gbm_viewA")])
def test_binding_is_max_over_every_claim_comparator(M, target, worst):
    y, arm, comps, blocks = _data(n=300, nb=30, seed=9, noise={worst: 1.5})
    rows = []
    for t in M.TARGETS:
        rows += M.target_rows(t, y, arm, _comps(t, comps), blocks, n_boot=300)
    s = M.summarise(rows)
    pt = s["per_target"][target]
    mine = [r for r in rows if r["target"] == target]
    assert pt["binding_mde80"] == max(r["mde80"] for r in mine)
    assert pt["driving_comparator"] == worst
    assert pt["comparators"] == list(CLL.CLAIM_COMPARATORS[target])
    e = s["binding_mde"][target]
    assert sorted(e["mde80"]) == sorted(CLL.CLAIM_COMPARATORS[target])
    assert CLL.binding_status({"binding_mde": s["binding_mde"]}) == s["status"]      # the look's own re-derivation


def _rows_with_mde(target, mdes: dict, nv=100):
    bt = CLL.B_TEST[target]
    k = (CLL.Z_ALPHA + CLL.Z_POWER) * math.sqrt(nv) / math.sqrt(bt)
    return [{"target": target, "comparator": c, "se": m / k, "n_blocks_val": nv, "b_test": bt,
             "mde80": CLL.mde80(m / k, nv, bt)} for c, m in mdes.items()]


def test_binding_entry_uses_the_maximum(M):
    names = CLL.CLAIM_COMPARATORS["secchi"]
    mdes = {c: 1.0 for c in names}
    mdes["rubin"] = 3.6                    # one comparator above 3.5 makes the cell descriptive
    e = M.binding_entry("secchi", _rows_with_mde("secchi", mdes))
    assert e["confirmatory"] is False
    mdes["rubin"] = 3.4
    assert M.binding_entry("secchi", _rows_with_mde("secchi", mdes))["confirmatory"] is True


def test_missing_or_extra_comparator_refused(M):
    y, arm, comps, blocks = _data(seed=10)
    c = _comps("secchi", comps)
    c.pop("rubin")
    with pytest.raises(M.PowerError, match="O41 Q1"):
        M.target_rows("secchi", y, arm, c, blocks, n_boot=50)
    c = _comps("chla", comps)
    c["rubin"] = comps["rubin"]            # Rubin is a Secchi comparator only
    with pytest.raises(M.PowerError, match="O41 Q1"):
        M.target_rows("chla", y, arm, c, blocks, n_boot=50)
    rows = _rows_with_mde("secchi", {n: 1.0 for n in CLL.CLAIM_COMPARATORS["secchi"] if n != "hanly"})
    with pytest.raises(M.PowerError):
        M.binding_entry("secchi", rows)
    rows = _rows_with_mde("secchi", {n: 1.0 for n in CLL.CLAIM_COMPARATORS["secchi"]})
    with pytest.raises(M.PowerError):
        M.binding_entry("secchi", rows + rows[:1])          # a comparator twice


def test_b_val_must_agree_across_comparators(M):
    rows = _rows_with_mde("chla", {n: 1.0 for n in CLL.CLAIM_COMPARATORS["chla"]})
    rows[0]["n_blocks_val"] = 99
    with pytest.raises(M.PowerError, match="B_val"):
        M.binding_entry("chla", rows)


# ------------------------------------------------------------------------------------------------ threshold
@pytest.mark.parametrize("target,effect", [("chla", 5.0), ("secchi", 3.5)])
def test_confirmatory_threshold_inclusive_per_target(M, target, effect):
    names = CLL.CLAIM_COMPARATORS[target]
    rows = [{"target": target, "comparator": c, "se": 0.1, "n_blocks_val": 100, "b_test": CLL.B_TEST[target],
             "mde80": 1.0} for c in names]
    rows[-1]["mde80"] = effect                                  # exactly at the effect: confirmatory (≤)
    assert M.binding_entry(target, rows)["confirmatory"] is True
    rows[-1]["mde80"] = math.nextafter(effect, 10.0)            # just above: descriptive
    assert M.binding_entry(target, rows)["confirmatory"] is False
    assert M.binding_entry(target, rows)["committed_effect"] == effect
    assert M.binding_entry(target, rows)["b_test"] == CLL.B_TEST[target]


def test_each_target_uses_its_own_effect(M):
    """4.0 is confirmatory for chl-a (5.0) and descriptive for Secchi (3.5)."""
    rows = (_rows_with_mde("chla", {c: 4.0 for c in CLL.CLAIM_COMPARATORS["chla"]})
            + _rows_with_mde("secchi", {c: 4.0 for c in CLL.CLAIM_COMPARATORS["secchi"]}))
    s = M.summarise(rows)
    assert s["per_target"]["chla"]["status"] == "confirmatory"
    assert s["per_target"]["secchi"]["status"] == "descriptive"
    assert s["binding_mde"]["chla"]["confirmatory"] is True and s["binding_mde"]["secchi"]["confirmatory"] is False
    rows = (_rows_with_mde("chla", {c: 5.2 for c in CLL.CLAIM_COMPARATORS["chla"]})
            + _rows_with_mde("secchi", {c: 3.4 for c in CLL.CLAIM_COMPARATORS["secchi"]}))
    s = M.summarise(rows)
    assert s["per_target"]["chla"]["status"] == "descriptive"
    assert s["per_target"]["secchi"]["status"] == "confirmatory"


def test_summary_is_accepted_by_the_looks_binding_status(M):
    rows = (_rows_with_mde("chla", {c: 2.0 + i for i, c in enumerate(CLL.CLAIM_COMPARATORS["chla"])})
            + _rows_with_mde("secchi", {c: 1.0 for c in CLL.CLAIM_COMPARATORS["secchi"]}))
    s = M.summarise(rows)
    assert set(s["binding_mde"]) == {"chla", "secchi"}
    for e in s["binding_mde"].values():
        assert set(e) == {"se", "n_blocks_val", "b_test", "mde80", "committed_effect", "confirmatory"}
    st = CLL.binding_status({"binding_mde": json.loads(json.dumps(s["binding_mde"]))})
    assert st["chla"]["max_mde80"] == s["per_target"]["chla"]["binding_mde80"]


# ------------------------------------------------------------------------------------------------ cell refusals
def test_nonfinite_row_refused(M):
    y, arm, comps, blocks = _data(seed=11)
    c = _comps("chla", comps)
    c["hanly"] = c["hanly"].copy()
    c["hanly"][5] = np.nan
    with pytest.raises(M.PowerError, match="labelled row"):
        M.target_rows("chla", y, arm, c, blocks, n_boot=50)
    a2 = arm.copy()
    a2[0] = np.inf
    with pytest.raises(M.PowerError, match="labelled row"):
        M.target_rows("chla", y, a2, _comps("chla", comps), blocks, n_boot=50)


def _table(n=60, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"kind": "aq", "key": [str(1000 + i) for i in range(n)], "role": "val",
                       "sensor": rng.choice(["L5", "L7", "L8", "L9"], n),
                       "block": [f"b{i % 6}" for i in range(n)]})
    y = rng.normal(size=(n, 2))
    y[::7, 0] = np.nan                     # unlabelled chl-a rows
    y[::5, 1] = np.nan
    return SimpleNamespace(df=df, y_log=y, targets=["chla", "secchi"])


def _val_for(tab, cell, rng):
    nc = int(cell.sum())
    pred = {t: {c: rng.normal(size=nc) for c in BL.COMPARATORS} for t in ("chla", "secchi")}
    return {"kind": tab.df.kind.to_numpy(str)[cell], "key": tab.df.key.to_numpy(str)[cell],
            "sensor": tab.df.sensor.to_numpy(str)[cell], "pred": pred}


def _write_d3(tmp, tab, cell, target, paper, *, scramble=None):
    y = tab.y_log[:, tab.targets.index(target)]
    lab = cell & np.isfinite(y)
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"matchup_id": tab.df.key[lab].astype(np.int64).to_numpy(),
                      "block": tab.df.block[lab].to_numpy(), "sensor": tab.df.sensor[lab].to_numpy(),
                      "target": target, "y": 10 ** y[lab],
                      "pred": 10 ** (y[lab] + rng.normal(scale=0.2, size=lab.sum()))})
    if scramble:
        scramble(d)
    d = d.sample(frac=1.0, random_state=0)                  # file order need not be the table's
    p = Path(tmp) / f"{paper}_{target}" / "k2_preds.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(p, index=False)
    from sentinel.models.orbit_v3 import d3rf as D3

    return {"path": str(p), "sha256": BL.sha256_file(p), "registry_k2_cell_mdsa": D3.mdsa(d.pred, d.y),
            "registry_n": len(d)}


def _cell_inputs(tmp, M, monkeypatch, **kw):
    tab = _table()
    cell = np.ones(len(tab.df), bool)
    cell[:4] = False                                          # not every table row is in the cell
    monkeypatch.setattr(M, "N_LABELLED", {t: int((cell & np.isfinite(tab.y_log[:, i])).sum())
                                          for i, t in enumerate(tab.targets)})
    val = _val_for(tab, cell, np.random.default_rng(2))
    d3 = {f"{p}_{t}": _write_d3(tmp, tab, cell, t, p, scramble=kw.get(f"scramble_{p}_{t}")) for t, p in M.d3_pairs()}
    arm = {t: tab.y_log[:, i] + 0.1 for i, t in enumerate(tab.targets)}
    return tab, cell, arm, val, d3


def test_assemble_cell_ok(M, tmp_path, monkeypatch):
    tab, cell, arm, val, d3 = _cell_inputs(tmp_path, M, monkeypatch)
    out = M.assemble_cell(tab, cell, arm, val, d3)
    for t in ("chla", "secchi"):
        assert sorted(out[t]["comps"]) == sorted(CLL.CLAIM_COMPARATORS[t])
        assert len(out[t]["y"]) == M.N_LABELLED[t]
        y = tab.y_log[:, tab.targets.index(t)]
        lab = cell & np.isfinite(y)
        np.testing.assert_array_equal(out[t]["y"], y[lab])
        np.testing.assert_array_equal(out[t]["blocks"], tab.df.block.to_numpy(str)[lab])
        for p in CLL.D3_COMPARATORS[t]:
            assert np.abs(out[t]["comps"][p] - y[lab]).max() < 1.5        # aligned to the table's rows
        assert d3[f"hanly_{t}"]["max_abs_label_diff_log10"] <= M.LABEL_ATOL


def test_assemble_cell_refuses_a_count_other_than_the_ruling(M, tmp_path, monkeypatch):
    tab, cell, arm, val, d3 = _cell_inputs(tmp_path, M, monkeypatch)
    monkeypatch.setattr(M, "N_LABELLED", {"chla": M.N_LABELLED["chla"] + 1, "secchi": M.N_LABELLED["secchi"]})
    with pytest.raises(M.PowerError, match="O41 Q5"):
        M.assemble_cell(tab, cell, arm, val, d3)


def test_assemble_cell_refuses_misaligned_val_preds(M, tmp_path, monkeypatch):
    tab, cell, arm, val, d3 = _cell_inputs(tmp_path, M, monkeypatch)
    val["key"] = val["key"][::-1].copy()
    with pytest.raises(M.PowerError, match="K2 cell rows"):
        M.assemble_cell(tab, cell, arm, val, d3)


def test_assemble_cell_refuses_a_test_role_row(M, tmp_path, monkeypatch):
    tab, cell, arm, val, d3 = _cell_inputs(tmp_path, M, monkeypatch)
    tab.df.loc[10, "role"] = "test"
    with pytest.raises(M.PowerError, match="validation"):
        M.assemble_cell(tab, cell, arm, val, d3)


@pytest.mark.parametrize("what,match", [
    ("drop", "not exactly"), ("block", "role block"), ("sensor", "sensor"), ("label", "labels differ"),
])
def test_d3_alignment_refusals(M, tmp_path, monkeypatch, what, match):
    def scr(d):
        if what == "drop":
            d.drop(index=d.index[0], inplace=True)
        elif what == "block":
            d.loc[d.index[0], "block"] = "zz"
        elif what == "sensor":
            d.loc[d.index[0], "sensor"] = "S2A"
        elif what == "label":
            d.loc[d.index[0], "y"] = d.loc[d.index[0], "y"] * 1.001
    tab, cell, arm, val, d3 = _cell_inputs(tmp_path, M, monkeypatch, scramble_rubin_secchi=scr)
    with pytest.raises(M.PowerError, match=match):
        M.assemble_cell(tab, cell, arm, val, d3)


def test_d3_registered_mdsa_must_be_reproduced(M, tmp_path, monkeypatch):
    tab, cell, arm, val, d3 = _cell_inputs(tmp_path, M, monkeypatch)
    d3["hanly_chla"]["registry_k2_cell_mdsa"] += 1e-9
    with pytest.raises(M.PowerError, match="registered K2 MdSA"):
        M.assemble_cell(tab, cell, arm, val, d3)


def test_d3_file_changed_after_verification(M, tmp_path, monkeypatch):
    tab, cell, arm, val, d3 = _cell_inputs(tmp_path, M, monkeypatch)
    d3["hanly_secchi"]["sha256"] = "0" * 64
    with pytest.raises(M.PowerError, match="changed"):
        M.assemble_cell(tab, cell, arm, val, d3)


# ------------------------------------------------------------------------------------------------ bundle refusals
def _bundle(d: Path, *, parity_ok=True, o44=True, r10_ok=True, n=50, o44_rule="o44_deterministic", o44_sha=None,
            reformed=True):
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    comps = {t: {c: {} for c in BL.COMPARATORS} for t in ("chla", "secchi")}
    comps["chla"]["r10"] = {"average_log10": ["mdn_b_hist", "gbm_hist"], **({"o44_reformed": True} if reformed else {})}
    man = {"format": BL.FORMAT, "comparators": comps,
           "o44": {"chla__gbm_hist": {"rule": o44_rule, "expected_sha256": o44_sha or O44_SHA}} if o44 else {}}
    (d / BL.MANIFEST).write_text(json.dumps(man))
    (d / "parity.json").write_text(json.dumps({"passed": parity_ok, "checks": {"a": True, "b": parity_ok},
                                               "mode": "dry-run"}))
    from sentinel.models.orbit_v2 import comparators as CMP

    arrs = {}
    for t in ("chla", "secchi"):
        for c in BL.COMPARATORS:
            arrs[f"{t}__{c}"] = rng.normal(size=n)
        arrs[f"{t}__r10"] = CMP.average_log10(arrs[f"{t}__mdn_b_hist"], arrs[f"{t}__gbm_hist"])
        if not r10_ok and t == "secchi":
            arrs[f"{t}__r10"] = arrs[f"{t}__r10"] + 1e-12
    np.savez_compressed(d / "val_preds.npz", kind=np.array(["aq"] * n), key=np.array([str(i) for i in range(n)]),
                        sensor=np.array(["L8"] * n), **{f"pred_{k}": v for k, v in arrs.items()})
    sums = BL.write_sha256sums(d)
    return sums, {k: BL.sha256_preds(v) for k, v in arrs.items()}, BL.sha256_file(d / "val_preds.npz")


def _vb(M, d, sums, vp, **kw):
    return M.verify_bundle_files(d, sums_sha256=sums, val_preds_sha256=vp, **kw)


def test_module_pins_are_the_o45_accepted_bundle(M):
    assert M.BUNDLE_SUMS_SHA256 == "8a817e6b97e9266de5d1fd93c37a517a99fc713aa6b080452003e7b815668601"
    assert M.VAL_PREDS_FILE_SHA256 == "f394936764ab48b36f468cbe601661a4de05249e4a6e7abb3f5cb40efe2cdebc"
    assert len(M.VAL_PREDS_SHA256) == 12
    assert M.O44_GBM_HIST_SHA256 == O44_SHA


def test_bundle_verifies(M, tmp_path):
    sums, content, vp = _bundle(tmp_path / "b")
    rec = _vb(M, tmp_path / "b", sums, vp)
    assert rec["sha256sums_sha256"] == sums and rec["val_preds_sha256"] == vp
    val = M.load_val_preds(tmp_path / "b", rec["val_preds_sha256"], content_sha256=content)
    assert sorted(val["pred"]["secchi"]) == sorted(BL.COMPARATORS)


def test_bundle_pinned_sums_refused(M, tmp_path):
    _, _, vp = _bundle(tmp_path / "b")
    with pytest.raises(M.PowerError, match="pinned"):
        _vb(M, tmp_path / "b", "0" * 64, vp)
    with pytest.raises(M.PowerError, match="pinned"):
        M.verify_bundle_files(tmp_path / "b")                           # the module's O45 pins are not this bundle


def test_bundle_pinned_val_preds_refused(M, tmp_path):
    sums, _, _ = _bundle(tmp_path / "b")
    with pytest.raises(M.PowerError, match="O45"):
        _vb(M, tmp_path / "b", sums, "0" * 64)
    with pytest.raises(M.PowerError, match="O45"):
        M.verify_bundle_files(tmp_path / "b", sums_sha256=sums)        # the module's val_preds pin


def test_bundle_tampered_file_refused(M, tmp_path):
    sums, _, vp = _bundle(tmp_path / "b")
    p = tmp_path / "b" / "parity.json"
    p.write_text(p.read_text() + " ")
    with pytest.raises(M.PowerError, match="SHA256SUMS|sha256"):
        _vb(M, tmp_path / "b", sums, vp)
    sums, _, vp = _bundle(tmp_path / "c")
    (tmp_path / "c" / "extra.txt").write_text("x")
    with pytest.raises(M.PowerError):
        _vb(M, tmp_path / "c", sums, vp)


def test_bundle_failed_parity_refused(M, tmp_path):
    sums, _, vp = _bundle(tmp_path / "b", parity_ok=False)
    with pytest.raises(M.PowerError, match="parity"):
        _vb(M, tmp_path / "b", sums, vp)


@pytest.mark.parametrize("kw", [{"o44": False}, {"o44_rule": "o41_k2_exact"}, {"o44_sha": "0" * 64},
                                {"reformed": False}])
def test_bundle_without_o44_refused(M, tmp_path, kw):
    """Each clause alone: no O44 entry; a wrong rule; a wrong bag sha256; R-10 not re-formed."""
    sums, _, vp = _bundle(tmp_path / "b", **kw)
    with pytest.raises(M.PowerError, match="O44"):
        _vb(M, tmp_path / "b", sums, vp)


def test_val_preds_content_and_r10_refused(M, tmp_path):
    sums, content, vp = _bundle(tmp_path / "b")
    rec = _vb(M, tmp_path / "b", sums, vp)
    bad = dict(content, chla__mdn_b_hist="0" * 64)
    with pytest.raises(M.PowerError, match="reviewed bundle"):
        M.load_val_preds(tmp_path / "b", rec["val_preds_sha256"], content_sha256=bad)
    with pytest.raises(M.PowerError, match="changed"):
        M.load_val_preds(tmp_path / "b", "0" * 64, content_sha256=content)
    with pytest.raises(M.PowerError, match="reviewed bundle"):
        M.load_val_preds(tmp_path / "b", rec["val_preds_sha256"])          # the module's pins are not these arrays
    sums, content, vp = _bundle(tmp_path / "c", r10_ok=False)
    rec = _vb(M, tmp_path / "c", sums, vp)
    with pytest.raises(M.PowerError, match="R-10"):
        M.load_val_preds(tmp_path / "c", rec["val_preds_sha256"], content_sha256=content)


# ------------------------------------------------------------------------------------------------ D3 / Atlas refusals
def _d3_files(root: Path):
    rows, shas = [], {}
    for t, p in [("chla", "hanly"), ("secchi", "hanly"), ("secchi", "rubin")]:
        f = root / f"{p}_{t}" / "k2_preds.parquet"
        f.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"matchup_id": [1, 2], "pred": [1.0, 2.0 + len(p)]}).to_parquet(f, index=False)
        sha = BL.sha256_file(f)
        shas[(t, p)] = sha
        model = {"hanly": "rf_after_hanly2025", "rubin": "rf_after_rubin2021"}[p]
        for metric in ("n_fit_rows", "k2_cell_mdsa"):
            rows.append({"id": f"{p}{t}{metric}", "experiment": "orbit_round3/d3_rf", "model": model, "target": t,
                         "metric": metric, "value": 40.0, "n": 2, "extra": {"preds_sha256": sha},
                         "artifacts": [str(f.parent / "k2_score.json"), str(f)]})
    return rows, shas


def test_d3_verifies(M, tmp_path):
    rows, shas = _d3_files(tmp_path)
    out = M.verify_d3_files(rows, tmp_path, expected=shas)
    assert sorted(out) == ["hanly_chla", "hanly_secchi", "rubin_secchi"]


def test_d3_refusals(M, tmp_path):
    rows, shas = _d3_files(tmp_path)
    with pytest.raises(M.PowerError, match="pinned"):
        M.verify_d3_files(rows, tmp_path)                                  # module pins != these files
    bad = [dict(r, extra={"preds_sha256": "0" * 64}) if r["metric"] == "k2_cell_mdsa" and r["model"] ==
           "rf_after_rubin2021" else r for r in rows]
    with pytest.raises(M.PowerError, match="preds_sha256"):
        M.verify_d3_files(bad, tmp_path, expected=shas)                    # registry rows disagree
    bad = [dict(r, extra={"preds_sha256": "0" * 64}) if r["model"] == "rf_after_rubin2021" else r for r in rows]
    with pytest.raises(M.PowerError, match="registry"):
        M.verify_d3_files(bad, tmp_path, expected=shas)                    # file != registry
    with pytest.raises(M.PowerError, match="registry row"):
        M.verify_d3_files([r for r in rows if r["target"] != "chla"], tmp_path, expected=shas)
    with pytest.raises(M.PowerError, match="does not name"):
        M.verify_d3_files([dict(r, artifacts=[]) for r in rows], tmp_path, expected=shas)
    with pytest.raises(M.PowerError, match="O41 Q1"):
        M.verify_d3_files(rows, tmp_path, expected={k: v for k, v in shas.items() if k[1] != "rubin"})
    (tmp_path / "hanly_chla" / "k2_preds.parquet").write_bytes(b"changed")
    with pytest.raises(M.PowerError):
        M.verify_d3_files(rows, tmp_path, expected=shas)


def test_atlas_refused_unless_k2_shas(M):
    k2 = {"extra": {"atlas_preds_sha256": {"u0i0": "a" * 64, "u0i1": "b" * 64}}}
    SEL = SimpleNamespace(atlas_preds_sha256=lambda root: {"u0i0": "a" * 64, "u0i1": "b" * 64})
    assert M.verify_atlas_files(SEL, k2, Path("/nonexistent")) == k2["extra"]["atlas_preds_sha256"]
    SEL = SimpleNamespace(atlas_preds_sha256=lambda root: {"u0i0": "a" * 64, "u0i1": "c" * 64})
    with pytest.raises(M.PowerError, match="u0i1"):
        M.verify_atlas_files(SEL, k2, Path("/nonexistent"))


def test_comparator_script_pinned(M, tmp_path):
    f = tmp_path / "x.py"
    f.write_text("X = 1\n")
    with pytest.raises(M.PowerError, match="stamped"):
        M.load_cmp_script(f)
    assert M.load_cmp_script(f, BL.sha256_file(f)).X == 1


def test_arm_is_the_3_unit_ensemble_mapped_to_table_rows(M):
    from sentinel.models.orbit_v2 import train as TR
    from sentinel.models.orbit_v2 import units as U

    rng = np.random.default_rng(4)
    n, k = 7, 3
    nets = {(u, i): (np.full((n, 2, k), 1 / k), rng.normal(size=(n, 2, k)), np.full((n, 2, k), 0.3))
            for u in TR.UNITS for i in TR.INITS}
    asm = {"arm": "atlas", "targets": ["chla", "secchi"], "row_id": np.array([str(10 + i) for i in range(n)]),
           "nets": nets, "meta": {"row_kind": "aq"}}
    df = pd.DataFrame({"kind": ["dev", "aq", "aq", "aq"], "key": ["10", "12", "99", "10"]})
    out = M.arm_predictions(asm, df)
    want = U.point_predictions(asm, levels=("arm",))["arm"][1]
    for j, t in enumerate(["chla", "secchi"]):
        assert np.isnan(out[t][0]) and np.isnan(out[t][2])              # a dev row; an unknown key
        assert out[t][1] == want[2, j] and out[t][3] == want[0, j]


# ------------------------------------------------------------------------------------------------ run control
def test_second_run_refused(M, tmp_path):
    out = tmp_path / "binding_mde.json"
    M.refuse_second_run([{"id": "x", "experiment": "orbit_round3/other"}], out)
    with pytest.raises(M.PowerError, match="computed once"):
        M.refuse_second_run([{"id": "x", "experiment": "orbit_round3/m2l_binding_mde"}], out)
    out.write_text("{}")
    with pytest.raises(M.PowerError, match="computed once"):
        M.refuse_second_run([], out)


def test_write_once_0444(M, tmp_path):
    p = tmp_path / "d" / "f.json"
    sha = M.write_once(p, b"abc")
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o444
    import hashlib

    assert sha == hashlib.sha256(b"abc").hexdigest()
    with pytest.raises(FileExistsError):
        M.write_once(p, b"abd")


def _fake_result(M):
    rows = (_rows_with_mde("chla", {c: 4.0 + 0.1 * i for i, c in enumerate(CLL.CLAIM_COMPARATORS["chla"])})
            + _rows_with_mde("secchi", {c: 3.0 for c in CLL.CLAIM_COMPARATORS["secchi"]}))
    for r in rows:
        r.update(sd_block=r["se"] * math.sqrt(r["n_blocks_val"]), val_diff=-1.0, ci_low=-2.0, ci_high=0.0,
                 p_value=0.04, mdsa_atlas=30.0, mdsa_comparator=31.0, n_rows=1000)
    return {"rows": rows, **M.summarise(rows)}


def test_plan_rows(M, tmp_path):
    rec = {**_fake_result(M), "control_row": "ctl"}
    rows = M.plan_rows(rec, tmp_path / "f.json", "s" * 64)
    assert len(rows) == 7 + 8 + 2
    per = [r for r in rows if r["metric"].startswith("binding_mde80:")]
    assert sorted((r["target"], r["metric"].split(":")[1]) for r in per) == sorted(
        (t, c) for t in ("chla", "secchi") for c in CLL.CLAIM_COMPARATORS[t])
    st = {r["target"]: r for r in rows if r["metric"] == "binding_mde80_target"}
    assert st["chla"]["value"] == rec["per_target"]["chla"]["binding_mde80"]
    assert st["chla"]["extra"]["status"] == "confirmatory" and st["secchi"]["extra"]["status"] == "confirmatory"
    assert all(r["experiment"] == "orbit_round3/m2l_binding_mde" for r in rows)
    assert all(r["extra"]["n_boot"] == 10_000 and r["extra"]["seed"] == 0 for r in rows)
    rec["rows"][0]["se"] = float("nan")
    with pytest.raises(M.PowerError, match="finite"):
        M.plan_rows(rec, tmp_path / "f.json", "s" * 64)


def test_f1_pin_set_matches_the_script():
    """Review F-1: the m2l_power SETS line of the pin writer lists exactly the script's PIN_ENTRIES."""
    import re

    src = (Path(__file__).resolve().parents[1] / "scripts/adhoc/orbit/orbit_r3_code_pin.py").read_text()
    m = re.search(r'"m2l_power": \(([^)]*)\)', src)
    assert m is not None
    got = tuple(x.strip().strip('"') for x in m.group(1).split(",") if x.strip())
    import importlib.util as _u

    spec = _u.spec_from_file_location("_pw_f1", Path(__file__).resolve().parents[1] /
                                      "scripts/adhoc/orbit/orbit_r3_m2l_power.py")
    mod = _u.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert got == mod.PIN_ENTRIES


def _stub_run(M, monkeypatch, tmp_path, calls):
    from sentinel.models.orbit_v3 import codepin as CP
    from sentinel.models.orbit_v3 import stamp as ST3

    monkeypatch.setattr(CP, "require_code_pin", lambda entries, **kw: calls.append(("pin", entries)) or {"id": "pin1"})
    monkeypatch.setattr(ST3, "require_round3_stamp", lambda what, **kw: {"stamped": True})
    monkeypatch.setattr(M, "OUT_FILE", tmp_path / "runs" / "binding_mde.json")
    monkeypatch.setattr(M, "verify_inputs", lambda bundle, reg: calls.append(("verify", str(bundle))) or
                        {"inputs": {"bundle": {"sha256sums_sha256": "f" * 64}, "d3": {"hanly_chla": {}},
                                    "atlas_preds_sha256": {"u0i0": "a" * 64}}})


def test_real_run_order_control_row_first_then_record_then_rows(M, monkeypatch, tmp_path):
    from sentinel.core.registry import read_registry

    reg = tmp_path / "registry.jsonl"
    calls = []
    _stub_run(M, monkeypatch, tmp_path, calls)

    def fake_compute(ctx):
        rows = read_registry(reg)
        assert [r["metric"] for r in rows] == ["run_started"]           # the control row precedes any read
        calls.append(("compute",))
        return _fake_result(M)
    monkeypatch.setattr(M, "compute", fake_compute)
    assert M.main(["--write", "--register"], registry_path=reg) == 0
    assert calls[0] == ("pin", ("scripts/adhoc/orbit/orbit_r3_m2l_power.py",
                                "scripts/adhoc/orbit/orbit_r3_m2l_comparators.py",
                                "scripts/adhoc/orbit/orbit_r3_atlas_selection.py"))      # review F-1
    assert [c[0] for c in calls] == ["pin", "verify", "compute"]
    rows = read_registry(reg)
    assert rows[0]["metric"] == "run_started" and rows[0]["experiment"] == "orbit_round3/m2l_binding_mde"
    assert len(rows) == 1 + 17
    out = M.OUT_FILE
    assert stat.S_IMODE(os.stat(out).st_mode) == 0o444
    rec = json.loads(out.read_text())
    assert rec["method"]["n_boot"] == 10_000 and rec["method"]["seed"] == 0
    assert rec["inputs"]["bundle"]["sha256sums_sha256"] == "f" * 64 and rec["code_pin_row"] == "pin1"
    assert rec["control_row"] == rows[0]["id"] and rec["mode"] == "write"
    assert all(r["extra"]["record_sha256"] == BL.sha256_file(out) for r in rows[1:])
    # a second run is refused, and nothing more is registered
    with pytest.raises(M.PowerError, match="computed once"):
        M.main(["--write", "--register"], registry_path=reg)
    assert len(read_registry(reg)) == 18


def test_second_run_refused_by_registry_rows_alone(M, monkeypatch, tmp_path):
    from sentinel.core.registry import log_result, read_registry

    reg = tmp_path / "registry.jsonl"
    log_result(workstream="M2-orbit", experiment="orbit_round3/m2l_binding_mde", model="atlas", metric="run_started",
               value=1.0, split="x", registry_path=reg)
    calls = []
    _stub_run(M, monkeypatch, tmp_path, calls)
    monkeypatch.setattr(M, "compute", lambda ctx: pytest.fail("compute reached"))
    with pytest.raises(M.PowerError, match="computed once"):
        M.main(["--write", "--register"], registry_path=reg)
    assert [c[0] for c in calls] == ["pin"] and len(read_registry(reg)) == 1


def test_write_refused_without_code_pin(M, monkeypatch, tmp_path):
    """P3-1: an empty registry holds no pin row; nothing is verified, read, written or registered."""
    from sentinel.models.orbit_v3 import codepin as CP

    reg = tmp_path / "registry.jsonl"
    monkeypatch.setattr(M, "OUT_FILE", tmp_path / "runs" / "binding_mde.json")
    monkeypatch.setattr(M, "verify_inputs", lambda *a: pytest.fail("inputs read before the code pin"))
    with pytest.raises(CP.CodePinError):
        M.main(["--write", "--register"], registry_path=reg)
    assert not reg.exists() and not M.OUT_FILE.exists()


@pytest.mark.parametrize("argv,match", [
    (["--write"], "--register"),
    (["--write", "--register", "--bundle", "{tmp}/x"], "neither"),
    (["--write", "--register", "--out", "{tmp}/x"], "neither"),
    (["--dry-run", "--register", "--out", "{tmp}/x"], "real run"),
    (["--dry-run"], "--out"),
])
def test_mode_refusals(M, monkeypatch, tmp_path, argv, match):
    argv = [x.format(tmp=tmp_path) for x in argv]
    calls = []
    _stub_run(M, monkeypatch, tmp_path, calls)
    monkeypatch.setattr(M, "compute", lambda ctx: pytest.fail("compute reached"))
    with pytest.raises(M.PowerError, match=match):
        M.main(argv, registry_path=tmp_path / "registry.jsonl")
    assert not (tmp_path / "registry.jsonl").exists()


def test_dry_run_scratch_only_and_no_registry(M, monkeypatch, tmp_path):
    """The refused --out is under RUNS_ROOT, which _isolate has redirected to tmp: with the guard disabled (a mutant),
    the write lands in tmp, never in the real sentinel_runs."""
    assert Path(paths.RUNS_ROOT).is_relative_to(tmp_path)
    calls = []
    _stub_run(M, monkeypatch, tmp_path, calls)
    monkeypatch.setattr(M, "compute", lambda ctx: _fake_result(M))
    with pytest.raises(M.PowerError, match="scratch"):
        M.main(["--dry-run", "--out", str(paths.RUNS_ROOT / "orbit" / "v3" / "m2l_power")],
               registry_path=tmp_path / "registry.jsonl")
    out = tmp_path / "dry"
    assert M.main(["--dry-run", "--out", str(out), "--bundle", str(tmp_path / "bundle")],
                  registry_path=tmp_path / "registry.jsonl") == 0
    rec = json.loads((out / "binding_mde.json").read_text())
    assert rec["mode"] == "dry-run" and rec["code_pin_row"] is None and "control_row" not in rec
    assert rec["method"]["n_boot"] == 10_000 and rec["method"]["seed"] == 0
    assert not (tmp_path / "registry.jsonl").exists()
    assert ("verify", str(tmp_path / "bundle")) in calls and not any(c[0] == "pin" for c in calls)
    with pytest.raises(M.PowerError, match="exists"):
        M.main(["--dry-run", "--out", str(out)], registry_path=tmp_path / "registry.jsonl")
