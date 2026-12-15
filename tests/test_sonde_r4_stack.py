# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M1 round 4 (development): the code-pin checks, and the R4-A stack's pieces.
- The stack's CRPS is the S-1 scorer's (evaluate.score_rows) exactly.
- Weights recover a known best member and use only the rows given.
- The weight rows and the scored rows must not share a site.
- A changed pinned file, an unpinned script or an unregistered entry is refused."""

import json

import numpy as np
import pytest

from sentinel.models.sonde.evaluate import score_rows
from sentinel.models.sonde_r4 import pins as P
from sentinel.models.sonde_r4 import stack as ST


def _data(n=400, seed=0):
    r = np.random.default_rng(seed)
    y = r.normal(15, 3, n)
    lev = np.linspace(-1.6, 1.6, 19)
    good = y[:, None] + lev[None, :] * 0.5 + r.normal(0, 0.2, (n, 1))
    bad = y[:, None] + 2.0 + lev[None, :] * 2.0
    sites = np.repeat(np.arange(n // 20).astype(str), 20)
    return y, good, bad, sites


def test_crps_is_the_s1_scorer():
    y, good, _, sites = _data()
    ours = ST.crps_rows("temp_c_mean", good, y)
    ref = score_rows("temp_c_mean", good, y, sites, np.zeros(y.size, "datetime64[D]"), 6, "x")["crps"].to_numpy()
    assert np.array_equal(ours, ref.astype("float32"))


def test_weights_recover_the_best_member_on_the_given_rows_only():
    y, good, bad, sites = _data()
    fit = ST.fit_weights("temp_c_mean", [bad, good], y, sites, step=0.1)
    assert fit["weights"] == [0.0, 1.0] and fit["n_rows"] == y.size
    fit2 = ST.fit_weights("temp_c_mean", [good, bad], y, sites, step=0.1)
    assert fit2["weights"] == [1.0, 0.0]
    assert np.allclose(ST.simplex_grid(3, 0.5).sum(1), 1.0) and len(ST.simplex_grid(3, 0.05)) == 231


def test_weight_rows_and_scored_rows_are_disjoint_by_site():
    ST.disjoint_sites(np.array(["a", "b"]), np.array(["c", "d"]))
    with pytest.raises(SystemExit, match="both the weight rows and the scored rows"):
        ST.disjoint_sites(np.array(["a", "b"]), np.array(["b", "c"]))


def test_skill_table_against_each_reference():
    y, good, bad, sites = _data()
    t = ST.skill_table("temp_c_mean", good, {"bad": bad, "same": good}, y, sites)
    assert t["bad"]["median_site_skill"] > 0.5 and t["same"]["median_site_skill"] == 0.0


def test_pins_refuse_changes_unpinned_scripts_and_unregistered_entries(tmp_path, monkeypatch):
    code = tmp_path / "repo"
    code.mkdir()
    f = code / "s.py"
    f.write_text("x = 1\n")
    monkeypatch.setattr(P, "resolve", lambda key: code / key)
    entry = tmp_path / "sonde_round4_code_pins_v1.json"
    entry.write_text(json.dumps({"entry": entry.name, "pins": {"s.py": {"kind": "file", "sha256": P.sha256(f)}}}))
    reg = tmp_path / "registry.jsonl"
    reg.write_text("")
    with pytest.raises(SystemExit, match="no registry row"):
        P.verify_entry(entry, registry_path=reg)
    reg.write_text(json.dumps({"id": "R1", "experiment": P.EXPERIMENT,
                               "extra": {"pre_review": True, "entry_sha256": P.sha256(entry)}}) + "\n")
    assert P.verify_entry(entry, must_pin=("s.py",), registry_path=reg)[2] == "R1"
    with pytest.raises(SystemExit, match="does not pin"):
        P.verify_entry(entry, must_pin=("other.py",), registry_path=reg)
    f.write_text("x = 2\n")
    with pytest.raises(SystemExit, match="changed"):
        P.verify_entry(entry, registry_path=reg)
