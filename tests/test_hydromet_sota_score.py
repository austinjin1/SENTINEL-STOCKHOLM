# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Joint validation step (M6 Step A, ``docs/preregistration/hydromet_joint_val_lead_ruling_20261112.md``): the
lead-written model set is the only source of models, prediction directories and input sets, and every refusal of the
ruling holds. Synthetic directories only — no prediction file of a real run is opened here."""

import importlib.util
import json

import pytest

from sentinel.core import paths


def _score():
    spec = importlib.util.spec_from_file_location(
        "_sota_score", paths.REPO_ROOT / "scripts" / "eval" / "sota_hydromet_score.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S = _score()


def _set_file(tmp_path, entries, name="model_set.json"):
    p = tmp_path / name
    p.write_text(json.dumps({"models": entries}, indent=1))
    return p


def _sha(p):
    from sentinel.core.registry import file_sha256

    return file_sha256(p)


def _entries(tmp_path, n=2, input_set="v1 inputs + upstream forcings"):
    out = []
    for k in range(n):
        d = tmp_path / f"run_{k}" / "predictions"
        d.mkdir(parents=True)
        out.append({"name": f"model_{k}", "prediction_dir": str(d), "input_set": input_set})
    return out


def test_model_set_round_trip(tmp_path):
    p = _set_file(tmp_path, _entries(tmp_path, 2))
    models, dirs, sha = S.load_model_set(p, _sha(p))
    assert sorted(models) == ["model_0", "model_1"] and len(dirs) == 2 and sha == _sha(p)
    assert all(m["input_set"] == "v1 inputs + upstream forcings" for m in models.values())
    # the sha is checked case-insensitively and the whitespace of a pasted value is tolerated
    S.load_model_set(p, f"  {_sha(p).upper()} ")


def test_sha256_mismatch_and_missing_file_are_refused(tmp_path):
    p = _set_file(tmp_path, _entries(tmp_path, 1))
    with pytest.raises(SystemExit, match="is not the"):
        S.load_model_set(p, "0" * 64)
    with pytest.raises(SystemExit, match="is not the"):
        S.load_model_set(p, "")
    with pytest.raises(SystemExit, match="no such file"):
        S.load_model_set(tmp_path / "absent.json", _sha(p))


def test_entry_without_an_input_set_is_a_hard_failure(tmp_path):
    e = _entries(tmp_path, 1)
    e[0]["input_set"] = "   "
    p = _set_file(tmp_path, e)
    with pytest.raises(SystemExit, match="input_set"):
        S.load_model_set(p, _sha(p))
    for key in ("name", "prediction_dir"):
        e2 = _entries(tmp_path / key, 1)
        e2[0].pop(key)
        p2 = _set_file(tmp_path, e2, name=f"ms_{key}.json")
        with pytest.raises(SystemExit, match=key):
            S.load_model_set(p2, _sha(p2))


def test_missing_named_directory_is_refused(tmp_path):
    e = _entries(tmp_path, 1)
    e.append({"name": "gone", "prediction_dir": str(tmp_path / "nowhere" / "predictions"), "input_set": "v2 US"})
    p = _set_file(tmp_path, e)
    with pytest.raises(SystemExit, match="does not exist"):
        S.load_model_set(p, _sha(p))


def test_directory_outside_the_model_set_is_refused(tmp_path):
    p = _set_file(tmp_path, _entries(tmp_path, 1))
    other = tmp_path / "unnamed" / "predictions"
    other.mkdir(parents=True)
    with pytest.raises(SystemExit, match="not named in the model set"):
        S.load_model_set(p, _sha(p), extra_dirs=[other])
    # a named directory may be passed again, in any spelling of the same path
    named = json.loads(p.read_text())["models"][0]["prediction_dir"]
    S.load_model_set(p, _sha(p), extra_dirs=[named, named + "/."])


def test_duplicate_name_and_empty_list_are_refused(tmp_path):
    e = _entries(tmp_path, 1) * 2
    p = _set_file(tmp_path, e)
    with pytest.raises(SystemExit, match="duplicate"):
        S.load_model_set(p, _sha(p))
    p2 = _set_file(tmp_path, [], name="empty.json")
    with pytest.raises(SystemExit, match="no 'models' list"):
        S.load_model_set(p2, _sha(p2))


def test_relative_directory_is_read_under_runs_root(tmp_path, monkeypatch):
    d = paths.RUNS_ROOT / "hydromet" / "sota"
    if not d.is_dir():
        pytest.skip("no runs root in this checkout")
    p = _set_file(tmp_path, [{"name": "m", "prediction_dir": "hydromet/sota", "input_set": "v1"}])
    models, dirs, _ = S.load_model_set(p, _sha(p))
    assert models["m"]["dir"] == d.resolve() and dirs == [d.resolve()]


def test_input_set_map_inherits_and_refuses_mixtures():
    models = {f"a_s{k}": {"input_set": "v1 inputs + upstream forcings", "dir": None} for k in range(3)}
    models["b_s0"] = {"input_set": "v2 US 26-channel", "dir": None}
    members = {"a": ["a_s0", "a_s1", "a_s2"]}
    iset = S.input_set_map(models, members)
    assert iset["a"] == "v1 inputs + upstream forcings"      # ensemble inherits its members' input set
    assert all(iset[n] for n in iset)                         # never a blank cell
    with pytest.raises(SystemExit, match="mixes input sets"):
        S.input_set_map(models, {"a": ["a_s0", "b_s0"]})
    with pytest.raises(SystemExit, match="outside the model set"):
        S.input_set_map(models, {"a": ["a_s0", "a_s1", "unnamed_s2"]})
    # an ensemble of models that are all outside the set is simply not scored
    assert "x" not in S.input_set_map(models, {"x": ["x_s0", "x_s1"]})


def test_explicit_entry_wins_over_inheritance():
    models = {"a_s0": {"input_set": "v1", "dir": None}, "a_s1": {"input_set": "v1", "dir": None},
              "a": {"input_set": "v1 ensemble (lead-named)", "dir": None}}
    assert S.input_set_map(models, {"a": ["a_s0", "a_s1"]})["a"] == "v1 ensemble (lead-named)"


def test_val_requires_the_model_set_on_the_command_line(monkeypatch):
    """No ``--configs`` path and no hardcoded comparator list can add a model to this step (ruling §2)."""
    import sys

    for argv in (["val"], ["val", "--configs", "C1a"], ["val", "--model-set", "x.json"]):
        monkeypatch.setattr(sys, "argv", ["sota_hydromet_score.py", *argv])
        with pytest.raises(SystemExit) as e:
            S.main()
        assert e.value.code != 0        # missing --model-set / --model-set-sha256, or an unknown option


def test_hold_file_refuses_before_anything_is_loaded():
    from sentinel.hydromet_sota import runner as SR

    if not (SR.ROOT / "HOLD_VAL_SCORING").exists():
        pytest.skip("hold file not present in this checkout")
    with pytest.raises(SystemExit, match="on hold"):
        S.refuse_if_val_hold("val scoring")
