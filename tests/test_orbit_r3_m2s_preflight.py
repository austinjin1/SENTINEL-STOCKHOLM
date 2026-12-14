# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Refusals of the M2S pre-flight (read-only; no freeze, no look). Synthetic only."""

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("m2s_pf", REPO / "scripts/adhoc/orbit/orbit_r3_m2s_preflight.py")
PF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PF)


def test_refuses_another_head(monkeypatch):
    monkeypatch.setattr(PF, "sh", lambda *c: "abcdef1234567")
    with pytest.raises(PF.Refused, match="HEAD"):
        PF.preflight("1234567", "0" * 64, log=lambda *a: None)
    with pytest.raises(PF.Refused, match="HEAD"):
        PF.preflight("abc", "0" * 64, log=lambda *a: None)              # too short to name a commit


def test_refuses_another_freeze(monkeypatch, tmp_path):
    monkeypatch.setattr(PF, "sh", lambda *c: "abcdef1234567")
    monkeypatch.setattr(PF, "REPO", tmp_path)
    (tmp_path / "docs/preregistration").mkdir(parents=True)
    (tmp_path / PF.FREEZE).write_text("{}")
    with pytest.raises(PF.Refused, match="FREEZE sha256"):
        PF.preflight("abcdef1", "0" * 64, log=lambda *a: None)


def test_main_prints_refused_and_exits_2(monkeypatch, capsys):
    monkeypatch.setattr(PF, "sh", lambda *c: "abcdef1234567")
    assert PF.main(["--expect-head", "1234567", "--expect-freeze", "0" * 64]) == 2
    assert "REFUSED: Refused: HEAD" in capsys.readouterr().out


def test_disk_floor_is_60_gb():
    assert PF.MIN_FREE_GB == 60


# ---------------------------------------------------------------- freeze review 2026-12-14 F-2 (P1, P2, P3)
class _Stop(Exception):
    pass


def _through_artifacts(monkeypatch, tmp_path, *, env_ok=True, state=None, pins=(), o19_sha="s" * 64):
    """Every check before R-24 passes with stand-ins; the gates under test run for real."""
    monkeypatch.setattr(PF, "sh", lambda *c: "abcdef1234567" if c[:2] == ("git", "rev-parse") else "")
    monkeypatch.setattr(PF, "REPO", tmp_path)
    (tmp_path / "docs/preregistration").mkdir(parents=True, exist_ok=True)
    (tmp_path / PF.FREEZE).write_text("{}")
    fz = PF.sha(tmp_path / PF.FREEZE)
    lock = tmp_path / PF.LOCK_FILES[0]
    lock.write_text('{"code_sha256": {}}')
    for f in PF.UNITS_FILES + (PF.O19_SCRIPT,):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("x")
    freeze = {"status": "FROZEN", "candidate_sha256": "c" * 64, "scoring_code_sha256": "d" * 64,
              "authorised": "now", "data_version": "dev_v5m", "weights_sha256": {}, "ssl_pretrain_sha256": {}}
    monkeypatch.setattr(PF.LK, "load_freeze", lambda: freeze)
    monkeypatch.setattr(PF.LK, "frozen_files", lambda: [])
    monkeypatch.setattr(PF, "load_test_s", lambda: type("TS", (), {"check_artifacts": staticmethod(
        lambda f: {"n_v1": 5, "fit_scheme": "base", "scene_flags": [1]})}))
    monkeypatch.setattr(PF.LK, "verify_data_pins", lambda f: {})

    def env(f):
        if not env_ok:
            raise PF.LK.ProtectedDataError("third-party environment changed since the freeze")
        return {}
    monkeypatch.setattr(PF.G1, "verify_environment", env)
    st = state or {"files": [], "registry_rows": 0, "wbsens_rows": 0}
    monkeypatch.setattr(PF, "look_state", lambda v: {"dir": "x", **st})
    monkeypatch.setattr(PF, "v1_state", lambda look, v: {"look": look, "files": 3, "registry_rows": 9, "finished": True})
    monkeypatch.setattr(PF, "registry", lambda m: list(pins))
    monkeypatch.setattr(PF, "free_gb", lambda p: 100.0)
    return fz, PF.sha(tmp_path / PF.O19_SCRIPT)


def test_p3_environment_change_refuses(monkeypatch, tmp_path):
    fz, _ = _through_artifacts(monkeypatch, tmp_path, env_ok=False)
    with pytest.raises(PF.LK.ProtectedDataError, match="environment"):
        PF.preflight("abcdef1", fz, log=lambda *a: None)


@pytest.mark.parametrize("state", [{"files": ["TEST_LOOK.json"], "registry_rows": 0, "wbsens_rows": 0},
                                   {"files": [], "registry_rows": 1, "wbsens_rows": 0},
                                   {"files": [], "registry_rows": 0, "wbsens_rows": 2}])
def test_p1_r24_refuses_a_used_look(monkeypatch, tmp_path, state):
    fz, _ = _through_artifacts(monkeypatch, tmp_path, state=state)
    with pytest.raises(PF.Refused, match="look was used"):
        PF.preflight("abcdef1", fz, log=lambda *a: None)


def test_p1_r24_refuses_a_v1_look_in_progress(monkeypatch, tmp_path):
    fz, _ = _through_artifacts(monkeypatch, tmp_path)
    monkeypatch.setattr(PF, "v1_state", lambda look, v: {"look": look, "files": 2, "registry_rows": 1, "finished": False})
    with pytest.raises(PF.Refused, match="in progress"):
        PF.preflight("abcdef1", fz, log=lambda *a: None)


def test_p2_o19_pin_must_carry_the_current_script_sha(monkeypatch, tmp_path):
    fz, o19 = _through_artifacts(monkeypatch, tmp_path, pins=[{"experiment": PF.O19_PIN, "id": "p1",
                                                                "timestamp": "t", "extra": {"sha256": "0" * 64}}])
    with pytest.raises(PF.Refused, match="no pin row"):
        PF.preflight("abcdef1", fz, log=lambda *a: None)
    fz, o19 = _through_artifacts(monkeypatch, tmp_path, pins=[{"experiment": PF.O19_PIN, "id": "p1",
                                                                "timestamp": "t", "extra": {"sha256": o19}}])
    res = PF.preflight("abcdef1", fz, log=lambda *a: None)
    assert res["o19_pin"] == "p1" and res["free_gb"] == 100.0


def test_disk_below_60_gb_refuses(monkeypatch, tmp_path):
    fz, o19 = _through_artifacts(monkeypatch, tmp_path, pins=[{"experiment": PF.O19_PIN, "id": "p1",
                                                                "timestamp": "t", "extra": {"sha256": "s"}}])
    monkeypatch.setattr(PF, "registry", lambda m: [{"experiment": PF.O19_PIN, "id": "p1", "timestamp": "t",
                                                     "extra": {"sha256": o19}}])
    monkeypatch.setattr(PF, "free_gb", lambda p: 59.9)
    with pytest.raises(PF.Refused, match="R-25"):
        PF.preflight("abcdef1", fz, log=lambda *a: None)
