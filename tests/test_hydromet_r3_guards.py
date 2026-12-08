# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Lead ruling H3 (``docs/preregistration/hydromet_round3_lead_rulings.md``): round-3 M6 loaders refuse
``raw/uk_ea`` (M5's EA Water Quality Archive pull). No real file under ``raw/uk_ea`` is opened by these tests."""

import os

import pytest

from sentinel.core import paths
from sentinel.hydromet_sota.r3 import guards as G


def test_the_real_archive_path_is_refused_before_any_read():
    for p in (paths.RAW / "uk_ea" / "wq" / "observations" / "year=2024" / "c25_0000.parquet",
              paths.RAW / "uk_ea" / "wq", paths.RAW / "uk_ea"):
        assert G.is_forbidden(p)
        with pytest.raises(G.ForbiddenDataPath):
            G.assert_allowed_path(p)
        with pytest.raises(G.ForbiddenDataPath):
            G.guarded_read_parquet(p)


def test_dotdot_and_symlinks_into_the_archive_are_refused(tmp_path):
    sneaky = paths.RAW / "openmeteo_ea" / ".." / "uk_ea" / "wq" / "x.parquet"
    assert G.is_forbidden(sneaky)
    link = tmp_path / "innocent.parquet"
    os.symlink(paths.RAW / "uk_ea" / "wq" / "determinands.csv", link)
    with pytest.raises(G.ForbiddenDataPath):
        G.assert_allowed_path(link)


def test_m6_paths_are_allowed():
    for p in (paths.PROCESSED / "ea_wq_sonde" / "stations.parquet", paths.RAW / "ea_hydrology",
              paths.RAW / "uk_ea_other_name" / "x"):
        assert not G.is_forbidden(p)
        G.assert_allowed_path(p)


def test_the_open_audit_hook_refuses_python_level_opens(tmp_path, monkeypatch):
    fake = tmp_path / "uk_ea_fake"
    fake.mkdir()
    (fake / "a.csv").write_text("x\n1\n")
    G.install_open_guard(activate=False)            # installed but inactive outside this test
    monkeypatch.setattr(G, "_ACTIVE", True)          # restored to its previous value at teardown
    monkeypatch.setattr(G, "FORBIDDEN_PREFIXES", [fake])
    with pytest.raises(G.ForbiddenDataPath):
        open(fake / "a.csv").read()
    ok = tmp_path / "ok.csv"
    ok.write_text("fine")
    assert open(ok).read() == "fine"


def test_uk_ea_ecology_built_from_the_archive_is_refused():
    """Review of code-pin v2, F8: processed/uk_ea_ecology (built from raw/uk_ea/wq) is refused like raw/uk_ea."""
    from sentinel.core import paths
    from sentinel.hydromet_sota.r3 import guards as G

    p = paths.PROCESSED / "uk_ea_ecology" / "chemistry_matched_2020.parquet"
    assert G.is_forbidden(p)
    with pytest.raises(G.ForbiddenDataPath):
        G.assert_allowed_path(p)
    assert not G.is_forbidden(paths.PROCESSED / "hydromet_r3_pool" / "locations.parquet")
