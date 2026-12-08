# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""E2 (lead ruling round 3 part 2, 2026-12-07): the v1 scoring-code hash covers the look's full runtime import
closure. These tests fail if a new import ever takes the look outside the frozen set."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sentinel.models.orbit import guard  # noqa: E402


def _closure_tool():
    import importlib.util

    spec = importlib.util.spec_from_file_location("orbit_look_closure_t", REPO / "scripts/eval/orbit_look_closure.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_named_shared_files_are_in_the_frozen_set():
    frozen = set(guard.frozen_files())
    for f in ("sentinel/data/matchups.py", "sentinel/core/paths.py", "sentinel/core/registry.py",
              "sentinel/models/sonde/guard.py"):
        assert f in frozen, f


def test_static_closure_is_frozen_and_includes_function_level_imports():
    tool = _closure_tool()
    static = tool.static_closure()
    assert "scripts/eval/orbit_test.py" in static
    assert "sentinel/events/orbit.py" in static           # imported only inside score_sealed
    assert "sentinel/models/orbit/track_u.py" in static   # imported only inside main for M2U/test
    missing = sorted(set(static) - set(guard.frozen_files()))
    assert not missing, missing


def test_runtime_closure_is_frozen():
    """A fresh interpreter imports the scorer and every statically found module; nothing it loads is unhashed."""
    out = subprocess.run([sys.executable, "-B", str(REPO / "scripts/eval/orbit_look_closure.py"), "--runtime"],
                         capture_output=True, text=True, cwd=str(REPO), timeout=600)
    rep = json.loads(out.stdout)
    assert out.returncode == 0, rep["missing_from_frozen_set"]
    assert rep["runtime"] and not rep["missing_from_frozen_set"]
    assert set(rep["runtime"]) <= set(guard.frozen_files())


def test_the_hash_moves_when_a_closure_file_changes(tmp_path):
    """Mutant: an edit to a shared closure file (the W6 loader, the registry) must change the scoring-code hash."""
    for rel in guard.frozen_files():
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, dst)
    h0 = guard.scoring_code_sha256(tmp_path)
    assert h0 == guard.scoring_code_sha256(REPO)
    for rel in ("sentinel/data/matchups.py", "sentinel/core/registry.py", "sentinel/models/sonde/guard.py"):
        f = tmp_path / rel
        keep = f.read_bytes()
        f.write_bytes(keep + b"\n# mutant\n")
        assert guard.scoring_code_sha256(tmp_path) != h0, rel
        f.write_bytes(keep)
    assert guard.scoring_code_sha256(tmp_path) == h0
