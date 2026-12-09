# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""A real run of ``scripts/train/orbitv2_arm.py`` checks the P3-1 code pin before any data is read (base-block verify
2026-12-08, R-1): a pinned file changed after the pin refuses the run. Stubbed configuration, registry and GPU step;
nothing here reads data, trains or writes the registry."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


class DataStep(Exception):
    """Raised by the stubbed GPU step: the run got past every gate, to where data would be read."""


def _arm_script():
    spec = importlib.util.spec_from_file_location("orbitv2_arm_t", REPO / "scripts" / "train" / "orbitv2_arm.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def real_run(tmp_path, monkeypatch):
    """The arm script with its configuration, stamp and GPU step stubbed; the code-pin check is the real one, reading
    a stubbed registry and a stubbed current pin map."""
    from sentinel.core import paths as P_
    from sentinel.core import registry as REG
    from sentinel.models.orbit_v3 import codepin as CP

    mod = _arm_script()
    monkeypatch.setattr(P_, "RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(mod.ARM, "resolve_config", lambda f, smoke=False, smoke_base=None: {
        "arm": "a0", "arm_file": str(f), "budget_minutes": 105.0})
    monkeypatch.setattr(mod.ST, "require_stamp", lambda what: {"row_id": "s"})
    reached = []

    def gpu_step(name, *a, **k):
        reached.append(name)
        raise DataStep(name)

    monkeypatch.setattr(mod.PL, "setup_gpu", gpu_step)
    pinned = {"sentinel/models/orbit_v2/train.py": "a" * 64, "configs/orbit_v2/a0.yaml": "b" * 64}
    monkeypatch.setattr(REG, "read_registry", lambda path=None: [
        {"id": "pin1", "experiment": CP.EXPERIMENT, "extra": {"pre_review": True, "sha256": dict(pinned)}}])
    return mod, CP, pinned, reached, monkeypatch


def test_a_pinned_file_changed_after_the_pin_refuses_the_run_before_any_data(real_run):
    mod, CP, pinned, reached, monkeypatch = real_run
    monkeypatch.setattr(CP, "pin_map", lambda entries: {**pinned, "sentinel/models/orbit_v2/train.py": "c" * 64})
    with pytest.raises(CP.CodePinError, match="train.py"):
        mod.main(["--config", "configs/orbit_v2/a0.yaml", "--unit", "0", "--init", "0"])
    assert reached == []                                     # refused before the GPU / data step


def test_an_unchanged_closure_passes_the_pin_and_reaches_the_data_step(real_run):
    mod, CP, pinned, reached, monkeypatch = real_run
    monkeypatch.setattr(CP, "pin_map", lambda entries: dict(pinned))
    with pytest.raises(DataStep):
        mod.main(["--config", "configs/orbit_v2/a0.yaml", "--unit", "0", "--init", "0"])
    assert reached == ["orbit_v2_a0_u0i0"]


def test_the_check_is_on_the_arm_entry(real_run):
    """The pin checked is the arm script's own closure (CP.ARM_ENTRY), not another entry's."""
    mod, CP, pinned, reached, monkeypatch = real_run
    seen = []

    def spy(entries):
        seen.append(tuple(entries))
        return dict(pinned)

    monkeypatch.setattr(CP, "pin_map", spy)
    with pytest.raises(DataStep):
        mod.main(["--config", "configs/orbit_v2/a0.yaml", "--unit", "1", "--init", "2"])
    assert seen == [CP.ARM_ENTRY]
    assert "scripts/train/orbitv2_arm.py" in CP.ARM_ENTRY
