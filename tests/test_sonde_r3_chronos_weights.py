# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Entry 21 (entry-20 re-check, low note 1): the Chronos-2 weights are pinned as data. Every per-site Chronos file
written under 1856406ea41a stays accepted.
- The code-pin script's DATA pins refs/main, config.json and model.safetensors of the project HF cache's
  amazon/chronos-2 snapshot.
- That snapshot is the only one, and refs/main names it, so it is the one `load_pipeline` (local files only) reads.
- The weights are not a Chronos-relevant pin, so a code-pin row without them still passes `chronos_rows_ok`.
The first test fails on entry 20's code."""

import importlib.util
import sys
from pathlib import Path

from sentinel.models.sonde import chronos as SC
from sentinel.models.sonde_r3 import guard as G
from test_sonde_r3_chronos_sites import _driver

REPO = Path(__file__).resolve().parents[1]


def _codepin():
    spec = importlib.util.spec_from_file_location("sonde_r3_codepin", REPO / "scripts" / "data" / "sonde_r3_codepin.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["sonde_r3_codepin"] = m
    spec.loader.exec_module(m)
    return m


def test_the_chronos2_weights_are_pinned_and_are_what_load_pipeline_reads():
    cp = _codepin()
    hub = SC.HF_CACHE / "hub" / "models--amazon--chronos-2"
    snaps = sorted(p.name for p in (hub / "snapshots").iterdir())
    assert snaps == [cp.CHRONOS2_REV] and (hub / "refs" / "main").read_text().strip() == cp.CHRONOS2_REV
    pinned = {Path(p) for p in cp.DATA.values()}
    for f in (hub / "refs" / "main", hub / "snapshots" / cp.CHRONOS2_REV / "config.json",
              hub / "snapshots" / cp.CHRONOS2_REV / "model.safetensors"):
        assert f in pinned and f.exists()


def test_rows_without_the_weights_pin_still_pass(monkeypatch):
    m = _driver()
    cp = _codepin()
    assert not {str(p) for p in cp.DATA.values() if "chronos-2" in str(p)} & set(m.CHRONOS_VERIFY_PINS)
    code = {k: "c" for k in m.CHRONOS_CODE_PINS}
    deps = {k: "d" for k in m.CHRONOS_DEP_PINS}
    ver = {k: {"kind": "file", "sha256": "v"} for k in m.CHRONOS_VERIFY_PINS}
    weights = {str(p): {"kind": "file", "sha256": "w"} for p in cp.DATA.values() if "chronos-2" in str(p)}
    rows = [{"id": "NEW", "extra": {"code_sha256": code, "deps_sha256": deps, "verify": {**ver, **weights}}},
            {"id": "OLD", "extra": {"code_sha256": code, "deps_sha256": deps, "verify": ver}}]
    monkeypatch.setattr(G, "_codepin_rows", lambda registry_path=None: rows)
    assert m.chronos_rows_ok({"codepin_row": "NEW"})("OLD") == (True, "")
