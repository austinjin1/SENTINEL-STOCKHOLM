# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The interpreter-start I/O audit hook (re-review of code-pin v3, R-B) and the audit's liveness refusals (lead ruling
D3-5 (b)): the pinned hook must be the one loaded and registered, and both canaries must be seen."""

import json
import subprocess
import sys

import pytest

from sentinel.hydromet_sota.r3 import guards as G
from sentinel.hydromet_sota.r3 import iohook as H

PINNED = H.HOOK_DIR / "sitecustomize.py"
IDENTITY = ("import json, os, sys\ntry:\n    import sitecustomize as SC\n    f = os.path.realpath(SC.__file__)\n"
            "    inst = bool(getattr(SC, '_HOOK_INSTALLED', False))\nexcept ImportError:\n    f, inst = None, False\n"
            "print(json.dumps({'sitecustomize_file': f, 'hook_installed': inst}))\n")


def _identity(tmp_path, *flags):
    probe = tmp_path / "ident.py"
    probe.write_text(IDENTITY)
    out = subprocess.run([sys.executable, "-B", *flags, str(probe)], check=True, capture_output=True, text=True,
                         env=H.hook_env(tmp_path / "hook.log"), cwd=str(tmp_path))
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_hook_logs_open_and_listdir_in_a_fresh_interpreter(tmp_path):
    target = tmp_path / "data" / "x.parquet"
    target.parent.mkdir()
    target.write_bytes(b"0")
    probe = tmp_path / "probe.py"
    probe.write_text(f"import os\nopen({str(target)!r}, 'rb').read()\nos.listdir({str(target.parent)!r})\n")
    log = tmp_path / "hook.log"
    subprocess.run([sys.executable, "-B", str(probe)], check=True, env=H.hook_env(log), cwd=str(tmp_path))
    ent = H.read_log(log)
    assert ("open", str(target)) in ent and ("os.listdir", str(target.parent)) in ent


def test_violations_flag_the_forbidden_prefixes():
    ent = [("open", str(G.paths.RAW / "uk_ea" / "wq" / "readings_2024.csv")),
           ("os.listdir", str(G.paths.PROCESSED / "uk_ea_ecology")),
           ("open", str(G.paths.PROCESSED / "hydromet_r3_pool" / "locations.parquet"))]
    bad = H.violations(ent, G.is_forbidden)
    assert len(bad) == 2 and all("uk_ea" in p for _, p in bad)


def test_identity_passes_for_the_pinned_hook(tmp_path):
    H.check_identity(_identity(tmp_path), PINNED)


@pytest.mark.parametrize("flag", ["-I", "-E"])
def test_identity_refuses_a_run_that_skips_pythonpath(tmp_path, flag):
    with pytest.raises(H.HookNotLive, match="not the pinned hook"):
        H.check_identity(_identity(tmp_path, flag), PINNED)


def test_identity_refuses_an_unregistered_hook():
    with pytest.raises(H.HookNotLive, match="not registered"):
        H.check_identity({"sitecustomize_file": str(PINNED), "hook_installed": False}, PINNED)


def test_canaries_refuse_when_either_is_missing(tmp_path):
    py, cpp = tmp_path / "canary.txt", tmp_path / "canary.parquet"
    hook_ok, trace_ok = [("open", str(py))], [str(cpp)]
    H.check_canaries(hook_ok, trace_ok, py, cpp)
    with pytest.raises(H.HookNotLive, match="Python canary"):
        H.check_canaries([], trace_ok, py, cpp)
    with pytest.raises(H.HookNotLive, match="pyarrow canary"):
        H.check_canaries(hook_ok, [], py, cpp)
