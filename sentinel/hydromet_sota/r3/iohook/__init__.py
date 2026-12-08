# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Reading the interpreter-start I/O hook's log (``sitecustomize.py`` in this directory; re-review of v3, R-B)."""

from __future__ import annotations

import os
from pathlib import Path

HOOK_DIR = Path(__file__).resolve().parent


def hook_env(log_path, base: dict | None = None) -> dict:
    """Environment for a child process whose every Python-level open / listdir / scandir is logged."""
    env = dict(os.environ if base is None else base)
    env["PYTHONPATH"] = os.pathsep.join([str(HOOK_DIR)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env["SENTINEL_IOHOOK_LOG"] = str(log_path)
    return env


def read_log(path) -> list:
    out = []
    for line in Path(path).read_text(errors="replace").splitlines():
        ev, _, p = line.partition("\t")
        if p:
            out.append((ev, p))
    return out


def violations(entries, is_forbidden) -> list:
    """The logged (event, path) pairs whose path ``is_forbidden`` (a callable, e.g. ``r3.guards.is_forbidden``)."""
    return sorted({(e, p) for e, p in entries if is_forbidden(p)})


class HookNotLive(SystemExit):
    """The audited process did not run the pinned hook, or a canary was not seen (lead ruling D3-5 (b))."""


def check_identity(info: dict, pinned_file) -> None:
    """Refuse unless the probe's ``sitecustomize`` is the pinned hook file and its audit hook is registered (a run
    under ``-I`` or ``-E`` skips ``PYTHONPATH`` and fails here)."""
    got = info.get("sitecustomize_file")
    want = os.path.realpath(str(pinned_file))
    if not got or os.path.realpath(got) != want:
        raise HookNotLive(f"the audited process loaded sitecustomize {got!r}, not the pinned hook {want}")
    if not info.get("hook_installed"):
        raise HookNotLive("the pinned sitecustomize loaded but its audit hook is not registered")


def check_canaries(hook_entries, traced_paths, py_canary, cpp_canary) -> None:
    """Refuse unless the Python-level canary is in the hook log and the pyarrow (C++) canary is in the syscall trace."""
    py = os.path.realpath(str(py_canary))
    if not any(os.path.realpath(p) == py for _, p in hook_entries):
        raise HookNotLive(f"the Python canary {py} is not in the hook log: the hook did not see an open")
    cpp = os.path.realpath(str(cpp_canary))
    if not any(os.path.realpath(p) == cpp for p in traced_paths):
        raise HookNotLive(f"the pyarrow canary {cpp} is not in the syscall trace: C++ reads are not traced")
