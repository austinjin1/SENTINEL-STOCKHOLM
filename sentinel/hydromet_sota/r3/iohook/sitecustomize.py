# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Interpreter-start I/O audit hook for M6 round 3 (re-review of code-pin v3, R-B; lead ruling H3).

Put this directory first on ``PYTHONPATH`` and set ``SENTINEL_IOHOOK_LOG=<file>``: at interpreter start Python imports
this ``sitecustomize``, which installs ``sys.addaudithook`` on the ``open``, ``os.listdir`` and ``os.scandir`` events
(PEP 578) and, at exit, writes one line per event — ``<event>\\t<absolute path>`` — to the log. Self-contained on
purpose: it imports nothing from ``sentinel``, so the hook is in place before any project code runs. Readers that open
files in C or C++ without a Python ``open`` (pyarrow's parquet reader) raise no event; the audit script therefore also
keeps a syscall trace beside this hook.
"""

import atexit
import os
import sys

_LOG = os.environ.get("SENTINEL_IOHOOK_LOG")
_EVENTS = ("open", "os.listdir", "os.scandir")
_SEEN = []
_HOOK_INSTALLED = False          # True once the hook is registered (lead ruling D3-5 (b): the audit checks it)

if _LOG:
    def _hook(event, args):
        if event in _EVENTS and args:
            p = args[0]
            if isinstance(p, int):
                return
            try:
                p = os.fsdecode(p) if isinstance(p, (bytes, os.PathLike)) else str(p)
                _SEEN.append((event, os.path.abspath(p)))
            except Exception:
                pass

    def _dump():
        try:
            with open(_LOG, "a") as fh:
                for e, p in _SEEN:
                    fh.write(f"{e}\t{p}\n")
        except Exception:
            pass

    sys.addaudithook(_hook)
    _HOOK_INSTALLED = True
    atexit.register(_dump)
