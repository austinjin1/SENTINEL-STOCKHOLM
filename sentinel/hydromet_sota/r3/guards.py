# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Data-path guards of the M6 round-3 code (lead ruling H3, ``docs/preregistration/hydromet_round3_lead_rulings.md``).

M5's raw Environment Agency Water Quality Archive pull (``raw/uk_ea``, including ``raw/uk_ea/wq`` with EA spot water
temperature and dissolved oxygen through 2026) overlaps M6's England test block in place and time. No M6 round-3 code
may read it. Two layers:

* :func:`assert_allowed_path` / :func:`guarded_read_parquet` — every round-3 loader resolves each path it opens
  (symlinks followed) and refuses anything under a forbidden prefix before any byte is read;
* :func:`install_open_guard` — a process-wide audit hook (PEP 578) that refuses Python-level ``open`` of a forbidden
  path, as a second line for code that does not go through the loaders. (C++ readers such as pyarrow datasets do not
  raise the ``open`` audit event; that is why the first layer exists and is mandatory.)
"""

from __future__ import annotations

import sys
from pathlib import Path

from ...core import paths

# raw/uk_ea and everything built from it: processed/uk_ea_ecology holds chemistry_matched_*.parquet built from
# raw/uk_ea/wq (independent review of code-pin v2, F8)
FORBIDDEN_PREFIXES: list[Path] = [paths.RAW / "uk_ea", paths.PROCESSED / "uk_ea_ecology"]
_HOOK_INSTALLED = False
_ACTIVE = False            # the hook acts only while active (an installed audit hook can never be removed)


class ForbiddenDataPath(PermissionError):
    """A round-3 M6 path that must never be read (lead ruling H3)."""


def _resolved(p) -> Path:
    return Path(p).expanduser().resolve(strict=False)


def is_forbidden(p, prefixes=None) -> bool:
    rp = _resolved(p)
    for pre in (prefixes if prefixes is not None else FORBIDDEN_PREFIXES):
        pr = _resolved(pre)
        if rp == pr or pr in rp.parents:
            return True
    return False


def assert_allowed_path(p, prefixes=None) -> Path:
    """Return the resolved path, or raise :class:`ForbiddenDataPath` if it lies under a forbidden prefix."""
    if is_forbidden(p, prefixes):
        raise ForbiddenDataPath(f"M6 round-3 code may not read {p} (resolved {_resolved(p)}): lead ruling H3 "
                                "forbids raw/uk_ea (M5's EA Water Quality Archive pull) and what is built from it "
                                "(processed/uk_ea_ecology)")
    return _resolved(p)


def guarded_read_parquet(p, **kw):
    """``pandas.read_parquet`` after :func:`assert_allowed_path` (the only parquet reader of round-3 loaders)."""
    import pandas as pd

    assert_allowed_path(p)
    return pd.read_parquet(p, **kw)


def _hook(event, args):
    if not _ACTIVE:
        return
    if event == "open" and args and isinstance(args[0], (str, bytes, Path)):
        target = args[0].decode() if isinstance(args[0], bytes) else args[0]
        try:
            bad = is_forbidden(target)
        except Exception:      # noqa: BLE001 — never break unrelated opens on a path that cannot be resolved
            return
        if bad:
            raise ForbiddenDataPath(f"open({target!r}) refused by the M6 round-3 guard (lead ruling H3)")


def install_open_guard(activate: bool = True) -> None:
    """Install the process-wide audit hook once (audit hooks cannot be removed; it reads FORBIDDEN_PREFIXES and
    ``_ACTIVE`` at every call). Round-3 entry points call it with the default ``activate=True``."""
    global _HOOK_INSTALLED, _ACTIVE
    if not _HOOK_INSTALLED:
        sys.addaudithook(_hook)
        _HOOK_INSTALLED = True
    if activate:
        _ACTIVE = True
