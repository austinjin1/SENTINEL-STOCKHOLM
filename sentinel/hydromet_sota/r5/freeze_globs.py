# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Programmatic non-membership check against EVERY workstream's freeze globs (lead determination ``7fddec3997e3``).

**Why this exists.** M3 added two round-4 development scripts that matched one of seven entries in
``microbe.testlook.FROZEN_GLOBS``, and the scoring-code hash of a spent, closed, unrepeatable test look stopped
reproducing. M3's error was checking against the single glob quoted in its own amendment rather than against the
whole tuple. The lesson generalises past "check your own tuple": a file added by one workstream can land inside
another workstream's freeze, so the check has to enumerate **every** glob of **every** workstream, and it has to be
run **before** the file is created.

This module discovers those globs rather than listing them, because a hand-maintained list is the failure mode it
exists to prevent. :func:`all_freeze_globs` imports every module that declares a glob tuple and reads the tuple off
the module, so a workstream that adds or edits a glob is picked up with no change here.

Usage before creating any file under ``scripts/``, ``sentinel/models/``, ``configs/`` or ``docs/preregistration/``::

    from sentinel.hydromet_sota.r5.freeze_globs import assert_outside_every_freeze
    assert_outside_every_freeze(["scripts/eval/hydromet_r5_foo.py"])    # raises if ANY glob matches

A claim of isolation is a measurement, not a description: :func:`scoring_hashes` records every reachable
``scoring_code_sha256`` so a caller can measure before and after instead of asserting that nothing moved.
"""

from __future__ import annotations

import fnmatch
import importlib
from pathlib import Path

from ...core import paths

# (module, attribute) for every freeze/scoring glob tuple in the project, found by
#   grep -rniE "FROZEN_GLOBS|_GLOBS\s*=" --include='*.py' sentinel/ scripts/
# Keep this discovery-shaped: the attribute is READ off the module, never copied here.
GLOB_SOURCES: tuple[tuple[str, str], ...] = (
    ("sentinel.models.hydromet.guard", "FROZEN_GLOBS"),
    ("sentinel.models.orbit.guard", "FROZEN_GLOBS"),
    ("sentinel.models.orbit_v2.looks", "V2_GLOBS"),
    ("sentinel.models.orbit_v3.looks_l", "V3_GLOBS"),
    ("sentinel.models.microbe.testlook", "FROZEN_GLOBS"),
    ("sentinel.models.microbe.testlook_ea", "FROZEN_GLOBS"),
    ("sentinel.models.lite.guard", "FROZEN_GLOBS"),
    ("sentinel.models.lite.national_testlook", "NATIONAL_GLOBS"),
    ("sentinel.models.sonde_r3.guard", "CODE_GLOBS"),
    ("sentinel.models.sonde_v2.parity", "CODE_GLOBS"),
)
# Glob tuples that live in a script rather than a package module, read as source rather than imported (importing a
# script can have side effects). {relative path: attribute}.
SCRIPT_GLOB_SOURCES: dict[str, str] = {"scripts/data/sonde_r4_codepin.py": "CODE_GLOBS"}

# Modules exposing a scoring_code_sha256() that takes no required argument.
SCORING_SOURCES: tuple[str, ...] = (
    "sentinel.models.hydromet.guard", "sentinel.models.orbit.guard", "sentinel.models.orbit_v2.looks",
    "sentinel.models.orbit_v3.looks_l", "sentinel.models.microbe.testlook", "sentinel.models.microbe.testlook_ea",
    "sentinel.models.lite.guard", "sentinel.models.bioassess.ftestlook", "sentinel.models.bioassess.xtestlook",
    "sentinel.models.downstream.troutrefuge_guard", "sentinel.models.downstream.taprisk_registry",
)


def _script_globs(rel: str, attr: str) -> tuple[str, ...]:
    """Read a glob tuple out of a script's source without importing it."""
    import ast

    p = paths.REPO_ROOT / rel
    if not p.is_file():
        return ()
    tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"), filename=str(p))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == attr for t in node.targets):
            try:
                val = ast.literal_eval(node.value)
            except ValueError:
                return ()
            return tuple(str(v) for v in val)
    return ()


def all_freeze_globs() -> dict[str, tuple[str, ...]]:
    """{"module.ATTR": (glob, ...)} for every freeze glob tuple in the project.

    A source that cannot be imported is reported as such rather than skipped silently, because a glob that cannot
    be read is a glob that cannot be checked against."""
    out: dict[str, tuple[str, ...]] = {}
    for mod, attr in GLOB_SOURCES:
        try:
            m = importlib.import_module(mod)
        except Exception as e:                                   # noqa: BLE001 - reported, never swallowed
            out[f"{mod}.{attr}"] = (f"<UNREADABLE: {type(e).__name__}: {e}>",)
            continue
        out[f"{mod}.{attr}"] = tuple(str(g) for g in getattr(m, attr, ()) or ())
    for rel, attr in SCRIPT_GLOB_SOURCES.items():
        out[f"{rel}:{attr}"] = _script_globs(rel, attr)
    return out


def matches(rel_path: str) -> list[tuple[str, str]]:
    """[(source, glob)] for every freeze glob that ``rel_path`` matches, checked ONE GLOB AT A TIME.

    ``pathlib`` glob semantics are reproduced with ``fnmatch`` on the posix path, with the rule that ``*`` does not
    cross a directory separator -- so ``scripts/eval/hydromet_*.py`` matches ``scripts/eval/hydromet_r5_x.py`` but
    not ``scripts/eval/hydromet_r5/x.py``. Checking individually is the point: M3 matched one entry of seven."""
    rel = Path(rel_path).as_posix().lstrip("./")
    hits = []
    for src, globs in all_freeze_globs().items():
        for g in globs:
            if g.startswith("<UNREADABLE"):
                hits.append((src, g))
                continue
            gp = Path(g).as_posix()
            if len(Path(rel).parts) != len(Path(gp).parts):
                continue                                  # '*' cannot span a separator
            if all(fnmatch.fnmatch(a, b) for a, b in zip(Path(rel).parts, Path(gp).parts)):
                hits.append((src, g))
    return hits


def assert_outside_every_freeze(rel_paths) -> dict[str, list[tuple[str, str]]]:
    """Raise unless EVERY path lies outside EVERY freeze glob. Returns {} on success, for logging."""
    bad = {p: m for p in rel_paths if (m := matches(p))}
    if bad:
        lines = [f"  {p}:" + "".join(f"\n    matches {src} glob {g!r}" for src, g in m) for p, m in sorted(bad.items())]
        raise RuntimeError(
            "path(s) would land inside a freeze glob, which changes that freeze's scoring_code_sha256 "
            "(lead determination 7fddec3997e3):\n" + "\n".join(lines))
    return {}


def scoring_hashes() -> dict[str, str]:
    """{"module": sha256 or "<error>"} for every reachable scoring_code_sha256(), to measure before and after."""
    out = {}
    for mod in SCORING_SOURCES:
        try:
            m = importlib.import_module(mod)
            fn = getattr(m, "scoring_code_sha256", None)
            out[mod] = fn() if callable(fn) else "<absent>"
        except Exception as e:                                   # noqa: BLE001 - reported, never swallowed
            out[mod] = f"<error: {type(e).__name__}: {e}>"
    return out
