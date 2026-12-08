#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Import closure of the SENTINEL-Orbit single-look scorer (lead ruling round 3 part 2, E2, 2026-12-07).

The v1 scoring-code hash (``guard.scoring_code_sha256``) must cover every repository file the look executes. This tool
measures that closure two ways and compares it with ``guard.frozen_files()``.

* **Static**: every ``import`` / ``from … import`` statement anywhere in a repository module, at module level *and*
  inside functions or classes, followed transitively from ``scripts/eval/orbit_test.py`` and resolved to files under
  the repository. Every package ``__init__.py`` on each import path is included. This is a superset of what one run
  executes, which is the conservative direction for a hash.
* **Runtime** (``--runtime``): a fresh interpreter imports ``orbit_test.py`` and every statically found repository
  module. With ``--artifacts`` it also unpickles the frozen artifacts named in the freeze candidate, because
  unpickling imports the modules of the pickled objects. It then lists the repository files present in
  ``sys.modules``.

Prints JSON ``{"static": [...], "runtime": [...], "missing_from_frozen_set": [...]}``. Exit status 1 if any closure
file is missing from the frozen set.

    python -B scripts/eval/orbit_look_closure.py --runtime --artifacts
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ENTRY = ("scripts/eval/orbit_test.py",)
PKG = "sentinel"


def _module_file(name: str) -> Path | None:
    """Repository file of a dotted module name under ``sentinel`` (module file or package ``__init__``), or None."""
    if name != PKG and not name.startswith(PKG + "."):
        return None
    p = REPO.joinpath(*name.split("."))
    if p.with_suffix(".py").is_file():
        return p.with_suffix(".py")
    if (p / "__init__.py").is_file():
        return p / "__init__.py"
    return None


def _package_of(rel: str) -> str:
    """Dotted package containing a repository file (``sentinel/a/b.py`` -> ``sentinel.a``)."""
    parts = Path(rel).with_suffix("").parts
    if parts[-1] == "__init__":
        return ".".join(parts[:-1])
    return ".".join(parts[:-1])


def _imports_of(rel: str) -> set[str]:
    """Dotted module names imported anywhere in one file (module level, functions and classes)."""
    src = (REPO / rel).read_text()
    tree = ast.parse(src, filename=rel)
    pkg = _package_of(rel) if rel.startswith(PKG + "/") else ""
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                out.add(a.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = pkg.split(".") if pkg else []
                base = base[: len(base) - (node.level - 1)] if node.level > 1 else base
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            if not mod:
                continue
            out.add(mod)
            for a in node.names:
                if a.name != "*":
                    out.add(f"{mod}.{a.name}")        # kept only if it resolves to a submodule file
    return out


def _with_parents(name: str) -> list[str]:
    parts = name.split(".")
    return [".".join(parts[: i + 1]) for i in range(len(parts))]


def static_closure(entries=ENTRY) -> list[str]:
    seen: set[str] = set()
    todo = list(entries)
    while todo:
        rel = todo.pop()
        if rel in seen:
            continue
        seen.add(rel)
        for name in _imports_of(rel):
            for n in _with_parents(name):
                f = _module_file(n)
                if f is not None:
                    r = f.relative_to(REPO).as_posix()
                    if r not in seen:
                        todo.append(r)
    return sorted(seen)


_RUNTIME = r"""
import importlib, importlib.util, json, sys
from pathlib import Path
repo = Path(sys.argv[1]); mods = json.loads(sys.argv[2]); arts = json.loads(sys.argv[3])
ckpts = json.loads(sys.argv[4]) if len(sys.argv) > 4 else []
sys.path.insert(0, str(repo))
spec = importlib.util.spec_from_file_location("orbit_test_closure_probe", repo / "scripts/eval/orbit_test.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
for name in mods:
    importlib.import_module(name)
if arts:
    import cloudpickle
    for p in arts:
        with open(p, "rb") as fh:
            cloudpickle.load(fh)
if ckpts:
    import torch
    for p in ckpts:
        torch.load(p, map_location="cpu", weights_only=False)
files = sorted({Path(v.__file__).resolve().relative_to(repo).as_posix() for v in list(sys.modules.values())
                if getattr(v, "__file__", None) and Path(v.__file__).is_absolute()
                and Path(v.__file__).resolve().is_relative_to(repo) and Path(v.__file__).resolve().is_file()})
std = set(sys.stdlib_module_names) | set(sys.builtin_module_names)
third = sorted({n.split(".")[0] for n, v in list(sys.modules.items())
                if n.split(".")[0] not in std and not n.startswith("_") and getattr(v, "__file__", None)
                and not Path(v.__file__).resolve().is_relative_to(repo)})
print(json.dumps({"files": files, "third_party": third}))
"""


def runtime_probe(static: list[str], artifacts: list[str], checkpoints: list[str] = ()) -> dict:
    """Fresh interpreter: import orbit_test.py and every static module, unpickle ``artifacts``, ``torch.load``
    ``checkpoints``. Returns {"files": repository files in sys.modules, "third_party": top-level third-party
    modules in sys.modules} (the latter for the environment pin, re-review F-6)."""
    mods = []
    for rel in static:
        if rel.startswith(PKG + "/"):
            p = Path(rel).with_suffix("")
            parts = p.parts[:-1] if p.name == "__init__" else p.parts
            mods.append(".".join(parts))
    out = subprocess.run([sys.executable, "-B", "-c", _RUNTIME, str(REPO), json.dumps(mods), json.dumps(artifacts),
                          json.dumps(list(checkpoints))], capture_output=True, text=True, check=True, cwd=str(REPO))
    rec = json.loads(out.stdout.strip().splitlines()[-1])
    rec["files"] = [f for f in rec["files"] if not f.startswith("tests/")]
    return rec


def runtime_closure(static: list[str], artifacts: list[str]) -> list[str]:
    return runtime_probe(static, artifacts)["files"]


def candidate_checkpoints(c: dict | None = None) -> list[str]:
    """Checkpoints named in the freeze candidate (main look and track U)."""
    sys.path.insert(0, str(REPO))
    from sentinel.models.orbit import guard

    c = c if c is not None else json.loads(guard.CANDIDATE_FILE.read_text())
    out = list(c.get("satwq_checkpoints") or []) + list((c.get("track_u") or {}).get("satwq_checkpoints") or [])
    return [p for p in out if Path(p).is_file()]


def candidate_artifacts() -> list[str]:
    """Pickled artifacts named in the freeze candidate (main look and track U)."""
    sys.path.insert(0, str(REPO))
    from sentinel.models.orbit import guard

    c = json.loads(guard.CANDIDATE_FILE.read_text())
    arts = [c.get("fitted_baselines"), c.get("events_artifact")]
    tu = c.get("track_u") or {}
    arts += [tu.get("fitted_baselines"), tu.get("events_artifact")]
    return [a for a in arts if a and Path(a).is_file()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runtime", action="store_true", help="also import everything in a fresh interpreter")
    ap.add_argument("--artifacts", action="store_true", help="with --runtime: unpickle the candidate's artifacts")
    a = ap.parse_args()
    sys.path.insert(0, str(REPO))
    from sentinel.models.orbit import guard

    static = static_closure()
    runtime = runtime_closure(static, candidate_artifacts() if a.artifacts else []) if a.runtime else []
    frozen = set(guard.frozen_files())
    closure = sorted(set(static) | set(runtime))
    missing = [f for f in closure if f not in frozen]
    print(json.dumps({"static": static, "runtime": runtime, "missing_from_frozen_set": missing,
                      "n_frozen": len(frozen)}, indent=1))
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
