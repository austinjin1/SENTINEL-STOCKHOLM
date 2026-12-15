# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Repo-wide guard for `LEAD_RULING_NO_TABPFN_20261208_rev1.md`: no TabPFN anywhere, in any role.

**Why this file exists.** The project has enumerated TabPFN reach sites several times and the count kept moving
(two, then three, then six in ChemTox alone, then a further BioAssess module). An enumeration cannot close because
each new one is written by hand against a `grep` for a name, and a name grep cannot see an `importlib` call, a new
file, or a dependency manifest. These tests assert a **property over the whole repository** instead, so a site
nobody has thought of fails the test rather than waiting to be noticed.

`tests/test_chemtox_no_tabpfn.py` remains the deeper check, but it is scoped to **M4's round-3 import path** and to
an enumerated six-site list. This file is the complement: wider, shallower, and invariant to how many files mention
the name.

**The structure the tests encode, established 2026-12-15 by walking every `.py` in the repository with `ast`:**

* **One shared chokepoint.** `sentinel/models/chemtox/tabpfn_model.py` is the only module in `sentinel/` that imports
  the `tabpfn` package through the normal path, and it is imported by five workstreams (BioAssess `xdev.py` and
  `baselines.py`, Microbe `baselines.py` and `v4mr.py`, LiteV2 `tabular.py`, ChemTox `cycle.py`, and the `fuse`
  script), plus `bioassess/pfn_hybrid.py` indirectly through `xdev._fit_learner("tabpfn", ...)`.
* **Two direct importers that bypass the chokepoint:** `scripts/eval/bioassess_r3_tabpfn_next_worker.py` and
  `sentinel/models/microbe_ea/tabpfn_pin.py`.
* **Two dependency declarations**, which no `.py` grep finds: `pyproject.toml` and `requirements-v2.txt`.

So the closed set is **3 import sites + 2 dependency declarations**, not 148 files that mention the string.

**What is deliberately NOT asserted here.** Nothing is deleted and no registered development row is disturbed: ruling
N-2 replaces TabPFN baselines, it does not erase the record of them, and `scripts/eval/microbe_ssb_no_tabpfn.py` and
the FREEZE records legitimately name TabPFN in order to exclude it. Naming TabPFN is allowed; being able to run it is
not.
"""

from __future__ import annotations

import ast
import json
import pathlib
import tomllib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]

# Files permitted to import the tabpfn package, as of 2026-12-15. This list exists so that a NEW site fails the
# test; it is not a justification for these. Each is quarantined by the ruling and must not be reachable from a
# scored path. Removing a file from this list is always safe; adding one needs the lead.
QUARANTINED_IMPORTERS = {
    "sentinel/models/chemtox/tabpfn_model.py",              # the shared chokepoint (compat shim)
    "sentinel/models/microbe_ea/tabpfn_pin.py",             # direct importer, M3 England pin
    "scripts/eval/bioassess_r3_tabpfn_next_worker.py",      # direct importer, M5 round-3 worker
}

# Tests may import the package name inside a string as part of their own detection logic.
SKIP_DIRS = {".git", "legacy", "build", "dist", "__pycache__", ".venv", "node_modules", "sentinel.egg-info"}


def _py_files():
    for p in REPO.rglob("*.py"):
        if any(part in SKIP_DIRS for part in p.relative_to(REPO).parts):
            continue
        yield p


def _tabpfn_import_sites() -> dict[str, list[str]]:
    """{relative path: [description]} for every module that imports the tabpfn PACKAGE.

    Covers `import tabpfn`, `import tabpfn.x`, `from tabpfn import ...`, `from tabpfn.x import ...`, and the two
    string-argument forms `importlib.import_module("tabpfn")` / `__import__("tabpfn")`, which a name grep over
    import statements alone would miss. Relative imports (`from .tabpfn_model import ...`) are NOT package imports
    and are not reported here; the chokepoint test covers those.
    """
    found: dict[str, list[str]] = {}
    for p in _py_files():
        rel = p.relative_to(REPO).as_posix()
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"), filename=str(p))
        except SyntaxError:
            continue
        hits = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name == "tabpfn" or a.name.startswith("tabpfn."):
                        hits.append(f"line {node.lineno}: import {a.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level == 0 and (mod == "tabpfn" or mod.startswith("tabpfn.")):
                    hits.append(f"line {node.lineno}: from {mod} import "
                                + ", ".join(a.name for a in node.names))
            elif isinstance(node, ast.Call):
                fn = node.func
                name = (fn.attr if isinstance(fn, ast.Attribute) else
                        fn.id if isinstance(fn, ast.Name) else None)
                if name in ("import_module", "__import__") and node.args:
                    a0 = node.args[0]
                    if isinstance(a0, ast.Constant) and isinstance(a0.value, str) \
                            and (a0.value == "tabpfn" or a0.value.startswith("tabpfn.")):
                        hits.append(f"line {node.lineno}: {name}({a0.value!r})")
        if hits:
            found[rel] = hits
    return found


def test_no_unquarantined_module_imports_the_tabpfn_package():
    """The property: outside the quarantine list, nothing in the repo can import TabPFN.

    This is what closes the enumeration. A newly added importer fails here without anyone having to remember to
    re-run a grep, which is how every previous count went stale.
    """
    sites = _tabpfn_import_sites()
    # a test file is allowed to mention the name inside its own detector strings, but not to import the package
    offenders = {k: v for k, v in sites.items() if k not in QUARANTINED_IMPORTERS}
    assert not offenders, (
        "module(s) outside the TabPFN quarantine import the tabpfn package, against "
        "LEAD_RULING_NO_TABPFN_20261208_rev1.md:\n"
        + "\n".join(f"  {k}: {'; '.join(v)}" for k, v in sorted(offenders.items()))
    )


def test_the_import_walker_finds_a_planted_import(tmp_path, monkeypatch):
    """POSITIVE CONTROL. Without this, the test above would pass just as happily on a broken walker.

    Each of the four syntactic forms the walker claims to cover is planted and must be found.
    """
    pkg = tmp_path / "planted"
    pkg.mkdir()
    (pkg / "a.py").write_text("import tabpfn\n")
    (pkg / "b.py").write_text("from tabpfn import TabPFNRegressor\n")
    (pkg / "c.py").write_text("import importlib\nm = importlib.import_module('tabpfn')\n")
    (pkg / "d.py").write_text("m = __import__('tabpfn')\n")
    (pkg / "e.py").write_text("from .tabpfn_model import load_tabpfn\n")      # relative: must NOT be reported
    monkeypatch.setattr(pathlib.Path, "rglob", pathlib.Path.rglob)
    global REPO
    old = REPO
    try:
        REPO = tmp_path
        sites = _tabpfn_import_sites()
    finally:
        REPO = old
    assert set(sites) == {"planted/a.py", "planted/b.py", "planted/c.py", "planted/d.py"}, (
        f"the walker must find all four package-import forms and must not report the relative import; got {sites}"
    )


def test_the_quarantined_importers_are_still_where_this_file_says():
    """POSITIVE CONTROL for the allowlist: a stale allowlist would silently widen the permission.

    If one of these files is deleted or renamed, the entry must come out of QUARANTINED_IMPORTERS rather than sit
    there excusing a path that no longer exists.
    """
    sites = _tabpfn_import_sites()
    stale = sorted(q for q in QUARANTINED_IMPORTERS if q not in sites)
    assert not stale, (
        "QUARANTINED_IMPORTERS names file(s) that no longer import the tabpfn package; remove them from the list "
        f"so it cannot excuse a future file of the same name: {stale}"
    )


def _declared_dependencies() -> dict[str, str]:
    """{manifest: offending line} for every place tabpfn is declared as an installable dependency."""
    out = {}
    pp = REPO / "pyproject.toml"
    if pp.exists():
        data = tomllib.loads(pp.read_text())
        deps = list(data.get("project", {}).get("dependencies", []) or [])
        for group in (data.get("project", {}).get("optional-dependencies", {}) or {}).values():
            deps += list(group)
        bad = [d for d in deps if d.split("[")[0].split("=")[0].split(">")[0].split("<")[0]
               .strip().lower().replace("_", "-").startswith("tabpfn")]
        if bad:
            out["pyproject.toml"] = "; ".join(bad)
    for req in sorted(REPO.glob("requirements*.txt")):
        bad = []
        for line in req.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.split("[")[0].split("=")[0].split(">")[0].split("<")[0].strip().lower() \
                    .replace("_", "-").startswith("tabpfn"):
                bad.append(s)
        if bad:
            out[req.name] = "; ".join(bad)
    return out


# The xfail(strict=True) marker that stood here was DELETED by the lead on 2026-12-15, in the same change that
# removed the declarations, exactly as the marker's own reason required. M6 found the finding this test asserts:
# `tabpfn==2.2.1` in pyproject.toml's chemtox extra and `tabpfn==2.2.1` + `tabpfn-common-utils==0.2.23` in
# requirements-v2.txt, with the package absent from the environment — so a routine `pip install -e .` would have
# re-armed every quarantined call path. Both manifests now carry a DO-NOT-RE-ADD comment citing registry row
# e84863dd805e. This test is now a live guard rather than a recorded finding; it must stay unmarked and green.
def test_tabpfn_is_not_a_declared_dependency():
    """A quarantine that a routine `pip install` undoes is not a quarantine."""
    declared = _declared_dependencies()
    assert not declared, (
        "tabpfn is declared as an installable dependency, against LEAD_RULING_NO_TABPFN_20261208_rev1.md:\n"
        + "\n".join(f"  {k}: {v}" for k, v in sorted(declared.items()))
    )


def test_the_dependency_scanner_finds_a_planted_declaration(tmp_path):
    """POSITIVE CONTROL for the scanner above, which currently reports a finding and so must be known to work."""
    (tmp_path / "pyproject.toml").write_text('[project]\nname="x"\ndependencies=["numpy", "tabpfn==2.2.1"]\n')
    (tmp_path / "requirements-x.txt").write_text("# comment\nnumpy\ntabpfn-common-utils==0.2.23\n")
    global REPO
    old = REPO
    try:
        REPO = tmp_path
        got = _declared_dependencies()
    finally:
        REPO = old
    assert got.get("pyproject.toml") == "tabpfn==2.2.1", got
    assert got.get("requirements-x.txt") == "tabpfn-common-utils==0.2.23", got


def test_report_the_closed_enumeration(capsys):
    """Not an assertion: prints the enumeration so a reader can check its scope rather than trust it.

    Run with `-s` to see it. This is the artefact that replaces the hand-written site lists.
    """
    sites = _tabpfn_import_sites()
    deps = _declared_dependencies()
    with capsys.disabled():
        print("\n--- TabPFN reach enumeration (repo-wide, by ast) ---")
        print(f"package import sites: {len(sites)}")
        for k, v in sorted(sites.items()):
            flag = "quarantined" if k in QUARANTINED_IMPORTERS else "** UNQUARANTINED **"
            print(f"  [{flag}] {k}: {'; '.join(v)}")
        print(f"dependency declarations: {len(deps)}")
        for k, v in sorted(deps.items()):
            print(f"  [** declared **] {k}: {v}")
        for name, present, importable in _environment_status():
            print(f"  env {name}: files_present={present} import_succeeds={importable}")
        print("  (presence is the quarantine's surface; importability is only today's accident -- see "
              "hydromet_round5_deviations_01.md D-3)")

def _environment_status():
    """[(env name, files present, import succeeds)] for every discoverable Python environment.

    The running interpreter is NOT the project environment: `docs/platform.md` names
    `/home/bcheng/miniconda3/envs/sentinel2/bin/python`, and M6 once reported "not installed" from `base` while the
    project env had the package installed (deviations entry 01, D-3). Presence and importability are reported apart,
    because in `sentinel2` the files are present and the import happens to fail on an sklearn incompatibility -- a
    pin change would undo that silently, so importability is not the guarantee.
    """
    import subprocess
    import sys

    probe = ("import importlib.util as u, json\n"
             "p = u.find_spec('tabpfn') is not None\n"
             "try:\n"
             "    import tabpfn; i = True\n"
             "except Exception:\n"
             "    i = False\n"
             "print(json.dumps([p, i]))\n")
    out = []
    cands = [("running-interpreter", sys.executable)]
    envroot = pathlib.Path("/home/bcheng/miniconda3/envs")
    if envroot.is_dir():
        cands.append(("base", pathlib.Path("/home/bcheng/miniconda3/bin/python")))
        cands += [(d.name, d / "bin" / "python") for d in sorted(envroot.iterdir()) if (d / "bin" / "python").exists()]
    seen = set()
    for name, exe in cands:
        exe = str(exe)
        if exe in seen:
            continue
        seen.add(exe)
        try:
            r = subprocess.run([exe, "-c", probe], capture_output=True, text=True, timeout=90)
            p, i = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception as e:                                   # noqa: BLE001 - reported, never swallowed
            p, i = None, f"unprobeable: {type(e).__name__}: {e}"
        out.append((name, p, i))
    return out


def test_report_environment_tabpfn_status(capsys):
    """Not an assertion: prints where the package actually is. Run with `-s`.

    Deliberately not an assertion, because uninstalling tabpfn from `sentinel2`, `sentinel2-live` and `tabpfn_r3`
    affects M3, M4, M5 and M7 and is the lead's call, not a test's. What the test does guarantee is that nobody
    again infers project-wide absence from whichever interpreter happened to run pytest.
    """
    rows = _environment_status()
    with capsys.disabled():
        print("\n--- tabpfn by environment ---")
        for name, present, importable in rows:
            flag = "** PRESENT **" if present else "absent" if present is False else "unprobeable"
            print(f"  {name:22} {flag:14} import_succeeds={importable}")
    assert rows, "no environment could be probed"
