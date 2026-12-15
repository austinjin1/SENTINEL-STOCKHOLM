"""M4 SENTINEL-Toxin: TabPFN is unreachable from the round-3 path.

Enforcement for the lead ruling
``docs/preregistration/chemtox_round3_lead_ruling_no_tabpfn_binding_20261215.md`` (stamped row
``44f926b07868``), which binds M4 to ``docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208.md`` and
overrides the authorisation at ``LEAD_RULINGS_ROUND3_20261207_part2.md`` §C2 lines 16, 19 and 228.

**Why a test and not a deletion.** ``sentinel/models/chemtox/tabpfn_model.py`` stays on disk and
``spaces.SPACES["tabpfn"]`` / ``cycle.SPACES["chemeleon_tabpfn"]`` stay registered, because the spent
ADORE and prospective paths reach them and their 73 registered rows remain in the record as
disclosed, non-citable history. What must hold is that **the round-3 path cannot reach any of it**.
A registered name with no caller is still a route, so the guard is this test, not the document.

**What this asserts, and how.** Each check is paired with a *positive control* that plants the thing
it looks for and asserts the detector fires, so a check that has quietly stopped testing anything
fails loudly instead of passing green:

1. ``test_round3_import_does_not_resolve_tabpfn_model`` — runtime, in a clean subprocess: importing
   exactly what the round-3 runners import leaves no ``tabpfn`` module in ``sys.modules``. This tests
   what the imports *do*, not what their names say.
2. ``test_tabpfn_model_is_not_in_the_round3_import_closure`` — static: the transitive import closure
   of the round-3 entry points excludes ``tabpfn_model``, ``spaces`` and ``cycle``.
3. ``test_no_space_registry_m4_round3_loads_carries_a_tabpfn_key`` — every module-level search space
   reachable in that closure is inspected for a ``tabpfn`` / ``chemeleon_tabpfn`` key.
4. ``test_the_round3_arm_list_has_no_tabpfn_arm`` — the arms the runner will actually schedule.
5. ``test_no_module_in_the_closure_dynamically_imports_tabpfn`` — ``importlib`` / ``__import__``
   cannot smuggle it past checks 1 and 2.

No fit, no registry row, no network, no GPU. Nothing here imports ``tabpfn`` itself.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

#: The round-3 entry points. Every module the runners pull in is reached from these three.
ROUND3_ENTRY_POINTS = (
    "scripts/train/chemtox_round3_p1x.py",
    "scripts/train/chemtox_mmoe2.py",
    "scripts/eval/chemtox_round3_build_blocks_x.py",
)

#: What `chemtox_round3_p1x.py` imports from the package, verbatim from its import block.
ROUND3_RUNTIME_IMPORTS = (
    "sentinel.core.registry",
    "sentinel.core.runlog",
    "sentinel.models.chemtox.arch_v2_arms",
    "sentinel.models.chemtox.arch_v2_harness",
    "sentinel.models.chemtox.arch_v2_scorer",
    "sentinel.models.chemtox.ladder",
    "sentinel.models.chemtox.ladder_data",
    "sentinel.models.chemtox.parity",
    "sentinel.models.chemtox.round3",
    "sentinel.models.chemtox.trident2_reimpl",
)

FORBIDDEN_KEYS = ("tabpfn", "chemeleon_tabpfn")

#: Every site that reaches TabPFN, enumerated by name after two partial enumerations disagreed:
#: the workstream's registry scanner found three and the lead's first grep found two, and the answer
#: was neither. Site 6 is the one both missed — a constructor dispatch on a string, which no
#: registry-membership check can see. Verified present at these lines on 2026-12-15.
#: Erratum: chemtox_round3_lead_ruling_no_tabpfn_binding_20261215_erratum.md (row b44d07b4afe3).
TABPFN_REACH_SITES = (
    ("sentinel/models/chemtox/spaces.py", 84, 'SPACES["tabpfn"]'),
    ("sentinel/models/chemtox/cycle.py", 183, 'SPACES["chemeleon_tabpfn"]'),
    ("sentinel/models/chemtox/cycle.py", 186, 'MODEL_ALIAS["chemeleon_tabpfn"] -> "tabpfn"'),
    ("sentinel/models/chemtox/cycle.py", 233, 'SCREEN_CAPS["chemeleon_tabpfn"]'),
    ("sentinel/models/chemtox/cycle.py", 247, 'attach_device: fam in ("tabpfn", "embeddings")'),
    ("sentinel/models/chemtox/cycle.py", 293, 'make_model: if model == "tabpfn" -> make_tabpfn'),
)

#: The factory that actually constructs a TabPFN estimator.
TABPFN_FACTORY = "make_tabpfn"


# --------------------------------------------------------------------------- import-closure tools


def _module_path(mod: str) -> Path | None:
    p = REPO / (mod.replace(".", "/") + ".py")
    if p.is_file():
        return p
    p = REPO / mod.replace(".", "/") / "__init__.py"
    return p if p.is_file() else None


def _imported_names(path: Path) -> set[str]:
    """Every absolute and relative import target named in ``path``, as dotted strings."""
    tree = ast.parse(path.read_text())
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                # A relative import inside the package: resolve against sentinel.models.chemtox,
                # which is the only package these files live in.
                base = "sentinel.models.chemtox"
                mod = f"{base}.{node.module}" if node.module else base
            else:
                mod = node.module or ""
            if not mod:
                continue
            out.add(mod)
            out.update(f"{mod}.{a.name}" for a in node.names)
    return out


def _closure(entry_points=ROUND3_ENTRY_POINTS, repo: Path = REPO) -> set[str]:
    """Transitive closure of ``sentinel.*`` modules reachable from ``entry_points``."""
    seen: set[str] = set()
    stack: list[Path] = []
    for e in entry_points:
        p = repo / e
        assert p.is_file(), f"round-3 entry point is missing: {e}"
        stack.append(p)
    visited_paths: set[Path] = set()
    while stack:
        path = stack.pop()
        if path in visited_paths:
            continue
        visited_paths.add(path)
        for name in _imported_names(path):
            if not name.startswith("sentinel"):
                continue
            target = _module_path(name)
            if target is None:
                # `from x import y` where y is an attribute, not a module: fall back to the module.
                target = _module_path(name.rsplit(".", 1)[0])
                name = name.rsplit(".", 1)[0]
                if target is None:
                    continue
            seen.add(name)
            stack.append(target)
    return seen


# --------------------------------------------------------------------------------- 1. runtime


def _subprocess_import_probe(modules, repo: Path = REPO) -> dict:
    """Import ``modules`` in a clean interpreter; report any tabpfn left in ``sys.modules``."""
    script = textwrap.dedent(
        f"""
        import json, sys
        sys.path.insert(0, {str(repo)!r})
        for m in {list(modules)!r}:
            __import__(m)
        hits = sorted(k for k in sys.modules if "tabpfn" in k.lower())
        print(json.dumps({{"hits": hits, "n_modules": len(sys.modules)}}))
        """
    )
    proc = subprocess.run([sys.executable, "-I", "-B", "-c", script],
                          capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        pytest.fail(f"import probe failed (rc={proc.returncode}):\n{proc.stderr[-3000:]}")
    import json as _json
    return _json.loads(proc.stdout.strip().splitlines()[-1])


def test_round3_import_does_not_resolve_tabpfn_model():
    """Importing the round-3 runner's own imports must not load TabPFN or its wrapper.

    A fresh interpreter is used because another test in the same session may legitimately import
    ``tabpfn_model`` for the spent ADORE paths; that would make an in-process check vacuous.
    """
    result = _subprocess_import_probe(ROUND3_RUNTIME_IMPORTS)
    assert result["hits"] == [], (
        "the round-3 import graph resolved TabPFN modules: "
        f"{result['hits']}. The no-TabPFN ruling binds M4; nothing on the round-3 path may import "
        "sentinel.models.chemtox.tabpfn_model or the tabpfn package."
    )
    # Sanity: the probe really did import the package, so an empty hit list means something.
    assert result["n_modules"] > 50, (
        f"the probe only loaded {result['n_modules']} modules; it cannot have imported the round-3 "
        "package, so an empty TabPFN hit list proves nothing"
    )


def test_the_import_probe_detects_tabpfn_when_it_is_actually_imported():
    """POSITIVE CONTROL for the check above: the probe must catch a real TabPFN import.

    Uses the wrapper module, which exists on disk and does **not** import the ``tabpfn`` package at
    module scope, so this plants a genuine hit without installing or running TabPFN.
    """
    result = _subprocess_import_probe(["sentinel.models.chemtox.tabpfn_model"])
    assert "sentinel.models.chemtox.tabpfn_model" in result["hits"], (
        "the import probe did not notice a module it was told to import — the probe is broken, so "
        "test_round3_import_does_not_resolve_tabpfn_model proves nothing"
    )


# ---------------------------------------------------------------------------- 2. static closure


def test_tabpfn_model_is_not_in_the_round3_import_closure():
    closure = _closure()
    assert closure, "the import closure came out empty; the walker is broken"
    forbidden = {
        "sentinel.models.chemtox.tabpfn_model": "the TabPFN wrapper",
        "sentinel.models.chemtox.spaces": 'the registry holding SPACES["tabpfn"]',
        "sentinel.models.chemtox.cycle": 'the registry holding SPACES["chemeleon_tabpfn"]',
    }
    reached = {m: why for m, why in forbidden.items() if m in closure}
    assert not reached, (
        "M4's round-3 entry points now reach " + ", ".join(f"{m} ({why})" for m, why in reached.items())
        + ". Either the import was added or a registry was wired in; both are refused by the ruling."
    )


def test_the_closure_walker_follows_imports(tmp_path):
    """POSITIVE CONTROL for the check above: the walker must find a planted import."""
    pkg = tmp_path / "sentinel" / "models" / "chemtox"
    pkg.mkdir(parents=True)
    for part in (tmp_path / "sentinel", tmp_path / "sentinel" / "models", pkg):
        (part / "__init__.py").write_text("")
    (pkg / "tabpfn_model.py").write_text("X = 1\n")
    entry = tmp_path / "scripts" / "train" / "planted.py"
    entry.parent.mkdir(parents=True)
    entry.write_text("from sentinel.models.chemtox import tabpfn_model\n")
    found = _closure(entry_points=("scripts/train/planted.py",), repo=tmp_path)
    assert "sentinel.models.chemtox.tabpfn_model" in found, (
        "the closure walker missed a direct import, so the real closure check is vacuous"
    )


# --------------------------------------------------------------------------- 3. space registries


def _forbidden_registry_keys(path: Path) -> list[str]:
    """Keys like ``tabpfn`` in any module-level dict literal of ``path``, with its variable name."""
    tree = ast.parse(path.read_text())
    bad: list[str] = []
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        names = [t.id for t in targets if isinstance(t, ast.Name)]
        if not names or not isinstance(node.value, ast.Dict):
            continue
        for key in node.value.keys:
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                if key.value.lower() in FORBIDDEN_KEYS:
                    bad.append(f"{names[0]}[{key.value!r}] in {path.name}")
    return bad


def test_no_space_registry_m4_round3_loads_carries_a_tabpfn_key():
    offenders: list[str] = []
    for mod in sorted(_closure()):
        path = _module_path(mod)
        if path is not None:
            offenders.extend(_forbidden_registry_keys(path))
    assert not offenders, (
        "a search-space registry on M4's round-3 path registers TabPFN: " + "; ".join(offenders)
        + ". A registered name is a reachable route even with no caller."
    )


def test_the_registry_scanner_finds_the_known_tabpfn_registrations():
    """POSITIVE CONTROL: the scanner must flag the two registries that genuinely do register TabPFN.

    These two are *outside* the round-3 closure and stay as they are tonight — they are reached by
    the spent ADORE and prospective paths. Their presence here is what proves the scanner works.
    """
    spaces = _forbidden_registry_keys(REPO / "sentinel/models/chemtox/spaces.py")
    cycle = _forbidden_registry_keys(REPO / "sentinel/models/chemtox/cycle.py")
    assert any("tabpfn" in s for s in spaces), (
        f"scanner found no TabPFN key in spaces.py, but SPACES registers one: {spaces}"
    )
    assert any("chemeleon_tabpfn" in s for s in cycle), (
        f"scanner found no chemeleon_tabpfn key in cycle.py, but SPACES registers one: {cycle}"
    )


# ------------------------------------------------------------------------------------- 4. arms


def test_the_round3_arm_list_has_no_tabpfn_arm():
    """The arms the runner schedules, read from the pinned source rather than imported."""
    src = (REPO / "scripts/train/chemtox_round3_p1x.py").read_text()
    tree = ast.parse(src)
    arm_list = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "ARM_LIST" for t in node.targets
        ):
            arm_list = [e.value for e in node.value.elts if isinstance(e, ast.Constant)]
    assert arm_list is not None, "ARM_LIST not found in chemtox_round3_p1x.py"
    assert arm_list == ["p1_ladder_A3", "p1_ladder_A0", "p1_ladder_A1", "p1_ladder_A2",
                        "p1_ladder_A4", "trident2_reimpl"], (
        f"the round-3 arm list changed to {arm_list}; re-check it against the stamped comparator "
        "ladder and this guard"
    )
    assert not [a for a in arm_list if "tabpfn" in a.lower()]


# ------------------------------------------------- 5. the six reach sites, asserted by NAME

def test_every_enumerated_tabpfn_reach_site_still_exists_where_recorded():
    """POSITIVE CONTROL for the site list: the six sites must still be where the erratum says.

    If a line moves this fails, and the list is re-verified rather than silently going stale and
    guarding nothing. It asserts presence, not absence — these files are deliberately left alone.
    """
    missing = []
    for rel, line, what in TABPFN_REACH_SITES:
        lines = (REPO / rel).read_text().splitlines()
        if not (0 < line <= len(lines)) or "tabpfn" not in lines[line - 1].lower():
            found = [i + 1 for i, t in enumerate(lines) if "tabpfn" in t.lower()]
            missing.append(f"{rel}:{line} ({what}) — tabpfn now at lines {found}")
    assert not missing, (
        "the enumerated TabPFN reach sites have moved; re-verify the list against the erratum "
        "before trusting any absence check: " + "; ".join(missing)
    )


def test_no_module_m4_round3_loads_reaches_any_enumerated_tabpfn_site():
    """The property, asserted by name: not one of the six sites sits on M4's round-3 path.

    The subprocess probe already covers this in substance, but it passes by luck of what the runner
    happens to import. This asserts the property itself, so adding an import to a round-3 module
    fails here even if the runner's own import block is untouched.
    """
    closure = _closure()
    modules_with_sites = {rel: [w for r, _, w in TABPFN_REACH_SITES if r == rel]
                          for rel in {r for r, _, _ in TABPFN_REACH_SITES}}
    reached = []
    for rel, whats in modules_with_sites.items():
        mod = rel[: -len(".py")].replace("/", ".")
        if mod in closure:
            reached.append(f"{mod} (carries: {', '.join(whats)})")
    assert not reached, (
        "M4's round-3 import closure now reaches a module carrying a TabPFN site: "
        + "; ".join(reached) + ". The no-TabPFN ruling binds M4 (row 44f926b07868)."
    )


def test_the_tabpfn_factory_has_no_reachable_caller_in_the_round3_closure():
    """``make_tabpfn`` must be unreachable: neither imported nor called by anything M4 round 3 loads.

    This is the site-6 shape — a constructor dispatch behind an ``if`` on a string — which registry
    and key scanners cannot see. Checked as both an imported name and a call.
    """
    offenders = []
    for mod in sorted(_closure()):
        path = _module_path(mod)
        if path is None:
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if any(a.name == TABPFN_FACTORY for a in node.names):
                    offenders.append(f"{mod} imports {TABPFN_FACTORY}")
            elif isinstance(node, ast.Call):
                fn = node.func
                name = (fn.attr if isinstance(fn, ast.Attribute)
                        else fn.id if isinstance(fn, ast.Name) else "")
                if name == TABPFN_FACTORY:
                    offenders.append(f"{mod} calls {TABPFN_FACTORY}()")
    assert not offenders, (
        f"{TABPFN_FACTORY} is reachable from M4's round-3 path: {offenders}"
    )


def test_the_factory_detector_finds_the_known_site_6_dispatch():
    """POSITIVE CONTROL: the detector above must find site 6 in ``cycle.py``.

    ``cycle.py`` is outside the round-3 closure and stays exactly as it is — it is reached by the
    spent ADORE and prospective paths. Finding it here is what proves the detector is not vacuous.
    """
    tree = ast.parse((REPO / "sentinel/models/chemtox/cycle.py").read_text())
    imported = [n for n in ast.walk(tree)
                if isinstance(n, ast.ImportFrom) and any(a.name == TABPFN_FACTORY for a in n.names)]
    called = [n for n in ast.walk(tree)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
              and n.func.id == TABPFN_FACTORY]
    assert imported, (
        f"detector found no `from .tabpfn_model import {TABPFN_FACTORY}` in cycle.py, but site 6 "
        "does exactly that — the factory check is vacuous"
    )
    assert called, (
        f"detector found no {TABPFN_FACTORY}() call in cycle.py, but site 6 returns one — the "
        "factory check is vacuous"
    )


# -------------------------------------------------------------------------- 6. dynamic imports


def test_no_module_in_the_closure_dynamically_imports_tabpfn():
    """``importlib.import_module("tabpfn")`` would slip past both the closure and a name grep."""
    offenders: list[str] = []
    for mod in sorted(_closure()):
        path = _module_path(mod)
        if path is None:
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            name = (fn.attr if isinstance(fn, ast.Attribute)
                    else fn.id if isinstance(fn, ast.Name) else "")
            if name not in ("import_module", "__import__", "load_tabpfn"):
                continue
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    if "tabpfn" in arg.value.lower():
                        offenders.append(f"{name}({arg.value!r}) in {path.name}")
            if name == "load_tabpfn":
                offenders.append(f"load_tabpfn() in {path.name}")
    assert not offenders, f"dynamic TabPFN import on the round-3 path: {offenders}"
