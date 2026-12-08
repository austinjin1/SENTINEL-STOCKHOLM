# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Round-3 entry-point guard for SENTINEL-Sonde (M1).

Every round-3 driver calls :func:`require_round3` before it fits a new arm, predicts with one, or writes a
registry row of one. Authority: `docs/preregistration/sonde_round3_lead_rulings.md` S5, and the lead's instruction of
2026-12-07 ("the round-3 entry-point guard checks this row's `extra.sha256` against the current file hashes").

**Check 1: the protocol stamp.**
- The lead's stamp row of the round-3 protocol files must exist: experiment `sonde/prereg_snapshot`, metric
  `round3_amendment_stamp`, `extra.written_by == "lead"`. The first such row is `105cb2984ba3`. A later lead row may
  supersede it through `supersedes`; the newest one not superseded governs.
- Every file in that row's `extra.sha256` must exist, carry **no write bit**, and hash to the stamped value.

**Check 2: the pre-fit code freeze (S5, the gate).**
- With `require_codefreeze=True` (the default for every fit, prediction and registry write of a new arm), a
  lead-written row must also exist: experiment `sonde/prereg_snapshot`, metric `round3_codefreeze_stamp`,
  `extra.written_by == "lead"`.
- Its `extra.code_sha256` must map every round-3 code file to its current sha256. Every file must be read-only.
- **No round-3 code file may be missing from that list.** The covered files are this package, the round-3 scripts and
  the round-3 tests (`CODE_GLOBS`).
- Until that row exists, no fit of a new arm can start.

The guard reads the registry and the files only; it writes nothing.

**Part-3 rulings, P3-1 (2026-12-07, late): review in parallel.** Development runs (training-side and pool-validation
fits and scores) may start once the workstream has registered its own code-pin entry:
- experiment `sonde_r3/codepin`, metric `round3_codepin`, `extra.pre_review = true`;
- `extra.code_sha256` covers every round-3 code file, each matching on disk.

:func:`require_round3` with `stage="development"` accepts that entry and returns its id and file sha256, which every
early row must carry. `stage="final"` (final selection, seeds for the look, freeze, look) still requires the lead's
`round3_codefreeze_stamp`.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path

from sentinel.core import paths

EXPERIMENT = "sonde/prereg_snapshot"
METRIC_PROTOCOL = "round3_amendment_stamp"
METRIC_CODEFREEZE = "round3_codefreeze_stamp"
FIRST_PROTOCOL_ROW = "105cb2984ba3"
CODE_GLOBS = ("sentinel/models/sonde_r3/*.py", "scripts/train/sonde_r3_*.py", "scripts/data/sonde_r3_*.py",
              "scripts/eval/sonde_r3_*.py", "tests/test_sonde_r3*.py")


class Round3GuardError(RuntimeError):
    """A round-3 entry point refused to run."""


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _registry_path(registry_path: str | os.PathLike | None) -> Path:
    return Path(registry_path) if registry_path else paths.REPO_ROOT / "results" / "registry.jsonl"


def _lead_rows(metric: str, registry_path=None) -> list[dict]:
    rows = []
    with open(_registry_path(registry_path)) as fh:
        for line in fh:
            if metric not in line or EXPERIMENT not in line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("experiment") == EXPERIMENT and r.get("metric") == metric and \
                    (r.get("extra") or {}).get("written_by") == "lead":
                rows.append(r)
    return rows


def _governing(rows: list[dict]) -> dict | None:
    """The newest lead row that no other lead row of the same kind supersedes."""
    superseded = {r.get("supersedes") for r in rows if r.get("supersedes")}
    live = [r for r in rows if r["id"] not in superseded]
    return max(live, key=lambda r: r["timestamp"]) if live else None


def _check_files(mapping: dict, what: str, repo: Path) -> dict:
    bad = {}
    for rel, want in mapping.items():
        p = repo / rel
        if not p.is_file():
            bad[rel] = "missing"
            continue
        if p.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
            bad[rel] = "writable (a stamped file must be read-only)"
            continue
        got = _sha(p)
        if got != want:
            bad[rel] = f"sha256 {got[:12]}… != stamped {want[:12]}…"
    if bad:
        raise Round3GuardError(f"{what}: {len(bad)} file(s) fail: " + "; ".join(f"{k}: {v}" for k, v in bad.items()))
    return {"n_files": len(mapping)}


def round3_code_files(repo: Path | None = None) -> list[str]:
    repo = repo or paths.REPO_ROOT
    out = set()
    for g in CODE_GLOBS:
        out.update(str(p.relative_to(repo)) for p in repo.glob(g) if p.is_file())
    return sorted(out)


def status(*, require_codefreeze: bool = True, registry_path=None, repo: Path | None = None) -> dict:
    """Run both checks. Returns a dict with ``ok`` and the reason; never raises."""
    try:
        return {"ok": True, **require_round3(require_codefreeze=require_codefreeze, registry_path=registry_path,
                                             repo=repo)}
    except Round3GuardError as e:
        return {"ok": False, "reason": str(e)}


CODEPIN_EXPERIMENT = "sonde_r3/codepin"
METRIC_CODEPIN = "round3_codepin"


def _codepin_rows(registry_path=None) -> list[dict]:
    rows = []
    with open(_registry_path(registry_path)) as fh:
        for line in fh:
            if METRIC_CODEPIN not in line or CODEPIN_EXPERIMENT not in line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("experiment") == CODEPIN_EXPERIMENT and r.get("metric") == METRIC_CODEPIN and \
                    (r.get("extra") or {}).get("pre_review") is True:
                rows.append(r)
    return rows




def sha_dir(d: Path) -> str:
    """Aggregate hash of a directory: sha256 over sorted 'relative path NUL sha256' lines (lock files excluded)."""
    lines = [f"{q.relative_to(d)}\0{_sha(q)}" for q in sorted(Path(d).rglob("*")) if q.is_file() and q.name != ".lock"]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest() + f" ({len(lines)} files)"


def sha_pkg(d: Path) -> str:
    """Aggregate hash of a package's *.py files (bytecode caches excluded)."""
    lines = [f"{q.relative_to(d)}\0{_sha(q)}" for q in sorted(Path(d).rglob("*.py")) if "__pycache__" not in q.parts]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest() + f" ({len(lines)} files)"


def dir_stat(d: Path) -> str:
    """Cheap fingerprint of a large directory: sha256 over sorted 'path NUL size NUL mtime_ns' lines."""
    lines = [f"{q.relative_to(d)}\0{q.stat().st_size}\0{q.stat().st_mtime_ns}" for q in sorted(Path(d).rglob("*"))
             if q.is_file() and q.name != ".lock"]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest() + f" ({len(lines)} files)"


PROJECT_NAME = "sentinel"                      # this repository's distribution name (its editable freeze line)


def _is_project_line(ln: str) -> bool:
    """True only for this project's own editable line: `-e <url or path>#egg=sentinel` with the egg name EXACTLY
    "sentinel" (entry-12 re-check A1: a substring match would also drop e.g. `#egg=sentinelhub`)."""
    if not ln.startswith("-e "):
        return False
    egg = ln.rsplit("#egg=", 1)[1].split("&")[0].strip() if "#egg=" in ln else ""
    return egg.lower().replace("_", "-") == PROJECT_NAME


def freeze_for_pin(text: str) -> str:
    """A `pip freeze` without the project's own editable line (`-e git+…@<commit>#egg=sentinel`), whose commit changes
    with every commit of this repository (entry-11 re-check N2). Every other line is kept, other editable installs
    included."""
    return "\n".join(ln for ln in text.splitlines() if not _is_project_line(ln)) + "\n"


def env_freeze(python: Path) -> str:
    """`<python> -m pip freeze` of an environment (R1): the exact package set a run may import."""
    import subprocess
    r = subprocess.run([str(python), "-m", "pip", "freeze"], capture_output=True, text=True, check=True,
                       env={**os.environ, "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_NO_INPUT": "1"})
    return r.stdout


def pin_record(path: Path, kind: str) -> dict:
    """The record a code-pin entry stores for one pinned object; `verify_pins` re-computes and compares it.
    kind: "file" (sha256 of the content, at any size: re-check R5g), "dir" (sha_dir, content), "pkg" (sha_pkg),
    "env" (sha256 of the environment's `pip freeze`, ``path`` = its python: R1). "bigdir" (size + mtime) remains only
    to read entries 04-10; no new entry writes it."""
    path = Path(path)
    if kind == "file":
        return {"kind": "file", "sha256": _sha(path)}
    if kind == "env":
        return {"kind": "env", "sha256": hashlib.sha256(freeze_for_pin(env_freeze(path)).encode()).hexdigest(),
                "excludes": "the project's own editable line"}
    if kind == "dir":
        return {"kind": "dir", "sha256": sha_dir(path)}
    if kind == "bigdir":
        return {"kind": "bigdir", "fingerprint": dir_stat(path)}
    if kind == "pkg":
        return {"kind": "pkg", "sha256": sha_pkg(path)}
    raise ValueError(kind)


def verify_pins(verify: dict) -> dict:
    """{absolute path: record} → {path: reason} for every pinned object that is missing or differs."""
    bad = {}
    for ps, rec in verify.items():
        path = Path(ps)
        if not path.exists():
            bad[ps] = "missing"
            continue
        k = rec.get("kind")
        if k == "file_stat":                       # entries 04-10 only
            st = path.stat()
            now = {"kind": "file_stat", "size": st.st_size, "mtime_ns": st.st_mtime_ns}
        else:
            now = pin_record(path, {"file": "file", "dir": "dir", "bigdir": "bigdir", "pkg": "pkg", "env": "env"}[k])
        if now != rec:
            bad[ps] = f"{k} differs"
    return bad


def require_development(what: str = "", *, registry_path=None, repo: Path | None = None) -> dict:
    """P3-1 development gate: the protocol stamp holds; the newest pre-review code-pin entry covers every round-3
    code file with matching hashes; and (review F8) every dependency, data and external pin of that entry
    (`extra.verify`) still matches. An entry without `extra.verify` no longer governs a run."""
    repo = repo or paths.REPO_ROOT
    out = require_round3(what, require_codefreeze=False, registry_path=registry_path, repo=repo)
    pin = _governing(_codepin_rows(registry_path))
    if pin is None:
        raise Round3GuardError(f"{what}: no pre-review code-pin entry ({CODEPIN_EXPERIMENT}/{METRIC_CODEPIN}); "
                               f"P3-1 step 1 requires it before any development fit")
    code = (pin.get("extra") or {}).get("code_sha256") or {}
    missing = [f for f in round3_code_files(repo) if f not in code]
    if missing:
        raise Round3GuardError(f"{what}: {len(missing)} round-3 code file(s) are not in code-pin entry {pin['id']}: "
                               f"{missing[:5]}; register a new code-pin entry")
    bad = {rel: "missing" if not (repo / rel).is_file() else "sha256 differs"
           for rel, want in code.items() if not (repo / rel).is_file() or _sha(repo / rel) != want}
    if bad:
        raise Round3GuardError(f"{what}: code-pin entry {pin['id']} does not match the files on disk: "
                               + "; ".join(f"{k}: {v}" for k, v in list(bad.items())[:5]))
    verify = (pin.get("extra") or {}).get("verify")
    if not verify:
        raise Round3GuardError(f"{what}: code-pin entry {pin['id']} has no dependency/data verification map "
                               f"(review F8); register a new code-pin entry")
    bad = verify_pins(verify)
    if bad:
        raise Round3GuardError(f"{what}: {len(bad)} pinned dependency/data object(s) of entry {pin['id']} differ: "
                               + "; ".join(f"{k}: {v}" for k, v in list(bad.items())[:5]))
    return {**out, "codepin_row": pin["id"], "codepin_file_sha256": (pin.get("extra") or {}).get("file_sha256"),
            "data_sha256": (pin.get("extra") or {}).get("data_sha256") or {}, "verify": verify,
            "pre_review": True}


def require_round3(what: str = "", *, require_codefreeze: bool = True, registry_path=None,
                   repo: Path | None = None) -> dict:
    """Raise :class:`Round3GuardError` unless the round-3 protocol stamp (and, by default, the code freeze) holds."""
    repo = repo or paths.REPO_ROOT
    prot = _governing(_lead_rows(METRIC_PROTOCOL, registry_path))
    if prot is None:
        raise Round3GuardError(f"{what}: no lead-written {METRIC_PROTOCOL} row in the registry")
    mapping = (prot.get("extra") or {}).get("sha256") or {}
    if "docs/preregistration/sonde_round3_amendment.md" not in mapping:
        raise Round3GuardError(f"{what}: stamp row {prot['id']} does not pin the round-3 amendment")
    out = {"protocol_row": prot["id"], **{f"protocol_{k}": v for k, v in
                                          _check_files(mapping, f"{what}: protocol stamp {prot['id']}", repo).items()}}
    if not require_codefreeze:
        return out
    cf = _governing(_lead_rows(METRIC_CODEFREEZE, registry_path))
    if cf is None:
        raise Round3GuardError(f"{what}: no lead-written {METRIC_CODEFREEZE} row: the S5 code freeze is not stamped, "
                               f"so no new arm may be fitted, predicted or registered")
    code = (cf.get("extra") or {}).get("code_sha256") or {}
    missing = [f for f in round3_code_files(repo) if f not in code]
    if missing:
        raise Round3GuardError(f"{what}: {len(missing)} round-3 code file(s) are not in the stamped code list of "
                               f"{cf['id']}: {missing[:5]}")
    out.update({"codefreeze_row": cf["id"], **{f"code_{k}": v for k, v in
                                                _check_files(code, f"{what}: code freeze {cf['id']}", repo).items()}})
    # re-check R4a (S5(2)): the final stage verifies the dependency, data, external and environment map too, from
    # the stamp itself or from the code-pin entry it names (extra.codepin_row)
    cfx = cf.get("extra") or {}
    verify = cfx.get("verify")
    if not verify and cfx.get("codepin_row"):
        pin = next((r for r in _codepin_rows(registry_path) if r.get("id") == cfx["codepin_row"]), None)
        verify = ((pin or {}).get("extra") or {}).get("verify")
    if not verify:
        raise Round3GuardError(f"{what}: code freeze {cf['id']} carries no dependency/data verification map and names "
                               f"no code-pin entry that does (S5(2))")
    bad = verify_pins(verify)
    if bad:
        raise Round3GuardError(f"{what}: {len(bad)} pinned dependency/data object(s) of the code freeze {cf['id']} "
                               f"differ: " + "; ".join(f"{k}: {v}" for k, v in list(bad.items())[:5]))
    out["verify"] = verify
    return out
