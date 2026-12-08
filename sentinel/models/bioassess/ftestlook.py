# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Single-look enforcement for the M5-F test pass (protocol ``bioassess_f_protocol.md`` §12).

Structure: the M5-X **v11** look, not the v7–v7b look that §12 cites (lead ruling of 2026-11-12, 01:15 EST,
point 2: v11 is strictly stronger and replaces the citation; the lead records the change in
``docs/preregistration/bioassess_f_deviations.md``, and **no F look may run before that file is stamped** —
:func:`assert_deviations_stamped` enforces it). The look is four separate commands, all run from the pinned code
snapshot:

1. **claim** — :func:`load_freeze` accepts ONLY the lead-written ``docs/preregistration/bioassess_f_freeze.json``
   (status ``frozen``; equal to the candidate record on every key but the freeze keys; ``candidate_sha256`` and
   ``scoring_code_sha256`` match; :func:`verify_snapshot`), then :func:`verify_data_pins` and
   :func:`verify_artifacts` — all before the claim, so a mismatch never spends the look. :func:`claim` refuses
   when the registry already holds any ``bioassess_f_test`` row, writes ``F_TEST_LOOK.json`` (O_EXCL, 0444) and
   the claim-time registry row. The claim process writes the label-free test inputs (:func:`mark_inputs`).
2. **chunk** (any number, any order, in parallel) — :func:`require_open_claim`; units are write-once
   (:func:`unit_write`: one directory per (track, model, fold, seed) with its own sha256, moved into place; an
   existing unit is never replaced). A failed or killed chunk leaves finished units in place, does not end the
   look, and names the units it could not fit.
3. **seal** — :func:`seal_predictions` (0444, ``SHA256SUMS``, one ``predictions_sealed`` registry row holding the
   sha256 of every file, then ``PREDICTIONS_SAVED.json``). From here on no unit can be written or used.
4. **score** (single-shot) — :func:`begin_scoring` (the seal must verify; O_EXCL ``SCORING_STARTED.json``). French labels load
   only through :func:`require_scoring`, which also re-checks the stamp and the lead's **G4** row, because a
   locked chemistry value may not be read before it (protocol §2.3 item 4, §12). Every scoring row reaches the
   registry in one locked append (:func:`flush_rows`); then the O_EXCL ``SCORED.json``. Scoring is never resumed:
   if it stops before the append, ``--rescore-from-saved`` starts again from the sealed predictions
   (``RESCORE_<n>.json``).

Gates, in this order, in every entry point: ``ftrack.assert_stamped`` (G0 / L1) first, then
:func:`assert_deviations_stamped`, then the freeze, the snapshot, the data pins and the artifacts. ``assert_g2``
is checked for the record because the locked store may only hold chemistry fetched under it; ``assert_g4`` guards
every label read.

Data pins (:data:`DATA_PINS`) cover the UK processed tables, the harmonised taxonomy, the extractor's French
output ``processed/naiades_f`` (whole-directory content hash: its file set is not known before the pull ends) and
the **locked store**, pinned by the fetch manifest, the lock file, the codes file and the extractor's markers —
never by reading a locked value.

Code snapshot (as v11 item 3): the pinned files are copied once to ``$SENTINEL_RUNS/bioassess_f/code_<sha>/``
(files 0444, directories 0555) with the marker ``M5F_CODE_SNAPSHOT.json``. When this module runs from a snapshot,
the freeze file, the candidate record and the registry are those of the live repository named in the marker.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import socket
import time
from pathlib import Path

from sentinel.core import paths
from sentinel.models.bioassess import ftrack as F

EXPERIMENT = "bioassess_f_test"
SNAPSHOT_MARKER = "M5F_CODE_SNAPSHOT.json"
SNAPSHOT_ROOT = paths.RUNS_ROOT / "bioassess_f"
DEVIATIONS_FILE = "docs/preregistration/bioassess_f_deviations.md"
DEVIATIONS_EXPERIMENT = "bioassess_f/deviations"      # the lead's stamp row for the deviations file


def _live_root() -> Path:
    m = paths.REPO_ROOT / SNAPSHOT_MARKER
    return Path(json.loads(m.read_text())["live_root"]) if m.is_file() else paths.REPO_ROOT


LIVE_ROOT = _live_root()                 # the repository that holds the freeze file, the candidate and the registry
FREEZE_FILE = LIVE_ROOT / "docs/preregistration/bioassess_f_freeze.json"
CANDIDATE_FILE = LIVE_ROOT / "docs/preregistration/bioassess_f_freeze_candidate.json"
REGISTRY = LIVE_ROOT / "results" / "registry.jsonl"
# Scoring code = the static import closure of these entry points, plus the R scripts the scorer runs.
SCORING_ENTRY = ("scripts/eval/bioassess_f_final.py", "scripts/eval/bioassess_f_ukdev.py",
                 "sentinel/models/bioassess/fevents.py", "sentinel/eval/events.py",
                 "sentinel/models/bioassess/ftestlook.py", "sentinel/core/gpu.py")
SCORING_EXTRA = ("scripts/eval/bioassess_x_bioinfer.R",)        # bio.infer is shared with M5-X
FREEZE_KEYS = ("status", "candidate_sha256", "scoring_code_sha256", "data_snapshots", "candidates", "comparators",
               "seeds", "n_boot", "n_boot_confirmatory", "alpha", "code_snapshot", "holm_family")
# keys the lead's freeze record may add to (or, for ``status``, change in) the candidate record
FREEZE_ONLY_KEYS = ("status", "frozen_at", "candidate_sha256", "frozen_by", "review", "note")
# role -> (manifest, processed loader dir, exact files the M5-F loaders read; () = the whole directory)
DATA_PINS = {
    "uk_ea_ecology": ("uk_ea_ecology", "uk_ea_ecology",
                      ("sites.parquet", "samples_invertebrate.parquet", "samples_diatom.parquet",
                       "counts_invertebrate.parquet", "counts_diatom.parquet", "chemistry_matched_long.parquet",
                       "chemistry_matched_wide_pm30d_invertebrate.parquet",
                       "chemistry_matched_wide_pm30d_diatom.parquet")),
    "taxonomy_harmonised": ("taxonomy_harmonised", "taxonomy_harmonised", ("taxon_map.parquet",)),
    "naiades_f": ("naiades_f_fetch", "naiades_f", ()),          # the extractor's output: whole directory
}
HOLM_FAMILY = F.HOLM_FAMILY                                      # 36 = 3 tracks x 6 targets x 2 co-primary metrics


class SingleLookError(RuntimeError):
    pass


def look_dir(root: Path | None = None) -> Path:
    return Path(root) if root is not None else paths.RUNS_ROOT / "bioassess" / "f_track" / "test_look"


def _reg(registry_path=None) -> Path:
    return Path(registry_path) if registry_path else REGISTRY


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def excl_write(p: Path, rec: dict) -> None:
    """Create ``p`` exclusively (O_EXCL) and make it read-only: the one-time markers of the look."""
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    with os.fdopen(fd, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)


# --------------------------------------------------------------------------- gates
def assert_deviations_stamped(registry_path=None, repo=None) -> dict:
    """The lead's stamp of ``bioassess_f_deviations.md`` (lead ruling of 2026-11-12, point 2). The file must exist,
    be read-only and be mapped to its current sha256 by a lead-written registry row of experiment
    ``bioassess_f/deviations``. Until then this module may be imported and unit-tested but no look may run."""
    rows = F.gate_rows(DEVIATIONS_EXPERIMENT, registry_path)
    root = Path(repo) if repo is not None else LIVE_ROOT
    f = root / DEVIATIONS_FILE
    if not f.is_file():
        raise SingleLookError(f"{DEVIATIONS_FILE} does not exist: the lead has not recorded the v11 structure yet, "
                              f"and no M5-F look runs before it is stamped")
    if not rows:
        raise SingleLookError(f"no lead row of experiment {DEVIATIONS_EXPERIMENT}: {DEVIATIONS_FILE} is not stamped")
    want = sha_file(f)
    ok = [r for r in rows if ((r.get("extra") or {}).get("sha256") or {}).get(DEVIATIONS_FILE) == want
          and (r.get("extra") or {}).get("written_by") == F.GATE_WRITER]
    if not ok:
        raise SingleLookError(f"the stamped sha256 of {DEVIATIONS_FILE} is not its current one")
    if f.stat().st_mode & 0o222:
        raise SingleLookError(f"{DEVIATIONS_FILE} is writable: a stamped file is read-only")
    return ok[-1]


def assert_gates(registry_path=None, repo=None) -> dict:
    """Every gate this module needs, in order: the stamp (G0 / L1), the deviations stamp, and G2 (the locked store
    may only hold chemistry fetched under it). G4 is checked separately, at the label read. A gate failure of
    ``ftrack`` is re-raised as :class:`SingleLookError`, so one error type covers every refusal of the look."""
    try:
        stamp = F.assert_stamped(registry_path, repo)
        g2 = F.assert_g2(registry_path, repo)
    except F.StampError as e:
        raise SingleLookError(f"gate refused the look: {e}") from e
    dev = assert_deviations_stamped(registry_path, repo)
    return {"stamp": stamp.get("id"), "deviations": dev.get("id"), "g2": g2.get("id")}


# --------------------------------------------------------------------------- scoring code closure
def _module_file(mod: str) -> Path | None:
    p = paths.REPO_ROOT / Path(*mod.split("."))
    for cand in (p.with_suffix(".py"), p / "__init__.py"):
        if cand.is_file():
            return cand
    return None


def _imports_of(f: Path) -> set[str]:
    """``sentinel`` modules a file imports, relative imports resolved against the file's package (review of addendum_01,
    F3: relative imports were dropped; the same resolution as ``xtestlook._imports_of``)."""
    import ast

    out: set[str] = set()
    tree = ast.parse(f.read_text())
    try:
        rel = f.resolve().relative_to(paths.REPO_ROOT.resolve()).with_suffix("")
        pkg = list(rel.parts[:-1])
    except ValueError:                                    # a file outside the repository has no package
        pkg = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                if not pkg:
                    continue
                base = pkg[: len(pkg) - (node.level - 1)] if node.level > 1 else pkg
                root = ".".join(base + ([node.module] if node.module else []))
            else:
                root = node.module or ""
            out.add(root)
            out |= {f"{root}.{a.name}" for a in node.names}
    return {m for m in out if m == "sentinel" or m.startswith("sentinel.")}


def code_closure(entries=SCORING_ENTRY) -> list[str]:
    """Repo-relative files of the static ``sentinel`` import closure of ``entries`` (incl. parent packages)."""
    seen, todo = set(), [paths.REPO_ROOT / e for e in entries]
    while todo:
        f = todo.pop()
        if f in seen or not f.is_file():
            continue
        seen.add(f)
        for mod in _imports_of(f):
            parts = mod.split(".")
            for k in range(1, len(parts) + 1):
                mf = _module_file(".".join(parts[:k]))
                if mf is not None and mf not in seen:
                    todo.append(mf)
    return sorted(str(f.relative_to(paths.REPO_ROOT)) for f in seen)


def scoring_code_files(strict: bool = True) -> list[str]:
    """Every file of the scoring closure. ``strict`` (the default, and what the freeze path uses) refuses a
    missing entry point: a file that does not exist would otherwise drop out of the hash unnoticed."""
    missing = [e for e in (*SCORING_ENTRY, *SCORING_EXTRA) if not (paths.REPO_ROOT / e).is_file()]
    if missing and strict:
        raise SingleLookError(f"scoring code entry points do not exist: {missing}")
    return code_closure() + [e for e in SCORING_EXTRA if (paths.REPO_ROOT / e).is_file()]


def scoring_code_sha256() -> str:
    h = hashlib.sha256()
    for rel in scoring_code_files():
        f = paths.REPO_ROOT / rel
        h.update(f"{rel}\t{sha_file(f) if f.is_file() else 'MISSING'}\n".encode())
    return h.hexdigest()


def verify_artifacts(rec: dict) -> None:
    """Every artifact the record lists (path -> sha256) must match — checked by every command."""
    bad = [p for p, h in (rec.get("artifacts") or {}).items() if not Path(p).is_file() or sha_file(p) != h]
    if not rec.get("artifacts"):
        bad.append("record lists no artifacts")
    if bad:
        raise SingleLookError(f"artifacts changed or missing: {bad[:10]}")


# --------------------------------------------------------------------------- code snapshot
def _tree_sha(files: dict) -> str:
    return hashlib.sha256("".join(f"{r}\t{files[r]}\n" for r in sorted(files)).encode()).hexdigest()


def _snapshot_files(d: Path) -> set[str]:
    return {str(p.relative_to(d)) for p in d.rglob("*") if p.is_file() and p.name != SNAPSHOT_MARKER}


def make_snapshot(rel_files, *, dest_root: Path | None = None, src_root: Path | None = None) -> dict:
    """Copy the repo-relative ``rel_files`` to a read-only snapshot ``<dest_root>/code_<sha16>/`` (files 0444,
    directories 0555) and return its record block. The directory name is the hash of the contents, so an identical
    snapshot is reused and a different one never overwrites it."""
    src = Path(src_root) if src_root is not None else paths.REPO_ROOT
    files = {str(r): sha_file(src / r) for r in sorted(set(map(str, rel_files)))}
    tree = _tree_sha(files)
    root = Path(dest_root) if dest_root is not None else SNAPSHOT_ROOT
    d = root / f"code_{tree[:16]}"
    live = str(LIVE_ROOT if src_root is None else src)
    if not d.exists():
        tmp = root / f".code_{tree[:16]}.tmp{os.getpid()}"
        if tmp.exists():
            shutil.rmtree(tmp)
        for rel in files:
            (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / rel, tmp / rel)
        (tmp / SNAPSHOT_MARKER).write_text(json.dumps(
            {"live_root": live, "tree_sha256": tree, "n_files": len(files),
             "created": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))
        for f in tmp.rglob("*"):
            os.chmod(f, 0o555 if f.is_dir() else 0o444)
        os.rename(tmp, d)
        os.chmod(d, 0o555)
    block = {"dir": str(d), "tree_sha256": tree, "files": files, "marker_sha256": sha_file(d / SNAPSHOT_MARKER),
             "live_root": json.loads((d / SNAPSHOT_MARKER).read_text())["live_root"]}
    verify_snapshot({"code_snapshot": block}, require_running=False)
    return block


def verify_snapshot(rec: dict, *, require_running: bool = True) -> Path:
    """The record's snapshot must hold exactly the listed files with the listed hashes (and its marker); with
    ``require_running`` the running code tree must BE that snapshot. The live tree is never looked at."""
    cs = rec.get("code_snapshot") or {}
    if not cs.get("dir") or not cs.get("files"):
        raise SingleLookError("record has no code_snapshot block")
    d = Path(cs["dir"])
    if not d.is_dir():
        raise SingleLookError(f"code snapshot {d} does not exist")
    if require_running and d.resolve() != paths.REPO_ROOT.resolve():
        raise SingleLookError(f"not running from the pinned code snapshot {d} (running tree: {paths.REPO_ROOT})")
    present, listed = _snapshot_files(d), set(cs["files"])
    if present != listed:
        raise SingleLookError(f"code snapshot file set changed: unlisted {sorted(present - listed)[:5]}, "
                              f"missing {sorted(listed - present)[:5]}")
    bad = [r for r, h in cs["files"].items() if sha_file(d / r) != h]
    if bad:
        raise SingleLookError(f"code snapshot files changed: {bad[:5]}")
    if _tree_sha(cs["files"]) != cs.get("tree_sha256"):
        raise SingleLookError("code snapshot tree hash does not match its file list")
    mk = d / SNAPSHOT_MARKER
    if not mk.is_file() or sha_file(mk) != cs.get("marker_sha256"):
        raise SingleLookError("code snapshot marker changed")
    return d


# --------------------------------------------------------------------------- data pins
def content_pin(loader_dir: str, files=()) -> str:
    """Content hash of a processed loader directory: the listed files, or every file of the directory (sorted) when
    ``files`` is empty — the French extract's file set is not known before the pull ends."""
    root = paths.PROCESSED / loader_dir
    names = sorted(map(str, files)) if files else sorted(
        str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())
    h = hashlib.sha256()
    for f in names:
        h.update(f"{f}\t{sha_file(root / f)}\n".encode())
    return h.hexdigest()


def locked_store_pin() -> dict:
    """Pin of the locked store WITHOUT reading one locked value: the fetch manifest, the lock file, the codes file
    and the extractor's markers, each by sha256, plus the number of stored response files."""
    out: dict = {}
    mf = paths.MANIFESTS / "naiades_f_fetch.jsonl"
    out["fetch_manifest_sha256"] = sha_file(mf) if mf.is_file() else None
    for rel in (F.LOCK_FILE, F.CODES_FILE, F.SPLIT_FILE):
        p = LIVE_ROOT / rel
        out[Path(rel).name] = sha_file(p) if p.is_file() else None
    store = F.locked_dir()
    out["stored_response_files"] = sum(1 for _ in store.rglob("*.csv.gz")) if store.is_dir() else 0
    ex = {}
    for m in sorted(F.unlocked_dir().glob("EXTRACT_*.json")) if F.unlocked_dir().is_dir() else []:
        ex[m.name] = sha_file(m)
    out["extract_markers"] = ex
    return out


def make_data_pins() -> dict:
    out = {}
    for role, (manifest, ldir, files) in DATA_PINS.items():
        mf = paths.MANIFESTS / f"{manifest}.json"
        if not mf.is_file():                                   # the French pull's manifest is a .jsonl
            mf = paths.MANIFESTS / f"{manifest}.jsonl"
        out[role] = {"manifest": manifest, "manifest_sha256": sha_file(mf) if mf.is_file() else None,
                     "loader_dir_rel": ldir, "files": list(files), "content_sha256": content_pin(ldir, files)}
    out["locked_store"] = locked_store_pin()
    return out


def verify_data_pins(rec: dict) -> dict:
    pins = rec.get("data_snapshots") or {}
    bad = []
    for role, (manifest, _ldir, _files) in DATA_PINS.items():
        pin = pins.get(role)
        if not pin:
            bad.append(f"{role}: no pin")
            continue
        mf = paths.MANIFESTS / f"{manifest}.json"
        if not mf.is_file():
            mf = paths.MANIFESTS / f"{manifest}.jsonl"
        if pin.get("manifest_sha256") is not None and (not mf.is_file() or sha_file(mf) != pin["manifest_sha256"]):
            bad.append(f"{role}: manifest {manifest} changed")
        if content_pin(pin["loader_dir_rel"], pin["files"]) != pin["content_sha256"]:
            bad.append(f"{role}: content changed")
    want = pins.get("locked_store")
    if not want:
        bad.append("locked_store: no pin")
    else:
        got = locked_store_pin()
        for k, v in want.items():
            if got.get(k) != v:
                bad.append(f"locked_store: {k} changed")
    if bad:
        raise SingleLookError(f"data pins do not match: {bad}")
    return {r: pins[r].get("content_sha256") for r in DATA_PINS}


# --------------------------------------------------------------------------- freeze
def load_freeze(freeze_file: Path | None = None, *, require_running: bool = True, registry_path=None,
                repo=None) -> dict:
    """The lead-written FREEZE file only (fixed path); never the candidate record. Gates first, then the record:
    it must equal the candidate on every key except :data:`FREEZE_ONLY_KEYS`, its scoring-code hash must match and
    its code snapshot must verify."""
    assert_gates(registry_path, repo)
    ff = Path(freeze_file) if freeze_file is not None else FREEZE_FILE
    if ff.resolve() == CANDIDATE_FILE.resolve():
        raise SingleLookError("the candidate record is never accepted; the lead writes bioassess_f_freeze.json")
    if not ff.is_file():
        raise SingleLookError(f"freeze file {ff} does not exist (the lead has not frozen M5-F)")
    rec = json.loads(ff.read_text())
    missing = [k for k in FREEZE_KEYS if not rec.get(k)]
    if missing:
        raise SingleLookError(f"freeze file lacks {missing}")
    if rec["status"] != "frozen":
        raise SingleLookError("freeze file status is not 'frozen' (a candidate record?)")
    if int(rec["holm_family"]) != HOLM_FAMILY:
        raise SingleLookError(f"freeze record's Holm family is {rec['holm_family']}, the protocol's is {HOLM_FAMILY}")
    if not CANDIDATE_FILE.is_file() or sha_file(CANDIDATE_FILE) != rec["candidate_sha256"]:
        raise SingleLookError("freeze record does not match the candidate record it was made from")
    cand = json.loads(CANDIDATE_FILE.read_text())
    diff = sorted(k for k in set(cand) | set(rec) if k not in FREEZE_ONLY_KEYS and cand.get(k) != rec.get(k))
    if diff:
        raise SingleLookError(f"freeze record differs from the candidate record in {diff[:10]}")
    if rec["scoring_code_sha256"] != scoring_code_sha256():
        raise SingleLookError("scoring code changed since the freeze")
    verify_snapshot(rec, require_running=require_running)
    rec["_path"], rec["_sha256"] = str(ff), sha_file(ff)
    return rec


# --------------------------------------------------------------------------- registry
def registry_rows(experiment: str = EXPERIMENT, registry_path=None) -> list[dict]:
    from sentinel.core.registry import read_registry

    return [r for r in read_registry(_reg(registry_path)) if r.get("experiment") == experiment]


NON_SCORING_METRICS = ("look_claimed", "predictions_sealed", "look_aborted")


def scoring_rows(registry_path=None) -> list[dict]:
    return [r for r in registry_rows(EXPERIMENT, registry_path) if r.get("metric") not in NON_SCORING_METRICS]


def sealed_rows(registry_path=None) -> list[dict]:
    return [r for r in registry_rows(EXPERIMENT, registry_path) if r.get("metric") == "predictions_sealed"]


def _log(registry_path, **kw):
    from sentinel.core.registry import log_result

    return log_result(workstream="bioassess", experiment=EXPERIMENT, model="m5f_test_look",
                      registry_path=_reg(registry_path), **kw)


# --------------------------------------------------------------------------- claim
def claim(rec: dict, authorised_by: str, run_dir: Path, *, root: Path | None = None, registry_path=None) -> dict:
    """Open the one look. Refuses when any scoring row or the marker exists; the marker is O_EXCL and 0444."""
    d = look_dir(root)
    if scoring_rows(registry_path) or (d / "SCORED.json").exists():
        raise SingleLookError(f"the M5-F look is spent ({EXPERIMENT} scoring rows or SCORED.json exist)")
    me = {"claimed": time.strftime("%Y-%m-%dT%H:%M:%S"), "authorised_by": authorised_by, "pid": os.getpid(),
          "host": socket.gethostname(), "run_dir": str(run_dir), "freeze_file": rec.get("_path"),
          "freeze_sha256": rec.get("_sha256"), "code_snapshot_dir": (rec.get("code_snapshot") or {}).get("dir"),
          "holm_family": HOLM_FAMILY}
    try:
        excl_write(d / "F_TEST_LOOK.json", me)
    except FileExistsError as e:
        raise SingleLookError(f"the M5-F look was already claimed ({d / 'F_TEST_LOOK.json'})") from e
    _log(registry_path, metric="look_claimed", value=1.0, split="M5-F claim (single pass)",
         notes=f"authorised by {authorised_by}", extra=me)
    return me


def open_claim(root: Path | None = None) -> dict | None:
    d = look_dir(root)
    if not (d / "F_TEST_LOOK.json").is_file() or (d / "SCORED.json").exists():
        return None
    return json.loads((d / "F_TEST_LOOK.json").read_text())


def is_sealed(root: Path | None = None, registry_path=None) -> bool:
    return bool((look_dir(root) / "PREDICTIONS_SAVED.json").exists() or sealed_rows(registry_path))


def require_open_claim(root: Path | None = None, registry_path=None, *, run_dir: Path | None = None,
                       freeze_sha256: str | None = None) -> dict:
    c = open_claim(root)
    if c is None:
        raise SingleLookError("no open, unscored M5-F look claim")
    if run_dir is not None and c.get("run_dir") != str(run_dir):
        raise SingleLookError(f"the open claim belongs to {c.get('run_dir')}, not {run_dir}")
    if freeze_sha256 is not None and c.get("freeze_sha256") != freeze_sha256:
        raise SingleLookError("the open claim was made from a different freeze record")
    if is_sealed(root, registry_path):
        raise SingleLookError("the predictions are sealed: no unit may be written or used")
    return c


def mark_inputs(info: dict, *, root: Path | None = None) -> None:
    try:
        excl_write(look_dir(root) / "INPUTS.json", info)
    except FileExistsError as e:
        raise SingleLookError("the label-free inputs of this look were already written") from e


def inputs_info(root: Path | None = None) -> dict:
    f = look_dir(root) / "INPUTS.json"
    if not f.is_file():
        raise SingleLookError("the label-free input bundle of this look does not exist yet (finish the claim)")
    return json.loads(f.read_text())


# --------------------------------------------------------------------------- write-once units
def unit_dir(run_dir: Path, key: str) -> Path:
    return Path(run_dir) / "units" / key


def unit_exists(run_dir: Path, key: str) -> bool:
    return (unit_dir(run_dir, key) / "unit.json").is_file()


def unit_write(run_dir: Path, key: str, df, meta: dict) -> bool:
    """Write one unit under a temporary name and move it into place. Returns False when another chunk wrote it
    first; an existing unit is never replaced."""
    d = unit_dir(run_dir, key)
    if unit_exists(run_dir, key):
        return False
    tmp = d.with_name(f".tmp_{key}_{socket.gethostname()}_{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    rec = dict(meta, key=key, written=time.strftime("%Y-%m-%dT%H:%M:%S"))
    if df is not None:
        p = tmp / "pred.parquet"
        df.to_parquet(p)
        rec["sha256"] = sha_file(p)
        os.chmod(p, 0o444)
    (tmp / "unit.json").write_text(json.dumps(rec, indent=1, default=str))
    os.chmod(tmp / "unit.json", 0o444)
    d.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.rename(tmp, d)
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)
        return False
    return True


def unit_read(run_dir: Path, key: str):
    """(frame or None, meta) of a finished unit, its file re-verified against the hash in its own record."""
    import pandas as pd

    d = unit_dir(run_dir, key)
    if not (d / "unit.json").is_file():
        raise SingleLookError(f"unit {key} does not exist")
    meta = json.loads((d / "unit.json").read_text())
    p = d / "pred.parquet"
    if not p.is_file():
        return None, meta
    if sha_file(p) != meta.get("sha256"):
        raise SingleLookError(f"unit {key} changed on disk")
    return pd.read_parquet(p), meta


def unit_lock(run_dir: Path, key: str) -> bool:
    """Take the non-blocking lock of one unit, so parallel chunks never fit the same unit twice."""
    d = Path(run_dir) / "locks"
    d.mkdir(parents=True, exist_ok=True)
    fh = open(d / f"{key}.lock", "a+")        # noqa: SIM115  (the handle holds the flock until unit_unlock)
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        return False
    _LOCKS[(str(run_dir), key)] = fh
    return True


_LOCKS: dict = {}


def unit_unlock(run_dir: Path, key: str) -> None:
    fh = _LOCKS.pop((str(run_dir), key), None)
    if fh is not None:
        fcntl.flock(fh, fcntl.LOCK_UN)
        fh.close()


# --------------------------------------------------------------------------- seal
def _verify_sealed_dir(ref: dict) -> Path:
    d = Path(ref["dir"])
    sums = d / "SHA256SUMS"
    if not sums.is_file() or sha_file(sums) != ref["sha256sums"]:
        raise SingleLookError("the sealed predictions' SHA256SUMS changed or is missing")
    listed = {}
    for ln in sums.read_text().splitlines():
        if ln.strip():
            h, rel = ln.split(None, 1)
            listed[rel.strip()] = h
    present = {str(p.relative_to(d)) for p in d.rglob("*") if p.is_file() and p.name != "SHA256SUMS"}
    if present != set(listed):
        raise SingleLookError("the sealed prediction file set changed")
    bad = [r for r, h in listed.items() if sha_file(d / r) != h]
    if bad:
        raise SingleLookError(f"sealed prediction files changed: {bad[:5]}")
    return d


def seal_predictions(pred_dir: Path, *, root: Path | None = None, registry_path=None) -> dict:
    """Seal once: every file 0444, ``SHA256SUMS``, one ``predictions_sealed`` registry row, then the O_EXCL
    ``PREDICTIONS_SAVED.json``. If a crash fell between the row and the marker, the same seal is completed."""
    marker = look_dir(root) / "PREDICTIONS_SAVED.json"
    d = Path(pred_dir)
    rows = sealed_rows(registry_path)
    if rows and marker.is_file():
        raise SingleLookError("the predictions of this look are already sealed")
    files = sorted(p for p in d.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    if not files:
        raise SingleLookError("there is nothing to seal")
    for p in files:
        os.chmod(p, 0o444)
    text = "".join(f"{sha_file(p)}  {p.relative_to(d)}\n" for p in files)
    sums = d / "SHA256SUMS"
    if sums.exists():
        os.chmod(sums, 0o644)
    sums.write_text(text)
    os.chmod(sums, 0o444)
    ref = {"dir": str(d), "n_files": len(files), "sha256sums": sha_file(sums),
            "sealed": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if not rows:
        _log(registry_path, metric="predictions_sealed", value=float(len(files)), split="M5-F sealed predictions",
             extra=ref)
    if not marker.is_file():
        excl_write(marker, ref)
    return ref


def check_sealed(*, root: Path | None = None, registry_path=None, allow_scored: bool = False) -> Path:
    """The sealed predictions, verified file by file. Every later phase starts here."""
    d = look_dir(root)
    if not (d / "PREDICTIONS_SAVED.json").is_file():
        raise SingleLookError("PREDICTIONS_SAVED.json missing: run the seal command again to complete the sealing")
    if not allow_scored and (d / "SCORED.json").is_file():
        raise SingleLookError("this look is already scored")
    rows = sealed_rows(registry_path)
    if not rows:
        raise SingleLookError("no predictions_sealed registry row for this look")
    return _verify_sealed_dir(json.loads((d / "PREDICTIONS_SAVED.json").read_text()))


# --------------------------------------------------------------------------- scoring
def _scoring_marks(root: Path | None = None) -> list[Path]:
    d = look_dir(root)
    out = [d / "SCORING_STARTED.json"] if (d / "SCORING_STARTED.json").is_file() else []
    return out + sorted(d.glob("RESCORE_*.json"))


def begin_scoring(authorised_by: str, run_dir: Path, *, rescore: bool = False, root: Path | None = None,
                  registry_path=None) -> Path:
    """Open the scoring phase for THIS process. The seal must verify. The first call writes the O_EXCL
    ``SCORING_STARTED.json``; a second ``--score`` is refused (no resume). ``rescore`` starts again from the
    sealed predictions and writes ``RESCORE_<n>.json``."""
    c = open_claim(root)
    if c is None or c.get("run_dir") != str(run_dir):
        raise SingleLookError("scoring needs the claimed, unscored look of this run directory")
    pred_dir = check_sealed(root=root, registry_path=registry_path)
    if scoring_rows(registry_path):
        raise SingleLookError("scoring rows for this look already exist: no scoring run may write again")
    me = {"pid": os.getpid(), "host": socket.gethostname(), "authorised_by": authorised_by,
          "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "run_dir": str(run_dir)}
    marks = _scoring_marks(root)
    if not rescore:
        try:
            excl_write(look_dir(root) / "SCORING_STARTED.json", me)
        except FileExistsError as e:
            raise SingleLookError("scoring was already started: it is never resumed (use --rescore-from-saved, "
                                  "which starts again from the sealed predictions)") from e
    else:
        if not marks:
            raise SingleLookError("--rescore-from-saved needs a scoring run that was started and did not finish")
        excl_write(look_dir(root) / f"RESCORE_{len(marks)}.json", me)
    return pred_dir


def require_scoring(root: Path | None = None, registry_path=None, repo=None) -> Path:
    """The one gate a French LABEL read passes: the stamp and the deviations stamp, the lead's **G4** row, an open
    claim of this look, a verified seal and an open scoring phase. Every label loader calls it first."""
    try:
        F.assert_stamped(registry_path, repo)
    except F.StampError as e:
        raise SingleLookError(f"gate refused the label read: {e}") from e
    assert_deviations_stamped(registry_path, repo)
    try:
        F.assert_g4(registry_path, repo)
    except F.StampError as e:
        raise SingleLookError(f"gate G4: no French chemistry value is read before the lead's G4 stamp ({e})") from e
    if open_claim(root) is None:
        raise SingleLookError("labels load only inside the open, unscored M5-F look")
    pred_dir = check_sealed(root=root, registry_path=registry_path)
    if not _scoring_marks(root):
        raise SingleLookError("labels load only after sealing, inside the scoring phase")
    return pred_dir


def flush_rows(pending: Path, *, registry_path=None) -> int:
    """Append every prepared scoring row to the registry in ONE locked write (the commit point of the look)."""
    from sentinel.core.registry import code_state

    rows = [json.loads(l) for l in Path(pending).read_text().splitlines() if l.strip()]
    if not rows:
        return 0
    if scoring_rows(registry_path):
        raise SingleLookError("scoring rows for this look already exist: no second append")
    reg = _reg(registry_path)
    reg.parent.mkdir(parents=True, exist_ok=True)
    state = code_state()
    with open(reg, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            for r in rows:
                r.setdefault("code_state", state)
                fh.write(json.dumps(r, default=str) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    return len(rows)


def record_abort(exc: BaseException, *, root: Path | None = None, registry_path=None) -> None:
    """Any stop of a scoring process — exception, SIGTERM, KeyboardInterrupt — is recorded, never silent."""
    rec = {"when": time.strftime("%Y-%m-%dT%H:%M:%S"), "pid": os.getpid(), "host": socket.gethostname(),
           "error": f"{type(exc).__name__}: {exc}"[:2000]}
    d = look_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    n = len(list(d.glob("ABORTED_*.json"))) + 1
    try:
        excl_write(d / f"ABORTED_{n}_{os.getpid()}.json", rec)
    finally:                                                   # the row is written even if the marker exists
        _log(registry_path, metric="look_aborted", value=1.0, split="M5-F abort", notes=rec["error"][:500],
             extra=rec)


def mark_scored(summary: dict, *, root: Path | None = None) -> None:
    excl_write(look_dir(root) / "SCORED.json", {"scored": time.strftime("%Y-%m-%dT%H:%M:%S"), **summary})
