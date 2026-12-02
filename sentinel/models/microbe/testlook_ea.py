# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Single-look guard of the EA transfer look ``M3E/test`` (M3E protocol §5; amendment §9; deviations file 02 §5).

Same hardening as the NEON guard ``sentinel/models/microbe/testlook.py`` (campaign rule 7), with these EA rules:

1. **The label file is readable only inside the scoring window.** :func:`label_file` requires a claim held by this
   pid and host under this freeze (a real freeze digest; ``None`` is refused), a sealed folder that passes
   :func:`check_sealed` (digest, registry sealed row, no unlisted or modified file), no ``SCORED.json`` and no
   scoring row anywhere the guard can see, and the file at the frozen path with the frozen byte size, md5 and
   sha256. No other public function of this module returns the label path.
2. **The label pin is verified before the claim.** :func:`claim` verifies the pin; a wrong, missing or mis-cased pin
   is found before anything is burned. Digests are compared case-insensitively at every point.
3. **A claim needs an empty look directory.** Any file already under the look directory — a state file, a stray
   prediction, anything — refuses the claim (re-review finding B4: a test stub once sat at the predictions path).
4. **Sealing requires the open claim** held by this pid and host under this freeze (:func:`seal_predictions`), and
   is recoverable: the order is ``SHA256SUMS`` → registry sealed row → ``PREDICTIONS_SAVED.json``; a retry after a
   failure between those steps verifies the existing ``SHA256SUMS`` against the files and completes the missing
   steps without a second row.
5. **The no-rescore check sees every row the guard recognises** (:func:`scoring_rows`): every experiment name in
   :data:`TEST_EXPERIMENTS` and every split starting ``M3E/`` or ``ea_england``, whatever experiment it was logged
   under, after dropping rows that a later recognised row ``supersedes``. Label-free pre-look rows
   (:data:`PRE_LOOK_METRICS`, named in deviations file 02 §5.3) are not scoring rows and do not block the claim; a
   stray pre-look row is retracted by a lead-written row with metric ``retracted`` that supersedes it.
6. **The ids freeze is pinned and must have come first.** ``docs/preregistration/microbe_ea_ids.json`` must exist,
   be mode 0444 and match ``ids_sha256``; the design-A facts fixed by deviations file 02 §4.1 (``design = "A"``,
   ``h4 = "not_run"``, ``groups_scored = 22``) and the confirmatory-determinand list must be present and identical in
   the freeze and in the ids file.
7. **Firewall (M3E §6).** The label path must be outside the repository, the data root and the runs root; a file
   named like the label file inside the predictions folder refuses sealing.
8. **No freeze without the driver.** :func:`load_freeze` refuses while ``scripts/eval/microbe_ea_final.py`` is
   missing, so the import-closure hash is never computed over an incomplete scorer.

Known blind spots (not guarantees; see the review brief): a row logged under another ``workstream`` than
:data:`WORKSTREAM`, or under an unlisted experiment with a split not starting ``M3E/`` / ``ea_england``, or a scoring
result logged under a :data:`SETUP_METRICS` name, is invisible to this guard. The driver must not write such rows.

Driver obligations (``scripts/eval/microbe_ea_final.py``, not yet written; reviewed separately when it exists):
call order :func:`load_freeze` → :func:`verify_data_pins` → :func:`verify_artifacts` → :func:`claim` → predictions →
:func:`seal_predictions` → :func:`label_file` → scoring rows → :func:`mark_scored`; ``BaseException`` → :func:`abort`;
every scoring row logged with ``workstream`` :data:`WORKSTREAM`, ``experiment`` in :data:`TEST_EXPERIMENTS` **or** a
split starting ``M3E/``, and a metric outside :data:`SETUP_METRICS`.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import time
from pathlib import Path

from sentinel.core import paths
from sentinel.models.microbe import testlook as TL

WORKSTREAM = TL.WORKSTREAM
ProtectedDataError = TL.ProtectedDataError

FREEZE_DIR = paths.REPO_ROOT / "docs" / "preregistration"
CODE_ROOT = paths.REPO_ROOT
FREEZE_NAME = "FREEZE_microbe_ea.json"
CANDIDATE_NAME = "FREEZE_microbe_ea_candidate.json"
IDS_NAME = "microbe_ea_ids.json"
NOT_FREEZE_MARKERS = TL.NOT_FREEZE_MARKERS
FREEZE_KEYS = ("created", "status", "authorised_by", "ids_sha256", "scoring_code_sha256", "models", "comparators",
               "looks", "data_snapshots", "artifacts", "label_file", "design")
LOOKS = ("M3E/test",)
TEST_EXPERIMENTS = ("M3E/test", "microbe_ea_test")
SPLIT_PREFIXES = ("M3E/", "ea_england")
# Rows of the look that are not scores. USED_METRICS mean the look was used (they block a new claim);
# PRE_LOOK_METRICS are the label-free rows of deviations file 02 §5.3 (ids freeze, power bound, label pin, count-only
# script) and the lead's retraction of a stray row; they do not block it.
USED_METRICS = ("look_claimed", "predictions_sealed", "look_aborted")
PRE_LOOK_METRICS = ("ids_frozen", "power_bounded", "label_pinned", "counts_only", "retracted")
SETUP_METRICS = USED_METRICS + PRE_LOOK_METRICS
# Pins of amendment §9.1, written 2026-11-10 from the Zenodo record metadata before any download. A freeze whose
# label_file block disagrees with them is refused; the sha256 is computed at download and pinned in the freeze.
LABEL_NAME = "water_chem.csv"
LABEL_SIZE = 309159
LABEL_MD5 = "39cf8a63480a8b1e872e329cc7839a6e"
# Deviations file 02 §4.2: the added family and the registered analysis.
ADDED_DETERMINANDS = ("log_tp", "log_doc", "log_sc", "do", "ph", "log_cl", "do_sat", "log_nh4")
REGISTERED_HEAD = "log_no3"
# Scoring entry points: their sentinel.* import closure is hashed (plus package __init__ files).
ENTRY_POINTS = ("scripts/eval/microbe_ea_final.py", "sentinel/models/microbe/testlook_ea.py",
                "scripts/data/download_ea_biofilm.py")
REQUIRED_ENTRY_POINTS = ("scripts/eval/microbe_ea_final.py",)
FROZEN_GLOBS = ("sentinel/models/microbe/*.py", "configs/microbe/*.yaml", "scripts/data/download_ea_biofilm.py",
                "scripts/data/microbe_ea_partition.py", "docs/preregistration/microbe_ea_protocol.md",
                "docs/preregistration/microbe_arch_v2_amendment.md",
                "docs/preregistration/microbe_arch_v2_deviations_02.md", "docs/preregistration/microbe_ea_ids.json")

sha_file = TL.sha_file


def md5_file(p) -> str:
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _hex(s, n: int) -> str | None:
    """Lower-case hex digest of length ``n``, or None if ``s`` is not one."""
    s = str(s or "").strip().lower()
    return s if len(s) == n and all(c in "0123456789abcdef" for c in s) else None


# --------------------------------------------------------------------------- code hash
def frozen_files(root: Path | None = None) -> list[str]:
    root = Path(root) if root else CODE_ROOT
    files = set(TL.import_closure(root, ENTRY_POINTS))
    for g in FROZEN_GLOBS:
        files |= {str(f.relative_to(root)) for f in root.glob(g) if f.is_file()}
    return sorted(files)


def scoring_code_sha256(root: Path | None = None) -> str:
    root = Path(root) if root else CODE_ROOT
    h = hashlib.sha256()
    for rel in frozen_files(root):
        h.update(rel.encode())
        h.update((root / rel).read_bytes())
    return h.hexdigest()


# --------------------------------------------------------------------------- freeze
def _inside(p: Path, parent: Path) -> bool:
    try:
        p.relative_to(parent)
        return True
    except ValueError:
        return False


def _outside_all_roots(p: Path) -> bool:
    r = p.resolve()
    for root in (paths.REPO_ROOT, paths.DATA_ROOT, paths.RUNS_ROOT):
        if r == Path(root).resolve() or _inside(r, Path(root).resolve()):
            return False
    return True


def ids_file() -> Path:
    return Path(FREEZE_DIR) / IDS_NAME


def load_ids(freeze: dict | None = None) -> dict:
    """The frozen ids file: must exist, be mode 0444 and, when a freeze is given, match its ``ids_sha256``."""
    f = ids_file()
    if not f.is_file():
        raise ProtectedDataError(f"{f} does not exist: the ids freeze precedes every EA label (M3E §2.5, dev02 §5.3)")
    if os.stat(f).st_mode & 0o777 != 0o444:
        raise ProtectedDataError(f"{f} is not mode 0444: the ids file is frozen once and never edited")
    if freeze is not None:
        want = _hex(freeze.get("ids_sha256"), 64)
        if want is None or sha_file(f) != want:
            raise ProtectedDataError(f"{f} does not match the freeze (ids_sha256 mismatch or malformed)")
    try:
        rec = json.loads(f.read_text())
    except ValueError as e:
        raise ProtectedDataError(f"{f} is not valid JSON: {e}") from e
    if not isinstance(rec, dict):
        raise ProtectedDataError(f"{f} must be a JSON object")
    return rec


def _design_facts_ok(d: dict) -> bool:
    return d.get("design") == "A" and d.get("h4") == "not_run" and d.get("groups_scored") == 22


def _check_design(fr: dict, ids: dict) -> None:
    d = fr["design"]
    if not isinstance(d, dict) or not _design_facts_ok(d):
        raise ProtectedDataError("freeze 'design' must be {design: 'A', h4: 'not_run', groups_scored: 22, ...} "
                                 "(deviations file 02 §4.1; rulings I-01, A2/OQ6)")
    if not _design_facts_ok(ids):
        raise ProtectedDataError("the ids file must record design = 'A', h4 = 'not_run' and groups_scored = 22, "
                                 "fixed before any label (deviations file 02 §5.3)")
    conf = d.get("confirmatory_determinands")
    if not isinstance(conf, list) or not conf or not set(conf) <= set(ADDED_DETERMINANDS):
        raise ProtectedDataError(f"confirmatory_determinands must be a non-empty subset of {ADDED_DETERMINANDS}")
    fixed = ids.get("confirmatory_determinands")
    if not isinstance(fixed, list) or sorted(fixed) != sorted(conf):
        raise ProtectedDataError("the freeze's confirmatory determinands differ from those fixed label-free in the "
                                 "ids file (deviations file 02 §0, §5.3)")


def _check_label_block(fr: dict) -> None:
    lb = fr["label_file"]
    if not isinstance(lb, dict):
        raise ProtectedDataError("freeze 'label_file' must be an object {path, size, md5, sha256}")
    if lb.get("size") != LABEL_SIZE or _hex(lb.get("md5"), 32) != LABEL_MD5:
        raise ProtectedDataError(f"label_file pins must be size {LABEL_SIZE} and md5 {LABEL_MD5} (amendment §9.1)")
    sha = _hex(lb.get("sha256"), 64)
    if sha is None:
        raise ProtectedDataError("label_file.sha256 must be the 64-hex digest computed at download (OQ7)")
    lb["sha256"] = sha                               # normalised once; every later comparison uses this value
    lb["md5"] = LABEL_MD5
    p = Path(str(lb.get("path", "")))
    if not p.is_absolute() or p.name != LABEL_NAME:
        raise ProtectedDataError(f"label_file.path must be an absolute path to {LABEL_NAME}")
    if not _outside_all_roots(p):
        raise ProtectedDataError("the label file must live outside the repository, the data root and the runs root "
                                 "(firewall, M3E §6; amendment §9.1 'its own empty directory')")


def load_freeze(freeze_file=None, *, check_code: bool = True) -> dict:
    ff = Path(freeze_file) if freeze_file is not None else Path(FREEZE_DIR) / FREEZE_NAME
    if ff.name != FREEZE_NAME or ff.resolve().parent != Path(FREEZE_DIR).resolve():
        raise ProtectedDataError(f"{ff} is not the M3E freeze: only {Path(FREEZE_DIR) / FREEZE_NAME} (lead-written) "
                                 "unlocks the EA look")
    if not ff.is_file():
        raise ProtectedDataError(f"freeze file {ff} does not exist")
    try:
        fr = json.loads(ff.read_text())
    except ValueError as e:
        raise ProtectedDataError(f"{ff} is not valid JSON: {e}") from e
    if not isinstance(fr, dict):
        raise ProtectedDataError(f"{ff} must be a JSON object")
    marked = [k for k in NOT_FREEZE_MARKERS if k in fr]
    if marked or str(fr.get("status", "")).upper() != "FROZEN" or not fr.get("authorised_by"):
        raise ProtectedDataError(f"{ff}: needs status 'FROZEN', a lead 'authorised_by' and no candidate marker {marked}")
    missing = [k for k in FREEZE_KEYS if not fr.get(k)]
    if missing:
        raise ProtectedDataError(f"{ff} lacks required keys {missing}")
    absent = [e for e in REQUIRED_ENTRY_POINTS if not (Path(CODE_ROOT) / e).is_file()]
    if absent:
        raise ProtectedDataError(f"scoring entry points missing {absent}: no EA freeze before the scorer exists")
    ids = load_ids(fr)
    _check_design(fr, ids)
    _check_label_block(fr)
    if not isinstance(fr["looks"], dict) or any(k not in LOOKS for k in fr["looks"]):
        raise ProtectedDataError(f"freeze 'looks' must be an object with keys from {LOOKS}")
    if check_code and fr["scoring_code_sha256"] != scoring_code_sha256():
        raise ProtectedDataError("scoring code changed since the freeze (scoring_code_sha256 mismatch)")
    fr["_path"] = str(ff)
    fr["_sha256"] = sha_file(ff)
    return fr


verify_data_pins = TL.verify_data_pins
verify_artifacts = TL.verify_artifacts


def _freeze_sha(freeze: dict) -> str:
    """The loaded freeze's own digest; a freeze dict without one (``_sha256`` missing or None) is refused, so the
    freeze tie can never be silently disabled."""
    sha = _hex((freeze or {}).get("_sha256"), 64)
    if sha is None:
        raise ProtectedDataError("the freeze dict carries no _sha256: pass the dict returned by load_freeze")
    return sha


def _verify_label_pin(freeze: dict) -> Path:
    """Private: the label file is at the frozen path, outside every project root, with the frozen byte size, md5 and
    sha256. Hashing bytes reads no value. Callers: :func:`claim` and :func:`label_file` only."""
    lb = freeze["label_file"]
    p = Path(lb["path"])
    if not _outside_all_roots(p):
        raise ProtectedDataError("the label file path is inside a project root (firewall)")
    if not p.is_file():
        raise ProtectedDataError(f"label file {p} missing")
    if os.stat(p).st_size != LABEL_SIZE:
        raise ProtectedDataError(f"label file size {os.stat(p).st_size} != pinned {LABEL_SIZE}")
    if sha_file(p) != _hex(lb["sha256"], 64) or md5_file(p) != LABEL_MD5:
        raise ProtectedDataError("label file sha256/md5 differ from the freeze pins")
    return p


# --------------------------------------------------------------------------- registry
def is_test_row(r: dict) -> bool:
    split = str(r.get("split", ""))
    return r.get("experiment") in TEST_EXPERIMENTS or any(split.startswith(p) for p in SPLIT_PREFIXES)


def test_rows() -> list[dict]:
    """Every registry row of the EA look the guard recognises, under any experiment name or split prefix, minus the
    rows that a later recognised row ``supersedes`` (campaign rule: never aggregate a retracted row)."""
    rows = [r for r in TL._registry_rows() if is_test_row(r)]
    superseded = {r.get("supersedes") for r in rows if r.get("supersedes")}
    return [r for r in rows if r.get("id") not in superseded]


def scoring_rows() -> list[dict]:
    return [r for r in test_rows() if r.get("metric") not in SETUP_METRICS]


def used_rows() -> list[dict]:
    """Rows that mean the look was claimed, sealed, aborted or scored — a new claim is refused if any exists."""
    return [r for r in test_rows() if r.get("metric") not in PRE_LOOK_METRICS]


def assert_no_scoring_rows(look: str) -> None:
    n = scoring_rows()
    if n:
        raise ProtectedDataError(f"{look}: {len(n)} scoring rows already in the registry (under "
                                 f"{sorted({r.get('experiment') for r in n})}) — re-scoring refused")


def _log(look, metric, value, **extra):
    from sentinel.core.registry import log_result

    log_result(workstream=WORKSTREAM, experiment=look, model="microbe_ea_test_look", metric=metric,
               value=float(value), split=f"{look} single pass", config={"look": look}, extra=extra,
               data_manifests=["microbe_wq", "ea_biofilm"])


# --------------------------------------------------------------------------- claim / access
def look_dir(look: str) -> Path:
    if look not in LOOKS:
        raise ProtectedDataError(f"unknown look {look!r}")
    return paths.RUNS_ROOT / "microbe" / "test_looks" / look.replace("/", "_")


def _state(look: str) -> dict:
    d = look_dir(look)
    return {k: (d / f).exists() for k, f in (("claimed", "TEST_LOOK.json"), ("sealed", "PREDICTIONS_SAVED.json"),
                                             ("scored", "SCORED.json"), ("aborted", "ABORTED.json"))}


def _entries(look: str) -> list[str]:
    d = look_dir(look)
    return sorted(str(p.relative_to(d)) for p in d.rglob("*")) if d.exists() else []


def claim(look: str, freeze: dict) -> dict:
    if look not in freeze.get("looks", {}):
        raise ProtectedDataError(f"the freeze has no block for {look}")
    fsha = _freeze_sha(freeze)
    rows = used_rows()
    if rows:
        raise ProtectedDataError(f"registry already holds {len(rows)} M3E look rows — the EA look was used")
    present = _entries(look)
    if present:
        raise ProtectedDataError(f"{look}: the look directory is not empty ({present[:5]}); a claim needs an empty "
                                 "directory (re-review B4: a stray file at the predictions path would be sealed)")
    _verify_label_pin(freeze)                                  # before the claim: a bad pin never burns the look
    rec = {"look": look, "freeze_file": freeze["_path"], "freeze_sha256": fsha,
           "scoring_code_sha256": freeze["scoring_code_sha256"], "ids_sha256": freeze["ids_sha256"],
           "label_sha256": freeze["label_file"]["sha256"], "claimed": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "pid": os.getpid(), "host": socket.gethostname()}
    try:
        TL._excl_write(look_dir(look) / "TEST_LOOK.json", rec)
    except FileExistsError as e:
        raise ProtectedDataError(f"{look}: already claimed ({look_dir(look) / 'TEST_LOOK.json'})") from e
    _log(look, "look_claimed", 1.0, freeze_sha256=fsha, ids_sha256=freeze["ids_sha256"])
    return rec


def _claim_record(look: str) -> dict:
    return json.loads((look_dir(look) / "TEST_LOOK.json").read_text())


def _mine(rec: dict, freeze_sha: str | None) -> bool:
    return (rec.get("pid") == os.getpid() and rec.get("host") == socket.gethostname()
            and (freeze_sha is None or rec.get("freeze_sha256") == freeze_sha))


def require_open_claim(freeze_sha: str | None = None) -> str:
    """Prediction phase: an open claim (claimed, unsealed, unscored, not aborted) held by THIS process. With
    ``freeze_sha`` the claim must also be under that freeze."""
    for look in LOOKS:
        st = _state(look)
        if st["claimed"] and not (st["sealed"] or st["scored"] or st["aborted"]):
            if _mine(_claim_record(look), freeze_sha):
                return look
    raise ProtectedDataError("the EA look needs an open M3E claim held by THIS process (pid/host; "
                             "scripts/eval/microbe_ea_final.py); access closes when predictions are sealed")


def label_file(look: str, freeze: dict) -> Path:
    """The EA label file, readable only inside the scoring window. Raises unless ALL hold: the freeze dict carries
    its digest; the look is claimed by this pid/host under that freeze and not aborted; the sealed folder passes
    :func:`check_sealed` (which refuses when ``SCORED.json`` exists); no scoring row exists under any recognised
    name; the file passes the pin."""
    fsha = _freeze_sha(freeze)
    st = _state(look)
    if not st["claimed"]:
        raise ProtectedDataError(f"{look}: no claim — the label file is never opened outside the look")
    if st["aborted"]:
        raise ProtectedDataError(f"{look}: aborted — the label file is not opened")
    if not _mine(_claim_record(look), fsha):
        raise ProtectedDataError(f"{look}: the claim is held by another process or another freeze")
    check_sealed(look)                                         # sealed, verified, not scored
    assert_no_scoring_rows(look)
    return _verify_label_pin(freeze)


def abort(look: str, reason: str) -> None:
    st = _state(look)
    if st["sealed"]:
        raise ProtectedDataError(f"{look}: predictions are sealed — use --rescore-from-saved, not abort")
    try:
        TL._excl_write(look_dir(look) / "ABORTED.json",
                       {"aborted": time.strftime("%Y-%m-%dT%H:%M:%S"), "reason": reason[-4000:]})
    except FileExistsError as e:
        raise ProtectedDataError(f"{look}: already aborted") from e
    _log(look, "look_aborted", 1.0, reason=reason[-500:])


# --------------------------------------------------------------------------- sealing
def pred_dir(look: str) -> Path:
    return look_dir(look) / "predictions"


def _sums_text(sums: dict) -> str:
    return "".join(f"{s}  {n}\n" for n, s in sums.items())


def seal_predictions(look: str, freeze: dict) -> dict:
    """Seal once, recoverably. Requires the open claim held by this pid/host under this freeze. Order:
    ``SHA256SUMS`` (O_EXCL) → registry ``predictions_sealed`` row → ``PREDICTIONS_SAVED.json`` (O_EXCL). A retry
    after a failure between those steps finds ``SHA256SUMS`` present, verifies it against the files present (same
    names, same digests, nothing extra), and completes the steps that are missing: it writes the registry row only
    if none with this digest exists, and refuses if more than one does."""
    fsha = _freeze_sha(freeze)
    if require_open_claim(fsha) != look:
        raise ProtectedDataError(f"{look}: the open claim is for another look")
    d = pred_dir(look)
    files = sorted(f for f in d.rglob("*") if f.is_file() and f.name != "SHA256SUMS") if d.is_dir() else []
    if not files:
        raise ProtectedDataError(f"{look}: nothing to seal in {d}")
    if any(f.name == LABEL_NAME for f in files):
        raise ProtectedDataError(f"{look}: a label file is inside the predictions folder — firewall breach, not sealed")
    sums = {f.relative_to(d).as_posix(): sha_file(f) for f in files}
    sp = d / "SHA256SUMS"
    if sp.exists():                                            # resume: the earlier attempt stopped after this step
        if sp.read_text() != _sums_text(sums):
            raise ProtectedDataError(f"{look}: SHA256SUMS exists and does not match the files present — not resumed")
    else:
        for f in files:
            os.chmod(f, 0o444)
        fd = os.open(sp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
        with os.fdopen(fd, "w") as fh:
            fh.write(_sums_text(sums))
    digest = sha_file(sp)
    rec = {"dir": str(d), "n_files": len(files), "sha256sums": digest, "saved": time.strftime("%Y-%m-%dT%H:%M:%S")}
    sealed_rows = [r for r in test_rows() if r.get("metric") == "predictions_sealed"]
    if len(sealed_rows) > 1 or (sealed_rows and (sealed_rows[0].get("extra") or {}).get("sha256sums") != digest):
        raise ProtectedDataError(f"{look}: {len(sealed_rows)} sealed rows already exist and do not match this digest")
    if not sealed_rows:
        _log(look, "predictions_sealed", float(len(files)), sha256sums=digest)
    TL._excl_write(look_dir(look) / "PREDICTIONS_SAVED.json", rec)      # prediction access closes here
    return rec


def check_sealed(look: str) -> Path:
    st = _state(look)
    if st["scored"]:
        raise ProtectedDataError(f"{look}: already scored — nothing can be re-scored")
    if not st["sealed"]:
        raise ProtectedDataError(f"{look}: no sealed predictions")
    rec = json.loads((look_dir(look) / "PREDICTIONS_SAVED.json").read_text())
    d = Path(rec["dir"])
    if not (d / "SHA256SUMS").is_file():
        raise ProtectedDataError(f"{look}: SHA256SUMS missing")
    digest = sha_file(d / "SHA256SUMS")
    if digest != rec["sha256sums"]:
        raise ProtectedDataError(f"{look}: SHA256SUMS digest differs from PREDICTIONS_SAVED.json")
    sealed_rows = [r for r in test_rows() if r.get("metric") == "predictions_sealed"]
    if len(sealed_rows) != 1 or (sealed_rows[0].get("extra") or {}).get("sha256sums") != digest:
        raise ProtectedDataError(f"{look}: sealed files do not match exactly one registry sealed row "
                                 f"({len(sealed_rows)} found)")
    listed = dict(line.split("  ", 1)[::-1] for line in (d / "SHA256SUMS").read_text().splitlines())
    present = {f.relative_to(d).as_posix() for f in d.rglob("*") if f.is_file() and f.name != "SHA256SUMS"}
    extra = sorted(present - set(listed))
    if extra:
        raise ProtectedDataError(f"{look}: unlisted files in the sealed folder: {extra[:5]}")
    for n, s in listed.items():
        if not (d / n).is_file() or sha_file(d / n) != s:
            raise ProtectedDataError(f"{look}: sealed file {n} modified or missing")
    return d


def mark_scored(look: str, summary: dict) -> None:
    try:
        TL._excl_write(look_dir(look) / "SCORED.json", {"scored": time.strftime("%Y-%m-%dT%H:%M:%S"), **summary})
    except FileExistsError as e:
        raise ProtectedDataError(f"{look}: already marked scored") from e
