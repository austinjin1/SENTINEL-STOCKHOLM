# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Single-pass guard of the look ``M2L/test`` (orbit_round3_amendment.md §6.6; lead rulings O41 Q11, O42, O43).

Test-L = the 37,124 locked AquaCorr Landsat rows of ``docs/preregistration/orbit_testL_ids_20261207.txt`` (§6.1). This
module mirrors ``sentinel/models/orbit_v2/looks.py`` (the M2S guard) for its own look. Like that module (R-21) it
imports only the look-agnostic helpers of v1 ``sentinel/models/orbit/testlook.py`` (the file hash, the O_EXCL
read-only writer and the content pin); the look list, the folder, the claim, the open-claim check, the freeze loader
and the gate of the protected-row loader are written here, and no other module is patched at run time.

Order (``scripts/eval/orbitv3_test_l.py``):
1. :func:`load_freeze`: only ``docs/preregistration/FREEZE_orbit_L.json`` (status FROZEN, lead authorisation, equal
   to the reviewed candidate in every non-AUTH key, split, every stamped file of the O41 Q11 set at its recorded
   sha256 and read-only, the round-3 stamp, the Test-L lock and the O39 draw at their pinned sha256, the binding MDE
   re-derived, the scoring-code hash over the closure, and the lead's ``m2l_look_go`` row naming this FREEZE's
   sha256, O41 Q11); then :func:`verify_data_pins`: before the claim, so a mismatch never spends the look;
2. :func:`claim`: refused when the registry holds any row of the look's experiment or the look folder holds anything
   (R-24); then the O_EXCL, read-only ``TEST_LOOK.json`` bound to pid and host and a ``look_claimed`` row;
3. protected rows only inside the open claim (:func:`require_open_claim`, :func:`check_rows`);
4. predictions written once and sealed (0444, ``SHA256SUMS``, O_EXCL ``PREDICTIONS_SAVED.json``, a
   ``predictions_sealed`` row); the sealed table must hold Atlas, its 3 seed units and 9 networks, every O41 Q1
   claim comparator and the v1 zero-shot columns (``claims_l.sealed_columns``). Access closes at sealing;
5. scoring reads the sealed files only; rescoring is refused once a scoring row exists; then ``SCORED.json``.
Any BaseException between claim and seal: :func:`mark_aborted`; the look is spent.

The dry run uses the same functions under ``root=test_looks_dryrun/<label>`` with validation rows and no registry row.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import stat
import time
from pathlib import Path

import numpy as np

from ...core import paths
from ..orbit import split as SP
from ..orbit.testlook import _excl_write, _sha_file, content_pin      # look-agnostic helpers only (R-21)
from ..orbit_v2 import looks as LK2                                  # its frozen-file list (closure), read only
from ..sonde.guard import ProtectedDataError
from . import claims_l as CLL
from . import stamp as ST3

WORKSTREAM = "M2-orbit"
LOOK = "M2L/test"
LOOKS = (LOOK,)
DATA_VERSION = "dev_v6a"
EXPERIMENT = "orbit_TEST_L_dev_v6a"
ROOT = "test_looks"
DRYRUN_ROOT = "test_looks_dryrun"
FOLDER = "M2L_test"
PRE = paths.REPO_ROOT / "docs" / "preregistration"
FREEZE_REL = "docs/preregistration/FREEZE_orbit_L.json"
FREEZE_FILE = paths.REPO_ROOT / FREEZE_REL
CANDIDATE_FILE = PRE / "orbit_L_freeze_candidate.json"          # the reviewed candidate; never unlocks a row
AUTH_KEYS = ("status", "authorised_by", "authorised", "candidate_sha256")
FREEZE_KEYS = ("created", "look", "data_version", "split_sha256", "scoring_code_sha256", "data_pins",
               "stamped_sha256", "artifacts", "weights_sha256", "sealed_models", "binding_mde", "binding_mde_record",
               "lock", "draw", "history_index", "required_rows", "environment", *AUTH_KEYS)
CONTROL_METRICS = ("look_claimed", "predictions_sealed", "look_aborted")
GO_EXPERIMENT, GO_METRIC, GO_BY = "orbit/prereg_snapshot", "m2l_look_go", "lead"         # O41 Q11

# §6.1 lock and the O39 draw: fixed here, re-checked by testl_rows.prepare against the files and the registry
LOCK = {"ids": "docs/preregistration/orbit_testL_ids_20261207.txt",
        "ids_sha256": "d0d6713cf8b9e9c0f3b0a5746e1166a732b0d1efde97158ad0cda39dbdc6409f",
        "record": "docs/preregistration/orbit_testL_lock_20261207.json",
        "record_sha256": "3942896056a86069c60071b2820fc367d228061f617c34d581e859d7c0e77487",
        "registry_row": "a30682101bb1", "n_ids": 37124}
DRAW = {"csv": "docs/preregistration/orbit_testL_draw_20261214.csv",
        "csv_sha256": "d40a6f80419be57e661e98c55b9586c889c7734743e8c35b8788eac5cb78e03f",
        "record": "docs/preregistration/orbit_testL_draw_20261214.json",
        "record_sha256": "682c3d9d760cac1838771b164def59e26392ff1c17580dacb48c4eb4302955a2",
        "pin_row": "01a9ceafe8f3", "pin_experiment": "orbit_round3/testL_draw_pin"}

# O41 Q11 stamp set (+ O42, O43, O44, issued after O41 and binding on this look; strictest reading). The binding-MDE
# record and the history-index record are named by the freeze (``binding_mde_record`` / ``history_index``) and must be
# in ``stamped_sha256`` as well.
_P = "docs/preregistration/"
STAMPED_REQUIRED = (
    _P + "orbit_round3_amendment.md",
    *(_P + f"orbit_round3_lead_rulings{s}.md" for s in ("", "_02", "_03", "_04", "_04a", "_05", "_06", "_07", "_08",
                                                         "_09_pin_stamps")),
    _P + "orbit_round3_lead_ruling_o39_testL_draw_20261214.md", _P + "orbit_round3_lead_ruling_o40_d3_recipes_20261214.md",
    _P + "orbit_round3_lead_ruling_o41_m2l_design_20261214.md",
    _P + "orbit_round3_lead_ruling_o42_wqp_v2_verification_20261214.md",
    _P + "orbit_round3_lead_ruling_o43_d3_readings_20261214.md",
    _P + "orbit_round3_lead_ruling_o44_gbm_hist_refit_20261214.md",
    DRAW["csv"], DRAW["record"], LOCK["ids"], LOCK["record"],
    _P + "reviews/orbit_r3_d3rf_review_20261214.md", _P + "reviews/wqp_v2_verification_20261214.md",
    # look review 2026-12-14 F-1: the draw review, the M2L comparator review and the look review itself
    _P + "reviews/orbit_r3_testL_draw_review_20261214.md", _P + "reviews/orbit_r3_m2l_comparators_review_20261214.md",
    _P + "reviews/orbit_v3_m2l_look_review_20261214.md")

# look review 2026-12-14 F-1: registry rows the look needs, checked in load_freeze before the claim. A pin row must
# carry exactly the listed ``extra`` values; a stamp row must be the lead's (``written_by: lead``), map exactly the
# listed files, and every one of them must still be at that sha256. The binding-MDE stamp row is named by the freeze
# (``binding_mde_record.stamp_row``) and checked by :func:`check_binding_stamp`. The freeze's ``required_rows``
# ({row id: experiment}) must name all of them, so that the go row (which pins the FREEZE) covers them.
STAMP_EXPERIMENT = "orbit/prereg_snapshot"
REQUIRED_ROWS = {
    "434c7a51058c": {"experiment": "orbit_round3/d3rf_copy_pin", "metric": "copy_pinned", "extra": {
        "path": "/home/bcheng/STOCKHOLM/sentinel_data/processed/aquacorr_global/derived/"
                "aquacorr_landsat_nontest_means_20261214.parquet",
        "sha256": "81e441359190a7436ed3812a8f588b834c1106f629bbae4c7a47a561c7544feb"}},
    "3933f7dfe43f": {"experiment": STAMP_EXPERIMENT, "metric": "d3_code_pin_stamp", "written_by": "lead", "sha256": {
        "docs/preregistration/reviews/orbit_r3_d3rf_review_20261214.md":
            "4189846aa30bad97d078154892d6f053294d2e7803f3387e183a216c5a00f1be",
        "scripts/data/orbitv3_aquacorr_landsat_nontest.py":
            "896d1d2cb203645ebc65ea64f8f1a7f3643de573b40447f3c5abab32420d8eb5",
        "sentinel/models/orbit_v3/d3rf.py": "fac569cf23b823d8dcc25e6d034bcaede1ea5f3875822b03ec60fe0ce5867bba",
        "scripts/train/orbitv3_d3rf.py": "482b1c327ae84068b8768299c6031b5150f98b116a0c58f6782893b6b8b6cdcc"}},
    "79fd5fea4b0b": {"experiment": STAMP_EXPERIMENT, "metric": "m2l_comparators_code_pin_stamp", "written_by": "lead",
                     "sha256": {
        "docs/preregistration/reviews/orbit_r3_m2l_comparators_review_20261214.md":
            "19872b6527773823d4e0ea5bdd94e6156128e3bd4756bfed4dae70ccbed6df2a",
        "scripts/adhoc/orbit/orbit_r3_m2l_comparators.py":
            "2dd186941ffc522b0d02ea4f31060dafa03fa461922b186fc8003102dfab9cd9",
        "sentinel/models/orbit_v3/cmp_bundle_l.py": "1d484327f3f8c6baa03a60a68ccdf5ec0270a3208a7e5cf813fbba47d1027596"}},
}

# ------------------------------------------------------------------------------------------------ scoring-code hash
# The closure: every file of the M2S frozen set (v1 freeze + orbit_v2 globs + shared modules), every orbit_v3 module,
# script and configuration, the Test-L lock / draw / history-index / non-test-copy scripts loaded by file path, the
# data modules the label rules read, the data files read from the repo, the round-3 stamped files and the O41 Q11 set.
# tests/test_orbitv3_test_l.py checks that the static import closure of the look script lies inside it.
V3_GLOBS = ("sentinel/models/orbit_v3/*.py", "scripts/train/orbitv3_*.py", "scripts/eval/orbitv3_*.py",
            "scripts/data/orbitv3_*.py", "configs/orbit_v3/*.yaml")
L_SHARED = ("sentinel/data/wqp_v2.py", "sentinel/data/matchups.py", "sentinel/data/chips.py",
            "sentinel/data/sources/hydrolakes.py", "sentinel/events/__init__.py", "sentinel/events/orbit.py",
            "scripts/adhoc/orbit/orbit_r3_atlas_selection.py", "scripts/eval/orbit_look_closure.py",
            "docs/preregistration/sonde_newsites_list.json", "docs/preregistration/orbit_round3_srf_landsat.json")


def frozen_files(root: Path | None = None) -> list[str]:
    root = Path(root) if root else paths.REPO_ROOT
    files = set(LK2.frozen_files(root)) | set(L_SHARED) | set(ST3.STAMPED_FILES) | set(STAMPED_REQUIRED)
    for g in V3_GLOBS:
        files |= {str(f.relative_to(root)) for f in root.glob(g) if f.is_file()}
    return sorted(files)


def scoring_code_sha256(root: Path | None = None) -> str:
    root = Path(root) if root else paths.REPO_ROOT
    h = hashlib.sha256()
    for rel in frozen_files(root):
        f = root / rel
        h.update(rel.encode())
        h.update(f.read_bytes() if f.is_file() else b"<missing>")
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ look folder
def _check_look(look: str) -> None:
    if look not in LOOKS:
        raise ProtectedDataError(f"unknown test look {look!r} (this module serves {LOOKS} only)")


def look_dir(look: str = LOOK, root: str = ROOT) -> Path:
    _check_look(look)
    return paths.RUNS_ROOT / "orbit" / root / FOLDER


def marker(look: str = LOOK, root: str = ROOT) -> Path:
    return look_dir(look, root) / "TEST_LOOK.json"


def experiment(look: str = LOOK, version: str = DATA_VERSION) -> str:
    _check_look(look)
    if version != DATA_VERSION:
        raise ProtectedDataError(f"{look} runs on {DATA_VERSION} only (got {version!r})")
    return EXPERIMENT


def folder_entries(look: str = LOOK, root: str = ROOT) -> list[str]:
    d = look_dir(look, root)
    return sorted(q.relative_to(d).as_posix() for q in d.rglob("*")) if d.exists() else []


# ------------------------------------------------------------------------------------------------ data pins
# Every file the look reads that is not a repository file. "" / a folder: under paths.PROCESSED; "RUNS:" under
# paths.RUNS_ROOT; "MANIFESTS:" under paths.MANIFESTS (testlook._pin_root).
DATA_PIN_SPECS = {
    "aquacorr": ("aquacorr_global", ["aquacorr_matchups.parquet"]),
    "wqp_discrete": ("wqp_discrete", ["_stations.parquet", "_qc_rejects.parquet", "_unmapped.parquet",
                                      "variable=*/data.parquet"]),
    "dev_v6a": ("RUNS:orbit/cache/dev_v6a", ["*.parquet", "info.json"]),
    "dev_v5m": ("RUNS:orbit/cache/dev_v5m", ["*.parquet", "*.npz", "*.json"]),
    "history_index": ("RUNS:orbit/v3/testL_history_index", ["*"]),
    "lake_cache": ("RUNS:orbit/cache", ["lake_assign_v3_*.parquet"]),
    "hydrolakes": ("hydrolakes", ["hydrolakes_na_eu.parquet"]),
    "hydrolakes_manifest": ("MANIFESTS:", ["hydrolakes.json"]),
    "chips_aquacorr_index": ("s2_chips/aquacorr", ["index.parquet", "index/*"]),
    "chips_wqp_index": ("s2_chips/wqp", ["index.parquet", "index/*"]),
    "gloria_srf": ("gloria", ["srf_info.parquet"]),
}


def make_data_pins() -> dict:
    return {name: content_pin(d, pats) for name, (d, pats) in DATA_PIN_SPECS.items()}


def verify_data_pins(freeze: dict) -> dict:
    """Every DATA_PIN_SPECS entry pinned with exactly these patterns, every pin matching, no pinned set empty."""
    pins = freeze.get("data_pins") or {}
    bad = [f"{k}: no pin" for k in DATA_PIN_SPECS if k not in pins]
    bad += [f"{k}: not a pin of DATA_PIN_SPECS" for k in pins if k not in DATA_PIN_SPECS]
    for name, p in pins.items():
        spec = DATA_PIN_SPECS.get(name)
        if spec is None:
            continue
        if p.get("loader_dir_rel") != spec[0] or list(p.get("patterns", [])) != list(spec[1]):
            bad.append(f"{name}: pinned folder or patterns differ from DATA_PIN_SPECS")
            continue
        now = content_pin(p["loader_dir_rel"], p["patterns"])
        if now["content_sha256"] != p["content_sha256"] or now["n_files"] != p["n_files"]:
            bad.append(f"{name}: content changed ({now['n_files']} files vs {p['n_files']})")
        elif now["n_files"] == 0:
            bad.append(f"{name}: no file")
    if bad:
        raise ProtectedDataError(f"data pins do not match: {bad}")
    return {k: v["content_sha256"] for k, v in pins.items()}


# ------------------------------------------------------------------------------------------------ freeze loader
def _abs(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else paths.REPO_ROOT / p


def _read_only(p: Path) -> bool:
    return not (p.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def check_stamped(stamped: dict, required) -> dict:
    """Every required file named, every named file present, read-only and at its recorded sha256."""
    missing = [r for r in required if r not in stamped]
    if missing:
        raise ProtectedDataError(f"stamped_sha256 lacks the O41 Q11 file(s) {missing[:4]}")
    bad = []
    for rel, sha in stamped.items():
        p = _abs(rel)
        if not p.is_file():
            bad.append(f"{rel}: missing")
        elif _sha_file(p) != sha:
            bad.append(f"{rel}: sha256 changed")
        elif not _read_only(p):
            bad.append(f"{rel}: not read-only")
    if bad:
        raise ProtectedDataError(f"stamped files differ from the freeze: {bad[:4]}")
    return stamped


def go_rows(freeze_sha: str, stamped: dict, registry_path=None) -> list[dict]:
    """The lead's ``m2l_look_go`` rows (O41 Q11) whose file map names ``FREEZE_orbit_L.json`` at ``freeze_sha`` and
    every file of the freeze's stamp set, each at its current sha256."""
    reg = Path(registry_path) if registry_path else paths.REPO_ROOT / "results" / "registry.jsonl"
    out = []
    if not reg.is_file():
        return out
    with reg.open() as fh:
        for line in fh:
            if GO_METRIC not in line:
                continue
            r = json.loads(line)
            if r.get("experiment") != GO_EXPERIMENT or r.get("metric") != GO_METRIC:
                continue
            ex = r.get("extra") if isinstance(r.get("extra"), dict) else {}
            files = ex.get("sha256") if isinstance(ex.get("sha256"), dict) else {}
            if ex.get("written_by") != GO_BY or files.get(FREEZE_REL) != freeze_sha:
                continue
            if any(files.get(k) != v for k, v in stamped.items()):
                continue
            if any(not _abs(k).is_file() or _sha_file(_abs(k)) != v for k, v in files.items()):
                continue
            out.append(r)
    return out


def _registry_by_id(registry_path=None) -> dict:
    from ...core.registry import read_registry

    return {str(r.get("id")): r for r in read_registry(registry_path)}


def check_required_rows(by_id: dict, required: dict | None = None) -> dict:
    """F-1: every row of ``required`` exists with its experiment and metric; a pin row carries exactly its ``extra``
    values; a stamp row is the lead's, maps exactly the listed files, and each is at that sha256 now."""
    required = REQUIRED_ROWS if required is None else required
    bad = []
    for rid, want in required.items():
        r = by_id.get(rid)
        ex = (r or {}).get("extra") if isinstance((r or {}).get("extra"), dict) else {}
        if r is None or r.get("experiment") != want["experiment"] or r.get("metric") != want["metric"]:
            bad.append(f"{rid}: missing, or not {want['experiment']}/{want['metric']}")
            continue
        if "extra" in want and any(ex.get(k) != v for k, v in want["extra"].items()):
            bad.append(f"{rid}: extra differs from the pinned values")
        if "written_by" in want:
            files = ex.get("sha256") if isinstance(ex.get("sha256"), dict) else {}
            if ex.get("written_by") != want["written_by"] or files != want["sha256"]:
                bad.append(f"{rid}: not the lead's stamp of the listed files")
            elif any(not _abs(k).is_file() or _sha_file(_abs(k)) != v for k, v in files.items()):
                bad.append(f"{rid}: a stamped file changed since the stamp")
    if bad:
        raise ProtectedDataError(f"required registry rows do not hold (review F-1): {bad[:4]}")
    return {rid: by_id[rid].get("timestamp") for rid in required}


def check_binding_stamp(freeze: dict, by_id: dict) -> str:
    """F-1: the lead's stamp row of the binding-MDE record, named by the freeze, maps the record at its sha256."""
    rec = freeze["binding_mde_record"]
    rid = str(rec.get("stamp_row") or "")
    r = by_id.get(rid)
    ex = (r or {}).get("extra") if isinstance((r or {}).get("extra"), dict) else {}
    files = ex.get("sha256") if isinstance(ex.get("sha256"), dict) else {}
    if (not rid or r is None or r.get("experiment") != STAMP_EXPERIMENT or ex.get("written_by") != "lead"
            or files.get(rec.get("path")) != rec.get("sha256")):
        raise ProtectedDataError(f"binding-MDE stamp row {rid or '(none named)'} is not the lead's stamp of the "
                                 "binding-MDE record at its sha256 (review F-1)")
    return rid


def required_row_ids(freeze: dict) -> dict:
    """{row id: experiment} the freeze's ``required_rows`` must equal (F-1)."""
    return {**{k: v["experiment"] for k, v in REQUIRED_ROWS.items()},
            str(freeze["binding_mde_record"].get("stamp_row")): STAMP_EXPERIMENT}


def require_go(freeze: dict, registry_path=None) -> dict:
    rows = go_rows(freeze["_sha256"], freeze["stamped_sha256"], registry_path)
    if not rows:
        raise ProtectedDataError(f"no lead {GO_EXPERIMENT}/{GO_METRIC} row names {FREEZE_REL} at "
                                 f"{str(freeze.get('_sha256'))[:12]}… and the stamp set at their current sha256 "
                                 "(O41 Q11): the look does not start")
    return rows[-1]


def load_freeze(freeze_file: str | Path | None = None, *, check_code: bool = True, require_go_row: bool = True,
                registry_path=None) -> dict:
    """Only the lead-written ``FREEZE_orbit_L.json`` unlocks Test-L rows. ``require_go_row`` = False is for the
    lead's freeze writer, which validates the file before the go exists; the look never passes it."""
    ff = Path(freeze_file) if freeze_file is not None else FREEZE_FILE
    if ff.resolve() != FREEZE_FILE.resolve():
        raise ProtectedDataError(f"only {FREEZE_FILE} unlocks Test-L rows (got {ff})")
    if not ff.is_file():
        raise ProtectedDataError(f"freeze file {ff} does not exist")
    try:
        freeze = json.loads(ff.read_text())
    except (OSError, ValueError) as e:
        raise ProtectedDataError(f"freeze file {ff} is not valid JSON: {e}") from e
    if not isinstance(freeze, dict):
        raise ProtectedDataError(f"freeze file {ff} must be a JSON object")
    missing = [k for k in FREEZE_KEYS if not freeze.get(k)]
    if missing:
        raise ProtectedDataError(f"freeze file {ff} lacks required keys {missing}")
    if freeze["status"] != "FROZEN":
        raise ProtectedDataError(f"freeze status {freeze['status']!r} != 'FROZEN' (a candidate never unlocks test)")
    if freeze["look"] != LOOK or freeze["data_version"] != DATA_VERSION:
        raise ProtectedDataError(f"freeze look / data version must be {LOOK} / {DATA_VERSION}")
    for k in ("artifacts", "weights_sha256", "sealed_models", "stamped_sha256", "binding_mde", "binding_mde_record",
              "lock", "draw", "history_index", "data_pins", "required_rows"):
        if not isinstance(freeze[k], dict):
            raise ProtectedDataError(f"freeze file {k} must be a JSON object")
    if not CANDIDATE_FILE.is_file() or _sha_file(CANDIDATE_FILE) != freeze["candidate_sha256"]:
        raise ProtectedDataError(f"candidate_sha256 does not match {CANDIDATE_FILE.name}")
    cand = json.loads(CANDIDATE_FILE.read_text())
    diff = sorted(k for k in set(cand) | set(freeze) if k not in AUTH_KEYS and cand.get(k) != freeze.get(k))
    if diff:
        raise ProtectedDataError(f"{FREEZE_FILE.name} differs from the reviewed candidate in {diff}")
    if freeze["split_sha256"] != SP.split_sha256():
        raise ProtectedDataError("freeze file split_sha256 does not match docs/preregistration/orbit_split_v3.json")
    if {k: freeze["lock"].get(k) for k in LOCK} != LOCK or {k: freeze["draw"].get(k) for k in DRAW} != DRAW:
        raise ProtectedDataError("the freeze's lock / draw entries are not the §6.1 lock and the O39 draw")
    extra_req = [freeze["binding_mde_record"].get("path"), freeze["history_index"].get("record")]
    if not all(extra_req):
        raise ProtectedDataError("the freeze names no binding-MDE record or history-index record (O41 Q11)")
    check_stamped(freeze["stamped_sha256"], (*STAMPED_REQUIRED, *extra_req))
    if freeze["stamped_sha256"][freeze["binding_mde_record"]["path"]] != freeze["binding_mde_record"].get("sha256"):
        raise ProtectedDataError("binding_mde_record sha256 differs from its stamped sha256")
    if freeze["required_rows"] != required_row_ids(freeze):
        raise ProtectedDataError("the freeze's required_rows do not name exactly the required registry rows (F-1)")
    by_id = _registry_by_id(registry_path)
    freeze["_required_rows"] = check_required_rows(by_id)
    freeze["_binding_stamp_row"] = check_binding_stamp(freeze, by_id)
    try:
        ST3.require_round3_stamp(LOOK)
    except ST3.Round3StampError as e:
        raise ProtectedDataError(str(e)) from e
    try:
        freeze["_binding_status"] = CLL.binding_status(freeze)            # §6.5 re-derived (O41 Q5)
        CLL.sealed_columns(freeze["sealed_models"])
    except CLL.ClaimError as e:
        raise ProtectedDataError(str(e)) from e
    if check_code and freeze["scoring_code_sha256"] != scoring_code_sha256():
        raise ProtectedDataError("scoring code changed since the freeze (scoring_code_sha256 mismatch)")
    freeze["_path"] = str(ff)
    freeze["_sha256"] = _sha_file(ff)
    if require_go_row:
        freeze["_go_row"] = require_go(freeze, registry_path)["id"]
    return freeze


def verify_weights(freeze: dict, key: str, artifact: str | Path) -> str:
    from ..sonde.guard import artifact_sha256

    sha = artifact_sha256(artifact)
    if freeze["weights_sha256"].get(key) != sha:
        raise ProtectedDataError(f"artifact {artifact} sha256 {sha[:12]} != the frozen sha256 of {key!r}")
    return sha


# ------------------------------------------------------------------------------------------------ claim
def registry_rows(experiment_name: str, *, exclude_metrics=()) -> int:
    reg = paths.REPO_ROOT / "results" / "registry.jsonl"
    n = 0
    if reg.is_file():
        with reg.open() as fh:
            for line in fh:
                if experiment_name not in line:
                    continue
                r = json.loads(line)
                if r.get("experiment") == experiment_name and r.get("metric") not in exclude_metrics:
                    n += 1
    return n


def scoring_rows(experiment_name: str) -> int:
    return registry_rows(experiment_name, exclude_metrics=CONTROL_METRICS)


def control_row(experiment_name: str, metric: str) -> bool:
    reg = paths.REPO_ROOT / "results" / "registry.jsonl"
    if not reg.is_file():
        return False
    with reg.open() as fh:
        for line in fh:
            if experiment_name in line and metric in line:
                r = json.loads(line)
                if r.get("experiment") == experiment_name and r.get("metric") == metric:
                    return True
    return False


def require_no_scores(freeze: dict) -> None:
    n = scoring_rows(experiment(LOOK, freeze["data_version"]))
    if n:
        raise ProtectedDataError(f"{LOOK}: registry already holds {n} scoring rows of {EXPERIMENT} — no re-scoring")


def _log_result(**k):
    from ...core.registry import log_result

    return log_result(**k)


def claim(freeze: dict, *, root: str = ROOT, register: bool = True) -> dict:
    """The single claim. A real claim (``register``) also needs the lead's go row of this freeze (O41 Q11)."""
    exp = experiment(LOOK, freeze["data_version"])
    n = registry_rows(exp)
    if n:
        raise ProtectedDataError(f"{LOOK}: registry already holds {n} rows of {exp} — the test look was used")
    if marker(LOOK, root).exists():
        raise ProtectedDataError(f"{LOOK}: test look already claimed ({marker(LOOK, root)})")
    held = folder_entries(LOOK, root)
    if held:                                                    # R-24
        raise ProtectedDataError(f"{LOOK}: the look folder {look_dir(LOOK, root)} is not empty ({len(held)} entries, "
                                 f"e.g. {held[0]!r}); the claim starts only on an empty or absent folder (R-24)")
    go = require_go(freeze)["id"] if register else None
    rec = {"look": LOOK, "experiment": exp, "freeze_file": freeze.get("_path"), "freeze_sha256": freeze["_sha256"],
           "scoring_code_sha256": freeze.get("scoring_code_sha256"), "go_row": go,
           "claimed": time.strftime("%Y-%m-%dT%H:%M:%S"), "pid": os.getpid(), "host": socket.gethostname()}
    try:
        _excl_write(marker(LOOK, root), rec)
    except FileExistsError as e:
        raise ProtectedDataError(f"{LOOK}: test look already claimed ({marker(LOOK, root)})") from e
    if register:
        _log_result(workstream=WORKSTREAM, experiment=exp, model="orbit_v3_test_look_l", metric="look_claimed",
                    value=1.0, split=f"{LOOK} claim (single pass)", config={"look": LOOK},
                    notes="claim-time row (single-pass guard, orbit_round3_amendment.md §6.6)",
                    extra={"freeze_sha256": freeze["_sha256"], "marker": str(marker(LOOK, root)), "go_row": go})
    return rec


def open_claims(freeze_sha: str, root: str = ROOT) -> list[str]:
    """Looks claimed under this freeze by THIS process on THIS host and not yet sealed, aborted or scored."""
    out = []
    m = marker(LOOK, root)
    if not m.is_file():
        return out
    rec = json.loads(m.read_text())
    if rec.get("look") != LOOK or rec.get("freeze_sha256") != freeze_sha:
        return out
    if rec.get("pid") != os.getpid() or rec.get("host") != socket.gethostname():
        return out
    closed = any((m.parent / f).exists() for f in ("PREDICTIONS_SAVED.json", "SCORED.json", "ABORTED.json"))
    exp = rec.get("experiment")
    if root == ROOT and exp and (control_row(exp, "predictions_sealed") or control_row(exp, "look_aborted")):
        closed = True
    if not closed:
        out.append(LOOK)
    return out


def mark_aborted(freeze: dict, reason: str, *, root: str = ROOT, register: bool = True) -> None:
    try:
        _excl_write(look_dir(LOOK, root) / "ABORTED.json", {"aborted": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                                            "reason": reason[:2000], "pid": os.getpid()})
    except FileExistsError:
        pass
    if register:
        _log_result(workstream=WORKSTREAM, experiment=experiment(LOOK, freeze["data_version"]),
                    model="orbit_v3_test_look_l", metric="look_aborted", value=1.0,
                    split=f"{LOOK} aborted before sealing",
                    notes=f"single-pass guard: aborted ({reason[:300]})", extra={"freeze_sha256": freeze["_sha256"]})


def require_open_claim(freeze: dict, root: str = ROOT) -> str:
    claims = open_claims(freeze["_sha256"], root)
    if not claims:
        raise ProtectedDataError("Test-L rows need an open M2L/test claim of this freeze by this process "
                                 "(scripts/eval/orbitv3_test_l.py); none exists, or its predictions are already sealed")
    return claims[0]


def check_rows(protected_mask, *, allow_test: bool = False, training: bool = False, freeze_file=None,
               what: str = "rows") -> dict:
    """Authorise rows given their ``protected`` flags. Protected rows are refused unless ``allow_test`` AND the
    lead-written Test-L freeze (with its go row) AND an open M2L/test claim of this process; always for training."""
    n_prot = int(np.asarray(protected_mask, bool).sum())
    rec = {"n_protected": n_prot, "freeze_file": None, "freeze_sha256": None}
    if n_prot == 0:
        return rec
    if training:
        raise ProtectedDataError(f"training code never loads protected {what} ({n_prot} rows); Test-L predictions "
                                 "come only from scripts/eval/orbitv3_test_l.py")
    if not allow_test:
        raise ProtectedDataError(f"refusing {n_prot} protected {what}: pass --allow-test (only after "
                                 f"{FREEZE_FILE.name} is written by the lead)")
    freeze = load_freeze(freeze_file)
    rec.update({"freeze_file": freeze["_path"], "freeze_sha256": freeze["_sha256"],
                "look": require_open_claim(freeze)})
    return rec


# ------------------------------------------------------------------------------------------------ sealing
PRED_SUFFIXES = (".parquet", ".npz", ".json")
CELL_TABLE_GLOB = "cell_*.parquet"


def check_prediction_columns(pred_dir: Path, required) -> int:
    import pyarrow.parquet as pq

    tables = sorted(Path(pred_dir).rglob(CELL_TABLE_GLOB))
    if not tables:
        raise ProtectedDataError(f"no {CELL_TABLE_GLOB} table to seal in {pred_dir}")
    for f in tables:
        missing = [c for c in required if c not in set(pq.read_schema(f).names)]
        if missing:
            raise ProtectedDataError(f"{f.name}: per-unit / per-network / comparator predictions missing before "
                                     f"sealing (R-17): {missing[:5]} ({len(missing)} columns)")
    return len(tables)


def seal_predictions(pred_dir: Path, root: str = ROOT, *, freeze: dict, required, register: bool = True) -> dict:
    """``required``: ``claims_l.sealed_columns`` of the freeze; sealing without the R-17 columns is refused."""
    pred_dir = Path(pred_dir)
    if (look_dir(LOOK, root) / "PREDICTIONS_SAVED.json").exists() or (pred_dir / "SHA256SUMS").exists():
        raise ProtectedDataError(f"{LOOK}: predictions already sealed — they are written once")
    required = list(required or [])
    need = set(CLL.member_columns()) | {CLL.cmp_col(c) for c in CLL.ALL_COMPARATORS} | {CLL.V1ZS}
    if not need <= set(required):
        raise ProtectedDataError(f"{LOOK}: sealing needs the per-unit, per-network and comparator columns (R-17)")
    files = sorted(f for f in pred_dir.rglob("*") if f.is_file() and f.suffix in PRED_SUFFIXES)
    if not files:
        raise ProtectedDataError(f"{LOOK}: no predictions to seal in {pred_dir}")
    n_tables = check_prediction_columns(pred_dir, required)
    sums = {f.relative_to(pred_dir).as_posix(): _sha_file(f) for f in files}
    for f in files:
        os.chmod(f, 0o444)
    sp = pred_dir / "SHA256SUMS"
    fd = os.open(sp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    with os.fdopen(fd, "w") as fh:
        fh.write("".join(f"{s}  {n}\n" for n, s in sums.items()))
    rec = {"dir": str(pred_dir), "n_files": len(files), "n_cell_tables": n_tables, "sha256sums": _sha_file(sp),
           "required_columns": required, "saved": time.strftime("%Y-%m-%dT%H:%M:%S")}
    _excl_write(look_dir(LOOK, root) / "PREDICTIONS_SAVED.json", rec)
    if register:
        _log_result(workstream=WORKSTREAM, experiment=experiment(LOOK, freeze["data_version"]),
                    model="orbit_v3_test_look_l", metric="predictions_sealed", value=float(len(files)),
                    split=f"{LOOK} sealed predictions",
                    notes="sealing-time row (single-pass guard, §6.6, R-17); test access closed",
                    extra={"freeze_sha256": freeze["_sha256"], "sha256sums": rec["sha256sums"], "dir": rec["dir"],
                           "n_required_columns": len(required)})
    return rec


def check_sealed(root: str = ROOT) -> Path:
    if (look_dir(LOOK, root) / "SCORED.json").exists():
        raise ProtectedDataError(f"{LOOK}: already scored — nothing can be re-scored")
    p = look_dir(LOOK, root) / "PREDICTIONS_SAVED.json"
    if not p.exists():
        raise ProtectedDataError(f"{LOOK}: no sealed predictions (the look crashed before saving; report it)")
    rec = json.loads(p.read_text())
    d = Path(rec["dir"])
    if _sha_file(d / "SHA256SUMS") != rec["sha256sums"]:
        raise ProtectedDataError(f"{LOOK}: SHA256SUMS modified")
    listed = set()
    for line in (d / "SHA256SUMS").read_text().splitlines():
        s, n = line.split("  ", 1)
        listed.add(n)
        if _sha_file(d / n) != s:
            raise ProtectedDataError(f"{LOOK}: sealed prediction {n} modified")
    extra = {f.relative_to(d).as_posix() for f in d.rglob("*") if f.is_file() and f.suffix in PRED_SUFFIXES} - listed
    if extra:
        raise ProtectedDataError(f"{LOOK}: unsealed files next to the sealed predictions: {sorted(extra)[:3]}")
    check_prediction_columns(d, rec.get("required_columns") or [])
    return d


def mark_scored(summary: dict, root: str = ROOT) -> None:
    _excl_write(look_dir(LOOK, root) / "SCORED.json", {"scored": time.strftime("%Y-%m-%dT%H:%M:%S"), **summary})
