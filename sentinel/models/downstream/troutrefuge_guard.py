# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""D7 TroutRefuge hardened single look (protocol §6; the shared ``testlook.py`` is FREEZE-hashed and never edited).

Same shape as the D4 guard (``taprisk_look.py``) after its pre-test review and delta review, with D7's two tracks
sealed together. The order is fixed and is **not** the validation order (lead ruling 2026-11-12 03:30 EST): for a
test look the marker and the claim row are written **first**, so that a crash spends the look; a validation event may
be retried, a test look may not.

    pre_claim  ->  claim  ->  (test rows readable)  ->  seal  ->  score  ->  mark_scored

There is no way back into any of those arrows.

* **pre_claim**: the FREEZE must be lead-written (status starts FROZEN and does not contain CANDIDATE,
  ``authorised_by`` / ``authorised_at`` / ``frozen`` / ``candidate_record_sha256`` present, that sha equal to the
  candidate record on disk, FREEZE text not a verbatim copy of the candidate); split sha; **full import-closure
  hash**; pinned ``SENTINEL_RUNS`` / ``SENTINEL_DATA``; data pins; environment pin (``pip freeze
  --exclude-editable``); no unpinned file and no sub-folder inside a pinned folder.
* **claim**: shared O_EXCL marker + "no registry row of this look may exist", then immediately a ``look_claimed``
  registry row carrying pid/host/freeze sha; any failure while writing it aborts and closes the claim.
* **require_open**: test-cycle rows are readable only inside the claiming process (pid + host), only while this
  freeze's claim is open and nothing is sealed, scored or aborted, and only while the closure hash still matches.
  Access closes at sealing.
* **seal**: both tracks' predictions in one file, written once, 0444, ``SHA256SUMS``, ``test_sealed`` registry row —
  before any scoring row.
* **abort**: any ``BaseException`` before sealing writes ``ABORTED.json`` + a ``test_aborted`` row.
**There is no rescore path and no ``--rescore-from-saved`` flag** (lead ruling D7-1, 2026-11-12): a flag whose
purpose is to score again from saved predictions is the capability a single-look protocol exists to prevent. If a
scoring run ever dies between the seal and the result, the recovery is a lead ruling naming the spent look, not a
flag anyone can pass.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import time

from ...core import paths
from . import common as C
from . import testlook as TL

APP = "troutrefuge"
SCORING_EXPERIMENT = f"{APP}/test_look"
CLAIM_EXPERIMENT = f"{APP}/test_look_claim"
#: What the look folder may hold once the predictions are sealed. Nothing writes to it after the seal.
SEALED_FOLDER_CONTENTS = {"TEST_LOOK.json", "PREDICTIONS_SAVED.json", "predictions.parquet", "SHA256SUMS"}

#: Full import closure of the D7 test path (protocol §6: hashed at freeze time, re-checked before the claim).
SCORING_FILES = (
    "docs/preregistration/downstream_biointegrity_split.json",   # D5 1-km location clusters, reused read-only
    "docs/preregistration/downstream_troutrefuge.md",
    "docs/preregistration/downstream_troutrefuge_split.json",
    "docs/preregistration/downstream_troutrefuge_data_pins.json",
    "docs/preregistration/downstream_troutrefuge_ecoregion_transfer_design.md",
    "docs/preregistration/downstream_troutrefuge_transfer_lead_rulings_20261112.md",
    "scripts/train/downstream_troutrefuge.py",
    "scripts/train/downstream_troutrefuge_test.py",
    "sentinel/__init__.py",
    "sentinel/core/__init__.py",
    "sentinel/core/paths.py",
    "sentinel/core/registry.py",
    "sentinel/core/runlog.py",
    "sentinel/data/downstream_links.py",
    "sentinel/eval/__init__.py",
    "sentinel/eval/bootstrap.py",
    "sentinel/eval/metrics.py",
    "sentinel/eval/splits.py",
    "sentinel/models/__init__.py",
    "sentinel/models/downstream/__init__.py",
    "sentinel/models/downstream/biointegrity.py",          # geo/StreamCat features, RF + kNN baselines (D5, frozen)
    "sentinel/models/downstream/common.py",
    "sentinel/models/downstream/crossfit.py",
    "sentinel/models/downstream/testlook.py",
    "sentinel/models/downstream/troutrefuge.py",
    "sentinel/models/downstream/troutrefuge_guard.py",
    "sentinel/models/downstream/troutrefuge_models.py",
    "sentinel/models/downstream/troutrefuge_test.py",
    "sentinel/models/downstream/troutrefuge_transfer.py",
    "sentinel/models/downstream/weather.py",
)


def scoring_files() -> list[str]:
    return sorted(SCORING_FILES)


def scoring_code_sha256() -> str:
    """sha256 over the whole import closure of the test path (path + bytes of every file, sorted)."""
    h = hashlib.sha256()
    for rel in scoring_files():
        fp = paths.REPO_ROOT / rel
        h.update(rel.encode())
        h.update(fp.read_bytes() if fp.is_file() else b"<missing>")
    return h.hexdigest()


# --------------------------------------------------------------------------- registry view
def _rows() -> list[dict]:
    reg = paths.REPO_ROOT / "results" / "registry.jsonl"
    out = []
    if reg.is_file():
        with reg.open() as fh:
            for line in fh:
                if f'"{APP}/' in line:
                    r = json.loads(line)
                    if r.get("workstream") == C.WORKSTREAM and str(r.get("experiment", "")).startswith(APP + "/"):
                        out.append(r)
    return out


def registry_state() -> dict:
    rows = _rows()
    return {"claim": [r for r in rows if r["experiment"] == CLAIM_EXPERIMENT and r["split"] == "test_claim"],
            "sealed": [r for r in rows if r["experiment"] == CLAIM_EXPERIMENT and r["split"] == "test_sealed"],
            "aborted": [r for r in rows if r["experiment"] == CLAIM_EXPERIMENT and r["split"] == "test_aborted"],
            "scoring": [r for r in rows if r["experiment"] == SCORING_EXPERIMENT]}


# --------------------------------------------------------------------------- pre-claim checks
def candidate_path():
    return C.PREREG / f"FREEZE_CANDIDATE_downstream_{APP}.json"


def load_freeze() -> dict:
    ff = C.freeze_file(APP)
    if not ff.is_file():
        raise C.ProtectedDataError(f"no {ff.name}")
    text = ff.read_text()
    fr = json.loads(text)
    status = str(fr.get("status", ""))
    if not status.startswith("FROZEN") or "CANDIDATE" in status.upper():
        raise C.ProtectedDataError(f"FREEZE status is not a lead freeze: {status[:60]!r}")
    for k in ("authorised_by", "authorised_at", "frozen", "candidate_record_sha256"):
        if not fr.get(k):
            raise C.ProtectedDataError(f"FREEZE lacks {k}")
    cand = candidate_path()
    if not cand.is_file() or TL.file_sha(cand) != fr["candidate_record_sha256"]:
        raise C.ProtectedDataError("FREEZE does not reference the current candidate record")
    if text == cand.read_text():
        raise C.ProtectedDataError("FREEZE is a verbatim copy of the candidate")
    return fr


#: Folders the D7 code reads as a **dataset** (``read_parquet`` on the directory, or a glob): every file in them
#: must be pinned and they may hold no sub-folder, because hive discovery would read whatever is there (D4 W-a).
PINNED_DATASET_DIRS = ("processed/nars_streams", "processed/downstream_catchment", "processed/d7_mast",
                       "processed/forcings_daily")
#: Inputs read as a single named file. Siblings cannot be picked up, so the folder rule does not apply — and must
#: not: ``raw/gridmet`` holds a 1.1 GB ``sites/`` tree that no D7 code opens.
PINNED_SINGLE_FILES = ("raw/gridmet/site_cells.parquet",)


def verify_pinned_folders(app: str = APP) -> None:
    """Dataset folders hold only pinned files and no sub-folder; single-file inputs are pinned by name.

    Every pin must fall under one of the two declared lists, so a pin set that grows a new folder fails here
    instead of silently escaping the check.
    """
    pins = json.loads(TL.pins_path(app).read_text())["files"]
    pinned = {str(paths.DATA_ROOT / rel) for rel in pins}
    stray = [rel for rel in pins
             if rel not in PINNED_SINGLE_FILES and not any(rel.startswith(d + "/") for d in PINNED_DATASET_DIRS)]
    if stray:
        raise C.ProtectedDataError(f"pinned files outside the declared dataset folders: {stray[:3]}")
    for rel in PINNED_SINGLE_FILES:
        p = paths.DATA_ROOT / rel
        if not p.is_file() or str(p) not in pinned:
            raise C.ProtectedDataError(f"single-file input not pinned: {rel}")
    extra, subdirs = [], []
    for rel in PINNED_DATASET_DIRS:
        d = paths.DATA_ROOT / rel
        if not d.is_dir():
            raise C.ProtectedDataError(f"pinned dataset folder missing: {rel}")
        for q in d.rglob("*"):
            if q.is_dir():
                subdirs.append(str(q))
            elif q.is_file() and q.suffix != ".log" and str(q) not in pinned:
                extra.append(str(q))
    if subdirs:
        raise C.ProtectedDataError(f"sub-folders inside pinned dataset folders: {subdirs[:3]}")
    if extra:
        raise C.ProtectedDataError(f"unpinned files inside pinned dataset folders: {extra[:3]}")


def env_pin() -> str:
    """Environment pin without the editable install line, so an unrelated repo commit does not move it (D4 E2)."""
    import subprocess
    import sys

    out = subprocess.run([sys.executable, "-m", "pip", "freeze", "--exclude-editable"],
                         capture_output=True, text=True, check=True).stdout
    return C.sha256_text(out)


#: The frozen phase-1 record, relative to ``SENTINEL_RUNS``. It carries the selected hyperparameters and the name of
#: the primary challenger, so the test path's models are decided by this file: it is pinned (``expected`` of the data
#: pins), kept read-only and verified before the claim marker is written (lead ruling D7-2, 2026-11-12).
PHASE1_RESULTS = "downstream/troutrefuge/phase1/phase1_results.json"


def phase1_results_path():
    return paths.RUNS_ROOT / PHASE1_RESULTS


def phase1_results_sha256() -> str:
    return TL.file_sha(phase1_results_path())


def verify_frozen_artifacts() -> dict:
    """The frozen phase-1 record must exist, be read-only, and match the sha256 pinned in the data pins."""
    p = phase1_results_path()
    if not p.is_file():
        raise C.ProtectedDataError(f"frozen phase-1 record missing: {p}")
    mode = os.stat(p).st_mode & 0o777
    if mode & 0o222:
        raise C.ProtectedDataError(f"frozen phase-1 record is writable (mode {mode:o}); it must be 0444")
    want = json.loads(TL.pins_path(APP).read_text()).get("expected", {}).get("phase1_results_sha256")
    if not want:
        raise C.ProtectedDataError("the data pins do not pin phase1_results_sha256")
    got = phase1_results_sha256()
    if got != want:
        raise C.ProtectedDataError(f"frozen phase-1 record changed since the freeze ({got[:12]} != {want[:12]})")
    return {"path": str(p), "sha256": got, "mode": f"{mode:o}"}


def verify_frozen_state(split_sha: str) -> dict:
    """Every check that must hold before the claim (D4 E4: the whole frozen state, not just the code hash)."""
    fr = load_freeze()
    if fr.get("split_sha256") != split_sha:
        raise C.ProtectedDataError("split sha mismatch")
    if fr.get("registry_scoring_code_sha256") != scoring_code_sha256():
        raise C.ProtectedDataError("D7 import-closure hash changed since the freeze")
    pinned = fr.get("paths", {})
    if pinned.get("runs_root") != str(paths.RUNS_ROOT.resolve()) or pinned.get("data_root") != str(paths.DATA_ROOT.resolve()):
        raise C.ProtectedDataError("SENTINEL_RUNS / SENTINEL_DATA differ from the pinned paths")
    want_env = (fr.get("environment") or {}).get("pip_freeze_noeditable_sha256")
    if not want_env:
        raise C.ProtectedDataError("FREEZE lacks environment.pip_freeze_noeditable_sha256")
    if env_pin() != want_env:
        raise C.ProtectedDataError("python environment (pip freeze --exclude-editable) differs from the pinned one")
    TL.verify_data(APP)
    verify_pinned_folders()
    verify_frozen_artifacts()                  # D7-2: the frozen phase-1 record (models + primary challenger)
    want_p1 = (fr.get("frozen_artifacts") or {}).get("phase1_results_sha256")
    if want_p1 and want_p1 != phase1_results_sha256():
        raise C.ProtectedDataError("frozen phase-1 record differs from the sha recorded in the FREEZE")
    C.check_roles(APP, {"train", "val", "test"}, allow_test=True, split_sha=split_sha)
    return fr


def pre_claim(split_sha: str) -> dict:
    """Everything that can fail must fail here, before the claim."""
    fr = verify_frozen_state(split_sha)
    st = registry_state()
    if st["claim"] or st["sealed"] or st["aborted"] or st["scoring"]:
        raise C.ProtectedDataError("a D7 test-look registry row already exists — the look is spent")
    if TL.registry_test_rows(APP):
        raise C.ProtectedDataError("test rows already registered for D7")
    return fr


def claim(split_sha: str) -> dict:
    """Marker first, then the claim row: an interrupt must spend the look, never leave a marker-only state."""
    rec = TL.authorise(APP, split_sha)          # check_roles + registry test rows == 0 + O_EXCL marker
    try:
        TL.log_test_metric(app=APP, split_sha=split_sha, experiment="test_look_claim", model="look_claimed",
                           metric="claimed", value=1.0, split="test_claim",
                           extra={"pid": rec["pid"], "host": rec["host"], "freeze_sha256": rec["freeze_sha256"],
                                  "claimed": rec["claimed"]})
    except BaseException as e:   # noqa: BLE001 — incl. KeyboardInterrupt / SystemExit
        abort(split_sha, f"claim row not written: {e!r}")
        raise
    return rec


def require_open(split_sha: str) -> None:
    """Gate on every read of test-cycle rows (``troutrefuge.build_frame(include_test=True)`` calls this)."""
    TL.require_authorised(APP, split_sha)
    mk = json.loads(TL.marker_path(APP).read_text())
    if mk.get("pid") != os.getpid() or mk.get("host") != socket.gethostname():
        raise C.ProtectedDataError("test rows are reachable only inside the claiming process")
    d = TL.look_dir(APP)
    if any((d / x).exists() for x in ("PREDICTIONS_SAVED.json", "SCORED.json", "ABORTED.json")):
        raise C.ProtectedDataError("test access is closed (sealed, scored or aborted)")
    st = registry_state()
    mine = [r for r in st["claim"] if (r.get("extra") or {}).get("pid") == os.getpid()]
    if not mine or st["sealed"] or st["aborted"] or st["scoring"]:
        raise C.ProtectedDataError("no open registry claim of this process (or the look is sealed/aborted/scored)")
    fr = json.loads(C.freeze_file(APP).read_text())
    if fr.get("registry_scoring_code_sha256") != scoring_code_sha256():
        raise C.ProtectedDataError("D7 import-closure hash changed")


def seal(split_sha: str, pred) -> dict:
    """Both tracks' predictions are sealed in one file, before any scoring row is written."""
    rec = TL.save_predictions(APP, split_sha, pred)        # O_EXCL PREDICTIONS_SAVED + sha
    p = TL.look_dir(APP) / "predictions.parquet"
    os.chmod(p, 0o444)
    TL._excl_write(TL.look_dir(APP) / "SHA256SUMS", {"predictions.parquet": rec["sha256"]})
    TL.log_test_metric(app=APP, split_sha=split_sha, experiment="test_look_claim", model="seal", metric="n_rows",
                       value=float(rec["n_rows"]), split="test_sealed",
                       extra={"sha256": rec["sha256"], "pid": os.getpid()})
    return rec


def abort(split_sha: str, reason: str) -> None:
    d = TL.look_dir(APP)
    if (d / "PREDICTIONS_SAVED.json").exists():
        return                                             # already sealed: the look is spent either way
    if (d / "ABORTED.json").exists():
        return                                             # already closed (D4 wart: no second abort, no second row)
    try:
        TL._excl_write(d / "ABORTED.json", {"reason": reason[:500], "pid": os.getpid(),
                                            "aborted": time.strftime("%Y-%m-%dT%H:%M:%S")})
    finally:
        from ...core.registry import log_result

        log_result(workstream=C.WORKSTREAM, experiment=CLAIM_EXPERIMENT, model="abort", metric="aborted", value=1.0,
                   split="test_aborted", n=None, notes=reason[:500],
                   extra={"pid": os.getpid(), "host": socket.gethostname(), "split_sha256": split_sha, "test_look": True})


def mark_scored(summary: dict) -> None:
    TL.mark_scored(APP, summary)
