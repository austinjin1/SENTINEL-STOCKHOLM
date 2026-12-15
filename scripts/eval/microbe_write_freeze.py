#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The LEAD's step: write ``docs/preregistration/FREEZE_microbe.json`` from the reviewed NEON freeze candidate.

Dry run by default (prints the record and every check, writes nothing). ``--write`` writes it once (O_EXCL, 0444).

    python -I -B scripts/eval/microbe_write_freeze.py --authorised-by "<lead>" --authorised 2026-12-15 \\
        --expect-candidate-sha <sha256 of FREEZE_microbe_candidate.json> \\
        --expect-neon-hash <NEON scoring_code_sha256> --expect-england-hash <England scoring_code_sha256> \\
        --pending-resolved "<how each pending item of the candidate was closed>"      [--write]

**What it adds to the candidate.** Every other key is copied unchanged.
- ``status`` ``FROZEN``.
- ``authorised_by`` and ``authorised`` (the date given).
- ``frozen_utc`` (now, UTC with offset).
- ``candidate_sha256``: the sha256 of the exact candidate bytes read once, checked and built from (review W-1).
- ``pending_resolved`` (the lead's text). The candidate's ``pending`` list is moved to ``pending_at_candidate``
  (review W-2).

It removes the candidate markers (``testlook.NOT_FREEZE_MARKERS``: ``NOT_A_FREEZE``, ``candidate``,
``partial_rehearsal_only``).

**Refusals** (nothing is written):
- the candidate's sha256 is not ``--expect-candidate-sha``;
- the NEON scoring hash now is not ``--expect-neon-hash``, or not the candidate's ``scoring_code_sha256``;
- the England scoring hash now is not ``--expect-england-hash``;
- ``FREEZE_microbe.json`` already exists;
- the registry already holds any row of either NEON look (``M3/test``, ``M3/test_b``, setup rows included), or a look
  folder exists;
- the edit-hold marker is down;
- ``--pending-resolved`` is missing while the candidate lists pending items;
- the built record fails the guard's own checks: required keys, the split pin, and the data, artefact and governing
  pins.

**After the write** (with ``--write``), it re-runs on the written file the checks the look itself runs before its
claim: ``testlook.load_freeze`` (with the code hash), ``verify_data_pins``, ``verify_artifacts``,
``verify_governing`` and ``microbe_final.check_event_maps``. The look also runs ``prefit_look.check_before_claim``,
a CPU step of up to 6 h (lead ruling 2026-12-14), and the N-4 preload and re-check. This script does not run those.

**If a post-write check fails** (review W-3): the 0444 file stays. The lead deletes it (``chmod u+w``, then ``rm``)
BEFORE any claim, fixes the cause, and re-runs from the dry run. No look may be claimed on a FREEZE whose post-write
checks did not all pass.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sentinel.core import paths  # noqa: E402

CANDIDATE = REPO / "docs" / "preregistration" / "FREEZE_microbe_candidate.json"
HOLD = paths.RUNS_ROOT / "microbe" / "round3" / "EDIT_HOLD_ACTIVE"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build(a, cand_text: str, cand_sha: str, TL) -> dict:
    fr = json.loads(cand_text)
    for k in TL.NOT_FREEZE_MARKERS:
        fr.pop(k, None)
    pending = fr.pop("pending", None) or []
    if pending and not a.pending_resolved:
        raise SystemExit(f"the candidate lists {len(pending)} pending items: give --pending-resolved")
    fr.update({"status": "FROZEN", "authorised_by": a.authorised_by, "authorised": a.authorised,
               "frozen_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
               "candidate_sha256": cand_sha, "pending_at_candidate": pending,
               "pending_resolved": a.pending_resolved or ""})
    return fr


def main(argv=None) -> int:
    from sentinel.models.microbe import testlook as TL
    from sentinel.models.microbe import testlook_ea as EA

    ap = argparse.ArgumentParser()
    ap.add_argument("--authorised-by", required=True)
    ap.add_argument("--authorised", required=True, help="ISO date of the lead's authorisation")
    ap.add_argument("--expect-candidate-sha", required=True)
    ap.add_argument("--expect-neon-hash", required=True)
    ap.add_argument("--expect-england-hash", required=True)
    ap.add_argument("--pending-resolved", default=None)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    dt.date.fromisoformat(a.authorised)
    out = Path(TL.FREEZE_DIR) / TL.FREEZE_NAME
    cand_bytes = CANDIDATE.read_bytes()                # read ONCE: these bytes are hashed, checked and built from (W-1)
    cand_text = cand_bytes.decode("utf-8")
    cand_sha = hashlib.sha256(cand_bytes).hexdigest()
    cand = json.loads(cand_text)
    checks = {}
    if cand_sha != a.expect_candidate_sha:
        raise SystemExit(f"candidate sha256 {cand_sha} is not the expected {a.expect_candidate_sha}")
    neon, england = TL.scoring_code_sha256(), EA.scoring_code_sha256()
    if neon != a.expect_neon_hash or neon != cand.get("scoring_code_sha256"):
        raise SystemExit(f"NEON scoring hash {neon} is not the expected {a.expect_neon_hash} "
                         f"or the candidate's {cand.get('scoring_code_sha256')}")
    if england != a.expect_england_hash:
        raise SystemExit(f"England scoring hash {england} is not the expected {a.expect_england_hash}")
    checks["hashes"] = {"neon": neon, "england": england, "candidate": cand_sha}
    if out.exists():
        raise SystemExit(f"{out} already exists: the freeze is written once")
    rows = [r for r in TL.test_rows() if r.get("experiment") in
            {e for look in TL.LOOKS for e in TL.LOOK_EXPERIMENTS[look]}]
    if rows or any(TL.look_dir(look).exists() for look in TL.LOOKS):
        raise SystemExit(f"a NEON look was already touched: {len(rows)} registry rows; folders "
                         f"{[str(TL.look_dir(look)) for look in TL.LOOKS if TL.look_dir(look).exists()]}")
    if not HOLD.exists():
        raise SystemExit(f"{HOLD} is down: the scoring sets are not held")
    fr = build(a, cand_text, cand_sha, TL)
    missing = [k for k in TL.FREEZE_KEYS if not fr.get(k)]
    if missing:
        raise SystemExit(f"the record lacks {missing}")
    if sha(Path(TL.FREEZE_DIR) / "microbe_split.json") != fr["split_sha256"]:
        raise SystemExit("microbe_split.json differs from the candidate's split_sha256")
    checks["data_pins"] = TL.verify_data_pins(fr)
    checks["artifacts"] = TL.verify_artifacts(fr)
    checks["governing"] = sorted(TL.verify_governing(fr))
    text = json.dumps(fr, indent=1, default=str)
    print(json.dumps({"would_write": str(out), "added": {k: fr[k] for k in (
        "status", "authorised_by", "authorised", "frozen_utc", "candidate_sha256", "pending_resolved")},
        "removed": [k for k in (*TL.NOT_FREEZE_MARKERS, "pending") if k in cand],
        "checks": {"hashes": checks["hashes"], "data_pins": "ok", "artifacts": "ok",
                   "governing_files": len(checks["governing"])}}, indent=1, default=str))
    if not a.write:
        print("dry run: nothing written")
        return 0
    data = text.encode("utf-8")
    fd = os.open(out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    written = TL.load_freeze()                                   # the look's own load, with the code hash
    if written["_sha256"] != hashlib.sha256(data).hexdigest():
        raise SystemExit("the FREEZE on disk is not the bytes written: delete it before any claim (W-3)")
    TL.verify_data_pins(written)
    TL.verify_artifacts(written)
    TL.verify_governing(written)
    spec = importlib.util.spec_from_file_location("microbe_final_freeze", REPO / "scripts/eval/microbe_final.py")
    fin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fin)
    fin.check_event_maps(written)
    print(json.dumps({"written": str(out), "freeze_sha256": written["_sha256"],
                      "post_write_checks": ["load_freeze (code hash)", "verify_data_pins", "verify_artifacts",
                                            "verify_governing", "check_event_maps"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
