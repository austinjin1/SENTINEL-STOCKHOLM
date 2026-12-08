#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Write FREEZE_orbit.json for candidate 3a7eab0b (lead rulings 04, row f81c867a13b3: the candidate stays unchanged)
and run the 0444 list — step 2 of the lead's sequence, AFTER the reviewer has verified the O19 script and the N-2 tests.
The lead then commits and pushes, and gives the go; no look runs before it.

1. Preconditions: the candidate is 3a7eab0b…; the frozen set and code hash equal the candidate's; neither look has a
   registry row or a claim marker; the O19 script's current sha256 has a pin row; the FREEZE on disk is the superseded
   1aa51a15… (deviations_01 D-1) or absent.
2. The superseded FREEZE is archived (0444) under sentinel_runs/orbit/round3/.
3. The new FREEZE is the candidate plus the lead's AUTH keys (status FROZEN, authorised_by, authorised,
   candidate_sha256), written atomically with mode 0444; ``guard.load_freeze()`` must accept it.
4. The 0444 list: every path of the previous list (freeze_0444_sha256_20261208.txt) plus the new FREEZE, the O19
   script, its pin writer, both new test files and the pre-flight script, set to 0444 and hashed; written beside
   the previous list.

    python -B scripts/adhoc/orbit/orbit_r3_write_freeze_v2.py --review <reviewer's verification file> [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from sentinel.core import paths  # noqa: E402
from sentinel.models.orbit import guard  # noqa: E402
from sentinel.models.orbit import testlook as TL  # noqa: E402

CANDIDATE_SHA = "3a7eab0b305fe2d42c278040c030c021458d05d38abaa25af7a3b80fa0244745"
OLD_FREEZE_SHA = "1aa51a15cc5093bf0b69f99eec8cbd66f3059ed810d5af633cda99cdeeea7a41"
FREEZE = REPO / "docs" / "preregistration" / "FREEZE_orbit.json"
CANDIDATE = REPO / "docs" / "preregistration" / "orbit_freeze_candidate.json"
O19 = REPO / "scripts" / "adhoc" / "orbit" / "orbit_wb_sensitivity.py"
PREFLIGHT = REPO / "scripts" / "adhoc" / "orbit" / "orbit_r3_preflight.py"
ROUND3 = paths.RUNS_ROOT / "orbit" / "round3"
OLD_LIST = ROUND3 / "freeze_0444_sha256_20261208.txt"
NEW_LIST = ROUND3 / "freeze_0444_sha256_20261208_v2.txt"
# the lead (2026-12-08, after the O19 / N-2 PASS): also the O19 pin writer and both new test files
EXTRA_0444 = ("scripts/adhoc/orbit/orbit_r3_wbsens_pin.py", "tests/test_orbit_perseed.py",
              "tests/test_orbit_wb_sensitivity.py")


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def preconditions() -> dict:
    if sha(CANDIDATE) != CANDIDATE_SHA:
        raise SystemExit(f"candidate is {sha(CANDIDATE)[:12]}…, not {CANDIDATE_SHA[:12]}…")
    cand = json.loads(CANDIDATE.read_text())
    frozen, code = guard.frozen_files(), guard.scoring_code_sha256()
    if sorted(frozen) != sorted(cand["frozen_files"]) or code != cand["scoring_code_sha256"]:
        raise SystemExit(f"the frozen set moved: {len(frozen)} files, code {code[:12]}…")
    for look in TL.LOOKS:
        exp = TL.experiment(look, cand["data_version"])
        if TL.registry_rows(exp) or TL.marker(look).exists():
            raise SystemExit(f"{look} already has rows or a claim marker: no FREEZE is written after a claim")
    o19 = sha(O19)
    reg = REPO / "results" / "registry.jsonl"
    pins = [json.loads(l)["id"] for l in reg.open() if "orbit_round3/wb_sensitivity_pin" in l and o19 in l]
    if not pins:
        raise SystemExit(f"O19 script {o19[:12]}… has no pin row")
    old = sha(FREEZE) if FREEZE.exists() else None
    if old not in (None, OLD_FREEZE_SHA):
        raise SystemExit(f"the FREEZE on disk is {old[:12]}…, neither the superseded 1aa51a15… nor absent")
    return {"candidate": cand, "code": code, "n_frozen": len(frozen), "o19_sha256": o19, "o19_pin": pins[-1],
            "old_freeze": old}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review", required=True, help="the reviewer's verification of the O19 script and N-2 tests")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    review = Path(a.review)
    if not review.is_file():
        raise SystemExit(f"--review {review} does not exist")
    pre = preconditions()
    body = dict(pre["candidate"])
    body.update({
        "status": "FROZEN",
        "authorised_by": (
            "lead (M2 coordinator): FREEZE of candidate 3a7eab0b requested 2026-12-08 in lead rulings 04 "
            "(docs/preregistration/orbit_round3_lead_rulings_04.md, row f81c867a13b3), which settle the per-seed "
            "re-review's C-1 to C-4 by pre-look rulings O16-O19 and keep the candidate unchanged (O20, O21 apply), "
            f"after the reviewer's verification of the O19 script (sha256 {pre['o19_sha256'][:12]}…, pin row "
            f"{pre['o19_pin']}) and the N-2 tests ({review.name}, sha256 {sha(review)[:12]}…); prepared by the M2 "
            "engineer from the candidate; supersedes FREEZE 1aa51a15 (commit c0606d7), revoked before any claim "
            "(orbit_round3_deviations_01.md D-1); the look runs only from the commit carrying this FREEZE (N-3) and "
            "not before the lead's go"),
        "authorised": time.strftime("%Y-%m-%d"),
        "candidate_sha256": CANDIDATE_SHA,
    })
    diff = sorted(k for k in set(body) | set(pre["candidate"]) if k not in guard.AUTH_KEYS
                  and body.get(k) != pre["candidate"].get(k))
    if diff:
        raise SystemExit(f"the FREEZE would differ from the candidate in {diff}")
    text = json.dumps(body, indent=1) + "\n"
    print(json.dumps({"dry_run": a.dry_run, "n_frozen_files": pre["n_frozen"], "scoring_code_sha256": pre["code"],
                      "old_freeze_sha256": pre["old_freeze"], "o19_pin": pre["o19_pin"],
                      "new_freeze_sha256_if_written": hashlib.sha256(text.encode()).hexdigest()}, indent=1))
    if a.dry_run:
        return 0
    ROUND3.mkdir(parents=True, exist_ok=True)
    if pre["old_freeze"]:
        arch = ROUND3 / f"FREEZE_orbit_superseded_{OLD_FREEZE_SHA[:8]}.json"
        if not arch.exists():
            shutil.copy2(FREEZE, arch)
            os.chmod(arch, 0o444)
        if sha(arch) != OLD_FREEZE_SHA:
            raise SystemExit(f"archive {arch} does not hold the superseded FREEZE")
        print(f"superseded FREEZE archived: {arch} ({OLD_FREEZE_SHA})")
    tmp = FREEZE.with_suffix(f".json.tmp{os.getpid()}")
    fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    with os.fdopen(fd, "w") as fh:
        fh.write(text)
    os.replace(tmp, FREEZE)
    fz = guard.load_freeze()
    print(f"FREEZE written: {FREEZE} sha256 {fz['_sha256']}; load_freeze OK (status {fz['status']}, candidate "
          f"{fz['candidate_sha256'][:12]}…)")
    paths_ = [line.split("  ", 1)[1] for line in OLD_LIST.read_text().splitlines() if line.strip()]
    paths_ += [str(FREEZE), str(O19), str(PREFLIGHT)] + [str(REPO / r) for r in EXTRA_0444]
    seen, out = set(), []
    for p in paths_:
        if p in seen:
            continue
        seen.add(p)
        os.chmod(p, 0o444)
        out.append(f"{sha(p)}  {p}")
    NEW_LIST.write_text("\n".join(out) + "\n")
    os.chmod(NEW_LIST, 0o444)
    print(f"0444 list: {NEW_LIST} ({len(out)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
