#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Pre-flight of ONE v1 look, run immediately before its claim (lead ruling O21 / per-seed re-review N-3; R3 runbook
item (c); R-24). Read-only: it claims nothing, loads no protected row and writes nothing.

It prints, from command output, and refuses (exit 2, ``REFUSED``) unless every check holds:
1. ``git rev-parse HEAD`` equals ``--expect-head`` (the commit that carries the new FREEZE, named in the lead's go);
2. sha256 of ``docs/preregistration/FREEZE_orbit.json`` equals ``--expect-freeze``;
3. the FREEZE, the candidate, every frozen file and the O19 script are tracked and identical to HEAD;
4. ``guard.load_freeze()`` accepts the FREEZE (status, authorisation, candidate, code hash, split, manifest);
5. all 16 frozen artifacts (both looks: 10 networks, 2 fitted baselines, 2 event and 2 conformal artifacts) re-hash to
   ``weights_sha256``;
6. the data pins and the third-party environment verify (as the look itself checks them);
7. R-24: this look's folder is empty or absent and its experiment has no registry row; the other look is either
   untouched or finished (scored or aborted), never in progress (ONE look at a time);
8. the O19 sensitivity script's current sha256 has a pin row (so it can run after the look).

    python -B scripts/adhoc/orbit/orbit_r3_preflight.py --look M2/test --expect-head <sha> --expect-freeze <sha256>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from sentinel.models.orbit import guard  # noqa: E402
from sentinel.models.orbit import testlook as TL  # noqa: E402

FREEZE = "docs/preregistration/FREEZE_orbit.json"
CANDIDATE = "docs/preregistration/orbit_freeze_candidate.json"
O19_SCRIPT = "scripts/adhoc/orbit/orbit_wb_sensitivity.py"
O19_PIN = "orbit_round3/wb_sensitivity_pin"


class Refused(RuntimeError):
    pass


def sh(*cmd) -> str:
    return subprocess.run(cmd, cwd=REPO, check=True, capture_output=True, text=True).stdout.strip()


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def artifacts(freeze: dict) -> list[tuple[str, str]]:
    """(weights_sha256 key, path) of every artifact either look verifies (orbit_test.main)."""
    out = []
    for art, sfx in ((freeze, ""), (freeze["track_u"], "_track_u")):
        out += [(Path(c).parent.name, str(c)) for c in art["satwq_checkpoints"]]
        out.append((f"fitted_baselines{sfx}", str(art["fitted_baselines"])))
        if art.get("events_artifact"):
            out.append((f"events_orbit{sfx}", str(art["events_artifact"])))
        if art.get("conformal_artifact"):
            out.append((f"conformal_orbit{sfx}", str(art["conformal_artifact"])))
    return out


def look_state(look: str, version: str) -> dict:
    d = TL.look_dir(look)
    files = sorted(p.relative_to(d).as_posix() for p in d.rglob("*")) if d.is_dir() else []
    return {"dir": str(d), "exists": d.is_dir(), "files": files,
            "registry_rows": TL.registry_rows(TL.experiment(look, version)),
            "finished": any((d / f).exists() for f in ("SCORED.json", "ABORTED.json"))}


def preflight(look: str, expect_head: str, expect_freeze: str, *, log=print) -> dict:
    head = sh("git", "rev-parse", "HEAD")
    log(f"$ git rev-parse HEAD\n{head}")
    if len(expect_head) < 7 or not head.startswith(expect_head):
        raise Refused(f"HEAD {head} is not the commit of the go ({expect_head})")
    fz = sha(REPO / FREEZE)
    log(f"$ sha256sum {FREEZE}\n{fz}  {FREEZE}")
    if fz != expect_freeze:
        raise Refused(f"FREEZE sha256 {fz} is not the go's {expect_freeze}")
    freeze = guard.load_freeze()
    log(f"load_freeze: OK status={freeze['status']} candidate={freeze['candidate_sha256'][:12]}… "
        f"code={freeze['scoring_code_sha256'][:12]}… authorised={freeze['authorised']}")
    tracked = [FREEZE, CANDIDATE, O19_SCRIPT] + guard.frozen_files()
    sh("git", "ls-files", "--error-unmatch", *tracked)                 # raises if any is untracked
    changed = sh("git", "diff", "--name-only", "HEAD", "--", *tracked)
    if changed:
        raise Refused(f"working tree differs from HEAD in: {changed.splitlines()[:5]}")
    log(f"git: {len(tracked)} files (FREEZE, candidate, O19 script, {len(tracked) - 3} frozen) tracked and == HEAD")
    arts = artifacts(freeze)
    if len(arts) != len(freeze["weights_sha256"]):
        raise Refused(f"{len(arts)} artifacts named by the looks, {len(freeze['weights_sha256'])} frozen hashes")
    for name, path in arts:
        log(f"weights OK  {guard.verify_weights(freeze, name, path)}  {name}  {path}")
    TL.verify_data_pins(freeze)
    env = guard.verify_environment(freeze)
    log(f"data pins: OK; environment: OK {env}")
    other = [x for x in TL.LOOKS if x != look][0]
    me, ot = look_state(look, freeze["data_version"]), look_state(other, freeze["data_version"])
    log(f"R-24 {look}: {json.dumps(me)}")
    log(f"R-24 {other}: {json.dumps(ot)}")
    if me["files"] or me["registry_rows"]:
        raise Refused(f"{look} folder not empty or registry rows exist: the look was used")
    if (ot["files"] or ot["registry_rows"]) and not ot["finished"]:
        raise Refused(f"{other} is in progress: one look at a time")
    o19 = sha(REPO / O19_SCRIPT)
    pins = [r for r in TL_registry() if r.get("experiment") == O19_PIN and (r.get("extra") or {}).get("sha256") == o19]
    if not pins:
        raise Refused(f"O19 script sha256 {o19[:12]}… has no pin row")
    log(f"O19 pin: {pins[0]['id']} {pins[0]['timestamp']} sha256 {o19}")
    return {"look": look, "head": head, "freeze_sha256": fz, "n_weights": len(arts), "o19_pin": pins[0]["id"]}


def TL_registry() -> list[dict]:
    reg = REPO / "results" / "registry.jsonl"
    with reg.open() as fh:
        return [json.loads(line) for line in fh if O19_PIN in line]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--look", required=True, choices=list(TL.LOOKS))
    ap.add_argument("--expect-head", required=True)
    ap.add_argument("--expect-freeze", required=True)
    a = ap.parse_args(argv)
    try:
        res = preflight(a.look, a.expect_head, a.expect_freeze)
    except (Refused, guard.ProtectedDataError, subprocess.CalledProcessError) as e:
        print(f"REFUSED: {type(e).__name__}: {e}")
        return 2
    print(f"PRE-FLIGHT PASS {json.dumps(res)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
