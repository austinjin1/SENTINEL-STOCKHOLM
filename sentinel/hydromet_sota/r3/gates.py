# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""K1 outcome and the C1-B equivalence record, enforced in code (independent review of code-pin v2, F3; re-review of
v3, R-A and L1; lead K1 ruling 2026-12-07, row ``17dbf830c768``, ``hydromet_round3_k1_lead_ruling_20261207.md``).

* R1: C1-A is DROPPED (it failed K1 at attempts 1 and 2). It is refused, always.
* R2, R3: C1-B (with its one fix) and the free head B (mirroring B) are the only neural configurations; each may fit
  only with a K1 pass in the final attempt's record (``smoke/k1_smoke_attempt3.json``): attempt 3, finite gradients
  and a median step of at most 0.3 s, written by the pinned attempt-3 script under a registered code-pin entry, the
  ruling row cited (L1: the record's booleans are not trusted alone).
* R-A: C1-B (the CUDA-graphed step) also needs the two-batch GPU equivalence record (``smoke/fast_equivalence.json``,
  pass), registered from its pinned script with the record's sha256.
* Every other (arm, configuration) — the free head A included — is refused.
"""

from __future__ import annotations

import json
from pathlib import Path

from ...core import paths
from . import pins as PINS

RULING_ROW = "17dbf830c768"
DROPPED = {("c1", "A"): "dropped at K1 (lead ruling R1, row 17dbf830c768): failed attempts 1 and 2"}
CANDIDATES = {("c1", "B"), ("free_head", "B")}
SMOKE = paths.RUNS_ROOT / "hydromet" / "round3" / "smoke"
K1_RECORD = SMOKE / "k1_smoke_attempt3.json"
K1_SCRIPT = "scripts/train/hydromet_r3_k1_smoke_attempt3.py"
EQ_RECORD = SMOKE / "fast_equivalence.json"
EQ_SCRIPT = "scripts/eval/hydromet_r3_fast_equivalence.py"
EQ_EXPERIMENT = "hydromet_round3/fast_equivalence"
S_PER_STEP_MAX = 0.3


class K1Refused(SystemExit):
    pass


def _producer_error(rec: dict, script_rel: str) -> str | None:
    """None if ``rec`` names a code-pin entry that exists, has a registry row, and pins ``script_rel`` with the sha256
    of the script as it is now (and as the record says, when it says)."""
    sha = rec.get("code_pin_entry_sha256")
    p = PINS.entry_path_by_sha(sha) if sha else None
    if p is None:
        return f"names no existing code-pin entry ({sha})"
    if PINS.row_of_entry(sha) is None:
        return f"its code-pin entry {p.name} has no registry row"
    pinned = json.loads(p.read_text())["files"].get(script_rel)
    now = PINS.sha256(PINS.resolve(script_rel))
    if pinned is None or pinned != now:
        return f"{script_rel} is not pinned by {p.name} as it is now"
    if rec.get("script_sha256") not in (None, now):
        return f"was written by another version of {script_rel}"
    return None


def assert_k1_pass(arm: str, config: str, record: Path | None = None, *, eq_record: Path | None = None,
                   verify: bool = True) -> dict:
    """Return the arm's K1 entry; raise :class:`K1Refused` unless every condition above holds. ``verify=False`` (tests
    only) skips the checks against the registry and the pinned scripts."""
    key = (arm, config)
    if key in DROPPED:
        raise K1Refused(f"{arm}_{config}: {DROPPED[key]}")
    if key not in CANDIDATES:
        raise K1Refused(f"{arm}_{config}: not a K1 candidate (rulings R1–R3: only c1_B and free_head_B)")
    rec_path = Path(record) if record is not None else K1_RECORD
    if not rec_path.exists():
        raise K1Refused(f"{arm}_{config}: no K1 record ({rec_path}): K1 before any LORO-dev fit")
    rec = json.loads(rec_path.read_text())
    entry = rec.get("arms", {}).get(f"{arm}_{config}")
    if not entry or not entry.get("k1_pass") or not entry.get("grads_finite"):
        raise K1Refused(f"{arm}_{config}: no K1 pass in {rec_path.name}: {entry}")
    if not (float(entry.get("s_per_step_median", 1e9)) <= S_PER_STEP_MAX):
        raise K1Refused(f"{arm}_{config}: s/step {entry.get('s_per_step_median')} > {S_PER_STEP_MAX}")
    if rec.get("attempt") != 3:
        raise K1Refused(f"{rec_path.name} is not attempt 3 (the final one ruled)")
    if rec.get("ruling", {}).get("row") != RULING_ROW:
        raise K1Refused(f"{rec_path.name} does not cite the K1 ruling row {RULING_ROW}")
    if verify:
        err = _producer_error(rec, K1_SCRIPT)
        if err:
            raise K1Refused(f"{rec_path.name} {err}")
    if arm == "c1":
        assert_equivalence(eq_record, verify=verify)
    return entry


def assert_equivalence(eq_record: Path | None = None, *, verify: bool = True) -> dict:
    """R-A: the two-batch GPU equivalence of the CUDA-graphed C1-B step, passed and registered."""
    p = Path(eq_record) if eq_record is not None else EQ_RECORD
    if not p.exists():
        raise K1Refused(f"c1_B: no GPU equivalence record ({p}): run {EQ_SCRIPT} --register first (R-A)")
    rec = json.loads(p.read_text())
    if not rec.get("pass") or len(rec.get("batches", {})) < 2 or not rec.get("params_equal_after_adam_step"):
        raise K1Refused(f"c1_B: the equivalence record {p.name} does not pass on two batches: {rec.get('pass')}")
    if not rec.get("inputs_differ_between_batches") or not rec.get("eager_outputs_differ_between_batches"):
        raise K1Refused(f"c1_B: the equivalence record {p.name} does not show that batch 2's inputs and eager outputs "
                        "differ from batch 1's (lead ruling D3-5 (a): the check must not pass vacuously)")
    if verify:
        row = PINS.registered_record(EQ_EXPERIMENT, PINS.sha256(p))
        if row is None or row.get("value") != 1.0:
            raise K1Refused(f"c1_B: {p.name} (as it is now) has no registered passing row in {EQ_EXPERIMENT}")
        err = _producer_error(rec, EQ_SCRIPT)
        if err:
            raise K1Refused(f"c1_B: {p.name} {err}")
    return rec
