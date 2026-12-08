#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Is gate K2 ready to run as stamped? This is finding F2 of the second review of v7, approved by the lead on
2026-12-08: the K2 waiter must require the lead's stamp of the entry K2 verifies. Read-only: exit 0 when every
condition holds, 1 otherwise, printing each one.

    python -B scripts/eval/hydromet_r3_k2_ready.py

**Conditions:**
1. **The entry K2 verifies.** The latest code-pin entry verifies (every file unchanged, registered, current), and
   the lead stamped it: a current row written by the lead whose ``extra.sha256`` maps the entry's path to its
   sha256.
2. **The entries the inputs were made under.** Every entry under which a G1c-Ta candidate was fitted
   (``cand/*.json``), or a current Pc-Q row was written, has such a current lead stamp. K2 counts G1c-Ta and the
   re-run Pc-Q only after their entries are verified (lead rulings 2026-12-08).
3. **Pc-Q.**
   - The stability check is current, passes (``all_ok``) and found 0 cells out of range.
   - A current ``rows_counted`` status row names exactly the current Pc-Q rows.
4. **C1-B and free head B.** Their status row ``b6b9332f5209`` is current.
5. **GBMs.** ``selection.json`` exists for G1c, G2c and G1c-Ta, with a current selection row per target, and no
   selection is running.
6. **Inputs.** All nine K2 models have ``pred_scored.npz`` on all six folds.
7. **K2 has not run:** no ``k2/k2_result.json`` and no ``M6R3/k2`` row.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

FOLDS = ["R1_northeast", "R2_southeast", "R3_midwest_greatlakes", "R4_plains_texas", "R5_southwest_basin", "R6_pacific"]
MODELS = ["c1_B", "free_head_B", "g1c", "g2c", "g1c_ta", "pc", "pcq", "rtd_fixed", "rtd_published"]
C1B_STATUS = "b6b9332f5209"


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _running(script: str) -> bool:
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                if script in (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace"):
                    return True
            except OSError:
                pass
    return False


def main() -> int:
    from sentinel.core import paths
    from sentinel.core.registry import read_registry
    from sentinel.hydromet_sota.r3 import gbm_c as GC
    from sentinel.hydromet_sota.r3 import pins as PINS

    rows = read_registry()
    superseded = {r.get("supersedes") for r in rows if r.get("supersedes")}
    current = [r for r in rows if r["id"] not in superseded]
    loro = paths.RUNS_ROOT / "hydromet" / "round3" / "loro"
    checks = {}

    def stamped(sha: str) -> str | None:
        p = PINS.entry_path_by_sha(sha)
        if p is None:
            return None
        rel = PINS.rel_of(p)
        for r in current:
            ex = r.get("extra") or {}
            if ex.get("written_by") == "lead" and (ex.get("sha256") or {}).get(rel) == sha:
                return r["id"]
        return None

    try:
        k2_sha, _, k2_row = PINS.verify_entry(None)
        st = stamped(k2_sha)
        checks["1 entry K2 verifies is stamped"] = (st is not None, f"entry row {k2_row}, stamp {st}")
    except SystemExit as e:
        checks["1 entry K2 verifies is stamped"] = (False, f"entry does not verify: {e}")
    shas = set()
    for f in FOLDS:
        for j in (loro / "g1c_ta" / f / "s0" / "cand").glob("*.json"):
            shas.add(json.loads(j.read_text()).get("code_pin_entry_sha256"))
    pcq_rows = {r["model"]: r for r in current if r.get("experiment") == "M6R3/loro_dev_v1"
                and r.get("model", "").startswith("pcq.") and r.get("metric") == "es_J_T"}
    shas |= {(r.get("extra") or {}).get("code_pin_entry_sha256") for r in pcq_rows.values()}
    unstamped = sorted(str(s)[:12] for s in shas if s is None or stamped(s) is None)
    checks["2 G1c-Ta and Pc-Q entries are stamped"] = (not unstamped and bool(shas), f"unstamped {unstamped}")
    stab = [r for r in current if r.get("experiment") == "hydromet_round3/pcq_stability_check"]
    ok3a = len(stab) == 1 and float(stab[0]["value"]) == 0.0 and (stab[0].get("extra") or {}).get("all_ok") is True
    cnt = [r for r in current if r.get("experiment") == "hydromet_round3/rows_counted" and r.get("metric") == "rows_counted"
           and r.get("model", "").startswith("pcq")]
    want = {f"pcq.{f}_s0": pcq_rows.get(f"pcq.{f}_s0", {}).get("id") for f in FOLDS}
    ok3b = len(cnt) == 1 and None not in want.values() and \
        {f"pcq.{f}_s0": i for f, i in ((cnt[0].get("extra") or {}).get("counted_rows") or {}).items()} == want
    checks["3 Pc-Q stability check and counted rows"] = (ok3a and ok3b, f"stability rows {len(stab)}, status rows {len(cnt)}")
    checks["4 C1-B / free head B status row current"] = (any(r["id"] == C1B_STATUS for r in current), C1B_STATUS)
    sel_ok, sel_info = True, {}
    for v in ("g1c", "g2c", "g1c_ta"):
        have = {r["model"] for r in current if r.get("experiment") == "M6R3/loro_dev_v1"
                and r.get("model", "").startswith(f"{v}.select.")}
        need = {f"{v}.select.{t}" for t in GC.TARGETS}
        sel_info[v] = (loro / v / "selection.json").exists() and need <= have
        sel_ok &= sel_info[v]
    sel_ok &= not _running("hydromet_r3_gbm_select.py")
    checks["5 GBM selections registered"] = (sel_ok, json.dumps(sel_info))
    missing = [f"{m}/{f}" for m in MODELS for f in FOLDS if not (loro / m / f / "s0" / "pred_scored.npz").exists()]
    checks["6 all K2 inputs present"] = (not missing, f"missing {len(missing)}")
    ran = (paths.RUNS_ROOT / "hydromet" / "round3" / "k2" / "k2_result.json").exists() or \
        any(r.get("experiment") == "M6R3/k2" for r in rows)
    checks["7 K2 not yet run"] = (not ran, "")
    for k, (ok, why) in checks.items():
        print(f"{'OK ' if ok else 'NO '} {k}: {why}")
    return 0 if all(ok for ok, _ in checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
