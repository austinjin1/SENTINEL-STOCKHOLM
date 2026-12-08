#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M1 SENTINEL-Sonde: draw of the M1-test England (EA) block -> ``docs/preregistration/sonde_ea_split.json``.

Authority
---------
* ``docs/plans/ea_england_allocation.md``, lead decision 2026-11-09 (approved variant):
  - M1 draws its M1-test groups **only from M6's published non-test-role basin groups**, after M6's EA split is frozen;
  - **at most 20 %** of those groups, by a seeded hash over group ids;
  - pre-2023-10-01 data only;
  - the list and its sha256 are written before any M1 fit on EA data.
* ``docs/preregistration/hydromet_round3_amendment.md`` §2.2 (stamped): M1 draws after the lead writes
  ``hydromet_ea_split.json``; **an empty list is valid**.
* Coordinator instruction, 2026-12-07: draw under M1's existing rules for that block and register it from a script.

The rule is fixed here, before this file runs. It reads metadata only: no EA value is read.
1. **Pool** = the groups whose role in ``hydromet_ea_split.json`` is ``train`` or ``val``. Its recorded core sha256
   must equal ``1395957e…0246`` (lead row ``e6d936cfa916``).
2. **Order** the pool by ``sha256(SALT + group_id)``, hex digest ascending, with SALT = ``"M1-EA-2026-12-07:"``.
3. **Cap** k_max = floor(0.20 × |pool|).
4. **Power rule** (A3, ``LEAD_RULINGS_ROUND3_20261207.md``; M1 committed effect δ* = 0.015, approved in part 2 G1;
   method of ``sonde_round3_amendment.md`` §2.6):
   - A variable can be confirmatory on a block of G groups only if G ≥ G_min = ceil((1.974·c/δ*)²), with
     c = 0.044 (temperature) and 0.055 (DO).
   - The EA build has no specific conductance.
   - If k_max < min(G_min), no M1 cell on the block can be confirmatory. Taking groups would then remove M6
     training/validation data for no possible claim, so **k = 0 (empty draw)**.
   - Otherwise k = k_max groups are taken in hash order.
5. Write the JSON (sha256 over its core keys), set it 0444, and register one row (workstream ``M1-sonde``, experiment
   ``sonde_ea_split/draw``) inside ``TrainingRun``.

    python -B scripts/data/draw_sonde_ea_split.py
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sentinel.core.registry import log_result  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402

PR = REPO / "docs" / "preregistration"
M6_SPLIT = PR / "hydromet_ea_split.json"
M6_CORE_SHA = "1395957e471284ff09dce3e26de576b50369a08c572e5a60afe60ad3419b0246"
M6_LEAD_ROW = "e6d936cfa916"
OUT = PR / "sonde_ea_split.json"
SALT = "M1-EA-2026-12-07:"
CAP_SHARE = 0.20
DELTA_STAR = 0.015
C_SCALE = {"temp_c": 0.044, "do_mgl": 0.055}
K_MDE = 1.974
POOL_ROLES = ("train", "val")


def _sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; the draw is done once")
    m6 = json.loads(M6_SPLIT.read_text())
    if m6.get("sha256") != M6_CORE_SHA:
        raise SystemExit("hydromet_ea_split.json core sha256 differs from the expected 1395957e...")
    role = m6["role_of_group"]
    pool = sorted(g for g, r in role.items() if r in POOL_ROLES)
    st_role = m6["station_role"]
    st_group = m6["station_group"]
    stations_per_group = Counter(st_group[s] for s in st_group if st_role.get(s) in POOL_ROLES)
    order = sorted(pool, key=lambda g: hashlib.sha256((SALT + g).encode()).hexdigest())
    k_max = math.floor(CAP_SHARE * len(pool))
    g_min = {v: math.ceil((K_MDE * c / DELTA_STAR) ** 2) for v, c in C_SCALE.items()}
    if k_max < min(g_min.values()):
        k, decision = 0, (f"EMPTY: the 20 % cap allows at most {k_max} groups, below the smallest A3 G_min "
                          f"({min(g_min.values())}); no M1 cell on this block could be confirmatory, so no M6 group "
                          f"is taken")
    else:
        k, decision = k_max, f"DRAWN: {k_max} groups in hash order"
    drawn = order[:k]
    drawn_stations = sorted(s for s, g in st_group.items() if g in set(drawn) and st_role.get(s) in POOL_ROLES)
    core = {
        "version": "1.0",
        "rule": __doc__.split("Authority")[1].strip()[:2400],
        "salt": SALT, "cap_share": CAP_SHARE, "pool_roles": list(POOL_ROLES),
        "pool": {"n_groups": len(pool), "by_role": dict(Counter(role[g] for g in pool)),
                 "n_eligible_stations": int(sum(stations_per_group.values()))},
        "k_max": k_max,
        "power_rule": {"delta_star": DELTA_STAR, "c": C_SCALE, "k_mde": K_MDE, "G_min": g_min,
                       "source": "LEAD_RULINGS_ROUND3 A3; part 2 G1 (delta* approved); sonde_round3_amendment.md §2.6"},
        "decision": decision, "k": k,
        "m1_test_groups": drawn, "m1_test_stations": drawn_stations,
        "m1_test_period": "dates before 2023-10-01 at M1-test groups only (none drawn)" if k == 0 else
                          "dates before 2023-10-01 at M1-test groups",
        "hash_order_of_pool": order,
        "hydromet_ea_split": {"path": "docs/preregistration/hydromet_ea_split.json",
                              "file_sha256": _sha_file(M6_SPLIT), "core_sha256": M6_CORE_SHA,
                              "lead_row": M6_LEAD_ROW},
        "draw_script_sha256": _sha_file(Path(__file__)),
        "note": "Metadata only (group roles and station-group membership of the M6 split); no EA value was read.",
    }
    core_keys = sorted(core)
    core_sha = hashlib.sha256(json.dumps({k_: core[k_] for k_ in core_keys}, sort_keys=True,
                                         separators=(",", ":")).encode()).hexdigest()
    rec = {**core, "created_utc": pd.Timestamp.now(tz="UTC").isoformat(), "core_keys": core_keys, "sha256": core_sha}
    cfg = {"salt": SALT, "cap_share": CAP_SHARE, "delta_star": DELTA_STAR, "c": C_SCALE, "pool_roles": POOL_ROLES}
    with TrainingRun("M1-sonde", "sonde_ea_split/draw", config=cfg,
                     plan_ref="docs/plans/ea_england_allocation.md; hydromet_round3_amendment.md §2.2") as run:
        OUT.write_text(json.dumps(rec, indent=1))
        OUT.chmod(0o444)
        file_sha = _sha_file(OUT)
        run.metric("n_m1_test_groups", float(k))
        run.note(f"sonde_ea_split.json file sha256 {file_sha}; core sha256 {core_sha}; {decision}")
        row = log_result(workstream="M1-sonde", experiment="sonde_ea_split/draw", model="m1_ea_draw",
                         metric="n_m1_test_groups", value=float(k), split="prereg", n=len(pool),
                         config=cfg, artifacts=[str(OUT)],
                         notes=f"M1-test England block draw (allocation 2026-11-09; M6 round-3 §2.2). {decision}.",
                         extra={"file_sha256": file_sha, "core_sha256": core_sha, "k_max": k_max, "G_min": g_min,
                                "pool_groups": len(pool), "pool_by_role": core["pool"]["by_role"],
                                "pool_eligible_stations": core["pool"]["n_eligible_stations"],
                                "hydromet_ea_split_core_sha256": M6_CORE_SHA, "hydromet_lead_row": M6_LEAD_ROW,
                                "draw_script_sha256": core["draw_script_sha256"]})
    print(json.dumps({"file": str(OUT), "file_sha256": file_sha, "core_sha256": core_sha, "registry_row": row["id"],
                      "pool_groups": len(pool), "k_max": k_max, "G_min": g_min, "k": k, "decision": decision}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
