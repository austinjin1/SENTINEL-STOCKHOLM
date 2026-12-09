#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Write the NEON look's frozen event artefacts, `docs/preregistration/microbe_event_maps.json`. Written once (O_EXCL),
set to 0444, pinned in the freeze candidate (events protocol §3, §5, §6; lead approvals of 2026-12-08).

**Input.** The development event run of M\\*: `sentinel_runs/microbe/events/events_dev_<M*>_lodo.json` from
`scripts/eval/events_microbe.py --model <M*> --comparators tier0_best rf_clr rf_clr_tuned xgb_clr xgb_clr_tuned`.
- M\\*'s name must equal the freeze candidate's exactly.
- Every map was fitted on development rows only.

**What each event carries.**
- `models`: the σ/Platt maps of four methods, under the names the look predicts:
  - M\\*;
  - §5.1(a), `tier0_best`, resolved per target from `cv/lodo/tier0_best_choice.json` to its concrete model. The
    script checks that the concrete model's development OOF column equals `tier0_best`'s, so its map belongs to it;
  - §5.1(b), `rf_clr`;
  - §5.1(c), the stronger of tuned/untuned RF/XGB for the target, by the candidate writer's own rule
    (`stronger` over the registered development rows), with its row.
- `climatology`: the frozen §5.2 L2-logistic, fitted on all development rows. It is also the BSS reference (§6).
- `prevalence`: §5.2's second comparator, the constant development prevalence.

**Record.** One registry row, experiment `microbe_events_maps`, recording the file's sha256.

    PYTHONPATH=. python -B scripts/eval/microbe_event_maps.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sentinel.core import paths  # noqa: E402

OUT = REPO / "docs" / "preregistration" / "microbe_event_maps.json"
CANDIDATE = REPO / "docs" / "preregistration" / "FREEZE_microbe_candidate.json"
GENUS = ("rf_clr", "rf_clr_tuned", "xgb_clr", "xgb_clr_tuned")


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _writer():
    spec = importlib.util.spec_from_file_location("microbe_freeze_candidate_v2",
                                                  REPO / "scripts" / "eval" / "microbe_freeze_candidate_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(dev: dict, mstar: str, tier0: dict, strongest: dict, oof_dir: Path) -> dict:
    """The maps record from the development event run ``dev``; ``tier0`` = {target: concrete model}, ``strongest`` =
    {target: {"model", "r2", "row"}}. Refuses a name mismatch, a missing map or a tier-0 OOF that differs."""
    from sentinel.events import microbe as ME

    if dev.get("model") != mstar:
        raise SystemExit(f"the event run is of {dev.get('model')!r}, not the candidate's M* {mstar!r}")
    need = {"tier0_best", "rf_clr", *GENUS}
    if not need <= set(dev.get("comparators") or []):
        raise SystemExit(f"the event run lacks comparators {sorted(need - set(dev.get('comparators') or []))}")
    events = {}
    for code, maps in dev["frozen_maps"].items():
        t = ME.EVENT_TARGETS[code][0]
        conc, best = tier0[t], strongest[t]["model"]
        a = pd.read_parquet(oof_dir / "tier0_best.parquet")[t]
        b = pd.read_parquet(oof_dir / f"{conc}.parquet")[t].reindex(a.index)
        if not np.array_equal(a.to_numpy(float), b.to_numpy(float), equal_nan=True):
            raise SystemExit(f"{code}: tier0_best's OOF of {t} is not {conc}'s; its map cannot be renamed")
        models = {mstar: maps[mstar], conc: maps["tier0_best"], "rf_clr": maps["rf_clr"]}
        if best != "rf_clr":
            models[best] = maps[best]
        clim = dev["frozen_climatology"][code]
        events[code] = {"target": t, "models": models, "climatology": clim, "prevalence": clim["prevalence"],
                        "roles": {"tier0 (5.1a)": conc, "rf_genus (5.1b)": "rf_clr", "strongest_community (5.1c)": best,
                                  "strongest_row": strongest[t].get("row"), "bss_reference": "climatology (5.2, 6)"}}
    return {"model": mstar, "events": events}


def write_once(rec: dict, out: Path) -> str:
    """Exclusive create, then 0444: the maps file is written once."""
    fd = os.open(out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True, default=float))
    os.chmod(out, 0o444)
    return sha(out)


def main(argv=None) -> int:
    from sentinel.core.registry import log_result

    cand = json.loads(CANDIDATE.read_text())
    mstar = cand["model"]["name"]
    src = paths.RUNS_ROOT / "microbe" / "events" / f"events_dev_{mstar}_lodo.json"
    dev = json.loads(src.read_text())
    oof_dir = paths.RUNS_ROOT / "microbe" / "cv" / "lodo"
    tier0 = {t: v["model"] for t, v in json.loads((oof_dir / "tier0_best_choice.json").read_text()).items()}
    W = _writer()
    tab = W.registry_table()
    from sentinel.events import microbe as ME

    strongest = {t: W.stronger(tab, "P", list(GENUS), t) for t in {v[0] for v in ME.EVENT_TARGETS.values()}}
    rec = build(dev, mstar, tier0, strongest, oof_dir)
    rec["source"] = {"path": str(src.relative_to(paths.RUNS_ROOT)), "sha256": sha(src),
                     "candidate_sha256": sha(CANDIDATE)}
    write_once(rec, OUT)
    row = log_result(workstream="M3-microbe", experiment="microbe_events_maps", model=mstar, metric="n_events",
                     value=float(len(rec["events"])), split="neon_dev/lodo", data_manifests=["microbe_wq"],
                     extra={"maps_sha256": sha(OUT), "source": rec["source"],
                            "roles": {c: e["roles"] for c, e in rec["events"].items()}},
                     notes="frozen event artefacts for the NEON look (sigma/Platt per method, 5.2 climatology)")
    print(OUT.relative_to(REPO), sha(OUT), "row", row["id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
