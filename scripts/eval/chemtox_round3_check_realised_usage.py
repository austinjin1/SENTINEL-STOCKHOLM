#!/usr/bin/env python
"""Diff the F4 gate's DERIVED realised row usage against what the fits actually recorded.

**Review finding N2** (``docs/preregistration/reviews/
chemtox_addendum07_f4_respec_review_20261221.md``): the implementer reported that the gate derives
all 36 arm-by-fold realised counts before any fit and that every one matches each row's
``extra.detail``, and the reviewer could not verify it because its own fits were stubbed — it
verified the mechanism that would make them agree, not the agreement. This makes the agreement a
diff anyone can run.

Two halves, either of which can be run alone:

* ``--derive`` runs the **gate only** over a track's real folds and writes
  ``parity_realised_usage_<track>.json``. It loads data, fits the parity block and plans every arm.
  **It fits nothing** — no LADDER, no comparator, no registry row, no run log. The artefact it
  writes is marked ``provenance: gate-only derivation`` so it can never be mistaken for the one a
  production run writes.
* the comparison reads those artefacts and the live registry and prints, per code pin, track, fold
  and arm, the derived count beside the counts the rows recorded. **Exit status is non-zero on any
  disagreement**, so it works as a check and not only as a report.

    # one command: derive both tracks and diff them against the registry
    python -B scripts/eval/chemtox_round3_check_realised_usage.py --derive --tracks T7x T8x

    # or diff artefacts a production run already wrote
    python -B scripts/eval/chemtox_round3_check_realised_usage.py --out-dir <run root>

Read-only with respect to the registry. CPU only; the gate costs 8-17 s per fold.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from sentinel.core import paths                                          # noqa: E402

RUNNER = REPO / "scripts/train/chemtox_round3_p1x.py"
EXPERIMENTS = {"T7x": "chemtox_round3_t7x_select", "T8x": "chemtox_round3_t8x_select"}


def _runner():
    spec = importlib.util.spec_from_file_location("chemtox_round3_p1x_for_check", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------- derive (NO FIT)

def derive(track: str, out_dir: Path) -> Path:
    """Run the gate over the track's real folds and write the artefact. Fits nothing."""
    import numpy as np
    mod = _runner()
    from sentinel.models.chemtox import arch_v2_harness as H
    from sentinel.models.chemtox import parity as PAR

    train_all, _block, _drawn, _trep = mod.load_track(track)
    reports: dict = {}
    for f in mod.folds_for(train_all, track):
        tr = train_all[f["train"]]
        blk = H.ParityBlock().fit(tr)
        plans = [PAR.plan_arm(a, tr, blk, emb_columns=[], row_cap=None,
                              published_form=(a in mod.PUBLISHED_FORM))
                 for a in mod.ARM_LIST]
        reports[f["name"]] = PAR.parity_gate(f["name"], plans, candidate="p1_ladder_A3")
        print(f"  {track} {f['name']}: {reports[f['name']]['n_rows']} offered rows, "
              f"realised "
              f"{ {a['arm']: a['realised_rows'] for a in reports[f['name']]['arms']} }",
              flush=True)
    doc = mod.realised_usage_artefact(
        track, reports, codepin_sha="",
        provenance=("gate-only derivation by scripts/eval/chemtox_round3_check_realised_usage.py "
                    "--derive; NO arm was fitted and no registry row was written"))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"parity_realised_usage_{track}.json"
    path.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    assert np is not None
    return path


# ----------------------------------------------------------------------- the registry side

def registry_counts(tracks) -> dict:
    """``{(pin, track, fold, arm): {counts seen}}`` from the live rows. Read-only."""
    wanted = {EXPERIMENTS[t] for t in tracks}
    out: dict = defaultdict(set)
    with Path(paths.REGISTRY_PATH).open() as fh:
        for line in fh:
            if not any(w in line for w in wanted):
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("experiment") not in wanted or r.get("metric") != "micro_rmse_exact":
                continue
            x = r.get("extra") or {}
            detail = x.get("detail") or {}
            n = detail.get("rows") if x.get("arm") == "trident2_reimpl" else detail.get(
                "observations")
            if n is None:
                continue
            out[(str(x.get("codepin_sha256", ""))[:12], str(x.get("track")),
                 str(x.get("fold")), str(x.get("arm")))].add(int(n))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", nargs="+", default=["T7x", "T8x"], choices=["T7x", "T8x"])
    ap.add_argument("--derive", action="store_true",
                    help="run the gate over the real folds first (fits nothing)")
    ap.add_argument("--out-dir", default="",
                    help="where the artefacts are read/written (default: the p1x run root)")
    ap.add_argument("--pin", default="",
                    help="compare against this code pin only (default: the best-covered pin)")
    args = ap.parse_args()

    mod_run_root = _runner().RUN_ROOT
    out_dir = Path(args.out_dir) if args.out_dir else Path(mod_run_root)

    if args.derive:
        for t in args.tracks:
            print(f"deriving {t} (gate only, no fit)", flush=True)
            print("  wrote", derive(t, out_dir), flush=True)

    derived: dict = {}
    provenance: dict = {}
    for t in args.tracks:
        p = out_dir / f"parity_realised_usage_{t}.json"
        if not p.is_file():
            raise SystemExit(f"no artefact at {p}; run with --derive, or point --out-dir at the "
                             f"run root of a production run")
        doc = json.loads(p.read_text())
        provenance[t] = doc.get("provenance", "?")
        for fname, fold_doc in (doc.get("folds") or {}).items():
            for arm, a in (fold_doc.get("arms") or {}).items():
                derived[(t, fname, arm)] = int(a["realised_rows"])

    live = registry_counts(args.tracks)
    coverage: dict = defaultdict(int)
    for (pin, t, fname, arm) in live:
        if (t, fname, arm) in derived:
            coverage[pin] += 1
    if not coverage:
        raise SystemExit("no live rows carry a comparable extra.detail count")
    pin = args.pin or max(sorted(coverage), key=lambda k: coverage[k])
    print(f"\ncode pins with comparable rows: "
          f"{ {k: coverage[k] for k in sorted(coverage)} }")
    print(f"comparing against pin {pin} ({coverage[pin]} of {len(derived)} derived cells covered)")
    for t in args.tracks:
        print(f"  {t} artefact provenance: {provenance[t]}")
    print()

    bad = []
    missing = []
    print(f"{'track':6} {'fold':5} {'arm':18} {'derived':>9} {'rows recorded':>16}  verdict")
    for (t, fname, arm) in sorted(derived):
        want = derived[(t, fname, arm)]
        seen = live.get((pin, t, fname, arm))
        if not seen:
            missing.append((t, fname, arm))
            verdict = "no row at this pin"
        elif seen == {want}:
            verdict = "MATCH"
        else:
            bad.append((t, fname, arm, want, sorted(seen)))
            verdict = "*** MISMATCH ***"
        print(f"{t:6} {fname:5} {arm:18} {want:9d} {str(sorted(seen or [])):>16}  {verdict}")

    n_ok = len(derived) - len(bad) - len(missing)
    print(f"\n{n_ok} of {len(derived)} derived counts match the rows the fits recorded; "
          f"{len(bad)} mismatched, {len(missing)} had no row at pin {pin}")
    if bad:
        print("MISMATCHES:", json.dumps(bad, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
