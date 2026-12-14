# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Rules of the M2S/test look that are kept out of ``looks.py`` (lead ruling 2026-12-09, point 5: the Test-S lock's
code hash covers ``looks.py``, ``devm.py`` and ``m7keys.py``; look-code fixes go elsewhere).

- :func:`r6_labels` — R-6's last clause: when all rows are primary (§1.6 roles swapped), a §15.1 label also needs
  the scene-disjoint point estimate to favour the arm against every claim comparator.
- :func:`under_powered` — R-18b: an endpoint (target, arm) whose binding MDE80 exceeds the arm's validation gain
  against any claim comparator is called under-powered; the set is fixed in the freeze candidate before the look and
  only read here.
- :class:`Registration` — E1 correction (2026-12-07) and its addendum 01: every value is validated as finite, or
  declared a skip, before anything is written; a skipped or undefined cell gets no metric row; each scoring run
  writes exactly one ``n_skipped_cells`` row whose ``extra`` lists every skip with its kind and reason; no number
  ever stands in for a skipped score.
"""

from __future__ import annotations

import math
from typing import Callable

ALL_ROWS, SCENE_DISJOINT = "all_rows", "scene_disjoint"
SKIP_METRIC = "n_skipped_cells"
VALUE_KEYS = ("value", "ci_low", "ci_high")


class LookRuleError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ R-6

def r6_labels(primary: dict, scene_disjoint: dict, primary_cell: str) -> tuple[dict, list]:
    """Labels per family after R-6's last clause.

    ``primary`` and ``scene_disjoint`` are ``claims.all_families`` outputs on the primary cell and on the
    scene-disjoint subset. With ``primary_cell == "scene_disjoint"`` the clause does not apply and the labels are
    unchanged. With ``"all_rows"`` a label is kept only if, on the scene-disjoint subset, the same (target, arm)
    endpoint exists, is evaluable, and its paired point difference is negative (favours the arm) against EVERY claim
    comparator of the primary endpoint; a missing endpoint or comparator removes the label (strictest reading).
    Returns ({family: [(target, arm), ...]}, [removed: {family, target, arm, reason}])."""
    if primary_cell not in (ALL_ROWS, SCENE_DISJOINT):
        raise LookRuleError(f"primary cell must be {ALL_ROWS!r} or {SCENE_DISJOINT!r}, not {primary_cell!r}")
    kept, removed = {}, []
    for name, fam in primary.items():
        kept[name] = []
        for t, arm in fam["labels"]:
            if primary_cell == SCENE_DISJOINT:
                kept[name].append((t, arm))
                continue
            comps = list(fam["endpoints"][t, arm]["comparators"])
            e = ((scene_disjoint.get(name) or {}).get("endpoints") or {}).get((t, arm))
            why = None
            if e is None or not e.get("evaluable"):
                why = "no evaluable scene-disjoint endpoint"
            else:
                bad = [c for c in comps if c not in e["pairs"] or not (e["pairs"][c]["diff"] < 0)]
                if bad:
                    why = f"scene-disjoint point estimate does not favour the arm against {bad}"
            if why:
                removed.append({"family": name, "target": t, "arm": arm, "reason": "R-6: " + why})
            else:
                kept[name].append((t, arm))
    return kept, removed


# ------------------------------------------------------------------------------------------------ R-18b

def under_powered(freeze: dict, expected: dict | None = None) -> dict:
    """R-18b's under-powered endpoints as fixed in the freeze. An endpoint is (target, arm), and the gain is the
    arm's validation gain (review 2026-12-14 F-1): ``freeze["under_powered"]`` =
    {family: {target: {arm: {"under_powered": bool, "mde80": {cmp: x}, "val_gain": {cmp: x}}}}}. Each flag is checked
    against its own inputs (MDE80 > the arm's validation gain for any claim comparator), so a hand-edited flag is
    refused. ``expected`` = {family: {target: [arms]}}: when given, the entry must hold exactly these families,
    targets and arms (review 2026-12-14 R-1: a missing endpoint would otherwise go unreported). Returns
    {family: [[target, arm], ...]} (sorted), the under-powered endpoints."""
    up = freeze.get("under_powered")
    if not isinstance(up, dict) or not up:
        raise LookRuleError("the freeze has no R-18b 'under_powered' entry")
    if expected is not None:
        want = {(f, t, a) for f, ts in expected.items() for t, arms in ts.items() for a in arms}
        have = {(f, t, a) for f, ts in up.items() if isinstance(ts, dict)
                for t, arms in ts.items() if isinstance(arms, dict) for a in arms}
        if want != have:
            raise LookRuleError(f"R-18b entry incomplete or unexpected: missing {sorted(want - have)[:6]}, "
                                f"unknown {sorted(have - want)[:6]}")
    out = {}
    for fam, targets in up.items():
        out[fam] = []
        if not isinstance(targets, dict):
            raise LookRuleError(f"R-18b {fam}: not a {{target: {{arm: ...}}}} entry")
        for t, arms in targets.items():
            if not isinstance(arms, dict) or not arms or any(k in arms for k in ("under_powered", "mde80", "val_gain")):
                raise LookRuleError(f"R-18b {fam}/{t}: the entry must be keyed by arm")
            for arm, rec in arms.items():
                mde, gain = rec.get("mde80") or {}, rec.get("val_gain") or {}
                if not mde or set(mde) != set(gain):
                    raise LookRuleError(f"R-18b {fam}/{t}/{arm}: MDE80 and the arm's validation gain must name the "
                                        f"same comparators")
                want = any(float(mde[c]) > float(gain[c]) for c in mde)
                if bool(rec.get("under_powered")) != want:
                    raise LookRuleError(f"R-18b {fam}/{t}/{arm}: under_powered={rec.get('under_powered')} but "
                                        f"MDE80 > gain is {want}")
                if want:
                    out[fam].append([t, arm])
        out[fam].sort()
    return out


# ------------------------------------------------------------------------------------------------ E1

def _finite(x) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


class Registration:
    """Collect every registry row of a scoring run, validate all of them, then write them (E1 point 4).

    ``add(kind, cell, **row)`` queues a row (``value`` required; ``ci_low``/``ci_high`` optional but, if given, must
    be finite with the value). A row whose value or given CI bound is not finite is NOT queued; it becomes a skip of
    ``kind`` with the reason. ``skip(kind, cell, reason)`` declares a skip directly (``cell_empty``,
    ``event_track_not_run``, ...). ``write(log)`` refuses a second call, writes the queued rows and then exactly one
    ``n_skipped_cells`` row (value = number of skips, ``extra["skipped"]`` = every skip)."""

    def __init__(self, common: dict):
        self.common, self.rows, self.skips, self.written = dict(common), [], [], False

    def skip(self, kind: str, cell: str, reason: str) -> None:
        if self.written:
            raise LookRuleError("registration already written")
        self.skips.append({"kind": str(kind), "cell": str(cell), "reason": str(reason)})

    def add(self, kind: str, cell: str, **row) -> bool:
        if self.written:
            raise LookRuleError("registration already written")
        if "value" not in row:
            raise LookRuleError("a registry row needs a value")
        bad = [k for k in VALUE_KEYS if k in row and row[k] is not None and not _finite(row[k])]
        if not _finite(row["value"]) and "value" not in bad:
            bad.insert(0, "value")
        if bad:
            self.skip(kind, cell, f"non-finite {', '.join(bad)} ({row.get('metric')}, {row.get('model')}, "
                                  f"{row.get('target')})")
            return False
        self.rows.append({**row, **{k: float(row[k]) for k in VALUE_KEYS if row.get(k) is not None}})
        return True

    def write(self, log: Callable[..., dict], *, model: str, split: str) -> int:
        if self.written:
            raise LookRuleError("registration already written")
        self.written = True
        for r in self.rows:
            log(**self.common, **r)
        log(**self.common, model=model, metric=SKIP_METRIC, value=float(len(self.skips)), split=split,
            n=len(self.skips), notes="E1 correction 2026-12-07 + addendum 01: skipped or undefined cells, no metric "
                                     "row each", extra={"skipped": self.skips})
        return len(self.rows) + 1
