#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Recompute the derived summary of an arch-v2 ``train_info.json`` from its preserved ``history`` with the stamped
kept-epoch rule of ``gso_mt/trainer.py`` (deviations entry 3, lead ruling S-3; the table remedy of lead ruling (A),
2026-11-12, which amends S-4 for this one derived summary).

    python -B scripts/data/hydromet_arch_v2_train_info_recompute.py --check <run_dir> [...]   # dry: report, write nothing
    python -B scripts/data/hydromet_arch_v2_train_info_recompute.py --apply <run_dir>         # keep the old file as
                                                                                              # train_info.json.epoch8

The rule (identical to the stamped trainer): the kept epoch is every epoch whose J is lower than the best so far by
more than ``min_delta`` (the first finite J always); the reported best epoch is the LAST kept epoch; ``best_J``,
``best_j_sonde``, ``best_j_grab`` and ``best_by_target`` are that epoch's history entries. Nothing else in the file
changes; the file is written with the same writer the drivers use, so a run whose summary already follows the rule
is reproduced byte for byte. ``min_delta`` is read from the run's ``config.json`` (``train.min_delta``). Refit runs
(``best_epoch`` null) are left as they are. This script is a one-off derivation tool outside the pin records; its
sha256 is recorded in the deviations entry that authorised its use.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

DERIVED = ("best_epoch", "best_J", "best_j_sonde", "best_j_grab", "best_by_target")
OLD_SUFFIX = ".epoch8"


def kept_epochs(history: list, min_delta: float) -> list:
    """Epochs whose weights the trainer kept: the first finite J, then every J below the best so far by > min_delta."""
    best, kept = float("inf"), []
    for e, h in enumerate(history):
        j = h.get("J")
        jv = float("inf") if j is None else float(j)
        if jv < best - min_delta or best == float("inf"):
            if jv == float("inf"):
                continue
            best = jv
            kept.append(e)
    return kept


def recomputed(info: dict, min_delta: float) -> dict:
    """``info`` with its derived summary recomputed from ``info["history"]``; refit runs unchanged."""
    if info.get("best_epoch") is None or info.get("refit"):
        return dict(info)
    kept = kept_epochs(info["history"], min_delta)
    if not kept:
        raise SystemExit("no kept epoch: the history has no finite J")
    kb = kept[-1]
    h = info["history"][kb]
    out = dict(info)
    out.update({"best_epoch": kb, "best_J": h.get("J"), "best_j_sonde": h.get("j_sonde"), "best_j_grab": h.get("j_grab"),
                "best_by_target": h.get("by_target")})
    return out


def dumps(obj: dict) -> str:
    """The drivers' writer (``sentinel.models.hydromet.runner.write_json``), byte for byte."""
    from sentinel.models.hydromet import runner as HR

    import io
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.json"
        HR.write_json(p, obj)
        return p.read_bytes().decode()


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="report whether each file follows the rule; write nothing")
    g.add_argument("--apply", action="store_true", help="rewrite the derived summary of ONE run; keep the old file")
    a = ap.parse_args()
    if a.apply and len(a.run_dirs) != 1:
        raise SystemExit("--apply takes exactly one run directory")
    rc = 0
    for rd in map(Path, a.run_dirs):
        f = rd / "train_info.json"
        info = json.loads(f.read_text())
        cfg = json.loads((rd / "config.json").read_text())
        md = float(cfg.get("train", {}).get("min_delta", cfg.get("min_delta", 1e-4)))
        new = recomputed(info, md)
        old_text, new_text = f.read_bytes().decode(), dumps(new)
        same = old_text == new_text
        changed = {k: (info.get(k), new.get(k)) for k in DERIVED if info.get(k) != new.get(k)}
        print(f"{rd.name}: {'follows the rule (byte-identical)' if same else 'DIFFERS'}; min_delta {md}; "
              f"changed {list(changed)}" + (f"; best_epoch {info.get('best_epoch')} -> {new.get('best_epoch')}" if changed else ""))
        if a.apply:
            if same:
                print("nothing to do")
                continue
            old = f.with_name(f.name + OLD_SUFFIX)
            if old.exists():
                raise SystemExit(f"{old} exists: the recomputation is applied once")
            shutil.copy2(f, old)
            f.write_bytes(new_text.encode())
            print(f"kept {old.name} sha256 {sha(old)}; wrote {f.name} sha256 {sha(f)}; script sha256 {sha(Path(__file__))}")
        elif not same:
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
