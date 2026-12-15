# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The round-4 comparator query, with its allow-lists named in code rather than in prose.

**Why this module exists (re-review C1, 2026-12-15).** The query rev 2 described — "the best registered
non-TabPFN comparator per target on that split" — filtered on workstream, metric, target and
``"TabPFN" not in model``, and applied **no experiment and no model allow-list**. Once R4-A's own 224
rows were registered into the same workstream, the same ``metric`` and the same ``neon_dev/*_cv`` splits,
that query began returning **a VIA-E arm as the "best comparator" on 9 of 16 determinands** — six of them
``viae_seqoff``, the arm §2.2 declares *not usable for attribution*. The candidate was being compared
against its own ablations.

Directory separation and a distinct experiment name cannot fix that: those rows are legitimately in
``dev/`` and legitimately in ``microbe_round4/r4a_dev``. **The only fix is that a comparator query names
what it will accept.** So:

* :data:`COMPARATOR_EXPERIMENTS` — the experiments a comparator may come from.
* :data:`CANDIDATE_EXPERIMENTS` — round-4's own, never a comparator, by name and by prefix.
* :data:`NAMED_COMPARATORS` — the DG-R4(a) model allow-list of §3.1, by model name.
* :data:`ORACLE_*` — the oracle namespace, excluded by **name and by directory both**, declared here so a
  guard reviewer has something concrete to judge compliance against. **No oracle code exists and the
  oracle may not run until its guard is built, pinned and reviewed** (lead ruling, 2026-12-15).

Nothing here reads a label, a holdout row or a test look. It reads registry rows only.
"""

from __future__ import annotations

import json
from pathlib import Path

# Experiments a comparator may be drawn from. Anything else is refused, not silently swept in.
COMPARATOR_EXPERIMENTS = ("microbe_phase1_cv", "microbe_arch_v2_cv")

# Round-4's own rows. These are candidate-side and are NEVER comparators. Matched by exact name and by
# prefix, so a future round-4 experiment cannot leak in by being named something new.
CANDIDATE_EXPERIMENTS = ("microbe_round4/r4a_dev",)
CANDIDATE_EXPERIMENT_PREFIXES = ("microbe_round4/",)

# The oracle's reserved namespace (§3.3). Declared before the instrument exists so that the guard can be
# reviewed against it. Excluded from every comparator pool by name AND by directory.
ORACLE_EXPERIMENT = "microbe_round4/r4a_oracle"
ORACLE_DIR = Path("/shared/data03/bcheng/microbe_r4/oracle")
ORACLE_ROW_FLAG = "label_leaking"          # mandatory, True, on EVERY oracle row
ORACLE_ARM_PREFIX = "oracle_"

# DG-R4(a)'s comparator allow-list, by model name (§3.1). `RF[DOY+location]` is named here: it is the
# third tier-0 context baseline beside GlobalMean and Ridge[DOY+location], it is registered on both
# cross-release directions, and rev 2's §3.2 measured against it while §3.1 did not name it (re-review C5).
NAMED_COMPARATORS = (
    # matched-architecture table arms
    "Ridge[genus-CLR]",
    "XGB[genus-CLR]",
    "RF[genus-CLR]",
    "Ens[Ridge[genus-CLR]+XGB[genus-CLR]]",
    # the round-3 candidate representation, itself a round-4 comparator
    "V4-Ridge[harmonised-ESV-CLR]",
    "V4-XGB[harmonised-ESV-CLR]",
    # published inverse family
    "WA-PLS[V4 units, sqrt]",
    # tier-0
    "GlobalMean",
    "Ridge[DOY+location]",
    "RF[DOY+location]",
)


def is_tabpfn(model: str) -> bool:
    """TabPFN is excluded in every role, including as a yardstick (NO_TABPFN rev1)."""
    return "tabpfn" in str(model).lower()


def is_candidate_side(experiment: str) -> bool:
    """Whether a row is round-4's own output rather than a comparator."""
    e = str(experiment)
    return e in CANDIDATE_EXPERIMENTS or e.startswith(CANDIDATE_EXPERIMENT_PREFIXES)


def is_oracle(experiment: str = "", model: str = "") -> bool:
    """Whether a row belongs to the oracle instrument, by experiment OR by arm name."""
    return str(experiment) == ORACLE_EXPERIMENT or str(model).startswith(ORACLE_ARM_PREFIX)


def eligible(row: dict, *, named_only: bool = True) -> bool:
    """Whether one registry row may serve as a comparator. Every exclusion is by name, not by accident."""
    if row.get("workstream") != "M3-microbe" or row.get("metric") != "r2" or not row.get("target"):
        return False
    model, exp = str(row.get("model")), str(row.get("experiment"))
    if is_tabpfn(model) or is_candidate_side(exp) or is_oracle(exp, model):
        return False
    if exp not in COMPARATOR_EXPERIMENTS:
        return False
    return (model in NAMED_COMPARATORS) if named_only else True


def best_per_target(registry_path, split: str, *, named_only: bool = True) -> dict:
    """{target: (r2, model, row_id)} — the best eligible comparator per target on ``split``.

    ``named_only`` restricts to :data:`NAMED_COMPARATORS` (the DG-R4(a) set). With it False the pool is
    every model of :data:`COMPARATOR_EXPERIMENTS`, which is wider but still excludes round-4's own arms,
    the oracle and TabPFN.
    """
    out: dict = {}
    with open(registry_path) as fh:
        for line in fh:
            if '"M3-microbe"' not in line:
                continue
            row = json.loads(line)
            if row.get("split") != split or not eligible(row, named_only=named_only):
                continue
            t, v = row["target"], row["value"]
            if t not in out or v > out[t][0]:
                out[t] = (v, row["model"], row["id"])
    return out
