# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Verify a freeze against its RECORDED ENUMERATION, never against a fresh glob expansion (ruling ``e8c2c99778e4``).

**The ruling.** A freeze's ``frozen_files`` list is the authoritative record of what was hashed at freeze time. A glob
is a convenience for *building* that list; re-expanding it at verification time asks a changing source tree what the
frozen set was, which is a question only the record can answer. Divergence between the record and a fresh expansion
is **information about the tree, reported as a finding** — it is not evidence about the freeze and must not be raised
as a failure.

**Why this module is not in ``sentinel/models/hydromet/guard.py``, where the defect is.** ``guard.py`` is itself one
of the 46 files that ``FREEZE_hydromet.json`` enumerates, so editing it changes the bytes of an enumerated file and
the enumeration stops reproducing ``5bd7d329…`` — destroying the only proof that currently works. The same is true of
**every** workstream: ``orbit/guard.py``, ``lite/guard.py``, ``microbe/testlook.py``, ``microbe/testlook_ea.py``,
``orbit_v2/looks.py`` and ``orbit_v3/looks_l.py`` each match their own freeze globs (measured, 2026-12-15). **No
workstream can implement this ruling in place.** The verifier therefore has to live outside every frozen set, which
is what this module is, and it is written workstream-agnostically so the others can use it rather than each writing
their own.

It also leaves the hazard documentation alone: the comment in ``guard.py`` that globs are "expanded at hash time, so
an added file also changes the hash" is true of *hashing* and is the warning that makes the hazard visible. It is
verification that stops expanding, not the explanation of why expansion is dangerous.

Usage::

    from sentinel.hydromet_sota.r5.freeze_verify import verify_by_enumeration, expansion_divergence
    res = verify_by_enumeration("docs/preregistration/FREEZE_hydromet.json")
    assert res["reproduces"], res            # the freeze's own record, recomputed
    finding = expansion_divergence("docs/preregistration/FREEZE_hydromet.json",
                                   "sentinel.models.hydromet.guard")   # reported, never raised
"""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path

from ...core import paths

HASH_KEY = "scoring_code_sha256"
LIST_KEY = "frozen_files"


def _hash_enumeration(rels, root: Path) -> str:
    """The project's freeze-hash construction: sorted relative path, then its bytes (or ``<missing>``).

    This mirrors every workstream's ``scoring_code_sha256`` body. It is reproduced here rather than imported because
    importing a frozen module to verify that module's freeze is the circularity this ruling exists to remove."""
    h = hashlib.sha256()
    for rel in sorted(rels):
        f = root / rel
        h.update(str(rel).encode())
        h.update(f.read_bytes() if f.is_file() else b"<missing>")
    return h.hexdigest()


def verify_by_enumeration(freeze_path, root: Path | None = None) -> dict:
    """Recompute the freeze hash over the freeze's OWN recorded file list and compare it with the recorded hash.

    Returns a dict with ``reproduces`` (bool), the two hashes, the file count, and any enumerated file now missing
    from the tree. A missing enumerated file or a changed one makes ``reproduces`` False, which is the real failure
    mode: a frozen file was modified or deleted, as distinct from files being added alongside it.
    """
    root = Path(root) if root else paths.REPO_ROOT
    p = Path(freeze_path)
    if not p.is_absolute():
        p = root / p
    fz = json.loads(p.read_text())
    rels = list(fz.get(LIST_KEY) or [])
    if not rels:
        raise ValueError(f"{p} records no {LIST_KEY!r}: it cannot be verified by enumeration")
    recorded = fz.get(HASH_KEY)
    got = _hash_enumeration(rels, root)
    missing = sorted(r for r in rels if not (root / r).is_file())
    return {"freeze": str(p), "n_enumerated": len(rels), "recorded": recorded, "recomputed": got,
            "reproduces": got == recorded, "missing_enumerated_files": missing,
            "reading": ("the freeze reproduces from its own record: no enumerated file has been modified or deleted"
                        if got == recorded else
                        "the freeze does NOT reproduce from its own record: an enumerated file has been MODIFIED or "
                        "DELETED, which is a real integrity failure and not additive glob drift")}


def expansion_divergence(freeze_path, guard_module: str, root: Path | None = None) -> dict:
    """Compare the recorded enumeration with a FRESH glob expansion. A **finding**, never a failure.

    ``guard_module`` is the module exposing ``frozen_files()`` (for example
    ``"sentinel.models.hydromet.guard"``). The divergence describes how the source tree has changed since the
    freeze; it says nothing about whether the freeze is sound, which :func:`verify_by_enumeration` answers.
    """
    root = Path(root) if root else paths.REPO_ROOT
    p = Path(freeze_path)
    if not p.is_absolute():
        p = root / p
    fz = json.loads(p.read_text())
    rec = set(fz.get(LIST_KEY) or [])
    try:
        m = importlib.import_module(guard_module)
        now = set(m.frozen_files(root))
        err = None
    except Exception as e:                       # noqa: BLE001 - reported, never swallowed
        now, err = set(), f"{type(e).__name__}: {e}"
    added, gone = sorted(now - rec), sorted(rec - now)
    return {"freeze": str(p), "guard_module": guard_module, "error": err,
            "n_recorded": len(rec), "n_expanded_now": len(now),
            "added_since_freeze": added, "no_longer_expanded": gone,
            "is_purely_additive": bool(added and not gone),
            "severity": "finding, not failure",
            "reading": ("files have been ADDED to the directories the globs cover since the freeze. Under ruling "
                        "e8c2c99778e4 this is information about the source tree and is reported, not raised. "
                        "Whether the freeze is sound is answered by verify_by_enumeration()."
                        if added and not gone else
                        "an enumerated file is no longer matched by the globs, or the sets agree" if not added else
                        "both additions and removals: inspect before relying on either set")}


def report(freeze_path, guard_module: str, root: Path | None = None) -> dict:
    """Both answers together: the verification (authoritative) and the divergence (informational)."""
    v = verify_by_enumeration(freeze_path, root)
    d = expansion_divergence(freeze_path, guard_module, root)
    return {"verification": v, "divergence": d,
            "verdict": ("VERIFIED by enumeration" if v["reproduces"] else "FAILS by enumeration")
                       + ("; glob expansion diverges (finding only)"
                          if d["n_expanded_now"] != d["n_recorded"] else "; glob expansion agrees")}
