# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""COUNTS-ONLY read of the locked new-site HOURLY tier, for the M1-H3 exact-G counts row (round-4 amendment §2, RQ4-1).

STAGED FOR INDEPENDENT REVIEW (2026-12-15), round-4 code entry RQ4-1 / §10 step 0. Pinned by the round-4 code-pin
entry; NOT yet reviewed, NOT yet stamped, NOT authorised, and never run against the real tier. It must not run until
its review and the lead's stamp are complete, and then only under a 0444 lead authorisation record naming
``g_definition`` (item 6).

Local standard time (verified 2026-12-15, counts only, from the readable pinned list): ``TZ_OFFSET_H`` covers every
``tz`` value in the sha-pinned new-site list -- EST 293, CST 193, PST 193, MST 45, AKST 3, AST 2 = 729 of 729 sites,
with no value absent. A tz outside the table raises ``KeyError`` rather than silently defaulting, so this module has
no counterpart to the ``-6.0`` h fallback in ``sonde_r3.hx_data.utc_offsets``. That fallback is a defect of the LOOK
route, not of this module, and is carried as an open item against the M1-H3 look route (§10 step 7).

It is separate from the scorer path. ``newsite_guard._enforce`` / ``lock_newsites.unlock_in_process`` are neither
used nor changed. The function :func:`count_block` refuses, in this order:

1. a projection outside the allow-list: ``time_utc`` plus full matches of ``(temp_c|spcond_uscm|do_mgl)_(n|prov)``.
   ``None``/empty are refused. After the read, the table's columns must equal the request exactly;
2. any tier but ``hourly``;
3. footer / statistics access. The only parquet call is
   ``pyarrow.parquet.read_table(path, columns=..., use_pandas_metadata=False)``. No ``ParquetFile``, metadata, schema or
   statistics object is created here, returned or logged. NOTE (finding F2): ``read_table`` itself must parse the file
   footer to locate the column chunks; that cannot be avoided by any parquet reader;
4. any per-hour return, cache or write. The result holds per-(site, variable) integers/ISO dates and per-variable
   aggregates only; the only writes are one ``lock_log.jsonl`` record and one ledger record (no site ID in either);
5. any site not in the sha-pinned new-site list. Paths are built from that list; no tier directory is listed;
6. a run without a lead authorisation record pinning the calling script's sha256, or beyond the authorised number of
   runs (ledger);
7. a run while any look claim is open (``CLAIM.json`` without ``SCORED.json``/``ABORTED.json``);
8. a content change. A by-name ``os.stat`` snapshot (mode, size, mtime_ns) of every pinned-site file in all three
   tiers, plus the sha256 of ``manifest.json`` and ``integrity.parquet``, is taken before and after and must match
   (finding F1: the stamped ``content_sha256`` cannot be recomputed without listing the 0300 ``sites/`` directories
   and reading every file of every tier, which items 2 and 5 forbid).
   **THE SNAPSHOT IS NOT A CONTENT HASH** (lead ruling F1): it detects a change of mode, size or mtime and would not
   detect a content change preserving all three. Authoritative content verification stays with the look's own scorer
   under its claim; this check does not discharge it. The vacuity trap -- ``glob`` on a 0300 directory returns
   nothing without raising, so a literal content hash would hash an empty list and report success -- is closed by
   assertion (REVISION 4): the expected hourly-file count is :func:`expected_hourly`, read at run time from
   **``manifest.json``'s ``n_files["hourly"]``** (lead ruling row ``37dae0dba6aa``) -- written at block creation,
   six weeks before any count, hashed by this snapshot before and after, and neither an observation of this run nor
   derivable from the site list. It is fixed **before any observation** and held as a constant of the run. A
   snapshot whose observed hourly-file count is zero, **or differs from it by any amount**, is REFUSED, and passing
   no expectation at all is itself a refusal.
   Two superseded answers, both instructive. Revision 1 passed **the first snapshot's own observed count**, leaving
   only ``n == 0`` as a floor; a reviewer demonstrated 1 of 3 pinned hourly files present producing NO refusal and
   counts taken from a third of the block. Revisions 2-3 used **one file per pinned site**; that premise was false --
   the block holds 665 hourly files for 729 pinned sites by record, not by loss -- and the first real counts run was
   refused by this check before it read anything or consumed its authorised run.
   Each hourly file is unlocked just in time (0400), read, and relocked (000) in a ``finally``; the ``sites/``
   directories stay 0300; a straggler left at any other mode is relocked first.

**m7 — the lock-log conflict, and how it is resolved (stated here rather than left silent).**

Two clauses of amendment §2 pull against each other:

* item 8 says "**Each unlock and relock goes to** ``lock_log.jsonl``" — a per-event record;
* refusal 4 forbids "any per-hour return, cache or write", and the counts-row rule says there is **no site ID** in
  the row, the run record or any file.

A per-event record identifies the file it unlocked, and the file is named for the site, so writing one event per
unlock would put 729 reserved site IDs into ``lock_log.jsonl``. The two clauses cannot both be honoured literally.

**The resolution taken:** one aggregate record per run, in the ``finally`` — ``{"action": "counts_jit", "n_files",
"relocked_stragglers", "auth_sha256", utc, pid, host}`` — and **no per-event record**. The reason is that refusal 4
and the no-site-ID rule are the protections the confirmatory block exists to provide, while item 8's per-event
granularity is an audit convenience; where they conflict, the protection wins. The aggregate still answers what the
log is for: how many files this run opened, whether any straggler was found, and under which authorisation.

**This is a deviation from item 8 as written, and it is the lead's to accept or replace.** The reviewer's
alternative — an index-keyed per-event log ("file 7 of 729") — breaks neither clause and would restore per-event
granularity; it is not implemented here because the lead has not ruled on it. Recorded in the entry so that no
reader has to infer which way it went.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import hashlib
import json
import os
import re
import socket
import stat
from pathlib import Path

import numpy as np

from ..core import paths
from . import newsite_guard as NG

INDEX = "time_utc"
ALLOW = re.compile(r"(temp_c|spcond_uscm|do_mgl)_(n|prov)")
VARS = ("temp_c", "spcond_uscm", "do_mgl")
TIER = "hourly"
TZ_OFFSET_H = {"EST": -5.0, "CST": -6.0, "MST": -7.0, "PST": -8.0, "AKST": -9.0, "AST": -4.0}
D0 = np.datetime64("2007-10-01T00")            # local standard time, the design-B axis start
END = np.datetime64("2025-09-30T23")           # last local hour of the block
WINDOW_DAYS, MIN_DAYS, GAP_DAYS, LEAD_H = 730, 365, 42, 72
ST_START = np.datetime64("2023-10-01")         # S-T sensitivity: issues on or after this date
AUTH = paths.REPO_ROOT / "docs" / "preregistration" / "sonde_round4_counts_authorisation.json"
LEDGER = paths.RUNS_ROOT / "sonde" / "round4" / "newsite_counts_runs.jsonl"
LOOKS = paths.RUNS_ROOT / "sonde" / "looks"


class CountsRefused(PermissionError):
    pass


# ----------------------------------------------------------------------------------------------- item 1, item 2
def check_projection(columns) -> list[str]:
    if columns is None:
        raise CountsRefused("columns=None would read every column: refused")
    cols = list(columns)
    if not cols:
        raise CountsRefused("empty projection: refused")
    bad = [c for c in cols if not (isinstance(c, str) and (c == INDEX or ALLOW.fullmatch(c)))]
    if bad:
        raise CountsRefused(f"columns outside the counts allow-list: {bad}")
    if INDEX not in cols:
        raise CountsRefused("the time_utc index must be in the projection")
    return cols


def check_tier(tier: str) -> str:
    if tier != TIER:
        raise CountsRefused(f"tier {tier!r} refused: counts read the hourly tier only")
    return tier


# ----------------------------------------------------------------------------------------------- item 5
def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def pinned_sites(list_path: Path, list_sha256: str) -> dict:
    if _sha(list_path) != list_sha256:
        raise CountsRefused("the new-site list differs from its pinned sha256")
    return {s["site_no"]: s for s in json.loads(list_path.read_text())["sites"]}


_SITE = re.compile(r"\d{8,15}")


def _pinned_file(root: Path, tier: str, site: str, sites: dict) -> Path:
    """The path of one pinned site's file in ``tier``, with the site key validated (i10).

    ``snapshot`` and ``relock_stragglers`` used to interpolate the dict key straight into a path, so a hostile key
    would have reached ``os.stat``/``os.chmod``. Unreachable while the list is sha-pinned, and one line of defence
    if it is ever regenerated. Unlike :func:`site_path` it does not restrict the tier: refusal 8's snapshot
    legitimately stats all three."""
    if site not in sites or not _SITE.fullmatch(site):
        raise CountsRefused("site not in the pinned new-site list")
    if tier not in NG.TIERS:
        raise CountsRefused(f"tier {tier!r} is not one of the pinned tiers")
    return root / tier / "sites" / f"{site}.parquet"


def site_path(root: Path, tier: str, site: str, sites: dict) -> Path:
    """The path to READ: the hourly tier only (refusal 2)."""
    check_tier(tier)
    return _pinned_file(root, tier, site, sites)


# ----------------------------------------------------------------------------------------------- item 6
def authorise(auth_path: Path, script_path: Path, ledger: Path) -> dict:
    if not auth_path.is_file():
        raise CountsRefused("no lead authorisation record: refused")
    if os.stat(auth_path).st_mode & 0o222:
        raise CountsRefused("the authorisation record is writable (a lead record is 0444): refused")
    a = json.loads(auth_path.read_text())
    if a.get("script_sha256") != _sha(script_path):
        raise CountsRefused("the authorisation does not pin this counts script's sha256")
    # M1 (review 2026-12-15): the driver's sha alone left THIS module -- which performs every refusal and every
    # count -- verified by nothing in the authorisation. The lead's authorisation must pin both files.
    mine = _sha(Path(__file__).resolve())
    if a.get("module_sha256") != mine:
        raise CountsRefused("the authorisation does not pin sentinel/data/newsite_counts.py's sha256 "
                            "(field 'module_sha256'); the module that does the work must be pinned too")
    n_ok = int(a.get("authorised_runs", 1))
    prior = [json.loads(x) for x in ledger.read_text().splitlines()] if ledger.exists() else []
    prior = [r for r in prior if r.get("auth_sha256") == _sha(auth_path)]
    if len(prior) >= n_ok:
        raise CountsRefused(f"{len(prior)} run(s) already made under this authorisation (allowed {n_ok}); "
                            "the lead must re-authorise")
    return {"auth_sha256": _sha(auth_path), "run_no": len(prior) + 1, "authorised_runs": n_ok}


# ----------------------------------------------------------------------------------------------- item 7
def open_claims(looks: Path, extra_dirs=()) -> list[str]:
    dirs = [p.parent for p in looks.glob("*/CLAIM.json")] if looks.exists() else []
    dirs += [Path(d) for d in extra_dirs if (Path(d) / "CLAIM.json").exists()]
    return sorted({d.name for d in dirs if not ((d / "SCORED.json").exists() or (d / "ABORTED.json").exists())})


def check_no_open_claim(looks: Path, extra_dirs=()) -> None:
    o = open_claims(looks, extra_dirs)
    if o:
        raise CountsRefused(f"look claim(s) open: {o}; counts may not interleave with a scorer")


# ----------------------------------------------------------------------------------------------- item 8
def expected_hourly(sites: dict, root: Path = NG.ROOT) -> int:
    """The authoritative expected hourly-file count: **``manifest.json``'s ``n_files["hourly"]``** (lead ruling
    2026-12-15, row ``37dae0dba6aa``).

    **Why the manifest and not this run's observation.** It was written at block creation (2026-11-09), six weeks
    before any count; it is neither an observation of this run nor derivable from the site list; the snapshot hashes
    ``manifest.json`` before and after, so it cannot be altered mid-run undetected; and its arithmetic closes
    (``sum(n_files) == n_content_files``). Decisively: **were the manifest to say more than the sweep finds, the
    guard still refuses** — the authority is chosen because it pre-dates the observation and would catch a genuine
    loss, not because it happens to match.

    **History, because the two wrong answers are instructive.** Revision 1 passed the *first snapshot's own observed
    count*, leaving only ``n == 0`` as a floor; a reviewer demonstrated 1 of 3 pinned hourly files present producing
    no refusal and counts taken from a third of the block. Revisions 2–3 used ``len(sites)``, one file per pinned
    site, on the lead's M2 ruling; that premise was false — the block holds 665 hourly files for 729 pinned sites by
    record, not by loss — and the first real run was refused by this very check. The number is read here rather than
    written in, so that no later reader has to trust a constant.
    """
    man_path = Path(root) / "manifest.json"
    if not man_path.is_file():
        raise CountsRefused("manifest.json is absent: the expected hourly-file count has no authority and the run "
                            "is refused (lead ruling 37dae0dba6aa)")
    try:
        man = json.loads(man_path.read_text())
    except ValueError:
        raise CountsRefused("manifest.json is not valid JSON: the expected hourly-file count has no authority") \
            from None
    n = (man.get("n_files") or {}).get(TIER)
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise CountsRefused(f"manifest.json has no usable n_files[{TIER!r}] (got {n!r}): the expected hourly-file "
                            "count has no authority and the run is refused")
    if n > len(sites):
        raise CountsRefused(f"manifest.json records {n} {TIER} files but the sha-pinned list holds only "
                            f"{len(sites)} sites: refused as inconsistent")
    return int(n)


def snapshot(root: Path, sites: dict, *, expect_hourly: int | None = None) -> dict:
    """By-name stat of every pinned-site file in every tier (no listing, no read) + the two readable files' sha.

    NOT a content hash (lead ruling F1). It refuses a vacuous result: zero hourly files, or an hourly count differing
    from ``expect_hourly``, which callers take from :func:`expected_hourly` — the sha-pinned site list, never an
    observation of this run."""
    snap = {}
    for t in NG.TIERS:
        for s in sorted(sites):
            p = _pinned_file(root, t, s, sites)       # i10: validated key, not raw dict-key interpolation
            try:
                st = os.stat(p)
            except FileNotFoundError:
                continue
            snap[f"{t}/{s}"] = (stat.S_IMODE(st.st_mode), st.st_size, st.st_mtime_ns)
    for f in ("manifest.json", "integrity.parquet"):
        if (root / f).exists():
            snap[f] = _sha(root / f)
    n = sum(1 for k in snap if k.startswith("hourly/"))
    if n == 0:
        raise CountsRefused("the snapshot found no hourly file for any pinned site: a check that passes by finding "
                            "nothing is refused")
    if expect_hourly is None:
        raise CountsRefused("snapshot() requires expect_hourly from expected_hourly(sites) (lead ruling M2): the "
                            "expected count must come from the sha-pinned site list, never from an observation of "
                            "this run")
    if n != int(expect_hourly):
        raise CountsRefused(f"the snapshot found {n} hourly files for the {len(sites)} pinned sites, expected "
                            f"{int(expect_hourly)}: refused. A partial block would yield a smaller G one-sidedly "
                            "and silently, and §2.6 then drops a variable mechanically.")
    return snap


def has_huc4(sites: dict, site: str) -> bool:
    """Whether a pinned site carries a usable HUC4 assignment. HUC4 is the **United States** Hydrologic Unit Code
    system, so a site outside the United States has no HUC4 **by construction** -- inapplicable, not missing."""
    h = sites[site].get("huc")
    return bool(h) and len(h) >= 4


def check_huc4_assignable(sites: dict, root: Path = NG.ROOT, *, declared: dict | None = None) -> dict:
    """Refuse, **before the ledger write**, on an **UNDECLARED** site that would reach the counts without a HUC4 unit.

    Lead ruling 2026-12-15, row ``f04030821d9e``. G is a statistic over HUC4 units, and the driver's ``aggregate()``
    groups by ``huc[:4]``. One pinned site -- a stream in **British Columbia**, where HUC4 does not apply -- has
    ``huc: null`` and an hourly file. It is **excluded from G's population with disclosure**: the block stays 729 and
    G's site population becomes 728. Assigning it a unit was refused, because a synthetic single-site unit does not
    behave like the objects the statistic counts under cluster resampling, and attaching it to a neighbouring US unit
    would be geographically false.

    **The predicate is therefore about a CHANGE, not about the condition.** A null HUC4 is now an *expected* state, so
    refusing on any null HUC4 would block the route forever; this refuses when what it finds **differs from what was
    declared**. ``declared`` comes from the lead's authorisation record and holds ``n`` (how many such sites are
    expected) and ``state`` (the jurisdiction that makes them inapplicable). The check refuses if the count differs,
    or if any site it finds is not in the declared jurisdiction -- so a US site that *lost* its HUC4, which would be a
    genuine data defect, is still caught.

    **No site ID is used or reported**: identity is established by the declared jurisdiction, which the ruling already
    discloses, and the message names only counts and that jurisdiction. Without a declaration the check refuses any
    null-HUC4 site, which is the conservative default for a caller that has not been authorised.
    """
    root = Path(root)
    found = [s for s in sites
             if not has_huc4(sites, s) and os.path.exists(_pinned_file(root, TIER, s, sites))]
    want_n = int((declared or {}).get("n", 0))
    want_state = (declared or {}).get("state")

    if len(found) != want_n:
        raise CountsRefused(
            f"{len(found)} of the {len(sites)} pinned sites have an hourly file but no HUC4 unit; the authorisation "
            f"declares {want_n}. G is a statistic over HUC4 units, so a change in how many sites fall outside the "
            "coding system changes G's population: refused before the ledger write.")
    if want_n and want_state is not None:
        wrong = [s for s in found if sites[s].get("state") != want_state]
        if wrong:
            raise CountsRefused(
                f"{len(wrong)} of the {len(found)} site(s) without a HUC4 unit are not in the declared jurisdiction "
                f"({want_state!r}), where HUC4 is inapplicable by construction. A site inside the coding system that "
                "has LOST its HUC4 is a data defect, not an expected exclusion: refused before the ledger write.")
    return {"n_without_huc4": len(found), "declared_n": want_n, "declared_state": want_state,
            "n_with_huc4": len(sites) - len(found)}


def _log_lock(root: Path, rec: dict) -> None:
    with open(root / "lock_log.jsonl", "a") as fh:
        fh.write(json.dumps({**rec, "utc": _dt.datetime.now(_dt.timezone.utc).isoformat(), "pid": os.getpid(),
                             "host": socket.gethostname()}) + "\n")


def relock_stragglers(root: Path, sites: dict) -> int:
    n = 0
    for t in NG.TIERS:
        for s in sites:
            p = _pinned_file(root, t, s, sites)       # i10: validated key
            try:
                m = stat.S_IMODE(os.stat(p).st_mode)
            except FileNotFoundError:
                continue
            if m != 0:
                os.chmod(p, 0o000)
                n += 1
    return n


@contextlib.contextmanager
def jit_unlock(path: Path):
    os.chmod(path, 0o400)
    try:
        yield path
    finally:
        os.chmod(path, 0o000)


def _read(path: Path, cols: list[str]):
    """The ONLY parquet access. Returns None when a requested column is absent from the file (finding F3: presence is
    learnt from the reader's missing-field error, because inspecting the schema first would be footer access)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    check_projection(cols)
    try:
        tab = pq.read_table(path, columns=cols, use_pandas_metadata=False)
    except pa.ArrowInvalid as e:
        # M4 (review 2026-12-15): ``KeyError`` is NO LONGER caught. pyarrow 26 raises ``ArrowInvalid`` for a missing
        # column, so the old ``isinstance(e, KeyError)`` arm was dead for its stated purpose and live for real
        # failures: it short-circuited the name test and turned any KeyError inside read_table into "variable
        # absent" -- a zero manufactured from a failure, which ruling 8 forbids. Absence is now recognised ONLY by
        # the missing-field message naming a requested column.
        missing = any(f"No match for FieldRef.Name({c})" in str(e) or f"{c!r} not in schema" in str(e)
                      for c in cols)
        if not missing:
            # M3: pyarrow's text carries the FILE PATH, hence the site ID, and TrainingRun appends exception text and
            # a traceback tail to the git-tracked TRAINING_LOG.md. The condition propagates (ruling 8: this is not
            # swallowed and the run still fails); the text never does. ``from None`` drops the chained original so no
            # traceback tail can carry the path either.
            raise CountsRefused(
                "parquet read error on a pinned site file that is NOT the missing-field case; the run is refused. "
                "The reader's text is withheld on purpose: it carries the file path and therefore the site ID "
                "(refusal 1, ruling 9 'the guard never logs or re-raises it')."
            ) from None
        return None
    if list(tab.column_names) != cols:
        raise CountsRefused("the read returned columns other than the projection")
    return tab


# ----------------------------------------------------------------------------------------------- counting (pure)
def _local_hours(time_utc, tz: str) -> np.ndarray:
    t = np.asarray(time_utc, dtype="datetime64[ns]")   # UTC-naive (pyarrow timestamp → numpy drops tz)
    off = np.timedelta64(int(TZ_OFFSET_H[tz] * 3600), "s")
    return ((t + off) - D0.astype("datetime64[ns]")) // np.timedelta64(1, "h")


def site_var_counts(hours: np.ndarray, n: np.ndarray, prov: np.ndarray) -> dict:
    """Design-B window and scorable +72 h issue days, from the hour index of Approved hours with readings."""
    T = int((END - D0) // np.timedelta64(1, "h")) + 1
    good = (hours >= 0) & (hours < T) & (np.asarray(n) > 0) & ~np.asarray(prov, bool)
    hg = np.unique(hours[good]).astype(np.int64)
    out = {"approved_hours": int(hg.size), "days_with_data": int(np.unique(hg // 24).size), "window": False,
           "window_start": None, "window_end": None, "issue_days": 0, "scorable72": 0, "scorable72_st": 0}
    if hg.size == 0:
        return out
    a = int(hg[0])
    in_w = hg[hg < a + WINDOW_DAYS * 24]
    if np.unique(in_w // 24).size < MIN_DAYS:
        return out
    ref_end = a // 24 + WINDOW_DAYS                            # hx_data: first finite day + 730
    first_issue, last_day = ref_end + GAP_DAYS, T // 24 - 1
    days = np.arange(first_issue, last_day + 1)
    tgt = (days + 1) * 24 + LEAD_H - 1
    days, tgt = days[tgt < T], tgt[tgt < T]
    have = np.zeros(T, bool)
    have[hg] = True
    ok = have[tgt]
    st = days >= int((ST_START - D0.astype("datetime64[D]")) // np.timedelta64(1, "D"))
    d0d = D0.astype("datetime64[D]")
    out.update(window=True, window_start=str(d0d + a // 24), window_end=str(d0d + ref_end),
               issue_days=int(days.size), scorable72=int(ok.sum()), scorable72_st=int((ok & st).sum()))
    return out


# ----------------------------------------------------------------------------------------------- the one entry point
def count_block(*, script_path: Path, root: Path = NG.ROOT, list_path: Path = NG.LIST,
                list_sha256: str = NG.LIST_SHA256, auth_path: Path = AUTH, ledger: Path = LEDGER,
                looks: Path = LOOKS, look_dirs=tuple(NG.LOOK_DIRS.values()), variables=VARS) -> dict:
    """The sanitising boundary (B1, review 2). Every route of :func:`_count_block` that touches a tier path runs
    inside this, so no exception leaving this function can carry a path.

    Review 1's M3 fix wrapped only the per-site read loop — 729 paths. ``relock_stragglers`` and both ``snapshot``
    calls sweep 3 tiers × the pinned sites, 2,187 paths each, and caught only ``FileNotFoundError`` around their
    ``os.stat``; every other ``OSError`` propagated with the path in both ``str(e)`` and the traceback. The reviewer
    demonstrated it with a real trigger and no monkeypatching — a ``sites/`` directory at 0200, which removes the
    owner-execute bit that by-name ``os.stat`` needs — and 3 of 6 routes leaked. Two of those three run **before the
    ledger write**, so such a run would leak without even consuming an authorised run.

    ``KeyboardInterrupt`` and ``SystemExit`` propagate unchanged (minor m4): they carry no path, and converting a
    Ctrl-C into a refusal would misreport an operator action as a guard refusal."""
    try:
        return _count_block(script_path=script_path, root=root, list_path=list_path, list_sha256=list_sha256,
                            auth_path=auth_path, ledger=ledger, looks=looks, look_dirs=look_dirs,
                            variables=variables)
    except CountsRefused:
        raise                                   # already sanitised: these messages carry no path
    except Exception as e:
        raise CountsRefused(
            f"{type(e).__name__} during the counts read; the run is refused and the error text is withheld because "
            "it can carry a file path, hence a site ID (refusal 1, refusal 4 'no site ID in any record')"
        ) from None


def _count_block(*, script_path: Path, root: Path = NG.ROOT, list_path: Path = NG.LIST,
                list_sha256: str = NG.LIST_SHA256, auth_path: Path = AUTH, ledger: Path = LEDGER,
                looks: Path = LOOKS, look_dirs=tuple(NG.LOOK_DIRS.values()), variables=VARS) -> dict:
    """Per-(site, variable) design-B counts of the hourly tier, from the allow-listed columns only. In memory only."""
    check_projection([INDEX] + [f"{v}_{k}" for v in variables for k in ("n", "prov")])
    check_tier(TIER)
    sites = pinned_sites(list_path, list_sha256)
    auth = authorise(auth_path, script_path, ledger)
    check_no_open_claim(looks, look_dirs)
    n_expect = expected_hourly(sites, root)    # from the MANIFEST, before any observation; a constant of the run
    huc4 = check_huc4_assignable(sites, root,  # PRE-FLIGHT, before the ledger write: see the function's docstring
                                 declared=(json.loads(Path(auth_path).read_text()).get("excluded_no_huc4")
                                           if Path(auth_path).is_file() else None))
    relocked = relock_stragglers(root, sites)
    before = snapshot(root, sites, expect_hourly=n_expect)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger, "a") as fh:                          # the run is recorded before any read (no site ID)
        fh.write(json.dumps({**auth, "utc": _dt.datetime.now(_dt.timezone.utc).isoformat(), "pid": os.getpid(),
                             "script_sha256": _sha(script_path)}) + "\n")
    per, n_read = {}, 0
    ordered = sorted(sites)
    try:
        for idx, s in enumerate(ordered, start=1):
            # M3: every per-site step runs inside this wrapper. A path, and therefore a site ID, appears in the text
            # of FileNotFoundError, PermissionError, OSError from chmod and pyarrow's reader alike. Only the INDEX of
            # the site is ever named, so no exception leaving count_block can carry an ID into TrainingRun's notes,
            # its traceback tail, TRAINING_LOG.md (git-tracked and pushed) or logs/training_runs.jsonl.
            # The guard's own CountsRefused messages name no site and pass through unchanged.
            try:
                p = site_path(root, TIER, s, sites)
                try:
                    os.stat(p)
                except FileNotFoundError:
                    # A pinned site with no hourly file is an EXPECTED state: the block holds 665 hourly files for
                    # 729 pinned sites BY RECORD, not by loss (lead ruling 37dae0dba6aa, erratum to M2). Skip it and
                    # let the end-of-run `n_read != n_expect` check be the guard -- it compares against the
                    # manifest's count, so a file that goes missing is still caught, while the 64 recorded absences
                    # pass.
                    #
                    # This refused instead until revision 6, four lines below the snapshot the same ruling fixed:
                    # the expectation check passed at 665, the ledger line was written, and the run then refused at
                    # the first hourly-absent site and returned nothing -- spending the single authorised run on
                    # nothing. It even cited ruling M2, whose premise that ruling's own erratum had declared false.
                    # One premise, two code paths, one of them reconciled.
                    continue
                check_no_open_claim(looks, look_dirs)
                tabs = {}
                with jit_unlock(p):
                    for v in variables:
                        tabs[v] = _read(p, [INDEX, f"{v}_n", f"{v}_prov"])
                n_read += 1
                for v, tab in tabs.items():
                    if tab is None:
                        continue
                    hours = _local_hours(tab.column(INDEX).to_numpy(), sites[s]["tz"])
                    n = tab.column(f"{v}_n").to_numpy(zero_copy_only=False)
                    pr = tab.column(f"{v}_prov").to_numpy(zero_copy_only=False)
                    per[(s, v)] = site_var_counts(hours, n, pr)
                del tabs
            except CountsRefused:
                raise                                  # already sanitised: these messages name no site
            except (KeyboardInterrupt, SystemExit):
                raise                                  # m4: an operator action is not a guard refusal
            except Exception as e:
                raise CountsRefused(
                    f"{type(e).__name__} while reading pinned site {idx} of {len(ordered)}; the run is refused and "
                    "the error text is withheld because it can carry the file path, hence the site ID (refusal 1, "
                    "refusal 4 'no site ID in any record')") from None
    finally:
        _log_lock(root, {"action": "counts_jit", "n_files": n_read, "relocked_stragglers": relocked,
                         "auth_sha256": auth["auth_sha256"]})
    if snapshot(root, sites, expect_hourly=n_expect) != before:
        raise CountsRefused("the block changed during the counts read (stat or manifest snapshot differs)")
    # THE LIVE GUARD on how many files were actually read (revision 6). The loop now SKIPS a pinned site with no
    # hourly file, because 64 of the 729 are absent by record, so `n_read` counts the files genuinely read and this
    # compares it against the manifest's count: 665 expected, 665 read. A file that goes missing between the
    # manifest and the read, or between the snapshot and the read, lands here and is refused.
    #
    # It was NOT live in revisions 2-5, when the loop raised on a missing file: `n_read` could then only equal
    # `len(ordered)`, so the condition was unreachable and mutant "M20 read count not compared" survived as an
    # equivalent mutant. **That equivalence claim is now withdrawn** -- the mutant is killable, and the revision-6
    # suite kills it. The stale comment here also asserted `len(ordered) == len(sites) == n_expect`, which is
    # 729 == 729 == 665 and false.
    if n_read != n_expect:
        raise CountsRefused(f"read {n_read} hourly files but the sha-pinned site list expects {n_expect}: refused")
    return {"per_site_var": per, "n_files_read": n_read, "auth": auth,
            "snapshot_is_not_a_content_hash": True, "n_hourly_files_expected": n_expect,
            "expected_from": "manifest.json n_files['hourly'] (lead ruling 37dae0dba6aa); never an observation "
                             "of this run",
            "n_pinned_sites": len(sites), "huc4": huc4}
