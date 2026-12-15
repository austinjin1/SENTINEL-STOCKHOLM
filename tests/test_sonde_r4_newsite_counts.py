# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Round-4 RQ4-1 counts-only guard (sentinel.data.newsite_counts): one refusal test per amendment §2 item 1-8, and
parity of the counts with the stamped hourly path. SYNTHETIC blocks in tmp_path only; the real tier is never touched
(every test passes an explicit tmp root, and a fixture asserts it)."""

import ast
import contextlib
import json
import os
import re
import stat
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentinel.data import newsite_counts as NC
from sentinel.models.sonde_v2 import hourly as H

SITES = {"99000001": "EST", "99000002": "PST", "99000003": "CST"}


def _sha(p):
    return NC._sha(Path(p))


def _hourly_frame(rng, tz, start, days, *, p_gap=0.1, p_prov=0.05, with_do=True):
    t = pd.date_range(start, periods=days * 24, freq="h", tz="UTC")
    cols = {}
    for v in ("temp_c", "spcond_uscm", "do_mgl") if with_do else ("temp_c", "spcond_uscm"):
        n = rng.integers(1, 5, t.size).astype("int16")
        n[rng.random(t.size) < p_gap] = 0
        mean = np.where(n > 0, rng.normal(10, 2, t.size), np.nan).astype("float32")
        cols[f"{v}_mean"], cols[f"{v}_min"], cols[f"{v}_max"] = mean, mean - 1, mean + 1
        cols[f"{v}_n"] = n
        cols[f"{v}_prov"] = rng.random(t.size) < p_prov
    df = pd.DataFrame(cols, index=t)
    df.index.name = "time_utc"
    return df


@pytest.fixture
def block(tmp_path):
    rng = np.random.default_rng(7)
    root = tmp_path / "sonde_newsites"
    for t in ("dv", "daily_iv", "hourly"):
        (root / t / "sites").mkdir(parents=True)
    frames = {"99000001": _hourly_frame(rng, "EST", "2010-01-01", 900),
              "99000002": _hourly_frame(rng, "PST", "2021-06-01", 1300, with_do=False),
              "99000003": _hourly_frame(rng, "CST", "2015-03-01", 300)}           # < 365 days: no window
    for s, df in frames.items():
        df.to_parquet(root / "hourly" / "sites" / f"{s}.parquet", compression="zstd")
        pd.DataFrame({"x": [1.0]}).to_parquet(root / "dv" / "sites" / f"{s}.parquet")
        pd.DataFrame({"x": [1.0]}).to_parquet(root / "daily_iv" / "sites" / f"{s}.parquet")
    # The manifest is now the AUTHORITY for the expected hourly-file count (lead ruling 37dae0dba6aa), so the
    # synthetic block carries a real n_files, as the real block does.
    (root / "manifest.json").write_text(json.dumps(
        {"n_files": {"dv": len(SITES), "daily_iv": len(SITES), "hourly": len(SITES)},
         "n_content_files": 3 * len(SITES), "created": "2026-11-09T21:12:22-05:00"}))
    pd.DataFrame({"n": [1]}).to_parquet(root / "integrity.parquet")
    for t in ("dv", "daily_iv", "hourly"):
        for f in (root / t / "sites").iterdir():
            os.chmod(f, 0o000)
        os.chmod(root / t / "sites", 0o300)
    lst = tmp_path / "list.json"
    lst.write_text(json.dumps({"sites": [{"site_no": s, "tz": tz, "huc": "0101" + "0" * 8}
                                        for s, tz in SITES.items()]}))
    script = tmp_path / "counts_script.py"
    script.write_text("# the counts script\n")
    auth = tmp_path / "auth.json"
    auth.write_text(json.dumps({"script_sha256": _sha(script), "module_sha256": _sha(NC.__file__),
                                "authorised_runs": 1}))                       # M1: the auth pins BOTH files
    os.chmod(auth, 0o444)
    looks = tmp_path / "looks"
    looks.mkdir()
    kw = dict(script_path=script, root=root, list_path=lst, list_sha256=_sha(lst), auth_path=auth,
              ledger=tmp_path / "ledger.jsonl", looks=looks, look_dirs=())
    assert str(root).startswith(str(tmp_path)) and "sentinel_data" not in str(root)
    yield {"root": root, "kw": kw, "frames": frames, "tmp": tmp_path}
    # m9: chmod each directory BEFORE os.walk descends into it. The old teardown chmodded `dp` after os.walk had
    # already scandir'd it, so a 0300 `sites/` directory listed no files at all (0300 has no read bit): the files
    # inside stayed 000, the directory stayed 0300, and pytest's rm_rf then failed, leaving an undeletable tree and
    # thousands of warnings per run. Modifying the directory's mode before the descent is what makes the walk able
    # to see its contents.
    os.chmod(tmp_path, 0o700)
    for dp, dn, fn in os.walk(tmp_path, topdown=True):
        for d in dn:
            os.chmod(os.path.join(dp, d), 0o700)
        for f in fn:
            os.chmod(os.path.join(dp, f), 0o600)


def _modes(root):
    out = {}
    for t in ("dv", "daily_iv", "hourly"):
        for s in SITES:
            p = root / t / "sites" / f"{s}.parquet"
            out[f"{t}/{s}"] = stat.S_IMODE(os.stat(p).st_mode)
    return out


# ----------------------------------------------------------------------------------------------- item 1
@pytest.mark.parametrize("cols", [None, [], ["time_utc", "temp_c_mean"], ["time_utc", "do_mgl_max"],
                                  ["time_utc", "turb_fnu_n"], ["time_utc", "temp_c_n2"], ["time_utc", "xtemp_c_n"],
                                  ["time_utc", "temp_c_n", "temp_c_median"], ["temp_c_n"], ["time_utc", 3]])
def test_item1_projection_outside_the_allow_list_is_refused(cols):
    with pytest.raises(NC.CountsRefused):
        NC.check_projection(cols)


def test_item1_allow_list_accepts_exactly_the_counts_columns():
    ok = ["time_utc"] + [f"{v}_{k}" for v in NC.VARS for k in ("n", "prov")]
    assert NC.check_projection(ok) == ok


def test_item1_the_reader_refuses_before_any_io(block, monkeypatch):
    import pyarrow.parquet as pq

    monkeypatch.setattr(pq, "read_table", lambda *a, **k: (_ for _ in ()).throw(AssertionError("IO happened")))
    p = block["root"] / "hourly" / "sites" / "99000001.parquet"
    with pytest.raises(NC.CountsRefused):
        NC._read(p, ["time_utc", "temp_c_mean"])
    with pytest.raises(NC.CountsRefused):
        NC._read(p, None)


# ----------------------------------------------------------------------------------------------- item 2
@pytest.mark.parametrize("tier", ["dv", "daily_iv", "../hourly", "hourly/", "HOURLY", ""])
def test_item2_every_tier_but_hourly_is_refused(tier, block):
    with pytest.raises(NC.CountsRefused):
        NC.check_tier(tier)
    sites = NC.pinned_sites(block["kw"]["list_path"], block["kw"]["list_sha256"])
    with pytest.raises(NC.CountsRefused):
        NC.site_path(block["root"], tier, "99000001", sites)


# ----------------------------------------------------------------------------------------------- item 3
def test_item3_no_footer_metadata_or_statistics_api_in_the_module():
    src = Path(NC.__file__).read_text()
    tree = ast.parse(src)
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | \
            {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    banned = {"ParquetFile", "read_metadata", "read_schema", "metadata", "statistics", "schema", "row_group",
              "ParquetDataset", "dataset"}
    assert not (names & banned), names & banned
    calls = [n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and isinstance(n.func.value, ast.Name) and n.func.value.id == "pq"]
    assert calls == ["read_table"]


def test_item3_runs_with_every_footer_api_disabled(block, monkeypatch):
    import pyarrow.parquet as pq

    def boom(*a, **k):
        raise AssertionError("footer API used")
    for name in ("ParquetFile", "read_metadata", "read_schema", "ParquetDataset"):
        monkeypatch.setattr(pq, name, boom)
    r = NC.count_block(**block["kw"])
    assert r["n_files_read"] == 3


# ----------------------------------------------------------------------------------------------- item 4
def _plain(x):
    if isinstance(x, dict):
        return all(isinstance(k, (str, tuple)) and _plain(v) for k, v in x.items())
    if isinstance(x, (list, tuple)):
        return len(x) <= 3 and all(_plain(v) for v in x)
    return x is None or isinstance(x, (bool, int, str))


def test_item4_returns_integers_and_dates_only_and_writes_nothing_else(block):
    tmp = block["tmp"]
    before = {p for p in tmp.rglob("*") if os.access(p.parent, os.R_OK)}
    r = NC.count_block(**block["kw"])
    assert _plain(r["per_site_var"]) and _plain(r["auth"]) and isinstance(r["n_files_read"], int)
    after = {p for p in tmp.rglob("*") if os.access(p.parent, os.R_OK)}
    assert after - before == {block["root"] / "lock_log.jsonl", tmp / "ledger.jsonl"}
    for f in (block["root"] / "lock_log.jsonl", tmp / "ledger.jsonl"):
        assert not any(s in f.read_text() for s in SITES)            # no site ID in either record


# ----------------------------------------------------------------------------------------------- item 5
def test_item5_unpinned_sites_and_a_changed_list_are_refused(block):
    kw = block["kw"]
    sites = NC.pinned_sites(kw["list_path"], kw["list_sha256"])
    for bad in ("99000009", "../99000001", "99000001.parquet", ""):
        with pytest.raises(NC.CountsRefused):
            NC.site_path(block["root"], "hourly", bad, sites)
    with pytest.raises(NC.CountsRefused, match="pinned sha256"):
        NC.count_block(**{**kw, "list_sha256": "0" * 64})


def test_item5_no_tier_directory_is_ever_listed(block, monkeypatch):
    root = block["root"]

    def guard(fn):
        def w(p, *a, **k):
            if str(p).startswith(str(root)):
                raise AssertionError(f"listed {p}")
            return fn(p, *a, **k)
        return w
    monkeypatch.setattr(os, "listdir", guard(os.listdir))
    monkeypatch.setattr(os, "scandir", guard(os.scandir))
    monkeypatch.setattr(Path, "iterdir", guard(Path.iterdir))
    monkeypatch.setattr(Path, "glob", guard(Path.glob))
    monkeypatch.setattr(Path, "rglob", guard(Path.rglob))
    assert NC.count_block(**block["kw"])["n_files_read"] == 3


# ----------------------------------------------------------------------------------------------- item 6
def test_item6_authorisation_record_and_run_count(block):
    kw, tmp = block["kw"], block["tmp"]
    with pytest.raises(NC.CountsRefused, match="no lead authorisation"):
        NC.count_block(**{**kw, "auth_path": tmp / "missing.json"})
    w = tmp / "writable.json"
    w.write_text(kw["auth_path"].read_text())
    with pytest.raises(NC.CountsRefused, match="writable"):
        NC.count_block(**{**kw, "auth_path": w})
    other = tmp / "other_script.py"
    other.write_text("# another script\n")
    with pytest.raises(NC.CountsRefused, match="does not pin"):
        NC.count_block(**{**kw, "script_path": other})
    NC.count_block(**kw)
    with pytest.raises(NC.CountsRefused, match="already made"):
        NC.count_block(**kw)
    re_auth = tmp / "auth2.json"
    re_auth.write_text(json.dumps({"script_sha256": _sha(kw["script_path"]), "module_sha256": _sha(NC.__file__),
                                   "authorised_runs": 2, "note": "re"}))
    os.chmod(re_auth, 0o444)
    NC.count_block(**{**kw, "auth_path": re_auth})
    NC.count_block(**{**kw, "auth_path": re_auth})
    with pytest.raises(NC.CountsRefused, match="already made"):
        NC.count_block(**{**kw, "auth_path": re_auth})
    assert len((tmp / "ledger.jsonl").read_text().splitlines()) == 3


# ----------------------------------------------------------------------------------------------- item 7
def test_item7_an_open_look_claim_refuses_the_run(block):
    kw = block["kw"]
    d = kw["looks"] / "m1h3_newsite"
    d.mkdir()
    (d / "CLAIM.json").write_text("{}")
    with pytest.raises(NC.CountsRefused, match="claim"):
        NC.count_block(**kw)
    assert not (block["tmp"] / "ledger.jsonl").exists()               # refused before the run is recorded
    (d / "SCORED.json").write_text("{}")
    assert NC.count_block(**kw)["n_files_read"] == 3
    extra = block["tmp"] / "ew_v3_newsite"
    extra.mkdir()
    (extra / "CLAIM.json").write_text("{}")
    with pytest.raises(NC.CountsRefused, match="claim"):
        NC.open_claims(kw["looks"], [extra]) and NC.check_no_open_claim(kw["looks"], [extra])


# ----------------------------------------------------------------------------------------------- item 8
def test_item8_one_file_open_at_a_time_and_everything_relocked(block, monkeypatch):
    root, seen = block["root"], []
    real = NC._read

    def spy(p, cols):
        m = _modes(root)
        seen.append(sorted(k for k, v in m.items() if v != 0))
        return real(p, cols)
    monkeypatch.setattr(NC, "_read", spy)
    NC.count_block(**block["kw"])
    assert seen and all(len(s) == 1 and s[0].startswith("hourly/") for s in seen)
    assert set(_modes(root).values()) == {0}
    assert all(stat.S_IMODE(os.stat(root / t / "sites").st_mode) == 0o300 for t in ("dv", "daily_iv", "hourly"))
    log = [json.loads(x) for x in (root / "lock_log.jsonl").read_text().splitlines()]
    assert log[-1]["action"] == "counts_jit" and log[-1]["n_files"] == 3


def test_item8_a_crash_mid_read_relocks_and_a_straggler_is_relocked_first(block, monkeypatch):
    root = block["root"]
    monkeypatch.setattr(NC, "_read", lambda p, cols: (_ for _ in ()).throw(RuntimeError("crash")))
    # Since M3 the per-site wrapper converts any non-CountsRefused failure into a sanitised CountsRefused naming
    # only the site INDEX, so the crash no longer escapes as a bare RuntimeError. The type is named in the message
    # so the cause is still legible, and the relocking contract below is unchanged.
    with pytest.raises(NC.CountsRefused, match="RuntimeError while reading pinned site"):
        NC.count_block(**block["kw"])
    assert set(_modes(root).values()) == {0}
    monkeypatch.undo()
    os.chmod(root / "hourly" / "sites" / "99000002.parquet", 0o400)    # a straggler from an imagined crash
    re_auth = block["tmp"] / "auth3.json"
    re_auth.write_text(json.dumps({"script_sha256": _sha(block["kw"]["script_path"]),
                                   "module_sha256": _sha(NC.__file__), "authorised_runs": 9}))
    os.chmod(re_auth, 0o444)
    NC.count_block(**{**block["kw"], "auth_path": re_auth})
    log = [json.loads(x) for x in (root / "lock_log.jsonl").read_text().splitlines()]
    assert log[-1]["relocked_stragglers"] == 1 and set(_modes(root).values()) == {0}


def test_item8_a_change_to_any_tier_during_the_run_is_refused(block, monkeypatch):
    root = block["root"]
    real = NC._read

    def touch_dv(p, cols):
        q = root / "dv" / "sites" / "99000003.parquet"
        os.utime(q, ns=(1, 1))
        return real(p, cols)
    monkeypatch.setattr(NC, "_read", touch_dv)
    with pytest.raises(NC.CountsRefused, match="changed"):
        NC.count_block(**block["kw"])


# ----------------------------------------------------------------------------------------------- counts parity
def test_counts_equal_the_stamped_hourly_path_on_the_mean_column(block):
    """The window and scorable +72 h counts from (_n, _prov) equal those from the stamped hourly_series on _mean."""
    r = NC.count_block(**block["kw"])["per_site_var"]
    T = int((NC.END - NC.D0) // np.timedelta64(1, "h")) + 1
    d0 = pd.Timestamp(str(NC.D0.astype("datetime64[D]")))
    checked = 0
    for s, df in block["frames"].items():
        for v in NC.VARS:
            if f"{v}_mean" not in df:
                assert (s, v) not in r
                continue
            x = H.hourly_series(df, f"{v}_mean", f"{v}_prov", NC.TZ_OFFSET_H[SITES[s]], d0, T)
            c = H.ref_window_hourly_clim(x, d0)
            got = r[(s, v)]
            assert got["window"] == (c is not None)
            if c is None:
                continue
            ref_end = int(np.flatnonzero(np.isfinite(x))[0] // 24) + 730
            days = np.arange(ref_end + 42, T // 24)
            tgt = (days + 1) * 24 + 71
            days, tgt = days[tgt < T], tgt[tgt < T]
            assert got["issue_days"] == days.size
            assert got["scorable72"] == int(np.isfinite(x[tgt]).sum())
            checked += 1
    assert checked >= 4


# ----------------------------------------------------------------------------------------------- the counts row
def test_the_counts_row_aggregates_hold_no_site_id(block):
    import importlib.util

    spec = importlib.util.spec_from_file_location("cnt", Path(NC.__file__).resolve().parents[2] / "scripts" / "data"
                                                  / "sonde_r4_newsite_counts.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    r = NC.count_block(**block["kw"])
    sites = NC.pinned_sites(block["kw"]["list_path"], block["kw"]["list_sha256"])
    agg = m.aggregate(r["per_site_var"], sites, hard={"99000003"}, legacy={"99000002"})
    txt = json.dumps(agg)
    assert not any(s in txt for s in SITES)
    assert agg["temp_c"]["primary"]["rows_ge1"]["sites"] == 2 and agg["temp_c"]["S1b"]["rows_ge1"]["sites"] == 1
    assert agg["do_mgl"]["primary"]["rows_ge1"]["sites"] == 1                 # site 2 has no DO columns


def test_item1_every_parquet_read_carries_an_allow_listed_projection(block, monkeypatch):
    """Kills a whole-file read followed by a column selection (mutant M16): the reader itself must be projected."""
    import pyarrow.parquet as pq

    calls, real = [], pq.read_table

    def spy(path, *a, **k):
        calls.append(k.get("columns", a[0] if a else None))
        return real(path, *a, **k)
    monkeypatch.setattr(pq, "read_table", spy)
    NC.count_block(**block["kw"])
    assert calls and all(c is not None and NC.check_projection(c) == list(c) for c in calls)


# ------------------------------------------------------- the lead's F1-F4 ruling (row 13a381d9c627)
def test_f1_an_empty_or_short_snapshot_is_refused(block, monkeypatch):
    """A check that passes by finding nothing must fail. The vacuity trap is closed by assertion, not by hope."""
    kw, root = block["kw"], block["root"]
    sites = NC.pinned_sites(kw["list_path"], kw["list_sha256"])
    real = os.stat

    def nothing(p, *a, **k):
        if str(p).endswith(".parquet") and "/hourly/" in str(p):
            raise FileNotFoundError(p)                 # exactly what a 0300 glob mimics: absence, not an error
        return real(p, *a, **k)
    n_exp = NC.expected_hourly(sites, root)
    monkeypatch.setattr(os, "stat", nothing)
    with pytest.raises(NC.CountsRefused, match="passes by finding nothing"):
        NC.snapshot(root, sites, expect_hourly=n_exp)
    monkeypatch.undo()
    full = NC.snapshot(root, sites, expect_hourly=n_exp)
    n = sum(1 for k in full if k.startswith("hourly/"))
    with pytest.raises(NC.CountsRefused, match=f"expected {n + 1}"):
        NC.snapshot(root, sites, expect_hourly=n + 1)
    assert NC.snapshot(root, sites, expect_hourly=n) == full


def test_f1_a_file_vanishing_mid_run_is_refused_not_counted_as_absent(block, monkeypatch):
    kw = block["kw"]
    real = NC._read
    state = {"n": 0}

    def drop_after_first(p, cols):
        state["n"] += 1
        if state["n"] > 2:                              # after site 1's reads, hide the rest from the 2nd snapshot
            monkeypatch.setattr(NC, "snapshot", lambda r, s, **k: {})
        return real(p, cols)
    monkeypatch.setattr(NC, "_read", drop_after_first)
    with pytest.raises(NC.CountsRefused):
        NC.count_block(**kw)


def test_f3_only_the_missing_field_arrow_invalid_is_swallowed(block, monkeypatch):
    """A blanket catch would turn a real read error into 'variable absent' - a zero manufactured from a failure."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    p = block["root"] / "hourly" / "sites" / "99000001.parquet"
    cols = ["time_utc", "do_mgl_n", "do_mgl_prov"]
    with NC.jit_unlock(p):
        monkeypatch.setattr(pq, "read_table", lambda *a, **k: (_ for _ in ()).throw(
            pa.ArrowInvalid("Parquet magic bytes not found in footer: the file is corrupt")))
        # M3: the CONDITION still propagates and the run still fails (ruling 8), but as our own CountsRefused with
        # the reader's text withheld -- pyarrow 26 puts the file path, hence the site ID, in that text.
        with pytest.raises(NC.CountsRefused, match="NOT the missing-field case") as ei:
            NC._read(p, cols)
        assert "magic bytes" not in str(ei.value) and "99000001" not in str(ei.value)
        monkeypatch.setattr(pq, "read_table", lambda *a, **k: (_ for _ in ()).throw(
            pa.ArrowInvalid("Invalid: Could not open Parquet input source "
                            "'/x/hourly/sites/99000001.parquet': corrupted")))
        with pytest.raises(NC.CountsRefused) as ei:
            NC._read(p, cols)
        assert "99000001" not in str(ei.value), "the site ID leaked out of _read"
        assert ei.value.__suppress_context__, "the pyarrow original is still chained to the traceback"
        monkeypatch.setattr(pq, "read_table", lambda *a, **k: (_ for _ in ()).throw(
            pa.ArrowInvalid("No match for FieldRef.Name(do_mgl_n) in temp_c_n: int64")))
        assert NC._read(p, cols) is None                                     # only this one is absence
    assert stat.S_IMODE(os.stat(p).st_mode) == 0


def test_f3_a_corrupt_file_fails_the_run_rather_than_reporting_zero_counts(block, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    real = pq.read_table

    def corrupt_site2(path, *a, **k):
        if path.name == "99000002.parquet":
            raise pa.ArrowInvalid("Parquet magic bytes not found in footer")
        return real(path, *a, **k)
    monkeypatch.setattr(pq, "read_table", corrupt_site2)
    # The run fails rather than reporting zero counts (ruling 8), and the refusal names no site (M3).
    with pytest.raises(NC.CountsRefused) as ei:
        NC.count_block(**block["kw"])
    assert "magic bytes" not in str(ei.value)
    assert not any(s in str(ei.value) for s in SITES), "a site ID leaked into the refusal"
    assert set(_modes(block["root"]).values()) == {0}                         # and everything is still locked


def test_f4_the_bound_g_definition_is_rows_ge30_and_the_others_are_descriptive():
    import importlib.util

    spec = importlib.util.spec_from_file_location("cnt", Path(NC.__file__).resolve().parents[2] / "scripts" / "data"
                                                  / "sonde_r4_newsite_counts.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.BOUND == "rows_ge30" and m.BOUND in m.RULES
    assert set(m.RULES) - {m.BOUND} == set(m.DESCRIPTIVE)
    assert m.G_MIN == {"temp_c": 34, "spcond_uscm": 36, "do_mgl": 53}


def test_f1_a_file_that_vanishes_only_during_the_loop_is_refused_not_skipped(block, monkeypatch):
    """Written for mutant M20, which survived the first pass: the snapshots can agree while a file was skipped."""
    real_stat, real_snap, state = os.stat, NC.snapshot, {"phase": "before"}

    def snap(r, s, **k):
        if state["phase"] == "loop":
            state["phase"] = "after"                     # the SECOND snapshot sees every file again
            return real_snap(r, s, **k)
        out = real_snap(r, s, **k)
        state["phase"] = "loop"
        return out

    def fake_stat(p, *a, **k):
        if state["phase"] == "loop" and str(p).endswith("hourly/sites/99000003.parquet"):
            raise FileNotFoundError(p)                   # present to both snapshots, absent to the read loop
        return real_stat(p, *a, **k)
    monkeypatch.setattr(NC, "snapshot", snap)
    monkeypatch.setattr(os, "stat", fake_stat)
    # Revision 6: the per-site refusal this matcher named is GONE -- a pinned site with no hourly file is an
    # expected state and is skipped -- so the live mechanism is the end-of-run n_read check. The matcher names that
    # one mechanism, still with no alternation: the C2 lesson stands, two guards that mask each other are pinned by
    # neither. It was this matcher, pressed for in review 2, that helped freeze the superseded refusal in place.
    with pytest.raises(NC.CountsRefused, match=r"read 2 hourly files but the sha-pinned site list expects 3"):
        NC.count_block(**block["kw"])


# ----------------------------------------------------------------------- M1-M5, the 2026-12-15 review
def test_m2_the_expected_count_comes_from_the_manifest_not_from_an_observation(block):
    """Lead ruling 37dae0dba6aa: the authority is manifest.json's n_files['hourly'], written at block creation."""
    sites = NC.pinned_sites(block["kw"]["list_path"], block["kw"]["list_sha256"])
    assert NC.expected_hourly(sites, block["root"]) == 3


def test_the_expectation_is_read_from_the_manifest_and_not_hardcoded(block):
    """It must track the manifest, not a constant: change the manifest and the expectation moves with it."""
    sites = NC.pinned_sites(block["kw"]["list_path"], block["kw"]["list_sha256"])
    man = block["root"] / "manifest.json"
    man.write_text(json.dumps({"n_files": {"hourly": 2}}))
    assert NC.expected_hourly(sites, block["root"]) == 2
    # Checked against the CODE, not the prose: the docstrings quote 665 on purpose to record why len(sites) was
    # wrong, and a text search over the file would be satisfied by a comment and defeated by one -- the same trap
    # as the M4 matcher. Walk the AST and look for 665 as an actual constant in executable code.
    tree = ast.parse(Path(NC.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            b = node.body
            if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) \
                    and isinstance(b[0].value.value, str):
                node.body = b[1:] or [ast.Pass()]
    consts = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)]
    assert 665 not in consts, "665 appears as a literal in executable code; it must be read from the manifest"
    assert not any(isinstance(c, str) and "665" in c for c in consts), "665 is embedded in a runtime string"


def test_a_genuine_shortfall_is_refused_even_when_the_manifest_says_more(block):
    """The decisive property: the manifest is the authority because it would CATCH a loss, not because it matches.
    Manifest says 3, one file is genuinely gone -> refused."""
    sites_dir = block["root"] / "hourly" / "sites"
    os.chmod(sites_dir, 0o700)
    os.chmod(sites_dir / "99000003.parquet", 0o600)
    (sites_dir / "99000003.parquet").unlink()
    os.chmod(sites_dir, 0o300)
    with pytest.raises(NC.CountsRefused, match=r"found 2 hourly files for the 3 pinned sites, expected 3"):
        NC.count_block(**block["kw"])


@pytest.mark.parametrize("how", ["absent", "not_json", "no_n_files", "zero", "bool", "more_than_sites"])
def test_an_unusable_manifest_has_no_authority_and_the_run_is_refused(block, how):
    man = block["root"] / "manifest.json"
    sites = NC.pinned_sites(block["kw"]["list_path"], block["kw"]["list_sha256"])
    if how == "absent":
        man.unlink()
    elif how == "not_json":
        man.write_text("{not json")
    elif how == "no_n_files":
        man.write_text(json.dumps({"created": "x"}))
    elif how == "zero":
        man.write_text(json.dumps({"n_files": {"hourly": 0}}))
    elif how == "bool":
        man.write_text(json.dumps({"n_files": {"hourly": True}}))
    else:
        man.write_text(json.dumps({"n_files": {"hourly": len(sites) + 1}}))
    with pytest.raises(NC.CountsRefused):
        NC.expected_hourly(sites, block["root"])


def test_the_snapshot_still_hashes_the_manifest_before_and_after(block):
    """The manifest is only an authority because refusal 8 covers it: a mid-run edit must be caught."""
    sites = NC.pinned_sites(block["kw"]["list_path"], block["kw"]["list_sha256"])
    snap = NC.snapshot(block["root"], sites, expect_hourly=3)
    assert "manifest.json" in snap and len(snap["manifest.json"]) == 64
    real = NC._read

    def edit_then_read(p, cols):
        (block["root"] / "manifest.json").write_text(json.dumps({"n_files": {"hourly": 3}, "tampered": True}))
        return real(p, cols)
    try:
        NC._read = edit_then_read
        with pytest.raises(NC.CountsRefused, match="changed during the counts read"):
            NC.count_block(**block["kw"])
    finally:
        NC._read = real


def _null_huc(block, idx=0, state=None):
    """Give one pinned site a null huc (and optionally a jurisdiction), returning kwargs with the new list sha."""
    lst = block["kw"]["list_path"]
    doc = json.loads(lst.read_text())
    doc["sites"][idx]["huc"] = None
    if state is not None:
        doc["sites"][idx]["state"] = state
    lst.write_text(json.dumps(doc))
    return {**block["kw"], "list_sha256": _sha(lst)}


def test_an_UNDECLARED_null_huc4_site_is_refused_before_the_ledger(block):
    """Lead ruling f04030821d9e: the predicate is about a CHANGE. With nothing declared, any null HUC4 refuses."""
    kw = _null_huc(block, state="British Columbia")
    with pytest.raises(NC.CountsRefused, match="declares 0"):
        NC.count_block(**kw)
    assert not kw["ledger"].exists(), "the authorised run was consumed by a refusal that should precede the ledger"


def test_a_DECLARED_null_huc4_site_is_permitted(block):
    """A null HUC4 is now an EXPECTED condition; refusing on it would block the route forever."""
    kw = _null_huc(block, state="British Columbia")
    sites = NC.pinned_sites(kw["list_path"], kw["list_sha256"])
    res = NC.check_huc4_assignable(sites, block["root"],
                                   declared={"n": 1, "state": "British Columbia"})
    assert res == {"n_without_huc4": 1, "declared_n": 1, "declared_state": "British Columbia",
                   "n_with_huc4": len(sites) - 1}


def test_a_null_huc4_site_in_the_WRONG_jurisdiction_is_refused(block):
    """A US site that LOST its HUC4 is a data defect, not an expected exclusion, even if the count matches."""
    kw = _null_huc(block, state="Ohio")
    sites = NC.pinned_sites(kw["list_path"], kw["list_sha256"])
    with pytest.raises(NC.CountsRefused, match="not in the declared jurisdiction"):
        NC.check_huc4_assignable(sites, block["root"], declared={"n": 1, "state": "British Columbia"})


def test_an_extra_null_huc4_site_beyond_the_declared_count_is_refused(block):
    """Declaring one does not licence two: the count must match exactly, in both directions."""
    kw = _null_huc(block, idx=0, state="British Columbia")
    kw = _null_huc({**block, "kw": kw}, idx=1, state="British Columbia")
    sites = NC.pinned_sites(kw["list_path"], kw["list_sha256"])
    with pytest.raises(NC.CountsRefused, match="the authorisation declares 1"):
        NC.check_huc4_assignable(sites, block["root"], declared={"n": 1, "state": "British Columbia"})


def test_a_declared_exclusion_that_has_gone_away_is_also_refused(block):
    """The predicate is symmetric: declaring 1 and finding 0 is a change too, and it is refused."""
    sites = NC.pinned_sites(block["kw"]["list_path"], block["kw"]["list_sha256"])
    with pytest.raises(NC.CountsRefused, match="declares 1"):
        NC.check_huc4_assignable(sites, block["root"], declared={"n": 1, "state": "British Columbia"})


# --------------------------------------------------- the REAL BLOCK'S SHAPE: fewer hourly files than pinned sites
@pytest.fixture
def short_block(block):
    """The shape the real block has and the `block` fixture never had: **fewer hourly files than pinned sites**.

    Review 4's finding under the finding. `block` always wrote ``n_files = len(SITES)`` for every tier, so 82 passing
    tests could not express a block with recorded absences, and the per-site loop's refusal on a missing file --
    which fires AFTER the ledger write -- was invisible to all of them. Here one of the three pinned sites has no
    hourly file and the manifest records 2, exactly as the real block records 665 for 729.
    """
    sites_dir = block["root"] / "hourly" / "sites"
    os.chmod(sites_dir, 0o700)
    os.chmod(sites_dir / "99000003.parquet", 0o600)
    (sites_dir / "99000003.parquet").unlink()
    os.chmod(sites_dir, 0o300)
    man = block["root"] / "manifest.json"
    m = json.loads(man.read_text())
    m["n_files"]["hourly"] = 2                     # BY RECORD, not by loss
    man.write_text(json.dumps(m))
    return block


def test_a_recorded_absence_is_skipped_and_the_run_completes(short_block):
    """The defect: the run used to pass its expectation check at 2, write the ledger line, then refuse at the
    absent site and return nothing -- spending the single authorised run on nothing."""
    r = NC.count_block(**short_block["kw"])
    assert r["n_hourly_files_expected"] == 2
    assert r["n_files_read"] == 2
    assert r["n_pinned_sites"] == 3
    assert not any(s == "99000003" for (s, _v) in r["per_site_var"]), "the absent site produced counts"
    assert {s for (s, _v) in r["per_site_var"]} == {"99000001", "99000002"}


def test_the_ledger_records_exactly_one_run_and_the_counts_came_back(short_block):
    """The run is spent, and this time it returns something for it."""
    NC.count_block(**short_block["kw"])
    lines = short_block["kw"]["ledger"].read_text().splitlines()
    assert len(lines) == 1
    with pytest.raises(NC.CountsRefused, match="already made under this authorisation"):
        NC.count_block(**short_block["kw"])


def test_a_file_missing_BEYOND_the_recorded_absences_is_still_refused(short_block):
    """The recorded absences pass; a genuine loss on top of them does not. The manifest says 2, one more goes."""
    sites_dir = short_block["root"] / "hourly" / "sites"
    os.chmod(sites_dir, 0o700)
    os.chmod(sites_dir / "99000002.parquet", 0o600)
    (sites_dir / "99000002.parquet").unlink()
    os.chmod(sites_dir, 0o300)
    with pytest.raises(NC.CountsRefused, match=r"found 1 hourly files for the 3 pinned sites, expected 2"):
        NC.count_block(**short_block["kw"])


def test_a_file_vanishing_between_the_snapshot_and_the_read_is_caught_by_the_live_backstop(short_block,
                                                                                           monkeypatch):
    """With recorded absences skipped, the end-of-run n_read check is LIVE: it is what catches a mid-run loss.
    This is the mutant M20 that survived as 'equivalent' in revisions 2-5; it is killable now."""
    real_stat, state = os.stat, {"phase": "pre"}
    real_snap = NC.snapshot

    def snap(r, s, **k):
        # The phase must flip BEFORE real_snap runs, or the second snapshot stats under "loop" and sees the file
        # hidden too -- which refuses at the snapshot instead of at the backstop this test is for.
        if state["phase"] == "loop":
            state["phase"] = "post"
        out = real_snap(r, s, **k)
        if state["phase"] == "pre":
            state["phase"] = "loop"
        return out

    def fake_stat(p, *a, **k):
        if state["phase"] == "loop" and str(p).endswith("hourly/sites/99000002.parquet"):
            raise FileNotFoundError(p)             # present to both snapshots, absent to the read loop
        return real_stat(p, *a, **k)
    monkeypatch.setattr(NC, "snapshot", snap)
    monkeypatch.setattr(os, "stat", fake_stat)
    with pytest.raises(NC.CountsRefused, match=r"read 1 hourly files but the sha-pinned site list expects 2"):
        NC.count_block(**short_block["kw"])


def test_the_huc4_preflight_ignores_a_site_with_no_hourly_file(block):
    """A site with no hourly file never reaches the counts, so its missing HUC4 cannot break grouping."""
    sites = NC.pinned_sites(block["kw"]["list_path"], block["kw"]["list_sha256"])
    sites["99000001"]["huc"] = None
    sites_dir = block["root"] / "hourly" / "sites"
    os.chmod(sites_dir, 0o700)
    os.chmod(sites_dir / "99000001.parquet", 0o600)
    (sites_dir / "99000001.parquet").unlink()
    os.chmod(sites_dir, 0o300)
    res = NC.check_huc4_assignable(sites, block["root"])
    assert res["n_without_huc4"] == 0 and res["n_with_huc4"] == len(sites)


def test_the_declaration_carries_no_site_id(block):
    """Identity is established by the declared jurisdiction, which the ruling discloses -- never by a site ID."""
    kw = _null_huc(block, state="British Columbia")
    sites = NC.pinned_sites(kw["list_path"], kw["list_sha256"])
    res = NC.check_huc4_assignable(sites, block["root"], declared={"n": 1, "state": "British Columbia"})
    text = json.dumps(res)
    assert not any(s in text for s in SITES), "a site ID appears in the pre-flight's own result"


def test_aggregate_excludes_a_null_huc4_site_from_Gs_population_without_raising(block):
    """The ruling: excluded from G's population, not crashing it. aggregate() used to raise TypeError here."""
    import importlib.util

    repo = Path(NC.__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("_d4", repo / "scripts" / "data" / "sonde_r4_newsite_counts.py")
    d = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(d)
    sites = NC.pinned_sites(block["kw"]["list_path"], block["kw"]["list_sha256"])
    sites["99000001"]["huc"] = None                                   # the inapplicable-HUC4 case
    per = {(s, v): {"window": True, "scorable72": 40, "scorable72_st": 40, "days_with_data": 400, "issue_days": 200}
           for s in sites for v in NC.VARS}
    agg = d.aggregate(per, sites, set(), set())                       # must NOT raise
    for v in NC.VARS:
        assert agg[v]["excluded_no_huc4"]["n"] == 1
        assert agg[v]["excluded_no_huc4"]["n_pinned"] == len(sites)
        assert agg[v]["primary"]["population_sites"] == len(sites) - 1
        assert agg[v]["primary"]["rows_ge30"]["sites"] == len(sites) - 1
        assert "structural" in agg[v]["excluded_no_huc4"]["disclosure"]


def test_m2_a_partial_block_is_refused(block):
    """The reviewer's PROBE3: 1 of 3 pinned hourly files present used to produce NO refusal and counts from a third
    of the block. A check that calibrates itself to what it found cannot detect that it found too little."""
    sites_dir = block["root"] / "hourly" / "sites"
    os.chmod(sites_dir, 0o700)
    for s in ("99000002", "99000003"):
        os.chmod(sites_dir / f"{s}.parquet", 0o600)
        (sites_dir / f"{s}.parquet").unlink()
    os.chmod(sites_dir, 0o300)
    # C2 (review 2): the matcher names the ONE mechanism this test is for -- the snapshot's count comparison against
    # expected_hourly(), which runs before the loop. The alternation it used to carry ("expected 3|has no hourly
    # file") let either guard satisfy the other's test, so mutant N3 -- restoring the original self-referential
    # expected count -- survived all 55 tests. Two guards that mask each other are pinned by neither.
    with pytest.raises(NC.CountsRefused, match=r"found 1 hourly files for the 3 pinned sites, expected 3"):
        NC.count_block(**block["kw"])


@pytest.mark.parametrize("present", [0, 1, 2])
def test_m2_every_shortfall_is_refused_not_only_zero(block, present):
    sites_dir = block["root"] / "hourly" / "sites"
    os.chmod(sites_dir, 0o700)
    for s in list(SITES)[present:]:
        os.chmod(sites_dir / f"{s}.parquet", 0o600)
        (sites_dir / f"{s}.parquet").unlink()
    os.chmod(sites_dir, 0o300)
    with pytest.raises(NC.CountsRefused):
        NC.count_block(**block["kw"])


def test_m2_snapshot_refuses_when_no_expectation_is_supplied(block):
    """The expected count may not be omitted: an optional floor is how the self-referential version slipped in."""
    sites = NC.pinned_sites(block["kw"]["list_path"], block["kw"]["list_sha256"])
    with pytest.raises(NC.CountsRefused, match="requires expect_hourly"):
        NC.snapshot(block["root"], sites)


def test_m3_a_path_bearing_read_error_never_reaches_the_caller(block, monkeypatch):
    """pyarrow 26 puts the FILE PATH -- hence the site ID -- in its unopenable-file message, and TrainingRun appends
    exception text and a traceback tail to the git-tracked TRAINING_LOG.md."""
    import pyarrow as pa

    bad = "99000002"

    def boom(path, **k):
        raise pa.ArrowInvalid(f"Could not open Parquet input source '{path}': Parquet magic bytes not found")
    monkeypatch.setattr(NC.pq if hasattr(NC, "pq") else __import__("pyarrow.parquet", fromlist=["x"]),
                        "read_table", boom)
    with pytest.raises(NC.CountsRefused) as ei:
        NC.count_block(**block["kw"])
    text = str(ei.value) + "".join(str(a) for a in ei.value.args)
    for s in SITES:
        assert s not in text, f"site ID {s} leaked into the refusal text"
    assert bad not in text
    assert ei.value.__cause__ is None and ei.value.__suppress_context__, "the pyarrow original is still chained"


def test_m3_the_probe_itself_would_have_caught_a_leak(block):
    """Guard on the guard: the assertion above is only meaningful if a site ID in the text would fail it."""
    leaky = NC.CountsRefused(f"Could not open '/x/{list(SITES)[0]}.parquet'")
    assert any(s in str(leaky) for s in SITES)


def test_m3_a_missing_file_is_named_by_index_only(block):
    sites_dir = block["root"] / "hourly" / "sites"
    os.chmod(sites_dir, 0o700)
    os.chmod(sites_dir / "99000002.parquet", 0o600)
    (sites_dir / "99000002.parquet").unlink()
    os.chmod(sites_dir, 0o300)
    with pytest.raises(NC.CountsRefused) as ei:
        NC.count_block(**block["kw"])
    assert not any(s in str(ei.value) for s in SITES)


def test_m4_a_non_absence_KeyError_is_not_swallowed(block, monkeypatch):
    """The reviewer's PROBE2: isinstance(e, KeyError) short-circuited the name test, so ANY KeyError inside
    read_table became 'variable absent' -- a zero manufactured from a failure. KeyError is no longer caught."""
    import pyarrow.parquet as pq

    def boom(path, **k):
        raise KeyError("filesystem handler registry lookup failed")
    monkeypatch.setattr(pq, "read_table", boom)
    with pytest.raises(NC.CountsRefused) as ei:
        NC.count_block(**block["kw"])
    assert "KeyError" in str(ei.value)                  # refused as a failure, never as an absence
    assert not any(s in str(ei.value) for s in SITES)


def test_m4_keyerror_is_not_in_the_except_tuple():
    """Checked against the CODE, not the prose: the module's comments quote the removed arm on purpose, and a text
    search over the whole file would be satisfied by a comment and defeated by one."""
    tree = ast.parse(Path(NC.__file__).read_text())
    caught = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is not None:
            names = node.type.elts if isinstance(node.type, ast.Tuple) else [node.type]
            caught += [ast.unparse(n) for n in names]
    assert "KeyError" not in caught, f"KeyError is still caught somewhere: {caught}"
    assert any("ArrowInvalid" in c for c in caught), "the ArrowInvalid handler is gone entirely"
    # and no isinstance(..., KeyError) survives in executable code
    calls = [ast.unparse(n) for n in ast.walk(tree)
             if isinstance(n, ast.Call) and ast.unparse(n.func) == "isinstance"]
    assert not any("KeyError" in c for c in calls), calls


def test_m4_a_genuine_missing_column_is_still_recognised_as_absence(block):
    """The arm that must keep working: do_mgl is absent from site 99000002's file by construction."""
    r = NC.count_block(**block["kw"])
    assert ("99000002", "do_mgl") not in r["per_site_var"]
    assert ("99000002", "temp_c") in r["per_site_var"]


def test_m1_the_authorisation_must_pin_the_module_too(block):
    """The driver's sha alone left the module that does all the work verified by nothing."""
    auth = block["kw"]["auth_path"]
    os.chmod(auth, 0o600)
    a = json.loads(auth.read_text())
    a.pop("module_sha256")
    auth.write_text(json.dumps(a))
    os.chmod(auth, 0o444)
    with pytest.raises(NC.CountsRefused, match="module_sha256"):
        NC.count_block(**block["kw"])


def test_m1_a_changed_module_sha_is_refused(block):
    auth = block["kw"]["auth_path"]
    os.chmod(auth, 0o600)
    a = json.loads(auth.read_text())
    a["module_sha256"] = "0" * 64
    auth.write_text(json.dumps(a))
    os.chmod(auth, 0o444)
    with pytest.raises(NC.CountsRefused, match="module_sha256"):
        NC.count_block(**block["kw"])


def test_m1_the_driver_checks_the_code_pin_at_run_time():
    """Four other round-4 scripts call into pins; this driver did not import it at all."""
    src = (Path(NC.__file__).resolve().parents[2] / "scripts" / "data" / "sonde_r4_newsite_counts.py").read_text()
    assert "from sentinel.models.sonde_r4 import pins" in src
    assert "pins.verify_entry(must_pin=PINNED_FILES)" in src
    assert "sentinel/data/newsite_counts.py" in src          # the module is named in must_pin


def test_m5_the_tiers_file_sha_is_the_full_sha_and_matches_disk():
    """tiers_v2 defines the 644/598 populations whose HUC4 units are G; it was bound by nothing."""
    import importlib.util

    repo = Path(NC.__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("_d", repo / "scripts" / "data" / "sonde_r4_newsite_counts.py")
    d = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(d)
    assert len(d.TIERS_V2_SHA) == 64
    assert NC._sha(d.TIERS_V2) == d.TIERS_V2_SHA
    tiers = json.loads(d.TIERS_V2.read_text())
    assert len(set(tiers["hard"])) == 85                      # 729 - 85 = 644 primary


def test_m5_a_changed_tiers_file_is_refused(tmp_path):
    """Kills mutant N11, which SURVIVED the 31-mutant revision-2 run: the M5 assertion existed but no test ever
    executed it. An assertion that is never run is the shape of the defects this guard exists to prevent."""
    import importlib.util

    repo = Path(NC.__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("_d3", repo / "scripts" / "data" / "sonde_r4_newsite_counts.py")
    d = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(d)
    tampered = tmp_path / "tiers.json"
    tampered.write_text(json.dumps({"hard": [], "legacy": []}))
    with pytest.raises(SystemExit, match="refused"):
        d.check_tiers_sha(tampered)
    # and the real file passes, so the test is not merely asserting that everything fails
    assert d.check_tiers_sha() == d.TIERS_V2_SHA


def test_i10_a_hostile_site_key_cannot_reach_chmod_or_stat(block):
    sites = {"../../etc/passwd": {"tz": "EST", "huc": "0" * 12}}
    for fn in (NC.snapshot, NC.relock_stragglers):
        with pytest.raises(NC.CountsRefused, match="not in the pinned new-site list"):
            fn(block["root"], sites) if fn is NC.relock_stragglers else fn(block["root"], sites, expect_hourly=1)


# ----------------------------------------------------------------------- B1/B2, review 2 (row 4ea9148ea92c)
@pytest.mark.parametrize("tier", ["hourly", "dv", "daily_iv"])
def test_b1_a_sweep_over_an_unstattable_tier_leaks_no_path(block, tier):
    """B1, with the reviewer's real OS trigger and NO monkeypatching: a `sites/` directory at 0200 has no
    owner-execute bit, which by-name os.stat needs, so every os.stat under it raises PermissionError WITH THE PATH.
    relock_stragglers() and both snapshot() calls sweep 3 tiers x the pinned sites -- 2,187 paths each against the
    729 inside the per-site wrapper -- and caught only FileNotFoundError."""
    d = block["root"] / tier / "sites"
    os.chmod(d, 0o200)
    try:
        with pytest.raises(NC.CountsRefused) as ei:
            NC.count_block(**block["kw"])
        text = str(ei.value)
        assert not any(s in text for s in SITES), f"a site ID leaked: {text}"
        assert ".parquet" not in text and "/sites/" not in text, f"a path leaked: {text}"
    finally:
        os.chmod(d, 0o300)


def test_b1_the_0200_trigger_really_does_produce_a_path_bearing_oserror(block):
    """Guard on the guard: without it the three tests above could pass because nothing raised at all."""
    d = block["root"] / "hourly" / "sites"
    os.chmod(d, 0o200)
    try:
        with pytest.raises(OSError) as ei:
            os.stat(d / "99000001.parquet")
        assert not isinstance(ei.value, FileNotFoundError), "the trigger must not be FileNotFoundError"
        assert "99000001" in str(ei.value), "the raw OSError does not carry the site ID; the test proves nothing"
    finally:
        os.chmod(d, 0o300)


def test_b1_the_two_pre_ledger_sweeps_leak_nothing_and_write_no_ledger_line(block):
    """relock_stragglers and the first snapshot run BEFORE the ledger write, so a leak there would not even consume
    an authorised run or leave a ledger line to find it by."""
    ledger = block["kw"]["ledger"]
    d = block["root"] / "hourly" / "sites"
    os.chmod(d, 0o200)
    try:
        with pytest.raises(NC.CountsRefused) as ei:
            NC.count_block(**block["kw"])
        assert not any(s in str(ei.value) for s in SITES)
    finally:
        os.chmod(d, 0o300)
    assert not ledger.exists() or ledger.read_text().strip() == ""


def test_b1_keyboard_interrupt_is_not_converted_into_a_refusal(block, monkeypatch):
    """m4: an operator action must not be reported as a guard refusal. KeyboardInterrupt carries no path."""
    monkeypatch.setattr(NC, "_read", lambda p, cols: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        NC.count_block(**block["kw"])


def _training_log_note(tmp_path, monkeypatch, exc):
    """Run a TrainingRun that fails with `exc` and return what landed in the (redirected) tracked log."""
    from sentinel.core import runlog

    md, jl = tmp_path / "TL.md", tmp_path / "tr.jsonl"
    monkeypatch.setattr(runlog, "TRAINING_LOG_MD", md, raising=False)
    monkeypatch.setattr(runlog, "TRAINING_LOG_JSONL", jl, raising=False)
    with contextlib.suppress(type(exc)):
        with runlog.TrainingRun("M1-sonde", "sonde_r4/newsite_counts_b2_probe"):
            raise exc
    return (md.read_text() if md.exists() else "") + (jl.read_text() if jl.exists() else "")


def test_b2_a_refusal_reaches_the_tracked_log_with_no_index_and_no_path(tmp_path, monkeypatch):
    """B2 (lead ruling): the driver catches CountsRefused and lets only the condition persist. The index stays in
    the in-process message and goes to stderr, which is not tracked."""
    import importlib.util

    repo = Path(NC.__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("_d2", repo / "scripts" / "data" / "sonde_r4_newsite_counts.py")
    d = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(d)
    text = _training_log_note(tmp_path, monkeypatch, SystemExit(d.REFUSAL_NOTE))
    assert "pinned site" not in text and ".parquet" not in text and "/sites/" not in text
    assert not re.search(r"\bsite \d+ of \d+\b", text), text
    assert "REFUSED" in text or "refused" in text          # the condition is still recorded
    assert "4ea9148ea92c" in text                          # and traceable to the ruling


def test_b2_the_probe_would_catch_an_index_that_did_persist(tmp_path, monkeypatch):
    """Positive control: the assertions above are only meaningful if an index-bearing note would fail them."""
    leaky = NC.CountsRefused("PermissionError while reading pinned site 7 of 729; the run is refused")
    text = _training_log_note(tmp_path, monkeypatch, leaky)
    assert "pinned site 7 of 729" in text, "the probe cannot see what TrainingRun persists; it proves nothing"
    assert re.search(r"\bsite \d+ of \d+\b", text)


def test_b2_the_driver_catches_countsrefused_at_its_boundary():
    src = (Path(NC.__file__).resolve().parents[2] / "scripts" / "data" / "sonde_r4_newsite_counts.py").read_text()
    assert "except NC.CountsRefused as e:" in src
    assert "raise SystemExit(REFUSAL_NOTE) from None" in src
    assert "file=sys.stderr" in src
    tree = ast.parse(src)
    note = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
            and any(getattr(t, "id", "") == "REFUSAL_NOTE" for t in n.targets)]
    assert note, "REFUSAL_NOTE is not defined"
    assert not re.search(r"\{.*idx.*\}|pinned site", ast.unparse(note[0])), "REFUSAL_NOTE carries an index"


def test_m9_the_fixture_teardown_can_see_inside_a_0300_directory(tmp_path):
    """m9: os.walk cannot descend a 0300 directory, so the old teardown left 000 files and an undeletable tree."""
    d = tmp_path / "sites"
    d.mkdir()
    (d / "a.parquet").write_text("x")
    os.chmod(d / "a.parquet", 0o000)
    os.chmod(d, 0o300)
    seen = []
    os.chmod(tmp_path, 0o700)
    for dp, dn, fn in os.walk(tmp_path, topdown=True):
        for sub in dn:
            os.chmod(os.path.join(dp, sub), 0o700)
        for f in fn:
            os.chmod(os.path.join(dp, f), 0o600)
            seen.append(f)
    assert seen == ["a.parquet"], "the teardown still cannot see inside a 0300 directory"
