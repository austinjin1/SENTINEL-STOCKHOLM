# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Key-level rules of the dev_v5m builder (scripts/data/orbitv2_build_dev_v5m.py) under the arch-v2 lead rulings:
C-2 (no switches), C-1 (M7 keys list first), R-8 / R-21 (join sites from keys), R-9 (AquaCorr unit check), R-25.

Synthetic key tables only; one test reads AquaCorr's metadata (schema names and the metadata json, no row). No value
column, no chip and nothing under the runs root is read or written."""

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sentinel.models.orbit_v2 import devm as DM
from sentinel.models.orbit_v2 import m7keys as M7
from sentinel.models.orbit_v2 import targets as T

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "data" / "orbitv2_build_dev_v5m.py"
M = 1.0 / 111_195.0                      # one metre of latitude, in degrees


@pytest.fixture(scope="module")
def B():
    spec = importlib.util.spec_from_file_location("orbitv2_build_dev_v5m", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.log = lambda *a: None
    return mod


# ------------------------------------------------------------------------------------ C-2, C-1, R-25
def test_the_two_switches_do_not_exist(B, capsys):
    src = SCRIPT.read_text()
    for gone in ("--context-same-role", "--join-same-waterbody", "context_same_role", "join_same_waterbody",
                 "same_role=", "same_waterbody="):
        assert gone not in src
    for argv in (["--mode", "keys", "--context-same-role"], ["--mode", "keys", "--join-same-waterbody"],
                 ["--mode", "keys", "--stores", "naip_teacher"]):
        with pytest.raises(SystemExit) as e:
            B.main(argv)
        assert e.value.code == 2                         # argparse: unrecognised argument
    capsys.readouterr()
    assert B.MIN_FREE_GB_AFTER == 60.0 and B.MAX_ARTEFACT_GB == 10.0
    assert B.DM.CONTEXT_STORES == ("aquacorr", "wqp")


def test_builder_refuses_before_any_read_when_the_m7_list_differs(B, tmp_path, monkeypatch):
    p = tmp_path / "keys.csv"
    p.write_text(",".join(M7.COLUMNS) + "\n")

    def never(*a, **k):
        raise AssertionError("the builder read something before checking the M7 keys list")

    monkeypatch.setattr(M7, "LIST_PATH", p)
    for name in ("load_dev", "_index"):
        monkeypatch.setattr(B.D, name, never)
    monkeypatch.setattr(B, "aquacorr_protected_keys", never)
    monkeypatch.setattr(B, "added_rows", never)
    for mode in ("keys", "build"):
        with pytest.raises(M7.M7ListError, match="differs from the ruled"):
            B.main(["--mode", mode, "--out", str(tmp_path / "out")])
    monkeypatch.setattr(M7, "LIST_PATH", tmp_path / "absent.csv")
    with pytest.raises(M7.M7ListError, match="does not exist"):
        B.main(["--mode", "keys"])
    assert not (tmp_path / "out").exists()


# ------------------------------------------------------------------- L-01: the value-reading build gate (rulings 02)

def _gate_row(hashes, *, lead=True, rid="g1"):
    return {"id": rid, "workstream": "M2-orbit", "experiment": "orbit_arch_v2/dev_v5m_build_gate",
            "metric": "review_pass", "extra": {"written_by": "lead" if lead else "m2", "reviewed_sha256": hashes}}


def _build_row(rid="b1", out="/somewhere/else"):
    return {"id": rid, "experiment": "orbit_arch_v2/dev_v5m_build", "metric": "value_reading_build",
            "extra": {"out": out}}


def test_the_gate_names_the_six_reviewed_files_as_they_are_on_disk(B):
    h = B.reviewed_hashes()
    assert set(h) == set(B.REVIEWED_FILES) and len(h) == 6
    for f, v in h.items():
        assert v == hashlib.sha256((Path(__file__).resolve().parents[1] / f).read_bytes()).hexdigest()
    assert B.GATE_EXPERIMENT == "orbit_arch_v2/dev_v5m_build_gate" and B.WORKSTREAM == "M2-orbit"


def test_a_value_reading_build_is_refused_without_the_lead_gate_row(B):
    h = B.reviewed_hashes()
    for registry in ([], [_gate_row(h, lead=False)], [{"id": "x", "experiment": B.GATE_EXPERIMENT, "extra": {}}]):
        with pytest.raises(SystemExit, match="no lead gate row"):
            B.require_build_gate(h, registry=registry)
    assert B.require_build_gate(h, registry=[_gate_row(h)])["id"] == "g1"
    changed = {**h, B.REVIEWED_FILES[2]: "0" * 64}
    short = {k: v for k, v in list(h.items())[:5]}
    for registry in ([_gate_row(changed)], [_gate_row(short)], [_gate_row({})]):
        with pytest.raises(SystemExit, match="does not pin the files on disk"):
            B.require_build_gate(h, registry=registry)
    assert B.require_build_gate(h, registry=[_gate_row(changed, rid="old"), _gate_row(h, rid="new")])["id"] == "new"


def test_once_means_once_in_total_whatever_the_output_folder(B):
    h = B.reviewed_hashes()
    for done in (_build_row(), _build_row(rid="b2", out=str(B.DM.cache_dir()))):
        with pytest.raises(SystemExit, match="once means once in total"):
            B.require_build_gate(h, registry=[_gate_row(h), done])


def test_the_build_row_carries_the_gate_the_hashes_and_the_builds_spent(B, monkeypatch, tmp_path):
    """O-3: this body used to share a name with the ordering test below and was never collected. O-5: the row
    carries `builds_spent`, the figure G-07 names, not only `builds_spent_before`."""
    rows = []
    monkeypatch.setattr(B.REG, "log_result", lambda **k: rows.append(k) or {"id": "b9", **k})
    a = type("A", (), {"mode": "build", "base_version": "dev_v5", "no_added": False, "limit": 0, "sets": ""})()
    out = B.register_value_reading_build({"id": "g1", "_builds_spent": 1}, {"f": "0" * 64}, tmp_path / "c", a)
    assert out["id"] == "b9" and len(rows) == 1
    r = rows[0]
    assert r["workstream"] == "M2-orbit" and r["experiment"] == B.BUILD_EXPERIMENT and r["metric"] == B.BUILD_METRIC
    assert r["extra"]["gate_row"] == "g1" and r["extra"]["reviewed_sha256"] == {"f": "0" * 64}
    assert r["extra"]["out"] == str(tmp_path / "c") and "before the first value read" in r["notes"]
    assert (r["extra"]["builds_spent"], r["extra"]["builds_spent_before"]) == (2, 1)       # this build included
    assert r["extra"]["max_builds"] == B.MAX_BUILDS == 3
    assert r["extra"]["rulings"][-1].endswith("orbit_arch_v2_gate_lead_rulings.md")        # O-4: the file that exists
    assert (REPO / r["extra"]["rulings"][-1]).is_file() and all((REPO / f).is_file() for f in r["extra"]["rulings"])


def test_main_refuses_the_build_before_it_reads_anything(B, tmp_path, monkeypatch):
    def never(*a, **k):
        raise AssertionError("the builder read something before the gate")

    monkeypatch.setattr(B.M7, "load_list", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(B.D, "load_dev", never)
    monkeypatch.setattr(B.D, "_index", never)
    monkeypatch.setattr(B, "aquacorr_protected_keys", never)
    monkeypatch.setattr(B.REG, "read_registry", lambda *a, **k: [])
    monkeypatch.setattr(B.REG, "log_result", never)
    with pytest.raises(SystemExit, match="no lead gate row"):
        B.main(["--mode", "build", "--out", str(tmp_path / "c")])
    with pytest.raises(SystemExit, match="--no-added"):                      # L-04: not a value-reading build
        B.main(["--mode", "build", "--no-added", "--out", str(tmp_path / "c2")])
    monkeypatch.setattr(B.REG, "read_registry", lambda *a, **k: [_gate_row(B.reviewed_hashes()), _build_row()])
    with pytest.raises(SystemExit, match="once means once in total"):
        B.main(["--mode", "build", "--out", str(tmp_path / "c3")])
    with pytest.raises(AssertionError, match="before the gate"):             # a keys run is released
        B.main(["--mode", "keys"])
    for d in ("c", "c2", "c3"):
        assert not (tmp_path / d).exists()


# ---------------------------------------------------- lead rulings 03: G-01, G-02, G-04 to G-07 (gate review fixes)

def _retry_row(failed, rid="t1", lead=True):
    return {"id": rid, "experiment": "orbit_arch_v2/dev_v5m_build_retry", "metric": "retry_released",
            "extra": {"written_by": "lead" if lead else "m2", "failed_build_row": failed}}


def test_a_build_row_is_released_only_by_a_lead_retry_row_that_names_it(B):
    """G-07: a build row is never deleted; only a lead retry row releases it, the gate row cites it, and at most
    three builds are ever spent."""
    h = B.reviewed_hashes()
    g, b1 = _gate_row(h), _build_row(rid="b1")
    with pytest.raises(SystemExit, match=r"build rows \['b1'\] are registered and not released"):
        B.require_build_gate(h, registry=[g, b1])
    with pytest.raises(SystemExit, match="not released"):                       # a retry nobody signed
        B.require_build_gate(h, registry=[g, b1, _retry_row("b1", lead=False)])
    with pytest.raises(SystemExit, match="does not cite the released build rows"):   # released but not cited
        B.require_build_gate(h, registry=[g, b1, _retry_row("b1")])
    g2 = {**g, "id": "g2", "extra": {**g["extra"], "releases_build_rows": ["b1"]}}
    row = B.require_build_gate(h, registry=[g, b1, _retry_row("b1"), g2])
    assert row["id"] == "g2" and row["_builds_spent"] == 1
    spent = [_build_row(rid=f"b{i}") for i in (1, 2, 3)]
    g3 = {**g, "id": "g3", "extra": {**g["extra"], "releases_build_rows": ["b1", "b2", "b3"]}}
    retries = [_retry_row(f"b{i}", rid=f"t{i}") for i in (1, 2, 3)]
    with pytest.raises(SystemExit, match="dev_v5m route for this round has ended"):
        B.require_build_gate(h, registry=[g, *spent, *retries, g3])
    assert B.MAX_BUILDS == 3 and B.RETRY_EXPERIMENT == "orbit_arch_v2/dev_v5m_build_retry"


def _worker(tmp_path):
    w = tmp_path / "claim_worker.py"
    w.write_text(
        "import importlib.util, sys\n"
        "from pathlib import Path\n"
        f"spec = importlib.util.spec_from_file_location('b', {str(SCRIPT)!r})\n"
        "B = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(B)\n"
        "B.log = lambda *a: None\n"
        "class A:\n"
        "    mode, base_version, no_added, limit, sets = 'build', 'dev_v5', False, 0, ''\n"
        "try:\n"
        "    g, h, row = B.claim_value_reading_build(Path(sys.argv[2]), A(), registry_path=sys.argv[1])\n"
        "    print('OK', row['id'])\n"
        "except SystemExit as e:\n"
        "    print('REFUSED', str(e).replace(chr(10), ' ')[:200])\n")
    return w


def test_the_claim_waits_for_the_lock_and_then_sees_the_row_written_under_it(B, tmp_path):
    """M13: the critical section without a race. A holder takes the lock, appends a build row and releases; the
    claim cannot enter meanwhile and, once it does, refuses because the row is there."""
    import threading
    import time

    reg = tmp_path / "registry.jsonl"
    reg.write_text(json.dumps(_gate_row(B.reviewed_hashes())) + "\n")
    assert B.build_lock_path(reg) == reg.with_name(B.BUILD_LOCK)          # O-2: beside the registry it protects
    entered = threading.Event()
    release = threading.Event()

    def holder():
        with B.build_lock(reg):
            with open(reg, "a") as fh:
                fh.write(json.dumps(_build_row(rid="held")) + "\n")
            entered.set()
            release.wait(10)
    t = threading.Thread(target=holder)
    t.start()
    assert entered.wait(10)
    a = type("A", (), {"mode": "build", "base_version": "dev_v5", "no_added": False, "limit": 0, "sets": ""})()
    done = []

    def claim():
        try:
            B.claim_value_reading_build(tmp_path / "out", a, registry_path=reg)
            done.append("claimed")
        except SystemExit as e:
            done.append(str(e))
    c = threading.Thread(target=claim)
    c.start()
    time.sleep(0.5)
    assert not done, "the claim entered the section while the lock was held"
    release.set()
    t.join(10)
    c.join(10)
    assert len(done) == 1 and "not released" in done[0]                   # it saw the row appended under the lock
    assert sum(json.loads(ln).get("experiment") == B.BUILD_EXPERIMENT for ln in reg.read_text().splitlines()) == 1


def test_two_concurrent_processes_leave_exactly_one_build_row(B, tmp_path):
    """G-04: the gate check and the build row are one exclusive section."""
    import subprocess

    reg = tmp_path / "registry.jsonl"
    reg.write_text(json.dumps(_gate_row(B.reviewed_hashes())) + "\n")
    w = _worker(tmp_path)
    env = {**os.environ, "SENTINEL_RUNS": str(tmp_path / "runs"), "OMP_NUM_THREADS": "1"}
    env2 = {**env, "SENTINEL_RUNS": str(tmp_path / "other_runs")}         # O-2: a moved RUNS_ROOT must not move it
    procs = [subprocess.Popen([sys.executable, "-B", str(w), str(reg), str(tmp_path / f"out{i}")],
                              stdout=subprocess.PIPE, text=True, env=(env, env2)[i], cwd=str(REPO))
             for i in (0, 1)]
    outs = [p.communicate()[0].strip() for p in procs]
    rows = [json.loads(line) for line in reg.read_text().splitlines()]
    builds = [r for r in rows if r.get("experiment") == B.BUILD_EXPERIMENT]
    assert len(builds) == 1, outs
    assert sum(o.startswith("OK") for o in outs) == 1 and sum("REFUSED" in o for o in outs) == 1
    assert "not released" in [o for o in outs if "REFUSED" in o][0]
    assert reg.with_name(B.BUILD_LOCK).exists()                           # the lock sat beside the registry
    assert not (tmp_path / "runs" / "orbit" / B.BUILD_LOCK).exists()


# ------------------------------------------------------------- main() to the first value read (G-01, G-05, G-06)

def _base_table(n=40):
    r = np.random.default_rng(0)
    day = pd.to_datetime("2019-06-01") + pd.to_timedelta(np.arange(n) % 7, unit="D")
    df = pd.DataFrame({
        "row_id": [f"r{i}" for i in range(n)], "source": "wqp", "row_src_id": [f"p{i}" for i in range(n)],
        "chip_store": "wqp", "chip_id": [f"c{i}" for i in range(n)], "site_id": [f"S{i % 5}" for i in range(n)],
        "date": day, "sensing_time_utc": day.strftime("%Y-%m-%dT10:00:00Z"),
        "item_id": [f"S2A_T10SEG_{i % 3}" for i in range(n)], "lat": 50 + 0.01 * np.arange(n), "lon": 10.0,
        "waterbody": [f"L{i % 4}" for i in range(n)], "in_lake": True, "block": [f"b{i % 4}" for i in range(n)],
        "role": np.where(np.arange(n) % 5 == 0, "val", "train"), "tblock": "train", "buffer_excluded": False,
        "protected": False, "turbidity_fnu": np.nan})
    for t in ("chla", "tss", "turbidity", "secchi"):
        df[t] = r.uniform(1, 10, n)
    return df


@pytest.fixture
def harness(B, tmp_path, monkeypatch):
    """main() with every read, write and fit replaced: the flow and its order are real, the data are not."""
    runs = tmp_path / "runs"
    (runs / "orbit" / "cache" / "dev_v5").mkdir(parents=True)
    (runs / "orbit" / "cache" / "dev_v5" / "table.parquet").write_bytes(b"x" * 1000)
    monkeypatch.setattr(B.paths, "RUNS_ROOT", runs)
    monkeypatch.setattr(B.paths, "REGISTRY_PATH", tmp_path / "registry.jsonl")   # RN-03: never the real registry,
    monkeypatch.setattr(B.REG.paths, "REGISTRY_PATH", tmp_path / "registry.jsonl")   # and never its build lock
    base = _base_table()
    prot = pd.DataFrame({"source": "wqp", "row_id": [f"pr{i}" for i in range(120)],
                         "row_src_id": [f"pp{i}" for i in range(120)], "chip_store": "wqp",
                         "chip_id": [f"pc{i}" for i in range(120)], "site_id": [f"P{i}" for i in range(120)],
                         "date": pd.to_datetime("2019-06-01"), "sensing_time_utc": "2019-06-01T10:00:00Z",
                         "item_id": [f"S2A_T10SEG_{i % 3}" for i in range(120)],       # shared scenes on purpose
                         "waterbody": "LP", "in_lake": True, "block": "pb", "role": "test", "tblock": "train",
                         "buffer_excluded": False, "protected": True})
    cand = pd.DataFrame({"chip_id": ["wqp:k0", "wqp:k1"], "store": "wqp", "store_chip_id": ["k0", "k1"],
                         "shard": "s0.npz", "protected": False, "qc_ok": True, "waterbody": "L0",
                         "in_lake": True, "block": "b0",
                         "role": "train", "tblock": "train", "buffer_excluded": False,
                         "date": pd.to_datetime("2019-06-01"), "aot": 0.1, "platform": "S2A", "lon": 10.0,
                         "lat": 50.0})
    calls = []
    new_cols = {c: np.nan for c in B.DM.new_cols()}
    monkeypatch.setattr(B.M7, "load_list", lambda *a, **k: pd.DataFrame({"m2_waterbody": []}))
    monkeypatch.setattr(B, "c1_key_counts", lambda *a, **k: {"matched_and_removed": 0, "before": {"all": {}}})
    monkeypatch.setattr(B, "aquacorr_unit_check", lambda: {t: {"unit_stated": False} for t in B.AQUACORR_UNIT_TARGETS})
    monkeypatch.setattr(B.D, "load_dev", lambda v, **k: (base.copy(), {"refl": np.zeros((len(base), 8, 12))},
                                                         {"n_rows_final": len(base)}))
    monkeypatch.setattr(B, "aquacorr_protected_keys", lambda: prot.copy())
    monkeypatch.setattr(B, "added_rows",         # an added row carries no target column, as added_rows builds it
                        lambda b, sets=None: (b.iloc[:0].drop(columns=["turbidity_fnu"]), prot.copy(), {"n": 0}))
    monkeypatch.setattr(B, "join_sites", lambda rows, **k: (np.zeros(len(rows), int),
                                                            pd.DataFrame({"site_id": ["S0"]}), {"n": 1}))

    def join_targets(rows, site, sites, mode):
        calls.append("join_targets")
        return pd.DataFrame({**{c: np.full(len(rows), v) for c, v in new_cols.items()}}), {"mode": mode}
    monkeypatch.setattr(B, "join_targets", join_targets)
    monkeypatch.setattr(B.DM, "store_candidates", lambda **k: cand.copy())
    monkeypatch.setattr(B.CX, "build_pin", lambda *a, **k: (pd.DataFrame({"store": ["wqp"], "store_chip_id": ["k0"],
                                                                         "shard": ["s0.npz"]}),
                                                            {"n_chips": {"wqp": 1}, "n_shards": 1,
                                                             "chips_sha256": None, "shard_sha256": {},
                                                             "withheld_protected_chip_ids": {"n": 0}}))
    monkeypatch.setattr(B.CX, "write_pin", lambda d, chips, rec=None, **k: {**rec, "chips_sha256": "s"})
    monkeypatch.setattr(B.CX, "apply_pin", lambda c, chips: (c, {"n_in_pin": len(c)}))
    monkeypatch.setattr(B.CX, "dev_allow_list", lambda c: c["chip_id"].tolist())
    monkeypatch.setattr(B.CX, "select", lambda rctx, c: (np.zeros((len(rctx), B.CX.K), int) - 1,
                                                         np.full((len(rctx), B.CX.K), np.nan), {"n": 0}))
    monkeypatch.setattr(B.CX, "check_pinned_shards", lambda *a, **k: 1)
    monkeypatch.setattr(B, "row_features", lambda rows, pix, workers: {k: np.zeros(len(rows)) for k in B.DM.ROW_ARRAYS})
    monkeypatch.setattr(B, "context_arrays", lambda cmeta, workers: {k: np.zeros((len(cmeta), 2)) for k in B.DM.CONTEXT_ARRAYS})
    monkeypatch.setattr(B, "check_no_protected_ids", lambda *a, **k: None)
    audits = []

    def write(out, rows, pix, feats, info, **k):
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "table.parquet").write_bytes(b"y" * 2000)
        (Path(out) / B.DM.INFO).write_text(json.dumps(info, default=str))
        return {"counts": {"n": len(rows)}, "sha256": {}}
    monkeypatch.setattr(B.DM, "write", write)
    monkeypatch.setattr(B.DM, "audit_artefacts", lambda d, rows, chips, **kw: audits.append(kw) or {"files": 1})
    monkeypatch.setattr(B.DM, "load", lambda *a, **k: None)
    monkeypatch.setattr(B.shutil, "disk_usage", lambda p: type("U", (), {"free": 500e9})())
    rows = []
    monkeypatch.setattr(B.REG, "read_registry", lambda *a, **k: list(rows))
    monkeypatch.setattr(B.REG, "log_result", lambda **kw: rows.append({"id": "bnew", **kw}) or {"id": "bnew", **kw})

    def register(gate, hashes, out, a, registry_path=None):
        calls.append("register")
        return B.REG.log_result(workstream="M2-orbit", experiment=B.BUILD_EXPERIMENT, metric=B.BUILD_METRIC,
                                model="m", value=1.0, split="s")
    monkeypatch.setattr(B, "register_value_reading_build", register)
    rows.append(_gate_row(B.reviewed_hashes()))
    prod = REPO / "results" / B.BUILD_LOCK
    before = (prod.exists(), prod.stat().st_mtime_ns if prod.exists() else None)
    return SimpleNamespace(out=tmp_path / "cache", calls=calls, audits=audits, base=base, prot=prot, runs=runs,
                           prod_lock=prod, prod_lock_before=before, registry=tmp_path / "registry.jsonl")


def test_the_build_row_is_registered_before_the_first_value_is_read(B, harness):
    """G-05: the order is asserted from the recorded calls, not from the source text."""
    B.main(["--mode", "build", "--out", str(harness.out), "--workers", "1"])
    prod, before = harness.prod_lock, harness.prod_lock_before       # RN-03: a test never creates or touches the
    now = (prod.exists(), prod.stat().st_mtime_ns if prod.exists() else None)   # production lock (a real build may
    assert now == before                                             # legitimately have created it earlier)
    assert B.build_lock_path(harness.registry) == harness.registry.with_name(B.BUILD_LOCK)
    assert harness.calls == ["register", "join_targets"]                  # the row exists before any value is read
    src = SCRIPT.read_text()
    assert src.index("claim_value_reading_build(out, a)") < src.index("join_targets(rows, site, sites, a.mode)")


def test_scene_sharing_is_disclosed_as_a_count_and_item_ids_are_not_audited(B, harness):
    """G-01: the audit no longer raises on a scene id; the count and the (site_id, item_id) pairs are recorded."""
    counts = B.main(["--mode", "build", "--out", str(harness.out), "--workers", "1"])
    d = counts["shared_scene_disclosure"]
    assert d["n_dev_rows"] == len(harness.base) and d["n_rows_sharing_a_scene"] == len(harness.base)
    assert d["n_scenes_shared"] == 3 and d["n_site_scene_pairs_shared"] == 0      # measured, not assumed
    assert "one Sentinel-2 acquisition covers sites of every role" in d["sentence"]
    info = json.loads((harness.out / B.DM.INFO).read_text())
    assert info["shared_scene_disclosure"] == d                                   # recorded with the cache
    assert harness.audits and all("protected_item_ids" not in kw for kw in harness.audits)
    assert all(set(kw) == {"protected_src_ids", "protected_site_dates"} for kw in harness.audits)


def test_a_cache_over_the_size_limit_is_removed_with_its_pin(B, harness, monkeypatch):
    """G-06: the R-25 size refusal is inside the try, so neither the cache nor its pin survives it. The limit is
    lowered inside the written-cache block (by the loader stub, which runs just before the size check) so that the
    projected-size check before the build still passes: the point is where the refusal lands, not its value."""
    def lower(*a, **k):
        monkeypatch.setattr(B, "MAX_ARTEFACT_GB", 1e-9)
    monkeypatch.setattr(B.DM, "load", lower)
    with pytest.raises(SystemExit, match="disk rule R-25: the cache is"):
        B.main(["--mode", "build", "--out", str(harness.out), "--workers", "1"])
    assert not harness.out.exists()


def test_a_protected_timestamp_never_reaches_an_error_message(B, monkeypatch):
    """O-1/N-11: the AquaCorr key parse goes through DM.sensing_date, so an unparseable sensing time raises a
    DevmError naming a count and a masked shape. Reverting it to a raw pandas parse fails this test twice: the
    exception type changes and the raw timestamp appears in the message."""
    secret = "2020-13-45 SITE-PROTECTED-7"
    sel = pd.DataFrame({"matchup_id": ["m0", "m1"], "site_id": ["s0", "s1"], "lat": [50.0, 51.0],
                        "lon": [10.0, 11.0], "date_insitu": pd.to_datetime(["2020-06-01", "2020-06-02"]),
                        "sensor": "S2A", "chip_request_key": ["k0", "k1"]})
    plan = pd.DataFrame({"chip_request_key": ["k0", "k1"], "match_kind": "designated"})
    idx = pd.DataFrame({"request_key": ["k0", "k1"], "chip_id": ["c0", "c1"], "shard": "s0.npz", "platform": "S2A",
                        "sensing_time_utc": ["2020-06-01T10:00:00.123456Z", secret], "item_id": ["i0", "i1"],
                        "scene_cloud_cover": 1.0})
    monkeypatch.setattr(B.pd, "read_parquet", lambda f, **k: sel if "requests" in str(f) else plan)
    monkeypatch.setattr(B.D, "_index", lambda store: idx.copy())
    with pytest.raises(B.DM.DevmError, match="not ISO 8601") as e:
        B.aquacorr_protected_keys()
    msg = str(e.value)
    assert "1 chip sensing times" in msg and "9999-99-99 AAAA-AAAAAAAAA-9" in msg      # the shape, not the value
    assert secret not in msg and "SITE" not in msg and "PROTECTED" not in msg
    assert 'pd.to_datetime(df.sensing_time_utc' not in SCRIPT.read_text()              # one parse, one error path


# ------------------------------------------------------------------------------------ C-1 counts
def _m7_list(tmp_path, rows):
    base = {"m2_waterbody": "L1", "s2_sensing_date": "2022-07-10", "source": "wqp", "site_id": "S1",
            "sample_date": "2022-07-09", "s2_chip_id": "c", "lite_role": "test", "m2_buffer_excluded": "False",
            "in_m2_test_s_window": "True"}
    p = tmp_path / "keys.csv"
    pd.DataFrame([{**base, **r} for r in rows])[list(M7.COLUMNS)].to_csv(p, index=False)
    return M7.load_list(p, sha256=hashlib.sha256(p.read_bytes()).hexdigest(), n_rows=len(rows))


def test_c1_key_counts_are_counts_of_test_s_key_rows(B, tmp_path):
    lst = _m7_list(tmp_path, [{}, {"m2_waterbody": "L2", "s2_sensing_date": "2021-05-05", "site_id": "Q",
                                   "sample_date": "2021-05-05"}])
    rec = [  # source, waterbody, in_lake, role, buffer, tblock, sensing time, site, sample date, block
        ("wqp", "L1", True, "test", False, "val", "2022-07-11T10:00:00Z", "S9", "2022-07-11", "b1"),      # rule (i)
        ("wqp", "L1", True, "test", False, "val", "2022-07-20T10:00:00Z", "S1", "2022-07-09", "b1"),      # rule (ii)
        ("wqp", "L1", True, "test", False, "val", "2022-08-20T10:00:00Z", "S1", "2022-08-20", "b1"),      # stays
        ("aquacorr", "L2", True, "test", False, "train", "2021-05-04T10:00:00Z", "", "2021-05-04", "b2"),  # rule (i)
        ("aquacorr", "L3", True, "test", False, "train", "2021-05-04T10:00:00Z", "", "2021-05-04", "b2"),  # stays
        ("wqp", "L1", True, "test", True, "val", "2022-07-10T10:00:00Z", "S1", "2022-07-09", "b1"),       # buffer
        ("wqp", "L1", True, "test", False, "test", "2024-07-10T10:00:00Z", "S1", "2024-07-09", "b1"),     # test years
        ("wqp", "L1", True, "train", False, "test", "2024-07-10T10:00:00Z", "S1", "2024-07-09", "b1"),    # not test role
        ("wqp", "Pb|c", False, "test", False, "val", "2022-07-10T10:00:00Z", "S1", "2022-07-09", "Nb"),   # non-lake
    ]
    prot = pd.DataFrame(rec, columns=["source", "waterbody", "in_lake", "role", "buffer_excluded", "tblock",
                                      "sensing_time_utc", "site_id", "date", "block"])
    prot["date"] = pd.to_datetime(prot["date"])
    c = B.c1_key_counts(prot, lst)
    assert c["before"]["all"] == {"n_key_rows": 5, "n_site_dates": 5, "n_waterbodies": 3, "n_role_blocks": 2}
    assert c["before"]["wqp"]["n_key_rows"] == 3 and c["before"]["aquacorr"]["n_key_rows"] == 2
    assert c["matched_and_removed"] == {"n_rows": 5, "n_matched": 3, "n_rule_i_waterbody_sensing_date": 2,
                                        "n_rule_ii_site_sample_date": 1, "n_both": 0}
    assert c["removed_by_source"] == {"aquacorr": 1, "wqp": 2}
    assert c["after"]["all"] == {"n_key_rows": 2, "n_site_dates": 2, "n_waterbodies": 2, "n_role_blocks": 2}
    assert c["sha256"] == M7.LIST_SHA256 and c["n_list_rows"] == 110

    def leaves(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k not in ("path", "sha256", "rule", "definition"):
                    yield from leaves(v)
        else:
            yield x
    assert all(isinstance(v, int) for v in leaves(c))                       # counts only


# ------------------------------------------------------------------------------------ R-8 / R-21 join sites
TRUTH = {  # station: (waterbody, role, buffer_excluded)
    "W-train": ("L1", "train", False), "W-test": ("L1", "test", False), "W-buf": ("L1", "train", True),
    "W-val": ("L4", "val", False), "A-near": ("L2", "train", False), "A-otherlake": ("L3", "train", False),
    "A-val": ("L2", "val", False), "A-test": ("L5", "test", False), "A-tie-b": ("L6", "val", False),
    "A-tie-a": ("L6", "val", False),
}
ST_LAT = {"W-train": 10.0, "W-test": 11.0, "W-buf": 12.0, "W-val": 13.0, "A-near": 20.0 + 60 * M,
          "A-otherlake": 20.0 + 20 * M, "A-val": 20.0 - 30 * M, "A-test": 30.0 + 10 * M, "A-tie-b": 40.0 + 50 * M,
          "A-tie-a": 40.0 - 50 * M}


def _stations():
    ids = list(TRUTH)
    return pd.DataFrame({"site_id": ids, "lat": [ST_LAT[i] for i in ids], "lon": 5.0, "lat_std": np.nan,
                         "lon_std": np.nan})


def _fake_site_roles(stations, log=print):
    assert not set(stations.columns) & {"value", "detection_limit"}         # keys only
    st = stations.drop_duplicates("site_id").reset_index(drop=True)
    t = [TRUTH[i] for i in st.site_id]
    return pd.DataFrame({"site_id": st.site_id.astype(str), "lon": st.lon.to_numpy(float),
                         "lat": st.lat.to_numpy(float), "waterbody": [x[0] for x in t], "in_lake": True,
                         "block": "b", "role": [x[1] for x in t], "buffer_excluded": [x[2] for x in t]})


def test_join_sites_decides_roles_from_station_keys(B, monkeypatch):
    monkeypatch.setattr(B.T, "site_roles", _fake_site_roles)
    rec = [  # source, site_id, lon, lat, waterbody, role, buffer_excluded -> expected site
        ("wqp", "W-train", 5.0, 10.0, "L1", "train", False, "W-train"),
        ("wqp", "W-test", 5.0, 11.0, "L1", "train", False, None),          # the station's own role is test
        ("wqp", "W-buf", 5.0, 12.0, "L1", "train", False, None),           # the station is buffer-excluded
        ("wqp", "W-val", 5.0, 13.0, "L4", "train", False, None),           # station role differs from the row's
        ("wqp", "W-train", 5.0, 10.0, "L8", "train", False, None),         # station water body differs from the row's
        ("wqp", "W-gone", 5.0, 14.0, "L1", "train", False, None),          # station not in the station table
        ("wqp", "W-train", 5.0, 10.0, "L1", "train", True, None),          # buffer-excluded row
        ("wqp", "W-train", 5.0, 10.0, "L1", "test", False, None),          # not a development row
        ("aquacorr", "", 5.0, 20.0, "L2", "train", False, "A-near"),       # 20 m: other lake; 30 m: other role
        ("aquacorr", "", 5.0, 20.0, "L2", "val", False, "A-val"),
        ("aquacorr", "", 5.0, 20.0, "L9", "train", False, None),           # no station of the row's water body
        ("aquacorr", "", 5.0, 30.0, "L5", "train", False, None),           # the only station has a test role
        ("aquacorr", "", 5.0, 40.0, "L6", "val", False, "A-tie-a"),        # tie at 50 m: lower station id
        ("aquacorr", "", 5.0, 50.0, "L2", "train", False, None),           # nothing within 100 m
        ("aquacorr", "", 5.0, 20.0, "L2", "train", True, None),            # buffer-excluded row
    ]
    rows = pd.DataFrame([r[:7] for r in rec], columns=["source", "site_id", "lon", "lat", "waterbody", "role",
                                                       "buffer_excluded"])
    site, sites, counts = B.join_sites(rows, _stations())
    assert site.tolist() == [r[7] for r in rec]
    assert counts["wqp_rows_development_non_buffer"] == 6 and counts["wqp_rows_with_site"] == 1
    assert counts["wqp_rows_station_role_or_waterbody_differs_unknown_or_buffer_no_site"] == 5
    assert counts["aquacorr_rows_with_station"] == 3 and counts["rule"] == T.RULE_R8
    assert sorted(zip(sites.site_id, sites.role)) == [("A-near", "train"), ("A-tie-a", "val"), ("A-val", "val"),
                                                      ("W-train", "train")]
    assert T.check_dev_sites(sites) == ["A-near", "A-tie-a", "A-val", "W-train"]      # readable: development only
    assert not sites.buffer_excluded.astype(bool).any()


def test_join_targets_reads_nothing_in_keys_mode_without_sites(B):
    rows = pd.DataFrame({"date": pd.to_datetime(["2020-06-01", "2020-06-02"])})
    new, counts = B.join_targets(rows, np.array([None, None], dtype=object),
                                 pd.DataFrame(columns=["site_id", "role", "buffer_excluded"]), "keys")
    assert len(new) == 2 and all(new[t].isna().all() and not new[f"{t}_cens"].any() for t in T.SPECS)


# ------------------------------------------------------------------------------------ R-21 ids
def test_protected_ids_are_dropped_or_counted_before_anything_is_written(B):
    rows = pd.DataFrame({"row_id": ["b0", "b1", "a0", "a1", "a2"], "chip_store": ["wqp", "wqp", "wqp", "aquacorr", "wqp"],
                         "chip_id": ["k0", "k1", "k2", "k1", "k4"], "added": [False, False, True, True, True]})
    cand = pd.DataFrame({"chip_id": ["wqp:c0", "wqp:c1", "aquacorr:c2", "wqp:k1"],
                         "protected": [False, True, False, False]})
    r2, c2, counts = B.drop_protected_ids(rows, cand, ["a2", "zz"], ["wqp:c1", "wqp:k1", "wqp:k2", "naip_teacher:k0"])
    assert r2.row_id.tolist() == ["b0", "b1", "a1"]            # a0: protected chip; a2: protected row id
    assert c2.chip_id.tolist() == ["wqp:c0", "aquacorr:c2"]
    assert counts == {"n_base_rows_on_a_protected_id": 1, "n_added_rows_on_a_protected_id_dropped": 2,
                      "n_context_candidates_protected_dropped": 2, "of_which_not_protected_by_their_own_keys": 1}
    cmeta = pd.DataFrame({"chip_id": ["wqp:c0", "aquacorr:c2"]})
    B.check_no_protected_ids(r2[r2.row_id != "b1"], cmeta, ["a2"], ["wqp:c1", "wqp:k1"])
    for rr, cm, msg in ((r2, cmeta, "0 row ids, 1 row chips, 0 context chips"),
                        (rows[rows.row_id == "a2"], cmeta, "1 row ids, 0 row chips, 0 context chips"),
                        (r2[r2.row_id == "b0"], cmeta.assign(chip_id=["wqp:c1", "x"]), "0 row chips, 1 context chips")):
        with pytest.raises(DM.DevmError, match=msg):
            B.check_no_protected_ids(rr, cm, ["a2"], ["wqp:c1", "wqp:k1"])


def test_added_rows_never_ask_a_matchup_table_for_a_value_column(B):
    names = ["sample_key", "point_key", "date", "target", "value", "request_key", "win_same_day", "chip_ok", "aot_c3",
             "detection_limit", "scl_c3_n_water_chip", "unit"]
    want = {*B.MATCHUP_KEYS, "aot_c3", "scl_c3_n_water_chip", "absent"}
    assert B.matchup_columns(names, want) == ["point_key", "date", "request_key", "win_same_day", "chip_ok", "aot_c3",
                                              "scl_c3_n_water_chip"]
    for v in B.VALUE_LIKE:
        with pytest.raises(DM.DevmError, match="value columns"):
            B.matchup_columns(names, {*want, v})
    with pytest.raises(DM.DevmError, match="lacks the key columns"):
        B.matchup_columns([n for n in names if n != "chip_ok"], want)
    assert not set(B.SAMPLE_KEYS) & set(B.VALUE_LIKE) and not set(B.PROT_KEY_COLS) & set(B.VALUE_LIKE)
    assert not set(B.D.IMG_COLS) & set(B.VALUE_LIKE)


def test_row_ids_follow_the_v1_formula(B):
    want = hashlib.sha1(b"wqp|s17|c9").hexdigest()[:16]
    assert B._row_ids(["wqp"], ["s17"], ["c9"]) == [want]


# ------------------------------------------------------------------------------------ R-9
def test_aquacorr_states_no_unit_for_doc_or_acdom(B):
    """R-9 on the metadata only (schema names and the metadata json; no row is read)."""
    raw = B.paths.RAW / "aquacorr_global"
    if not (raw / "aquacorr_matchups.parquet").exists() or not (raw / "aquacorr_metadata.json").exists():
        pytest.skip("AquaCorr raw files not present")
    chk = B.aquacorr_unit_check()
    assert set(B.AQUACORR_UNIT_TARGETS) == {"doc", "acdom440"}
    for t in B.AQUACORR_UNIT_TARGETS:
        assert chk[t]["unit_stated"] is False and chk[t]["unit_column_present"] is False
        assert chk[t]["metadata_unit_keys"] == []
    assert "used neither for fitting nor for scoring" in chk["outcome"]
