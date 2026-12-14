# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The entry-19 verify's A1 and A2, required before any Chronos assembly. They belong to the entry that pins the
finished IV snapshot.
- A1: the assembly writes the fold's Chronos-2 parity record (amendment §2.8), with the combo's GPU minutes from
  segments.jsonl and segments_capped.jsonl.
- A2: a per-site file carries its hourly input's sha256. The assembly rejects a file:
  - whose code-pin row, site, mode, targets or hourly input is wrong;
  - that holds duplicate rows or another site's index.
  Files written before the sha was recorded pass only under the mtime-and-manifest rule.
Each test fails on entry 19's code, where the assembly accepts every such file without a word. Synthetic data; the
real HXTensors path; a fake pipeline whose output depends on its input; CPU."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sentinel.models.sonde_r3 import chronos_h3 as C
from sentinel.models.sonde_r3 import folds_r3
from sentinel.models.sonde_r3 import guard as G
from sentinel.models.sonde_v2.products import sha256_array
from test_sonde_r3_chronos_sites import T, InputPipe, _driver, _hxt

REPO = Path(__file__).resolve().parents[1]
LEGACY = "1856406ea41a"


def _rows(m):
    """Registry rows: GOV governs; LEGACY and SAME have its Chronos-relevant pins; OTHER differs in chronos_h3."""
    code = {k: "c" for k in getattr(m, "CHRONOS_CODE_PINS", ())}
    deps = {k: "d" for k in getattr(m, "CHRONOS_DEP_PINS", ())}
    ver = {k: {"kind": "file", "sha256": "v"} for k in getattr(m, "CHRONOS_VERIFY_PINS", ())}

    def row(i, **code_over):
        return {"id": i, "extra": {"code_sha256": {**code, **code_over}, "deps_sha256": deps, "verify": ver}}
    return [row("GOV"), row(LEGACY), row("SAME"),
            row("OTHER", **{"sentinel/models/sonde_r3/chronos_h3.py": "changed"})]


@pytest.fixture
def world(tmp_path, monkeypatch):
    m = _driver()
    h = _hxt()
    sites = np.asarray(h.ten.data.sites)                                   # A, B, C
    old, new, merged = tmp_path / "old" / "sites", tmp_path / "new" / "sites", tmp_path / "merged"
    for d in (old, new, merged):
        d.mkdir(parents=True)
    hourly = {}
    for sid in sites:                                                      # A, B: the older tier; C: round 3
        f = (old if sid != "C" else new) / f"{sid}.parquet"
        f.write_bytes(f"hourly table of {sid}".encode())
        (merged / f"{sid}.parquet").symlink_to(f)
        hourly[str(sid)] = f
    past = time.time() - 3600
    for f in hourly.values():                                              # written by the pull an hour ago
        os.utime(f, (past, past))
    sha = {k: hashlib.sha256(f.read_bytes()).hexdigest() for k, f in hourly.items()}
    snap = tmp_path / "sonde_hourly_round3.json"                            # the finalised snapshot manifest
    snap.write_text(json.dumps({"files": [{"path": str(hourly["C"]), "sha256": sha["C"]},
                                          {"path": str(new.parent / "site_list.json"), "sha256": "x"}]}))
    tdir = tmp_path / "tier_manifests"                                     # D-10 manifest of the older tier
    tdir.mkdir()
    (tdir / "manifest_sonde_hourly__old.json").write_text(json.dumps(
        {"resolved": str(old.parent), "files": {f"sites/{s}.parquet": sha[s] for s in ("A", "B")}}))
    monkeypatch.setattr(m, "SNAPSHOT_MANIFEST", snap)
    monkeypatch.setattr(m, "TIER_MANIFESTS", tdir, raising=False)
    monkeypatch.setattr(G, "_codepin_rows", lambda registry_path=None: _rows(m))
    run = tmp_path / "run"
    run.mkdir()
    monkeypatch.setattr(m, "RUN", run)
    monkeypatch.setattr(G, "require_development", lambda what="", **k: {"codepin_row": "GOV",
                                                                         "codepin_file_sha256": "f"})
    monkeypatch.setattr(m, "snapshot_gate", lambda g, manifest=None: "snapsha")
    monkeypatch.setattr(m, "check_folds_row", lambda fr, registry_path=None: "foldsrow")
    (run / "folds.json").write_text(json.dumps({"sha256": "f" * 64, "folds": {"1": {"oof": ["A", "C"]}}}))
    monkeypatch.setattr(folds_r3, "indices", lambda data, ids: np.array([0, 2]))
    b = {"data": h.ten.data, "hx": h.hx, "hxt": h, "prod": SimpleNamespace(info={"pp_sha256": "pp",
                                                                                 "gefs_bc_sha256": "gefs"}),
         "hourly_dir_record": {"listing_sha256": "listing"}, "same_sensor": {"mask": 1}, "t_lo": 30, "t_hi": T - 10,
         "hourly_dir": merged}
    monkeypatch.setattr(m, "build_sites", lambda: b)
    return SimpleNamespace(m=m, h=h, sites=sites, sha=sha, hourly=hourly, run=run)


def _write(w, row="GOV", with_sha=True, mutate=None, mode="uni", target=0):
    """Good per-site files, as the per-site phase writes them; ``mutate(site, record, rows)`` spoils one."""
    src = w.run / "chronos_sites" / f"{mode}_t{target}"
    src.mkdir(parents=True, exist_ok=True)
    rows = {str(sid): w.h.train_rows(np.array([s]), 30, T - 10) for s, sid in enumerate(w.sites)}
    for sid in w.sites:
        si, ti = rows[str(sid)]
        q = C.predict(InputPipe(), w.h, si, ti, target, mode)
        rec = dict(si=si, ti=ti, site=str(sid), dates=np.asarray(w.h.ten.data.cube.dates[ti]),
                   qm=q[:, :, None, :].astype(np.float32), ym=w.h.hourly_targets_raw(si, ti),
                   targets=np.asarray([target]), mode=mode, codepin_row=row)
        if with_sha:
            rec.update(hourly_sha256=w.sha[str(sid)], hourly_file=str(w.hourly[str(sid)]))
        if mutate:
            rec = mutate(str(sid), rec, rows)
        np.savez_compressed(src / f"{sid}.npz", **rec)
    return src


def _parity(w):
    return [json.loads(x) for x in (w.run / "fold1" / "parity.jsonl").read_text().splitlines()]


def test_a2_site_files_record_their_hourly_sha256(world, monkeypatch):
    from sentinel.models.sonde import chronos as SC
    from sentinel.models.sonde_v2 import gpu_entry as GE
    monkeypatch.setattr(world.m, "pool_sites", lambda data, hx: np.arange(len(world.sites)))
    monkeypatch.setattr(GE, "acquire_card", lambda *a, **k: 0)
    monkeypatch.setattr(SC, "load_pipeline", lambda *a, **k: InputPipe())
    assert world.m.phase_chronos_sites("uni", 0) == 0
    for sid in world.sites:
        z = np.load(world.run / "chronos_sites" / "uni_t0" / f"{sid}.npz")
        assert str(z["hourly_sha256"]) == world.sha[str(sid)]               # the file's input, at prediction time
        assert str(z["hourly_file"]) == str(world.hourly[str(sid)].resolve())


def test_a1_assembly_writes_the_parity_record(world):
    src = _write(world)
    (src / "segments.jsonl").write_text(json.dumps({"gpu_minutes": 10.5}) + "\n" + json.dumps({"gpu_minutes": 4.25})
                                        + "\n")
    (src / "segments_capped.jsonl").write_text(json.dumps({"gpu_minutes": 44.0}) + "\n")
    assert world.m.phase_chronos("uni", 1, 0) == 0
    rec = _parity(world)[-1]
    si, ti = world.h.train_rows(np.array([0, 2]), 30, T - 10)            # the fold's out-of-fold rows
    assert (rec["arm"], rec["config"], rec["phase"], rec["target"]) == ("chronos2_zs", "uni", "assemble", 0)
    assert rec["rows_sha256"]["oof"] == sha256_array(np.stack([si.astype(np.int64), ti.astype(np.int64)]))
    ins = rec["inputs_sha256"]
    assert (ins["gefs_bc"], ins["folds"], ins["hourly_listing"]) == ("gefs", "f" * 64, "listing")
    assert ins["same_sensor_mask"] == hashlib.sha256(json.dumps({"mask": 1}, sort_keys=True).encode()).hexdigest()
    assert rec["site_file_codepin_rows"] == ["GOV"] and rec["n_site_files"] == 2 and rec["n_legacy_site_files"] == 0
    gm = rec["gpu_minutes"]
    assert gm["total_gpu_minutes"] == 58.75 and gm["shared_across_folds"] is True
    assert gm["segments.jsonl"]["n_segments"] == 2 and gm["segments_capped.jsonl"]["n_segments"] == 1


def _dup(sid, r, rows):                                                    # one row replaced by a copy of another
    if sid == "A":
        r["si"], r["ti"] = r["si"].copy(), r["ti"].copy()
        r["ti"][1] = r["ti"][0]
    return r


def _foreign(sid, r, rows):                                                # one A row replaced by an out-of-fold
    if sid == "A":                                                         # row of C (filled twice; A's row empty)
        r["si"], r["ti"] = r["si"].copy(), r["ti"].copy()
        r["si"][1], r["ti"][1] = 2, rows["C"][1][0]
    return r


BAD = {"codepin_row": (lambda sid, r, rows: {**r, "codepin_row": "OTHER"} if sid == "A" else r, "code-pin row OTHER"),
       "unknown_row": (lambda sid, r, rows: {**r, "codepin_row": "GHOST"} if sid == "A" else r, "not a registered"),
       "site": (lambda sid, r, rows: {**r, "site": "B"} if sid == "A" else r, "site B in A.npz"),
       "mode": (lambda sid, r, rows: {**r, "mode": "cov"} if sid == "C" else r, "mode cov"),
       "targets": (lambda sid, r, rows: {**r, "targets": np.asarray([1])} if sid == "C" else r, r"targets \[1\]"),
       "duplicate_rows": (_dup, r"duplicate \(si, ti\) rows"),
       "another_sites_index": (_foreign, "another site's index"),
       "hourly_sha": (lambda sid, r, rows: {**r, "hourly_sha256": "0" * 64} if sid == "C" else r,
                      "differs from the finalised manifest")}


@pytest.mark.parametrize("kind", list(BAD))
def test_a2_assembly_rejects_a_bad_file(world, kind):
    mutate, msg = BAD[kind]
    _write(world, mutate=mutate)
    with pytest.raises(RuntimeError, match=msg):
        world.m.phase_chronos("uni", 1, 0)
    assert not (world.run / "fold1" / "chronos_uni_t0" / "oof_chronos_uni_t0.npz").exists()


def test_a2_legacy_files_pass_only_by_the_mtime_and_manifest_rule(world):
    _write(world, row=LEGACY, with_sha=False)                              # written before the sha was recorded
    assert world.m.phase_chronos("uni", 1, 0) == 0
    rec = _parity(world)[-1]
    assert rec["site_file_codepin_rows"] == [LEGACY] and rec["n_legacy_site_files"] == 2
    os.utime(world.hourly["A"], None)                                      # the input rewritten after the file
    future = time.time() + 60
    os.utime(world.hourly["A"], (future, future))
    with pytest.raises(RuntimeError, match="newer than the site file"):
        world.m.phase_chronos("uni", 1, 0)
    past = time.time() - 3600
    os.utime(world.hourly["A"], (past, past))
    world.hourly["C"].write_bytes(b"changed")                              # not the finalised content
    os.utime(world.hourly["C"], (past, past))
    with pytest.raises(RuntimeError, match="not the finalised one"):
        world.m.phase_chronos("uni", 1, 0)


def test_a2_a_file_without_the_sha_must_be_legacy(world):
    _write(world, row="GOV", with_sha=False)
    with pytest.raises(RuntimeError, match="no hourly sha256 and not a legacy row"):
        world.m.phase_chronos("uni", 1, 0)


def test_a2_a_row_with_identical_chronos_pins_passes(world):
    _write(world, row="SAME")
    assert world.m.phase_chronos("uni", 1, 0) == 0
    assert _parity(world)[-1]["site_file_codepin_rows"] == ["SAME"]


def test_a2_the_pins_cover_the_per_site_import_closure(tmp_path):
    """Every repo module the per-site path imports at module level is pinned. A fresh interpreter lists them.
    hydromet.physics is imported inside prepare_v2."""
    m = _driver()
    script = tmp_path / "closure.py"
    script.write_text(
        "import importlib, sys\nfrom pathlib import Path\n"
        f"REPO = Path({str(REPO)!r})\nsys.path.insert(0, str(REPO))\n"
        "for name in ('sentinel.models.sonde_r3.chronos_h3', 'sentinel.models.sonde_r3.hx_data',\n"
        "             'sentinel.models.sonde_r3.sensor_mask', 'sentinel.models.sonde.chronos',\n"
        "             'sentinel.models.sonde_v2.products', 'sentinel.models.sonde_v2.prep'):\n"
        "    importlib.import_module(name)\n"
        "for mod in list(sys.modules.values()):\n"
        "    f = getattr(mod, '__file__', None)\n"
        "    if f and str(Path(f).resolve()).startswith(str(REPO) + '/'):\n"
        "        print(Path(f).resolve().relative_to(REPO))\n")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4"}
    out = subprocess.run([sys.executable, "-B", str(script)], capture_output=True, text=True, env=env, cwd=tmp_path,
                         check=True).stdout.split()
    r3 = {x for x in out if x.startswith("sentinel/models/sonde_r3/")}
    assert r3 and r3 <= set(m.CHRONOS_CODE_PINS)
    assert set(out) - r3 <= set(m.CHRONOS_DEP_PINS)
    assert "sentinel/models/hydromet/physics.py" in m.CHRONOS_DEP_PINS
