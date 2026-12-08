# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The R3-A scripts' refusals and records (R3-A review F3, F7, F9, F11, F15, F16):
scripts/train/microbe_r3_dga.py, microbe_r3_prep.py and microbe_r3_gates.py.

Every file and registry here is synthetic and lives in tmp_path. No real fit, gate or registry row is computed."""

import gzip
import importlib.util
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "train"))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DRV = _load("r3_dga_driver", "scripts/train/microbe_r3_dga.py")
PR = _load("r3_prep_script", "scripts/train/microbe_r3_prep.py")
GS = _load("r3_gates_script", "scripts/train/microbe_r3_gates.py")
PIN = "abcdef012345"


def _reg(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


# ------------------------------------------------------------------------------------------------ F3 / F11
def _review(tmp_path, name, body):
    d = tmp_path / "reviews"
    d.mkdir(exist_ok=True)
    (d / name).write_text(body)
    return d / name, d


@pytest.mark.parametrize("body,why", [
    ("# R\n## Verdict: **FAIL** — the gate passes nothing\nCode pin `abcdef012345`\n", "exact"),
    ("# R\n## Verdict: **PASS WITH FIXES**\nCode pin `abcdef012345`\n", "exact"),
    ("# R\n## Verdict: NOT PASS\nCode pin `abcdef012345`\n", "exact"),
    ("# R\n## Verdict: **PASS**\nno pin named here\n", "does not name"),
    ("# R\n## Verdict: **PASS**\nCode pin `999999999999`\n", "does not name"),
])
def test_f3_every_non_passing_or_unbound_review_is_refused(tmp_path, body, why):
    f, d = _review(tmp_path, "microbe_r3a_code_review_x.md", body)
    with pytest.raises(SystemExit, match=why):
        DRV.require_review(str(f), PIN, reviews=d)


def test_f3_a_pass_review_of_the_current_pin_is_accepted_and_the_file_is_checked(tmp_path):
    f, d = _review(tmp_path, "microbe_r3a_code_review_x.md", "# R\n## Verdict: **PASS**\nCode pin `abcdef012345`\n")
    assert len(DRV.require_review(str(f), PIN, reviews=d)) == 64
    g, _ = _review(tmp_path, "other_review.md", "# R\n## Verdict: **PASS**\nCode pin `abcdef012345`\n")
    with pytest.raises(SystemExit, match="--review must name"):
        DRV.require_review(str(g), PIN, reviews=d)


def test_f11_max_hours_is_capped_before_anything_runs():
    assert DRV.MAX_HOURS_CAP == 1.9
    with pytest.raises(SystemExit, match="max-hours"):
        DRV.main(["--part", "a", "--review", "x.md", "--max-hours", "3"])


# ------------------------------------------------------------------------------------------------ F9 / F16
TIE = {"code_pin_row": PIN, "prep_record_sha256": "p" * 64, "review_sha256": "r" * 64, "stamps": {"d03": "s1"}}


def test_f9_a_manifest_under_another_tie_is_never_resumed():
    DRV.check_tie({"tie": dict(TIE)}, TIE)
    for k, v in (("code_pin_row", "000000000000"), ("prep_record_sha256", "q" * 64), ("stamps", {"d03": "s2"})):
        with pytest.raises(SystemExit, match=k):
            DRV.check_tie({"tie": {**TIE, k: v}}, TIE)


def _unit_files(tmp_path, tie):
    out = tmp_path / "dga"
    seeds = {}
    for s in (0, 1, 2):
        files = {}
        for kind in ("r3a", "anchor", "xgb_nn"):
            p = out / "a" / "D01_0" / f"{kind}_s{s}.parquet"
            df = pd.DataFrame({"log_sc": [float(s)]}, index=pd.Index(["x"], name="sample_id"))
            files[kind] = {"path": str(p.relative_to(out)), "sha256": DRV.write_once(p, df.to_parquet())}
        seeds[str(s)] = {"files": files, "s": 0.5}
    return out, {"tie": tie, "units": {"D01|0": {"seeds": seeds, "tie": tie}}}


def test_f9_the_score_refuses_incomplete_mismatched_or_altered_units(tmp_path):
    out, man = _unit_files(tmp_path, TIE)
    res = DRV.collect(man, [("D01", 0)], TIE, (0, 1, 2), out)
    assert res[("D01", 0)]["r3a"][2].iloc[0, 0] == 2.0 and res[("D01", 0)]["s"][0] == 0.5
    with pytest.raises(SystemExit, match="incomplete"):
        DRV.collect(man, [("D01", 0), ("D02", 0)], TIE, (0, 1, 2), out)
    m2 = json.loads(json.dumps(man))
    del m2["units"]["D01|0"]["seeds"]["2"]
    with pytest.raises(SystemExit, match="incomplete"):
        DRV.collect(m2, [("D01", 0)], TIE, (0, 1, 2), out)
    m3 = json.loads(json.dumps(man))
    m3["units"]["D01|0"]["tie"] = {**TIE, "code_pin_row": "000000000000"}
    with pytest.raises(SystemExit, match="tied"):
        DRV.collect(m3, [("D01", 0)], TIE, (0, 1, 2), out)
    p = out / man["units"]["D01|0"]["seeds"]["1"]["files"]["r3a"]["path"]
    os.chmod(p, 0o644)
    p.write_bytes(pd.DataFrame({"log_sc": [9.0]}, index=pd.Index(["x"], name="sample_id")).to_parquet())
    with pytest.raises(SystemExit, match="differs"):
        DRV.collect(man, [("D01", 0)], TIE, (0, 1, 2), out)


def test_f9_outputs_are_written_once_and_read_only(tmp_path):
    p = tmp_path / "x.parquet"
    DRV.write_once(p, b"abc")
    assert (os.stat(p).st_mode & 0o777) == 0o444
    with pytest.raises(FileExistsError):
        DRV.write_once(p, b"abd")


def test_f9_a_second_score_row_is_refused(tmp_path):
    reg = _reg(tmp_path / "registry.jsonl", [
        {"id": "r1", "experiment": "microbe_round3/r3a_dga", "metric": "dga_a_mean_diff", "value": 0.0}])
    assert DRV.prior_score("a", reg) and not DRV.prior_score("b", reg)


def _state(name, seed):
    from sentinel.models.microbe import prefit as PF

    return PF.State(name=name, kind="B", targets=["log_sc"], seed=seed, descriptors=True, feat={})


def _prefit(tmp_path, train_ids, *, seeds=(0, 1, 2), bad_hash=False):
    from sentinel.models.microbe_r3 import dga as DG

    base = tmp_path / "prefit"
    units = {}
    for model, ss in (("ridge_v4clr", (0,)), ("xgb_v4clr", seeds)):
        for s in ss:
            p = base / "P" / "timeout" / "domain=D01" / f"{model}__seed{s}.pkl.gz"
            p.parent.mkdir(parents=True, exist_ok=True)
            raw = gzip.compress(pickle.dumps(_state(model, s)))
            p.write_bytes(raw)
            import hashlib

            h = DG.ids_order_hash(train_ids) if not bad_hash else DG.ids_order_hash(list(train_ids)[::-1])
            units[f"P|timeout|D01|{model}|{s}"] = {
                "domain": "D01", "model": model, "route": "timeout", "seed": s, "n_train": len(train_ids),
                "train_ids_sha256": h, "path": str(p.relative_to(base)), "sha256": hashlib.sha256(raw).hexdigest()}
    (base / "prefit_manifest_P_timeout.json").write_text(json.dumps({"units": units}))
    return base


def test_f9_part_b_anchors_must_have_dga_s_exact_training_rows(tmp_path):
    tr = np.array(["s1", "s2", "s3"])
    out, hashes = DRV.outer_from_prefit("D01", tr, base=_prefit(tmp_path / "ok", tr))
    assert sorted(out["xgb"]) == [0, 1, 2] and out["ridge"].name == "ridge_v4clr" and len(hashes) == 4
    with pytest.raises(SystemExit, match="training rows differ"):
        DRV.outer_from_prefit("D01", tr, base=_prefit(tmp_path / "bad", tr, bad_hash=True))
    assert DRV.outer_from_prefit("D01", tr, base=_prefit(tmp_path / "part", tr, seeds=(0, 1))) is None


def test_f16_the_score_row_carries_the_dga_ledger_lines(tmp_path):
    lf = _reg(tmp_path / "ledger.jsonl", [
        {"job": "j1", "kind": "start", "experiment": "microbe_round3:r3a_dga:a"},
        {"job": "j1", "kind": "end", "experiment": "microbe_round3:r3a_dga:a", "job_hours_dg2": 0.5},
        {"job": "j2", "kind": "start", "experiment": "microbe_round3:r3a_prep"}])
    ex = DRV.score_extra({"mean_diff": 0.01, "pass": False}, TIE, "m" * 64, lf)
    assert [x["job"] for x in ex["ledger"]] == ["j1", "j1"] and ex["code_pin_row"] == PIN
    assert ex["manifest_sha256"] == "m" * 64 and ex["mean_diff"] == 0.01


# ------------------------------------------------------------------------------------------------ F15
def test_f15_one_prep_process_at_a_time(tmp_path):
    fh = PR.acquire(tmp_path)
    try:
        import subprocess

        code = ("import fcntl,sys; f=open(sys.argv[1],'a')\n"
                "try:\n fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB); print('got')\n"
                "except BlockingIOError: print('busy')")
        r = subprocess.run([sys.executable, "-I", "-c", code, str(tmp_path / ".lock_prep")], capture_output=True,
                           text=True, timeout=60)
        assert r.stdout.strip() == "busy"
    finally:
        fh.close()


def test_f15_a_prep_version_is_written_once_read_only_and_registered(tmp_path):
    out = tmp_path / "v9"
    PR.require_empty(out)
    out.mkdir()
    (out / "phi_neon.npy").write_bytes(b"x")
    with pytest.raises(SystemExit, match="written once"):
        PR.require_empty(out)
    rec = tmp_path / "rec.json"
    h = PR.write_record(rec, {"a": 1})
    assert (os.stat(rec).st_mode & 0o777) == 0o444
    with pytest.raises(FileExistsError):
        PR.write_record(rec, {"a": 2})
    reg = _reg(tmp_path / "registry.jsonl", [
        {"id": "row1", "workstream": "M3-microbe", "experiment": "microbe_round3/r3a_prep",
         "extra": {"record_sha256": h}}])
    assert PR.registered(h, reg) == "row1"
    with pytest.raises(SystemExit, match="not registered"):
        PR.registered("0" * 64, reg)


# ------------------------------------------------------------------------------------------------ F7
def test_f7_the_gates_wait_for_the_ea3_loss_report(tmp_path):
    with pytest.raises(SystemExit, match="EA-3"):
        GS.loss_report(_reg(tmp_path / "r0.jsonl", []))
    row = {"id": "L1", "workstream": "M3-microbe", "experiment": "microbe_round3/ea_stream_qc",
           "metric": "ea_150bp_loss_median", "value": 0.01, "extra": {"flag_over_5pct": False}}
    assert GS.loss_report(_reg(tmp_path / "r1.jsonl", [row]))["id"] == "L1"
    flagged = {**row, "id": "L2", "value": 0.07, "extra": {"flag_over_5pct": True}}
    with pytest.raises(SystemExit, match="exceeds 5"):
        GS.loss_report(_reg(tmp_path / "r2.jsonl", [row, flagged]))


@pytest.fixture
def no_compute(monkeypatch):
    """Stop any path that would reach real data: the stamp passes, the budget check raises."""
    from sentinel.models.microbe_r3 import budget as BU
    from sentinel.models.microbe_r3 import guard as G

    monkeypatch.setattr(G, "require_round3_stamp", lambda *a, **k: None)

    def stop(*a, **k):
        raise RuntimeError("reached the budget check: the script would compute")

    monkeypatch.setattr(BU, "require_headroom", stop)


def test_f7_the_gates_refuse_without_a_matching_code_pin(no_compute, monkeypatch):
    import microbe_r3_code_pin as CP

    monkeypatch.setattr(CP, "latest_row", lambda *a, **k: None)
    with pytest.raises(SystemExit, match="code_pin_r3a"):
        GS.main([])


def test_f7_the_gates_have_no_print_only_mode(no_compute):
    with pytest.raises(SystemExit) as e:
        GS.main(["--log"])
    assert e.value.code == 2                      # argparse: the flag no longer exists


def test_dga_reads_the_same_domains_and_training_hash_as_the_neon_prefit():
    """R3-A no longer imports prefit_look (the two pins stay apart); its two helpers must agree with it."""
    from sentinel.models.microbe import prefit as PF
    from sentinel.models.microbe.prefit_look import domains, ids_hashes
    from sentinel.models.microbe_r3 import dga as DG
    from tests.microbe_synth import make_design

    assert DG.lodo_domains() == domains() and len(DG.lodo_domains()) == 19
    d, _ = make_design(seed=3, n_domains=3, sites_per_domain=2, per_site=4, n_units=20)
    ids = d.samples.index[:15].to_numpy()
    st = PF.fit_state("ridge_v4clr", d, ids, targets=["log_sc"], seed=0, n_jobs=1)
    assert st.meta["train_ids_sha256"] == DG.ids_order_hash(ids) == ids_hashes(ids)[0]
