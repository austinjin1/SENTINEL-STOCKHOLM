# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Synthetic tests of the M2L/test look (``sentinel/models/orbit_v3/{looks_l,testl_rows,claims_l}.py``,
``scripts/eval/orbitv3_test_l.py``, ``scripts/data/orbitv3_testL_history_index.py``).

No real data, no registry write and no write under the real runs root: every test runs on a temporary
``paths.RUNS_ROOT``, the marker writer refuses the real root, and the real ``sentinel_runs/orbit/test_looks`` tree must
be exactly as before. No test reads a Test-L or test-role value."""

import hashlib
import importlib.util
import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sentinel.core import paths
from sentinel.models.orbit import guard as G1
from sentinel.models.orbit_v2 import looks as LK2
from sentinel.models.orbit_v3 import claims_l as CLL
from sentinel.models.orbit_v3 import devv6a as V
from sentinel.models.orbit_v3 import looks_l as LL
from sentinel.models.orbit_v3 import testl_rows as TRL
from sentinel.models.sonde.guard import ProtectedDataError

REPO = Path(__file__).resolve().parents[1]
REAL_RUNS_ROOT = Path(paths.RUNS_ROOT).resolve()
REAL_LOOKS = REAL_RUNS_ROOT / "orbit" / LL.ROOT
_REAL = {"write": LL._excl_write}
NEW_FILES = ("sentinel/models/orbit_v3/looks_l.py", "sentinel/models/orbit_v3/testl_rows.py",
             "sentinel/models/orbit_v3/claims_l.py", "scripts/eval/orbitv3_test_l.py",
             "scripts/data/orbitv3_testL_history_index.py")


def _load_script(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S = _load_script("orbitv3_test_l_under_test", "scripts/eval/orbitv3_test_l.py")


def _under_real_runs_root(p) -> bool:
    try:
        Path(p).resolve().relative_to(REAL_RUNS_ROOT)
        return True
    except ValueError:
        return False


def _tree(root: Path) -> dict:
    if not root.exists():
        return {}
    out = {}
    for q in [root, *sorted(root.rglob("*"))]:
        st = q.lstat()
        out[q.relative_to(root).as_posix()] = (stat.S_IFMT(st.st_mode), st.st_size if stat.S_ISREG(st.st_mode) else None,
                                               st.st_mtime_ns)
    return out


def _guarded_write(p, rec):
    assert not _under_real_runs_root(p), f"a test tried to write {p} under the real runs root"
    return _REAL["write"](p, rec)


def _no_registry(**k):
    raise AssertionError("a test tried to write a real registry row")


@pytest.fixture(scope="module", autouse=True)
def _base_layer(tmp_path_factory):
    before = _tree(REAL_LOOKS)
    mp = pytest.MonkeyPatch()
    mp.setattr(paths, "RUNS_ROOT", tmp_path_factory.mktemp("orbit_v3_l_runs_base"))
    mp.setattr(LL, "_excl_write", _guarded_write)
    mp.setattr(LL, "_log_result", _no_registry)
    mp.setattr(S, "_log_result", _no_registry)
    yield
    mp.undo()
    assert _tree(REAL_LOOKS) == before, f"the real {REAL_LOOKS} changed while this module ran"


@pytest.fixture(autouse=True)
def _real_untouched(tmp_path, monkeypatch):
    before = _tree(REAL_LOOKS)
    monkeypatch.setattr(paths, "RUNS_ROOT", tmp_path / "runs")
    yield
    assert not _under_real_runs_root(paths.RUNS_ROOT)
    assert LL._excl_write is _guarded_write
    assert _tree(REAL_LOOKS) == before


@pytest.fixture
def sandbox(monkeypatch):
    rows = {"n": 0, "logged": []}
    monkeypatch.setattr(LL, "registry_rows", lambda exp, **k: rows["n"])
    monkeypatch.setattr(LL, "control_row", lambda exp, metric: False)
    monkeypatch.setattr(LL, "_log_result", lambda **k: rows["logged"].append(k))
    monkeypatch.setattr(LL, "require_go", lambda freeze, registry_path=None: {"id": "go000000"})
    return rows


def _freeze(sha="a" * 64):
    return {"_path": "/x/FREEZE_orbit_L.json", "_sha256": sha, "scoring_code_sha256": "c" * 64,
            "data_version": LL.DATA_VERSION, "sealed_models": SEALED}


SEALED = {"atlas": True, "comparators": {t: list(v) for t, v in CLL.CLAIM_COMPARATORS.items()},
          "v1_zero_shot_networks": 2}


def _required():
    return CLL.sealed_columns(SEALED)


def _cell(path: Path, cols, n=4, value=0.5):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({c: np.full(n, value) for c in cols}).to_parquet(path)


# ================================================================================================ file placement
def test_new_files_outside_every_frozen_glob():
    """None of the new files falls in a v1 frozen glob or the M2S closure globs (they would change those hashes)."""
    for rel in NEW_FILES:
        assert (REPO / rel).is_file()
        for g in (*G1.FROZEN_GLOBS, *LK2.V2_GLOBS):
            assert not Path(rel).match(g) and rel not in {str(f.relative_to(REPO)) for f in REPO.glob(g)}, (rel, g)
        assert rel not in G1.frozen_files() and rel not in LK2.frozen_files()


def test_scoring_closure_holds_the_look_import_closure():
    tool = _load_script("orbit_look_closure_t", "scripts/eval/orbit_look_closure.py")
    closure = tool.static_closure(("scripts/eval/orbitv3_test_l.py", "scripts/data/orbitv3_testL_draw.py",
                                   "scripts/data/orbitv3_testL_lock.py", S.SEL_SCRIPT,
                                   "scripts/data/orbitv3_testL_history_index.py"))
    ff = set(LL.frozen_files())
    missing = [f for f in closure if f not in ff and not f.startswith(LK2.NOT_IN_CLOSURE)]
    assert not missing, missing
    assert set(NEW_FILES) <= ff and set(LL.STAMPED_REQUIRED) <= ff


def test_scoring_code_hash_changes_with_a_closure_file(tmp_path):
    root = tmp_path / "repo"
    for rel in ("sentinel/models/orbit_v3/a.py", "scripts/eval/orbitv3_test_l.py"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("x = 1\n")
    h1 = LL.scoring_code_sha256(root)
    (root / "sentinel/models/orbit_v3/a.py").write_text("x = 2\n")
    assert LL.scoring_code_sha256(root) != h1


# ================================================================================================ claim guards
def test_claim_once_marker_readonly(sandbox):
    rec = LL.claim(_freeze())
    assert rec["go_row"] == "go000000" and LL.require_open_claim(_freeze()) == LL.LOOK
    with pytest.raises(ProtectedDataError, match="already claimed"):
        LL.claim(_freeze())
    assert oct(os.stat(LL.marker()).st_mode & 0o777) == "0o444"
    assert [r["metric"] for r in sandbox["logged"]] == ["look_claimed"]
    assert LL.look_dir() == paths.RUNS_ROOT / "orbit" / "test_looks" / "M2L_test"


def test_claim_refused_with_registry_rows(sandbox):
    sandbox["n"] = 1
    with pytest.raises(ProtectedDataError, match="registry already holds"):
        LL.claim(_freeze())
    assert not LL.marker().exists()


def test_claim_refused_on_non_empty_folder(sandbox):
    LL.look_dir().mkdir(parents=True)
    (LL.look_dir() / "stray.txt").write_text("x")
    with pytest.raises(ProtectedDataError, match="not empty"):
        LL.claim(_freeze())


def test_real_claim_needs_the_go_row(sandbox, monkeypatch):
    def no_go(freeze, registry_path=None):
        raise ProtectedDataError("no lead orbit/prereg_snapshot/m2l_look_go row")
    monkeypatch.setattr(LL, "require_go", no_go)
    with pytest.raises(ProtectedDataError, match="m2l_look_go"):
        LL.claim(_freeze())
    assert not LL.marker().exists() and not sandbox["logged"]
    LL.claim(_freeze(), root=f"{LL.DRYRUN_ROOT}/x", register=False)       # a dry run needs none


def test_open_claim_needs_this_freeze_this_process(sandbox, monkeypatch):
    with pytest.raises(ProtectedDataError, match="open M2L/test claim"):
        LL.require_open_claim(_freeze())
    LL.claim(_freeze())
    with pytest.raises(ProtectedDataError):
        LL.require_open_claim(_freeze("b" * 64))
    monkeypatch.setattr(os, "getpid", lambda: 1)
    with pytest.raises(ProtectedDataError):
        LL.require_open_claim(_freeze())


def test_abort_closes_access_and_spends_the_look(sandbox):
    LL.claim(_freeze())
    LL.mark_aborted(_freeze(), "boom")
    assert (LL.look_dir() / "ABORTED.json").is_file()
    assert sandbox["logged"][-1]["metric"] == "look_aborted"
    with pytest.raises(ProtectedDataError):
        LL.require_open_claim(_freeze())
    with pytest.raises(ProtectedDataError, match="already claimed"):
        LL.claim(_freeze())


def test_check_rows_gate(sandbox, monkeypatch):
    assert LL.check_rows(np.zeros(3, bool))["n_protected"] == 0
    with pytest.raises(ProtectedDataError, match="training code"):
        LL.check_rows(np.ones(3, bool), allow_test=True, training=True)
    with pytest.raises(ProtectedDataError, match="--allow-test"):
        LL.check_rows(np.ones(3, bool))
    monkeypatch.setattr(LL, "FREEZE_FILE", Path("/nonexistent/FREEZE_orbit_L.json"))
    with pytest.raises(ProtectedDataError, match="does not exist"):
        LL.check_rows(np.ones(3, bool), allow_test=True)
    monkeypatch.setattr(LL, "load_freeze", lambda f=None: _freeze())
    with pytest.raises(ProtectedDataError, match="open M2L/test claim"):
        LL.check_rows(np.ones(3, bool), allow_test=True)
    LL.claim(_freeze())
    assert LL.check_rows(np.ones(3, bool), allow_test=True)["look"] == LL.LOOK


# ================================================================================================ sealing
def test_seal_requires_r17_columns_and_is_written_once(sandbox):
    LL.claim(_freeze())
    d = LL.look_dir() / "predictions"
    _cell(d / "cell_testL.parquet", [c for c in _required() if c != "atlas@u2i2"])
    with pytest.raises(ProtectedDataError, match="R-17"):
        LL.seal_predictions(d, freeze=_freeze(), required=_required())
    with pytest.raises(ProtectedDataError, match="R-17"):
        LL.seal_predictions(d, freeze=_freeze(), required=["atlas"])
    _cell(d / "cell_testL.parquet", _required())
    rec = LL.seal_predictions(d, freeze=_freeze(), required=_required())
    assert rec["n_files"] == 1 and oct(os.stat(d / "cell_testL.parquet").st_mode & 0o777) == "0o444"
    assert sandbox["logged"][-1]["metric"] == "predictions_sealed"
    with pytest.raises(ProtectedDataError, match="already sealed"):
        LL.seal_predictions(d, freeze=_freeze(), required=_required())
    with pytest.raises(ProtectedDataError):                    # access closes at sealing
        LL.require_open_claim(_freeze())
    assert LL.check_sealed() == d


def test_check_sealed_detects_changes_and_extras(sandbox):
    LL.claim(_freeze())
    d = LL.look_dir() / "predictions"
    _cell(d / "cell_testL.parquet", _required())
    LL.seal_predictions(d, freeze=_freeze(), required=_required())
    (d / "extra.json").write_text("{}")
    with pytest.raises(ProtectedDataError, match="unsealed"):
        LL.check_sealed()
    (d / "extra.json").unlink()
    os.chmod(d / "cell_testL.parquet", 0o644)
    _cell(d / "cell_testL.parquet", _required(), value=0.7)
    with pytest.raises(ProtectedDataError, match="modified"):
        LL.check_sealed()


def test_scored_look_cannot_be_rescored(sandbox, monkeypatch):
    LL.claim(_freeze())
    d = LL.look_dir() / "predictions"
    _cell(d / "cell_testL.parquet", _required())
    LL.seal_predictions(d, freeze=_freeze(), required=_required())
    LL.mark_scored({"n_labels": 0})
    with pytest.raises(ProtectedDataError, match="already scored"):
        LL.check_sealed()
    with pytest.raises(FileExistsError):
        _REAL["write"](LL.look_dir() / "SCORED.json", {})
    monkeypatch.setattr(LL, "scoring_rows", lambda exp: 3)
    with pytest.raises(ProtectedDataError, match="no re-scoring"):
        LL.require_no_scores(_freeze())


# ================================================================================================ freeze, stamps, go, pins
def test_load_freeze_refuses_other_files_and_candidates(tmp_path, monkeypatch):
    with pytest.raises(ProtectedDataError, match="only"):
        LL.load_freeze(tmp_path / "x.json")
    f = tmp_path / "FREEZE_orbit_L.json"
    monkeypatch.setattr(LL, "FREEZE_FILE", f)
    with pytest.raises(ProtectedDataError, match="does not exist"):
        LL.load_freeze()
    full = {k: {"x": 1} for k in LL.FREEZE_KEYS}
    full.update(created="t", look=LL.LOOK, data_version=LL.DATA_VERSION, split_sha256="s", scoring_code_sha256="c",
                environment={"x": 1}, status="CANDIDATE", authorised_by="lead", authorised="t", candidate_sha256="c")
    f.write_text(json.dumps({k: v for k, v in full.items() if k != "binding_mde"}))
    with pytest.raises(ProtectedDataError, match="lacks required keys"):
        LL.load_freeze()
    f.write_text(json.dumps(full))
    with pytest.raises(ProtectedDataError, match="CANDIDATE"):
        LL.load_freeze()
    full["status"] = "FROZEN"
    f.write_text(json.dumps(full))
    monkeypatch.setattr(LL, "CANDIDATE_FILE", tmp_path / "cand.json")
    with pytest.raises(ProtectedDataError, match="candidate_sha256"):
        LL.load_freeze()
    cand = {k: v for k, v in full.items() if k not in LL.AUTH_KEYS}
    cand["sealed_models"] = {"y": 2}
    (tmp_path / "cand.json").write_text(json.dumps(cand))
    full["candidate_sha256"] = hashlib.sha256((tmp_path / "cand.json").read_bytes()).hexdigest()
    f.write_text(json.dumps(full))
    with pytest.raises(ProtectedDataError, match="differs from the reviewed candidate"):
        LL.load_freeze()


def _ro_file(p: Path, text: str) -> str:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    os.chmod(p, 0o444)
    return hashlib.sha256(text.encode()).hexdigest()


def test_check_stamped(tmp_path):
    a = _ro_file(tmp_path / "a.md", "a")
    st = {str(tmp_path / "a.md"): a}
    assert LL.check_stamped(st, [str(tmp_path / "a.md")]) == st
    with pytest.raises(ProtectedDataError, match="lacks"):
        LL.check_stamped(st, [str(tmp_path / "a.md"), "docs/other.md"])
    os.chmod(tmp_path / "a.md", 0o644)
    with pytest.raises(ProtectedDataError, match="read-only"):
        LL.check_stamped(st, [])
    (tmp_path / "a.md").write_text("b")
    with pytest.raises(ProtectedDataError, match="changed"):
        LL.check_stamped(st, [])


def test_go_row_names_this_freeze_and_the_stamp_set(tmp_path, monkeypatch):
    rec = str(tmp_path / "rec.md")
    shas = {rec: _ro_file(tmp_path / "rec.md", "r")}
    reg = tmp_path / "registry.jsonl"
    fsha = _ro_file(tmp_path / "FREEZE_orbit_L.json", "{}")
    monkeypatch.setattr(LL, "FREEZE_REL", str(tmp_path / "FREEZE_orbit_L.json"))

    def row(**kw):
        base = {"id": "g1", "experiment": LL.GO_EXPERIMENT, "metric": LL.GO_METRIC,
                "extra": {"written_by": "lead", "sha256": {LL.FREEZE_REL: fsha, **shas}}}
        base["extra"].update(kw)
        return json.dumps(base) + "\n"
    fz = {"_sha256": fsha, "stamped_sha256": shas}
    reg.write_text("")
    with pytest.raises(ProtectedDataError, match="m2l_look_go"):
        LL.require_go(fz, reg)
    reg.write_text(row(written_by="m2"))
    assert not LL.go_rows(fsha, shas, reg)
    reg.write_text(row(sha256={LL.FREEZE_REL: "e" * 64, **shas}))      # another FREEZE
    assert not LL.go_rows(fsha, shas, reg)
    reg.write_text(row(sha256={LL.FREEZE_REL: fsha}))                  # the stamp set missing
    assert not LL.go_rows(fsha, shas, reg)
    reg.write_text(row())
    assert LL.require_go(fz, reg)["id"] == "g1"
    os.chmod(tmp_path / "rec.md", 0o644)
    (tmp_path / "rec.md").write_text("changed")                         # a stamped file changed after the go
    assert not LL.go_rows(fsha, shas, reg)


def test_data_pins_verified(tmp_path, monkeypatch):
    monkeypatch.setattr(LL, "DATA_PIN_SPECS", {"x": ("RUNS:pinme", ["*.bin"])})
    (paths.RUNS_ROOT / "pinme").mkdir(parents=True)
    (paths.RUNS_ROOT / "pinme" / "a.bin").write_bytes(b"1")
    fz = {"data_pins": LL.make_data_pins()}
    assert LL.verify_data_pins(fz)
    with pytest.raises(ProtectedDataError, match="no pin"):
        LL.verify_data_pins({"data_pins": {}})
    (paths.RUNS_ROOT / "pinme" / "a.bin").write_bytes(b"2")
    with pytest.raises(ProtectedDataError, match="content changed"):
        LL.verify_data_pins(fz)


# ================================================================================================ binding MDE
def _binding(conf=None, edit=None):
    out = {}
    for t in CLL.FAMILY:
        se = {c: 0.5 for c in CLL.CLAIM_COMPARATORS[t]}
        m = {c: CLL.mde80(se[c], 200, CLL.B_TEST[t]) for c in se}
        worst = max(m.values())
        out[t] = {"se": se, "n_blocks_val": 200, "b_test": CLL.B_TEST[t], "mde80": m,
                  "committed_effect": CLL.EFFECTS[t], "confirmatory": worst <= CLL.EFFECTS[t] if conf is None else conf}
    if edit:
        edit(out)
    return {"binding_mde": out}


def test_binding_status_is_rederived():
    st = CLL.binding_status(_binding())
    assert {t: v["status"] for t, v in st.items()} == {"chla": "confirmatory", "secchi": "confirmatory"}
    assert CLL.mde80(1.0, 100, 245) == pytest.approx((2.241402727604947 + 0.8416) * 10 / 245 ** 0.5)
    with pytest.raises(CLL.ClaimError, match="confirmatory="):
        CLL.binding_status(_binding(conf=False))
    with pytest.raises(CLL.ClaimError, match="does not follow"):
        CLL.binding_status(_binding(edit=lambda b: b["chla"]["mde80"].update(hanly=0.1)))
    with pytest.raises(CLL.ClaimError, match="exactly the claim comparators"):
        CLL.binding_status(_binding(edit=lambda b: [b["secchi"][k].pop("rubin") for k in ("se", "mde80")]))
    with pytest.raises(CLL.ClaimError, match="fixed"):
        CLL.binding_status(_binding(edit=lambda b: b["chla"].update(b_test=200)))
    big = _binding(edit=lambda b: [b["chla"]["se"].update(hanly=50.0), b["chla"]["mde80"].update(
        hanly=CLL.mde80(50.0, 200, 245)), b["chla"].update(confirmatory=False)])
    st = CLL.binding_status(big)
    assert st["chla"]["status"] == "descriptive" and st["chla"]["driving_comparator"] == "hanly"


def test_sealed_columns_need_exactly_the_q1_set():
    cols = CLL.sealed_columns(SEALED)
    assert {"cmp:hanly", "cmp:rubin", "cmp:r10", "atlas@unit2", "atlas@u2i2", "v1zs", "v1zs@s1"} <= set(cols)
    bad = {**SEALED, "comparators": {"chla": list(CLL.CLAIM_COMPARATORS["chla"][:-1]),
                                     "secchi": list(CLL.CLAIM_COMPARATORS["secchi"])}}
    with pytest.raises(CLL.ClaimError):
        CLL.sealed_columns(bad)
    with pytest.raises(CLL.ClaimError):
        CLL.sealed_columns({**SEALED, "v1_zero_shot_networks": 0})
    assert CLL.CLAIM_COMPARATORS["chla"] == ("gbm_pooled", "gbm_viewA", "gbm_hist", "mdn_b_acolite", "mdn_b_hist",
                                             "r10", "hanly")
    assert CLL.CLAIM_COMPARATORS["secchi"] == CLL.CLAIM_COMPARATORS["chla"] + ("rubin",)


# ================================================================================================ estimands, label rule
def _table(n_blocks=30, per_block=14, gap=0.12, seed=1, worse_unit=None, nat_bad=None, drop_nan=False):
    """Synthetic sealed table: Atlas errors ~ N(0, 0.05), comparators ~ N(0, 0.05 + gap)."""
    rng = np.random.default_rng(seed)
    out = []
    for t in CLL.TARGETS:
        n = n_blocks * per_block
        blocks = np.repeat([f"b{i}" for i in range(n_blocks)], per_block)
        rank = np.tile(np.arange(per_block), n_blocks)
        y = rng.normal(1.0, 0.5, n)
        f = {"target": t, "row_id": [f"{t}{i}" for i in range(n)], "block": blocks, "waterbody": blocks,
             "sensor": np.where(rank % 2, "L8", "L5"), "sensor_group": np.where(rank % 2, "L8/9", "L5/7"),
             "source_stratum": np.where(rank % 3 == 0, "wqp_site_date", "other"),
             "drawn": rank < 10 if t in CLL.FAMILY else False, "o42_touched": rank == 13, "y": y}
        for c in CLL.member_columns():
            f[c] = y + rng.normal(0, 0.05, n)
        if worse_unit:
            f[worse_unit] = y + rng.normal(0, 0.5, n)
        for c in CLL.ALL_COMPARATORS:
            on = t in CLL.FAMILY and c in CLL.CLAIM_COMPARATORS[t]
            f[CLL.cmp_col(c)] = y + rng.normal(0, 0.05 + gap, n) if on else np.nan
        for c in CLL.v1zs_columns(2):
            f[c] = y + rng.normal(0, 0.3, n)
        d = pd.DataFrame(f)
        if nat_bad and t == nat_bad[0]:                        # ONE comparator is exact on the non-drawn rows only
            m = ~d.drawn.to_numpy()
            d.loc[m, CLL.cmp_col(nat_bad[1])] = d.loc[m, "y"]
        if drop_nan and t == "chla":
            d.loc[d.index[0], CLL.cmp_col("hanly")] = np.nan
        out.append(d)
    return pd.concat(out, ignore_index=True)


STATUS = {t: {"status": "confirmatory"} for t in CLL.FAMILY}


def test_estimands_primary_is_the_labelled_drawn_rows():
    tab = _table()
    tab.loc[(tab.target == "chla") & tab.drawn & (tab.block == "b0"), "y"] = np.nan    # drawn, no label (Q10)
    p = CLL.endpoint_rows(tab, "chla", "primary")
    n = CLL.endpoint_rows(tab, "chla", "natural")
    assert len(p) == 29 * 10 and "b0" not in set(p.block) and len(n) == 30 * 14 - 10
    assert p.drawn.all() and np.isfinite(p.y).all()
    assert len(CLL.endpoint_rows(tab, "chla", "natural", exclude_touched=True)) == 30 * 13 - 10
    with pytest.raises(CLL.ClaimError):
        CLL.endpoint_rows(tab, "tss", "primary")
    assert CLL.check_primary_cap(p) == 29


def test_primary_cap_and_no_replacement():
    g = pd.DataFrame({"row_id": [str(i) for i in range(11)], "block": ["b"] * 11})
    with pytest.raises(CLL.ClaimError, match="> k"):
        CLL.check_primary_cap(g)
    g = pd.DataFrame({"row_id": ["1", "1"], "block": ["b", "c"]})
    with pytest.raises(CLL.ClaimError, match="twice"):
        CLL.check_primary_cap(g)
    assert CLL.K_CAP == 10                                   # §6.4: k = 10 per role block
    tab = _table()
    ch = tab.index[tab.target == "chla"]
    tab.loc[ch[np.arange(len(ch)) % 14 == 10], "drawn"] = True               # rank 10 drawn too: 11 per block
    with pytest.raises(CLL.ClaimError, match="11 primary rows > k = 10"):
        CLL.family(tab, STATUS, n_boot=50)


def test_label_when_every_condition_holds_and_holm_divisor_two():
    fam = CLL.family(_table(), STATUS, n_boot=200)
    assert fam["labels"] == ["chla", "secchi"] and fam["divisor"] == 2 and fam["n_hypotheses"] == 2
    for t in CLL.FAMILY:
        e = fam["endpoints"][t]
        p = e["primary"]["p_counted"]
        assert e["holm"]["p_holm"] >= p and e["holm"]["p_holm"] <= min(1.0, 2 * max(
            fam["endpoints"][x]["primary"]["p_counted"] for x in CLL.FAMILY))
        assert set(e["primary"]["pairs"]) == set(CLL.CLAIM_COMPARATORS[t])
        assert e["primary"]["p_iu"] == max(pr["p_value"] for pr in e["primary"]["pairs"].values())
    from sentinel.models.orbit_v2 import claims as CL
    one = CL.holm({"chla": 0.02}, CLL.DIVISOR)
    assert one["chla"]["p_holm"] == pytest.approx(0.04) and one["chla"]["rejected"]
    two = CL.holm({"chla": 0.02, "secchi": 0.03}, CLL.DIVISOR)
    assert two["chla"]["p_holm"] == pytest.approx(0.04) and two["secchi"]["p_holm"] == pytest.approx(0.04)
    assert not CL.holm({"chla": 0.026}, CLL.DIVISOR)["chla"]["rejected"]


def test_no_label_when_natural_point_difference_not_negative_for_one_comparator():
    fam = CLL.family(_table(per_block=30, nat_bad=("chla", "gbm_viewA")), STATUS, n_boot=200)
    e = fam["endpoints"]["chla"]
    assert e["holm"]["rejected"] and e["primary"]["per_seed"]["passed"]
    assert e["natural"]["pairs"]["gbm_viewA"]["diff"] >= 0 and not e["natural_all_negative"]
    others = [c for c in CLL.CLAIM_COMPARATORS["chla"] if c != "gbm_viewA"]
    assert all(e["natural"]["pairs"][c]["diff"] < 0 for c in others)      # review F-3: only one comparator fails
    assert fam["labels"] == ["secchi"]


def test_no_label_when_a_seed_unit_fails_the_per_seed_rule():
    fam = CLL.family(_table(worse_unit="atlas@unit1"), STATUS, n_boot=200)
    assert not fam["endpoints"]["chla"]["primary"]["per_seed"]["passed"] and fam["labels"] == []


def test_descriptive_status_no_label_holm_stays_two():
    st = {"chla": {"status": "descriptive"}, "secchi": {"status": "confirmatory"}}
    fam = CLL.family(_table(), st, n_boot=200)
    assert fam["labels"] == ["secchi"] and fam["n_hypotheses"] == 1 and fam["endpoints"]["chla"]["holm"] is None
    p = fam["endpoints"]["secchi"]["primary"]["p_counted"]
    assert fam["endpoints"]["secchi"]["holm"]["p_holm"] == pytest.approx(min(1.0, 2 * p))


def test_no_label_when_a_row_is_dropped_for_a_missing_prediction():
    fam = CLL.family(_table(drop_nan=True), STATUS, n_boot=200)
    e = fam["endpoints"]["chla"]
    assert e["natural"]["n_dropped_nonfinite"] == 1 and "chla" not in fam["labels"]
    # F-6 (confirmed by the lead): every other condition holds; the dropped row alone withholds the label
    assert e["confirmatory"] and e["holm"]["rejected"] and e["primary"]["per_seed"]["passed"] \
        and e["natural_all_negative"]


def test_no_label_when_primary_not_rejected():
    fam = CLL.family(_table(gap=0.0, n_blocks=12), STATUS, n_boot=200)
    assert fam["labels"] == []


def test_label_rule_truth_table():
    ok = dict(confirmatory=True, holm_rejected=True, per_seed_passed=True, natural_negative=True, n_dropped=0)
    assert CLL.label_rule(**ok)
    for k, v in (("confirmatory", False), ("holm_rejected", False), ("per_seed_passed", False),
                 ("natural_negative", False), ("n_dropped", 1)):
        assert not CLL.label_rule(**{**ok, k: v}), k


def test_o42_sensitivity_and_descriptive_blocks_never_label():
    tab = _table()
    s = CLL.o42_sensitivity(tab, STATUS, n_boot=100)
    assert s["labels"] == [] and s["n_hypotheses"] == 0
    assert s["n_touched_scored"]["chla"] == {"primary": 0, "natural": 30}
    st = CLL.strata(tab, 2)
    assert {r["stratum"] for r in st} == {"sensor=L5/7", "sensor=L8/9", "source=wqp_site_date", "source=other"}
    d = CLL.descriptive_scores(tab, 2, n_boot=50)
    assert set(d.target) == set(CLL.TARGETS) and not d.claim_comparator.any()
    assert {"v1zs", "v1zs@s0", "atlas"} <= set(d.model)


# ================================================================================================ the look script
def test_b_other_than_10000_refused_in_the_real_look(tmp_path):
    assert CLL.N_BOOT == 10_000
    with pytest.raises(SystemExit, match="B = 10000"):
        S.main(["--n-boot", "200"])
    tab = _table()
    d = tmp_path / "p"
    d.mkdir()
    tab.to_parquet(d / "cell_testL.parquet")
    (d / "predict.json").write_text("{}")
    with pytest.raises(SystemExit, match="refused"):
        S.score(d, {"sealed_models": SEALED}, STATUS, "testL", 200, dry=False)


def test_real_look_needs_allow_test_and_dry_run_takes_neither(monkeypatch):
    with pytest.raises(SystemExit, match="neither"):
        S.main(["--dry-run", "x", "--allow-test"])
    monkeypatch.setattr(S.LL, "load_freeze", lambda: {"_sha256": "f" * 64})
    with pytest.raises(SystemExit, match="--allow-test"):
        S.main([])


class _Run:
    def __init__(self, *a, **k):
        self.notes = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def note(self, x):
        self.notes.append(x)

    def metric(self, *a):
        pass


def test_script_aborts_the_look_on_any_failure_inside_the_claim(monkeypatch, tmp_path):
    fz = {"_sha256": "dryrun:z", "_path": None, "data_version": LL.DATA_VERSION, "_binding_status": STATUS,
          "sealed_models": SEALED}
    monkeypatch.setattr(S, "dry_freeze", lambda c, label: (fz, []))
    monkeypatch.setattr(S, "check_artifacts", lambda f: {})
    monkeypatch.setattr(S, "TrainingRun", _Run)
    monkeypatch.setattr(S, "load_dev", lambda: (None, None, {}, None))
    monkeypatch.setattr(S, "setup_device", lambda gpu: ("cpu", {"type": "cpu (synthetic test)"}))
    from sentinel.models.orbit_v3 import atlas_data as AD

    def boom(*a, **k):
        raise RuntimeError("boom inside the claim")
    monkeypatch.setattr(AD, "assemble", boom)
    with pytest.raises(RuntimeError, match="boom"):
        S.main(["--dry-run", "z"])
    d = LL.look_dir(LL.LOOK, f"{LL.DRYRUN_ROOT}/z")
    assert (d / "ABORTED.json").is_file() and (d / "TEST_LOOK.json").is_file()
    with pytest.raises(ProtectedDataError, match="already claimed|not empty"):
        LL.claim(fz, root=f"{LL.DRYRUN_ROOT}/z", register=False)


def test_score_and_e1_registration(tmp_path):
    tab = _table()
    tss = tab.index[tab.target == "tss"]
    tab.loc[tss[5:], "v1zs@s1"] = np.nan                                 # 5 rows < the floor: a declared skip
    d = tmp_path / "p"
    d.mkdir()
    tab.to_parquet(d / "cell_testL.parquet")
    (d / "predict.json").write_text(json.dumps({"q10_unlabelled": {"chla": {"drawn": 300}}, "o42_touched": {}}))
    res = S.score(d, {"sealed_models": SEALED}, STATUS, "testL", 100, dry=True)
    assert res["summary"]["n_labels"] == 2 and "Holm divisor 2" in res["summary"]["counts_sentence"]
    reg = S.build_registration(res, {"data_version": LL.DATA_VERSION, "_sha256": "f" * 64}, tmp_path / "out")
    assert any(s["kind"] == "descriptive_mdsa" for s in reg.skips)
    logged = []
    n = reg.write(lambda **k: logged.append(k), model="orbit_v3_test_look_l", split="s")
    assert n == len(logged) and logged[-1]["metric"] == "n_skipped_cells"
    assert all(np.isfinite(r["value"]) for r in logged)
    lab = [r for r in logged if r["metric"] == "n_labels"][0]
    assert lab["value"] == 2.0 and lab["experiment"] == "orbit_TEST_L_dev_v6a"
    with pytest.raises(Exception, match="already written"):
        reg.write(lambda **k: None, model="m", split="s")


# ================================================================================================ dry-run parity
def _parity_fixture(tmp_path, atlas_off=0.0, bundle_off=0.0, d3_off=0.0):
    n = 6
    keys = np.array([str(100 + i) for i in range(n)])
    df = pd.DataFrame({"kind": "aq", "key": keys})
    tab = SimpleNamespace(df=df)
    rng = np.random.default_rng(0)
    mu = rng.normal(1, 0.3, (n, 2, 1))
    nets, atlas = {}, {}
    for u in range(3):
        for i in range(3):
            dd = tmp_path / "atlas" / f"u{u}i{i}"
            dd.mkdir(parents=True)
            np.savez(dd / "preds.npz", kind=np.array(["dev", *["aq"] * n]), key=np.array(["x", *keys]),
                     w=np.ones((n + 1, 2, 1), np.float32), mu=np.concatenate([np.zeros((1, 2, 1)), mu]).astype(
                         np.float32), sg=np.full((n + 1, 2, 1), 0.1, np.float32), targets=np.array(["chla", "secchi"]))
            nets[(u, i)] = (np.ones((n, 2, 1)), mu + atlas_off, np.full((n, 2, 1), 0.1))
            atlas[(u, i)] = dd
    bundle = {t: {c: rng.normal(1, 0.3, n) for c in CLL.BUNDLE_COMPARATORS} for t in CLL.FAMILY}
    broot = tmp_path / "bundle"
    broot.mkdir()
    np.savez(broot / "val_preds.npz", kind=np.array(["aq"] * n), key=keys[::-1],
             **{f"pred_{t}__{c}": v[::-1] for t, cs in bundle.items() for c, v in cs.items()})
    bundle["chla"]["gbm_hist"] = bundle["chla"]["gbm_hist"] + bundle_off
    d3, nat = {}, {}
    for k in S.D3_MODELS:
        dd = tmp_path / "d3" / k
        dd.mkdir(parents=True)
        pr = rng.uniform(1, 5, n)
        pd.DataFrame({"matchup_id": keys.astype(np.int64)[:4], "pred": pr[:4]}).to_parquet(dd / "k2_preds.parquet")
        nat[k] = pr + d3_off
        d3[k] = dd
    info = {"atlas": atlas, "bundle_root": broot, "d3": d3}
    p = {"targets": ["chla", "secchi"], "nets": nets, "bundle": bundle, "d3_natural": nat}
    return info, tab, np.arange(n), p


def test_dry_run_parity_passes_on_equal_predictions(tmp_path):
    info, tab, rows, p = _parity_fixture(tmp_path)
    rec = S.parity(info, tab, rows, p)
    assert max(rec["atlas"].values()) < 1e-6 and rec["d3"]["hanly_chla"]["n"] == 4


@pytest.mark.parametrize("kw,match", [({"atlas_off": 3e-3}, "atlas"), ({"bundle_off": 1e-12}, "bundle"),
                                      ({"d3_off": 1e-12}, "D3")])
def test_dry_run_parity_refuses_differences(tmp_path, kw, match):
    info, tab, rows, p = _parity_fixture(tmp_path, **kw)
    with pytest.raises(SystemExit, match=match):
        S.parity(info, tab, rows, p)


def test_dry_run_parity_tolerance_is_q12():
    assert S.ATLAS_PARITY_TOL == 2e-3


# ================================================================================================ the loader
def test_load_reads_nothing_without_the_open_claim(sandbox, monkeypatch):
    def never(*a, **k):
        raise AssertionError("a value reader ran before the claim")
    for name in ("aquacorr_labels", "read_wqp_results", "read_spectra", "pack_spectra"):
        monkeypatch.setattr(V, name, never)
    monkeypatch.setattr(TRL, "read_acq", never)
    prepared = SimpleNamespace(freeze_sha256="a" * 64, keys=None, index=None, drawn=None)
    with pytest.raises(ProtectedDataError, match="open M2L/test claim"):
        TRL.load(_freeze(), prepared)
    with pytest.raises(ProtectedDataError, match="open M2L/test claim"):
        TRL.read_rubin_means_l(_freeze(), [1], [1])
    LL.claim(_freeze())
    with pytest.raises(ProtectedDataError, match="another freeze"):
        TRL.load(_freeze(), SimpleNamespace(freeze_sha256="b" * 64))
    with pytest.raises(ProtectedDataError, match="outside the locked rows"):
        TRL.read_rubin_means_l(_freeze(), [1, 2], [1])


def test_load_passes_the_gate_before_any_value(sandbox, monkeypatch):
    seen = []
    monkeypatch.setattr(LL, "check_rows", lambda *a, **k: seen.append("gate") or {"n_protected": 0})
    monkeypatch.setattr(TRL, "read_acq", lambda *a, **k: seen.append("read"))
    LL.claim(_freeze())
    keys = pd.DataFrame({"matchup_id": [1, 2]})
    with pytest.raises(ProtectedDataError, match="gate"):
        TRL.load(_freeze(), SimpleNamespace(freeze_sha256="a" * 64, keys=keys, index={}, drawn=None))
    assert seen == ["gate"]


def test_v3_null_dates_dropped_before_the_merge():
    res = pd.DataFrame({"activity_start_date": ["2020-01-01", None, "nan", "2020-02-01"], "x": [1, 2, 3, 4]})
    out, n = TRL.drop_null_dates(res)
    assert n == 2 and list(out.x) == [1, 4]


def _wqp(rows):
    cols = ("site_id", "lat", "lon", "activity_start_date", "characteristic", "unit", "value", "variable")
    d = pd.DataFrame(rows, columns=cols)
    for c, v in (("censored", False), ("detection_limit", np.nan), ("result_id", 0), ("depth_m", 0.5),
                 ("activity_relative_depth", ""), ("status_class", "accepted"), ("time_utc", None)):
        d[c] = v
    d["result_id"] = np.arange(len(d))
    return d


def test_o42_touched_categories():
    """The review's V-1 case (A's chl-a daily median moves 7 -> 10) and a V-2 loss (B's only sample kept at A)."""
    lat, lon = 45.0, -93.0
    res = _wqp([("A", lat, lon, "2020-06-01", "Chlorophyll a", "ug/L", 4.0, "chla"),
                ("A", lat, lon, "2020-06-01", "Chlorophyll a, corrected for pheophytin", "ug/L", 10.0, "chla"),
                ("0B", lat + 0.0003, lon, "2020-06-01", "Chlorophyll a", "ug/L", 4.0, "chla"),
                ("C", lat, lon + 0.0004, "2020-07-01", "Secchi disk depth", "m", 2.0, "secchi"),
                ("0D", lat, lon + 0.0005, "2020-07-01", "Secchi disk depth", "m", 2.0, "secchi"),
                ("E", lat + 1, lon, "2020-08-01", "Chlorophyll a", "ug/L", 3.0, "chla")])
    rows = pd.DataFrame({"matchup_id": [1, 2, 3], "site_norm": ["A", "C", "E"],
                         "dkey": ["20200601", "20200701", "20200801"], "wqp_site_date": [True, True, True]})
    wl, _ = V.wqp_label_rules(res)
    a = wl.set_index("site_id")
    assert a.loc["A", "chla"] == pytest.approx(10.0)                    # after the merge
    t = TRL.o42_touched(res, rows, wl)
    got = {(int(m), tt): c for m, tt, c in zip(t.matchup_id, t.target, t.category)}
    assert got == {(1, "chla"): "changed", (2, "secchi"): "lost"}
    l0, _ = V.wqp_label_rules(res.assign(lat=np.nan, lon=np.nan))        # the "no merge" baseline
    assert l0.set_index("site_id").loc["A", "chla"] == pytest.approx(7.0)


def test_label_rows_wqp_if_site_date_else_aquacorr():
    keys = pd.DataFrame({k: [None, None] for k in TRL.KEEP_KEYS})
    keys["matchup_id"] = [1, 2]
    keys["date_insitu"] = ["2020-06-01", "2020-06-02"]
    flags = pd.DataFrame({"matchup_id": [1, 2], "site_norm": ["A", "B"], "dkey": ["20200601", "20200602"],
                          "wqp_site_date": [True, False]})
    aq = pd.DataFrame({"matchup_id": [1, 2], **{t: [1.0, 2.0] for t in TRL.TARGETS}})
    wl = pd.DataFrame({"site_id": ["A", "B"], "dkey": ["20200601", "20200602"],
                       **{t: [9.0, 8.0] for t in TRL.TARGETS}})
    wl.loc[0, "secchi"] = np.nan
    r = TRL.label_rows(keys, flags, aq, wl).set_index("matchup_id")
    assert r.loc[1, "chla"] == 9.0 and np.isnan(r.loc[1, "secchi"]) and r.loc[2, "chla"] == 2.0
    assert list(r.label_source) == ["wqp_v2", "aquacorr"]


def test_unlabelled_drawn_rows_counted_per_block_not_replaced():
    rows = pd.DataFrame({"matchup_id": [1, 2, 3, 4], **{c: [1, 1, 1, 0] for c in TRL.PRESENCE.values()},
                         "chla": [1.0, np.nan, np.nan, 2.0], "secchi": [1.0] * 4, "tss": [np.nan] * 4,
                         "turbidity": [np.nan] * 4})
    drawn = pd.DataFrame({"target": ["chla"] * 3, "role_block": ["b1", "b1", "b2"], "matchup_id": [1, 2, 3]})
    q = TRL.unlabelled_counts(rows, drawn)
    assert q["chla"]["drawn"] == 3 and q["chla"]["drawn_labelled"] == 1
    assert q["chla"]["drawn_unlabelled_per_block"] == {"b1": 1, "b2": 1}
    assert q["chla"]["eligible"] == 3 and q["chla"]["eligible_labelled"] == 1


def test_extend_v6_contiguous_and_disjoint():
    v6 = {"rows": pd.DataFrame({"matchup_id": [10, 11]}), "acq": pd.DataFrame({"matchup_id": [10, 11, 12]}),
          "targets": pd.DataFrame({"t": [0, 1], "kind": ["aq", "aq"], "key": ["10", "11"]}),
          "history": pd.DataFrame({"t": np.array([0], np.int32), "member": [12], "slot": [0], "dt_days": [5]}),
          "view_a": pd.DataFrame()}
    app = {"rows": pd.DataFrame({"matchup_id": [20]}), "acq": pd.DataFrame({"matchup_id": [20, 21]}),
           "targets": pd.DataFrame({"t": [0], "kind": ["aq"], "key": ["20"]}),
           "history": pd.DataFrame({"t": [0], "member": [21], "slot": [0], "dt_days": [-4]})}
    out = TRL.extend_v6(v6, app)
    assert list(out["targets"].t) == [0, 1, 2] and list(out["history"].t) == [0, 2]
    assert out["appendix_t"] == (2, 3)
    bad = {**app, "acq": pd.DataFrame({"matchup_id": [20, 12]})}
    with pytest.raises(ProtectedDataError, match="store"):
        TRL.extend_v6(v6, bad)
    with pytest.raises(ProtectedDataError, match="row id"):
        TRL.extend_v6(v6, {**app, "rows": pd.DataFrame({"matchup_id": [10]})})


def _keys(**kw):
    n = len(kw["matchup_id"])
    base = {"sensor": ["L8"] * n, "passed_qc": [True] * n, "region": ["US_conus_x"] * n,
            "buffer_excluded": [False] * n, "role": ["test"] * n, "source": ["AquaSat"] * n,
            "mgrs_tile": [None] * n, "lat": [40.0] * n, "lon": [-100.0] * n, "date": ["2020-01-01"] * n,
            "waterbody": ["w"] * n}
    base.update(kw)
    x = pd.DataFrame(base)
    x["date"] = pd.to_datetime(x.date)
    x["dkey"] = V.dkey_of(x.date)
    from sentinel.models.orbit import split as SP
    x["tblock"] = SP.time_block(x.date.to_numpy())
    return x


def test_member_mask_mirrors_dev_v6a_rules_with_role_test():
    x = _keys(matchup_id=list(range(1, 10)),
              sensor=["L8", "L8", "L8", "S2A", "L5", "L8", "L8", "L8", "S2B"],
              role=["test", "train", "test", "test", "test", "test", "test", "test", "test"],
              source=["AquaSat", "AquaSat", "GLORIA x", "AquaSat", "AquaSat", "AquaSat", "AquaSat", "AquaSat",
                      "AquaSat"],
              mgrs_tile=[None, None, None, "15TVL", None, None, None, None, "15TWL"],
              lat=[40.0, 40.0, 40.0, 40.0, 41.0, 30.0, 40.0, 40.0, 40.0],
              date=["2020-01-01"] * 6 + ["2024-02-01", "2020-01-02", "2020-01-01"])
    ts_keys = {"15TVL|20200101"}
    ts_pts = pd.DataFrame({"lat": [41.5], "lon": [-100.0], "dkey": ["20200101"]})     # ~55 km from row 5 (L5)
    sonde = pd.DataFrame({"lat": [30.0], "lon": [-100.0005]})                          # ~40 m from row 6
    m, c = TRL.member_mask(x, ts_keys, ts_pts, sonde)
    # 1 in; 2 train role; 3 GLORIA; 4 S2 Test-S scene key; 5 Landsat 160 km same date; 6 sonde; 7 2024; 8, 9 in
    assert list(x.matchup_id[m]) == [1, 8, 9]
    assert c["excluded_gloria"] == 1 and c["excluded_testS_scene_key_s2"] == 1
    assert c["excluded_testS_scene_160km_landsat"] == 1 and c["excluded_reserved_sonde_100m"] == 1
    m_train, _ = TRL.member_mask(x, ts_keys, ts_pts, sonde, role="train")
    assert list(x.matchup_id[m_train]) == [2]


def test_partner_stations_q9_any_role():
    st = pd.DataFrame({"site_id": ["A", "B", "C", "D"], "lat": [40.0, 40.0003, 40.5, 40.0],
                       "lon": [-100.0, -100.0, -100.0, -100.0006]})
    us = pd.DataFrame({"site_norm": ["A", "C"], "lat": [40.0, 40.5], "lon": [-100.0, -100.0]})
    out, c = TRL.partner_stations(st, us, {"A"})
    assert list(out.site_id) == ["A", "B", "D"] and c["n_partner_stations"] == 3


def test_build_index_keys_only_and_history_rules():
    x = _keys(matchup_id=[1, 2, 3, 4, 5], date=["2020-01-01", "2020-01-02", "2020-01-10", "2020-03-01",
                                                "2021-01-01"],
              waterbody=["w", "w", "w", "w", "v"], block=["b"] * 5, in_lake=[True] * 5,
              site_id=["s1", "s2", "s3", "s4", "s5"])
    x["site_norm"] = x.site_id
    ts = pd.DataFrame({"lat": [], "lon": [], "dkey": []})
    idx = TRL.build_index([1, 3], x, set(), ts, pd.DataFrame({"lat": [], "lon": []}),
                          pd.DataFrame({"site_id": ["s1"], "lat": [40.0], "lon": [-100.0]}), {"s1|20200101"})
    h = idx["history"]
    t1 = h[h.t == 0].sort_values("slot")
    assert list(t1.member) == [3, 4]                     # |Δt| >= 3 d (2 is 1 day away), same water body only
    assert list(idx["targets"].matchup_id) == [1, 3] and list(idx["flags"].wqp_site_date) == [True, False]
    assert idx["record"]["label_values_read"] is False and idx["record"]["keys_only"] is True
    # review F-4 (P1 d): target 1's members include locked row 3, and target 3's include locked row 1
    assert idx["record"]["n_targets_with_locked_members"] == 2 and idx["record"]["n_links_to_locked_members"] == 2
    with pytest.raises(ProtectedDataError, match="locked ids"):
        TRL.build_index([1, 99], x, set(), ts, pd.DataFrame({"lat": [], "lon": []}),
                        pd.DataFrame({"site_id": [], "lat": [], "lon": []}), set())


# ------------------------------------------------------------------------------------ lock / draw / prepare
def _fake_draw(tmp_path, monkeypatch, *, tamper=False):
    keys = pd.DataFrame({"matchup_id": np.arange(1, 25), "block": np.repeat(["b1", "b2"], 12),
                         "chla_n_same_day": 1, "sdd_n_same_day": 1, "date_insitu": "2020-01-01"})
    DS = _load_script("draw_t", "scripts/data/orbitv3_testL_draw.py")
    drawn = DS.draw(keys)
    text = DS.csv_text(drawn)
    csv = tmp_path / "draw.csv"
    csv.write_text(text + ("x" if tamper else ""))
    rec = tmp_path / "draw.json"
    rec.write_text(json.dumps({"csv_sha256": hashlib.sha256(text.encode()).hexdigest(), "label_values_read": False}))
    draw = {"csv": str(csv), "csv_sha256": hashlib.sha256(text.encode()).hexdigest(), "record": str(rec),
            "record_sha256": hashlib.sha256(rec.read_bytes()).hexdigest(), "pin_row": "p1",
            "pin_experiment": LL.DRAW["pin_experiment"]}
    monkeypatch.setattr(LL, "DRAW", draw)
    monkeypatch.setattr(LL, "LOCK", {**LL.LOCK, "n_ids": 24})
    monkeypatch.setattr(DS, "locked_keys", lambda LS: (keys, {"x": 1}))
    monkeypatch.setattr(DS, "load_lock_module", lambda: None)
    reg = [{"id": "p1", "experiment": draw["pin_experiment"], "extra": {"csv_sha256": draw["csv_sha256"],
                                                                      "record_sha256": draw["record_sha256"]}},
           {"id": LL.LOCK["registry_row"], "experiment": TRL.LOCK_EXPERIMENT,
            "extra": {"ids_sha256": LL.LOCK["ids_sha256"], "lock_sha256": LL.LOCK["record_sha256"]}}]
    return DS, reg, keys


def test_verify_draw_rederives_and_compares(tmp_path, monkeypatch):
    DS, reg, keys = _fake_draw(tmp_path, monkeypatch)
    k, drawn, rec = TRL.verify_draw(DS, reg)
    assert rec["n_drawn"] == {"chla": 20, "secchi": 20} and drawn.groupby(["target", "role_block"]).size().max() == 10
    with pytest.raises(ProtectedDataError, match="pin"):
        TRL.verify_draw(DS, reg[1:])
    keys.loc[0, "date_insitu"] = None
    with pytest.raises(ProtectedDataError, match="V-3"):
        TRL.verify_draw(DS, reg)


def test_verify_draw_refuses_a_changed_draw_file(tmp_path, monkeypatch):
    DS, reg, _ = _fake_draw(tmp_path, monkeypatch, tamper=True)
    with pytest.raises(ProtectedDataError, match="byte-identical"):
        TRL.verify_draw(DS, reg)


def _index_for(keys):
    ids = keys.matchup_id.to_numpy(np.int64)
    return {"targets": pd.DataFrame({"t": np.arange(len(ids)), "matchup_id": ids, "date": ["2020-01-01"] * len(ids)}),
            "history": pd.DataFrame({"t": [0], "member": [999], "slot": [0], "dt_days": [4]}),
            "members": pd.DataFrame({"matchup_id": [999]}),
            "flags": pd.DataFrame({"matchup_id": ids, "wqp_site_date": False}),
            "stations": pd.DataFrame({"site_id": ["s"]}), "record": {}}


def test_prepare_keys_only_and_rederived_index(tmp_path, monkeypatch):
    def never(*a, **k):
        raise AssertionError("a value reader ran in prepare")
    for name in ("aquacorr_labels", "read_wqp_results", "read_spectra", "pack_spectra"):
        monkeypatch.setattr(V, name, never)
    monkeypatch.setattr(TRL, "read_acq", never)
    DS, reg, keys = _fake_draw(tmp_path, monkeypatch)
    idx = _index_for(keys)
    p = TRL.prepare({"_sha256": "f" * 64}, registry=reg, DS=DS, index=idx, rebuild=lambda ids, log: idx,
                    log=lambda *a: None)
    assert p.freeze_sha256 == "f" * 64 and p.rederived
    other = {**idx, "history": idx["history"].assign(slot=1)}
    with pytest.raises(ProtectedDataError, match="re-derivation"):
        TRL.prepare({"_sha256": "f" * 64}, registry=reg, DS=DS, index=idx, rebuild=lambda ids, log: other,
                    log=lambda *a: None)
    bad = {**idx, "targets": idx["targets"].iloc[:-1]}
    with pytest.raises(ProtectedDataError, match="exactly the locked ids"):
        TRL.prepare({"_sha256": "f" * 64}, registry=reg, DS=DS, index=bad, rederive=False, log=lambda *a: None)


def test_read_index_checks_files_and_pin(tmp_path):
    d = paths.RUNS_ROOT / "orbit" / "v3" / "testL_history_index"
    d.mkdir(parents=True)
    files = {}
    for n in TRL.INDEX_FILES:
        pd.DataFrame({"a": [1]}).to_parquet(d / n)
        files[n] = hashlib.sha256((d / n).read_bytes()).hexdigest()
    (d / TRL.INDEX_RECORD).write_text(json.dumps({"keys_only": True, "label_values_read": False}))
    files[TRL.INDEX_RECORD] = hashlib.sha256((d / TRL.INDEX_RECORD).read_bytes()).hexdigest()
    spec = {"dir": "orbit/v3/testL_history_index", "files": files, "record": str(d / TRL.INDEX_RECORD),
            "pin_row": "ip"}
    reg = [{"id": "ip", "experiment": TRL.INDEX_PIN_EXPERIMENT, "extra": {"files": files}}]
    assert set(TRL.read_index(spec, reg)) == {"targets", "history", "members", "flags", "stations", "record"}
    with pytest.raises(ProtectedDataError, match="pin"):
        TRL.read_index(spec, [])
    os.chmod(d / "history.parquet", 0o644)
    pd.DataFrame({"a": [2]}).to_parquet(d / "history.parquet")
    with pytest.raises(ProtectedDataError, match="history.parquet"):
        TRL.read_index(spec, reg)


def test_history_index_script_never_writes_a_dry_run_under_runs_or_docs(tmp_path):
    H = _load_script("hidx_t", "scripts/data/orbitv3_testL_history_index.py")
    with pytest.raises(H.IndexError_):
        H.refuse_scratch(paths.RUNS_ROOT / "x")
    with pytest.raises(H.IndexError_):
        H.refuse_scratch(REPO / "docs" / "x")
    assert H.refuse_scratch(tmp_path / "ok") == tmp_path / "ok"


# ================================================================================================ review fixes F-1, F-4, F-5
def test_f1_stamp_set_holds_the_three_reviews():
    for r in ("reviews/orbit_r3_testL_draw_review_20261214.md", "reviews/orbit_r3_m2l_comparators_review_20261214.md",
              "reviews/orbit_v3_m2l_look_review_20261214.md"):
        assert "docs/preregistration/" + r in LL.STAMPED_REQUIRED
    assert "required_rows" in LL.FREEZE_KEYS
    assert set(LL.REQUIRED_ROWS) == {"434c7a51058c", "3933f7dfe43f", "79fd5fea4b0b"}


def _rows_registry(tmp_path):
    f = _ro_file(tmp_path / "code.py", "x = 1\n")
    req = {"p1": {"experiment": "e/pin", "metric": "pinned", "extra": {"sha256": "a" * 64}},
           "s1": {"experiment": LL.STAMP_EXPERIMENT, "metric": "stamp", "written_by": "lead",
                  "sha256": {str(tmp_path / "code.py"): f}}}
    by = {"p1": {"id": "p1", "experiment": "e/pin", "metric": "pinned", "extra": {"sha256": "a" * 64}},
          "s1": {"id": "s1", "experiment": LL.STAMP_EXPERIMENT, "metric": "stamp",
                 "extra": {"written_by": "lead", "sha256": {str(tmp_path / "code.py"): f}}}}
    return req, by


def test_f1_required_rows_checked(tmp_path):
    req, by = _rows_registry(tmp_path)
    assert set(LL.check_required_rows(by, req)) == {"p1", "s1"}
    with pytest.raises(ProtectedDataError, match="missing"):
        LL.check_required_rows({"s1": by["s1"]}, req)
    bad = json.loads(json.dumps(by))
    bad["p1"]["extra"]["sha256"] = "b" * 64
    with pytest.raises(ProtectedDataError, match="extra differs"):
        LL.check_required_rows(bad, req)
    bad = json.loads(json.dumps(by))
    bad["s1"]["extra"]["written_by"] = "m2"
    with pytest.raises(ProtectedDataError, match="lead's stamp"):
        LL.check_required_rows(bad, req)
    os.chmod(tmp_path / "code.py", 0o644)
    (tmp_path / "code.py").write_text("x = 2\n")
    with pytest.raises(ProtectedDataError, match="changed since the stamp"):
        LL.check_required_rows(by, req)


def test_f1_binding_mde_stamp_row_and_freeze_row_list(tmp_path):
    fz = {"binding_mde_record": {"path": "docs/x.json", "sha256": "c" * 64, "stamp_row": "bm1"}}
    good = {"bm1": {"experiment": LL.STAMP_EXPERIMENT, "extra": {"written_by": "lead", "sha256": {"docs/x.json": "c" * 64}}}}
    assert LL.check_binding_stamp(fz, good) == "bm1"
    for by in ({}, {"bm1": {**good["bm1"], "extra": {"written_by": "m2", "sha256": {"docs/x.json": "c" * 64}}}},
               {"bm1": {**good["bm1"], "extra": {"written_by": "lead", "sha256": {"docs/x.json": "d" * 64}}}}):
        with pytest.raises(ProtectedDataError, match="binding-MDE stamp row"):
            LL.check_binding_stamp(fz, by)
    with pytest.raises(ProtectedDataError, match="none named"):
        LL.check_binding_stamp({"binding_mde_record": {"path": "docs/x.json", "sha256": "c" * 64}}, good)
    ids = LL.required_row_ids(fz)
    assert ids == {"434c7a51058c": "orbit_round3/d3rf_copy_pin", "3933f7dfe43f": LL.STAMP_EXPERIMENT,
                   "79fd5fea4b0b": LL.STAMP_EXPERIMENT, "bm1": LL.STAMP_EXPERIMENT}


def test_f1_real_required_rows_hold_now():
    """The three fixed rows exist in the real registry with the pinned values (read only)."""
    assert set(LL.check_required_rows(LL._registry_by_id())) == set(LL.REQUIRED_ROWS)


def test_f4_disclosure_wording_is_the_leads():
    assert CLL.HISTORY_DISCLOSURE == (
        "History inputs may include the satellite spectra of other acquisitions of the same water body from the test "
        "period, earlier or later by at least 3 days (dev_v6a's rule); no in-situ label enters any input. The Test-L "
        "claim is therefore for archive (retrospective) retrieval, not real-time estimation.")
    assert CLL.HISTORY_DISCLOSURE in S.DISCLOSURES
    src = "".join((REPO / f).read_text() for f in NEW_FILES)
    assert "earlier in-situ label" not in src


def test_f5_cpu_refused_and_gpu_2_never_used(monkeypatch):
    with pytest.raises(SystemExit, match="--gpu"):
        S.setup_device(False)
    monkeypatch.setattr(S.PL, "setup_gpu", lambda name, **k: 2)
    with pytest.raises(SystemExit, match="offered GPU 2, which this look never uses"):
        S.setup_device(True)
    monkeypatch.setattr(S, "load_dev", lambda: (_ for _ in ()).throw(AssertionError("must refuse earlier")))
    monkeypatch.setattr(S, "dry_freeze", lambda c, label: ({"_sha256": "dryrun:z", "_binding_status": STATUS,
                                                            "data_version": LL.DATA_VERSION}, []))
    monkeypatch.setattr(S, "check_artifacts", lambda f: {})
    with pytest.raises(SystemExit, match="--gpu"):
        S.main(["--dry-run", "nogpu"])
    assert not LL.look_dir(LL.LOOK, f"{LL.DRYRUN_ROOT}/nogpu").exists()        # refused before the claim


# ================================================================================================ F-2: the real look, end to end
_L8 = [443, 483, 561, 655, 865, 1609, 2201]


def _e2e_world(tmp_path, monkeypatch):
    """Synthetic Test-L world: 8 role blocks (b1 holds 14 chl-a / Secchi rows > k, the others 8), test-role
    members, one train-role acquisition in the same water body (never a member), a WQP site-date block (b2) and an
    undated WQP result (V-3)."""
    rng = np.random.default_rng(5)
    blocks = ["b1"] * 14 + [f"b{j}" for j in range(2, 9) for _ in range(8)]
    n = len(blocks)
    ids = np.arange(1, n + 1)
    dates = pd.Timestamp("2018-01-01") + pd.to_timedelta(np.arange(n) * 5, "D")
    wb = [f"w{b}" for b in blocks]
    site = [f"S{i}" for i in ids]
    keys = pd.DataFrame({"matchup_id": ids, "site_id": site, "lat": 40.0 + np.arange(n) * 0.01, "lon": -100.0,
                         "date_insitu": dates.strftime("%Y-%m-%d"), "sensor": np.where(ids % 2, "L8", "L5"),
                         "source": "AquaSat", "waterbody": wb, "in_lake": True, "block": blocks, "role": "test",
                         "buffer_excluded": False, "chla_n_same_day": 1, "sdd_n_same_day": 1,
                         "tss_n_same_day": (ids % 3 == 0).astype(int), "turbidity_n_same_day": 0})
    mem_ids = np.arange(101, 111)
    x = _keys(matchup_id=list(ids) + list(mem_ids) + [200],
              sensor=list(keys.sensor) + ["L8"] * 10 + ["L8"],
              role=["test"] * (n + 10) + ["train"],
              lat=list(keys.lat) + [40.0] * 11,
              date=list(dates.strftime("%Y-%m-%d")) + [f"2018-0{1 + k % 8}-2{k % 8}" for k in range(10)] + ["2018-01-11"],
              waterbody=wb + ["wb1"] * 10 + ["wb1"])
    x["in_lake"], x["block"] = True, list(blocks) + ["b1"] * 11
    x["site_id"] = site + [f"M{i}" for i in mem_ids] + ["T200"]
    x["site_norm"] = x.site_id
    stations = pd.DataFrame({"site_id": [s for s, b in zip(site, blocks) if b == "b2"] + ["0P"],
                             "lat": [la for la, b in zip(keys.lat, blocks) if b == "b2"] + [keys.lat[blocks.index("b2")]],
                             "lon": -100.0})
    b2 = [i for i, b in enumerate(blocks) if b == "b2"]
    wqp_sd = {f"{site[i]}|{dates[i].strftime('%Y%m%d')}" for i in b2}
    nobox = pd.DataFrame({"lat": [], "lon": [], "dkey": []})
    sonde = pd.DataFrame({"lat": [], "lon": []})
    idx = TRL.build_index(ids, x, set(), nobox, sonde, stations, wqp_sd)
    assert 200 not in set(idx["members"].matchup_id)                   # the train-role acquisition is never a member
    # AquaCorr table (spectra + AquaCorr label columns) of the locked rows and the members
    allid = np.concatenate([ids, mem_ids])
    m = len(allid)
    y = {"chla": 10 ** rng.normal(1, 0.4, m), "sdd": 10 ** rng.normal(0.2, 0.2, m), "tss": 10 ** rng.normal(1, .3, m),
         "turbidity": np.full(m, np.nan)}
    aq = pd.DataFrame({"matchup_id": allid, "sensor": "L8", "date_satellite": pd.Timestamp("2018-01-01"),
                       "sza": 30.0, "vza": 5.0, "raa": 90.0, "window_valid_pixels": 9.0})
    aq.loc[:n - 1, "sensor"] = keys.sensor.to_numpy()
    for nm in _L8:
        for st in ("median", "std", "cv"):
            aq[f"rrs_{nm}_{st}"] = rng.uniform(0.001, 0.05, m)
    for c, u in (("chla", "ug/L"), ("sdd", "m"), ("tss", "mg/L"), ("turbidity", "NTU")):
        aq[f"{c}_value"], aq[f"{c}_n_same_day"], aq[f"{c}_srcflag"], aq[f"{c}_unit"] = y[c], 1, 0, u
    aq.loc[aq.matchup_id.isin([1, 2]), "chla_value"] = np.nan                       # drawn? then unlabelled (Q10)
    path = tmp_path / "aquacorr_matchups.parquet"
    aq.to_parquet(path)
    bands = {"L8": _L8, "L5": _L8[1:]}
    # WQP results of the b2 site-dates, plus an undated result at an own station and its 30 m partner (V-3)
    res = _wqp([(site[i], keys.lat[i], -100.0, dates[i].strftime("%Y-%m-%d"), "Chlorophyll a", "ug/L", 5.0 + i, "chla")
                for i in b2]
               + [(site[b2[0]], keys.lat[b2[0]], -100.0, None, "Chlorophyll a", "ug/L", 3.0, "chla"),
                  ("0P", keys.lat[b2[0]] + 0.0003, -100.0, None, "Chlorophyll a", "ug/L", 3.0, "chla")])
    return {"keys": keys, "x": x, "idx": idx, "aq": path, "bands": bands, "res": res, "ids": ids, "n": n,
            "wqp_sd": wqp_sd, "stations": stations}


def test_f2_real_look_on_synthetic_test_rows_runs_once(tmp_path, monkeypatch, sandbox):
    from functools import partial

    from sentinel.models.orbit_v3 import atlas_data as AD

    W_ = _e2e_world(tmp_path, monkeypatch)
    keys, idx = W_["keys"], W_["idx"]
    DS = _load_script("draw_e2e", "scripts/data/orbitv3_testL_draw.py")
    drawn = DS.draw(keys)
    text = DS.csv_text(drawn)
    (tmp_path / "draw.csv").write_text(text)
    (tmp_path / "draw.json").write_text(json.dumps({"csv_sha256": hashlib.sha256(text.encode()).hexdigest(),
                                                    "label_values_read": False}))
    draw = {"csv": str(tmp_path / "draw.csv"), "csv_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "record": str(tmp_path / "draw.json"),
            "record_sha256": hashlib.sha256((tmp_path / "draw.json").read_bytes()).hexdigest(),
            "pin_row": "p1", "pin_experiment": LL.DRAW["pin_experiment"]}
    monkeypatch.setattr(LL, "DRAW", draw)
    monkeypatch.setattr(LL, "LOCK", {**LL.LOCK, "n_ids": W_["n"]})
    monkeypatch.setattr(DS, "locked_keys", lambda LS: (keys.copy(), {"x": 1}))
    monkeypatch.setattr(DS, "load_lock_module", lambda: None)
    reg = [{"id": "p1", "experiment": draw["pin_experiment"],
            "extra": {"csv_sha256": draw["csv_sha256"], "record_sha256": draw["record_sha256"]}},
           {"id": LL.LOCK["registry_row"], "experiment": TRL.LOCK_EXPERIMENT,
            "extra": {"ids_sha256": LL.LOCK["ids_sha256"], "lock_sha256": LL.LOCK["record_sha256"]}}]
    nobox, sonde = pd.DataFrame({"lat": [], "lon": [], "dkey": []}), pd.DataFrame({"lat": [], "lon": []})
    rebuild = lambda ids, log: TRL.build_index(ids, W_["x"], set(), nobox, sonde, W_["stations"], W_["wqp_sd"])  # noqa
    # F-2 (L_selfmember): a history link to the train-role acquisition (a pool or selection fault) is refused
    with monkeypatch.context() as mp:
        mp.setattr(TRL, "member_mask", lambda x, *a, **k: (np.ones(len(x), bool), {}))
        mp.setattr(V, "history_index", lambda tg, mem: pd.DataFrame({"t": [0], "member": [200], "slot": [0],
                                                                     "dt_days": [10]}))
        with pytest.raises(ProtectedDataError, match="not test-role"):
            rebuild(W_["ids"], None)
    fz = {"_sha256": "f" * 64, "_path": str(LL.FREEZE_FILE), "data_version": LL.DATA_VERSION,
          "_binding_status": STATUS, "sealed_models": SEALED, "scoring_code_sha256": "c" * 64}
    monkeypatch.setattr(LL, "load_freeze", lambda *a, **k: fz)
    monkeypatch.setattr(LL, "verify_data_pins", lambda f: {})
    monkeypatch.setattr(S.G1, "verify_environment", lambda f: {})
    monkeypatch.setattr(S, "check_artifacts", lambda f: {})
    monkeypatch.setattr(S, "setup_device", lambda gpu: ("cpu", {"type": "cpu (synthetic test)"}))
    monkeypatch.setattr(S, "TrainingRun", _Run)
    monkeypatch.setattr(S.CLL, "N_BOOT", 200)                       # the B refusal itself is tested above
    real_prepare, real_load = TRL.prepare, TRL.load
    monkeypatch.setattr(TRL, "prepare", lambda f: real_prepare(f, registry=reg, DS=DS, index=idx, rebuild=rebuild,
                                                                log=lambda *a: None))
    monkeypatch.setattr(TRL, "load", partial(real_load, bands=W_["bands"], aquacorr=W_["aq"], log=lambda *a: None))
    monkeypatch.setattr(V, "read_wqp_results", lambda st, root=None, parts=None: (W_["res"].copy(), []))
    v6 = {"rows": pd.DataFrame({"matchup_id": [9000]}), "acq": pd.DataFrame({"matchup_id": [9000]}),
          "targets": pd.DataFrame({"kind": ["aq"], "key": ["9000"], "waterbody": ["z"], "role": ["val"],
                                   "date": [pd.Timestamp("2019-01-01")], "own": [9000], "t": [0]}),
          "history": pd.DataFrame({"t": np.zeros(0, np.int32), "member": np.zeros(0, np.int64)}), "view_a": None}
    monkeypatch.setattr(S, "load_dev", lambda: (None, None, v6, None))
    seen = {}

    def assemble(dev, pix, v6x, srf):                               # the table the predictions are made on
        seen["v6x"] = v6x
        r = v6x["rows"]
        y = np.column_stack([np.log10(pd.to_numeric(r.get(t), errors="coerce").to_numpy(float))
                             for t in AD.TARGETS])
        return SimpleNamespace(df=pd.DataFrame({"kind": "aq", "key": r.matchup_id.astype(str)}), y_log=y,
                               targets=AD.TARGETS)
    monkeypatch.setattr(AD, "assemble", assemble)
    rng = np.random.default_rng(9)

    def predict_rows(freeze, info, tab, rows, **k):
        yy = {t: tab.y_log[rows, j] for j, t in enumerate(AD.TARGETS)}
        nz = lambda sd: {t: np.nan_to_num(v, nan=1.0) + rng.normal(0, sd, len(rows)) for t, v in yy.items()}  # noqa
        preds = {c: nz(0.02) for c in CLL.member_columns()}
        preds.update({c: {t: v for t, v in nz(0.3).items() if t in CLL.FAMILY} for c in CLL.ALL_COMPARATORS})
        preds.update({c: nz(0.3) for c in CLL.v1zs_columns(2)})
        det = {"stage": "atlas", "category": "UserWarning", "where": "x.py:1", "determinism": True,
               "message": "scatter_add_cuda_kernel does not have a deterministic implementation"}
        return {"preds": preds, "warnings": [det], "n_warnings": 1, "n_determinism_warnings": 1}
    monkeypatch.setattr(S, "predict_rows", predict_rows)
    logged = []
    monkeypatch.setattr(S, "_log_result", lambda **k: logged.append(k))

    assert S.main(["--allow-test"]) == 0

    d = LL.look_dir()
    assert (d / "SCORED.json").is_file() and (d / "predictions" / "SHA256SUMS").is_file()
    assert seen["v6x"]["appendix_t"] == (1, 1 + W_["n"])                # Test-L targets numbered after the dev ones
    tab = pd.read_parquet(d / "predictions" / "cell_testL.parquet")
    rec = json.loads((d / "predictions" / "predict.json").read_text())
    # L_drawn_all_real: the primary rows are the O39 draw's, a strict subset of the labelled locked rows
    ch = tab[tab.target == "chla"]
    want = set(drawn.loc[drawn.target == "chla", "matchup_id"].astype(str))
    assert set(ch.row_id[ch.drawn]) == want & set(ch.row_id) and ch.drawn.sum() < len(ch)
    assert int(drawn[(drawn.target == "chla") & (drawn.role_block == "b1")].shape[0]) == 10     # b1: k of 14
    assert int(ch[ch.drawn].groupby("block").size().max()) <= 10 and int((ch.block == "b1").sum()) > 10
    unl = rec["q10_unlabelled"]["chla"]["drawn_unlabelled_per_block"]          # ids 1, 2 carry no chl-a label
    assert sum(unl.values()) == len(want & {"1", "2"}) and set(unl) <= {"b1"}
    # L_v3_off: the undated WQP results never entered the merge, and were counted
    assert rec["v3_null_date_results_dropped"] == 2
    assert rec["label_source"]["wqp_v2"] == 8 and rec["device"]["type"].startswith("cpu (synthetic")
    assert rec["q10_unlabelled"]["chla"]["drawn"] == len(want)
    metrics = [r["metric"] for r in sandbox["logged"]] + [r["metric"] for r in logged]
    assert metrics[:2] == ["look_claimed", "predictions_sealed"] and "n_labels" in metrics \
        and metrics[-1] == "n_skipped_cells"
    summary = json.loads((d / "SCORED.json").read_text())
    # re-check R-1: the real look records the determinism warning and does not abort on it
    assert rec["n_determinism_warnings"] == 1 and summary["n_determinism_warnings"] == 1
    assert summary["warnings"][0]["stage"] == "atlas"
    assert CLL.HISTORY_DISCLOSURE in summary["disclosures"]
    assert all(lab["disclosure"] == CLL.HISTORY_DISCLOSURE for lab in summary["labels"])
    # L_cap_none_real: the real scorer refuses a primary estimand with more than k rows in a block
    d2 = tmp_path / "over_k"
    d2.mkdir()
    tab.assign(drawn=tab.target.isin(CLL.FAMILY)).to_parquet(d2 / "cell_testL.parquet")
    (d2 / "predict.json").write_text("{}")
    with pytest.raises(CLL.ClaimError, match="> k = 10"):
        S.score(d2, fz, STATUS, "testL", 200, dry=False)
    # the look runs once
    with pytest.raises(ProtectedDataError, match="already claimed|not empty"):
        S.main(["--allow-test"])


# ================================================================================================ re-check R-1, R-2
def test_r1_every_prediction_path_captures_warnings(monkeypatch):
    import warnings

    def warn(msg, cat=UserWarning):
        warnings.warn(msg, cat)
    det = ("index_add_cuda_ does not have a deterministic implementation, but you set "
           "'torch.use_deterministic_algorithms(True, warn_only=True)'")
    monkeypatch.setattr(S, "predict_atlas", lambda *a, **k: (warn(det), (["chla"], {}))[1])
    monkeypatch.setattr(S, "atlas_columns", lambda t, n: {CLL.ARM: {"chla": np.zeros(2)}})
    monkeypatch.setattr(S, "subtable", lambda tab, rows: tab)
    monkeypatch.setattr(S, "predict_bundle", lambda *a, **k: (warn(
        "The PyTorch API of nested tensors is in prototype stage and will change in the near future."),
        {t: {} for t in CLL.FAMILY})[1])
    monkeypatch.setattr(S, "predict_d3", lambda *a, **k: (warn("overflow in divide", RuntimeWarning),
                                                          ({t: {} for t in CLL.FAMILY}, {}))[1])
    monkeypatch.setattr(S, "predict_v1zs", lambda *a, **k: (warn("a determinism note from v1"), {})[1])
    tab = SimpleNamespace(df=pd.DataFrame({"key": ["1", "2"], "sensor": ["L8", "L8"]}),
                          store=SimpleNamespace(refl=np.zeros((2, 7)), lam=np.zeros((2, 7))), a_idx=np.arange(2))
    p = S.predict_rows({}, {"atlas": {}, "v1": []}, tab, np.arange(2), hanly_acq=None, rubin_reader=None,
                       device="cpu")
    assert p["n_warnings"] == 4 and p["n_determinism_warnings"] == 2
    st = {w["stage"]: w for w in p["warnings"]}
    assert set(st) == {"atlas", "bundle", "d3", "v1_zero_shot"}
    assert st["atlas"]["determinism"] and not st["bundle"]["determinism"] and not st["d3"]["determinism"]
    assert st["d3"]["category"] == "RuntimeWarning" and ":" in st["atlas"]["where"]
    assert not S.is_determinism_warning("UserWarning", "enable_nested_tensor is True, but ... prototype")
    with pytest.raises(SystemExit, match="determinism"):
        S.check_determinism(p, dry=True)
    assert S.check_determinism(p, dry=False) == 2
    assert S.check_determinism({"n_determinism_warnings": 0}, dry=True) == 0


def test_r1_dry_run_refuses_on_a_determinism_warning(monkeypatch):
    fz = {"_sha256": "dryrun:w", "_path": None, "data_version": LL.DATA_VERSION, "_binding_status": STATUS,
          "sealed_models": SEALED}
    from sentinel.models.orbit_v3 import atlas_data as AD

    monkeypatch.setattr(S, "dry_freeze", lambda c, label: (fz, []))
    monkeypatch.setattr(S, "check_artifacts", lambda f: {})
    monkeypatch.setattr(S, "TrainingRun", _Run)
    monkeypatch.setattr(S, "setup_device", lambda gpu: ("cpu", {"type": "cpu (synthetic test)"}))
    rows6 = pd.DataFrame({"matchup_id": [1, 2]})
    monkeypatch.setattr(S, "load_dev", lambda: (None, None, {"rows": rows6, "acq": None}, None))
    monkeypatch.setattr(AD, "assemble", lambda *a: SimpleNamespace(df=pd.DataFrame({"key": ["1", "2"]})))
    monkeypatch.setattr(S, "k2_rows", lambda tab: np.arange(2))
    monkeypatch.setattr(S, "o42_k2_flags", lambda: set())
    monkeypatch.setattr(S, "rubin_copy_reader", lambda: None)
    monkeypatch.setattr(S, "predict_rows", lambda *a, **k: {"preds": {}, "warnings": [{"determinism": True}],
                                                            "n_warnings": 1, "n_determinism_warnings": 1})
    monkeypatch.setattr(S, "seal", lambda *a, **k: (_ for _ in ()).throw(AssertionError("sealed despite a warning")))
    with pytest.raises(SystemExit, match="determinism"):
        S.main(["--dry-run", "w", "--gpu"])
    d = LL.look_dir(LL.LOOK, f"{LL.DRYRUN_ROOT}/w")
    assert (d / "ABORTED.json").is_file() and not (d / "PREDICTIONS_SAVED.json").exists()


def _lf_world(tmp_path, monkeypatch, *, required_rows=None, stamp_by="lead", drop_row=None):
    """A complete synthetic FREEZE that load_freeze accepts up to the F-1 checks and beyond (code hash and go row
    off), with its registry in tmp."""
    rec = tmp_path / "binding.json"
    rec_sha = _ro_file(rec, "{}")
    idx = tmp_path / "index_record.json"
    idx_sha = _ro_file(idx, "{}")
    code = tmp_path / "code.py"
    code_sha = _ro_file(code, "x = 1\n")
    req = {"pinA": {"experiment": "e/pin", "metric": "pinned", "extra": {"sha256": "a" * 64}},
           "stampB": {"experiment": LL.STAMP_EXPERIMENT, "metric": "stamp", "written_by": "lead",
                      "sha256": {str(code): code_sha}}}
    monkeypatch.setattr(LL, "REQUIRED_ROWS", req)
    monkeypatch.setattr(LL, "STAMPED_REQUIRED", ())
    monkeypatch.setattr(LL.ST3, "require_round3_stamp", lambda what: {"stamped": True})
    rows = [{"id": "pinA", "experiment": "e/pin", "metric": "pinned", "extra": {"sha256": "a" * 64}},
            {"id": "stampB", "experiment": LL.STAMP_EXPERIMENT, "metric": "stamp",
             "extra": {"written_by": "lead", "sha256": {str(code): code_sha}}},
            {"id": "bmS", "experiment": LL.STAMP_EXPERIMENT, "metric": "binding_mde_stamp",
             "extra": {"written_by": stamp_by, "sha256": {str(rec): rec_sha}}}]
    reg = tmp_path / "registry.jsonl"
    reg.write_text("".join(json.dumps(r) + "\n" for r in rows if r["id"] != drop_row))
    from sentinel.models.orbit import split as SP
    body = {"created": "t", "look": LL.LOOK, "data_version": LL.DATA_VERSION, "split_sha256": SP.split_sha256(),
            "scoring_code_sha256": "c" * 64, "data_pins": {"x": 1}, "environment": {"x": 1},
            "stamped_sha256": {str(rec): rec_sha, str(idx): idx_sha},
            "artifacts": {"x": 1}, "weights_sha256": {"x": 1}, "sealed_models": SEALED,
            "binding_mde": _binding()["binding_mde"],
            "binding_mde_record": {"path": str(rec), "sha256": rec_sha, "stamp_row": "bmS"},
            "lock": dict(LL.LOCK), "draw": dict(LL.DRAW), "history_index": {"record": str(idx)},
            "required_rows": required_rows if required_rows is not None else
            {"pinA": "e/pin", "stampB": LL.STAMP_EXPERIMENT, "bmS": LL.STAMP_EXPERIMENT}}
    cand = tmp_path / "orbit_L_freeze_candidate.json"
    cand.write_text(json.dumps(body))
    ff = tmp_path / "FREEZE_orbit_L.json"
    ff.write_text(json.dumps({**body, "status": "FROZEN", "authorised_by": "lead", "authorised": "t",
                              "candidate_sha256": hashlib.sha256(cand.read_bytes()).hexdigest()}))
    monkeypatch.setattr(LL, "FREEZE_FILE", ff)
    monkeypatch.setattr(LL, "CANDIDATE_FILE", cand)
    return reg


def test_r2_load_freeze_checks_the_required_rows(tmp_path, monkeypatch):
    reg = _lf_world(tmp_path, monkeypatch)
    fz = LL.load_freeze(check_code=False, require_go_row=False, registry_path=reg)
    assert set(fz["_required_rows"]) == {"pinA", "stampB"} and fz["_binding_stamp_row"] == "bmS"


def test_r2_load_freeze_refuses_a_missing_required_row(tmp_path, monkeypatch):
    reg = _lf_world(tmp_path, monkeypatch, drop_row="stampB")
    with pytest.raises(ProtectedDataError, match="required registry rows do not hold"):
        LL.load_freeze(check_code=False, require_go_row=False, registry_path=reg)


def test_r2_load_freeze_refuses_a_wrong_binding_stamp(tmp_path, monkeypatch):
    reg = _lf_world(tmp_path, monkeypatch, stamp_by="m2")
    with pytest.raises(ProtectedDataError, match="binding-MDE stamp row bmS"):
        LL.load_freeze(check_code=False, require_go_row=False, registry_path=reg)


def test_r2_load_freeze_refuses_other_required_rows(tmp_path, monkeypatch):
    reg = _lf_world(tmp_path, monkeypatch, required_rows={"pinA": "e/pin", "bmS": LL.STAMP_EXPERIMENT})
    with pytest.raises(ProtectedDataError, match="required_rows do not name exactly"):
        LL.load_freeze(check_code=False, require_go_row=False, registry_path=reg)
