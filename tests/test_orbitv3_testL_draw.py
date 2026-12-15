# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Tests of scripts/data/orbitv3_testL_draw.py (Test-L §6.4 draw, O39). Synthetic keys only."""

import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("testL_draw", REPO / "scripts/data/orbitv3_testL_draw.py")
DR = importlib.util.module_from_spec(spec)
spec.loader.exec_module(DR)


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    """Incident I-1 (2026-12-14): no test may reach a real output path or the real registry, even with a guard of the
    script mutated off. The draw's only outputs are OUT_CSV / OUT_JSON and the registry row of pin()."""
    import sentinel.core.registry as R

    monkeypatch.setattr(DR, "REPO", tmp_path)                 # outputs are recorded relative to REPO
    monkeypatch.setattr(DR, "OUT_CSV", tmp_path / "isolated_draw.csv")
    monkeypatch.setattr(DR, "OUT_JSON", tmp_path / "isolated_draw.json")

    def no_real_registry_write(*a, **k):
        raise AssertionError("a test tried to write a registry row")
    monkeypatch.setattr(R, "log_result", no_real_registry_write)


def _keys(seed=0, n=400, n_blocks=30):
    r = np.random.default_rng(seed)
    return pd.DataFrame({"matchup_id": np.arange(1000, 1000 + n, dtype="int64"),
                         "block": [f"B{b:03d}" for b in r.integers(0, n_blocks, n)],
                         "chla_n_same_day": r.integers(0, 3, n), "sdd_n_same_day": r.integers(0, 2, n)})


def test_rank_is_the_ruled_hash():
    assert DR.rank_key(1234, "chla") == hashlib.sha256(b"1234|chla|20261207").hexdigest()
    assert DR.TAG == "20261207" and DR.K == 10 and set(DR.TARGETS) == {"chla", "secchi"}
    assert DR.TARGETS == {"chla": "chla_n_same_day", "secchi": "sdd_n_same_day"}


def test_draw_takes_the_first_min_k_n_by_hash_per_block_and_target():
    k = _keys()
    d = DR.draw(k)
    for t, col in DR.TARGETS.items():
        e = k[k[col] > 0]
        for b, g in e.groupby("block"):
            want = sorted(g.matchup_id, key=lambda m: DR.rank_key(m, t))[:10]
            got = d[(d.target == t) & (d.role_block == b)].matchup_id.tolist()
            assert got == want
        assert set(d[d.target == t].matchup_id) <= set(e.matchup_id)          # only eligible rows


def test_ineligible_rows_are_never_drawn():
    k = _keys()
    k.loc[:, "sdd_n_same_day"] = 0
    d = DR.draw(k)
    assert (d.target == "secchi").sum() == 0 and (d.target == "chla").sum() > 0


def test_draw_does_not_depend_on_read_order_and_is_byte_identical():
    k = _keys()
    a = DR.csv_text(DR.draw(k))
    b = DR.csv_text(DR.draw(k.sample(frac=1.0, random_state=7).reset_index(drop=True)))
    assert a == b and a.splitlines()[0] == "target,role_block,matchup_id"


def test_k_cap_and_small_blocks():
    k = pd.DataFrame({"matchup_id": np.arange(25, dtype="int64"), "block": ["A"] * 22 + ["B"] * 3,
                      "chla_n_same_day": 1, "sdd_n_same_day": 1})
    d = DR.draw(k)
    assert (d[(d.target == "chla") & (d.role_block == "A")].shape[0] == 10
            and d[(d.target == "chla") & (d.role_block == "B")].shape[0] == 3)
    dist = DR.distribution(k, d)
    assert dist["chla"]["n_drawn_rows"] == 13 and dist["chla"]["n_blocks_with_fewer_than_k"] == 1
    assert dist["chla"]["per_block"]["A"] == {"eligible": 22, "drawn": 10}


def test_refuses_another_id_list(monkeypatch, tmp_path):
    f = tmp_path / "ids.txt"
    f.write_text("1\n2\n")
    monkeypatch.setattr(DR, "IDS", f)
    with pytest.raises(DR.DrawError, match="stamped"):
        DR.locked_keys(DR.load_lock_module())


def test_write_is_once_and_read_only(tmp_path):
    p = tmp_path / "x.csv"
    DR.write_once(p, "a\n")
    assert (p.stat().st_mode & 0o777) == 0o444
    with pytest.raises(FileExistsError):
        DR.write_once(p, "b\n")


def test_pin_refuses_without_the_written_files(monkeypatch, tmp_path):
    monkeypatch.setattr(DR, "OUT_CSV", tmp_path / "none.csv")
    with pytest.raises(DR.DrawError, match="written draw files"):
        DR.pin()


def test_record_says_keys_only_and_no_label_values():
    k = _keys()
    rec = DR.record(k, DR.draw(k), {"x": 1})
    assert rec["keys_only"] is True and rec["label_values_read"] is False
    assert rec["csv_sha256"] == hashlib.sha256(DR.csv_text(DR.draw(k)).encode()).hexdigest()
    assert "O39" in rec["disclosure"]


def test_d8_rebuilt_counts_must_equal_the_lock(monkeypatch):
    """Review N-1 (D8): a count mismatch against the lock record refuses."""
    real = DR.load_lock_module()

    class LS:
        AQUACORR, KEY_COLS, lakes_readonly = real.AQUACORR, real.KEY_COLS, staticmethod(real.lakes_readonly)

        @staticmethod
        def counts(k):
            c = real.counts(k)
            c["chla"] = {**c["chla"], "n_rows": c["chla"]["n_rows"] - 1}
            return c
    with pytest.raises(DR.DrawError, match="differ from the lock"):
        DR.locked_keys(LS)


def test_d9_a_second_pin_is_refused(monkeypatch, tmp_path):
    csv, js = tmp_path / "d.csv", tmp_path / "d.json"
    csv.write_text("target,role_block,matchup_id\n")
    js.write_text('{"csv_sha256": "%s", "totals": {"chla": 0, "secchi": 0}}' % DR.sha_file(csv))
    monkeypatch.setattr(DR, "OUT_CSV", csv)
    monkeypatch.setattr(DR, "OUT_JSON", js)
    import sentinel.core.registry as R
    monkeypatch.setattr(R, "read_registry", lambda *a, **k: [{"experiment": DR.PIN_EXPERIMENT, "id": "p0"}])
    with pytest.raises(DR.DrawError, match="already exists"):
        DR.pin()
