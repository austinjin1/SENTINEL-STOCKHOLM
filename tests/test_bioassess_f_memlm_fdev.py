# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""MEMLM / MEMLMc from the authors' code on the French design (`scripts/eval/bioassess_f_memlm_fdev.py`).

The authors' runners are the probes' standalone files under the run root. The end-to-end test runs the real MEMLM
runner on a toy design (CPU, seconds) and is skipped when the runner is absent. Run log, registry, code-pin guard and
ledger are redirected or stubbed."""
from __future__ import annotations

import importlib.util
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from test_bioassess_f_fdev_runner import _Ledger, _label, _split  # noqa: E402


@pytest.fixture
def M(monkeypatch, tmp_path):
    from sentinel.core import runlog
    from sentinel.models.bioassess import fledger as LG

    spec = importlib.util.spec_from_file_location("memlm_fdev_t", ROOT / "scripts/eval/bioassess_f_memlm_fdev.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["memlm_fdev_t"] = mod
    spec.loader.exec_module(mod)
    R = mod._runner_module()
    monkeypatch.setattr(R, "OUT", tmp_path / "fdev")
    monkeypatch.setattr(R, "guard", lambda a: "f" * 64)
    monkeypatch.setattr(R, "paths_split", lambda: tmp_path / "split.json")
    monkeypatch.setattr(mod, "_runner_module", lambda: R)
    monkeypatch.setattr(mod, "OUT", tmp_path / "fdev" / "memlm")
    monkeypatch.setattr(runlog, "TRAINING_LOG_MD", tmp_path / "TRAINING_LOG.md")
    monkeypatch.setattr(runlog, "TRAINING_LOG_JSONL", tmp_path / "training_runs.jsonl")
    from sentinel.core import paths                                    # review R18-1 (addendum_18a): a sandboxed
    monkeypatch.setattr(paths, "REGISTRY_PATH", tmp_path / "registry.jsonl")   # registry, never the real one
    monkeypatch.setattr(LG, "Process", _Ledger)
    from sentinel.models.bioassess import ftrack as F                  # design provenance (addendum_17) is tested in
    monkeypatch.setattr(F, "assert_design_codes", lambda info, *a, **k: {})   # test_bioassess_r3_a17; toys lack it
    monkeypatch.setattr(mod, "DEFAULT_UNIT_S", 1.0)          # toy units take seconds, not the production 40 minutes
    mod._R = R
    return mod


def _ns(**k):
    import types

    base = dict(track="F-Z", method="memlm", form="proportion", targets="ph__pm30d", units="", max_minutes=30,
                codepin_sha="f" * 64, threads=4)
    base.update(k)
    return types.SimpleNamespace(**base)


def _inputs(R):
    import test_bioassess_f as T

    from sentinel.models.bioassess import fdata as FD

    D = T._toy()
    fr = (D.samples["source"] == "fr").to_numpy()
    Din = FD.MADesign(D.samples.copy(), D.tokens, D.Y.mask(np.repeat(fr[:, None], D.Y.shape[1], 1)), {})
    R.OUT.mkdir(parents=True, exist_ok=True)
    with open(R.design_path("inputs"), "wb") as fh:
        pickle.dump(Din, fh)
    return D, Din


def test_input_forms_are_the_archive_forms(M):
    import test_bioassess_f as T

    from sentinel.models.bioassess import fdev as FV

    D = T._toy()
    TB = FV.TaxonBlocks(D)
    ids = D.samples.index[D.samples["has_inv"].to_numpy(bool)][:20]
    taxa = list(TB.prevalence("invertebrate", ids).index[:15])
    P = M.taxon_block(TB, ids, taxa, "proportion")
    H = M.taxon_block(TB, ids, taxa, "hellinger")
    np.testing.assert_allclose(H, np.sqrt(P))
    np.testing.assert_allclose(H, TB.hellinger("invertebrate", ids, taxa, 0.0)[0], atol=1e-12)
    A, _ = TB.raw_counts("invertebrate", ids, taxa, 0.0)            # shares of the sample's whole count
    tot = TB.total["invertebrate"][TB.pos("invertebrate", ids)]
    np.testing.assert_allclose(P, A / tot[:, None], atol=1e-12)


@pytest.mark.skipif(not (Path("/home/bcheng/STOCKHOLM/sentinel_runs/bioassess/round3/memlm_authors/"
                              "run_memlm_authors.py").exists()), reason="the authors' MEMLM runner is not built")
def test_memlm_runs_the_authors_code_and_refuses_changed_inputs(M):
    R = M._R
    D, Din = _inputs(R)
    assert M.cmd_run(_ns()) == 0
    P = pd.read_parquet(R.pred_file("F-Z", "memlm_authors__proportion", R.ALL))
    assert set(P.index) == set(R.scored_rows(Din.samples)) and np.isfinite(P["ph__pm30d"]).all()
    assert not R.pred_file("F-Z", "memlm_authors", R.ALL).exists()     # no comparator of record before D-4
    d = M.cell_dir("F-Z", R.ALL, "ph__pm30d", "memlm", "proportion")
    cell = json.loads((d / "cell.json").read_text())
    assert cell["cpu_seconds"] > 0 and cell["n_train_labelled"] > 0
    meta = json.loads((d / "meta.json").read_text())
    assert all(str(i).startswith(("uk:", "ukd:")) is False for i in meta["test_ids"])   # French rows only
    # R7: a unit refuses outputs made from other inputs
    z = dict(np.load(d / "in.npz"))
    z["ytr"] = z["ytr"] + 1.0
    np.savez(d / "in.npz", **z)
    with pytest.raises(SystemExit, match="R7"):
        M.run_unit(d, "memlm", "final", "f" * 64)


def test_choose_form_takes_the_stronger_form_by_its_own_score(M, monkeypatch, tmp_path):
    from sentinel.core import registry
    from sentinel.models.bioassess import ftrack as F

    rows = []                                             # review R18-1 (addendum_18a): the D-4 rows are collected,
    monkeypatch.setattr(registry, "log_result", lambda **k: rows.append(k))   # never written to a registry
    R = M._R
    D, _ = _inputs(R)
    Dl = _label(R, D, _split(tmp_path / "split.json", units=("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8")))
    monkeypatch.setattr(F, "assert_g4", lambda *a, **k: {"ok": True})
    for g in ("G1", "G2"):
        te = F.test_ids(Dl.samples, g, "dev")
        y = Dl.Y.loc[te, "ph__pm30d"].to_numpy(float)
        good = np.where(np.isfinite(y), y, 0.0)
        pd.DataFrame({"ph__pm30d": good}, index=te).to_parquet(R.pred_file("F-A", "memlm_authors__hellinger", g))
        pd.DataFrame({"ph__pm30d": 0.0}, index=te).to_parquet(R.pred_file("F-A", "memlm_authors__proportion", g))
    assert M.cmd_choose_form(_ns(track="F-A", targets="ph__pm30d")) == 0
    rec = json.loads((M.OUT / "chosen_form_memlm.json").read_text())
    assert rec["form"] == "hellinger"
    assert sorted(r["model"] for r in rows) == ["memlm_authors__hellinger", "memlm_authors__proportion"]
    for g in ("G1", "G2"):
        a = pd.read_parquet(R.pred_file("F-A", "memlm_authors", g))
        b = pd.read_parquet(R.pred_file("F-A", "memlm_authors__hellinger", g))
        pd.testing.assert_frame_equal(a, b)


# ------------------------------------------------------------------------------------------------ chunk plan
def test_chunk_plan_scales_the_uk_timing_to_the_largest_french_fit(M, tmp_path):
    spec = importlib.util.spec_from_file_location("chunk_plan_t", ROOT / "scripts/eval/bioassess_f_chunk_plan.py")
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    R = M._R
    D, _ = _inputs(R)
    Dl = _label(R, D, _split(tmp_path / "split.json", units=("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8")))
    rows = {"ma_full": [{"value": 30.0, "n": 100, "id": "x"}], "ma_inv": [{"value": 600.0, "n": 10, "id": "y"}]}
    plan = C.chunk_plan(R, Dl, ("ma_full", "ma_inv"), rows_of=rows.get)
    n = plan["ma_full"]["largest_fit_rows"]
    assert n > 0 and plan["ma_full"]["chunk_epochs"] == max(1, min(100, int(5400 // (30.0 * n / 100))))
    assert plan["ma_inv"]["chunk_epochs"] >= 1                         # never below one epoch
    with pytest.raises(SystemExit, match="timing"):
        C.chunk_plan(R, Dl, ("ma_full_rc",), rows_of=rows.get)
