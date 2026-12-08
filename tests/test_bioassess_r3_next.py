# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Round-3 TabPFN-2.5 / 3.5 comparator plumbing (amendment §6.1; stamp rulings B1 / B2): the unit inputs equal the
stamped v2 comparator's, the context rule, file naming, and the isolation of the tabpfn_r3 worker. Toy data only."""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "eval" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_unit_inputs_equal_the_v2_comparator_inputs_at_its_context(monkeypatch):
    """At cap 6,000 the unit is exactly what fdev.fit_predict hands TabPFN v2 (same featurizer, rows and subsample)."""
    import test_bioassess_f as T

    from sentinel.models.bioassess import fdata as FD
    from sentinel.models.bioassess import fdev as FV
    from sentinel.models.bioassess import fnext as NX
    from sentinel.models.bioassess import ftrack as F
    from sentinel.models.bioassess import xdev as XD

    D = T._toy()
    TB = FV.TaxonBlocks(D)
    te = F.test_ids(D.samples, "G1", "dev")
    tr = D.samples.index.difference(te)
    t = list(FD.PRIMARY["F-A"])[0]
    seen = {}

    def capture(kind, Xtr, y, Xte, seed, n_jobs, device="cuda"):
        seen.update(kind=kind, Xtr=np.asarray(Xtr, np.float32), y=np.asarray(y), Xte=np.asarray(Xte, np.float32))
        return np.zeros(len(Xte))

    monkeypatch.setattr(XD, "_fit_learner", capture)
    monkeypatch.setattr(FV.XD if hasattr(FV, "XD") else XD, "_fit_learner", capture, raising=False)
    for v in NX.VARIANTS:
        FV.fit_predict(f"tabpfn__{v}", t, D, TB, tr, te, seed=0, n_jobs=1, device="cpu")
        u = NX.unit_inputs(v, t, D, TB, tr, te, cap=FV.TABPFN_MAX_ROWS, seed=0)
        assert seen["kind"] == "tabpfn"
        np.testing.assert_array_equal(u["Xtr"], seen["Xtr"])
        np.testing.assert_array_equal(u["Xte"], seen["Xte"])
        np.testing.assert_array_equal(u["ytr"], seen["y"])
        assert u["parity"]["n_fit_rows"] == len(seen["y"])
    small = NX.unit_inputs("nocoords", t, D, TB, tr, te, cap=50, seed=0)     # a binding context subsamples
    assert small["parity"]["n_fit_rows"] == 50 < small["parity"]["n_labelled"]


def test_context_rule_takes_the_largest_passing_grid_point_and_never_falls_back_silently():
    """Rule on peak RESERVED VRAM (lead ruling B3) and the 900-s compute limit (lead ruling B2)."""
    from sentinel.models.bioassess import fnext as NX

    recs = [{"context": 6000, "ok": True, "peak_reserved_mb": 3000, "peak_mb": 2500, "seconds": 40},
            {"context": 10000, "ok": True, "peak_reserved_mb": 5200, "peak_mb": 4000, "seconds": 90},
            {"context": 20000, "ok": True, "peak_reserved_mb": 9900, "peak_mb": 8000, "seconds": 400},
            {"context": 30000, "ok": False, "error": "OutOfMemoryError"}]
    assert NX.choose_context(recs)["context"] == 20000
    recs[2]["peak_reserved_mb"] = NX.VRAM_LIMIT_MB + 1                      # allocated below, reserved above
    assert NX.choose_context(recs)["context"] == 10000
    recs[1]["seconds"] = NX.UNIT_SECONDS_LIMIT + 1
    assert NX.choose_context(recs)["context"] == 6000
    assert NX.choose_context([{"context": 6000, "ok": True, "peak_mb": 10}])["context"] is None   # no reserved: refuse
    assert NX.choose_context([{"context": 6000, "ok": False}])["context"] is None
    assert "all rows" in NX.choose_context([{"context": 50000, "ok": True, "peak_reserved_mb": 1, "seconds": 1}],
                                           n_available=42617)["reason"]


def test_release_feature_limit_replaces_the_v2_taxon_cap():
    """Review B4: 2.5 / 3.5 units use the release's feature limit, not v2's 300-taxon cap."""
    import test_bioassess_f as T

    from sentinel.models.bioassess import fdata as FD
    from sentinel.models.bioassess import fdev as FV
    from sentinel.models.bioassess import fnext as NX
    from sentinel.models.bioassess import ftrack as F

    D = T._toy()
    TB = FV.TaxonBlocks(D)
    te = F.test_ids(D.samples, "G1", "dev")
    tr = D.samples.index.difference(te)
    t = list(FD.PRIMARY["F-A"])[0]
    u = NX.unit_inputs("community", t, D, TB, tr, te, cap=6000, seed=0, release="2.5")
    assert u["parity"]["blocks"]["max_taxa"] == {"invertebrate": NX.RELEASE_MAX_FEATURES["2.5"]}
    assert FV.ML_SPECS["tabpfn__community"][1]["max_taxa"] == {"invertebrate": 300}      # v2 itself unchanged


def test_names_and_paths_match_the_uk_runner(tmp_path):
    from sentinel.models.bioassess import fnext as NX

    nx = _script("bioassess_r3_tabpfn_next")
    uk = _script("bioassess_f_ukdev")
    for g in ("ANGLIAN - NORTHERN", "SOUTHERN - KENT & E. SUSSEX", "A/B C"):
        assert uk.pred_file("m", g, 0, tmp_path).name == nx.area_tag(g) + ".parquet"
    assert NX.model_name("2.5", "coords") == "tabpfn25__coords" and NX.model_name("3.5", "nocoords") == "tabpfn35__nocoords"
    with pytest.raises(ValueError):
        NX.model_name("2", "coords")
    assert all(NX.model_name(r, v).startswith("tabpfn") for r in NX.RELEASES for v in NX.VARIANTS)   # never a swap partner


def test_worker_is_isolated_offline_and_names_the_same_weight_files():
    from sentinel.models.bioassess import fnext as NX

    src = (ROOT / "scripts/eval/bioassess_r3_tabpfn_next_worker.py").read_text()
    assert not re.search(r"^\s*(from|import)\s+sentinel", src, re.M)              # nothing from sentinel
    assert 'os.environ["HF_HUB_OFFLINE"] = "1"' in src and 'os.environ.pop("TABPFN_TOKEN", None)' in src
    assert "TABPFN_DISABLE_TELEMETRY" in src and "r2_score" not in src and "mean_squared_error" not in src
    w = _script("bioassess_r3_tabpfn_next_worker")
    assert w.FILES == {r: v["file"] for r, v in NX.RELEASES.items()}
    nx = _script("bioassess_r3_tabpfn_next")
    cmd = nx.worker_cmd("run", "2.5", "--units-dir", "/u")
    assert cmd[:4] == [nx.SENTINEL_PY, "-B", "-m", "sentinel.core.gpu"] and "-I" in cmd and NX.TABPFN_ENV_PY in cmd
    assert nx.gpu_env()["SENTINEL_GPUS"] == "6,7" and "TABPFN_TOKEN" not in nx.gpu_env()


def test_memlmc_runner_copies_the_archive_functions_verbatim_except_two_documented_edits():
    """MEMLMc (amendment §3.3): the authors' functions are AST source segments of run.ipynb, edited only for the
    seeded random_state and the thread cap; the runner never imports sentinel."""
    import ast
    import json
    import zipfile

    mc = _script("bioassess_r3_memlmc_probe")
    if not mc.ARCHIVE.exists():
        pytest.skip("MEMLM archive not present")
    with zipfile.ZipFile(mc.ARCHIVE) as z:
        nb = json.loads(z.read([n for n in z.namelist() if n.endswith("/run.ipynb")][0]))
    cell = [c for c in nb["cells"] if c.get("cell_type") == "code"][0]
    src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
    body, rec = mc.extract(src)
    orig = {n.name: ast.get_source_segment(src, n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}
    for name in ("make_sents", "glove_dic", "make_com_emb", "wf_m"):
        assert orig[name] in body, name                                    # untouched
    edited = orig["three_models"].replace("random_state = random.seed(random_no)", "random_state = random_no") \
        .replace("n_jobs=-2", "n_jobs=THREADS")
    assert edited in body and {e["old"] for e in rec["edits"]} == {"random_state = random.seed(random_no)", "n_jobs=-2"}
    assert all(e["occurrences"] > 0 for e in rec["edits"])
    full = mc.RUNNER_HEAD + body + mc.RUNNER_MAIN
    assert not re.search(r"^\s*(from|import)\s+sentinel", full, re.M) and "MetamodelRegression(" not in mc.RUNNER_MAIN
    assert mc.PUBLISHED["no_components"] == 256 and mc.PUBLISHED["num_epochs"] == 10000
