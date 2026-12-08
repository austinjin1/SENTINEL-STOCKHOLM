# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""End-to-end runs of the England look driver ``scripts/eval/microbe_ea_final.py`` on SYNTHETIC data.

Everything lives in tmp_path:
- the runs root, registry, data root, repository root, freeze directory and training log are patched;
- the "England" samples are one synthetic NEON-like domain with letter groups;
- the label file is synthetic.

The real runs root, the real registry's M3E rows and the real training log are checked before and after every test.
"""

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentinel.core import paths, runlog
from sentinel.models.microbe import testlook as TL
from sentinel.models.microbe import testlook_ea as EA
from sentinel.models.microbe.design import Design
from sentinel.models.microbe_ea import labels as LB
from sentinel.models.microbe_ea import look as LK
from sentinel.models.microbe_ea import models as M
from sentinel.models.microbe_ea import plan as PL
from sentinel.models.microbe_ea import store
from tests.microbe_synth import make_design

REPO = Path(__file__).resolve().parents[1]
REAL_LOOKS = paths.RUNS_ROOT / "microbe" / "test_looks"
REAL_REGISTRY = paths.REGISTRY_PATH
REAL_TRAINING_LOG = runlog.TRAINING_LOG_JSONL
HEADER = json.loads((REPO / "docs/preregistration/microbe_arch_v2_evidence/ea_water_chem_header.json").read_text())


def _load_driver():
    spec = importlib.util.spec_from_file_location("microbe_ea_final_under_test", REPO / "scripts/eval/microbe_ea_final.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FIN = _load_driver()


def _m3e_lines(p: Path) -> int:
    if not p.is_file():
        return 0
    with p.open() as fh:
        return sum(1 for line in fh if '"M3E/' in line)


@pytest.fixture(autouse=True)
def no_escape_from_the_sandbox():
    assert not REAL_LOOKS.exists()
    reg0, log0 = _m3e_lines(REAL_REGISTRY), _m3e_lines(REAL_TRAINING_LOG)
    yield
    assert not REAL_LOOKS.exists(), "a test wrote into the real runs root"
    assert _m3e_lines(REAL_REGISTRY) == reg0 and _m3e_lines(REAL_TRAINING_LOG) == log0


@pytest.fixture()
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(paths, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(paths, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path / "repo")
    monkeypatch.setattr(runlog, "TRAINING_LOG_MD", tmp_path / "TRAINING_LOG.md")
    monkeypatch.setattr(runlog, "TRAINING_LOG_JSONL", tmp_path / "training_runs.jsonl")
    code = tmp_path / "repo"
    (code / "scripts" / "eval").mkdir(parents=True)
    (code / "scripts" / "eval" / "microbe_ea_final.py").write_text("# driver stub for the code-hash closure\n")
    monkeypatch.setattr(EA, "CODE_ROOT", code)
    fdir = tmp_path / "prereg"
    fdir.mkdir()
    monkeypatch.setattr(EA, "FREEZE_DIR", fdir)
    monkeypatch.setattr(FIN, "N_BOOT", 60)
    monkeypatch.setattr(FIN, "require_isolated", lambda: None)

    # SYNTHETIC NEON design; its last domain plays England (letter groups, titles), the others train
    d, _ = make_design(seed=11, n_domains=5, sites_per_domain=2, per_site=12, n_units=60)
    S = d.samples
    dom = S["domain_id"].astype(str)
    last = sorted(dom.unique())[-1]
    tr = S.index[(dom != last).to_numpy()].to_numpy()
    eng = np.array(sorted(map(str, S.index[(dom == last).to_numpy()])))
    letters = [chr(65 + i) for i in range(22)]          # 22 letter groups, as the ids freeze requires
    grp = pd.Series([letters[i % len(letters)] for i in range(len(eng))], index=eng)
    Se = S.loc[eng].copy()
    Se["group"] = grp
    ea = Design(Se, d.tokens[d.tokens["sample_id"].isin(set(eng))].reset_index(drop=True), d.sequences,
                d.holdout_rule, False)
    titles = {r: f"{grp[r]}{i}_2022" for i, r in enumerate(eng)}
    monkeypatch.setattr(LK, "ea_design", lambda block, ea_dir=None: ea)
    monkeypatch.setattr(LK, "ea_samples", lambda ea_dir=None: pd.DataFrame(
        {"sample_id": list(eng), "sample_title": [titles[r] for r in eng]}))

    models = {"P": {"candidate": "ens_ridge_v4clr+xgb_v4clr", "secondary": ["xgb_v4clr_150"]},
              "G": {"candidate": "xgb_v4mr", "secondary": []}}
    comps = {h: ["global_mean", "ridge_doy", "warren_xgb_exact"] for h in PL.P_HEADS + PL.G_HEADS}
    for h in PL.P_HEADS:
        comps[h] = comps[h] + ["ens_ridge_clr+xgb_clr"]
    base = paths.RUNS_ROOT / "microbe" / "ea_prefit"
    mans = {}
    for fam, heads in (("P", PL.P_HEADS), ("G", PL.G_HEADS)):
        names = [models[fam]["candidate"], *models[fam]["secondary"]] + [x for h in heads for x in comps[h]]
        need = []
        for n in names:
            need += [x for x in M.members(n) if x not in need]
        units = {"core": {}, "warren": {}}
        for x in need:
            for s in ((0, 1) if M.stochastic(x) else (0,)):
                kw = {"warren_heads": PL.warren_heads(fam, heads, [])} if x in M.WARREN else {}
                st = M.fit_any(x, d, tr, targets=list(heads), seed=s, n_jobs=1, **kw)
                stage = "warren" if x in M.WARREN else "core"
                rel = f"{stage}/{fam}/{x}__seed{s}.pkl.gz"
                units[stage][f"{fam}|{x}|seed{s}"] = {"path": rel, "sha256": store.save(st, base / rel, model=x, seed=s,
                                                                                          family=fam),
                                                      "family": fam, "model": x, "seed": s}
        for stage, u in units.items():
            f = base / f"ea_prefit_manifest_{stage}_{fam}.json"
            f.write_text(json.dumps({"stage": stage, "family": fam, "units": u}))
            mans[f"{stage}:{fam}"] = {"path": f.name, "sha256": store.sha_file(f)}

    conf = ["log_sc", "ph", "log_cl"]
    ids_rec = {"design": "A", "h4": "not_run", "groups_scored": 22, "confirmatory_determinands": conf,
               "runs": list(eng), "runs_by_group": {g: sorted(grp.index[grp == g]) for g in letters}}
    ids = fdir / EA.IDS_NAME
    ids.write_text(json.dumps(ids_rec))
    os.chmod(ids, 0o444)

    lab = pd.DataFrame(index=pd.Index([titles[r] for r in eng], name=""))
    rng = np.random.default_rng(0)
    for head, col in {**PL.COLUMN_MAP, **PL.SENSITIVITY}.items():
        _, how, _ = LB.spec(head)
        v = Se[head.split(":")[0]].to_numpy(float) + rng.normal(scale=0.05, size=len(eng))
        lab[col] = 10 ** v if how == "log10" else v
    for c in HEADER["columns"][1:]:
        if c not in lab:
            lab[c] = 1.0
    ldir = tmp_path / "labels"
    ldir.mkdir()
    lf = ldir / EA.LABEL_NAME
    lab[HEADER["columns"][1:]].to_csv(lf)
    monkeypatch.setattr(EA, "LABEL_SIZE", lf.stat().st_size)
    monkeypatch.setattr(EA, "LABEL_MD5", hashlib.md5(lf.read_bytes()).hexdigest())

    ddir = paths.DATA_ROOT / "processed" / "ea_biofilm"
    ddir.mkdir(parents=True)
    (ddir / "samples.parquet").write_bytes(b"synthetic stand-in")
    fr = {"created": "2026-12-08", "status": "FROZEN", "authorised_by": "lead (test)", "ids_sha256": EA.sha_file(ids),
          "scoring_code_sha256": EA.scoring_code_sha256(), "models": models, "comparators": comps,
          "looks": {"M3E/test": {}},
          "data_snapshots": {"ea_biofilm": {"rel_dir": "processed/ea_biofilm", "patterns": ["*.parquet"],
                                            "content_sha256": TL.content_pin("processed/ea_biofilm", ["*.parquet"])}},
          "artifacts": {str(ids): EA.sha_file(ids)},
          "label_file": {"path": str(lf), "size": lf.stat().st_size, "md5": EA.LABEL_MD5, "sha256": EA.sha_file(lf)},
          "design": {"design": "A", "h4": "not_run", "groups_scored": 22, "confirmatory_determinands": conf,
                     "demoted_by_counts": [], "added_family": "run", "label_join": {"ea_field": "sample_title"},
                     "column_map": PL.COLUMN_MAP, "sensitivity": PL.SENSITIVITY},
          "ea_prefit": {"dir": "microbe/ea_prefit", "manifests": mans, "inputs": {}}}
    (fdir / EA.FREEZE_NAME).write_text(json.dumps(fr))
    return {"fdir": fdir, "fr": fr, "base": base, "eng": eng}


def _rows():
    p = paths.REGISTRY_PATH
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.is_file() else []


def _rewrite_freeze(w, **over):
    fr = {**w["fr"], **over}
    (w["fdir"] / EA.FREEZE_NAME).write_text(json.dumps(fr))


def test_the_look_runs_once_labels_open_only_after_the_seal_and_rows_are_recognised(world, monkeypatch):
    seen = {}
    real = LB.read_labels

    def guarded(path):
        seen["sealed_at_read"] = (EA.look_dir("M3E/test") / "PREDICTIONS_SAVED.json").is_file()
        seen["rows_at_read"] = [r["metric"] for r in _rows()]
        return real(path)

    monkeypatch.setattr(LB, "read_labels", guarded)
    assert FIN.main([]) == 0
    assert seen["sealed_at_read"] and seen["rows_at_read"] == ["look_claimed", "predictions_sealed"]
    rows = _rows()
    scoring = [r for r in rows if r["metric"] not in EA.SETUP_METRICS]
    assert scoring and all(r["workstream"] == "M3-microbe" and r["experiment"] == "M3E/test"
                           and r["split"].startswith("M3E/test/") and r["notes"] == FIN.STATEMENT for r in scoring)
    metrics = {r["metric"] for r in scoring}
    assert {"spearman_rho", "h3_added_claims", "h3_ton_label"} <= metrics and "part_not_scored" not in metrics
    added = {r["target"]: r for r in scoring if r["split"] == "M3E/test/added"}
    assert set(added) == set(PL.ADDED)
    assert added["ph"]["model"] == "xgb_v4mr" and added["log_tp"]["model"] == "ens_ridge_v4clr+xgb_v4clr"
    assert added["log_tp"]["extra"]["confirmatory"] is False and added["log_sc"]["extra"]["confirmatory"] is True
    assert set(added["log_sc"]["extra"]["vs"]) == set(world["fr"]["comparators"]["log_sc"])
    ton = [r for r in scoring if r["split"] == "M3E/test/ton"]
    assert {r["model"] for r in ton} == {"ens_ridge_v4clr+xgb_v4clr", "xgb_v4clr_150"}
    assert ton[0]["extra"]["n_tests_holm"] == 2 * len(world["fr"]["comparators"]["log_no3"])
    look = EA.look_dir("M3E/test")
    assert (look / "SCORED.json").is_file() and (look / "RESULTS.json").is_file()
    sealed = EA.pred_dir("M3E/test")
    assert (sealed / "predicted.json").is_file() and (sealed / "SHA256SUMS").is_file()
    assert json.loads((sealed / "predicted.json").read_text())["runs"] == list(world["eng"])
    with pytest.raises(EA.ProtectedDataError):            # one look only
        FIN.main([])
    with pytest.raises(EA.ProtectedDataError):            # the label file is closed for good
        EA.label_file("M3E/test", EA.load_freeze())


def test_a_failure_while_predicting_aborts_and_never_opens_the_labels(world, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("synthetic prediction failure")

    opened = []
    monkeypatch.setattr(LK, "predict", boom)
    monkeypatch.setattr(LB, "read_labels", lambda p: opened.append(p))
    with pytest.raises(RuntimeError):
        FIN.main([])
    assert (EA.look_dir("M3E/test") / "ABORTED.json").is_file() and not opened
    assert [r["metric"] for r in _rows()] == ["look_claimed", "look_aborted"]


def test_a_changed_state_or_list_is_refused_before_the_claim(world):
    st = next(world["base"].glob("core/P/*.pkl.gz"))
    os.chmod(st, 0o644)
    raw = st.read_bytes()
    st.write_bytes(raw + b"\0")
    with pytest.raises(LK.PinError):
        FIN.main([])
    st.write_bytes(raw)
    _rewrite_freeze(world, design={**world["fr"]["design"], "column_map": {**PL.COLUMN_MAP, "log_tp": "TN_oxidised"}})
    with pytest.raises(EA.ProtectedDataError):
        FIN.main([])
    comps = {**world["fr"]["comparators"], "ph": world["fr"]["comparators"]["ph"] + ["xgb_clr_tuned"]}
    _rewrite_freeze(world, comparators=comps)              # a comparator with no pinned state
    with pytest.raises(EA.ProtectedDataError):
        FIN.main([])
    assert not EA.look_dir("M3E/test").exists() and _rows() == []


def test_fewer_than_two_confirmatory_heads_left_allows_no_comparative_claim(world):
    _rewrite_freeze(world, design={**world["fr"]["design"], "demoted_by_counts": ["ph", "log_cl"]})
    assert FIN.main([]) == 0
    summ = [r for r in _rows() if r["metric"] == "h3_added_claims"][0]
    assert summ["extra"]["confirmatory_effective"] == ["log_sc"] and summ["extra"]["comparative_claims_allowed"] is False
    assert summ["value"] == 0.0


def test_an_ids_file_without_22_groups_is_refused_before_the_claim(world):
    ids = world["fdir"] / EA.IDS_NAME
    rec = json.loads(ids.read_text())
    gone = sorted(rec["runs_by_group"])[-1]
    rec["runs_by_group"]["A"] = sorted(rec["runs_by_group"]["A"] + rec["runs_by_group"].pop(gone))
    os.chmod(ids, 0o644)
    ids.write_text(json.dumps(rec))
    os.chmod(ids, 0o444)
    _rewrite_freeze(world, ids_sha256=EA.sha_file(ids), artifacts={str(ids): EA.sha_file(ids)})
    with pytest.raises(EA.ProtectedDataError, match="22 letter groups"):
        FIN.main([])
    assert not EA.look_dir("M3E/test").exists() and _rows() == []
