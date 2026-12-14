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
import subprocess
import sys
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
    pin_id = "pinEA0000001"                              # E6: a sandbox code_pin_ea row over the current fit modules
    files = {f: hashlib.sha256((REPO / f).read_bytes()).hexdigest() for f in FIN.FIT_MODULES}
    paths.REGISTRY_PATH.write_text(json.dumps({"id": pin_id, "workstream": "M3-microbe",
                                               "experiment": "microbe_round3/code_pin_ea", "metric": "n_files",
                                               "extra": {"files": files}}) + "\n")
    for fam, heads in (("P", PL.P_HEADS), ("G", PL.G_HEADS)):
        names = [models[fam]["candidate"], *models[fam]["secondary"]] + [x for h in heads for x in comps[h]]
        need = []
        for n in names:
            need += [x for x in M.members(n) if x not in need]
        units = {"core": {}, "warren": {}}
        for x in need:
            for s in ((0, 1, 2) if M.stochastic(x) else (0,)):          # E5: the full seed set
                kw = {"warren_heads": PL.warren_heads(fam, heads, [])} if x in M.WARREN else {}
                st = M.fit_any(x, d, tr, targets=list(heads), seed=s, n_jobs=1, **kw)
                stage = "warren" if x in M.WARREN else "core"
                rel = f"{stage}/{fam}/{x}__seed{s}.pkl.gz"
                units[stage][f"{fam}|{x}|seed{s}"] = {"path": rel, "sha256": store.save(st, base / rel, model=x, seed=s,
                                                                                          family=fam),
                                                      "family": fam, "model": x, "seed": s, "code_pin_row": pin_id}
        for stage, u in units.items():
            f = base / f"ea_prefit_manifest_{stage}_{fam}.json"
            f.write_text(json.dumps({"stage": stage, "family": fam, "units": u}))
            mans[f"{stage}:{fam}"] = {"path": f.name, "sha256": store.sha_file(f)}
            os.chmod(f, 0o444)
    closed = base / LK.CLOSED_NAME                          # E6: the closed England pre-fit record
    closed.write_text(json.dumps({"manifests": {k: v["sha256"] for k, v in mans.items()}}))
    os.chmod(closed, 0o444)

    conf = ["log_sc", "ph", "log_cl"]
    ids_rec = {"design": "A", "h4": "not_run", "groups_scored": 22, "confirmatory_determinands": conf,
               "runs": list(eng), "runs_by_group": {g: sorted(grp.index[grp == g]) for g in letters},
               "ea_models": {"by_family": models}, "comparators": comps}                # E5
    ids = fdir / EA.IDS_NAME
    ids.write_text(json.dumps(ids_rec))
    os.chmod(ids, 0o444)
    from sentinel.models.microbe_ea import counts as CN       # E7: test-sized thresholds; the pinned counts file

    for k in ("MIN_N", "MIN_GROUPS", "MIN_PER_GROUP"):
        monkeypatch.setattr(CN, k, 1)
    per = {h: {g: int((grp == g).sum()) for g in letters} for h in [*PL.COLUMN_MAP, *PL.SENSITIVITY]}
    cfile = fdir / CN.NAME
    cfile.write_text(json.dumps({"counts": {"n_linked": len(eng), "n_runs": len(eng), "labelled_by_head_group": per}}))
    os.chmod(cfile, 0o444)
    # E4: every England prediction made before the claim, pinned
    block = {"dir": "microbe/ea_prefit", "manifests": mans, "inputs": {}}
    pnames = {}
    for fam, heads in (("P", PL.P_HEADS), ("G", PL.G_HEADS)):
        nm = [models[fam]["candidate"], *models[fam]["secondary"]]
        for h in heads:
            nm += [x for x in comps[h] if x not in nm]
        pnames[fam] = nm
    ddir = paths.DATA_ROOT / "processed" / "ea_biofilm"              # the England data the predictions pin (X-2)
    ddir.mkdir(parents=True)
    (ddir / "samples.parquet").write_bytes(b"synthetic stand-in")
    oov = pd.DataFrame({"oov_read_share": np.linspace(0.0, 0.3, len(eng))}, index=pd.Index(sorted(map(str, eng))))
    prec = LK.write_predictions(block, pnames, ea, list(eng), paths.RUNS_ROOT / "microbe" / "ea_predictions" / "v1",
                                extra_frames={"oov_share": oov})            # as microbe_ea_predict.py writes it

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

    fr = {"created": "2026-12-08", "status": "FROZEN", "authorised_by": "lead (test)", "ids_sha256": EA.sha_file(ids),
          "scoring_code_sha256": EA.scoring_code_sha256(), "models": models, "comparators": comps,
          "looks": {"M3E/test": {}},
          "data_snapshots": {"ea_biofilm": {"rel_dir": "processed/ea_biofilm", "patterns": ["*.parquet"],
                                            "content_sha256": TL.content_pin("processed/ea_biofilm", ["*.parquet"])}},
          "artifacts": {str(ids): EA.sha_file(ids), str(cfile): EA.sha_file(cfile)},
          "ea_predictions": {"dir": "microbe/ea_predictions/v1", "sha256": prec["sha256"]},
          "label_file": {"path": str(lf), "size": lf.stat().st_size, "md5": EA.LABEL_MD5, "sha256": EA.sha_file(lf)},
          "design": {"design": "A", "h4": "not_run", "groups_scored": 22, "confirmatory_determinands": conf,
                     "demoted_by_counts": [], "added_family": "run", "label_join": {"ea_field": "sample_title"},
                     "column_map": PL.COLUMN_MAP, "sensitivity": PL.SENSITIVITY},
          "ea_prefit": {"dir": "microbe/ea_prefit", "manifests": mans, "inputs": {}, "code_pin_row": pin_id,
                        "closed": {"sha256": store.sha_file(closed)}}}
    (fdir / EA.FREEZE_NAME).write_text(json.dumps(fr))
    return {"fdir": fdir, "fr": fr, "base": base, "eng": eng, "cfile": cfile, "letters": letters}


def _rows():
    p = paths.REGISTRY_PATH
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.is_file() else []
    return [r for r in rows if r.get("experiment") != "microbe_round3/code_pin_ea"]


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
    monkeypatch.setattr(EA, "seal_predictions", boom)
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
    cf = world["cfile"]
    rec = json.loads(cf.read_text())
    for h in ("ph", "log_cl"):
        rec["counts"]["labelled_by_head_group"][h] = {g: 0 for g in world["letters"]}
    os.chmod(cf, 0o644)
    cf.write_text(json.dumps(rec))
    os.chmod(cf, 0o444)
    _rewrite_freeze(world, design={**world["fr"]["design"], "demoted_by_counts": ["ph", "log_cl"]},
                    artifacts={**world["fr"]["artifacts"], str(cf): EA.sha_file(cf)})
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
    _rewrite_freeze(world, ids_sha256=EA.sha_file(ids), artifacts={**world["fr"]["artifacts"], str(ids): EA.sha_file(ids)})
    with pytest.raises(EA.ProtectedDataError, match="22 letter groups"):
        FIN.main([])
    assert not EA.look_dir("M3E/test").exists() and _rows() == []


def test_e12_the_driver_refuses_without_python_I(world, monkeypatch):
    """England review E12: the -I check is real (the other tests patch it out)."""
    monkeypatch.setattr(FIN, "require_isolated", _load_driver().require_isolated)
    with pytest.raises(SystemExit, match="python -I"):
        FIN.main([])
    assert _rows() == [] and not EA.look_dir("M3E/test").exists()


def test_e11_an_interrupt_after_the_seal_is_recorded_and_closes_the_look(world, monkeypatch):
    """England review E11 (failing before the fix): a KeyboardInterrupt in scoring left the look sealed, unscored and
    unrecorded."""
    def boom(fr, look):
        raise KeyboardInterrupt("synthetic interrupt after the seal")

    monkeypatch.setattr(FIN, "score", boom)
    with pytest.raises(KeyboardInterrupt):
        FIN.main([])
    metrics = [r["metric"] for r in _rows()]
    assert metrics == ["look_claimed", "predictions_sealed", "look_not_scored"]
    assert (EA.look_dir("M3E/test") / "SCORED.json").is_file()


def test_e5_a_freeze_list_short_of_the_ids_record_is_refused(world):
    """England review E5 (failing before the fix): only non-empty lists were checked."""
    comps = {**world["fr"]["comparators"], "ph": ["global_mean", "ridge_doy"]}      # warren_xgb_exact dropped
    _rewrite_freeze(world, comparators=comps)
    with pytest.raises(EA.ProtectedDataError, match="E5"):
        FIN.main([])
    assert _rows() == []


def test_e5_e6_a_missing_seed_or_a_foreign_code_pin_is_refused(world):
    """England review E5/E6 (failing before the fix): one seed of a stochastic model is missing; then a unit records
    a code pin whose fit modules differ."""
    base = world["base"]
    mp = base / "ea_prefit_manifest_core_P.json"
    man = json.loads(mp.read_text())
    k = next(k for k, e in man["units"].items() if e["model"] == "xgb_v4clr" and e["seed"] == 2)
    gone = man["units"].pop(k)
    os.chmod(mp, 0o644)
    mp.write_text(json.dumps(man))
    os.chmod(mp, 0o444)
    closed = base / LK.CLOSED_NAME
    pins = {**world["fr"]["ea_prefit"]["manifests"], "core:P": {"path": mp.name, "sha256": store.sha_file(mp)}}
    os.chmod(closed, 0o644)
    closed.write_text(json.dumps({"manifests": {kk: v["sha256"] for kk, v in pins.items()}}))
    os.chmod(closed, 0o444)
    _rewrite_freeze(world, ea_prefit={**world["fr"]["ea_prefit"], "manifests": pins,
                                      "closed": {"sha256": store.sha_file(closed)}})
    with pytest.raises(EA.ProtectedDataError, match="seeds"):
        FIN.main([])
    man["units"][k] = {**gone, "code_pin_row": "foreignpin01"}
    os.chmod(mp, 0o644)
    mp.write_text(json.dumps(man))
    os.chmod(mp, 0o444)
    pins["core:P"] = {"path": mp.name, "sha256": store.sha_file(mp)}
    os.chmod(closed, 0o644)
    closed.write_text(json.dumps({"manifests": {kk: v["sha256"] for kk, v in pins.items()}}))
    os.chmod(closed, 0o444)
    _rewrite_freeze(world, ea_prefit={**world["fr"]["ea_prefit"], "manifests": pins,
                                      "closed": {"sha256": store.sha_file(closed)}})
    with pytest.raises(EA.ProtectedDataError, match="E6"):
        FIN.main([])
    assert _rows() == [] and not EA.look_dir("M3E/test").exists()


def test_e7_a_freeze_whose_decisions_differ_from_the_counts_is_refused(world):
    """England review E7 (failing before the fix): the §4.5 decisions were taken on trust from the freeze."""
    _rewrite_freeze(world, design={**world["fr"]["design"], "demoted_by_counts": ["ph"]})
    with pytest.raises(EA.ProtectedDataError, match="recomputed from the counts"):
        FIN.main([])
    assert _rows() == []


def test_e4_predictions_are_made_before_the_claim_and_verified(world, monkeypatch):
    """England review E4 (failing before the fix): every comparator was first predicted inside the claim. Now the look
    predicts nothing; a changed pinned prediction is refused before the claim."""
    from sentinel.models.microbe_ea import models as MM

    monkeypatch.setattr(MM, "predict_any", lambda *a, **k: (_ for _ in ()).throw(AssertionError("predicted in the look")))
    d = paths.RUNS_ROOT / "microbe" / "ea_predictions" / "v1"
    f = next(d.glob("P__xgb_v4clr_150__seed1.parquet"))
    raw = f.read_bytes()
    os.chmod(f, 0o644)
    f.write_bytes(raw + b"\0")
    with pytest.raises(LK.PinError, match="E4"):
        FIN.main([])
    assert _rows() == []
    f.write_bytes(raw)
    os.chmod(f, 0o444)
    assert FIN.main([]) == 0                              # nothing is predicted inside the claim


def test_x1_a_cell_counts_as_labelled_only_if_it_parses_to_a_finite_number():
    """England re-check X-1 (failing before the fix): the count-only script counted any non-empty text, so "NA" or a
    censored "<0.01" kept a head confirmatory that the scorer would see as missing."""
    from sentinel.models.microbe_ea import counts as CN

    linked = pd.DataFrame({"tn": ["1.2", "NA", "<0.01", " ", "inf", "3", "0.5", None, "-inf"]},
                          index=[f"r{i}" for i in range(9)])
    group = {f"r{i}": ("A" if i < 4 else "B") for i in range(9)}
    lab, nonnum = CN.count_cells(linked, {"log_no3": "tn"}, group)
    # England re-check Z-3: a "-inf" cell on a log10 head is floored by the scorer, so it counts as labelled (this
    # fails if count_cells drops the head, the reviewer's probe RN2)
    assert lab == {"log_no3": {"A": 1, "B": 3}}                   # 1.2 | 3, 0.5, -inf
    assert nonnum == {"log_no3": {"A": 2, "B": 1}}                # NA, <0.01 | inf
    labelled = CN.decisions({"n_linked": 10, "labelled_by_head_group": {"log_tp": {g: 12 for g in "ABCDEFGHIJ"}}},
                            10, ["log_tp"])
    assert labelled["demoted_by_counts"] == ["log_tp"]            # 120 < 500 labelled: demoted


def test_n2_labelled_is_the_scorers_own_test_per_head():
    """England re-check N-2: with the head, labelled is isfinite(transform(cell, head)); a literal "-inf" on a log10
    head is floored by the scorer, so it is labelled there, and every other cell agrees."""
    cells = ["1.2", "NA", "<0.01", "", "inf", "-inf", "0", "-3", "1e5", " 7 "]
    for head in ("log_no3", "do", "ph"):
        want = np.isfinite(LB.transform(cells, head).to_numpy(float))
        assert (LB.labelled(cells, head).to_numpy() == want).all()
    assert LB.labelled(["-inf"], "log_no3").iloc[0] and not LB.labelled(["-inf"]).iloc[0]


def test_x2_the_predictions_are_tied_to_the_frozen_inputs_and_data(world):
    """England re-check X-2 (failing before the fix): the prediction manifest was not compared with the freeze's
    pre-fit inputs, and recorded no England data pin."""
    fr = json.loads((world["fdir"] / EA.FREEZE_NAME).read_text())
    LK.verify_predictions(fr)
    other = {**fr, "ea_prefit": {**fr["ea_prefit"], "inputs": {"neon_window_taxonomy": {"path": "t", "sha256": "0" * 64}}}}
    with pytest.raises(LK.PinError, match="inputs"):
        LK.verify_predictions(other)
    f = paths.DATA_ROOT / "processed" / "ea_biofilm" / "samples.parquet"
    f.write_bytes(b"another England table")
    with pytest.raises(LK.PinError, match="England data"):
        LK.verify_predictions(fr)


def test_x3_the_england_units_are_tied_to_microbe_geo(world):
    """England re-check X-3 (failing before the fix): microbe_geo.py supplies family G's training targets and the GEO
    transforms, but a unit's code-pin row was not checked for it."""
    geo = "sentinel/data/microbe_geo.py"
    files = {f: hashlib.sha256((REPO / f).read_bytes()).hexdigest() for f in {*FIN.FIT_MODULES, geo}}
    with paths.REGISTRY_PATH.open("a") as fh:
        fh.write(json.dumps({"id": "pinEAgeo0001", "workstream": "M3-microbe", "experiment": "microbe_round3/code_pin_ea",
                             "metric": "n_files", "extra": {"files": dict(files, **{geo: "0" * 64})}}) + "\n")
    fr = {"ea_prefit": {"code_pin_row": world["fr"]["ea_prefit"]["code_pin_row"]}}
    with pytest.raises(EA.ProtectedDataError, match="microbe_geo"):
        FIN.check_code_ties(fr, {"core:G": {"units": {"u1": {"code_pin_row": "pinEAgeo0001"}}}})


def test_x4_the_report_summarises_the_oov_share(world):
    """England re-check X-4 (failing before the fix): the sealed per-sample OOV share was never summarised."""
    assert FIN.main([]) == 0
    res = json.loads((EA.look_dir("M3E/test") / "RESULTS.json").read_text())
    o = res["facts"]["oov_share"]
    assert o["n"] == len(world["eng"]) and len(o["quartiles"]) == 3 and o["min"] <= o["quartiles"][1] <= o["max"]
    summ = [r for r in _rows() if r["metric"] == "h3_added_claims"]
    assert summ and summ[0]["extra"]["oov_share"]["quartiles"] == o["quartiles"]


def test_n3_a_freeze_pinning_ea_biofilm_otherwise_is_refused(world):
    """England re-check N-3: the freeze-spec check of X-2 had no test (removing it left the file green)."""
    fr = json.loads((world["fdir"] / EA.FREEZE_NAME).read_text())
    snap = fr["data_snapshots"]["ea_biofilm"]
    other = {**fr, "data_snapshots": {"ea_biofilm": {**snap, "patterns": ["samples.parquet"]}}}
    with pytest.raises(LK.PinError, match="must pin ea_biofilm"):
        LK.verify_predictions(other)


def test_dev06_every_row_and_the_results_carry_the_n3_label_text(world):
    """Ruling rev1 N-3 (deviations 06): every label text says the comparisons are against the published methods and
    the stamped baselines, and that TabPFN was excluded by project decision."""
    assert FIN.main([]) == 0
    assert FIN.LABEL_TEXT.startswith("Comparisons are against the published methods for this task")
    res = json.loads((EA.look_dir("M3E/test") / "RESULTS.json").read_text())
    assert res["label_text"] == FIN.LABEL_TEXT
    rows = [r for r in _rows() if (r.get("extra") or {}).get("statement") == FIN.STATEMENT]    # the scoring rows
    assert len(rows) >= 5 and all(r["extra"].get("label_text") == FIN.LABEL_TEXT for r in rows)
    assert "descriptive_tabpfn" not in json.dumps(res)          # no head is demoted because of TabPFN


def test_dev06_a_freeze_listing_tabpfn_is_refused(world):
    """No TabPFN in any look (deviations 05/06): a TabPFN comparator in the freeze's lists is refused before the
    claim."""
    fr = json.loads((world["fdir"] / EA.FREEZE_NAME).read_text())
    ids = json.loads((world["fdir"] / EA.IDS_NAME).read_text())
    h = next(iter(fr["comparators"]))
    fr["comparators"][h] = fr["comparators"][h] + ["tabpfn_clr"]
    with pytest.raises(EA.ProtectedDataError, match="TabPFN"):
        FIN.check_lists_against_ids(fr, ids)


# --------------------------------------------------------------------------- England re-check Z-1, Z-2, Z-5, Z-6
def test_z1_the_look_not_scored_row_carries_the_label_text(tmp_path, monkeypatch):
    """England re-check Z-1 (fails on 889ac6dba6e1): the row written when scoring fails after the seal is a scoring
    row, so it carries the N-3 label text like every other one."""
    monkeypatch.setattr(paths, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(EA, "mark_scored", lambda look, summary: None)
    FIN.score_failed({"_sha256": "f" * 64}, "M3E/test", "the label file could not be linked")
    rows = [json.loads(x) for x in paths.REGISTRY_PATH.read_text().splitlines() if x.strip()]
    assert [r["metric"] for r in rows] == ["look_not_scored"]
    assert rows[0]["extra"]["label_text"] == FIN.LABEL_TEXT


@pytest.mark.parametrize("where", ["ids_names", "manifest_unit", "gpu_unit"])
def test_z2_the_prediction_script_refuses_tabpfn_before_any_prediction(tmp_path, monkeypatch, where):
    """England re-check Z-2: the prediction script's own TabPFN refusal now has a test. The refusal was already in
    889ac6dba6e1, so this passes there. It FAILS when the refusal is removed (the reviewer's probe PD8), because the
    script then reaches the prediction step, which is stubbed here to raise."""
    spec = importlib.util.spec_from_file_location("microbe_ea_predict_z2", REPO / "scripts/eval/microbe_ea_predict.py")
    PR = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(PR)
    monkeypatch.setattr(paths, "RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(PR.EP, "code_pin", lambda *a, **k: {"id": "pin"})
    monkeypatch.setattr(EA, "load_ids", lambda *a, **k: {})
    monkeypatch.setattr(PR, "block_from_closed", lambda *a, **k: {})
    monkeypatch.setattr(LK, "closed_record", lambda *a, **k: {})
    monkeypatch.setattr(LK, "verify_pinned", lambda *a, **k: {})
    names = {"f": ["xgb_clr", "tabpfn_clr" if where == "ids_names" else "rf_clr"]}
    monkeypatch.setattr(PR, "names_from_ids", lambda ids: names)
    unit = {"model": "tabpfn_v4clr" if where == "manifest_unit" else "xgb_clr"}
    monkeypatch.setattr(LK, "load_manifests", lambda block: {"P": {"units": {"u": unit}}})
    monkeypatch.setattr(LK, "needs_gpu", lambda mans: where == "gpu_unit")

    def reached(*a, **k):
        raise AssertionError("the prediction step was reached: TabPFN was not refused")

    monkeypatch.setattr(PR, "TrainingRun", reached)
    with pytest.raises(SystemExit, match="TabPFN is used nowhere"):
        PR.main(["--version", "vtest"])


def test_z5_the_driver_docstring_says_tabpfn_is_used_nowhere():
    """England re-check Z-5 (fails on 889ac6dba6e1, whose docstring said TabPFN's in-context fit ran)."""
    assert "in-context fit ran" not in FIN.__doc__ and "TabPFN is used nowhere" in FIN.__doc__


def test_z6_the_england_pin_carries_the_deviations_06_rulings():
    """England re-check Z-6 (fails on 889ac6dba6e1)."""
    spec = importlib.util.spec_from_file_location("microbe_ea_code_pin_z6", REPO / "scripts/eval/microbe_ea_code_pin.py")
    CP = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(CP)
    assert "docs/preregistration/microbe_round3_deviations_06_lead_rulings.md" in CP.CODE


# --------------------------------------------------------------------------- lead E-1, E-2, E-3 (before the England FREEZE)
E_LOOK = "M3E/test"


class _NullRun:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def metric(self, *a, **k):
        pass

    def note(self, *a, **k):
        pass


def test_e1_the_england_preload_imports_every_scoring_module_and_never_tabpfn(tmp_path):
    """Lead E-1 (fails on 82c9d633ba4f: no preload). In a clean interpreter, every ``sentinel`` module of the England
    scoring closure is imported, and never the TabPFN library or torch."""
    probe = tmp_path / "ea_preload_probe.py"
    probe.write_text(
        "import importlib.util, json, sys\n"
        f"spec = importlib.util.spec_from_file_location('fin', {str(REPO / 'scripts/eval/microbe_ea_final.py')!r})\n"
        "fin = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(fin)\n"
        "from sentinel.models.microbe import testlook as TL\n"
        "names = fin.preload_scoring_modules()\n"
        "want = sorted({r[:-3].replace('/', '.').removesuffix('.__init__')\n"
        "               for r in TL.import_closure(fin.EA.CODE_ROOT, fin.EA.ENTRY_POINTS)\n"
        "               if r.startswith('sentinel/') and r.endswith('.py')})\n"
        "print(json.dumps({'names': names, 'want': want, 'missing': [n for n in want if n not in sys.modules],\n"
        "                  'heavy': [m for m in sys.modules if m.split('.')[0] in ('tabpfn', 'torch')]}))\n")
    out = subprocess.run([sys.executable, "-B", str(probe)], capture_output=True, text=True, cwd=str(REPO),
                         env={**os.environ, "PYTHONPATH": str(REPO)}, timeout=900)
    assert out.returncode == 0, out.stderr[-2000:]
    rec = json.loads(out.stdout.strip().splitlines()[-1])
    assert rec["names"] == rec["want"] and len(rec["want"]) > 10
    assert rec["missing"] == [] and rec["heavy"] == []


def test_e1_main_preloads_first_and_records_a_changed_code_hash_without_refusing(monkeypatch):
    """Lead E-1 (fails on 82c9d633ba4f). The driver imports every England scoring module first, before the freeze's
    hash check and the claim. Immediately before scoring it re-checks the hash. A mismatch is passed to the scoring
    (for the decision row) and written into the look record, and scoring goes on: England has no rescore path."""
    from sentinel.models.microbe_ea import counts as CN

    calls, got = [], {}
    fr = {"looks": {E_LOOK: {}}, "scoring_code_sha256": "f" * 64, "_sha256": "e" * 64}

    def rec(name, value=None):
        def f(*a, **k):
            calls.append(name)
            return value
        return f

    monkeypatch.setattr(FIN, "require_isolated", rec("isolated"))
    monkeypatch.setattr(FIN, "preload_scoring_modules", rec("preload", []))
    monkeypatch.setattr(EA, "load_freeze", rec("load_freeze", fr))
    for name in ("verify_data_pins", "verify_artifacts", "claim"):
        monkeypatch.setattr(EA, name, rec(name, {}))
    monkeypatch.setattr(EA, "load_ids", rec("load_ids", {}))
    for name in ("check_freeze", "check_lists_against_ids", "check_states", "check_ids", "install_signal_abort",
                 "predict_and_seal"):
        monkeypatch.setattr(FIN, name, rec(name, {"counts": {}}))
    monkeypatch.setattr(FIN, "check_predictions", rec("check_predictions", ("pdir", {})))
    monkeypatch.setattr(CN, "check_against", rec("check_against", {}))
    monkeypatch.setattr(runlog, "TrainingRun", lambda *a, **k: _NullRun())
    monkeypatch.setattr(EA, "scoring_code_sha256", lambda *a, **k: calls.append("code_hash") or "0" * 64)

    def score(fr, look):
        calls.append("score")
        got["recheck"] = fr.get("_scoring_code_recheck")
        return {"rows": 1, "errors": [], "scoring_code_recheck": got["recheck"]}

    monkeypatch.setattr(FIN, "score", score)
    monkeypatch.setattr(EA, "mark_scored", lambda look, summary: got.setdefault("marked", summary))
    assert FIN.main([]) == 0
    order = [calls.index(c) for c in ("isolated", "preload", "load_freeze", "claim", "code_hash", "score")]
    assert order == sorted(order)
    assert got["recheck"] == {"freeze": "f" * 64, "now": "0" * 64, "match": False}
    assert got["marked"]["scoring_code_recheck"]["match"] is False


def test_e2_every_row_is_checked_first_and_a_non_finite_row_is_a_status(tmp_path, monkeypatch):
    """Lead E-2 (fails on 82c9d633ba4f: rows were written one by one, so a part that could not be built, or a
    non-finite TON label, left a partial look). Every row is built and checked first. The secondary part that cannot
    be built logs nothing, gets a ``part_not_scored`` row and is listed on the decision row. The non-finite TON label
    is never logged: it is listed on the decision row. Every other row is written."""
    monkeypatch.setattr(paths, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    fr = {"_sha256": "f" * 64, "ids_sha256": "e" * 64, "models": {"P": {"candidate": "cand"}}}
    good = {"candidate": "cand", "rho": 0.4, "n": 30, "ci_low": 0.1, "ci_high": 0.6, "r2": 0.1,
            "r2_group_centred": 0.05, "confirmatory": True, "claim": True, "vs": {}, "described": {}}
    res = {"confirmatory_effective": ["log_sc", "ph"], "comparative_claims_allowed": True,
           "added": {"log_sc": dict(good), "ph": dict(good, claim=False)},
           "secondary": {"P:x": {"log_sc": {"candidate": "x", "rho": 0.2}}},     # no "vs": this part cannot be built
           "ton": {"head": "log_no3", "n_tests": 2,
                   "models": {"cand": dict(good, label=float("nan"), vs={"ref": {"better_than": True}})}}}
    FIN.log_rows(fr, E_LOOK, res, {}, {"n_runs": 40})
    rows = [json.loads(x) for x in paths.REGISTRY_PATH.read_text().splitlines() if x.strip()]
    assert all(np.isfinite(r["value"]) for r in rows)
    names = [r["metric"] for r in rows]
    dec = [r for r in rows if r["metric"] == "h3_added_claims"]
    assert len(dec) == 1 and dec[0]["value"] == 1.0
    assert dec[0]["extra"]["parts_not_logged"] == ["secondary"]
    assert [k for k in dec[0]["extra"]["rows_not_logged"] if k.startswith("ton_label|h3_ton_label")]
    assert "h3_ton_label" not in names and names.count("spearman_rho") == 3             # 2 added + the TON candidate
    assert [r["extra"]["part"] for r in rows if r["metric"] == "part_not_scored"] == ["secondary"]


def test_e3_the_look_is_always_marked_scored(tmp_path, monkeypatch):
    """Lead E-3 (fails on 82c9d633ba4f): a summary that cannot be serialised still marks the look scored, with its
    error, and leaves no half-written file."""
    monkeypatch.setattr(paths, "RUNS_ROOT", tmp_path / "runs")
    FIN.mark_scored_always(E_LOOK, {"rows": 3, "odd": {("tuple", "key"): 1}})
    rec = json.loads((EA.look_dir(E_LOOK) / "SCORED.json").read_text())
    assert "summary_not_serialisable" in rec and rec["summary_keys"] == ["odd", "rows"]


def test_e1_the_recheck_never_raises_and_records_why():
    """E-1 re-verify (fails on 59cf14484b09): a hash that cannot be computed is a recorded mismatch, not an error."""
    import unittest.mock as um

    with um.patch.object(EA, "scoring_code_sha256", side_effect=SyntaxError("invalid syntax")):
        rec = FIN.recheck_scoring_code({"scoring_code_sha256": "f" * 64})
    assert rec["match"] is False and rec["now"] is None and rec["error"].startswith("SyntaxError")


@pytest.mark.parametrize("fault", [FileNotFoundError("sentinel/eval/metrics.py"), SyntaxError("invalid syntax")],
                         ids=["file_deleted", "file_unparseable"])
def test_e1_probe_a_recheck_that_cannot_hash_still_scores_the_look(monkeypatch, fault):
    """The reviewer's E-1 probe (scratch eaprobe/test_e1_recheck_probe.py), adopted; fails on 59cf14484b09, where the
    re-check ran after the seal outside the try, so the look died with no score, no failure row and no SCORED.json."""
    from sentinel.models.microbe_ea import counts as CN

    calls, got = [], {}
    fr = {"looks": {E_LOOK: {}}, "scoring_code_sha256": "f" * 64, "_sha256": "e" * 64}

    def rec(name, value=None):
        def f(*a, **k):
            calls.append(name)
            return value
        return f

    monkeypatch.setattr(FIN, "require_isolated", rec("isolated"))
    monkeypatch.setattr(FIN, "preload_scoring_modules", rec("preload", []))
    monkeypatch.setattr(EA, "load_freeze", rec("load_freeze", fr))
    for name in ("verify_data_pins", "verify_artifacts", "claim"):
        monkeypatch.setattr(EA, name, rec(name, {}))
    monkeypatch.setattr(EA, "load_ids", rec("load_ids", {}))
    for name in ("check_freeze", "check_lists_against_ids", "check_states", "check_ids", "install_signal_abort",
                 "predict_and_seal"):
        monkeypatch.setattr(FIN, name, rec(name, {"counts": {}}))
    monkeypatch.setattr(FIN, "check_predictions", rec("check_predictions", ("pdir", {})))
    monkeypatch.setattr(CN, "check_against", rec("check_against", {}))
    monkeypatch.setattr(runlog, "TrainingRun", lambda *a, **k: _NullRun())

    def hash_fails(*a, **k):
        calls.append("code_hash")
        raise fault

    def score(fr, look):
        calls.append("score")
        got["recheck"] = fr.get("_scoring_code_recheck")
        return {"rows": 1, "errors": [], "scoring_code_recheck": got["recheck"]}

    monkeypatch.setattr(EA, "scoring_code_sha256", hash_fails)
    monkeypatch.setattr(FIN, "score", score)
    monkeypatch.setattr(EA, "mark_scored", lambda look, summary: got.setdefault("marked", summary))
    assert FIN.main([]) == 0
    assert calls.index("code_hash") < calls.index("score")
    assert got["recheck"]["match"] is False and got["recheck"]["error"].startswith(type(fault).__name__)
    assert got["marked"]["scoring_code_recheck"]["match"] is False
