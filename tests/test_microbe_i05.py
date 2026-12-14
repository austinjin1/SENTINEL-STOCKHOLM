# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The I-05 review fixes of the NEON look (docs/preregistration/reviews/microbe_neon_i05_review_20261208.md).
Each test fails on NEON pin 17109135a345.

| Item | What is tested |
|---|---|
| I5-1 | the time-matched sensitivity (protocol §2.2) |
| I5-2 | the event maps checked before the claim, and the candidate's `event_maps` key |
| I5-4 | the label text |
| I5-5 | claims per look |
| I5-6 | the governing files verified and listed |
| info | a missing listed artefact is refused |
| R-1 (re-review) | a family's rows are all checked before the first is logged; a sensitivity without an estimate gets no row |

I5-3 is in `tests/test_microbe_event_maps.py`; the end-to-end rows are in `tests/test_microbe_ssb_scoring.py`. The R-1
end-to-end tests are in the same two files.
SYNTHETIC files only; the registry, runs root and freeze directory are under tmp_path."""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentinel.core import paths
from sentinel.models.microbe import seed_rule as SR
from sentinel.models.microbe import testlook as TL

REPO = Path(__file__).resolve().parents[1]
N3 = ("Comparisons are against the published methods for this task and the stamped baselines; TabPFN, a "
      "general-purpose tabular model not used for this task, was excluded by project decision.")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(paths, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path / "repo")
    fdir = tmp_path / "prereg"
    fdir.mkdir()
    (fdir / "microbe_split.json").write_text("{}")
    monkeypatch.setattr(TL, "FREEZE_DIR", fdir)
    return tmp_path


def _freeze():
    return {"_path": "x", "_sha256": "f" * 64, "scoring_code_sha256": "abc"}


# ------------------------------------------------------------------------------------------------ I5-5
def test_i5_5_claims_are_per_look_and_each_look_claims_once(sandbox):
    fr = _freeze()
    TL.claim("M3/test", fr)
    with pytest.raises(TL.ProtectedDataError, match="one look at a time"):
        TL.claim("M3/test_b", fr)                                  # the first look is open
    TL.mark_scored("M3/test", {"status": "scored"})
    TL.claim("M3/test_b", fr)                                      # failing before: any M3 test row refused it
    for look in ("M3/test", "M3/test_b"):
        with pytest.raises(TL.ProtectedDataError):
            TL.claim(look, fr)                                     # a second claim of the same look


def test_i5_5_a_legacy_row_still_blocks_its_own_look(sandbox):
    paths.REGISTRY_PATH.write_text(json.dumps({"workstream": TL.WORKSTREAM, "experiment": "microbe_test",
                                               "metric": "r2"}) + "\n")
    with pytest.raises(TL.ProtectedDataError, match="this look was used"):
        TL.claim("M3/test", _freeze())
    TL.claim("M3/test_b", _freeze())


# ------------------------------------------------------------------------------------------------ I5-6
def test_i5_6_every_governing_file_is_verified_before_the_claim(sandbox):
    root = paths.REPO_ROOT
    root.mkdir(parents=True)
    (root / "a.md").write_text("ruling")
    fr = {"governing_sha256": {"a.md": hashlib.sha256(b"ruling").hexdigest()}}
    assert TL.verify_governing(fr) == {"a.md": hashlib.sha256(b"ruling").hexdigest()}
    (root / "a.md").write_text("ruling, edited")
    with pytest.raises(TL.ProtectedDataError, match="changed"):
        TL.verify_governing(fr)
    with pytest.raises(TL.ProtectedDataError, match="pins no governing"):
        TL.verify_governing({})


def test_i5_6_the_candidate_governs_with_every_stamped_round3_file():
    W = _load("candidate_writer_i05", "scripts/eval/microbe_freeze_candidate_v2.py")
    need = {f"docs/preregistration/microbe_round3_deviations_0{k}.md" for k in (3, 4, 5, 6)}
    need |= {f"docs/preregistration/microbe_round3_deviations_0{k}_lead_rulings.md" for k in (3, 4, 6)}
    need |= {"docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208.md",
             "docs/plans/round3/LEAD_RULING_NO_TABPFN_20261208_rev1.md"}
    assert need <= set(W.GOVERNING)


# ------------------------------------------------------------------------------------------------ I5-2, I5-4, info
def test_i5_2_and_i5_4_the_candidate_names_the_event_maps_and_the_label_text():
    W = _load("candidate_writer_i05b", "scripts/eval/microbe_freeze_candidate_v2.py")
    keys = W.look_keys()
    assert keys == {"event_maps": "docs/preregistration/microbe_event_maps.json", "label_text": N3}
    assert TL.LABEL_TEXT == N3


def test_info_a_listed_artefact_that_does_not_exist_is_refused(tmp_path):
    W = _load("candidate_writer_i05c", "scripts/eval/microbe_freeze_candidate_v2.py")
    f = tmp_path / "x.json"
    f.write_text("{}")
    assert W.collect_artifacts([str(f)]) == {str(f): TL.sha_file(f)}
    with pytest.raises(SystemExit, match="do not exist"):
        W.collect_artifacts([str(f), str(tmp_path / "missing.json")])


def _maps_fr(root):
    ev = {"E5b": {"target": "log_tp", "models": {"cand": {}, "ref1": {}},
                  "climatology": {"kind": "l2_logistic"}, "prevalence": 0.3}}
    f = root / "maps.json"
    f.write_text(json.dumps({"events": ev}))
    fr = {"event_maps": "maps.json", "artifacts": {"maps.json": TL.sha_file(f)},
          "model": {"name": "cand", "comparators": ["ref1"]}}
    return fr, f, ev


def test_i5_2_the_event_maps_are_checked_before_the_claim(sandbox):
    FIN = _load("microbe_final_i05", "scripts/eval/microbe_final.py")
    root = paths.REPO_ROOT
    root.mkdir(parents=True)
    fr, f, ev = _maps_fr(root)
    assert FIN.check_event_maps(fr) == {"events": ["E5b"]}
    with pytest.raises(TL.ProtectedDataError, match="names no event_maps"):
        FIN.check_event_maps({k: v for k, v in fr.items() if k != "event_maps"})
    with pytest.raises(TL.ProtectedDataError, match="artifact pin"):
        FIN.check_event_maps({**fr, "artifacts": {"maps.json": "0" * 64}})
    for broken, why in ((dict(ev["E5b"], models={"cand": {}, "other": {}}), "not a frozen prediction"),
                        (dict(ev["E5b"], climatology={}), "climatology"),
                        (dict(ev["E5b"], models={"ref1": {}}), "no map of M")):
        f.write_text(json.dumps({"events": {"E5b": broken}}))
        with pytest.raises(TL.ProtectedDataError, match=why):
            FIN.check_event_maps({**fr, "artifacts": {"maps.json": TL.sha_file(f)}})


# ------------------------------------------------------------------------------------------------ I5-1
def test_i5_1_the_sensitivity_drops_only_the_time_matched_rows():
    rng = np.random.default_rng(4)
    n = 60
    ids = [f"s{i}" for i in range(n)]
    y = rng.normal(size=n)
    S = pd.DataFrame({"log_tp": y, "chem_match": ["time" if i % 5 == 0 else "parent" for i in range(n)],
                      "domain_id": [f"D{i % 6}" for i in range(n)], "site_id": [f"S{i % 12}" for i in range(n)]},
                     index=ids)
    good = pd.DataFrame({"log_tp": y + rng.normal(0, 0.3, n)}, index=ids)
    bad = pd.DataFrame({"log_tp": rng.normal(size=n)}, index=ids)
    good.loc[S["chem_match"] == "time", "log_tp"] = 50.0               # wild only on the time-matched rows
    out = SR.time_match_sensitivity(S, {"cand": good, "ref": bad}, "cand", {"log_tp": ["ref"]}, ["log_tp"],
                                    n_boot=200)["log_tp"]
    assert out["n_time_matched_excluded"] == 12 and out["n"] == 48
    assert out["r2"] > 0.5 and out["vs"]["ref"]["diff"] > 0                # the time-matched rows are excluded


# ------------------------------------------------------------------------------------------------ R-1 (re-review)
def _row(metric, value, **kw):
    return dict({"workstream": TL.WORKSTREAM, "experiment": "M3/test", "model": "cand", "metric": metric,
                 "value": value, "split": "M3/test/geo"}, **kw)


@pytest.mark.parametrize("bad", [{"value": float("nan")}, {"value": float("inf")}, {"value": None},
                                 {"n": float("nan")}, {"oops": 1}, {"extra": {("tuple", "key"): 1}}],
                         ids=["nan_value", "inf_value", "no_value", "nan_n", "unknown_keyword", "not_serialisable"])
def test_r1_log_family_checks_every_row_before_it_logs_any(sandbox, bad):
    """I-05 re-review R-1 items 1-2: a fault in the LAST row of a family (a non-finite value, a field that does not
    convert, a row that does not serialise) stops it before the first row is written."""
    rows = [_row("r2", 0.5, target="a"), _row("r2", 0.4, target="b"), _row("hgeo_targets_passing", 1.0)]
    rows[-1] = {**rows[-1], **bad}
    with pytest.raises((ValueError, TypeError)):
        TL.log_family(rows)
    assert not paths.REGISTRY_PATH.exists()
    assert TL.log_family(rows[:2]) == 2 and len(paths.REGISTRY_PATH.read_text().splitlines()) == 2


def test_r1_a_sensitivity_target_without_an_estimate_gets_no_row(sandbox):
    """I-05 re-review R-1: a target whose sensitivity has too few rows is returned for the summary row, not logged as a
    NaN row (``log_result`` refuses NaN, which stopped the family part way)."""
    sens = {"a": {"r2": 0.3, "n": 40, "n_time_matched_excluded": 5, "vs": {}},
            "b": {"n_time_matched_excluded": 52, "status": "fewer than 10 rows without time-matched chemistry"}}
    base = {"workstream": TL.WORKSTREAM, "experiment": "M3/test", "model": "cand"}
    rows, not_est = TL.sensitivity_rows(sens, base, "M3/test/geo/sens_no_time_match", {"rule": "x"})
    assert [r["target"] for r in rows] == ["a"] and not_est == {"b": sens["b"]["status"]}
    assert rows[0]["extra"]["descriptive"] is True and rows[0]["extra"]["label_text"] == TL.LABEL_TEXT
    assert TL.log_family(rows) == 1



def test_r1_a_failing_sensitivity_is_recorded_and_never_raised():
    """I-05 re-review R-1 item 3: a descriptive analysis never stops the family. A failure in the computation or in
    its rows is returned as text for the decision row."""
    def boom():
        raise RuntimeError("sensitivity broke")

    sens, rows, not_est, failed = TL.descriptive_sensitivity(boom, lambda sn: ([], {}))
    assert (sens, rows, not_est) == ({}, [], {}) and "sensitivity broke" in failed
    base = {"workstream": TL.WORKSTREAM, "experiment": "M3/test", "model": "cand"}
    bad = {"a": {"r2": 0.3, "n": 40, "vs": {("tuple", "key"): 1}}}                  # a row that does not serialise
    sens, rows, not_est, failed = TL.descriptive_sensitivity(
        lambda: bad, lambda sn: TL.sensitivity_rows(sn, base, "M3/test/geo/sens_no_time_match", {}))
    assert rows == [] and "keys must be" in failed
    sens, rows, not_est, failed = TL.descriptive_sensitivity(
        lambda: {"a": {"r2": 0.3, "n": 40}}, lambda sn: TL.sensitivity_rows(sn, base, "x", {}))
    assert failed is None and [r["target"] for r in rows] == ["a"]


def test_r1_scored_record_is_serialised_before_the_file_exists(tmp_path):
    """I-05 re-review R-1: a write-once record that cannot be serialised leaves no half-written file behind."""
    f = tmp_path / "SCORED.json"
    with pytest.raises(TypeError):
        TL._excl_write(f, {"x": {("tuple", "key"): 1}})
    assert not f.exists()
    TL._excl_write(f, {"x": 1})
    assert json.loads(f.read_text()) == {"x": 1}


def test_r1_a_summary_that_does_not_serialise_still_marks_the_look_scored(sandbox):
    """I-05 re-review R-1: by ``mark_scored`` every row is logged, so the look must be marked scored even if the
    summary cannot be serialised (fails on 8f8499946f6a: the write-once file was left half-written)."""
    TL.mark_scored("M3/test", {"events": {("tuple", "key"): 1}, "hm3_pass": True})
    rec = json.loads((TL.look_dir("M3/test") / "SCORED.json").read_text())
    assert "summary_not_serialisable" in rec and rec["summary_keys"] == ["events", "hm3_pass"]
    with pytest.raises(FileExistsError):
        TL.mark_scored("M3/test", {})                                                # still written once
