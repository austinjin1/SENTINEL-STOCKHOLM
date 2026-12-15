# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Lead ruling item 3 (stamp 190e5cf3ed91): scripts/eval/microbe_ssb_label_eligible.py recomputes label_eligible
with the strongest-simple-baseline family fixed at m = 14 (H-M3) and m = 8 (H-GEO), from the logged rows alone.

Two kinds of test:
* synthetic rows, where a missing hypothesis changes the outcome;
* the six-scenario rehearsal's sandbox registries (look_rehearsal/20261215T044112Z, candidate 9c8482e4…). In base,
  the result must equal the scorer's own label_eligible and per-hypothesis SSB holm_both. In grab_target_under_10 and
  event_without_rows, it must equal an independent Holm at m = 14. These tests are skipped where the sandbox is absent.
"""

import importlib.util
import json
import math
from pathlib import Path

import pytest

from sentinel.data.microbe_geo import GEO_TARGETS
from sentinel.models.microbe.design import TARGET_NAMES
from sentinel.models.microbe.seed_rule import DESCRIPTIVE

REPO = Path(__file__).resolve().parents[1]
SANDBOX = Path("/home/bcheng/STOCKHOLM/sentinel_runs/microbe/round3/look_rehearsal/20261215T044112Z")
HM3 = [f"{r}|{t}" for r in ("timeout", "reserve") for t in TARGET_NAMES if t not in DESCRIPTIVE]
FREEZE = "f" * 64


def _mod():
    spec = importlib.util.spec_from_file_location("microbe_ssb_le", REPO / "scripts/eval/microbe_ssb_label_eligible.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _hand_holm(p: dict, m: int, alpha: float = 0.05) -> dict:
    """An independent Holm step-down over m hypotheses, the keys absent from ``p`` entering at 1."""
    full = {**{f"_pad{i}": 1.0 for i in range(m - len(p))}, **p}
    assert len(full) == m
    out, go = {}, True
    for i, (k, v) in enumerate(sorted(full.items(), key=lambda kv: kv[1])):
        go = go and v <= alpha / (m - i)
        out[k] = go
    return {k: out[k] for k in p}


def _row(split, t, p_site, p_domain, diff=0.1, passes=True, b4=True, le=None, freeze=FREEZE, rid=None):
    ssb = {"diff": diff, "p_site": p_site, "p_domain": p_domain}
    return {"id": rid or f"{split}|{t}", "workstream": "M3-microbe", "experiment": "M3/test", "metric": "r2",
            "split": split, "target": t, "value": 0.5,
            "extra": {"vs_strongest_simple_baseline": ssb, "passes_all_refs": passes, "b4_seeds": {"pass": b4},
                      "label_eligible": le, "freeze_sha256": freeze}}


def _synthetic(drop=(), nan=(), p=0.001):
    rows = []
    for r in ("timeout", "reserve"):
        for t in TARGET_NAMES:
            if f"{r}|{t}" in drop:
                continue
            q = float("nan") if f"{r}|{t}" in nan else p
            rows.append(_row(f"M3/test/{r}", t, q, q))
    for t in GEO_TARGETS:
        rows.append(_row("M3/test/geo", t, 0.001, 0.001))
    return rows


def test_family_sizes_are_the_ruled_14_and_8():
    fam = _mod().families()
    assert len(fam["H-M3"]) == 14 and len(fam["H-GEO"]) == 8
    assert sorted(fam["H-M3"]) == sorted(HM3)


def test_complete_family_all_pass():
    res = _mod().recompute(_synthetic())
    assert res["families"]["H-M3"]["complete"] and len(res["families"]["H-M3"]["eligible"]) == 14
    assert len(res["families"]["H-GEO"]["eligible"]) == 8


def test_missing_hypotheses_keep_m_at_14():
    # p = 0.004 for 12 hypotheses: Holm at m = 12 rejects all (0.004 <= 0.05/12), but at m = 14 the first step needs
    # p <= 0.05/14 = 0.00357, so nothing is rejected
    drop = ("timeout|do", "reserve|do")
    full = _mod().recompute(_synthetic(p=0.004))           # the same p with all 14 present: nothing either
    assert full["families"]["H-M3"]["eligible"] == []
    res = _mod().recompute(_synthetic(drop=drop, p=0.004))
    assert sorted(_mod().recompute(_synthetic(drop=drop, p=0.0035))["families"]["H-M3"]["eligible"]) == sorted(
        k for k in HM3 if k not in drop)                     # 0.0035 <= 0.05/14: all twelve
    h = res["families"]["H-M3"]
    assert not h["complete"] and sorted(h["filled_as_not_rejected"]["site"]) == sorted(drop)
    assert h["eligible"] == [] and h["m"] == 14
    assert all(h["hypotheses"][k]["row"] is None and not h["hypotheses"][k]["label_eligible"] for k in drop)


def test_nan_p_enters_at_one_and_is_not_rejected():
    res = _mod().recompute(_synthetic(nan=("reserve|log_sc",)))
    h = res["families"]["H-M3"]
    assert h["filled_as_not_rejected"]["domain"] == ["reserve|log_sc"]
    assert h["hypotheses"]["reserve|log_sc"]["p_site"] == 1.0
    assert "reserve|log_sc" not in h["eligible"]


def test_rule_still_needs_passes_all_refs_b4_and_a_positive_difference():
    rows = _synthetic()
    for r in rows:
        if r["split"] == "M3/test/timeout" and r["target"] == "log_tp":
            r["extra"]["passes_all_refs"] = False
        if r["split"] == "M3/test/reserve" and r["target"] == "log_tp":
            r["extra"]["b4_seeds"]["pass"] = False
        if r["split"] == "M3/test/geo" and r["target"] == GEO_TARGETS[0]:
            r["extra"]["vs_strongest_simple_baseline"]["diff"] = -0.1
    res = _mod().recompute(rows)
    assert "timeout|log_tp" not in res["families"]["H-M3"]["eligible"]
    assert "reserve|log_tp" not in res["families"]["H-M3"]["eligible"]
    assert GEO_TARGETS[0] not in res["families"]["H-GEO"]["eligible"]
    assert len(res["families"]["H-M3"]["eligible"]) == 12


def test_descriptive_targets_are_outside_the_family():
    res = _mod().recompute(_synthetic())
    assert not any(k.endswith(f"|{t}") for t in DESCRIPTIVE for k in res["families"]["H-M3"]["hypotheses"])


def test_refuses_duplicates_and_mixed_freezes():
    m = _mod()
    rows = _synthetic()
    with pytest.raises(SystemExit, match="two decision rows"):
        m.recompute(rows + [dict(rows[0], id="dup")])
    rows[1] = dict(rows[1], extra=dict(rows[1]["extra"], freeze_sha256="0" * 64))
    with pytest.raises(SystemExit, match="freezes"):
        m.recompute(rows)
    with pytest.raises(SystemExit, match="no decision rows"):
        m.recompute([])


def test_main_logs_one_row_reads_only_the_registry_and_refuses_a_second(tmp_path, monkeypatch):
    m = _mod()
    from sentinel.core import paths, runlog

    reg = tmp_path / "registry.jsonl"
    reg.write_text("".join(json.dumps(r) + "\n" for r in _synthetic(drop=("timeout|do", "reserve|do"))))
    for k in ("RUNS_ROOT", "PROCESSED"):                    # no data root is reachable
        monkeypatch.setattr(paths, k, tmp_path / "nowhere")
    monkeypatch.setattr(runlog, "TRAINING_LOG_MD", tmp_path / "TL.md")
    monkeypatch.setattr(runlog, "TRAINING_LOG_JSONL", tmp_path / "TL.jsonl")
    opened = []
    real_open = open

    def spy(file, *a, **kw):
        opened.append(str(file))
        return real_open(file, *a, **kw)

    monkeypatch.setattr("builtins.open", spy)
    assert m.main(["--registry", str(reg)]) == 0
    monkeypatch.setattr("builtins.open", real_open)
    assert str(reg) in opened and str(paths.REGISTRY_PATH) not in opened
    data = [f for f in opened if f.endswith((".parquet", ".csv", ".feather", ".npz", ".pt"))
            or "sentinel_runs" in f or "/processed" in f]
    assert data == [], data
    rows = [json.loads(x) for x in reg.read_text().splitlines()]
    new = [r for r in rows if r["metric"] == "label_eligible_ssb_m_fixed"]
    assert len(new) == 1 and new[0]["extra"]["ruling_row"] == "190e5cf3ed91" and new[0]["value"] == 20.0
    with pytest.raises(SystemExit, match="already"):
        m.main(["--registry", str(reg)])


# ------------------------------------------------------------------------- the rehearsal's sandbox registries
def _sandbox(sc):
    f = SANDBOX / sc / "registry.jsonl"
    if not f.is_file():
        pytest.skip(f"no rehearsal sandbox at {f}")
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()]


def test_base_equals_the_scorer():
    res = _mod().recompute(_sandbox("base"))
    for fam in ("H-M3", "H-GEO"):
        f = res["families"][fam]
        assert f["complete"] and f["eligible"] == f["scorer_eligible"] and f["differs_from_scorer"] == []
        for k, v in f["hypotheses"].items():
            assert v["ssb_holm_both_m_fixed"] == bool(v["scorer_ssb_holm_both"]), k
            assert v["label_eligible"] == v["scorer_label_eligible"], k


@pytest.mark.parametrize("sc,missing", [("grab_target_under_10", "log_doc"), ("event_without_rows", "do")])
def test_incomplete_scenarios_match_an_independent_holm_at_14(sc, missing):
    rows = _sandbox(sc)
    res = _mod().recompute(rows)
    h = res["families"]["H-M3"]
    gone = sorted(f"{r}|{missing}" for r in ("timeout", "reserve"))
    assert not h["complete"] and h["m"] == 14
    assert sorted(h["filled_as_not_rejected"]["site"]) == gone == sorted(h["filled_as_not_rejected"]["domain"])
    dec = {f"{r['split'].rsplit('/', 1)[1]}|{r['target']}": r["extra"] for r in rows
           if r["metric"] == "r2" and r["split"] in ("M3/test/timeout", "M3/test/reserve")}
    pv = {u: {k: dec[k]["vs_strongest_simple_baseline"][f"p_{u}"] for k in HM3 if k in dec
              and math.isfinite(dec[k]["vs_strongest_simple_baseline"].get(f"p_{u}", float("nan")))}
          for u in ("site", "domain")}
    assert all(len(pv[u]) == 12 for u in pv)
    rej = {u: _hand_holm(pv[u], 14) for u in pv}
    for k in HM3:
        ex = dec.get(k)
        want = bool(ex and rej["site"].get(k) and rej["domain"].get(k)
                    and ex["vs_strongest_simple_baseline"]["diff"] > 0
                    and ex["passes_all_refs"] and ex["b4_seeds"]["pass"])
        assert h["hypotheses"][k]["label_eligible"] == want, k
    assert set(h["eligible"]) <= set(h["scorer_eligible"])        # a fixed m never rejects more
    assert res["families"]["H-GEO"]["complete"]


# ------------------------------------------------------------------------- review fixes F-a, F-b, F-c (2026-12-15)
def test_f_b_complete_family_with_mixed_p_equals_the_scorers_holm():
    """Some rejected, some not. With nothing missing the fixed-m Holm must be the scorer's own (``ssb_compare``:
    ``holm_bonferroni`` over the finite p), hypothesis by hypothesis, at both units."""
    from sentinel.eval.bootstrap import holm_bonferroni

    ps = [0.0001, 0.0004, 0.002, 0.003, 0.0045, 0.006, 0.009, 0.02, 0.04, 0.2, 0.0002, 0.0035, 0.5, 0.004]
    pd_ = [0.0002, 0.0001, 0.001, 0.05, 0.0041, 0.004, 0.003, 0.0001, 0.3, 0.0003, 0.0002, 0.002, 0.0001, 0.0038]
    rows, ip = [], iter(range(len(HM3)))
    for r in ("timeout", "reserve"):
        for t in TARGET_NAMES:
            if t in DESCRIPTIVE:
                rows.append(_row(f"M3/test/{r}", t, float("nan"), float("nan")))
                continue
            i = next(ip)
            rows.append(_row(f"M3/test/{r}", t, ps[i], pd_[i], diff=-0.1 if i == 1 else 0.1, b4=i != 2))
    for t in GEO_TARGETS:
        rows.append(_row("M3/test/geo", t, 0.001, 0.001))
    want_s = holm_bonferroni(dict(zip(HM3, ps)))
    want_d = holm_bonferroni(dict(zip(HM3, pd_)))
    h = _mod().recompute(rows)["families"]["H-M3"]
    assert h["complete"]
    both = {k: want_s[k] and want_d[k] for k in HM3}
    assert 0 < sum(both.values()) < 14                       # the case discriminates
    for i, k in enumerate(HM3):
        assert h["hypotheses"][k]["ssb_holm_both_m_fixed"] == (both[k] and i != 1), k
        assert h["hypotheses"][k]["label_eligible"] == (both[k] and i not in (1, 2)), k
    assert sorted(h["eligible"]) == sorted(k for i, k in enumerate(HM3) if both[k] and i not in (1, 2))


def test_f_c_nan_p_does_not_shrink_m():
    """The NaN analogue of the m = 12 / 14 test: the rows are present, two with NaN p."""
    nan = ("timeout|log_sc", "reserve|log_sc")
    h = _mod().recompute(_synthetic(nan=nan, p=0.004))["families"]["H-M3"]
    assert sorted(h["filled_as_not_rejected"]["site"]) == sorted(nan)
    assert h["eligible"] == []                               # at m = 12, all twelve would be rejected
    assert all(h["hypotheses"][k]["row"] is not None for k in nan)


def test_f_a_no_separate_destination_and_the_project_registry_needs_the_written_freeze(tmp_path, monkeypatch):
    m = _mod()
    from sentinel.core import paths

    with pytest.raises(SystemExit):
        m.main(["--registry", str(tmp_path / "r.jsonl"), "--out-registry", str(tmp_path / "o.jsonl")])
    reg = tmp_path / "registry.jsonl"
    reg.write_text("".join(json.dumps(r) + "\n" for r in _synthetic()))
    monkeypatch.setattr(paths, "REGISTRY_PATH", reg)        # stand in for the project registry
    with pytest.raises(SystemExit, match="FREEZE_microbe.json"):
        m.main([])
    assert not any("label_eligible_ssb_m_fixed" in x for x in reg.read_text().splitlines())
